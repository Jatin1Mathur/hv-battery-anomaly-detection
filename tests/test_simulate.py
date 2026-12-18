import numpy as np

from hvbad import config as C
from hvbad import simulate as S


def test_every_split_sees_every_fault_type():
    cfg = C.DatasetConfig()
    plan = S.fault_plan(cfg)
    assert len(plan) == cfg.n_sessions
    splits = [plan[:cfg.n_train], plan[cfg.n_train:cfg.n_train + cfg.n_val], plan[cfg.n_train + cfg.n_val:]]
    for part in splits:
        assert set(C.FAULT_TYPES) <= set(part)
        assert None in part


def test_track_profile_is_charge_sustaining():
    rng = np.random.default_rng(0)
    i = S.track_profile(rng, C.SESSION_S * C.SIM_HZ)
    ah = i.sum() / C.SIM_HZ / 3600
    assert abs(ah) < 2.0          # less than 20 % of a 10 Ah cell over 20 min
    assert i.max() > 100 and i.min() < -100


def _run(kind, seed=3):
    rng = np.random.default_rng(seed)
    pack = S.Pack.make(7)
    cur = S.track_profile(rng, 600 * C.SIM_HZ)
    fault = S.draw_fault(rng, kind) if kind else None
    if fault:
        fault.onset_s = 200.0
    return S.simulate_physics(pack, cur, np.random.default_rng(seed), fault, 30.0, 0.6), fault


def test_contact_fault_increases_voltage_deviation_under_load():
    truth, fault = _run("contact_resistance")
    c = fault.channels[0]
    dev = truth.v_cell[:, c] - np.median(truth.v_cell, axis=1)
    load = np.abs(truth.current) > 150
    before = load & (truth.t < 200)
    after = load & (truth.t > 220)
    assert np.abs(dev[after]).mean() > 2 * np.abs(dev[before]).mean()


def test_cooling_fault_heats_its_module():
    truth, fault = _run("cooling_fault")
    m = fault.severity["module"]
    sl = slice(m * C.CELLS_PER_MODULE, (m + 1) * C.CELLS_PER_MODULE)
    rise = truth.t_cell[-1, sl].mean() - np.median(truth.t_cell[-1])
    assert rise > 2.0


def test_insulation_fault_drops_resistance():
    truth, fault = _run("insulation_fault")
    assert truth.r_iso[-1] < 0.5 * truth.r_iso[0]


def test_normal_pack_stays_in_safe_window():
    truth, _ = _run(None)
    assert 3.0 < truth.v_cell.min() and truth.v_cell.max() < 4.8
    assert truth.t_cell.max() < 60
