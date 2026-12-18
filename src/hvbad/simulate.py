"""Synthetic HV battery pack: physics, sensors, faults and raw log files.

One *session* is one 20-minute run, either on the test bench (pulse tests)
or on track (laps with deployment and regen). The same pack is used for
every session, so cells keep their individual capacity and resistance and
age slowly from session to session.

Physics per cell (vectorised over the 96 cells, 10 Hz):
  * 1-RC equivalent circuit:  V = OCV(SOC) - I*R0 - v1
  * coulomb counting for SOC, including the current of an internal short
  * lumped thermal model: Joule heat, cooling to the coolant, conduction
    to the neighbouring cells

Sensors are then sampled at their own rates with noise, quantisation,
timestamp jitter, logger start offsets and the usual data errors
(duplicates, dropouts, "no value" codes, NaN), so that the pipeline has
something real to clean and synchronise.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

# NMC open-circuit voltage curve (illustrative)
_OCV_SOC = np.linspace(0.0, 1.0, 11)
_OCV_V = np.array([3.00, 3.45, 3.55, 3.62, 3.68, 3.75, 3.85, 3.95, 4.05, 4.12, 4.20])


def ocv(soc: np.ndarray) -> np.ndarray:
    return np.interp(np.clip(soc, 0.0, 1.0), _OCV_SOC, _OCV_V)


# ---------------------------------------------------------------- pack


@dataclass
class Pack:
    """Fixed cell-to-cell variation of one pack (manufacturing spread)."""

    capacity_ah: np.ndarray
    r0: np.ndarray
    r1: np.ndarray
    tau1: np.ndarray
    h_cool: np.ndarray       # W/K to coolant
    c_th: float = 400.0      # J/K per cell
    k_neigh: float = 1.5     # W/K between neighbouring cells

    @classmethod
    def make(cls, seed: int) -> "Pack":
        rng = np.random.default_rng([seed, 999])
        n = C.N_CELLS
        return cls(
            capacity_ah=10.0 * (1 + 0.015 * rng.standard_normal(n)),
            r0=1.0e-3 * (1 + 0.04 * rng.standard_normal(n)),
            r1=0.7e-3 * (1 + 0.05 * rng.standard_normal(n)),
            tau1=20.0 * (1 + 0.05 * rng.standard_normal(n)),
            h_cool=5.0 * (1 + 0.05 * rng.standard_normal(n)),
        )

    def aged(self, session: int) -> "Pack":
        """Slow ageing between sessions: resistance up, capacity down."""
        return Pack(
            capacity_ah=self.capacity_ah * (1 - 0.0005 * session),
            r0=self.r0 * (1 + 0.003 * session),
            r1=self.r1 * (1 + 0.002 * session),
            tau1=self.tau1,
            h_cool=self.h_cool,
            c_th=self.c_th,
            k_neigh=self.k_neigh,
        )


# ---------------------------------------------------------------- current profiles


def _smooth(x: np.ndarray, tau_s: float, hz: int) -> np.ndarray:
    a = np.exp(-1.0 / (tau_s * hz))
    y = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc = a * acc + (1 - a) * v
        y[i] = acc
    return y


def track_profile(rng: np.random.Generator, n: int, hz: int = C.SIM_HZ) -> np.ndarray:
    """Laps of deployment (discharge, +) and regen (charge, -), charge-sustaining."""
    out: list[np.ndarray] = [np.full(int(rng.uniform(60, 120) * hz), rng.uniform(5, 20))]  # out lap
    while sum(len(o) for o in out) < n:
        lap: list[np.ndarray] = []
        regen_idx: list[int] = []
        for _ in range(rng.integers(5, 9)):
            lap.append(np.full(int(rng.uniform(4, 9) * hz), rng.uniform(150, 280)))    # straight: deploy
            regen_idx.append(len(lap))
            lap.append(np.full(int(rng.uniform(2, 5) * hz), -rng.uniform(150, 300)))   # braking: regen
            regen_idx.append(len(lap))
            lap.append(np.full(int(rng.uniform(3, 8) * hz), -rng.uniform(10, 60)))     # corner: harvest
        # scale regen so one lap is roughly charge-neutral
        dis = sum(seg.sum() for i, seg in enumerate(lap) if i not in regen_idx)
        reg = -sum(lap[i].sum() for i in regen_idx)
        scale = np.clip(dis * rng.uniform(0.97, 1.03) / reg, 0.3, 3.0)
        for i in regen_idx:
            lap[i] = np.clip(lap[i] * scale, -450, 0)
        out.extend(lap)
    return _smooth(np.concatenate(out)[:n], 0.2, hz)


def bench_profile(rng: np.random.Generator, n: int, hz: int = C.SIM_HZ) -> np.ndarray:
    """Test bench: pulse tests (discharge pulse, rest, charge pulse, rest)."""
    out: list[np.ndarray] = []
    while sum(len(o) for o in out) < n:
        amp = rng.uniform(100, 250)
        out += [
            np.full(int(rng.uniform(8, 15) * hz), amp),
            np.zeros(int(rng.uniform(20, 50) * hz)),
            np.full(int(rng.uniform(8, 15) * hz), -amp * rng.uniform(0.8, 1.0)),
            np.zeros(int(rng.uniform(20, 50) * hz)),
        ]
    return _smooth(np.concatenate(out)[:n], 0.1, hz)


# ---------------------------------------------------------------- faults


@dataclass
class Fault:
    kind: str
    group: str
    channels: list[int]      # affected channels in their group
    onset_s: float
    severity: dict = field(default_factory=dict)


def draw_fault(rng: np.random.Generator, kind: str) -> Fault:
    onset = float(rng.uniform(300, 900))
    cell = int(rng.integers(C.N_CELLS))
    if kind == "internal_short":
        return Fault(kind, "cell", [cell], onset, {"r_isc_ohm": float(np.exp(rng.uniform(np.log(3), np.log(30))))})
    if kind == "contact_resistance":
        return Fault(kind, "cell", [cell], onset, {"extra_r_rel": float(rng.uniform(0.15, 0.8))})
    if kind == "voltage_sensor_drift":
        return Fault(kind, "cell", [cell], onset,
                     {"mv_per_min": float(rng.uniform(1, 6) * rng.choice([-1, 1]))})
    if kind == "stuck_voltage_sensor":
        return Fault(kind, "cell", [cell], onset, {})
    if kind == "cooling_fault":
        m = int(rng.integers(C.N_MODULES))
        sensors = list(range(m * C.TEMP_SENSORS_PER_MODULE, (m + 1) * C.TEMP_SENSORS_PER_MODULE))
        return Fault(kind, "temp", sensors, onset, {"module": m, "h_factor": float(rng.uniform(0.1, 0.5))})
    if kind == "insulation_fault":
        return Fault(kind, "iso", [0], onset, {
            "r_fault_ohm": float(np.exp(rng.uniform(np.log(5e4), np.log(5e5)))),
            "tau_s": float(rng.uniform(20, 300)),
        })
    raise ValueError(kind)


# ---------------------------------------------------------------- physics


@dataclass
class Truth:
    t: np.ndarray            # s, simulation grid
    current: np.ndarray      # A, + = discharge
    v_cell: np.ndarray       # (n, 96) true terminal voltage
    t_cell: np.ndarray       # (n, 96) true cell temperature
    r_iso: np.ndarray        # (n,) ohm
    soc: np.ndarray          # (n, 96)


def simulate_physics(pack: Pack, current: np.ndarray, rng: np.random.Generator,
                     fault: Fault | None, t_coolant: float, soc0: float) -> Truth:
    n = len(current)
    dt = 1.0 / C.SIM_HZ
    t = np.arange(n) * dt
    nc = C.N_CELLS

    r0 = pack.r0.copy()
    h = pack.h_cool.copy()
    r_isc = np.full(nc, np.inf)
    onset_i = int(fault.onset_s * C.SIM_HZ) if fault else n + 1

    soc = soc0 + 0.004 * rng.standard_normal(nc)
    v1 = np.zeros(nc)
    temp = np.full(nc, t_coolant + rng.uniform(0, 2))
    a1 = np.exp(-dt / pack.tau1)
    coolant = t_coolant + 0.5 * np.sin(2 * np.pi * t / rng.uniform(300, 900))

    V = np.empty((n, nc))
    T = np.empty((n, nc))
    S = np.empty((n, nc))
    for i in range(n):
        if i == onset_i and fault is not None:
            c = fault.channels[0]
            if fault.kind == "internal_short":
                r_isc[c] = fault.severity["r_isc_ohm"]
            elif fault.kind == "contact_resistance":
                r0[c] *= 1 + fault.severity["extra_r_rel"]
            elif fault.kind == "cooling_fault":
                m = fault.severity["module"]
                sl = slice(m * C.CELLS_PER_MODULE, (m + 1) * C.CELLS_PER_MODULE)
                h[sl] *= fault.severity["h_factor"]

        i_pack = current[i]
        e = ocv(soc)
        i_isc = e / r_isc
        soc = soc - (i_pack + i_isc) * dt / (3600.0 * pack.capacity_ah)
        v1 = v1 * a1 + pack.r1 * (1 - a1) * i_pack
        v = e - i_pack * r0 - v1

        heat = i_pack * i_pack * r0 + v1 * v1 / pack.r1 + e * i_isc
        cond = np.zeros(nc)
        cond[1:] += temp[:-1] - temp[1:]
        cond[:-1] += temp[1:] - temp[:-1]
        temp = temp + dt / pack.c_th * (heat - h * (temp - coolant[i]) + pack.k_neigh * cond)

        V[i], T[i], S[i] = v, temp, soc

    # insulation resistance: session level plus slow wander, fault = exponential drop
    r_nom = float(np.exp(rng.normal(np.log(3e6), 0.3)))
    r_iso = r_nom * (1 + 0.05 * np.sin(2 * np.pi * t / rng.uniform(400, 1200)))
    if fault is not None and fault.kind == "insulation_fault":
        after = t >= fault.onset_s
        rf, tau = fault.severity["r_fault_ohm"], fault.severity["tau_s"]
        r_iso[after] = rf + (r_iso[after] - rf) * np.exp(-(t[after] - fault.onset_s) / tau)
    return Truth(t, current, V, T, r_iso, S)


# ---------------------------------------------------------------- sensors + data errors


def _timestamps(rng, n_samples: int, hz: float, jitter_s: float) -> np.ndarray:
    start = rng.uniform(0.0, 0.5)
    ts = start + np.arange(n_samples) / hz + rng.normal(0, jitter_s, n_samples)
    return np.round(ts, 3)


def _sample(truth_t: np.ndarray, x: np.ndarray, ts: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(truth_t, ts), 0, len(truth_t) - 1)
    return x[idx]


def _inject_errors(rng, df: pd.DataFrame, value_cols: list[str], n_gaps: int,
                   invalid_value: float | None, invalid_rate: float,
                   nan_rate: float, dup_rate: float) -> tuple[pd.DataFrame, dict]:
    counts = {}
    # dropouts (lost CAN frames / logger buffer)
    keep = np.ones(len(df), bool)
    n_dropped = 0
    for _ in range(n_gaps):
        a = rng.integers(0, len(df))
        length = int(rng.uniform(0.5, 3.0) * len(df) / C.SESSION_S)
        keep[a:a + length] = False
    n_dropped = int((~keep).sum())
    df = df[keep].reset_index(drop=True)
    counts["dropped_rows"] = n_dropped

    vals = df[value_cols].to_numpy(copy=True)
    if invalid_value is not None and invalid_rate > 0:
        mask = rng.random(vals.shape) < invalid_rate
        vals[mask] = invalid_value
        counts["invalid_codes"] = int(mask.sum())
    is_code = np.isclose(vals, invalid_value) if invalid_value is not None else np.zeros(vals.shape, bool)
    mask = (rng.random(vals.shape) < nan_rate) & ~is_code
    vals[mask] = np.nan
    counts["nan_values"] = int(mask.sum())
    df[value_cols] = vals

    dup = rng.random(len(df)) < dup_rate
    counts["duplicate_rows"] = int(dup.sum())
    df = pd.concat([df, df[dup]]).sort_values("t").reset_index(drop=True)
    return df, counts


@dataclass
class SessionMeta:
    session: int
    kind: str                # "bench" or "track"
    fault: dict | None
    t_coolant: float
    injected_errors: dict


def make_session(session: int, pack: Pack, fault_kind: str | None, seed: int,
                 duration_s: int = C.SESSION_S) -> tuple[dict[str, pd.DataFrame], SessionMeta]:
    rng = np.random.default_rng([seed, session])
    kind = "track" if rng.random() < 0.7 else "bench"
    n = duration_s * C.SIM_HZ
    current = track_profile(rng, n) if kind == "track" else bench_profile(rng, n)
    fault = draw_fault(rng, fault_kind) if fault_kind else None
    if fault is not None:
        fault.onset_s = min(fault.onset_s, 0.75 * duration_s)
    t_cool = float(rng.uniform(25, 35))
    truth = simulate_physics(pack.aged(session), current, rng, fault, t_cool,
                             soc0=float(rng.uniform(0.5, 0.75)))

    # ---- cell voltages, 10 Hz
    ts = _timestamps(rng, duration_s * C.CELL_V_HZ, C.CELL_V_HZ, 0.003)
    v = _sample(truth.t, truth.v_cell, ts) + 1e-3 * rng.standard_normal((len(ts), C.N_CELLS))
    if fault is not None and fault.kind == "voltage_sensor_drift":
        c = fault.channels[0]
        after = ts >= fault.onset_s
        v[after, c] += fault.severity["mv_per_min"] * 1e-3 * (ts[after] - fault.onset_s) / 60
    if fault is not None and fault.kind == "stuck_voltage_sensor":
        c = fault.channels[0]
        after = np.nonzero(ts >= fault.onset_s)[0]
        if len(after):
            v[after, c] = v[after[0] - 1, c]
    v = np.round(v, 4)
    cell_df = pd.DataFrame(v, columns=[f"v{c:02d}" for c in range(C.N_CELLS)]).astype("float32")
    cell_df.insert(0, "t", ts)

    # ---- pack current, 10 Hz
    ts_i = _timestamps(rng, duration_s * C.CURRENT_HZ, C.CURRENT_HZ, 0.003)
    i_meas = _sample(truth.t, truth.current, ts_i) + rng.normal(0, 0.3) + 0.8 * rng.standard_normal(len(ts_i))
    cur_df = pd.DataFrame({"t": ts_i, "current_a": np.round(i_meas, 2)})

    # ---- temperatures, 1 Hz; sensor j sits on cells 4j..4j+3
    ts_t = _timestamps(rng, duration_s * C.TEMP_HZ, C.TEMP_HZ, 0.02)
    tc = _sample(truth.t, truth.t_cell, ts_t)
    temps = tc.reshape(len(ts_t), C.N_TEMPS, C.CELLS_PER_TEMP).mean(axis=2)
    temps = np.round(temps + 0.15 * rng.standard_normal(temps.shape), 1)
    temp_df = pd.DataFrame(temps, columns=[f"t{j:02d}" for j in range(C.N_TEMPS)]).astype("float32")
    temp_df.insert(0, "t", ts_t)

    # ---- insulation monitor, every 5 s
    ts_r = _timestamps(rng, duration_s // C.ISO_PERIOD_S, 1 / C.ISO_PERIOD_S, 0.05)
    r = _sample(truth.t, truth.r_iso, ts_r) * (1 + 0.05 * rng.standard_normal(len(ts_r)))
    iso_df = pd.DataFrame({"t": ts_r, "r_iso_ohm": np.round(r, -2)})

    # ---- data errors
    errors = {}
    cell_df, errors["cell_voltage"] = _inject_errors(
        rng, cell_df, cell_df.columns[1:].tolist(), int(rng.integers(2, 6)),
        C.INVALID_VOLTAGE, 2e-4, 1e-4, 3e-3)
    cur_df, errors["current"] = _inject_errors(
        rng, cur_df, ["current_a"], int(rng.integers(1, 4)), None, 0, 1e-4, 3e-3)
    temp_df, errors["temperature"] = _inject_errors(
        rng, temp_df, temp_df.columns[1:].tolist(), int(rng.integers(0, 3)), -40.0, 5e-4, 1e-4, 3e-3)
    iso_df, errors["insulation"] = _inject_errors(
        rng, iso_df, ["r_iso_ohm"], 0, None, 0, 0, 0)

    meta = SessionMeta(session, kind, asdict(fault) if fault else None, t_cool, errors)
    return {"cell_voltage": cell_df, "current": cur_df, "temperature": temp_df,
            "insulation": iso_df}, meta


def fault_plan(cfg: C.DatasetConfig) -> list[str | None]:
    """Which fault (or none) each session gets. Every fault type appears in
    train, validation and test, so all three splits see every kind."""
    rng = np.random.default_rng([cfg.seed, 1])
    plan: list[str | None] = []
    for lo, hi in [(0, cfg.n_train), (cfg.n_train, cfg.n_train + cfg.n_val),
                   (cfg.n_train + cfg.n_val, cfg.n_sessions)]:
        n = hi - lo
        n_fault = min(n, max(len(C.FAULT_TYPES), int(round(n * cfg.fault_fraction))))
        kinds = [C.FAULT_TYPES[i % len(C.FAULT_TYPES)] for i in range(n_fault)]
        part = kinds + [None] * (n - n_fault)
        rng.shuffle(part)
        plan += part
    return plan


def generate_dataset(out_dir: Path, cfg: C.DatasetConfig | None = None,
                     duration_s: int = C.SESSION_S, verbose: bool = True) -> list[SessionMeta]:
    cfg = cfg or C.DatasetConfig()
    out_dir = Path(out_dir)
    pack = Pack.make(cfg.seed)
    metas = []
    for s, kind in enumerate(fault_plan(cfg)):
        streams, meta = make_session(s, pack, kind, cfg.seed, duration_s)
        d = out_dir / f"session_{s:03d}"
        d.mkdir(parents=True, exist_ok=True)
        for name, df in streams.items():
            df.to_parquet(d / f"{name}.parquet", index=False)
        (d / "meta.json").write_text(json.dumps(asdict(meta), indent=2))
        metas.append(meta)
        if verbose:
            print(f"session {s:03d} {meta.kind:5s} fault={kind}")
    return metas
