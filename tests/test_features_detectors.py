import numpy as np

from hvbad import evaluate as E
from hvbad import features as F
from hvbad.chronos_detector import ChronosForecastDetector
from hvbad.detectors import IsoForest, LSTMAutoencoder, RobustZ, windows


def test_rolling_regression_recovers_offset_and_resistance():
    rng = np.random.default_rng(0)
    current = rng.uniform(-200, 300, 400)
    y = 2.0 + 0.5 * current[:, None] + 0.01 * rng.standard_normal((400, 1))   # mV, mOhm
    a, b = F.rolling_regression(y, current)
    assert np.allclose(a[100:], 2.0, atol=0.05)
    assert np.allclose(b[100:], 0.5, atol=0.01)


def test_rolling_regression_holds_slope_when_current_is_constant():
    current = np.r_[np.random.default_rng(1).uniform(-200, 200, 200), np.full(200, 50.0)]
    y = (1.0 * current)[:, None]
    _, b = F.rolling_regression(y, current, min_var=F.MIN_CURRENT_VAR)
    assert np.allclose(b[-50:], 1.0, atol=1e-6)   # held from the last window with excitation


def _normal(n_sessions=4, t=300, c=10, f=3, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((t, c, f)) for _ in range(n_sessions)]


def _with_fault(seed=9, t=300, c=10, f=3):
    x = np.random.default_rng(seed).standard_normal((t, c, f))
    x[200:, 4, 0] += 8.0     # channel 4 goes wrong at t = 200
    return x


def test_robust_z_and_isolation_forest_flag_the_faulty_channel():
    train = _normal()
    times = [np.arange(300)] * len(train)
    x = _with_fault()
    st = np.arange(0, 300, 5)
    for det in (RobustZ(), IsoForest(n_estimators=50)):
        det.fit(train, times)
        s = det.score(x, st)
        assert s.shape == (len(st), 10)
        late = s[st >= 200]
        med = np.median(late, axis=0)
        # the faulty channel has the highest typical score
        assert np.argmax(med) == 4, det.name
        assert med[4] > np.delete(med, 4).max() * 1.1, det.name


def test_windows_shape_and_order():
    x = np.arange(10 * 2 * 1, dtype=float).reshape(10, 2, 1)
    w = windows(x, np.array([4, 9]), 3)
    assert w.shape == (4, 3, 1)
    assert list(w[0, :, 0]) == [4, 6, 8]       # end 4, channel 0: t = 2, 3, 4


def test_autoencoder_reconstructs_normal_better_than_fault():
    train = _normal(t=200)
    ae = LSTMAutoencoder(length=20, hidden=16, latent=4, epochs=3, max_windows=2000, train_stride=5)
    ae.fit(train, [np.arange(200)] * len(train))
    x = _with_fault(t=300)
    s = ae.score(x, np.arange(0, 300, 5))
    late = s[np.arange(0, 300, 5) >= 230]
    assert np.nanmean(late[:, 4]) > 3 * np.nanmean(np.delete(late, 4, axis=1))


class _FakeChronos:
    """Forecasts 'the last value continues' with a fixed band."""

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        import torch

        last = torch.stack([s[-1] for s in inputs])[:, None].repeat(1, prediction_length)
        q = torch.stack([last - 1, last, last + 1], dim=2)
        return q, last


def test_chronos_adapter_scores_with_a_fake_model():
    det = ChronosForecastDetector(context=30, horizon=5, pipeline=_FakeChronos()).fit()
    x = np.zeros((200, 3, 1))
    x[150:, 1, 0] = 10.0
    st = np.arange(0, 200, 5)
    s = det.score(x, st)
    assert np.isnan(s[st < 34]).all()
    # window ending at t=150: one of 5 horizon points is off by 10 with a band of 2 -> 10/2/5 = 1
    assert s[st == 150, 1][0] == 1.0 and s[st == 150, 0][0] == 0


def test_alarm_logic_debounce_and_merge():
    times = np.arange(0, 200, 5)
    s = np.zeros((len(times), 2))
    s[times == 50, 0] = 10           # single spike: no alarm
    s[(times >= 100) & (times < 120), 1] = 10
    s[(times >= 150) & (times < 160), 1] = 10   # 30 s later: same event
    ev = E.alarm_events(s, times, thr=5)
    assert ev == [(1, 105.0)]


def test_threshold_gives_zero_false_alarms_on_validation():
    times = np.arange(0, 100, 5)
    rng = np.random.default_rng(0)
    scores = [rng.random((len(times), 3)) for _ in range(3)]
    thr = E.choose_threshold(scores, [times] * 3, [None] * 3)
    assert all(not E.alarm_events(s, times, thr) for s in scores)


def test_evaluate_session_counts_hits_and_false_alarms():
    times = np.arange(180, 600, 5)
    fault = {"kind": "contact_resistance", "group": "cell", "channels": [17], "onset_s": 300.0}
    cell = np.zeros((len(times), 96))
    cell[times >= 320, 17] = 9           # true hit 25 s after onset
    cell[(times >= 200) & (times < 215), 3] = 9   # false alarm before onset
    temp = np.zeros((len(times), 24))
    temp[times >= 400, 17 // 4] = 9      # neighbouring sensor of the same cell: also a hit
    res = E.evaluate_session({"cell": cell, "temp": temp, "iso": np.zeros((len(times), 1))},
                             times, {"cell": 5, "temp": 5, "iso": 5}, fault, 1)
    assert res.detected and res.delay_s == 25 and res.false_alarms == 1
