"""Turn one synchronised session into per-channel feature arrays.

Every group of channels gets an array of shape (T, C, F):
time x channels x features. Detectors only see these arrays.

Two ideas carry most of the signal:

* **Compare a cell with the pack.** Subtracting the pack median voltage
  at each second removes everything all cells share (load, SOC, temperature,
  ageing). What remains is the cell's own behaviour.
* **Compare a cell with itself.** The first minutes of a session are the
  reference ("baseline"). A slow fault, such as a soft short or a drifting
  sensor, shows as a change against that reference.

Cell voltage residual model over a rolling 60 s window:
    dev_c(t) = a_c + b_c * I(t)
``b`` is the cell's extra resistance compared with the pack median (mOhm)
and ``a`` its open-circuit offset (mV). A weld or contact fault raises ``b``;
an internal short or sensor drift moves ``a``; a frozen sensor kills the
in-second noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .pipeline import SessionData

WINDOW_S = 60                 # rolling window for regressions
BASELINE = (60, 180)          # s, reference period at the start of every session
FIRST_SCORED_S = 180          # no scores before the reference is known
MIN_CURRENT_VAR = 30.0 ** 2   # A^2: below this (rest, constant current) b is not identifiable
NOISE_SMOOTH_S = 10           # rolling median for the noise feature
TREND_WINDOW_S = 300          # window for the slow offset trend (soft shorts, drift)

CELL_FEATURES = ("offset_change_mV", "offset_trend_mV_per_min", "resistance_rel_mOhm",
                 "resistance_change_mOhm", "noise_drop_log10")
TEMP_FEATURES = ("dev_change_K", "dev_slope_K_per_min")
ISO_FEATURES = ("log10_r_change", "log10_r_slope_per_min")


def _roll_mean(x: np.ndarray, w: int = WINDOW_S) -> np.ndarray:
    return pd.DataFrame(x).rolling(w, min_periods=w // 2).mean().to_numpy()


def _baseline(x: np.ndarray) -> np.ndarray:
    a, b = BASELINE
    with np.errstate(all="ignore"):
        return np.nanmedian(x[a:b], axis=0)


def _rel(x: np.ndarray) -> np.ndarray:
    """Subtract the median over channels at each time step."""
    with np.errstate(all="ignore"):
        return x - np.nanmedian(x, axis=1, keepdims=True)


def rolling_regression(y: np.ndarray, x: np.ndarray, w: int = WINDOW_S,
                       min_var: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-column least squares y = a + b*x over a rolling window. y: (T, C), x: (T,).

    Where x hardly varies inside the window (``var < min_var``) the slope is not
    identifiable; the last identifiable slope is held instead of guessing.
    """
    xx = np.repeat(x[:, None], y.shape[1], axis=1)
    mx, my = _roll_mean(xx, w), _roll_mean(y, w)
    cov = _roll_mean(xx * y, w) - mx * my
    var = _roll_mean(xx * xx, w) - mx * mx
    with np.errstate(all="ignore"):
        b = cov / var
    b[~(var > max(min_var, 1e-12))] = np.nan
    b = pd.DataFrame(b).ffill().to_numpy()
    a = my - b * mx
    return a, b


def cell_features(s: SessionData) -> np.ndarray:
    dev_mv = _rel(s.v) * 1e3
    a, b = rolling_regression(dev_mv, s.current, min_var=MIN_CURRENT_VAR)
    offset_change = a - _baseline(a)
    resistance_rel = _rel(b)
    resistance_change = b - _baseline(b)
    _, trend = rolling_regression(a, s.t - s.t.mean(), w=TREND_WINDOW_S)
    return np.stack([offset_change, trend * 60.0, resistance_rel, resistance_change, noise_drop(s)], axis=2)


def noise_drop(s: SessionData) -> np.ndarray:
    """How much quieter a channel is than the pack (decades, <= 0).

    A frozen sensor repeats one value, so its in-second spread collapses.
    Only the "quieter" side matters, and a 10 s rolling median ignores
    single seconds with few samples."""
    noise_rel = _rel(np.log10(s.v_std + 1e-5))
    smooth = pd.DataFrame(noise_rel).rolling(NOISE_SMOOTH_S, min_periods=NOISE_SMOOTH_S // 2).median()
    return np.minimum(smooth.to_numpy(), 0.0)


def temp_features(s: SessionData) -> np.ndarray:
    dev = _rel(s.temp)
    dev_change = dev - _baseline(dev)
    _, slope = rolling_regression(dev, s.t - s.t.mean())  # K per s
    return np.stack([dev_change, slope * 60.0], axis=2)


def iso_features(s: SessionData) -> np.ndarray:
    """Change against the session's own reference, not the absolute level:
    the absolute level varies from day to day (humidity, coolant), and the
    insulation monitor's own hard limit already covers it."""
    r = s.log_r_iso[:, None]
    _, slope = rolling_regression(r, s.t - s.t.mean())
    return np.stack([r - _baseline(r), slope * 60.0], axis=2)


def sequence_inputs(s: SessionData) -> dict[str, np.ndarray]:
    """Second-by-second sequences for the LSTM autoencoder.

    cell: [residual (mV), pack current (A), noise drop]. The residual is what
          is left of the cell's deviation from the pack median after its own
          baseline model (offset + resistance x current, fitted on the first
          minutes of the same session) is removed. Because the baseline comes
          from the same session, pack ageing cancels out.
    temp: [deviation change (K), slope (K/min)]
    iso:  [log10 R_iso change since baseline, slope]
    """
    dev_mv = _rel(s.v) * 1e3
    a, b = rolling_regression(dev_mv, s.current, min_var=MIN_CURRENT_VAR)
    a0, b0 = _baseline(a), _baseline(b)
    residual = dev_mv - (a0 + np.nan_to_num(b0) * s.current[:, None])
    cur = np.repeat(s.current[:, None], dev_mv.shape[1], axis=1)
    cell = np.stack([residual, cur, noise_drop(s)], axis=2)
    return {"cell": cell, "temp": temp_features(s), "iso": iso_features(s)}


def session_features(s: SessionData) -> dict[str, np.ndarray]:
    return {"cell": cell_features(s), "temp": temp_features(s), "iso": iso_features(s)}
