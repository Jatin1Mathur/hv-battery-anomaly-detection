"""Import, clean and synchronise the raw logs of one session.

Raw input (one folder per session, one file per logger):
  cell_voltage.parquet   10 Hz, 96 channels, BMS frames
  current.parquet        10 Hz, pack current
  temperature.parquet     1 Hz, 24 sensors
  insulation.parquet      every 5 s, insulation resistance

Output: every signal on one common 1 Hz time base (``SessionData``).

Cleaning rules, applied per stream and counted in a report:
  1. sort by time; drop exact duplicate rows
  2. BMS "no value" code (6.5535 V) and values outside the sensor range -> NaN
  3. two different frames with the same timestamp: keep the last
  4. NaN stays NaN (never invented)
Synchronisation:
  * 10 Hz streams: per-second mean and standard deviation; a second with
    fewer than 3 valid samples counts as missing
  * 1 Hz stream: the sample inside each second
  * 5 s insulation readings: interpolated in log space, at most 10 s away
  * gaps up to 3 s are linearly interpolated, longer gaps stay NaN
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

MAX_FILL_S = 3
MIN_SAMPLES_PER_S = 3


@dataclass
class SessionData:
    session: int
    kind: str
    t: np.ndarray            # (T,) s, start of each 1 s bin
    current: np.ndarray      # (T,) A, mean per second
    current_std: np.ndarray  # (T,)
    v: np.ndarray            # (T, 96) V, mean per second
    v_std: np.ndarray        # (T, 96) V, std of the 10 Hz samples in each second
    temp: np.ndarray         # (T, 24) degC
    log_r_iso: np.ndarray    # (T,) log10(ohm)
    fault: dict | None
    report: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.t)


# ---------------------------------------------------------------- cleaning


def clean_stream(df: pd.DataFrame, valid_range: tuple[float, float] | None,
                 invalid_code: float | None = None) -> tuple[pd.DataFrame, dict]:
    rep = {"rows_in": len(df)}
    df = df.sort_values("t", kind="stable")
    n0 = len(df)
    df = df.drop_duplicates()
    rep["duplicate_rows"] = n0 - len(df)

    cols = [c for c in df.columns if c != "t"]
    vals = df[cols].to_numpy(dtype="float64", copy=True)
    rep["nan_values"] = int(np.isnan(vals).sum())
    if invalid_code is not None:
        bad = np.isclose(vals, invalid_code)
        rep["invalid_codes"] = int(bad.sum())
        vals[bad] = np.nan
    if valid_range is not None:
        lo, hi = valid_range
        out = (vals < lo) | (vals > hi)
        rep["out_of_range"] = int(out.sum())
        vals[out] = np.nan
    df = df.copy()
    df[cols] = vals
    n1 = len(df)
    df = df.drop_duplicates(subset="t", keep="last")   # two different frames, same timestamp
    rep["repeated_timestamps"] = n1 - len(df)
    rep["rows_out"] = len(df)
    return df.reset_index(drop=True), rep


# ---------------------------------------------------------------- resampling


def _fill_short_gaps(x: np.ndarray, max_gap: int = MAX_FILL_S) -> np.ndarray:
    """Linear interpolation over NaN runs of at most ``max_gap`` samples (per column)."""
    x2 = x.reshape(len(x), -1)
    isna = np.isnan(x2)
    out = pd.DataFrame(x2).interpolate(limit_area="inside").to_numpy(dtype=float, copy=True)
    # interpolate() would also bridge long gaps: put NaN back where a gap is too long
    for j in np.flatnonzero(isna.any(axis=0)):
        edges = np.flatnonzero(np.diff(np.r_[0, isna[:, j].astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > max_gap:
                out[a:b, j] = np.nan
    return out.reshape(x.shape)


def bin_10hz(df: pd.DataFrame, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-second mean and std of a 10 Hz stream. Returns (n_bins, n_cols) each."""
    cols = [c for c in df.columns if c != "t"]
    b = np.floor(df["t"].to_numpy()).astype(int)
    keep = (b >= 0) & (b < n_bins)
    g = df.loc[keep, cols].groupby(b[keep])
    count = g.count().reindex(range(n_bins)).to_numpy(dtype=float, copy=True)
    mean = g.mean().reindex(range(n_bins)).to_numpy(dtype=float, copy=True)
    std = g.std(ddof=0).reindex(range(n_bins)).to_numpy(dtype=float, copy=True)
    few = (count < MIN_SAMPLES_PER_S) | np.isnan(count)
    mean[few] = np.nan
    std[few] = np.nan
    return _fill_short_gaps(mean), _fill_short_gaps(std)


def bin_1hz(df: pd.DataFrame, n_bins: int) -> np.ndarray:
    cols = [c for c in df.columns if c != "t"]
    b = np.floor(df["t"].to_numpy()).astype(int)
    keep = (b >= 0) & (b < n_bins)
    mean = df.loc[keep, cols].groupby(b[keep]).mean().reindex(range(n_bins)).to_numpy(dtype=float, copy=True)
    return _fill_short_gaps(mean)


def interp_sparse_log(df: pd.DataFrame, col: str, grid: np.ndarray, max_dist_s: float = 10.0) -> np.ndarray:
    d = df.dropna(subset=[col])
    d = d[d[col] > 0]
    if len(d) < 2:
        return np.full(len(grid), np.nan)
    t, y = d["t"].to_numpy(), np.log10(d[col].to_numpy())
    centre = grid + 0.5
    out = np.interp(centre, t, y)
    idx = np.clip(np.searchsorted(t, centre), 1, len(t) - 1)
    dist = np.minimum(np.abs(centre - t[idx - 1]), np.abs(t[idx] - centre))
    out[dist > max_dist_s] = np.nan
    return out


# ---------------------------------------------------------------- one session


def load_session(folder: Path, duration_s: int | None = None) -> SessionData:
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    raw = {name: pd.read_parquet(folder / f"{name}.parquet")
           for name in ("cell_voltage", "current", "temperature", "insulation")}
    n = duration_s or int(np.floor(raw["cell_voltage"]["t"].max())) + 1
    n = min(n, C.SESSION_S) if duration_s is None else n
    grid = np.arange(n, dtype=float)

    report = {}
    cv, report["cell_voltage"] = clean_stream(raw["cell_voltage"], C.VOLTAGE_RANGE, C.INVALID_VOLTAGE)
    cu, report["current"] = clean_stream(raw["current"], C.CURRENT_RANGE)
    te, report["temperature"] = clean_stream(raw["temperature"], C.TEMP_RANGE)
    iso, report["insulation"] = clean_stream(raw["insulation"], (1e3, 1e9))

    v, v_std = bin_10hz(cv, n)
    i_mean, i_std = bin_10hz(cu, n)
    temp = bin_1hz(te, n)
    log_r = interp_sparse_log(iso, "r_iso_ohm", grid)

    report["missing_after_sync"] = {
        "cell_voltage": float(np.isnan(v).mean()),
        "current": float(np.isnan(i_mean).mean()),
        "temperature": float(np.isnan(temp).mean()),
        "insulation": float(np.isnan(log_r).mean()),
    }
    report["injected"] = meta["injected_errors"]
    return SessionData(meta["session"], meta["kind"], grid, i_mean[:, 0], i_std[:, 0],
                       v, v_std, temp, log_r, meta["fault"], report)


def list_sessions(raw_dir: Path) -> list[Path]:
    return sorted(Path(raw_dir).glob("session_*"))
