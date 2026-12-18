"""From anomaly scores to alarms, and from alarms to the numbers that matter.

Alarm logic (same for every detector):
  * scores are computed every ``STRIDE_S`` seconds
  * an alarm needs ``DEBOUNCE`` consecutive scores above the threshold
    (one noisy sample never raises an alarm)
  * alarms on the same channel less than ``MERGE_S`` apart are one event

Thresholds: one per detector and channel group, set on the validation
sessions just above the highest debounced score seen in normal operation,
so validation has zero false alarms by construction. The test sessions then show whether
that holds on data the thresholds have never seen.

Scoring an event:
  * **detected**: an alarm on a channel the fault really affects, at or
    after its onset (a short in cell 17 may be found on cell 17's voltage
    or on the temperature sensor of cells 16-19)
  * **detection delay**: first such alarm minus onset
  * **false alarm**: every other alarm event, before onset or on an
    unaffected channel
  * **false alarms per hour**: false alarm events / hours of scored operation
    that are not after a fault onset
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C

STRIDE_S = 5
DEBOUNCE = 2
MERGE_S = 60


def related_channels(fault: dict | None) -> set[tuple[str, int]]:
    if not fault:
        return set()
    if fault["group"] == "cell":
        c = fault["channels"][0]
        return {("cell", c), ("temp", c // C.CELLS_PER_TEMP)}
    return {(fault["group"], ch) for ch in fault["channels"]}


def debounced(score: np.ndarray, k: int = DEBOUNCE) -> np.ndarray:
    """Minimum of the last k scores: above threshold only if k in a row are."""
    out = score.copy()
    for j in range(1, k):
        shifted = np.full_like(score, np.nan)
        shifted[j:] = score[:-j]
        out = np.minimum(out, shifted)   # NaN (missing data) breaks a run
    return out


def alarm_events(score: np.ndarray, times: np.ndarray, thr: float) -> list[tuple[int, float]]:
    """(channel, start time) of every alarm event in a (K, C) score array."""
    d = debounced(score)
    events = []
    above = np.nan_to_num(d, nan=-np.inf) >= thr
    for c in np.flatnonzero(above.any(axis=0)):
        ts = times[above[:, c]]
        starts = ts[np.r_[True, np.diff(ts) > MERGE_S]]
        events += [(int(c), float(t)) for t in starts]
    return events


def normal_mask(times: np.ndarray, fault: dict | None) -> np.ndarray:
    return np.ones(len(times), bool) if not fault else times < fault["onset_s"]


def choose_threshold(val_scores: list[np.ndarray], val_times: list[np.ndarray],
                     val_faults: list[dict | None]) -> float:
    worst = -np.inf
    for s, t, f in zip(val_scores, val_times, val_faults):
        d = debounced(s)[normal_mask(t, f)]
        if np.isfinite(d).any():
            worst = max(worst, np.nanmax(d))
    return float(np.nextafter(worst, np.inf))


def normal_level(val_scores: list[np.ndarray], val_times: list[np.ndarray],
                 val_faults: list[dict | None]) -> float:
    """Median debounced score in normal operation: the 'zero point' of a threshold sweep."""
    vals = [debounced(s)[normal_mask(t, f)].ravel() for s, t, f in zip(val_scores, val_times, val_faults)]
    v = np.concatenate(vals)
    return float(np.nanmedian(v))


def sweep(thr: float, level: float, factor: float) -> float:
    """Move a threshold towards (factor < 1) or away from (factor > 1) the normal level.

    Works for any score scale, including bounded ones like Isolation Forest."""
    return level + factor * (thr - level)


@dataclass
class SessionResult:
    session: int
    fault_kind: str | None
    detected: bool | None
    delay_s: float | None
    false_alarms: int
    normal_hours: float


def evaluate_session(scores: dict[str, np.ndarray], times: np.ndarray, thresholds: dict[str, float],
                     fault: dict | None, session: int) -> SessionResult:
    rel = related_channels(fault)
    onset = fault["onset_s"] if fault else np.inf
    first_hit, fa = np.inf, 0
    for g, s in scores.items():
        for c, t in alarm_events(s, times, thresholds[g]):
            if (g, c) in rel and t >= onset:
                first_hit = min(first_hit, t)
            else:
                fa += 1
    hours = float(normal_mask(times, fault).sum() * STRIDE_S / 3600)
    if fault:
        hit = np.isfinite(first_hit)
        return SessionResult(session, fault["kind"], bool(hit), float(first_hit - onset) if hit else None, fa, hours)
    return SessionResult(session, None, None, None, fa, hours)


def summarise(results: list[SessionResult]) -> dict:
    faults = [r for r in results if r.fault_kind]
    hours = sum(r.normal_hours for r in results)
    fa = sum(r.false_alarms for r in results)
    delays = [r.delay_s for r in faults if r.detected]
    by_kind = {}
    for k in C.FAULT_TYPES:
        rs = [r for r in faults if r.fault_kind == k]
        d = [r.delay_s for r in rs if r.detected]
        by_kind[k] = {"events": len(rs), "detected": sum(r.detected for r in rs),
                      "median_delay_s": float(np.median(d)) if d else None}
    return {
        "fault_events": len(faults),
        "detected": sum(r.detected for r in faults),
        "detection_rate": sum(r.detected for r in faults) / max(1, len(faults)),
        "false_alarms": fa,
        "normal_hours": round(hours, 2),
        "false_alarms_per_hour": fa / hours if hours else float("nan"),
        "median_delay_s": float(np.median(delays)) if delays else None,
        "by_fault": by_kind,
    }
