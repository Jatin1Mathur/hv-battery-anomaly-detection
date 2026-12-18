"""Report figures (static PNG, light background)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config as C  # noqa: E402
from . import evaluate as E  # noqa: E402
from . import features as F  # noqa: E402
from .pipeline import load_session  # noqa: E402

# categorical slots 1-3 of the validated default palette (all pairs pass CVD checks)
COLORS = {"robust_z": "#257de0", "isolation_forest": "#f47230", "lstm_autoencoder": "#00b894",
          "chronos": "#6a4ce2"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SHORT = {"robust_z": "Robust z (MAD)", "isolation_forest": "Isolation Forest",
         "lstm_autoencoder": "LSTM autoencoder", "chronos": "Chronos (zero-shot)"}
FAULT_LABEL = {
    "internal_short": "Internal short", "contact_resistance": "Contact resistance",
    "voltage_sensor_drift": "Voltage sensor drift", "stuck_voltage_sensor": "Stuck voltage sensor",
    "cooling_fault": "Cooling fault", "insulation_fault": "Insulation fault",
}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def operating_curve(results: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    _style(ax)
    for key, d in results["detectors"].items():
        c = d["operating_curve"]
        x = [p["false_alarms_per_hour"] for p in c]
        y = [100 * p["detection_rate"] for p in c]
        ax.plot(x, y, color=COLORS[key], linewidth=2, label=SHORT[key])
        t = d["test"]
        ax.plot(t["false_alarms_per_hour"], 100 * t["detection_rate"], "o", color=COLORS[key],
                markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 102)
    ax.set_xlabel("False alarms per hour of normal operation (test)", color=INK2, fontsize=9)
    ax.set_ylabel("Fault events detected (%)", color=INK2, fontsize=9)
    ax.set_title("Detection vs. false alarms on the test sessions (dot = threshold set on validation)",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def detection_by_fault(results: dict, out: Path) -> None:
    keys = list(results["detectors"])
    kinds = list(C.FAULT_TYPES)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    h = 0.8 / len(keys)
    for i, key in enumerate(keys):
        bf = results["detectors"][key]["test"]["by_fault"]
        vals = [100 * bf[k]["detected"] / max(1, bf[k]["events"]) for k in kinds]
        ys = np.arange(len(kinds)) + (i - (len(keys) - 1) / 2) * h
        ax.barh(ys, vals, height=h - 0.03, color=COLORS[key], label=SHORT[key])
    ax.set_yticks(range(len(kinds)))
    n = results["detectors"][keys[0]]["test"]["by_fault"]
    ax.set_yticklabels([f"{FAULT_LABEL[k]} (n={n[k]['events']})" for k in kinds], color=INK, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Detected on the test sessions (%)", color=INK2, fontsize=9)
    ax.set_title("Detection rate by fault type", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.4, -0.14), ncol=4)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fault_examples(raw_dir: Path, results: dict, scores: np.lib.npyio.NpzFile, out: Path,
                   key: str = "robust_z") -> None:
    """For one test session per fault type: the raw signal and the anomaly score."""
    sessions = results["detectors"][key]["test_sessions"]
    thr = results["detectors"][key]["thresholds"]
    picks = {}
    for s in sessions:
        k = s["fault_kind"]
        if k and k not in picks and s["detected"]:
            picks[k] = s["session"]
    kinds = [k for k in C.FAULT_TYPES if k in picks]
    if not kinds:
        return
    fig, axes = plt.subplots(len(kinds), 2, figsize=(11, 2.1 * len(kinds)), dpi=130)
    axes = np.atleast_2d(axes)
    for row, kind in zip(axes, kinds):
        sess = load_session(Path(raw_dir) / f"session_{picks[kind]:03d}")
        fault = sess.fault
        g, ch = fault["group"], fault["channels"][0]
        t = sess.t
        ax = row[0]
        _style(ax)
        if g == "cell":
            dev = (sess.v - np.nanmedian(sess.v, axis=1, keepdims=True)) * 1e3
            lo, hi = np.nanpercentile(dev, [1, 99], axis=1)
            ax.fill_between(t, lo, hi, color=GRID, label="other cells (1-99 %)")
            ax.plot(t, dev[:, ch], color=INK, linewidth=0.8, label=f"cell {ch}")
            ax.set_ylabel("V - pack median (mV)", color=INK2, fontsize=8)
        elif g == "temp":
            dev = sess.temp - np.nanmedian(sess.temp, axis=1, keepdims=True)
            lo, hi = np.nanmin(dev, axis=1), np.nanmax(dev, axis=1)
            ax.fill_between(t, lo, hi, color=GRID, label="all sensors")
            ax.plot(t, dev[:, ch], color=INK, linewidth=1, label=f"sensor {ch}")
            ax.set_ylabel("T - median (K)", color=INK2, fontsize=8)
        else:
            ax.plot(t, 10 ** sess.log_r_iso / 1e6, color=INK, linewidth=1, label="R_iso")
            ax.set_yscale("log")
            ax.set_ylabel("R_iso (MOhm)", color=INK2, fontsize=8)
        ax.axvline(fault["onset_s"], color=INK2, linestyle=":", linewidth=1)
        ax.set_title(f"{FAULT_LABEL[kind]}: session {picks[kind]} ({sess.kind})",
                     color=INK, fontsize=9, loc="left")
        ax.legend(frameon=False, fontsize=7, loc="best")

        ax = row[1]
        _style(ax)
        sc = scores[f"{key}__{picks[kind]}__{g}"]
        st = np.arange(F.FIRST_SCORED_S, sess.n, E.STRIDE_S)[:len(sc)]
        others = np.delete(sc, fault["channels"], axis=1) if sc.shape[1] > 1 else None
        if others is not None:
            ax.plot(st, np.nanmax(others, axis=1), color=AXIS, linewidth=1, label="max of other channels")
        ax.plot(st, sc[:, ch], color=COLORS[key], linewidth=2, label=f"faulty channel ({ch})")
        ax.axhline(thr[g], color=INK2, linestyle="--", linewidth=1, label="threshold")
        ax.axvline(fault["onset_s"], color=INK2, linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_ylabel(f"{SHORT[key]} score", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="best")
    for ax in axes[-1]:
        ax.set_xlabel("time in session (s); dotted line = fault onset", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def make_all(raw_dir: Path, out_dir: Path) -> None:
    results = json.loads((out_dir / "results.json").read_text())
    scores = np.load(out_dir / "test_scores.npz")
    operating_curve(results, out_dir / "operating_curve.png")
    detection_by_fault(results, out_dir / "detection_by_fault.png")
    fault_examples(raw_dir, results, scores, out_dir / "fault_examples.png")
