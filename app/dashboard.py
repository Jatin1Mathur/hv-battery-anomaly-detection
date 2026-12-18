"""Battery anomaly dashboard for the battery team.

    pip install -e ".[dashboard]"
    hvbad-run                       # writes reports/ (scores + thresholds)
    streamlit run app/dashboard.py

Pick a test session and a detector:
  * alarms with time, channel and delay after onset
  * heat map: anomaly score of every cell over time (score / threshold)
  * the raw signals behind the selected channel, so every alarm can be checked
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvbad import config as C  # noqa: E402
from hvbad import evaluate as E  # noqa: E402
from hvbad import features as F  # noqa: E402
from hvbad.pipeline import load_session  # noqa: E402

REPORTS = ROOT / "reports"
RAW = ROOT / "data" / "raw"
LABELS = {"robust_z": "Robust z-score (MAD)", "isolation_forest": "Isolation Forest",
          "lstm_autoencoder": "LSTM autoencoder", "chronos": "Chronos (zero-shot)"}

st.set_page_config(page_title="HV battery anomaly detection", layout="wide")


@st.cache_data
def load_results():
    return json.loads((REPORTS / "results.json").read_text()), dict(np.load(REPORTS / "test_scores.npz"))


@st.cache_data
def session(sid: int):
    return load_session(RAW / f"session_{sid:03d}")


if not (REPORTS / "results.json").exists():
    st.error("No results yet. Run `hvbad-run` first.")
    st.stop()

results, scores = load_results()
dets = list(results["detectors"])

st.title("HV battery anomaly detection")
c1, c2, c3 = st.columns([1, 1, 2])
key = c1.selectbox("Detector", dets, format_func=lambda k: LABELS.get(k, k))
sessions = results["detectors"][key]["test_sessions"]
kinds = {x["session"]: x["fault_kind"] or "normal" for x in sessions}
sid = c2.selectbox("Test session", list(kinds), format_func=lambda s: f"{s}: {kinds[s]}")
summary = results["detectors"][key]["test"]
c3.metric("Test: faults detected / false alarms per hour",
          f"{summary['detected']}/{summary['fault_events']}  |  {summary['false_alarms_per_hour']:.2f} /h")

s = session(sid)
thr = results["detectors"][key]["thresholds"]
times = np.arange(F.FIRST_SCORED_S, s.n, E.STRIDE_S)
sc = {g: scores[f"{key}__{sid}__{g}"] for g in C.GROUPS}
fault = s.fault
related = E.related_channels(fault)

# ---------------------------------------------------------------- alarms
rows = []
for g in C.GROUPS:
    for ch, t in E.alarm_events(sc[g], times, thr[g]):
        hit = (g, ch) in related and fault and t >= fault["onset_s"]
        rows.append({"time (s)": t, "group": g, "channel": ch,
                     "verdict": "detection" if hit else "false alarm",
                     "delay after onset (s)": round(t - fault["onset_s"]) if hit else None})
st.subheader("Alarms")
if fault:
    st.caption(f"Injected fault: **{fault['kind']}** on {fault['group']} channel(s) {fault['channels']} "
               f"at {fault['onset_s']:.0f} s ({s.kind} session)")
else:
    st.caption(f"Normal {s.kind} session: every alarm here is a false alarm")
st.dataframe(rows or [{"time (s)": "-", "group": "-", "channel": "-", "verdict": "no alarm"}],
             width="stretch", hide_index=True)

# ---------------------------------------------------------------- heat map
group = st.radio("Channel group", C.GROUPS, horizontal=True,
                 index=C.GROUPS.index(fault["group"]) if fault else 0)
z = sc[group] / thr[group]
fig = go.Figure(go.Heatmap(z=z.T, x=times, y=list(range(z.shape[1])), zmin=0, zmax=2,
                           colorscale=[[0, "#ffffff"], [0.5, "#9ec5f0"], [0.5, "#f8c9a8"], [1, "#c94f10"]],
                           colorbar=dict(title="score / threshold"),
                           hovertemplate="t=%{x}s, channel %{y}: %{z:.2f}x threshold<extra></extra>"))
if fault:
    fig.add_vline(x=fault["onset_s"], line_dash="dot", line_color="#666666")
fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                  xaxis_title="time in session (s)", yaxis_title=f"{group} channel")
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- raw signals
default_ch = fault["channels"][0] if fault and fault["group"] == group else int(np.nanargmax(np.nanmax(z, axis=0)))
ch = st.number_input("Channel to inspect", 0, z.shape[1] - 1, default_ch)
fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05)
if group == "cell":
    dev = (s.v - np.nanmedian(s.v, axis=1, keepdims=True)) * 1e3
    lo, hi = np.nanpercentile(dev, [1, 99], axis=1)
    fig2.add_scatter(x=s.t, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip", row=1, col=1)
    fig2.add_scatter(x=s.t, y=lo, fill="tonexty", fillcolor="#e7e7e7", line=dict(width=0),
                     name="other cells 1-99 %", row=1, col=1)
    fig2.add_scatter(x=s.t, y=dev[:, ch], line=dict(color="#191919", width=1), name=f"cell {ch}", row=1, col=1)
    ytitle = "cell voltage - pack median (mV)"
elif group == "temp":
    dev = s.temp - np.nanmedian(s.temp, axis=1, keepdims=True)
    fig2.add_scatter(x=s.t, y=dev[:, ch], line=dict(color="#191919", width=1.5), name=f"sensor {ch}", row=1, col=1)
    ytitle = "temperature - pack median (K)"
else:
    fig2.add_scatter(x=s.t, y=10 ** s.log_r_iso / 1e6, line=dict(color="#191919", width=1.5), name="R_iso",
                     row=1, col=1)
    fig2.update_yaxes(type="log", row=1, col=1)
    ytitle = "insulation resistance (MOhm)"
fig2.add_scatter(x=s.t, y=s.current, line=dict(color="#257de0", width=1), name="pack current", row=2, col=1)
if fault:
    fig2.add_vline(x=fault["onset_s"], line_dash="dot", line_color="#666666")
fig2.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
fig2.update_yaxes(title_text=ytitle, row=1, col=1)
fig2.update_yaxes(title_text="current (A)", row=2, col=1)
fig2.update_xaxes(title_text="time in session (s)", row=2, col=1)
st.plotly_chart(fig2, width="stretch")

with st.expander("Data quality of this session"):
    st.json(s.report)
