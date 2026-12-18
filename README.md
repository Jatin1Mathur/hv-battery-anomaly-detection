# HV Battery Anomaly Detection: Early Warning on Cell Sensor Data

![ci](https://github.com/Jatin1Mathur/hv-battery-anomaly-detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%20|%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM%20autoencoder-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Finds faults in a high-voltage battery from its sensor data **before they
become failures**: cell voltages, temperatures, pack current and insulation
resistance, logged on the test bench and on track.

**Raw logs in -> clean, synchronised signals -> three anomaly detectors ->
alarms with channel and delay -> a dashboard for the battery engineers.**

Study guide (physics, every method, interview questions, exercises): **[LEARNING.md](LEARNING.md)**

> **About the data.** The pack, its sensors and its faults are **simulated**
> (`src/hvbad/simulate.py`): a 96-cell series pack with an equivalent-circuit
> and thermal model, cell-to-cell spread and ageing from session to session,
> with values in the range of a high-power NMC pack. It is not data from any
> real car. Because every fault and every data error is injected on purpose,
> the pipeline can be scored exactly. The numbers show what each method finds
> under these conditions, not how it would perform on a real car.

## Results

120 sessions of 20 min (about 70 % track, 30 % bench), split **by time**
because the pack ages: the first 48 for training (normal sessions only), the
next 24 for alarm thresholds, the last 48 for the test.
Test: **24 fault events** (4 of each type) and **9.9 h of normal operation**.

| Detector | Faults detected (test) | False alarms per hour | Median detection delay |
|---|---|---|---|
| **Robust z-score (median / MAD)** | **21 / 24 (88 %)** | **1.1** | **16 s** |
| LSTM autoencoder (PyTorch) | 21 / 24 (88 %) | 1.8 | 24 s |
| Isolation Forest (scikit-learn) | 18 / 24 (75 %) | 1.8 | 26 s |

Thresholds are set on the validation sessions only (just above the highest
score in normal operation) and applied once to the test sessions.

![Operating curve](reports/operating_curve.png)

**By fault type** (detected / 4, median delay after onset):

| Fault | Robust z | LSTM autoencoder | Isolation Forest |
|---|---|---|---|
| Contact resistance (weld / busbar) | 4, 12 s | 4, 9 s | 2, 65 s |
| Stuck voltage sensor | 4, 10 s | 4, 10 s | 4, 12 s |
| Cooling fault (one module) | 4, 27 s | 4, 41 s | 4, 40 s |
| Insulation fault (HV to chassis) | 4, 21 s | 4, 29 s | 4, 19 s |
| Voltage sensor drift (1-6 mV/min) | 4, 168 s | 4, 168 s | 3, 180 s |
| Soft internal short (3-30 Ohm) | 1, 426 s | 1, 436 s | 1, 366 s |

![Detection by fault](reports/detection_by_fault.png)

### What the numbers show

- **Simple robust statistics match the deep model.** Both reach 21/24. The
  features already encode the physics (compare each cell with the pack, and
  with its own first minutes), so the autoencoder has little left to learn.
  Its advantage is that it works on residual sequences without hand-made
  features, which matters when new signals are added.
- **The thresholds from validation are conservative.** On the test sessions,
  the autoencoder still finds 20 of 24 faults with no false alarm at all
  (robust z: 19), and both reach 21 of 24 at 0.2-0.3 false alarms per hour
  (operating curve). The team
  chooses that trade-off; the model does not.
- **Isolation Forest saturates.** Its score is bounded, so a weld that is
  already failing and a mild outlier score about the same. It misses half the
  contact faults.
- **Soft internal shorts are the hard case.** A 15-20 Ohm short drains about
  0.2 A; in 20 minutes it moves a 10 Ah cell by about 1 mV. No method can see
  that within one session. This needs tracking each cell's self-discharge
  **across sessions** (next step).
- **Two bugs that the evaluation found.** (1) The resistance estimate was
  guessed during bench rest periods, which caused hundreds of false alarms on
  bench sessions; it is now held when the current does not vary enough.
  (2) The first autoencoder raised false alarms on the most aged sessions;
  feeding it residuals against each session's own baseline made ageing cancel.

![Fault examples](reports/fault_examples.png)

*Left: the raw signal (grey = other cells). Right: robust z-score of the
faulty channel (blue) vs. the highest other channel (grey) and the threshold.
Dotted line = fault onset.*

## Data pipeline

| Stream | Rate | Channels |
|---|---|---|
| Cell voltages (BMS) | 10 Hz | 96 |
| Pack current | 10 Hz | 1 |
| Cell temperatures | 1 Hz | 24 (one per 4 cells) |
| Insulation resistance | every 5 s | 1 |

Each logger has its own start offset and timestamp jitter. The pipeline
(`pipeline.py`) cleans each stream and puts everything on one 1 Hz time
base (mean and in-second standard deviation; gaps up to 3 s interpolated,
longer gaps stay missing). Every injected data error is found (all 120
sessions):

| Data error | Injected | Found |
|---|---|---|
| Duplicate frames (all streams) | 9,002 | 9,002 |
| BMS "no value" code 6.5535 V | 27,343 | 27,343 |
| Temperature open-circuit code (-40 degC) | 1,710 | 1,710 |
| NaN values | 14,278 | 14,278 |
| Dropped frames (CAN loss) | 11,134 | bridged if <= 3 s, else left missing |

## Methods

| Step | What | Code |
|---|---|---|
| Simulation | 1-RC equivalent circuit per cell, coulomb counting, lumped thermal model with neighbour conduction, insulation resistance; track laps (deployment + regen) and bench pulse tests; 6 fault types | `simulate.py` |
| Features | voltage deviation from pack median; rolling regression `dev = a + b * I` per cell (offset, resistance); change against each session's first minutes; 5-min offset trend; noise drop (frozen sensors); temperature deviation and slope; insulation change and slope | `features.py` |
| Detectors | robust z-score (median / MAD); Isolation Forest; LSTM autoencoder on 60 s windows; optional **Chronos-Bolt** foundation model (zero-shot forecast error) | `detectors.py`, `chronos_detector.py` |
| Alarms | score every 5 s, 2 in a row above threshold, merged within 60 s; one threshold per detector and channel group from validation | `evaluate.py` |
| Evaluation | event-level: detected on an affected channel after onset, delay, false alarms per hour; time-ordered train / validation / test | `evaluate.py`, `run.py` |
| Dashboard | Streamlit + Plotly: alarm list, score heat map per cell over time, raw signals behind each alarm | `app/dashboard.py` |
| Quality | 21 pytest tests (pipeline finds every injected error, physics, features, detectors, alarm logic), ruff, GitHub Actions with a smoke run | `tests/` |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU is enough
pip install -e ".[dev,dashboard]"

hvbad-run                         # generates data/raw (about 1 min), trains, evaluates, writes reports/ (about 5 min on 2 cores)
pytest -q
streamlit run app/dashboard.py

hvbad-run --with-chronos          # adds Chronos-Bolt; needs `pip install chronos-forecasting` and huggingface.co
```

## Project layout

```
src/hvbad/
  config.py            pack layout, sensor rates, fault catalogue, split sizes
  simulate.py          pack physics, sensors, faults, data errors -> raw parquet logs
  pipeline.py          import, clean, synchronise -> SessionData on a 1 Hz grid
  features.py          per-channel features and autoencoder inputs
  detectors.py         robust z-score, Isolation Forest, LSTM autoencoder
  chronos_detector.py  zero-shot foundation-model detector (optional)
  evaluate.py          alarms, thresholds, event metrics
  run.py               end-to-end experiment (CLI: hvbad-run)
  plots.py             report figures
app/dashboard.py       Streamlit dashboard
tests/                 pytest
reports/               results.json and figures from the last full run
LEARNING.md            study guide
```

## Limitations and next steps

- **Simulated data.** The first thing to do with real data: check the
  cell-to-cell spread and noise of normal operation against the simulation,
  then re-tune thresholds on real bench runs.
- **Soft shorts across sessions**: track each cell's voltage after every rest
  period over days; a self-discharge trend is visible long before one
  session shows it.
- **Live use**: the features are causal (only past data), so the same code can
  run on a stream; the next step is a rolling buffer and a latency budget.
- **Chronos-Bolt**: the adapter is tested with a fake forecaster; the real
  model needs a run with internet access (`--with-chronos`).
- 4 events per fault type in the test set: per-type rates are indicative, the
  pooled numbers are more reliable.

## License

MIT.
