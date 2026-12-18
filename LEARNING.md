# Study guide: HV battery anomaly detection

Work through this file top to bottom. Each section explains one idea, points
to the code, and ends with questions to answer **in your own words** (out
loud, as in an interview). If you cannot answer one, reread the code.

---

## 1. The battery in 10 minutes

A high-voltage pack is many cells **in series**: 96 here, about 350 V. The
same current flows through every cell, so cells differ only in their own
properties: capacity, resistance, temperature, and any fault they have.

**Equivalent circuit (1-RC model)**, `simulate.py::simulate_physics`:

    V_terminal = OCV(SOC) - I * R0 - v1
    dv1/dt     = -v1 / (R1 C1) + I / C1
    dSOC/dt    = -(I + I_short) / capacity

* `OCV(SOC)`: open-circuit voltage, a curve from about 3.0 V (empty) to 4.2 V (full)
* `R0`: ohmic resistance (instant voltage drop when current flows)
* `R1, C1`: slow polarisation (the voltage keeps relaxing for ~20 s after a pulse)
* sign convention: `I > 0` is discharge (deployment), `I < 0` is charge (regen)

**Heat**: `I^2 R0` (Joule heat) plus the RC branch, removed by the coolant
(`h * (T - T_coolant)`) and shared with neighbouring cells.

**Insulation resistance** (`R_iso`): resistance between the HV system and the
chassis. Megaohms when healthy. If it drops (coolant leak, damaged cable),
someone touching the car can get a shock. That is why every HV car has an
insulation monitoring device (IMD).

Questions
- Why does a cell with higher R0 show a *lower* voltage under discharge and a *higher* one under regen?
- Why do all 96 cells see the same current, but not the same voltage?
- What happens to the voltage of a cell with 2 % less capacity during a long discharge?

---

## 2. The six faults (`config.py`, `simulate.py::draw_fault`)

| Fault | What physically happens | Where it shows |
|---|---|---|
| Internal short (soft) | a small resistor inside the cell drains it and makes heat | voltage slowly falls vs. the others; slightly warmer |
| Contact resistance | a weld or busbar degrades, resistance goes up | larger voltage drop **only under load** |
| Voltage sensor drift | the measurement, not the cell, slowly drifts | voltage offset grows linearly, current-independent |
| Stuck voltage sensor | the measurement freezes at one value | channel stops moving, no noise |
| Cooling fault | one module loses cooling (blocked channel, pump) | its temperature sensors rise |
| Insulation fault | HV-to-chassis resistance drops | R_iso falls by decades |

Two are **sensor** faults (the cell is fine, the measurement is wrong). In a
real car that distinction matters: a sensor fault means "don't trust this
channel"; a cell fault can mean "stop the car".

Questions
- How could you tell a drifting sensor from a soft short using only voltage? (Hint: what does a short do to temperature?)
- Why is a stuck sensor dangerous even though the cell itself is healthy?

---

## 3. Data pipeline: import, clean, synchronise (`pipeline.py`)

Real logs are messy. Each logger here has its own rate, its own start time,
timestamp jitter and errors:

| Problem | Rule |
|---|---|
| exact duplicate frames | drop |
| BMS "no value" code `6.5535 V` (= 0xFFFF x 0.1 mV) | NaN |
| value outside the sensor range (e.g. -40 degC = open circuit) | NaN |
| two different frames with the same timestamp | keep the last |
| dropouts (lost CAN frames) | a second with < 3 samples is missing; gaps <= 3 s interpolated, longer gaps stay NaN |
| different rates (10 Hz, 1 Hz, 0.2 Hz) | resample everything to one 1 Hz grid |

**Never invent data.** Long gaps stay NaN and the detectors skip them.

The generator records what it injected, the pipeline records what it found,
and the test `test_every_injected_error_is_found` checks they are equal.

From 10 Hz to 1 Hz, the pipeline keeps the **mean** and also the
**standard deviation** inside each second. The standard deviation is what
finds the frozen sensor: a stuck channel has zero spread.

Questions
- Why not just forward-fill every gap?
- Why interpolate the insulation resistance in log space?
- What would go wrong if you resampled each stream on its own grid and then joined on the index?

---

## 4. Features: compare with the pack, compare with yourself (`features.py`)

**Compare with the pack.** At every second, subtract the pack median
voltage. Load, SOC, temperature and ageing are common to all cells and
cancel. What is left is the cell's *own* behaviour.

**Compare with yourself.** Seconds 60-180 of each session are the reference
(baseline). A slow fault shows as a change against it.

**Residual model.** Over a rolling 60 s window, per cell:

    deviation_c(t) = a_c + b_c * I(t)

* `b` = extra resistance vs. the pack (mOhm). Contact fault: `b` jumps.
* `a` = offset at zero current (mV). Short or drift: `a` moves.
* When the current hardly changes (bench rest), `b` cannot be estimated, so
  the last good value is held (`MIN_CURRENT_VAR`). The first version guessed
  instead, and it caused hundreds of false alarms on bench sessions.

Cell features: offset change, offset trend (5 min), resistance vs. pack,
resistance change, noise drop. Temperature: deviation change and slope.
Insulation: change in log10 R and slope.

Questions
- Why the *median* and not the mean of the pack?
- A cell has 4 % higher R0 from the factory. Is that an anomaly? Which feature ignores it and which does not?
- Why can't the absolute insulation level be a feature here? (`iso_features` docstring)

---

## 5. Three detectors (`detectors.py`)

All three are **unsupervised**: trained on normal sessions only, never on
fault labels. Real faults are rare and each one looks a bit different, so a
model that learns "normal" generalises better than a classifier of the six
faults you happen to know.

**Robust z-score.** For each feature: `z = (x - median) / (1.4826 * MAD)`.
MAD is the median absolute deviation, and 1.4826 makes it equal sigma for a
normal distribution. Median and MAD ignore outliers, mean and std do not.
Score = largest |z| over the features. Features that are 0 most of the time
(noise drop) have MAD = 0, so the scale falls back to the 1st-99th
percentile spread.

**Isolation Forest.** Random trees split the feature space at random
points. Anomalies are isolated in few splits (short path); normal points
need many. Score = average path length, inverted.
Weakness seen here: the score **saturates**. Beyond a certain distance,
every point is isolated in about the same number of splits, so a huge
fault and a mild outlier score about the same.

**LSTM autoencoder (PyTorch).** Input: 60 s windows of (residual,
current, noise drop). Encoder LSTM -> 8-number summary -> decoder LSTM ->
reconstruction. Trained to reproduce normal windows; a window it has never
seen anything like is reconstructed badly. Score = mean squared error.
The residual removes the session's own baseline model, so pack ageing
cancels. Without that, the first version raised false alarms on the most
aged sessions.

**Chronos-Bolt (`chronos_detector.py`, optional).** A time-series
foundation model forecasts the next 5 s of each channel from the previous
120 s, zero-shot. Score = forecast error divided by the forecast band
(q90 - q10). Needs huggingface.co to download the weights: `hvbad-run --with-chronos`.

Questions
- Why does the autoencoder need a bottleneck? What happens if latent size = input size?
- Why is Isolation Forest's score bounded, and why does that matter for a threshold?
- When would you pick the robust z-score over a neural network in a race car?

---

## 6. Evaluation without fooling yourself (`evaluate.py`, `run.py`)

**Split by time.** Sessions are numbered in the order they were driven and
the pack ages from one to the next. Train = first 48, validation = next 24,
test = last 48. A random split would put tomorrow's data in training.

**Alarm logic.** Score every 5 s. An alarm needs 2 scores in a row above the
threshold (debounce). Alarms on the same channel less than 60 s apart are
one event.

**Threshold.** Per detector and channel group: just above the highest
normal score in **validation**, so validation has zero false alarms by
construction. The **test** set then shows whether that holds on data the
threshold never saw. The test set is used once and never for tuning.

**Event metrics, not point metrics.** An engineer cares about "was the fault
caught, how fast, and how often did the system cry wolf":

* detection rate: faults with an alarm on an affected channel after onset
* detection delay: first such alarm minus onset
* false alarms per hour of normal operation

**Operating curve** (`reports/operating_curve.png`): scale all thresholds
up and down together and see the trade-off between catching faults and false
alarms. In the car, the team picks the point; the model does not.

Questions
- Why is accuracy per second a bad metric here?
- A detector catches 100 % of faults with 5 false alarms per hour. Usable on track? On the bench?
- Why count an alarm on the temperature sensor next to a shorted cell as a detection?

---

## 7. What the results say (see README)

* Contact resistance, stuck sensor, cooling and insulation faults are caught
  by every method within seconds to a minute.
* Sensor drift is caught, but late: a few mV/min takes minutes to stand out.
* **Soft internal shorts are mostly missed.** A 15-20 Ohm short drains about
  0.2 A; in 20 minutes that moves a 10 Ah cell by about 1 mV. No method can
  see that inside one session. Real systems track a cell's self-discharge
  **across sessions** (e.g. voltage after every rest period); that is the
  natural next step.
* The simple robust statistics are as good as the LSTM autoencoder here,
  because the features already encode the physics. The autoencoder's value
  is that it needs less hand-made feature work for new signals.

---

## 8. Interview questions

1. Walk me through your pipeline from raw CAN logs to an alarm.
2. How did you avoid data leakage? Why not a random split?
3. How did you choose the threshold, and how would you choose it in the car?
4. Your detector raises 1 false alarm per hour. Is that good?
5. Why did you start with statistics before deep learning?
6. How would you handle a sensor fault vs. a cell fault differently?
7. What changes when this runs live on race data (latency, missing data, compute)?
8. Your data is simulated. What would you check first on real test-bench data?
9. How would you detect a soft internal short that takes hours to show?
10. How would you use a foundation model like Chronos here, and what is its risk?

---

## 9. Exercises (do them, then talk about them)

1. Change `DEBOUNCE` to 1 and 3. What happens to false alarms and delay?
2. Train the autoencoder on *all* training sessions, including faulty ones. What happens?
3. Replace the time-based split with a random split. Do the numbers get better? Why is that a lie?
4. Add a "slow current sensor offset" fault. Which detector catches it, and why might none?
5. Run `hvbad-run --with-chronos` on your laptop and add its row to the README table.
