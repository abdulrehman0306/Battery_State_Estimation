# Battery State Estimation

**Work in progress.** This page grows stage by stage; the numbers below come from the runs done so far.

A battery management system (BMS) can measure a cell's voltage, current and temperature, but not its state of charge (SOC) or state of health (SOH). It has to estimate them. This project uses real measurements of real lithium-ion cells (LG 18650HG2, 3 Ah) to build a battery model and to compare SOC estimators across temperatures, drive cycles and cell age.

## Data

### LG 18650HG2 drive cycle and characterisation tests (McMaster University)

Kollmeyer, P., Vidal, C., Naguib, M., Skells, M.: *LG 18650HG2 Li-ion Battery Data and Example Deep Neural Network xEV SOC Estimator Script*, Mendeley Data, V3, 2020. DOI [10.17632/cp3473x7xv.3](https://doi.org/10.17632/cp3473x7xv.3). The test files are the same as in DOI [10.17632/b5mj79w5w9.2](https://doi.org/10.17632/b5mj79w5w9.2). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

One new cell, tested in a thermal chamber at -20, -10, 0, 10, 25 and 40 °C: pulse tests (HPPC), slow C/20 discharge, 1C capacity tests, and the drive cycles UDDS, HWFET, LA92, US06 and eight mixed cycles. Drive cycles are logged at 10 samples per second. Before every test the cell is charged at about 24 °C (1C to 4.2 V, then constant voltage until 50 mA) and then brought to the chamber temperature. Each drive cycle runs from full until 95 % of the 1C capacity at that temperature has been taken out.

### Cell ageing data (KIT)

Luh, M., Blank, T.: *Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell*, Scientific Data 11, 1004 (2024), DOI [10.1038/s41597-024-03831-x](https://doi.org/10.1038/s41597-024-03831-x). Data: RADAR4KIT, result data version 2, DOI [10.35097/1969](https://doi.org/10.35097/1969), and from the log data version 2, DOI [10.35097/kww7jv8ajuvchcah](https://doi.org/10.35097/kww7jv8ajuvchcah), the file `cell_log_age_ultracompr.7z` (Stage 6 uses its 2 s logs of 12 cells). Licence of both: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

228 LG INR18650HG2 cells aged under 76 conditions (calendar ageing, cycling, driving profiles at 0 to 40 °C), with regular check-ups: capacity, pulse resistance and impedance (EIS).

### Getting the data

Raw data is not stored in this repository. Download it with:

```
pip install -r requirements.txt
python scripts/download_data.py
```

The LG data downloads automatically (about 120 MB, checksums are checked). The KIT ageing data needs one manual step, because the website asks you to accept its terms of use: `python scripts/download_data.py --ageing-help` prints the steps. The code reads the result files straight from the downloaded archive (`10.35097-1969.tar`, 333 MB, checksums in the archive). Stage 6 also needs one file of the KIT log data (7.1 GB, same manual step, printed by the same command); the code unpacks only the 12 cell logs it uses (about 18 GB) and keeps a compact copy of each.

## Stage 1: data quality and reference SOC

`python scripts/inspect_lg_data.py` checks every LG file; `python scripts/run_stage1.py` and `python scripts/run_stage1_ageing.py` make the tables and plots in [results/stage1](results/stage1).

**Reference SOC.** Every method in this project is judged against a "true" SOC computed from the measured charge:

SOC = 100 % − 100 % × (charge taken out since the last full charge) / reference capacity

- 100 % is the end of the tester's full charge, right before each drive cycle.
- The charge taken out is the tester's own amp-hour counter. It agrees with an integration of the logged current within 8.2 mAh on every usable drive cycle.
- The reference capacity is 2.778 Ah: the charge from a slow C/20 discharge at 25 °C, from full to 2.8 V.

With one fixed capacity, a cold cell hits its voltage limit while charge is still inside. The drive cycles end at about 7 % SOC at 25 °C but at about 44 % at -20 °C. The charge is still in the cell; at -20 °C it just cannot come out at driving currents.

![Capacity against temperature](results/stage1/capacity_by_temperature.png)

![UDDS at 25 °C](results/stage1/udds_25degc.png)

![UDDS at -10 °C](results/stage1/udds_n10degc.png)

**Data quality.** 62 of the 70 drive cycle files are usable. The 8 left out, found by automatic checks:

| Temperature | Cycle | Why it is left out |
|---|---|---|
| -10 °C | Mixed4 | the logger froze for 416 s |
| 10 °C | LA92 | the test restarted several times at the start, with missing values |
| 25 °C | HWFET | the file holds only a 10 minute rest, no drive cycle |
| 40 °C | Mixed4 to Mixed8 | the cell was at about 23 °C, not 40 °C, and each test stopped after 0.19 Ah |

Mixed3 at 0 °C and 10 °C is not in the dataset. Two 1C capacity files (one in the 40 °C folder, one in the 10 °C folder) were run with the cell at about 1 °C, so they are not used as capacities for those temperatures.

**Ageing data.** All 228 cells and 76 test conditions are there (48 calendar, 144 cyclic, 36 profile cells), with 3,999 check-ups between October 2022 and May 2024. Every check-up capacity is a 1 A discharge from 4.2 V to 2.5 V at room temperature. New cells gave 2.899 to 2.944 Ah. State of health here means capacity divided by the same cell's first check-up capacity.

- 3 check-ups (cells P026-1 to P026-3, check-up 11) were logged with the cell at about 2 °C instead of room temperature. They are left out, because the cold lowers the capacity, not the ageing.
- In 24 of the 3,768 steps from one check-up to the next, the capacity went up a little (at most 36 mAh). Nine of them are a side experiment documented by the authors, where cells rested at 10 % SOC and recovered some capacity for a short time.
- 171 cells ended below 80 % state of health; the lowest ended at 32 %. Calendar cells also count 54 to 78 equivalent full cycles, all from the check-ups themselves.
- Pulse resistance at 50 % SOC and room temperature (after 10 ms and after 1 s of a 1 A pulse) is there for every cell and check-up: 3,980 pulse tests.

![Ageing overview](results/stage1/ageing_overview.png)

## Stage 2: battery model

`python scripts/run_stage2.py` makes the tables and plots in [results/stage2](results/stage2). Code: [src/ocv.py](src/ocv.py), [src/battery_model.py](src/battery_model.py), [src/parameter_fit.py](src/parameter_fit.py).

### Open circuit voltage (OCV)

The OCV is the voltage of a cell that has rested long enough for everything inside to settle. It depends mainly on the SOC, so it is the backbone of the model. One curve is built per test temperature from two LG tests:

- **HPPC rest points.** The pulse test rests the cell for 1 hour before each pulse block, about every 10 % SOC. The voltage at the end of each rest is a direct OCV measurement: 63 points over the six temperatures.
- **C/20 discharge.** The slow 0.15 A discharge gives a dense curve with the right shape, but slightly below the OCV, because even 0.15 A needs some voltage to push the charge out (up to 76 mV at -20 °C).

The curve is the C/20 voltage, shifted at each rest point to pass through it, with the shift changing linearly between rest points. It passes within 1.4 mV of all 63 rest points. Below the lowest rest point of a temperature (24 % SOC at -20 °C, 3 % at 25 °C) there is no usable measurement, so the 25 °C shape is used, joined without a step (dotted in the plot).

In the cold the 1 h rest is not long enough. In the last 10 minutes of each rest the voltage still rose by up to 5.7 mV at -20 °C, against at most 0.3 mV at 25 °C above 20 % SOC. Part of the difference between the cold and warm curves is this unsettled voltage, not a real OCV change.

![OCV curves](results/stage2/ocv_curves.png)

### Equivalent circuit model

The cell is modelled as a voltage source (the OCV) in series with a resistor and one or two RC pairs (a resistor and a capacitor in parallel):

```
OCV(SOC) --- R0 --- [R1 || C1] --- [R2 || C2] --- terminal
```

- **R0** is the instant resistance: when the current changes, the voltage jumps by R0 × I at once.
- **Each RC pair** is a voltage that builds up while current flows and fades during a rest, with a time constant tau = R × C. The pairs stand for the slower processes inside the cell, such as charge transfer at the electrode surfaces and lithium diffusion. The 1RC model has one pair, the 2RC model two.

Terminal voltage = OCV(SOC) + R0 × I + v1 + v2, where current is positive when charging. Over one time step with constant current, each RC voltage follows the exact solution v(k+1) = v(k) × exp(−dt / tau) + R × (1 − exp(−dt / tau)) × I(k). A test checks the model against a hand-calculated current step.

### Parameters from the HPPC test

At every SOC level the HPPC test runs 4 discharge pulses and 4 charge pulses (10 s each, up to 18 A at 25 °C and smaller in the cold). Then a 0.9 A discharge takes the cell to the next level, followed by a 1 h rest. For each level, R0, R1, tau1 (and R2, tau2) are chosen by least squares, so the model voltage matches the measured voltage from the end of one 1 h rest to the end of the next. Choices made:

- **The whole stretch, not only the pulses.** The 10 s pulses show the fast processes; the 15 minute step and the 1 h rest show the slow ones. A first version fitted only the pulses. It predicted the step and the rest of the same HPPC test badly: 40 to 90 mV RMS at -20 °C above 30 % SOC.
- **Every second counts the same.** The logger records every 0.1 s around the pulses and every 10 s during the step, so each sample is weighted by the time it covers.
- **Three starting points.** The fit can stop in a local minimum, so it starts from three different sets of time constants and keeps the best result.
- **Lowest level left out.** At the lowest SOC level the step runs to the cut-off voltage, with no rest after it to end the stretch, so it is not fitted. Below the lowest fitted level the model uses that level's values.

This gives 57 SOC levels over six temperatures. The median fit error on the HPPC is 6.3 mV for the 1RC model and 4.4 mV for the 2RC model. R0 is clear and smooth: at 50 % SOC it is about 128 mΩ at -20 °C, 65 at -10, 40 at 0, 29 at 10, 20 at 25 and 17 at 40 °C. The split between the two RC pairs is not well defined. Neighbouring SOC levels jump between a short and a long fast time constant with similar fit errors, so the test data cannot separate them cleanly.

![2RC parameters](results/stage2/parameters_2rc.png)

### Check on the drive cycles

The model was run on all 62 usable drive cycles and its voltage compared with the measured voltage. The inputs were the measured current, the reference SOC and the measured cell temperature; parameters and OCV are looked up by SOC and temperature with linear interpolation. This checks the model by itself, with no SOC estimation involved. The drive cycles played no part in building the model.

| Temperature | RMSE 1RC (mV) | RMSE 2RC (mV) | Mean error 1RC (mV) | Mean error 2RC (mV) |
|---|---|---|---|---|
| -20 °C | 117.3 | 114.8 | -53.0 | -74.1 |
| -10 °C | 63.6 | 58.9 | -18.7 | -31.0 |
| 0 °C | 41.5 | 51.6 | -14.9 | -28.6 |
| 10 °C | 38.5 | 54.6 | -15.5 | -28.2 |
| 25 °C | 37.0 | 41.7 | -16.5 | -23.1 |
| 40 °C | 33.7 | 33.7 | -15.1 | -17.7 |

RMSE over all samples of all usable drive cycles at that temperature. Mean error is model minus measured. Per-cycle numbers are in [drive_cycle_errors.csv](results/stage2/drive_cycle_errors.csv).

![RMSE by temperature](results/stage2/rmse_by_temperature.png)

**Where the model works.** On the gentle UDDS city cycle at 0 to 40 °C the RMSE is 11 to 19 mV (1RC). Between 30 and 100 % SOC at 10 to 40 °C, the error in 10 % SOC bands is 5 to 41 mV.

![UDDS at 25 °C, model and measurement](results/stage2/udds_model_25degc.png)

**Where it fails.**

- **Cold.** At -20 °C the RMSE is about 115 mV, and above 100 mV in every band above 70 % SOC.
- **High current.** US06, the most aggressive cycle, has the largest error at every temperature: 69 to 228 mV (1RC).
- **Low SOC.** Below 30 % SOC the error (2RC) rises to 53 to 123 mV. This covers every temperature except -20 °C, where the cycles stop above 40 %.
- **One-sided error.** The mean error of the 2RC model is negative on all 62 cycles: the model always predicts too much voltage drop.

Possible reasons, not tested yet:

- The parameters describe the cell at the HPPC's currents, where the slow part is set mainly by the 0.9 A step, and real cell resistance tends to fall at higher current.
- In the cold, the cell's inside warms up more than its surface sensor shows.

![Error by SOC](results/stage2/error_by_soc.png)

![UDDS at -20 °C, model and measurement](results/stage2/udds_model_n20degc.png)

**1RC against 2RC.** The 2RC model fits the HPPC better, but it beats the 1RC model on only 25 of the 62 drive cycles. Its slow pair (time constant 62 to 1,398 s) is set mainly by the 0.9 A step and the 1 h rest. On a drive cycle that pair builds up more voltage than the cell really shows. A better fit on the test data did not give a better model on new data.

## Stage 3: coulomb counting

`python scripts/run_stage3.py` makes the tables and plots in [results/stage3](results/stage3). Code: [src/coulomb_counting.py](src/coulomb_counting.py).

Coulomb counting is bookkeeping: start from a known SOC and add up the charge that flows in and out.

SOC(t) = SOC at the start + 100 % × (integral of the current over time) / capacity

It needs no model of the cell, but it cannot correct itself. Any error in its inputs stays in the SOC for good.

**Why it looks perfect here.** The reference SOC is itself a coulomb count, made with the tester's lab-grade amp-hour counter and a known full start. Counting the logged current from the right start therefore matches it almost exactly: within 0.30 % SOC on all 62 usable drive cycles (mean RMSE 0.04 %). In a car, neither condition holds: the current sensor is not perfect, and the SOC at the start of a trip is not known exactly. So the cases below add these two errors on purpose. The measured data stays the same; only what the estimator is told changes. The offsets are a demonstration, not the measured error of any real sensor.

| Case | Mean RMSE (% SOC) | Worst error (% SOC) | Mean error at the end (% SOC) |
|---|---|---|---|
| Logged current, correct start | 0.04 | 0.30 | -0.05 |
| +10 mA sensor offset | 0.37 | 1.5 | +0.64 |
| +50 mA sensor offset | 1.96 | 7.9 | +3.40 |
| -50 mA sensor offset | 2.03 | 8.1 | -3.50 |
| Starts at 60 %, truth 100 % | 40.03 | 40.3 | -40.05 |

Over the 62 drive cycles (0.8 to 4.4 hours each). Per-cycle and per-temperature numbers are in [results/stage3](results/stage3).

- **Sensor offset.** The error grows in a straight line with time: 100 % × offset / capacity per hour. That is 0.36 % per hour for 10 mA and 1.8 % per hour for 50 mA with this 2.78 Ah cell. The drive cycles follow that line closely. The cycles at -20 °C show less drift only because they are shorter: each test stops at 95 % of the 1C capacity at its temperature, which is much smaller in the cold. The same arithmetic for a car parked a full day, if the BMS kept counting a 10 mA offset, gives 0.01 A × 24 h / 2.778 Ah = 8.6 % SOC.
- **Wrong start.** The error is a constant -40 % for the whole cycle. Coulomb counting never notices, because nothing in it looks at the voltage. The estimate even goes below 0 % while the cell still holds charge (the SOC is not clipped, so the error stays visible).

![Coulomb counting drift on UDDS at 25 °C](results/stage3/drift_udds_25degc.png)

![Final error against cycle length](results/stage3/final_error_vs_duration.png)

These are the two weaknesses the Kalman filter in Stage 4 is meant to fix. It uses the Stage 2 model to compare the measured voltage with the voltage the estimated SOC should give, and corrects the SOC.

## Stage 4: extended Kalman filter

`python scripts/ekf_synthetic_example.py` runs the teaching example; `python scripts/run_stage4.py` tunes and runs the filter on the drive cycles and makes the tables and plots in [results/stage4](results/stage4). Code: [src/ekf.py](src/ekf.py).

### How it works

The filter keeps an estimate of the state (SOC and the RC voltages of the Stage 2 model) and a number for how unsure it is about it (the covariance P). For every sample it does two things:

1. **Predict.** Move the state on with the model: the SOC by coulomb counting, the RC voltages by their step response. The prediction is never perfect, so the uncertainty grows a little, by the process noise Q.
2. **Correct.** The model says what the voltage should be for the predicted state. The measured voltage differs from it; this difference is the innovation. The filter moves the state by the Kalman gain times the innovation. The gain compares the state uncertainty P with the voltage noise R. If the state is unsure and the voltage reliable, the gain is large and the voltage wins; if the opposite, the gain is small and the prediction wins.

"Extended" means the voltage is not a straight-line function of SOC (the OCV curve bends). At each step the filter uses the slope dOCV/dSOC at its current estimate, as if the curve were straight there.

### Synthetic example (made-up cell and data)

A made-up cell with a straight-line OCV and only a resistor, made-up measurements with a 30 mA current sensor offset and 10 mV voltage noise, and a filter that starts at 60 % when the truth is 90 %. Clearly labelled as synthetic; nothing else depends on it. The first steps are in [synthetic_example_first_steps.csv](results/stage4/synthetic_example_first_steps.csv):

- **The first voltage reading.** It is 212 mV above what 60 % SOC would give. The filter is very unsure (20 %), so the gain is large and the SOC jumps to 90.1 %. The uncertainty falls from 20 % to 1.4 %.
- **After that.** The gain shrinks to a small value, so each reading only trims the estimate.
- **After one hour.** The EKF is 0.34 % off. Coulomb counting from the same wrong start, with the same offset sensor, is 29 % off.

A test checks that this hand-written one-state filter and the project filter give the same SOC on the same data.

![Synthetic example](results/stage4/synthetic_example.png)

### Tuning on the real data, without touching the test set

The drive cycles are split once, and the same split is used for the neural network in Stage 5:

- **Tuning set:** the eight Mixed cycles (40 usable files).
- **Test set:** UDDS, HWFET, LA92 and US06 (22 usable files).

The noise settings are chosen on the tuning set only.

Two settings are tuned:

- **Voltage noise.** How far the measured voltage may sit from the model voltage. This must cover model error, not just sensor noise.
- **SOC noise.** How fast the coulomb counting prediction loses accuracy.

Each combination is scored by SOC RMSE on the tuning cycles, averaged over three situations a BMS meets:

- **Right start:** the cell is full and the filter knows it.
- **Wrong start:** the filter believes 60 % while the cell is full.
- **Sensor offset:** a 50 mA current sensor offset, added on purpose as in Stage 3.

A first tuning run scored only the two start situations. Its best SOC noise was the smallest value tried, which means "trust coulomb counting completely". On this lab data that is no surprise: the reference SOC is itself a coulomb count from the tester's own sensor. But such a filter drifts with a real sensor offset just as coulomb counting does. So the offset situation was added and the grid widened. The chosen 2RC settings did not change.

| Model | Voltage noise | SOC noise | Tuning score (mean SOC RMSE) |
|---|---|---|---|
| 1RC | 50 mV | 0.01 % per √h | 1.90 % |
| 2RC | 50 mV | 0.1 % per √h | 1.27 % |

The other settings are fixed, not tuned:

- RC voltage noise: 1 mV per √s.
- Start uncertainty: 20 % SOC and 10 mV.

The 2RC model scores better, so it is the main result. The chosen voltage noise of 50 mV is close to the Stage 2 model's voltage error on the drive cycles (34 to 115 mV RMSE). The filter has learnt not to trust the model voltage more than the model deserves. Below 0.1 % per √h the score hardly changes.

![Tuning grid](results/stage4/tuning_grid.png)

### Results on the test cycles

SOC error in % SOC for the EKF with the 2RC model, on all 22 test cycles:

- "Within 5 %" is the time until the 60 % start first comes within 5 % of the reference.
- "Max after 1 min" ignores the first minute, so it shows the error once the filter has settled.

| Temperature | Cycle | Right start RMSE | Right start max | 60 % start RMSE | 60 % start: within 5 % after (s) | 60 % start: max after 1 min | +50 mA offset RMSE | +50 mA offset max |
|---|---|---|---|---|---|---|---|---|
| -20 °C | UDDS | 1.05 | 1.39 | 1.78 | 0.0 | 2.03 | 2.09 | 3.67 |
| -20 °C | HWFET | 1.19 | 1.41 | 1.19 | 0.0 | 1.41 | 0.72 | 1.69 |
| -20 °C | LA92 | 0.33 | 1.65 | 0.34 | 0.0 | 1.66 | 1.20 | 2.26 |
| -20 °C | US06 | 4.33 | 5.60 | 3.90 | 0.0 | 6.24 | 4.32 | 6.44 |
| -10 °C | UDDS | 0.60 | 0.79 | 0.33 | 0.0 | 0.53 | 3.13 | 5.17 |
| -10 °C | HWFET | 0.49 | 0.78 | 0.49 | 0.0 | 0.78 | 0.95 | 1.81 |
| -10 °C | LA92 | 0.45 | 0.64 | 0.65 | 0.0 | 1.04 | 1.70 | 3.24 |
| -10 °C | US06 | 0.44 | 1.80 | 1.19 | 0.0 | 3.26 | 1.39 | 2.15 |
| 0 °C | UDDS | 0.17 | 0.50 | 0.17 | 0.1 | 0.49 | 3.04 | 4.84 |
| 0 °C | HWFET | 0.33 | 0.82 | 0.32 | 0.1 | 0.60 | 1.17 | 2.16 |
| 0 °C | LA92 | 0.38 | 1.00 | 0.38 | 0.1 | 1.00 | 1.36 | 2.52 |
| 0 °C | US06 | 0.64 | 1.38 | 0.59 | 0.1 | 1.24 | 1.13 | 2.20 |
| 10 °C | UDDS | 0.33 | 0.59 | 0.40 | 0.3 | 0.64 | 2.32 | 4.03 |
| 10 °C | HWFET | 0.65 | 1.20 | 0.56 | 0.3 | 0.97 | 1.51 | 2.65 |
| 10 °C | US06 | 0.76 | 1.34 | 0.74 | 0.3 | 1.35 | 1.24 | 1.81 |
| 25 °C | UDDS | 0.19 | 0.35 | 0.24 | 0.6 | 0.47 | 2.27 | 4.31 |
| 25 °C | LA92 | 0.56 | 0.87 | 0.46 | 0.5 | 0.83 | 2.09 | 3.38 |
| 25 °C | US06 | 1.88 | 3.21 | 1.69 | 0.6 | 2.98 | 2.48 | 3.95 |
| 40 °C | UDDS | 0.16 | 0.32 | 0.22 | 1.2 | 0.62 | 2.00 | 3.84 |
| 40 °C | HWFET | 0.94 | 1.32 | 0.82 | 1.2 | 1.19 | 1.65 | 2.66 |
| 40 °C | LA92 | 0.31 | 0.54 | 0.26 | 1.2 | 0.59 | 1.61 | 2.83 |
| 40 °C | US06 | 1.47 | 2.28 | 1.28 | 1.2 | 2.09 | 2.03 | 3.14 |

All cycles (tuning set included) and the 1RC results are in [ekf_errors.csv](results/stage4/ekf_errors.csv).

Mean over the test cycles, against coulomb counting from Stage 3 in the same three situations:

| Situation | Coulomb counting: mean RMSE | EKF 2RC: mean RMSE | Coulomb counting: worst error | EKF 2RC: worst error |
|---|---|---|---|---|
| Right start | 0.05 % | 0.80 % | 0.30 % | 5.6 % |
| Starts at 60 % (truth 100 %) | 40.04 % | 0.82 % | 40.3 % | 14.0 % (first second), 6.2 % after 1 min |
| +50 mA sensor offset | 2.14 % | 1.88 % | 7.9 % | 6.4 % |

![SOC RMSE by temperature](results/stage4/soc_rmse_by_temperature.png)

**What this shows.**

- **Wrong start: fixed in about a second.** Coulomb counting stays 40 % off. The EKF comes within 5 % in at most 1.2 s on every test cycle. Every drive cycle starts from a full cell at rest, so the first voltage reading is close to the OCV, and the OCV says "full". How far the first correction goes depends on the OCV slope at the wrong estimate (the straight-line approximation), so at some temperatures it takes a few samples.
- **Right start: worse than coulomb counting here.** On this data, coulomb counting with a lab-grade sensor is the reference itself, so any correction can only add error. The EKF's corrections come from a model whose voltage is off by 34 to 115 mV RMSE (Stage 2). Between 30 and 60 % SOC the OCV changes by about 8 mV per % SOC at 25 °C, so that is several % SOC. Mean RMSE 0.80 %, worst 5.6 %, on US06 at -20 °C, where the Stage 2 model is weakest.
- **Sensor offset: partly fixed.** On the ten test cycles longer than 2 hours, the mean error at the end falls from 5.8 % (coulomb counting) to 3.7 % (EKF). On the short, aggressive US06 cycles the EKF is worse than coulomb counting with the offset. The offset has had little time to build up there, while the model error at high current is large.
- **1RC against 2RC.** With the 1RC model the filter is much worse in the cold: 5.8 % mean RMSE at -20 °C, 14.0 % on US06. That is against 1.7 % mean RMSE at -20 °C with 2RC. Yet in Stage 2 the two models had about the same voltage RMSE at -20 °C (117 and 115 mV). Voltage RMSE alone did not predict which model makes the better filter; why is not tested here.

The EKF is only as good as its model. It removes the errors that coulomb counting cannot see (start, offset), but it adds the model's own error.

![EKF on UDDS at 25 °C](results/stage4/ekf_udds_25degc.png)

![EKF on UDDS at -20 °C](results/stage4/ekf_udds_n20degc.png)

![Recovery from a 60 % start](results/stage4/recovery_from_60.png)

## Stage 5: neural network, and all methods compared

`python scripts/run_stage5.py` trains the networks, tests them, and makes the comparison in [results/stage5](results/stage5). Code: [src/neural_network.py](src/neural_network.py).

### What the network does

A small feedforward network: 9 inputs, two layers of 32 neurons, one output (SOC). At every moment it sees:

- voltage, current and cell temperature right now;
- the average voltage and the average current over the last 10 s, 100 s and 1000 s.

The averages are its memory. A voltage under load depends on what the current did just before (the RC voltages of the Stage 2 model), so a voltage alone says little about SOC. The averages only look backwards, so the network could run in a BMS as the data arrives.

The network learns by changing its weights to reduce the SOC error on the training cycles. It never counts charge and has no start value. So a wrong start does not exist for it, but it also cannot use coulomb counting.

### How the data is split

Never by random samples: samples one second apart on the same cycle are almost the same, so a random split would test the network on data it has in effect already seen. The split is by drive cycle and temperature:

- **Training:** Mixed1 to Mixed6.
- **Validation:** Mixed7 and Mixed8. Used only to decide when to stop training ("early stopping"): training stops when the validation error has not improved for 30 passes, and the weights with the best validation error are kept. Without this the network learns the training cycles by heart.
- **Test:** UDDS, HWFET, LA92 and US06, the same 22 files as in Stage 4. Not used for any choice.

To test an unseen temperature, two networks are trained, each without one temperature:

- **Main network:** never sees 10 °C, a temperature between the training temperatures.
- **Second network:** never sees -20 °C, colder than anything it was trained on.

Each is trained three times with different random starting weights (seeds), because the result depends on them. Numbers below are the mean over the three seeds. The network settings (inputs, size, learning rate, stopping rule) were picked once and not tuned. One trial run with the same settings, used to check the code, printed test-set errors; nothing was changed after it.

![Training history](results/stage5/nn_training.png)

The training error keeps falling, but the validation error stops improving after 6 to 17 passes. From there on, the network gets better only on the cycles it trains on.

### Unseen temperature

SOC RMSE on the test cycles at the left-out temperature, right start:

| Temperature | Network that never saw it | Network that saw it |
|---|---|---|
| 10 °C (inside the training range) | 2.27 % (seeds 1.80 to 2.60) | 1.50 % (seeds 1.29 to 1.76) |
| -20 °C (outside the training range) | 5.95 % (seeds 4.41 to 6.83) | 3.29 % (seeds 3.11 to 3.51) |

Between two known temperatures the network gets somewhat worse; below the coldest one it gets much worse. It can only repeat patterns it has seen, and the cell at -20 °C behaves unlike the cell at -10 °C (R0 about 130 mΩ against 69 mΩ at -10 °C, Stage 2). The two networks also differ in which other temperature they lack, so this is a rough comparison.

### All three methods

SOC RMSE in %, mean over the test cycles at each temperature, and the worst single error on any test cycle. Neural network = main network (never saw 10 °C), mean of three seeds. Coulomb counting and EKF numbers are from Stages 3 and 4, on the same cycles.

| Situation | Method | -20 °C | -10 °C | 0 °C | 10 °C | 25 °C | 40 °C | All test cycles | Worst error |
|---|---|---|---|---|---|---|---|---|---|
| Right start | coulomb counting | 0.05 | 0.04 | 0.06 | 0.04 | 0.04 | 0.06 | 0.05 | 0.3 |
| Right start | EKF 2RC | 1.73 | 0.49 | 0.38 | 0.58 | 0.88 | 0.72 | 0.80 | 5.6 |
| Right start | neural network | 3.29 | 3.02 | 2.03 | 2.27 | 2.21 | 1.83 | 2.46 | 14.6 |
| Starts at 60 % | coulomb counting | 40.03 | 40.03 | 40.06 | 40.04 | 40.03 | 40.05 | 40.04 | 40.3 |
| Starts at 60 % | EKF 2RC | 1.80 | 0.67 | 0.37 | 0.57 | 0.80 | 0.64 | 0.82 | 14.0 |
| Starts at 60 % | neural network | 3.29 | 3.02 | 2.03 | 2.27 | 2.21 | 1.83 | 2.46 | 14.6 |
| +50 mA offset | coulomb counting | 1.37 | 1.93 | 2.14 | 2.27 | 2.86 | 2.50 | 2.14 | 7.9 |
| +50 mA offset | EKF 2RC | 2.08 | 1.79 | 1.68 | 1.69 | 2.28 | 1.82 | 1.88 | 6.4 |
| +50 mA offset | neural network | 3.17 | 2.74 | 1.97 | 2.32 | 2.17 | 1.80 | 2.37 | 15.0 |

![All methods compared](results/stage5/method_comparison.png)

![Three methods on UDDS at 10 °C](results/stage5/methods_udds_10degc.png)

**What this shows.**

- **The network is the least accurate method here**: 2.46 % mean RMSE against 0.80 % for the EKF, with errors up to 15 %. It has no physics and no memory of the charge taken out, only a guess from the recent voltage and current. Its estimate jumps from sample to sample, as the UDDS plot shows, where coulomb counting and the EKF move smoothly.
- **It does not care about the start**, because it has none. That is its one clear gain over coulomb counting.
- **A current sensor offset hardly changes it** (2.37 % with the offset, 2.46 % without), because 50 mA is small next to the drive cycle currents it looks at.
- **It is worst in the cold** and on the unseen -20 °C, like the EKF, because the cell's behaviour changes most there.
- **After the cycle ends**, on UDDS at 10 °C, the network's estimate keeps falling by about 6 % SOC while the cell rests and the true SOC stays the same.
- **Training data is small**: 25 cycles at five temperatures. A network trained on much more data may do better; this one shows what this data supports.

The EKF is the best overall method on this data: it fixes a wrong start almost at once, partly fixes a sensor offset, and with a right or wrong start stays below 1 % mean RMSE at every temperature except -20 °C. Coulomb counting is the most accurate when its start and sensor are right, which on a real vehicle they often are not.

## Stage 6: ageing

`python scripts/run_stage6_fade.py` analyses capacity fade and resistance growth; `python scripts/run_stage6_aged.py` runs the three SOC methods on aged cells. Results in [results/stage6](results/stage6). Code: [src/ageing_trends.py](src/ageing_trends.py), [src/kit_drives.py](src/kit_drives.py).

### Capacity fade and resistance growth

The 228 KIT cells were tested for different lengths of time, so they are compared at the same point: resting (calendar) cells after 300 days, cycled cells after 300 equivalent full cycles (one equivalent full cycle = 3 Ah charged and 3 Ah discharged in total, however it was split up). The value at that point is interpolated between the two check-ups around it. Capacity is measured at room temperature in every check-up (1 A discharge from 4.2 V to 2.5 V), and given as a percentage of the cell's own first check-up: its state of health.

![Calendar fade](results/stage6/calendar_fade.png)

Resting cells: the higher the storage SOC and the warmer, the faster they age. At 0 to 25 °C they kept 92 to 95 % after 300 days; at 40 °C and 90 or 100 % SOC only 88 %. A full cell sits at a high voltage, which drives the side reactions that use up lithium, and heat speeds every reaction up.

![Cyclic fade](results/stage6/cyclic_fade.png)

Cycled cells: the voltage window matters most. Cells cycled over the full range (2.5 to 4.2 V) kept 75 to 86 % after 300 cycles, cells kept between about 10 and 90 % SOC kept 83 to 93 %. Fast charging in the cold is by far the worst: in 9 of the 48 cyclic conditions no cell reached 300 cycles, all with a charge rate of 1C or more at 0 to 25 °C. At 0 °C with +1.67C charging over the full range the cells were at 67 % after 66 cycles. The dataset authors put this down to lithium plating: when the anode cannot take the lithium in fast enough (worse in the cold), lithium metal deposits on its surface and is lost. In one WLTP condition (extra high profile at 0 °C) no cell reached 300 cycles either.

![Resistance against capacity loss](results/stage6/resistance_vs_fade.png)

Resistance (the 10 ms pulse resistance at 50 % SOC, room temperature) grows together with the capacity loss: the correlation over the 196 cells that reached their comparison point is 0.82, and cells that lost about 20 % of their capacity have 15 to 29 % more resistance. Most resting cells lost 5 to 8 % capacity with almost no change in resistance (median +0.4 %); only the warm, full ones grew (up to +36 %).

Tables: [fade_by_condition.csv](results/stage6/fade_by_condition.csv) (all 76 conditions), [fade_by_cell.csv](results/stage6/fade_by_cell.csv).

**Capacity falls monotonically within noise.** A test checks this for every cell. One check-up may read higher than the one before (24 such steps in the whole dataset, at most 36 mAh, for example when the cell was a little warmer). But a capacity that stays above a value the cell had two or more check-ups earlier would mean the cell recovered. This happens only in the authors' documented side experiment (12 cells rested at 10 % SOC for 2.5 days before check-up 24, which brought back part of their loss for a short time; 8 of them show it here), and the test allows exactly those cells at that check-up.

### SOC estimation on aged cells

The capacity and resistance numbers above come from check-ups. To see what ageing does to an SOC estimate, the methods need real drives of aged cells. The KIT log data has them: 12 cells drive a WLTP power profile at 0, 10, 25 and 40 °C (three cells each), each drive starting after a charge to 4.2 V and running half-hour WLTP blocks with short pauses until the cell is empty, about 8 hours. The cells repeat this for up to 600 days, down to 54 % state of health. The logs hold 2 s means of voltage, current and cell temperature.

From each cell, the first complete drive after every check-up is used: 259 drives. For each drive:

- **Reference SOC:** 100 % at the start, minus the charge taken out, divided by the capacity the cell had at that time (interpolated between the check-ups before and after the drive). The start is a little below the check-up's "full", because the profile charge stops at 0.3 A instead of 0.15 A; this is the same for new and aged drives.
- **Every method assumes a new cell:** coulomb counting and the EKF use the cell's first check-up capacity, the EKF uses the Stage 2 model (fitted on the McMaster cell) and the Stage 4 noise settings, the neural network is the Stage 5 main network (mean of its three seeds). Nothing is tuned on the KIT data.

The comparison of new and aged drives is on the same cells, so the result is the effect of ageing, not of the KIT cells being different cells from the McMaster one.

![SOC error against state of health](results/stage6/error_vs_soh.png)

Mean SOC RMSE over the drives in each state-of-health band:

| State of health | Drives | Coulomb counting | EKF | Neural network |
|---|---|---|---|---|
| 95-100 % | 24 | 0.76 % | 1.44 % | 2.50 % |
| 90-95 % | 22 | 3.88 % | 1.91 % | 2.46 % |
| 85-90 % | 46 | 6.80 % | 4.29 % | 3.94 % |
| 80-85 % | 57 | 9.56 % | 5.68 % | 4.57 % |
| 75-80 % | 72 | 11.89 % | 5.78 % | 4.23 % |
| 70-75 % | 27 | 13.85 % | 5.44 % | 3.94 % |
| below 70 % | 11 | 17.82 % | 6.14 % | 5.73 % |

- **Coulomb counting** gets worse in a straight line with the capacity lost. It divides the charge by a capacity the cell no longer has, so its SOC falls too slowly: at the end of a drive at 75-80 % state of health it still shows 21 % when the cell is nearly empty. Nothing in coulomb counting can notice this.
- **The EKF** limits the damage to about 6 %: the voltage pulls the estimate back, but it still ends a drive about 10 % too high, because its model also counts with the new capacity.
- **The neural network** hardly changes with age (2.5 % new, about 4 to 6 % aged), because it reads the SOC from voltage and current and never uses a capacity. But it has its own error: on these cells it ends 85 % of the drives too low (by 4 to 16 % on average in each band, even when new), and its largest single error is 25 %. It learnt from one McMaster cell, and a different cell, current profile and sample rate (2 s means instead of 0.1 s samples) move it off.

### A simple model update

The update uses what a BMS could know from recent data: the capacity and pulse resistance measured in the cell's most recent check-up before the drive. Here the check-up stands in for an on-board capacity estimate.

- Coulomb counting: the latest capacity instead of the new one.
- EKF: the latest capacity, and in a second version also R0 scaled by the measured growth of the 10 ms pulse resistance (factor 0.89 to 1.74 over the drives; measured at room temperature and 50 % SOC, applied at every temperature and SOC).
- The neural network has no capacity or resistance inside it that could be updated; it would need training on aged-cell data.

![Model update](results/stage6/update_recovery.png)

| State of health | Coulomb counting, updated | EKF, capacity updated | EKF, capacity and R0 updated |
|---|---|---|---|
| 95-100 % | 0.21 % | 1.66 % | 1.67 % |
| 90-95 % | 0.10 % | 0.90 % | 0.91 % |
| 85-90 % | 0.05 % | 1.43 % | 1.44 % |
| 80-85 % | 0.03 % | 1.60 % | 1.61 % |
| 75-80 % | 0.03 % | 2.20 % | 2.09 % |
| 70-75 % | 0.06 % | 3.32 % | 3.02 % |
| below 70 % | 0.94 % | 4.76 % | 4.40 % |

- **The capacity is what matters.** Updating it brings the EKF from 5.7 % back to 1.6 % at 80-85 % state of health, close to its error on new cells.
- **Updating R0 adds little** (0.1 to 0.4 % in the oldest bands, nothing before). Why is not tested here; note that only R0 is scaled, the two RC pairs of the model stay as they were.
- **Coulomb counting with the right capacity is almost exact** (0.03 to 0.2 %). This flatters it: the reference SOC is built from the same current, so with the right capacity the two can only differ by the change in capacity since the check-up. The 0.94 % below 70 % shows this: those cells lose capacity fast between check-ups. On a vehicle, the capacity itself has to be estimated and is never exact.
- In the first band the update changes almost nothing (the latest check-up is still close to new); the EKF's 1.4 to 1.7 % there is the error of a model fitted on a different cell.

![Aged drive example](results/stage6/aged_drive_example.png)

Per drive results: [aged_drive_errors.csv](results/stage6/aged_drive_errors.csv), bands: [aged_error_by_soh.csv](results/stage6/aged_error_by_soh.csv).
