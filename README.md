# Battery State Estimation

**Work in progress.** This page grows stage by stage; the numbers below come from the runs done so far.

A battery management system (BMS) can measure a cell's voltage, current and temperature, but not its state of charge (SOC) or state of health (SOH). It has to estimate them. This project uses real measurements of real lithium-ion cells (LG 18650HG2, 3 Ah) to build a battery model and to compare SOC estimators across temperatures, drive cycles and cell age.

## Data

### LG 18650HG2 drive cycle and characterisation tests (McMaster University)

Kollmeyer, P., Vidal, C., Naguib, M., Skells, M.: *LG 18650HG2 Li-ion Battery Data and Example Deep Neural Network xEV SOC Estimator Script*, Mendeley Data, V3, 2020. DOI [10.17632/cp3473x7xv.3](https://doi.org/10.17632/cp3473x7xv.3). The test files are the same as in DOI [10.17632/b5mj79w5w9.2](https://doi.org/10.17632/b5mj79w5w9.2). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

One new cell, tested in a thermal chamber at -20, -10, 0, 10, 25 and 40 °C: pulse tests (HPPC), slow C/20 discharge, 1C capacity tests, and the drive cycles UDDS, HWFET, LA92, US06 and eight mixed cycles. Drive cycles are logged at 10 samples per second. Before every test the cell is charged at about 24 °C (1C to 4.2 V, then constant voltage until 50 mA) and then brought to the chamber temperature. Each drive cycle runs from full until 95 % of the 1C capacity at that temperature has been taken out.

### Cell ageing data (KIT)

Luh, M., Blank, T.: *Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell*, Scientific Data 11, 1004 (2024), DOI [10.1038/s41597-024-03831-x](https://doi.org/10.1038/s41597-024-03831-x). Data: RADAR4KIT, result data version 2, DOI [10.35097/1969](https://doi.org/10.35097/1969). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

228 LG INR18650HG2 cells aged under 76 conditions (calendar ageing, cycling, driving profiles at 0 to 40 °C), with regular check-ups: capacity, pulse resistance and impedance (EIS).

### Getting the data

Raw data is not stored in this repository. Download it with:

```
pip install -r requirements.txt
python scripts/download_data.py
```

The LG data downloads automatically (about 120 MB, checksums are checked). The KIT ageing data needs one manual step, because the website asks you to accept its terms of use: `python scripts/download_data.py --ageing-help` prints the steps. The code reads the result files straight from the downloaded archive (`10.35097-1969.tar`, 333 MB, checksums in the archive).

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
