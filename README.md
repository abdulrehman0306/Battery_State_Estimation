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
