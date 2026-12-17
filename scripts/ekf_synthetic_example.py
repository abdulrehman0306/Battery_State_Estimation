"""SYNTHETIC example: how an extended Kalman filter predicts and corrects.

Everything in this script is made up, to explain the method with numbers
small enough to follow by hand. Nothing here is measured data, and no
result of the project depends on it.

The made-up cell:
    capacity 3.0 Ah, OCV = 3.5 V + 0.007 V per % SOC (3.5 V empty, 4.2 V full),
    only an instant resistance R0 = 50 mOhm (no RC pairs), so the state is
    just the SOC.
The made-up test:
    the cell really starts at 90 % SOC and is discharged at 1.5 A for 1 h,
    one sample per second. The current sensor reads 30 mA too high (a
    sensor offset) and the voltage sensor adds random noise of 10 mV.
The filter:
    believes the cell starts at 60 % (30 % wrong) and is unsure by 20 %.

Outputs in results/stage4/:
    synthetic_example.png             truth, coulomb counting and the EKF
    synthetic_example_first_steps.csv the numbers of the first steps
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_DIR / "results" / "stage4"

CAPACITY_AH = 3.0
R0_OHM = 0.05
OCV_EMPTY_V = 3.5
OCV_SLOPE_V_PER_PERCENT = 0.007
TRUE_START_SOC_PERCENT = 90.0
FILTER_START_SOC_PERCENT = 60.0
CURRENT_A = -1.5
SENSOR_OFFSET_A = 0.030
VOLTAGE_NOISE_V = 0.010
STEP_S = 1.0
DURATION_S = 3600

GREY = "#666666"


def ocv_v(soc_percent):
    """OCV of the made-up cell: a straight line."""
    return OCV_EMPTY_V + OCV_SLOPE_V_PER_PERCENT * soc_percent


def make_synthetic_measurements(seed=1):
    """The made-up 'truth' and what the sensors would show."""
    random = np.random.default_rng(seed)
    time_s = np.arange(0.0, DURATION_S + STEP_S, STEP_S)
    true_current_a = np.full_like(time_s, CURRENT_A)
    true_soc = TRUE_START_SOC_PERCENT + 100.0 * CURRENT_A * time_s / 3600.0 / CAPACITY_AH
    true_voltage_v = ocv_v(true_soc) + R0_OHM * true_current_a
    measured_current_a = true_current_a + SENSOR_OFFSET_A
    measured_voltage_v = true_voltage_v + random.normal(0.0, VOLTAGE_NOISE_V, len(time_s))
    return time_s, true_soc, measured_current_a, measured_voltage_v


def scalar_ekf(time_s, current_a, voltage_v, start_soc_percent, start_std_percent,
               voltage_noise_v, soc_noise_percent_per_step):
    """The EKF with one state (SOC), written out step by step.

    Output: DataFrame with every intermediate number of every step.
    """
    soc = start_soc_percent
    variance = start_std_percent ** 2     # P: how unsure the filter is, in %^2
    rows = []
    for k in range(len(time_s)):
        # --- Correct with the voltage measured at this sample ---
        prior_soc, prior_variance = soc, variance
        predicted_v = ocv_v(soc) + R0_OHM * current_a[k]
        slope = OCV_SLOPE_V_PER_PERCENT                      # H = dV/dSOC
        innovation = voltage_v[k] - predicted_v              # what the model missed
        innovation_variance = slope * variance * slope + voltage_noise_v ** 2
        gain = variance * slope / innovation_variance        # K, in % per volt
        soc = soc + gain * innovation
        variance = (1.0 - gain * slope) * variance
        rows.append({"time_s": time_s[k], "prior_soc_percent": prior_soc,
                     "prior_std_percent": np.sqrt(prior_variance), "predicted_v": predicted_v,
                     "measured_v": voltage_v[k], "innovation_v": innovation, "gain_percent_per_v": gain,
                     "soc_percent": soc, "std_percent": np.sqrt(variance)})

        # --- Predict the next sample by coulomb counting ---
        soc = soc + 100.0 * current_a[k] * STEP_S / 3600.0 / CAPACITY_AH
        variance = variance + soc_noise_percent_per_step ** 2
    return pd.DataFrame(rows)


def coulomb_count(time_s, current_a, start_soc_percent):
    """Coulomb counting with the same (offset) current sensor, for comparison."""
    charge_ah = np.concatenate(([0.0], np.cumsum(current_a[:-1] * np.diff(time_s)))) / 3600.0
    return start_soc_percent + 100.0 * charge_ah / CAPACITY_AH


def plot_example(steps, true_soc, counted_soc, output_path):
    """SOC against time, and the filter's uncertainty."""
    time_min = steps["time_s"] / 60.0
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    axes[0].plot(time_min, true_soc, color="#191919", linewidth=2.0, label="true SOC (made up)")
    axes[0].plot(time_min, counted_soc, color="#f47230", linewidth=1.5,
                 label="coulomb counting from 60 % (offset sensor)")
    axes[0].plot(time_min, steps["soc_percent"], color="#257de0", linewidth=1.5, label="EKF from 60 %")
    axes[0].set_ylabel("SOC (%)", color=GREY)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    # Uncertainty before each correction: 20 % at the start, then small.
    axes[1].plot(time_min, steps["prior_std_percent"], color="#257de0", linewidth=1.5)
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axes[1].set_ylabel("EKF uncertainty before\neach correction (% SOC)", color=GREY)
    axes[1].set_xlabel("Time (min)", color=GREY)
    for axis in axes:
        axis.grid(True, color="#e5e5e5", linewidth=0.6)
        for side in ["top", "right"]:
            axis.spines[side].set_visible(False)
        axis.tick_params(colors=GREY)
    figure.suptitle("SYNTHETIC example (made-up cell and data): the EKF corrects a wrong start, "
                    "coulomb counting cannot", x=0.01, ha="left", fontsize=11)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    time_s, true_soc, current_a, voltage_v = make_synthetic_measurements()
    steps = scalar_ekf(time_s, current_a, voltage_v, FILTER_START_SOC_PERCENT, start_std_percent=20.0,
                       voltage_noise_v=VOLTAGE_NOISE_V, soc_noise_percent_per_step=0.01)
    counted_soc = coulomb_count(time_s, current_a, FILTER_START_SOC_PERCENT)
    steps.head(5).to_csv(OUTPUT_DIR / "synthetic_example_first_steps.csv", index=False, float_format="%.4f")
    plot_example(steps, true_soc, counted_soc, OUTPUT_DIR / "synthetic_example.png")

    error = steps["soc_percent"].to_numpy() - true_soc
    print(steps.head(3).round(4).to_string(index=False))
    print(f"EKF error after 1 step: {error[0]:.2f} %, after 1 min: {error[60]:.2f} %, "
          f"at the end: {error[-1]:.2f} %")
    print(f"coulomb counting error at the end: {counted_soc[-1] - true_soc[-1]:.2f} %")


if __name__ == "__main__":
    main()
