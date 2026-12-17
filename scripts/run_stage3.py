"""Stage 3: coulomb counting on every usable drive cycle, with input errors.

Cases (the measured data is the same in all of them; only what the
estimator is told changes):
    as_logged        logged current, correct start (100 %)
    offset_plus_10ma logged current + 10 mA, correct start
    offset_plus_50ma logged current + 50 mA, correct start
    offset_minus_50ma logged current - 50 mA, correct start
    start_60         logged current, but the estimator believes the cell
                     starts at 60 % (it is really full, 100 %)

The offsets are added on purpose, to show what a current sensor offset
does. They are a demonstration, not a measured property of any sensor.

Outputs in results/stage3/:
    coulomb_counting_errors.csv   one row per drive cycle and case
    error_by_case.csv             summary over all cycles per case
    error_by_temperature.csv      summary per temperature and case
    stage3_summary.json
    drift_udds_25degc.png, final_error_vs_duration.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.coulomb_counting import coulomb_counting_soc, soc_error_metrics  # noqa: E402
from src.lg_data import clean_test, list_test_files, load_test  # noqa: E402
from src.reference_soc import reference_soc_percent  # noqa: E402

OUTPUT_DIR = REPO_DIR / "results" / "stage3"
STAGE1_DIR = REPO_DIR / "results" / "stage1"

# name: (initial SOC the estimator assumes in %, current offset in A, label)
CASES = {
    "as_logged": (100.0, 0.0, "logged current, correct start"),
    "offset_plus_10ma": (100.0, 0.010, "+10 mA sensor offset"),
    "offset_plus_50ma": (100.0, 0.050, "+50 mA sensor offset"),
    "offset_minus_50ma": (100.0, -0.050, "-50 mA sensor offset"),
    "start_60": (60.0, 0.0, "starts at 60 % (truth 100 %)"),
}
CASE_COLOURS = {"as_logged": "#257de0", "offset_plus_10ma": "#00b894", "offset_plus_50ma": "#f47230",
                "offset_minus_50ma": "#f2a600", "start_60": "#6a4ce2"}
GREY = "#666666"


def style_axis(axis):
    """Light grid and quiet axes, so the data stands out."""
    axis.grid(True, color="#e5e5e5", linewidth=0.6)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#bbbbbb")
    axis.tick_params(colors=GREY)


def usable_drive_cycles(files):
    """Drive cycle files that passed the Stage 1 quality check."""
    quality = pd.read_csv(STAGE1_DIR / "drive_cycle_quality.csv")
    usable = {(row.ambient_temperature_c, row.drive_cycle) for row in quality.itertuples() if row.usable}
    cycles = files[files["kind"] == "drive_cycle"]
    keep = [(row.ambient_temperature_c, row.descriptor) in usable for row in cycles.itertuples()]
    return cycles[keep]


def run_cases(cycles, capacity_ah):
    """Coulomb counting with every case on every drive cycle."""
    rows = []
    for _, file_row in cycles.iterrows():
        table, _ = clean_test(load_test(file_row["path"]))
        reference = reference_soc_percent(table["ah_counter_ah"], capacity_ah)
        duration_h = (table["time_s"].iloc[-1] - table["time_s"].iloc[0]) / 3600.0
        for case, (initial_soc_percent, offset_a, _) in CASES.items():
            estimate = coulomb_counting_soc(table["time_s"], table["current_a"], capacity_ah,
                                            initial_soc_percent, offset_a)
            rows.append({"ambient_temperature_c": file_row["ambient_temperature_c"],
                         "drive_cycle": file_row["descriptor"], "duration_h": duration_h,
                         "case": case, **soc_error_metrics(estimate, reference)})
    return pd.DataFrame(rows)


def summarise(errors, by):
    """Mean RMSE and worst errors over the drive cycles in each group."""
    return errors.groupby(by, sort=False).agg(
        cycles=("rmse_percent", "size"),
        mean_rmse_percent=("rmse_percent", "mean"),
        worst_max_abs_error_percent=("max_abs_error_percent", "max"),
        mean_final_error_percent=("final_error_percent", "mean"),
    ).reset_index()


def plot_drift(file_row, capacity_ah, output_path):
    """Reference SOC and coulomb counting cases on one drive cycle."""
    table, _ = clean_test(load_test(file_row["path"]))
    time_h = (table["time_s"] - table["time_s"].iloc[0]) / 3600.0
    reference = reference_soc_percent(table["ah_counter_ah"], capacity_ah)

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    axes[0].plot(time_h, reference, color="#191919", linewidth=2.0, label="reference SOC")
    for case, (initial_soc_percent, offset_a, label) in CASES.items():
        estimate = coulomb_counting_soc(table["time_s"], table["current_a"], capacity_ah,
                                        initial_soc_percent, offset_a)
        colour = CASE_COLOURS[case]
        if case != "as_logged":  # the as-logged case lies on the reference line
            axes[0].plot(time_h, estimate, color=colour, linewidth=1.2, label=label)
        error = estimate - reference
        axes[1].plot(time_h, error, color=colour, linewidth=1.5, label=label)
        if case != "as_logged":  # its end label would sit on top of the +10 mA one
            axes[1].annotate(f"{error[-1]:+.1f} %", (time_h.iloc[-1], error[-1]), color=GREY, fontsize=8,
                             xytext=(5, 0), textcoords="offset points", va="center")
    axes[0].set_ylabel("SOC (%)", color=GREY)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    axes[1].set_ylabel("Estimate minus\nreference (% SOC)", color=GREY)
    axes[1].set_xlabel("Time (h)", color=GREY)
    axes[1].legend(frameon=False, fontsize=8, loc="center left", ncol=2)
    for axis in axes:
        style_axis(axis)
    axes[1].set_xlim(right=time_h.iloc[-1] * 1.08)
    figure.suptitle(f"Coulomb counting on {file_row['descriptor']} at {file_row['ambient_temperature_c']} °C",
                    x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_final_error_vs_duration(errors, capacity_ah, output_path):
    """Final SOC error of the offset cases against how long the cycle ran.

    The line is the drift worked out by hand: 100 % * offset * time / capacity.
    """
    figure, axis = plt.subplots(figsize=(9, 5))
    hours = np.linspace(0, errors["duration_h"].max() * 1.05, 50)
    for case in ["offset_plus_50ma", "offset_plus_10ma", "as_logged", "offset_minus_50ma"]:
        offset_a, label = CASES[case][1], CASES[case][2]
        points = errors[errors["case"] == case]
        axis.plot(points["duration_h"], points["final_error_percent"], "o", markersize=5,
                  color=CASE_COLOURS[case], label=label)
        axis.plot(hours, 100.0 * offset_a * hours / capacity_ah, color=CASE_COLOURS[case],
                  linewidth=1.0, linestyle="--")
    axis.axhline(0.0, color="#bbbbbb", linewidth=0.8)
    axis.set_xlabel("Length of the drive cycle (h)", color=GREY)
    axis.set_ylabel("SOC error at the end (% SOC)", color=GREY)
    axis.set_title("Sensor offset: the error grows with time (dots: 62 drive cycles, "
                   "dashed: offset × time / capacity)", fontsize=10, loc="left")
    axis.legend(frameon=False, fontsize=9, loc="upper left")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    capacity_ah = json.loads((STAGE1_DIR / "stage1_summary.json").read_text())["reference_capacity_ah"]
    files = list_test_files()
    cycles = usable_drive_cycles(files)

    errors = run_cases(cycles, capacity_ah)
    errors.to_csv(OUTPUT_DIR / "coulomb_counting_errors.csv", index=False, float_format="%.4f")
    by_case = summarise(errors, ["case"])
    by_case.to_csv(OUTPUT_DIR / "error_by_case.csv", index=False, float_format="%.3f")
    by_temperature = summarise(errors, ["ambient_temperature_c", "case"]).sort_values(
        ["ambient_temperature_c", "case"], key=lambda column: column.map(list(CASES).index)
        if column.name == "case" else column)
    by_temperature.to_csv(OUTPUT_DIR / "error_by_temperature.csv", index=False, float_format="%.3f")

    udds_25 = cycles[(cycles["ambient_temperature_c"] == 25) & (cycles["descriptor"] == "UDDS")].iloc[0]
    plot_drift(udds_25, capacity_ah, OUTPUT_DIR / "drift_udds_25degc.png")
    plot_final_error_vs_duration(errors, capacity_ah, OUTPUT_DIR / "final_error_vs_duration.png")

    as_logged = errors[errors["case"] == "as_logged"]
    summary = {
        "reference_capacity_ah": capacity_ah,
        "drive_cycles": int(len(cycles)),
        "drive_cycle_hours": [round(float(errors["duration_h"].min()), 2), round(float(errors["duration_h"].max()), 2)],
        "as_logged_worst_max_abs_error_percent": round(float(as_logged["max_abs_error_percent"].max()), 3),
        "drift_percent_per_hour": {case: round(100.0 * offset / capacity_ah, 3)
                                   for case, (_, offset, _) in CASES.items() if offset != 0.0},
    }
    (OUTPUT_DIR / "stage3_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(by_case.round(3).to_string(index=False))
    print(by_temperature.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
