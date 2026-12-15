"""Stage 1: data quality, capacity per temperature, reference SOC and plots.

Outputs in results/stage1/:
    drive_cycle_quality.csv     one row per drive cycle file: usable or not, and why
    capacity_tests.csv          every C/20 and 1C capacity test, valid or not
    capacity_by_temperature.csv C/20 and 1C capacity per temperature (valid tests)
    stage1_summary.json         reference capacity and key numbers
    udds_25degc.png, udds_n10degc.png   voltage, current, temperature, SOC
    capacity_by_temperature.png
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

from src.lg_data import check_drive_cycle, clean_test, list_test_files, load_test  # noqa: E402
from src.reference_soc import (  # noqa: E402
    discharge_capacity_ah,
    integrated_charge_ah,
    reference_capacity_ah,
    reference_soc_percent,
)

OUTPUT_DIR = REPO_DIR / "results" / "stage1"

# Plot colours (blue, orange) and quiet grey for axes and grid.
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#666666"


def drive_cycle_quality(files, capacity_ah):
    """Check every drive cycle file and compute its reference SOC range.

    Output: DataFrame with one row per drive cycle file.
    """
    rows = []
    for _, file_row in files[files["kind"] == "drive_cycle"].iterrows():
        raw = load_test(file_row["path"])
        problems = check_drive_cycle(raw, file_row["ambient_temperature_c"])
        clean, removed_rows = clean_test(raw)

        # Two ways to get the discharged charge: the tester's counter and
        # our own integration of the logged current. They should agree when
        # the logging is complete.
        counter_ah = clean["ah_counter_ah"].iloc[-1] - clean["ah_counter_ah"].iloc[0]
        integrated_ah = integrated_charge_ah(clean["time_s"], clean["current_a"])[-1]
        soc_percent = reference_soc_percent(clean["ah_counter_ah"], capacity_ah)

        rows.append({
            "ambient_temperature_c": file_row["ambient_temperature_c"],
            "drive_cycle": file_row["descriptor"],
            "file_name": file_row["file_name"],
            "duration_h": (clean["time_s"].iloc[-1] - clean["time_s"].iloc[0]) / 3600.0,
            "samples": len(raw),
            "removed_rows": removed_rows,
            "start_voltage_v": clean["voltage_v"].iloc[0],
            "start_temperature_c": clean["temperature_c"].iloc[0],
            "max_temperature_c": clean["temperature_c"].max(),
            "max_discharge_current_a": -clean["current_a"].min(),
            "max_charge_current_a": clean["current_a"].max(),
            "counter_charge_ah": counter_ah,
            "integrated_charge_ah": integrated_ah,
            "counter_minus_integrated_ah": counter_ah - integrated_ah,
            "end_soc_percent": soc_percent[-1],
            "usable": len(problems) == 0,
            "problems": "; ".join(problems),
        })
    return pd.DataFrame(rows)


def capacity_tests(files):
    """Discharge capacity of every C/20 and 1C test, one row per test.

    A test counts as valid only if the cell temperature during the test
    (the median, which ignores the short warm-up at the start) is within
    5 degC of the chamber temperature in the folder name. Two 1C files fail
    this: the cell cooled to about 1 degC during them, so they were not run
    at the temperature their folder says.
    """
    rows = []
    selected = files[files["kind"].isin(["c20", "capacity_1c"])]
    for _, file_row in selected.iterrows():
        table, _ = clean_test(load_test(file_row["path"]))
        median_temperature_c = table["temperature_c"].median()
        rows.append({
            "ambient_temperature_c": file_row["ambient_temperature_c"],
            "test": "C/20" if file_row["kind"] == "c20" else "1C",
            "file_name": file_row["file_name"],
            "capacity_ah": discharge_capacity_ah(table),
            "median_cell_temperature_c": median_temperature_c,
            "valid": abs(median_temperature_c - file_row["ambient_temperature_c"]) <= 5.0,
        })
    return pd.DataFrame(rows)


def capacity_by_temperature(tests):
    """Mean capacity of the valid tests, per temperature and test type."""
    valid = tests[tests["valid"]]
    table = valid.pivot_table(index="ambient_temperature_c", columns="test",
                              values="capacity_ah", aggfunc="mean")
    table = table.rename(columns={"C/20": "c20_capacity_ah", "1C": "capacity_1c_ah"})
    return table.reindex(sorted(tests["ambient_temperature_c"].unique())).reset_index()


def plot_drive_cycle(file_row, capacity_ah, output_path):
    """Voltage, current, temperature and reference SOC of one drive cycle."""
    table, _ = clean_test(load_test(file_row["path"]))
    time_min = (table["time_s"] - table["time_s"].iloc[0]) / 60.0
    soc_percent = reference_soc_percent(table["ah_counter_ah"], capacity_ah)

    # One measurement per panel, all sharing the time axis (no double axes).
    panels = [
        (table["voltage_v"], "Voltage (V)"),
        (table["current_a"], "Current (A)\n(< 0 = discharge)"),
        (table["temperature_c"], "Cell temperature (°C)"),
        (soc_percent, "Reference SOC (%)"),
    ]
    figure, axes = plt.subplots(len(panels), 1, figsize=(10, 8.5), sharex=True)
    for axis, (values, label) in zip(axes, panels):
        axis.plot(time_min, values, color=BLUE, linewidth=0.8)
        axis.set_ylabel(label, color=GREY)
        style_axis(axis)
    axes[3].set_ylim(0, 105)
    axes[-1].set_xlabel("Time (min)", color=GREY)

    temperature_c = file_row["ambient_temperature_c"]
    figure.suptitle(f"{file_row['descriptor']} drive cycle at {temperature_c} °C, LG HG2 cell, "
                    f"starting full", x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_capacity(capacity, reference_ah, output_path):
    """Capacity against temperature for the slow (C/20) and the 1C discharge."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    temperature_c = capacity["ambient_temperature_c"]
    axis.plot(temperature_c, capacity["c20_capacity_ah"], marker="o", markersize=8,
              color=BLUE, linewidth=2, label="C/20 discharge (0.15 A)")
    has_1c = capacity["capacity_1c_ah"].notna()
    axis.plot(temperature_c[has_1c], capacity["capacity_1c_ah"][has_1c], marker="o", markersize=8,
              color=ORANGE, linewidth=2, label="1C discharge (3 A), no valid test at 40 °C")
    axis.axhline(reference_ah, color=GREY, linewidth=1, linestyle="--")
    axis.text(temperature_c.min(), reference_ah + 0.03,
              f"reference capacity {reference_ah:.3f} Ah (C/20 at 25 °C)", color=GREY, fontsize=9)
    axis.set_xlabel("Chamber temperature (°C)", color=GREY)
    axis.set_ylabel("Charge taken out, full to 2.8 V (Ah)", color=GREY)
    axis.set_ylim(1.4, 3.0)
    axis.legend(frameon=False, loc="lower right")
    style_axis(axis)
    axis.set_title("The cold cell gives out less charge, more so at higher current",
                   loc="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def style_axis(axis):
    """Light grid and quiet axes, so the data stands out."""
    axis.grid(True, color="#e5e5e5", linewidth=0.6)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#bbbbbb")
    axis.tick_params(colors=GREY)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = list_test_files()

    # Reference capacity from the slow discharge at 25 degC.
    c20_25 = files[(files["kind"] == "c20") & (files["ambient_temperature_c"] == 25)].iloc[0]
    capacity_ah = reference_capacity_ah(c20_25["path"])
    print(f"Reference capacity (C/20 at 25 degC): {capacity_ah:.4f} Ah")

    tests = capacity_tests(files)
    tests.to_csv(OUTPUT_DIR / "capacity_tests.csv", index=False, float_format="%.4f")
    capacity = capacity_by_temperature(tests)
    capacity.to_csv(OUTPUT_DIR / "capacity_by_temperature.csv", index=False, float_format="%.4f")

    quality = drive_cycle_quality(files, capacity_ah)
    quality.to_csv(OUTPUT_DIR / "drive_cycle_quality.csv", index=False, float_format="%.4f")

    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print("\nCapacity tests:")
        print(tests.drop(columns="file_name").round(3).to_string(index=False))
        print("\nCapacity by temperature, valid tests only (Ah):")
        print(capacity.round(3).to_string(index=False))
        print("\nDrive cycles:")
        columns = ["ambient_temperature_c", "drive_cycle", "duration_h", "removed_rows",
                   "start_temperature_c", "max_discharge_current_a", "counter_charge_ah",
                   "counter_minus_integrated_ah", "end_soc_percent", "usable", "problems"]
        print(quality[columns].round(3).to_string(index=False))

    usable = quality[quality["usable"]]
    summary = {
        "reference_capacity_ah": round(capacity_ah, 4),
        "drive_cycle_files": len(quality),
        "usable_drive_cycle_files": len(usable),
        "excluded": quality.loc[~quality["usable"], ["ambient_temperature_c", "drive_cycle", "problems"]]
                           .to_dict(orient="records"),
        "largest_counter_minus_integrated_ah_in_usable_files":
            round(float(usable["counter_minus_integrated_ah"].abs().max()), 4),
        "end_soc_percent_by_temperature": usable.groupby("ambient_temperature_c")["end_soc_percent"]
                                                .mean().round(1).to_dict(),
    }
    with open(OUTPUT_DIR / "stage1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print("\n" + json.dumps(summary, indent=2, default=str))

    # Plots: the same drive cycle (UDDS) warm and cold.
    for temperature_c, name in [(25, "udds_25degc.png"), (-10, "udds_n10degc.png")]:
        file_row = files[(files["descriptor"] == "UDDS") &
                         (files["ambient_temperature_c"] == temperature_c)].iloc[0]
        plot_drive_cycle(file_row, capacity_ah, OUTPUT_DIR / name)
    plot_capacity(capacity, capacity_ah, OUTPUT_DIR / "capacity_by_temperature.png")
    print(f"\nPlots written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
