"""Inspect every LG HG2 test file and write a data quality summary.

For each file it reports the number of samples, the duration, the time
step, the ranges of voltage, current and temperature, the charge moved,
and any data problems (missing values, time going backwards, gaps).

Output: results/stage1/lg_file_summary.csv (one row per file)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.lg_data import list_test_files, load_test  # noqa: E402

OUTPUT_FILE = REPO_DIR / "results" / "stage1" / "lg_file_summary.csv"


def summarise_test(table):
    """Return the quality numbers of one loaded test as a dict."""
    time_s = table["time_s"].to_numpy()
    current_a = table["current_a"].to_numpy()
    time_step_s = np.diff(time_s)

    # Charge moved, found by integrating the current over time
    # (trapezoid rule). Negative means charge taken out of the cell.
    integrated_charge_ah = np.trapezoid(current_a, time_s) / 3600.0

    return {
        "samples": len(table),
        "duration_h": (time_s[-1] - time_s[0]) / 3600.0 if len(table) > 1 else 0.0,
        "median_step_s": np.median(time_step_s) if len(time_step_s) else np.nan,
        "max_step_s": time_step_s.max() if len(time_step_s) else np.nan,
        "steps_not_increasing": int((time_step_s <= 0).sum()),
        "missing_values": int(table.isna().sum().sum()),
        "voltage_min_v": table["voltage_v"].min(),
        "voltage_max_v": table["voltage_v"].max(),
        "current_min_a": current_a.min(),
        "current_max_a": current_a.max(),
        "temperature_start_c": table["temperature_c"].iloc[0],
        "temperature_min_c": table["temperature_c"].min(),
        "temperature_max_c": table["temperature_c"].max(),
        "ah_counter_start_ah": table["ah_counter_ah"].iloc[0],
        "ah_counter_end_ah": table["ah_counter_ah"].iloc[-1],
        "integrated_charge_ah": integrated_charge_ah,
    }


def main():
    files = list_test_files()
    rows = []
    for _, file_row in files.iterrows():
        table = load_test(file_row["path"])
        summary = summarise_test(table)
        rows.append({**file_row.drop("path").to_dict(), **summary})

    result = pd.DataFrame(rows)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False, float_format="%.4f")
    print(f"Wrote {OUTPUT_FILE} ({len(result)} files)")

    # Short overview on screen: everything except the many charge files.
    shown = result[result["kind"] != "charge"]
    columns = ["ambient_temperature_c", "descriptor", "samples", "duration_h", "median_step_s",
               "max_step_s", "voltage_min_v", "voltage_max_v", "current_min_a", "current_max_a",
               "temperature_start_c", "temperature_max_c", "ah_counter_end_ah", "integrated_charge_ah"]
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_columns", 30):
        print(shown[columns].round(3).to_string(index=False))
        problems = result[(result["missing_values"] > 0) | (result["steps_not_increasing"] > 0)]
        print("\nFiles with missing values or time not increasing:")
        print(problems[["folder", "file_name", "missing_values", "steps_not_increasing"]].to_string(index=False)
              if len(problems) else "  none")


if __name__ == "__main__":
    main()
