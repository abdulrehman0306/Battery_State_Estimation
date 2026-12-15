"""Stage 1, ageing data: load, check and summarise the KIT ageing cells.

Outputs in results/stage1/:
    ageing_checkups.csv          capacity of every cell at every check-up
    ageing_resistance_50soc.csv  pulse resistance at 50 % SOC, room temperature
    ageing_cells_summary.csv     one row per cell
    ageing_summary.json          key numbers of the data quality check
    ageing_overview.png          state of health against days or cycles
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.kit_ageing import load_cell_conditions, load_checkup_capacity, load_pulse_resistance  # noqa: E402

OUTPUT_DIR = REPO_DIR / "results" / "stage1"

# One colour per ageing temperature (fixed order, cold to warm).
TEMPERATURE_COLOURS = {0: "#257de0", 10: "#00b894", 25: "#f2a600", 40: "#ec4647"}
GREY = "#666666"


def summarise_cells(conditions, capacity, resistance):
    """One row per cell: how long it was tested and how much it aged."""
    valid = capacity[capacity["valid"]]
    rows = []
    for cell_id, cell in valid.groupby("cell_id"):
        steps_ah = cell["capacity_ah"].diff()
        cell_resistance = resistance[resistance["cell_id"] == cell_id]
        rows.append({
            "cell_id": cell_id,
            "checkups": len(cell),
            "cold_checkups_removed": int((~capacity.loc[capacity["cell_id"] == cell_id, "valid"]).sum()),
            "days_tested": cell["days_since_start"].iloc[-1],
            "equivalent_full_cycles": cell["equivalent_full_cycles"].iloc[-1],
            "first_capacity_ah": cell["capacity_ah"].iloc[0],
            "last_capacity_ah": cell["capacity_ah"].iloc[-1],
            "last_soh_percent": cell["soh_percent"].iloc[-1],
            "capacity_rises": int((steps_ah > 0).sum()),
            "largest_rise_ah": max(0.0, steps_ah.max()),
            "last_r_10ms_growth_percent": cell_resistance["r_10ms_growth_percent"].iloc[-1]
                                          if len(cell_resistance) else float("nan"),
        })
    summary = pd.DataFrame(rows)
    return conditions.merge(summary, on="cell_id")


def plot_overview(conditions, capacity, output_path):
    """State of health of every cell: calendar cells against days,
    cyclic and profile cells against equivalent full cycles."""
    data = capacity[capacity["valid"]].merge(conditions[["cell_id", "age_type", "temperature_c"]],
                                             on="cell_id")
    panels = [("calendar", "days_since_start", "Days"),
              ("cyclic", "equivalent_full_cycles", "Equivalent full cycles"),
              ("profile", "equivalent_full_cycles", "Equivalent full cycles")]

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for axis, (age_type, x_column, x_label) in zip(axes, panels):
        group = data[data["age_type"] == age_type]
        for cell_id, cell in group.groupby("cell_id"):
            colour = TEMPERATURE_COLOURS[cell["temperature_c"].iloc[0]]
            axis.plot(cell[x_column], cell["soh_percent"], color=colour, linewidth=1.0, alpha=0.75)
        axis.set_title(f"{age_type.capitalize()} ageing ({group['cell_id'].nunique()} cells)",
                       loc="left", fontsize=11)
        axis.set_xlabel(x_label, color=GREY)
        axis.grid(True, color="#e5e5e5", linewidth=0.6)
        for side in ["top", "right"]:
            axis.spines[side].set_visible(False)
        axis.tick_params(colors=GREY)
    axes[0].set_ylabel("Capacity / first capacity (%)", color=GREY)
    axes[0].set_ylim(30, 102)

    # Legend: one entry per temperature.
    handles = [plt.Line2D([0], [0], color=colour, linewidth=2, label=f"{temperature} °C")
               for temperature, colour in TEMPERATURE_COLOURS.items()]
    axes[0].legend(handles=handles, title="Ageing temperature", frameon=False, loc="lower left")
    figure.suptitle("KIT ageing data: 228 LG INR18650HG2 cells, capacity at room temperature check-ups",
                    x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    conditions = load_cell_conditions()
    capacity = load_checkup_capacity()
    resistance = load_pulse_resistance(capacity)

    capacity.to_csv(OUTPUT_DIR / "ageing_checkups.csv", index=False, float_format="%.5f")
    resistance.to_csv(OUTPUT_DIR / "ageing_resistance_50soc.csv", index=False, float_format="%.4f")
    cells = summarise_cells(conditions, capacity, resistance)
    cells.to_csv(OUTPUT_DIR / "ageing_cells_summary.csv", index=False, float_format="%.4f")

    valid = capacity[capacity["valid"]]
    first_checkup = valid.groupby("cell_id").first()
    rises = valid.assign(step=valid.groupby("cell_id")["capacity_ah"].diff())
    rises = rises[rises["step"] > 0]
    summary = {
        "cells": int(conditions["cell_id"].nunique()),
        "test_conditions": int(conditions["parameter_id"].nunique()),
        "cells_per_type": conditions["age_type"].value_counts().to_dict(),
        "checkups": int(len(capacity)),
        "cold_checkups_removed": capacity.loc[~capacity["valid"], ["cell_id", "checkup_number",
                                                                   "start_temperature_c"]]
                                          .round(2).to_dict(orient="records"),
        "checkups_per_cell_min_median_max": [int(cells["checkups"].min()), int(cells["checkups"].median()),
                                             int(cells["checkups"].max())],
        "first_capacity_ah_min_mean_max": [round(first_checkup["capacity_ah"].min(), 4),
                                           round(first_checkup["capacity_ah"].mean(), 4),
                                           round(first_checkup["capacity_ah"].max(), 4)],
        "test_period": [str(capacity["time"].min().date()), str(capacity["time"].max().date())],
        "lowest_last_soh_percent": round(cells["last_soh_percent"].min(), 1),
        "cells_below_80_percent_soh": int((cells["last_soh_percent"] < 80).sum()),
        "capacity_rises_between_checkups": int(len(rises)),
        "largest_capacity_rise_ah": round(rises["step"].max(), 4),
        "pulse_tests_at_50_soc": int(len(resistance)),
    }
    with open(OUTPUT_DIR / "ageing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))

    # Per test condition: mean over the three cells.
    by_condition = cells.groupby(["parameter_id", "description"], as_index=False)[
        ["checkups", "days_tested", "equivalent_full_cycles", "last_soh_percent",
         "last_r_10ms_growth_percent"]].mean()
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(by_condition.round(1).to_string(index=False))

    plot_overview(conditions, capacity, OUTPUT_DIR / "ageing_overview.png")
    print(f"\nWritten to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
