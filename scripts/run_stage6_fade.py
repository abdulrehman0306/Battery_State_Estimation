"""Stage 6, part 1: capacity fade and resistance growth per test condition.

Uses the KIT result data loaded in Stage 1 (results/stage1/ageing_*.csv).

Outputs in results/stage6/:
    fade_by_condition.csv   one row per test condition (mean of 3 cells)
    fade_by_cell.csv        one row per cell
    lasting_capacity_rises.csv
    calendar_fade.png       resting cells: what storage SOC and temperature do
    cyclic_fade.png         cycled cells: voltage window, current and temperature
    resistance_vs_fade.png  resistance growth against capacity fade
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.ageing_trends import (COMPARE_CYCLES, COMPARE_DAYS, by_condition,  # noqa: E402
                               cell_values_at_compare_point, lasting_capacity_rises)
from src.kit_ageing import load_cell_conditions  # noqa: E402

STAGE1_DIR = REPO_DIR / "results" / "stage1"
OUTPUT_DIR = REPO_DIR / "results" / "stage6"

TEMPERATURE_COLOURS = {0: "#257de0", 10: "#00b894", 25: "#f2a600", 40: "#ec4647"}
GREY = "#666666"
WINDOWS = [(2.5, 4.2, "2.50-4.20 V (0-100 %)"), (3.249, 4.2, "3.25-4.20 V (10-100 %)"),
           (3.249, 4.092, "3.25-4.09 V (10-90 %)")]
RATES = [(0.33, 0.33), (0.33, 1.0), (1.0, 1.0), (1.67, 1.0)]


def style_axis(axis):
    axis.grid(True, color="#e5e5e5", linewidth=0.6)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#bbbbbb")
    axis.tick_params(colors=GREY)


def plot_calendar(conditions_table, output_path):
    """Capacity after 300 days of rest against the storage SOC."""
    calendar = conditions_table[conditions_table["age_type"] == "calendar"]
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for temperature, colour in TEMPERATURE_COLOURS.items():
        part = calendar[calendar["temperature_c"] == temperature].sort_values("storage_soc_percent")
        axis.plot(part["storage_soc_percent"], part["soh_at_compare_percent"], "-o", color=colour,
                  linewidth=2, markersize=6, label=f"{temperature} °C")
        axis.vlines(part["storage_soc_percent"], part["soh_at_compare_min_percent"],
                    part["soh_at_compare_max_percent"], color=colour, linewidth=1)
    axis.set_xticks([10, 50, 90, 100])
    axis.set_xlabel("Storage SOC (%)", color=GREY)
    axis.set_ylabel("Capacity after 300 days\n(% of first check-up)", color=GREY)
    axis.set_title("Resting cells: higher SOC and higher temperature age faster\n"
                   "(mean of 3 cells; the short lines span the 3 cells)", loc="left", fontsize=10)
    axis.legend(title="Storage temperature", frameon=False, loc="lower left")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_cyclic(conditions_table, output_path):
    """Capacity after 300 equivalent full cycles, as a grid of numbers.

    Rows: charge and discharge rate; columns: temperature; one panel per
    voltage window. Where no cell reached 300 cycles, the cell shows how
    far the cells got instead.
    """
    cyclic = conditions_table[conditions_table["age_type"] == "cyclic"]
    temperatures = sorted(TEMPERATURE_COLOURS)
    colour_map = plt.get_cmap("Blues")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for axis, (v_min, v_max, window_label) in zip(axes, WINDOWS):
        for row, (charge, discharge) in enumerate(RATES):
            for column, temperature in enumerate(temperatures):
                match = cyclic[np.isclose(cyclic["v_min_v"], v_min, atol=0.01) &
                               np.isclose(cyclic["v_max_v"], v_max, atol=0.01) &
                               np.isclose(cyclic["charge_rate_c"], charge, atol=0.01) &
                               np.isclose(cyclic["discharge_rate_c"], discharge, atol=0.01) &
                               (cyclic["temperature_c"] == temperature)].iloc[0]
                soh = match["soh_at_compare_percent"]
                if np.isfinite(soh):
                    # 100 % -> white, 75 % -> dark blue
                    shade = colour_map(np.clip((100.0 - soh) / 25.0, 0.0, 1.0) * 0.85)
                    axis.add_patch(plt.Rectangle((column, row), 0.96, 0.96, color=shade))
                    text_colour = "#ffffff" if soh < 86 else "#191919"
                    axis.text(column + 0.48, row + 0.48, f"{soh:.0f} %", ha="center", va="center",
                              fontsize=11, color=text_colour)
                else:
                    axis.add_patch(plt.Rectangle((column, row), 0.96, 0.96, facecolor="#ffffff",
                                                 edgecolor="#bbbbbb", hatch="///", linewidth=0.6))
                    axis.text(column + 0.48, row + 0.48,
                              f"ended at\n{match['last_x_mean']:.0f} cycles\n({match['last_soh_percent']:.0f} %)",
                              ha="center", va="center", fontsize=8, color="#191919",
                              bbox={"facecolor": "#ffffff", "edgecolor": "none", "pad": 1})
        axis.set_xlim(0, len(temperatures))
        axis.set_ylim(len(RATES), 0)
        axis.set_xticks(np.arange(len(temperatures)) + 0.48, [f"{t} °C" for t in temperatures])
        axis.set_yticks(np.arange(len(RATES)) + 0.48, [f"+{c:.2f}C / -{d:.2f}C" for c, d in RATES])
        axis.set_title(window_label, loc="left", fontsize=10)
        axis.tick_params(length=0, colors=GREY)
        for side in axis.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Charge / discharge rate", color=GREY)
    figure.suptitle("Cycled cells: capacity after 300 equivalent full cycles (% of first check-up, "
                    "mean of 3 cells)", x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_resistance_vs_fade(cell_values, output_path):
    """Resistance growth against capacity loss at the comparison point."""
    markers = {"calendar": "s", "cyclic": "o", "profile": "^"}
    figure, axis = plt.subplots(figsize=(8, 5))
    for age_type, marker in markers.items():
        for temperature, colour in TEMPERATURE_COLOURS.items():
            part = cell_values[(cell_values["age_type"] == age_type) &
                               (cell_values["temperature_c"] == temperature)]
            axis.scatter(100.0 - part["soh_at_compare_percent"], part["r_10ms_growth_at_compare_percent"],
                         s=28, marker=marker, color=colour, edgecolor="#ffffff", linewidth=0.6)
    axis.axhline(0.0, color="#bbbbbb", linewidth=0.8)
    type_handles = [plt.Line2D([0], [0], marker=m, linestyle="", color=GREY, label=t)
                    for t, m in markers.items()]
    temperature_handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=c, label=f"{t} °C")
                           for t, c in TEMPERATURE_COLOURS.items()]
    axis.legend(handles=type_handles + temperature_handles, frameon=False, fontsize=9, ncol=2,
                loc="upper left")
    axis.set_xlabel("Capacity loss (% of first check-up)", color=GREY)
    axis.set_ylabel("Growth of the 10 ms pulse resistance\nat 50 % SOC, room temperature (%)", color=GREY)
    axis.set_title(f"Each cell at its comparison point ({COMPARE_DAYS:.0f} days resting, "
                   f"{COMPARE_CYCLES:.0f} cycles otherwise)", loc="left", fontsize=10)
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    conditions = load_cell_conditions()
    checkups = pd.read_csv(STAGE1_DIR / "ageing_checkups.csv")
    resistance = pd.read_csv(STAGE1_DIR / "ageing_resistance_50soc.csv")

    cell_values = cell_values_at_compare_point(conditions, checkups, resistance)
    cell_values.to_csv(OUTPUT_DIR / "fade_by_cell.csv", index=False, float_format="%.3f")
    table = by_condition(cell_values)
    table.to_csv(OUTPUT_DIR / "fade_by_condition.csv", index=False, float_format="%.2f")
    rises = lasting_capacity_rises(checkups)
    rises.to_csv(OUTPUT_DIR / "lasting_capacity_rises.csv", index=False, float_format="%.2f")

    plot_calendar(table, OUTPUT_DIR / "calendar_fade.png")
    plot_cyclic(table, OUTPUT_DIR / "cyclic_fade.png")
    plot_resistance_vs_fade(cell_values, OUTPUT_DIR / "resistance_vs_fade.png")

    reached = cell_values.dropna(subset=["soh_at_compare_percent", "r_10ms_growth_at_compare_percent"])
    correlation = np.corrcoef(100.0 - reached["soh_at_compare_percent"],
                              reached["r_10ms_growth_at_compare_percent"])[0, 1]
    print(f"cells at comparison point: {len(reached)} of {len(cell_values)}; "
          f"correlation of capacity loss and resistance growth: {correlation:.2f}")
    print(rises.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
