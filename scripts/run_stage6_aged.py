"""Stage 6, part 2: SOC estimation on aged cells, and a simple model update.

Cells: the 12 KIT cells that drive a WLTP profile from 100 % (4.2 V) at
0, 10, 25 and 40 degC (see src/kit_drives.py). From each cell, the first
complete drive after every check-up is used, so the drives follow the
cell from new to aged.

Each drive is estimated
    as if the cell were still new (what the spec asks):
        coulomb counting with the cell's first check-up capacity
        EKF with the Stage 2 model and that capacity
        neural network from Stage 5 (main network, three seeds)
    with a simple update from the cell's most recent check-up before the
    drive (what a BMS could learn from recent data):
        coulomb counting with the latest capacity
        EKF with the latest capacity
        EKF with the latest capacity and R0 scaled by the measured growth
            of the 10 ms pulse resistance
The neural network has no capacity or resistance inside it that could be
updated; it would need training on aged-cell data.

Nothing is tuned here: the EKF noise settings are the ones chosen in
Stage 4 on the McMaster tuning cycles, the networks are the Stage 5 ones.

Outputs in results/stage6/:
    aged_drive_errors.csv     one row per drive, method and model
    aged_error_by_soh.csv     mean errors in bands of state of health
    aged_summary.json
    error_vs_soh.png          error against state of health, new-cell models
    update_recovery.png       how much the update recovers
    aged_drive_example.png    one aged drive in detail
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.coulomb_counting import coulomb_counting_soc, soc_error_metrics  # noqa: E402
from src.ekf import NoiseSettings, load_grid_model, run_ekf  # noqa: E402
from src.kit_drives import DRIVE_CELLS, cut_drive, drive_windows, load_log, reference_soc_percent  # noqa: E402
from src.neural_network import load_network, make_features, predict_soc_percent  # noqa: E402

STAGE1_DIR = REPO_DIR / "results" / "stage1"
STAGE2_DIR = REPO_DIR / "results" / "stage2"
STAGE4_DIR = REPO_DIR / "results" / "stage4"
STAGE5_DIR = REPO_DIR / "results" / "stage5"
OUTPUT_DIR = REPO_DIR / "results" / "stage6"

MIN_BLOCKS = 10            # a complete drive has 13-15 WLTP blocks
NETWORK_SEEDS = [0, 1, 2]
EXAMPLE_CELL = "P071-1"    # 25 degC
EXAMPLE_SOH_PERCENT = 80.0
SOH_BANDS = [100, 95, 90, 85, 80, 75, 70, 0]
WORKERS = 4

METHODS = {   # label: (method, model)
    "coulomb counting, new cell": ("coulomb counting", "new cell"),
    "EKF, new cell": ("EKF", "new cell"),
    "neural network": ("neural network", "new cell"),
    "coulomb counting, capacity updated": ("coulomb counting", "capacity updated"),
    "EKF, capacity updated": ("EKF", "capacity updated"),
    "EKF, capacity and R0 updated": ("EKF", "capacity and R0 updated"),
}
METHOD_COLOURS = {"coulomb counting": "#666666", "EKF": "#f47230", "neural network": "#257de0"}
GREY = "#666666"


def unix_seconds(times):
    return (pd.to_datetime(times) - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()


def checkup_history(cell_id):
    """Capacity and pulse resistance growth of one cell at each check-up."""
    checkups = pd.read_csv(STAGE1_DIR / "ageing_checkups.csv")
    checkups = checkups[(checkups["cell_id"] == cell_id) & checkups["valid"]].copy()
    resistance = pd.read_csv(STAGE1_DIR / "ageing_resistance_50soc.csv")
    resistance = resistance[resistance["cell_id"] == cell_id][["checkup_number", "r_10ms_growth_percent"]]
    checkups = checkups.merge(resistance, on="checkup_number", how="left")
    checkups["unix_s"] = unix_seconds(checkups["time"])
    # A check-up without a pulse test keeps the growth of the one before.
    checkups["r_10ms_growth_percent"] = checkups["r_10ms_growth_percent"].ffill().fillna(0.0)
    return checkups.reset_index(drop=True)


def drives_to_use(cell_id, checkups):
    """The first complete drive after each check-up."""
    windows = drive_windows(cell_id)
    windows = windows[windows["blocks"] >= MIN_BLOCKS]
    chosen = []
    for index, checkup in checkups.iterrows():
        after = windows[windows["start_s"] > checkup["unix_s"]]
        if index + 1 < len(checkups):
            after = after[after["end_s"] < checkups.loc[index + 1, "unix_s"]]
        if len(after):
            chosen.append({**after.iloc[0].to_dict(), "latest_checkup": index})
    return pd.DataFrame(chosen)


def estimate_one_drive(drive, checkups, latest, grid_new, networks, noise):
    """All estimates for one drive. Returns (reference, dict of estimates, info)."""
    new_capacity_ah = checkups["capacity_ah"].iloc[0]
    # True capacity at the time of the drive: between the check-ups before
    # and after it.
    true_capacity_ah = float(np.interp(drive["start_unix_s"], checkups["unix_s"], checkups["capacity_ah"]))
    latest_capacity_ah = checkups.loc[latest, "capacity_ah"]
    r0_factor = 1.0 + checkups.loc[latest, "r_10ms_growth_percent"] / 100.0

    time_s, current_a, voltage_v, temperature_c = (drive["time_s"], drive["current_a"], drive["voltage_v"],
                                                   drive["temperature_c"])
    reference = reference_soc_percent(time_s, current_a, true_capacity_ah)
    features = make_features(time_s, voltage_v, current_a, temperature_c)

    def ekf(model):
        return run_ekf(model, time_s, current_a, voltage_v, temperature_c, 100.0, noise)["soc_percent"][:, 0]

    grid_capacity = replace(grid_new, capacity_ah=latest_capacity_ah)
    grid_both = replace(grid_capacity, r0_ohm=grid_new.r0_ohm * r0_factor)
    estimates = {
        "coulomb counting, new cell": coulomb_counting_soc(time_s, current_a, new_capacity_ah),
        "EKF, new cell": ekf(grid_new),
        "neural network": np.mean([predict_soc_percent(n, features) for n in networks], axis=0),
        "coulomb counting, capacity updated": coulomb_counting_soc(time_s, current_a, latest_capacity_ah),
        "EKF, capacity updated": ekf(grid_capacity),
        "EKF, capacity and R0 updated": ekf(grid_both),
    }
    info = {"true_capacity_ah": true_capacity_ah, "new_capacity_ah": new_capacity_ah,
            "latest_capacity_ah": latest_capacity_ah, "r0_factor": r0_factor,
            "soh_percent": 100.0 * true_capacity_ah / new_capacity_ah,
            "mean_cell_temperature_c": float(np.mean(temperature_c)),
            "duration_h": time_s[-1] / 3600.0, "charge_out_ah": -float(np.trapezoid(current_a, time_s)) / 3600.0}
    return reference, estimates, info


def run_cell(cell_id):
    """Every chosen drive of one cell. Returns (rows, example trace or None)."""
    summary4 = json.loads((STAGE4_DIR / "stage4_summary.json").read_text())["chosen_settings"]["2rc"]
    noise = NoiseSettings(voltage_noise_v=summary4["voltage_noise_mv"] / 1000.0,
                          soc_noise_percent_per_sqrt_h=summary4["soc_noise_percent_per_sqrt_h"])
    networks = [load_network(STAGE5_DIR / f"nn_without_10c_seed{seed}.pt") for seed in NETWORK_SEEDS]
    checkups = checkup_history(cell_id)
    grid_new = load_grid_model(STAGE2_DIR, 2, checkups["capacity_ah"].iloc[0])
    log = load_log(cell_id)
    drives = drives_to_use(cell_id, checkups)

    rows, traces = [], []
    for drive_number, chosen in drives.iterrows():
        drive = cut_drive(log, chosen["start_s"], chosen["end_s"])
        reference, estimates, info = estimate_one_drive(drive, checkups, int(chosen["latest_checkup"]), grid_new,
                                                        networks, noise)
        base = {"cell_id": cell_id, "drive": drive_number,
                "date": str(pd.to_datetime(chosen["start_s"], unit="s").date()),
                "latest_checkup": int(chosen["latest_checkup"]), **info}
        for label, estimate in estimates.items():
            method, model = METHODS[label]
            rows.append({**base, "method": method, "model": model, **soc_error_metrics(estimate, reference)})
        if cell_id == EXAMPLE_CELL:
            traces.append((info["soh_percent"], drive["time_s"], reference, estimates))
    example = None
    if traces:
        example = min(traces, key=lambda trace: abs(trace[0] - EXAMPLE_SOH_PERCENT))
    print(f"{cell_id}: {len(drives)} drives, state of health {rows[-1]['soh_percent']:.1f} % at the last one",
          flush=True)
    return rows, example


def style_axis(axis):
    axis.grid(True, color="#e5e5e5", linewidth=0.6)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#bbbbbb")
    axis.tick_params(colors=GREY)


def plot_error_vs_soh(errors, output_path):
    """SOC RMSE of each drive against the cell's state of health, with
    the new-cell models."""
    new = errors[errors["model"] == "new cell"]
    figure, axis = plt.subplots(figsize=(9, 5.2))
    for method, colour in METHOD_COLOURS.items():
        part = new[new["method"] == method]
        axis.scatter(part["soh_percent"], part["rmse_percent"], s=14, color=colour, alpha=0.55, linewidth=0)
        binned = part.groupby(pd.cut(part["soh_percent"].clip(upper=99.99), np.arange(40, 105, 5)), observed=True)
        centres = [interval.mid for interval in binned.groups]
        axis.plot(centres, binned["rmse_percent"].mean().to_numpy(), "-", color=colour, linewidth=2.2,
                  label=f"{method} (line: mean per 5 % band)")
    axis.invert_xaxis()
    axis.set_xlabel("State of health: capacity / first capacity (%)", color=GREY)
    axis.set_ylabel("SOC RMSE over the drive (%)", color=GREY)
    axis.set_title("12 KIT cells, one WLTP drive after each check-up; every method assumes a new cell",
                   loc="left", fontsize=10)
    axis.legend(frameon=False, fontsize=9, loc="upper left")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_update(by_band, output_path):
    """Mean SOC RMSE per state-of-health band, before and after the update."""
    labels = [("coulomb counting", "new cell", "coulomb counting, new cell", "#666666", "-"),
              ("coulomb counting", "capacity updated", "coulomb counting, capacity updated", "#666666", "--"),
              ("EKF", "new cell", "EKF, new cell", "#f47230", "-"),
              ("EKF", "capacity updated", "EKF, capacity updated", "#f47230", "--"),
              ("EKF", "capacity and R0 updated", "EKF, capacity and R0 updated", "#f47230", ":"),
              ("neural network", "new cell", "neural network (no update possible)", "#257de0", "-")]
    bands = by_band["soh_band"].drop_duplicates().tolist()
    positions = np.arange(len(bands))
    figure, axis = plt.subplots(figsize=(9, 5.2))
    for method, model, label, colour, style in labels:
        part = by_band[(by_band["method"] == method) & (by_band["model"] == model)].set_index("soh_band")
        axis.plot(positions, [part.loc[b, "mean_rmse_percent"] for b in bands], style, marker="o", color=colour,
                  linewidth=2, markersize=5, label=label)
    axis.set_xticks(positions, bands)
    axis.set_xlabel("State of health band (%)", color=GREY)
    axis.set_ylabel("Mean SOC RMSE over the drives (%)", color=GREY)
    axis.set_title("Updating capacity (and R0) from the latest check-up", loc="left", fontsize=10)
    axis.set_ylim(0, None)
    axis.legend(frameon=False, fontsize=9, loc="upper left")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_example(example, output_path):
    soh, time_s, reference, estimates = example
    time_h = time_s / 3600.0
    shown = [("coulomb counting, new cell", "#666666", "-"), ("EKF, new cell", "#f47230", "-"),
             ("neural network", "#257de0", "-"), ("EKF, capacity and R0 updated", "#f47230", "--")]
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    axes[0].plot(time_h, reference, color="#191919", linewidth=2.0, label="reference SOC")
    for label, colour, style in shown:
        axes[0].plot(time_h, estimates[label], style, color=colour, linewidth=1.0, label=label)
        axes[1].plot(time_h, estimates[label] - reference, style, color=colour, linewidth=1.0, label=label)
    axes[1].axhline(0.0, color="#bbbbbb", linewidth=0.8)
    axes[0].set_ylabel("SOC (%)", color=GREY)
    axes[1].set_ylabel("Estimate minus\nreference (% SOC)", color=GREY)
    axes[1].set_xlabel("Time (h)", color=GREY)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    for axis in axes:
        style_axis(axis)
    figure.suptitle(f"KIT cell {EXAMPLE_CELL} (WLTP, 25 °C) at {soh:.0f} % state of health",
                    x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, example = [], None
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for cell_rows, cell_example in pool.map(run_cell, DRIVE_CELLS):
            rows += cell_rows
            example = cell_example or example
    errors = pd.DataFrame(rows)
    errors["ambient_temperature_c"] = errors["cell_id"].map(
        {cell: temperature for cell, temperature in zip(DRIVE_CELLS, np.repeat([0, 10, 25, 40], 3))})
    errors.to_csv(OUTPUT_DIR / "aged_drive_errors.csv", index=False, float_format="%.4f")

    labels = [f"{low}-{high}" for high, low in zip(SOH_BANDS[:-1], SOH_BANDS[1:])]
    # A few early drives read slightly above the first capacity (100.x %);
    # they belong to the top band.
    errors["soh_band"] = pd.cut(errors["soh_percent"].clip(upper=99.99), SOH_BANDS[::-1], labels=labels[::-1],
                                right=False)
    by_band = errors.groupby(["soh_band", "method", "model"], observed=True, sort=False).agg(
        drives=("rmse_percent", "size"), mean_rmse_percent=("rmse_percent", "mean"),
        mean_max_abs_error_percent=("max_abs_error_percent", "mean"),
        mean_final_error_percent=("final_error_percent", "mean")).reset_index()
    by_band["soh_band"] = pd.Categorical(by_band["soh_band"], labels, ordered=True)
    by_band = by_band.sort_values(["soh_band", "method", "model"])
    by_band.to_csv(OUTPUT_DIR / "aged_error_by_soh.csv", index=False, float_format="%.3f")

    plot_error_vs_soh(errors, OUTPUT_DIR / "error_vs_soh.png")
    plot_update(by_band[by_band["drives"] > 0], OUTPUT_DIR / "update_recovery.png")
    plot_example(example, OUTPUT_DIR / "aged_drive_example.png")

    summary = {"cells": int(errors["cell_id"].nunique()),
               "drives": int(errors[["cell_id", "drive"]].drop_duplicates().shape[0]),
               "soh_range_percent": [round(errors["soh_percent"].min(), 1), round(errors["soh_percent"].max(), 1)],
               "example_drive_soh_percent": round(example[0], 1)}
    (OUTPUT_DIR / "aged_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(by_band.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
