"""Stage 2: OCV curves, circuit model parameters and drive cycle check.

Steps:
1. OCV against SOC per temperature (C/20 discharge corrected to the HPPC
   rest points), see src/ocv.py.
2. Parameters of the one-RC and two-RC model, fitted to the HPPC test of
   each temperature, see src/parameter_fit.py.
3. The model is run on every usable drive cycle (the measured current,
   the reference SOC and the measured cell temperature go in, a voltage
   comes out) and compared with the measured voltage. Nothing in this
   step changes the model: the drive cycles are only used for checking.

Outputs in results/stage2/:
    ocv_curves.csv             OCV on a 0.5 % SOC grid per temperature
    ocv_rest_points.csv        the measured HPPC rest points
    parameters_1rc.csv, parameters_2rc.csv   fitted parameters per SOC level
    drive_cycle_errors.csv     voltage error of every drive cycle, both models
    error_by_temperature.csv   RMSE over all drive cycle samples per temperature
    error_by_soc.csv           RMSE in 10 % SOC bands per temperature (2RC)
    stage2_summary.json        key numbers
    ocv_curves.png, parameters_2rc.png, rmse_by_temperature.png,
    error_by_soc.png, udds_model_25degc.png, udds_model_n20degc.png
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

from src.battery_model import simulate_voltage  # noqa: E402
from src.lg_data import clean_test, list_test_files, load_test  # noqa: E402
from src.ocv import build_ocv_table, ocv_from_soc  # noqa: E402
from src.parameter_fit import fit_hppc_test  # noqa: E402
from src.reference_soc import reference_soc_percent  # noqa: E402

OUTPUT_DIR = REPO_DIR / "results" / "stage2"
STAGE1_DIR = REPO_DIR / "results" / "stage1"

# One colour per test temperature, cold to warm (checked for colour
# blindness on neighbouring pairs; every line is also labelled).
TEMPERATURE_COLOURS = {-20: "#6a4ce2", -10: "#00b894", 0: "#257de0",
                       10: "#f2a600", 25: "#008a17", 40: "#ec4647"}
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#666666"
MODEL_COLOURS = {1: BLUE, 2: ORANGE}


def style_axis(axis):
    """Light grid and quiet axes, so the data stands out."""
    axis.grid(True, color="#e5e5e5", linewidth=0.6)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#bbbbbb")
    axis.tick_params(colors=GREY)


def fit_all_parameters(files, capacity_ah, ocv_table):
    """Fit both models to the HPPC test of every temperature."""
    tables = {1: [], 2: []}
    for temperature_c in sorted(files["ambient_temperature_c"].unique()):
        hppc_row = files[(files["kind"] == "hppc") & (files["ambient_temperature_c"] == temperature_c)].iloc[0]
        hppc, _ = clean_test(load_test(hppc_row["path"]))
        for number_of_rc in (1, 2):
            tables[number_of_rc].append(fit_hppc_test(hppc, temperature_c, capacity_ah, ocv_table, number_of_rc))
        print(f"fitted HPPC at {temperature_c} degC")
    return {number_of_rc: pd.concat(parts, ignore_index=True) for number_of_rc, parts in tables.items()}


def run_drive_cycles(files, usable, capacity_ah, ocv_table, parameters):
    """Run both models on every usable drive cycle.

    Output: (one row per drive cycle with error numbers,
             all samples with SOC, temperature and the error of each model)
    """
    rows = []
    samples = []
    drive_cycles = files[files["kind"] == "drive_cycle"]
    for _, file_row in drive_cycles.iterrows():
        if not usable[(file_row["ambient_temperature_c"], file_row["descriptor"])]:
            continue
        table, _ = clean_test(load_test(file_row["path"]))
        soc_percent = reference_soc_percent(table["ah_counter_ah"], capacity_ah)
        row = {"ambient_temperature_c": file_row["ambient_temperature_c"],
               "drive_cycle": file_row["descriptor"],
               "end_soc_percent": soc_percent[-1]}
        errors = {}
        for number_of_rc in (1, 2):
            model_v = simulate_voltage(table["time_s"], table["current_a"], soc_percent,
                                       table["temperature_c"], ocv_table, parameters[number_of_rc],
                                       number_of_rc)
            error_mv = 1000.0 * (model_v - table["voltage_v"].to_numpy())
            errors[number_of_rc] = error_mv
            row[f"rmse_{number_of_rc}rc_mv"] = np.sqrt(np.mean(error_mv ** 2))
            row[f"mean_error_{number_of_rc}rc_mv"] = np.mean(error_mv)
            row[f"max_abs_error_{number_of_rc}rc_mv"] = np.max(np.abs(error_mv))
        rows.append(row)
        samples.append(pd.DataFrame({
            "ambient_temperature_c": file_row["ambient_temperature_c"],
            "soc_percent": soc_percent,
            "error_1rc_mv": errors[1],
            "error_2rc_mv": errors[2],
        }))
    return pd.DataFrame(rows), pd.concat(samples, ignore_index=True)


def error_by_temperature(samples):
    """RMSE over all drive cycle samples at each temperature."""
    rows = []
    for temperature_c, group in samples.groupby("ambient_temperature_c"):
        row = {"ambient_temperature_c": temperature_c, "samples": len(group)}
        for number_of_rc in (1, 2):
            error_mv = group[f"error_{number_of_rc}rc_mv"]
            row[f"rmse_{number_of_rc}rc_mv"] = np.sqrt(np.mean(error_mv ** 2))
            row[f"mean_error_{number_of_rc}rc_mv"] = error_mv.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def error_by_soc(samples):
    """RMSE of the two-RC model in 10 % SOC bands, per temperature."""
    bands = np.arange(0, 110, 10)
    samples = samples.assign(soc_band=pd.cut(samples["soc_percent"], bands, right=False,
                                             labels=bands[:-1] + 5))
    grouped = samples.groupby(["ambient_temperature_c", "soc_band"], observed=True)
    table = grouped["error_2rc_mv"].agg(
        rmse_2rc_mv=lambda error: np.sqrt(np.mean(error ** 2)),
        mean_error_2rc_mv="mean",
        samples="size",
    ).reset_index()
    table["soc_band"] = table["soc_band"].astype(float)
    return table.rename(columns={"soc_band": "soc_band_centre_percent"})


def plot_ocv(ocv_table, rest_points, output_path):
    """OCV curves and their difference to the 25 degC curve."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    reference = ocv_table[ocv_table["temperature_c"] == 25].set_index("soc_percent")["ocv_v"]
    for temperature_c, colour in TEMPERATURE_COLOURS.items():
        curve = ocv_table[ocv_table["temperature_c"] == temperature_c]
        measured = curve[curve["measured"]]
        borrowed = curve[~curve["measured"] | (curve["soc_percent"] == measured["soc_percent"].min())]
        label = f"{temperature_c} °C"
        axes[0].plot(measured["soc_percent"], measured["ocv_v"], color=colour, linewidth=1.5, label=label)
        axes[0].plot(borrowed["soc_percent"], borrowed["ocv_v"], color=colour, linewidth=1.0, linestyle=":")
        points = rest_points[rest_points["temperature_c"] == temperature_c]
        axes[0].plot(points["soc_percent"], points["ocv_v"], "o", color=colour, markersize=4)

        difference_mv = 1000.0 * (measured["ocv_v"].to_numpy() - reference[measured["soc_percent"]].to_numpy())
        axes[1].plot(measured["soc_percent"], difference_mv, color=colour, linewidth=1.5, label=label)

    axes[0].set_ylabel("OCV (V)", color=GREY)
    axes[0].set_title("OCV against SOC (dots: 1 h rest points, dotted: no data, 25 °C shape)",
                      fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    axes[1].set_ylabel("OCV minus 25 °C OCV (mV)", color=GREY)
    axes[1].set_title("Difference to 25 °C (measured range only)", fontsize=10, loc="left")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    for axis in axes:
        axis.set_xlabel("Reference SOC (%)", color=GREY)
        style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_parameters(parameters, output_path):
    """Two-RC parameters against SOC, one line per temperature."""
    panels = [("r0_ohm", 1000.0, "R0 (mΩ)"), ("r1_ohm", 1000.0, "R1, fast pair (mΩ)"),
              ("r2_ohm", 1000.0, "R2, slow pair (mΩ)"), ("tau1_s", 1.0, "tau1 = R1·C1 (s)"),
              ("tau2_s", 1.0, "tau2 = R2·C2 (s)"), ("rmse_mv", 1.0, "Fit error on the HPPC (mV RMS)")]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True)
    for axis, (column, scale, label) in zip(axes.flat, panels):
        for temperature_c, colour in TEMPERATURE_COLOURS.items():
            curve = parameters[parameters["temperature_c"] == temperature_c]
            axis.plot(curve["soc_percent"], scale * curve[column], marker="o", markersize=4,
                      color=colour, linewidth=1.2, label=f"{temperature_c} °C")
        axis.set_title(label, fontsize=10, loc="left")
        if column in ("r1_ohm", "r2_ohm", "tau1_s", "tau2_s"):
            axis.set_yscale("log")
        style_axis(axis)
    for axis in axes[1]:
        axis.set_xlabel("SOC at the pulses (%)", color=GREY)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_rmse_by_temperature(by_temperature, cycles, output_path):
    """Bars: RMSE over all samples. Dots: RMSE of each drive cycle."""
    figure, axis = plt.subplots(figsize=(9, 4.5))
    temperatures = by_temperature["ambient_temperature_c"].to_numpy()
    positions = np.arange(len(temperatures))
    width = 0.36
    for offset, number_of_rc in [(-width / 2, 1), (width / 2, 2)]:
        values = by_temperature[f"rmse_{number_of_rc}rc_mv"].to_numpy()
        axis.bar(positions + offset, values, width=width - 0.03, color=MODEL_COLOURS[number_of_rc],
                 label=f"{number_of_rc}RC model")
        for position, value in zip(positions + offset, values):
            axis.annotate(f"{value:.0f}", (position, 0), ha="center", va="bottom", fontsize=8,
                          color="#ffffff", xytext=(0, 3), textcoords="offset points")
        for position, temperature_c in zip(positions + offset, temperatures):
            per_cycle = cycles.loc[cycles["ambient_temperature_c"] == temperature_c, f"rmse_{number_of_rc}rc_mv"]
            axis.plot(np.full(len(per_cycle), position), per_cycle, "o", markersize=3,
                      color="#191919", alpha=0.45)
    axis.set_xticks(positions, [f"{t} °C" for t in temperatures])
    axis.set_ylabel("Voltage RMSE (mV)", color=GREY)
    axis.set_title("Model voltage error on the drive cycles (bars: all samples, dots: single cycles)",
                   fontsize=10, loc="left")
    axis.legend(frameon=False, fontsize=9)
    style_axis(axis)
    axis.grid(False, axis="x")
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_error_by_soc(by_soc, output_path):
    """RMSE of the two-RC model in SOC bands, one line per temperature."""
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for temperature_c, colour in TEMPERATURE_COLOURS.items():
        curve = by_soc[by_soc["ambient_temperature_c"] == temperature_c]
        if curve.empty:
            continue
        axis.plot(curve["soc_band_centre_percent"], curve["rmse_2rc_mv"], marker="o", markersize=5,
                  color=colour, linewidth=1.5, label=f"{temperature_c} °C")
        axis.annotate(f"{temperature_c} °C", (curve["soc_band_centre_percent"].iloc[0],
                                              curve["rmse_2rc_mv"].iloc[0]),
                      color=GREY, fontsize=8, xytext=(-6, 0), textcoords="offset points",
                      ha="right", va="center")
    axis.set_xlabel("Reference SOC band (%)", color=GREY)
    axis.set_ylabel("Voltage RMSE, 2RC model (mV)", color=GREY)
    axis.set_title("Where the model fails: error by SOC on the drive cycles", fontsize=10, loc="left")
    axis.set_xlim(-8, 102)
    axis.legend(frameon=False, fontsize=9, ncol=3)
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_model_on_cycle(file_row, capacity_ah, ocv_table, parameters, output_path):
    """Measured and modelled voltage on one drive cycle, and the error."""
    table, _ = clean_test(load_test(file_row["path"]))
    soc_percent = reference_soc_percent(table["ah_counter_ah"], capacity_ah)
    time_min = (table["time_s"] - table["time_s"].iloc[0]) / 60.0
    ocv_v = ocv_from_soc(soc_percent, table["temperature_c"], ocv_table)

    figure, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                                gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(time_min, table["voltage_v"], color="#191919", linewidth=0.8, label="measured")
    axes[0].plot(time_min, ocv_v, color=GREY, linewidth=1.0, linestyle="--", label="OCV at the reference SOC")
    for number_of_rc in (1, 2):
        model_v = simulate_voltage(table["time_s"], table["current_a"], soc_percent, table["temperature_c"],
                                   ocv_table, parameters[number_of_rc], number_of_rc)
        if number_of_rc == 2:
            axes[0].plot(time_min, model_v, color=MODEL_COLOURS[2], linewidth=0.8, label="2RC model")
        axes[1].plot(time_min, 1000.0 * (model_v - table["voltage_v"].to_numpy()),
                     color=MODEL_COLOURS[number_of_rc], linewidth=0.7, label=f"{number_of_rc}RC model")
    axes[0].set_ylabel("Voltage (V)", color=GREY)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    axes[1].axhline(0.0, color="#bbbbbb", linewidth=0.8)
    axes[1].set_ylabel("Model minus\nmeasured (mV)", color=GREY)
    axes[1].set_xlabel("Time (min)", color=GREY)
    axes[1].legend(frameon=False, fontsize=9, loc="lower left", ncol=2)
    for axis in axes:
        style_axis(axis)
    temperature_c = file_row["ambient_temperature_c"]
    figure.suptitle(f"{file_row['descriptor']} at {temperature_c} °C: model against measurement "
                    f"(end SOC {soc_percent[-1]:.0f} %)", x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    capacity_ah = json.loads((STAGE1_DIR / "stage1_summary.json").read_text())["reference_capacity_ah"]
    quality = pd.read_csv(STAGE1_DIR / "drive_cycle_quality.csv")
    usable = {(row.ambient_temperature_c, row.drive_cycle): bool(row.usable) for row in quality.itertuples()}
    files = list_test_files()

    ocv_table, rest_points = build_ocv_table(files, capacity_ah)
    ocv_table.to_csv(OUTPUT_DIR / "ocv_curves.csv", index=False, float_format="%.5f")
    rest_points[["temperature_c", "soc_percent", "ocv_v"]].to_csv(
        OUTPUT_DIR / "ocv_rest_points.csv", index=False, float_format="%.5f")
    plot_ocv(ocv_table, rest_points, OUTPUT_DIR / "ocv_curves.png")
    rest_miss_mv = 1000.0 * np.max(np.abs(
        ocv_from_soc(rest_points["soc_percent"], rest_points["temperature_c"], ocv_table) - rest_points["ocv_v"]))

    parameters = fit_all_parameters(files, capacity_ah, ocv_table)
    for number_of_rc, table in parameters.items():
        table.to_csv(OUTPUT_DIR / f"parameters_{number_of_rc}rc.csv", index=False, float_format="%.6g")
    plot_parameters(parameters[2], OUTPUT_DIR / "parameters_2rc.png")

    cycles, samples = run_drive_cycles(files, usable, capacity_ah, ocv_table, parameters)
    cycles.to_csv(OUTPUT_DIR / "drive_cycle_errors.csv", index=False, float_format="%.2f")
    by_temperature = error_by_temperature(samples)
    by_temperature.to_csv(OUTPUT_DIR / "error_by_temperature.csv", index=False, float_format="%.2f")
    by_soc = error_by_soc(samples)
    by_soc.to_csv(OUTPUT_DIR / "error_by_soc.csv", index=False, float_format="%.2f")
    plot_rmse_by_temperature(by_temperature, cycles, OUTPUT_DIR / "rmse_by_temperature.png")
    plot_error_by_soc(by_soc, OUTPUT_DIR / "error_by_soc.png")

    drive_cycles = files[files["kind"] == "drive_cycle"]
    for temperature_c, name in [(25, "udds_model_25degc.png"), (-20, "udds_model_n20degc.png")]:
        file_row = drive_cycles[(drive_cycles["ambient_temperature_c"] == temperature_c)
                                & (drive_cycles["descriptor"] == "UDDS")].iloc[0]
        plot_model_on_cycle(file_row, capacity_ah, ocv_table, parameters, OUTPUT_DIR / name)

    summary = {
        "reference_capacity_ah": capacity_ah,
        "ocv_rest_points": len(rest_points),
        "ocv_max_miss_at_rest_points_mv": round(float(rest_miss_mv), 2),
        "lowest_measured_ocv_soc_percent": {
            int(t): float(ocv_table[(ocv_table["temperature_c"] == t) & ocv_table["measured"]]["soc_percent"].min())
            for t in sorted(ocv_table["temperature_c"].unique())},
        "fitted_soc_levels": len(parameters[2]),
        "hppc_fit_rmse_mv_median": {f"{n}rc": round(float(parameters[n]["rmse_mv"].median()), 2) for n in (1, 2)},
        "drive_cycles_checked": len(cycles),
        "rmse_all_samples_mv": {f"{n}rc": round(float(np.sqrt(np.mean(samples[f'error_{n}rc_mv'] ** 2))), 2)
                                for n in (1, 2)},
    }
    (OUTPUT_DIR / "stage2_summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print(by_temperature.round(1).to_string(index=False))
    print(cycles.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
