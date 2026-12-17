"""Stage 4: EKF on the real drive cycles.

Data split (used again for the neural network in Stage 5):
    tuning set: the eight Mixed cycles (40 usable files over six temperatures)
    test set:   UDDS, HWFET, LA92 and US06 (22 usable files)
The noise settings are chosen on the tuning set only. The test set is run
once, with the chosen settings.

Three situations a BMS meets (CONDITIONS below):
    start_100        right start (the cell is full and the filter knows it)
    start_60         wrong start: the filter believes 60 %, the cell is full
    offset_plus_50ma right start, but the current sensor reads 50 mA too
                     high (added on purpose, as in Stage 3)

Steps:
1. Tuning. For the 1RC and the 2RC model, run every combination of voltage
   noise and SOC noise on every tuning cycle in all three situations.
   Score: SOC RMSE, averaged over the tuning cycles and the three
   situations. Lowest score wins. Scoring all three matters: on this lab
   data the current sensor is nearly perfect, so a filter tuned only for
   it would learn to trust coulomb counting completely and then drift
   with a real sensor offset just as coulomb counting does.
2. The model (1RC or 2RC) with the lower tuning score is the main result.
3. Final run of both models with their chosen settings on all 62 cycles,
   in all three situations.

Outputs in results/stage4/:
    tuning_grid.csv           score of every setting, both models
    ekf_errors.csv            one row per drive cycle, model and situation
    error_by_temperature.csv  test set summary per temperature
    ekf_against_coulomb_counting.csv   test set, same three situations
    stage4_summary.json
    tuning_grid.png, ekf_udds_25degc.png, ekf_udds_n20degc.png,
    recovery_from_60.png, soc_rmse_by_temperature.png
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.coulomb_counting import soc_error_metrics  # noqa: E402
from src.ekf import NoiseSettings, load_grid_model, run_ekf  # noqa: E402
from src.lg_data import clean_test, list_test_files, load_test  # noqa: E402
from src.reference_soc import reference_soc_percent  # noqa: E402

OUTPUT_DIR = REPO_DIR / "results" / "stage4"
STAGE1_DIR = REPO_DIR / "results" / "stage1"
STAGE2_DIR = REPO_DIR / "results" / "stage2"

TEST_CYCLES = ["UDDS", "HWFET", "LA92", "US06"]
VOLTAGE_NOISE_GRID_V = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
SOC_NOISE_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]   # % SOC per sqrt(hour)
# name: (start SOC the filter assumes in %, current sensor offset in A)
CONDITIONS = {"start_100": (100.0, 0.0), "start_60": (60.0, 0.0), "offset_plus_50ma": (100.0, 0.05)}
RECOVERY_BAND_PERCENT = 5.0
SETTLE_TIME_S = 60.0
WORKERS = 4

MODEL_COLOURS = {1: "#257de0", 2: "#f47230"}
TEMPERATURE_COLOURS = {-20: "#6a4ce2", -10: "#00b894", 0: "#257de0",
                       10: "#f2a600", 25: "#008a17", 40: "#ec4647"}
GREY = "#666666"


def style_axis(axis):
    """Light grid and quiet axes, so the data stands out."""
    axis.grid(True, color="#e5e5e5", linewidth=0.6)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#bbbbbb")
    axis.tick_params(colors=GREY)


def usable_drive_cycles():
    """Usable drive cycle files (Stage 1 check), with their set."""
    quality = pd.read_csv(STAGE1_DIR / "drive_cycle_quality.csv")
    usable = {(row.ambient_temperature_c, row.drive_cycle) for row in quality.itertuples() if row.usable}
    files = list_test_files()
    cycles = files[files["kind"] == "drive_cycle"]
    cycles = cycles[[(r.ambient_temperature_c, r.descriptor) in usable for r in cycles.itertuples()]].copy()
    cycles["set"] = np.where(cycles["descriptor"].isin(TEST_CYCLES), "test", "tuning")
    return cycles.reset_index(drop=True)


def recovery_time_s(time_s, error_percent):
    """Time until the error is first inside +-RECOVERY_BAND_PERCENT."""
    inside = np.flatnonzero(np.abs(error_percent) <= RECOVERY_BAND_PERCENT)
    return float(time_s[inside[0]] - time_s[0]) if len(inside) else float("nan")


def run_one_cycle(path, model, settings, keep_trace=False):
    """Run every noise setting in every situation on one drive cycle.

    Inputs: settings is a list of NoiseSettings.
    Output: dict {condition: list of metric dicts, one per setting} and,
            if asked, the time, reference SOC and estimates for plotting.
    """
    capacity_ah = model.capacity_ah
    table, _ = clean_test(load_test(path))
    reference = reference_soc_percent(table["ah_counter_ah"], capacity_ah)
    time_s = table["time_s"].to_numpy()
    metrics, trace = {}, None
    if keep_trace:
        trace = {"time_s": time_s - time_s[0], "reference": reference}
    for condition, (start_percent, offset_a) in CONDITIONS.items():
        output = run_ekf(model, time_s, table["current_a"].to_numpy() + offset_a, table["voltage_v"],
                         table["temperature_c"], np.full(len(settings), start_percent), settings)
        metrics[condition] = []
        for member in range(len(settings)):
            error = output["soc_percent"][:, member] - reference
            row = soc_error_metrics(output["soc_percent"][:, member], reference)
            recovery_s = recovery_time_s(time_s, error)
            row["recovery_time_s"] = recovery_s
            # Largest error once the filter has had a minute to settle.
            settled = time_s - time_s[0] >= SETTLE_TIME_S
            row["max_abs_error_after_1min_percent"] = float(np.max(np.abs(error[settled])))
            metrics[condition].append(row)
        if keep_trace:
            trace[condition] = {"estimate": output["soc_percent"][:, 0], "std": output["soc_std_percent"][:, 0]}
    return metrics, trace


def tune(cycles, models):
    """Score every noise setting on the tuning cycles, for each model."""
    settings = [NoiseSettings(voltage_noise_v=voltage, soc_noise_percent_per_sqrt_h=soc)
                for voltage in VOLTAGE_NOISE_GRID_V for soc in SOC_NOISE_GRID]
    tuning = cycles[cycles["set"] == "tuning"]
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for number_of_rc, model in models.items():
            jobs = [pool.submit(run_one_cycle, path, model, settings) for path in tuning["path"]]
            per_cycle = [job.result()[0] for job in jobs]
            for condition in CONDITIONS:
                for member, setting in enumerate(settings):
                    rmse = [cycle[condition][member]["rmse_percent"] for cycle in per_cycle]
                    rows.append({"number_of_rc": number_of_rc, "voltage_noise_mv": 1000 * setting.voltage_noise_v,
                                 "soc_noise_percent_per_sqrt_h": setting.soc_noise_percent_per_sqrt_h,
                                 "condition": condition, "mean_rmse_percent": float(np.mean(rmse))})
            print(f"tuned {number_of_rc}RC")
    table = pd.DataFrame(rows)
    score = table.groupby(["number_of_rc", "voltage_noise_mv", "soc_noise_percent_per_sqrt_h"],
                          as_index=False)["mean_rmse_percent"].mean()
    score = score.rename(columns={"mean_rmse_percent": "score_percent"})
    return table.merge(score, on=["number_of_rc", "voltage_noise_mv", "soc_noise_percent_per_sqrt_h"])


def final_runs(cycles, models, chosen):
    """Both models, chosen settings, all three situations, all usable cycles."""
    rows, traces = [], {}
    plot_cycles = {(25, "UDDS"), (-20, "UDDS")}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        jobs = {}
        for number_of_rc, model in models.items():
            setting = chosen[number_of_rc]
            for _, cycle in cycles.iterrows():
                key = (cycle["ambient_temperature_c"], cycle["descriptor"])
                jobs[(number_of_rc, key)] = (cycle, pool.submit(
                    run_one_cycle, cycle["path"], model, [setting], key in plot_cycles))
        for (number_of_rc, key), (cycle, job) in jobs.items():
            metrics, trace = job.result()
            if trace is not None:
                traces[(number_of_rc, key)] = trace
            for condition, condition_rows in metrics.items():
                rows.append({"ambient_temperature_c": cycle["ambient_temperature_c"],
                             "drive_cycle": cycle["descriptor"], "set": cycle["set"],
                             "number_of_rc": number_of_rc, "condition": condition, **condition_rows[0]})
    return pd.DataFrame(rows), traces


def plot_tuning(tuning, output_path):
    """Score of every setting, one panel per model (darker = better)."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    scores = tuning.drop_duplicates(["number_of_rc", "voltage_noise_mv", "soc_noise_percent_per_sqrt_h"])
    vmax = np.percentile(scores["score_percent"], 90)
    for axis, number_of_rc in zip(axes, (1, 2)):
        table = scores[scores["number_of_rc"] == number_of_rc].pivot(
            index="voltage_noise_mv", columns="soc_noise_percent_per_sqrt_h", values="score_percent")
        image = axis.imshow(table.to_numpy(), cmap="Blues_r", vmin=scores["score_percent"].min(), vmax=vmax,
                            aspect="auto", origin="lower")
        for (row, column), value in np.ndenumerate(table.to_numpy()):
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="#ffffff" if value < 0.5 * (scores["score_percent"].min() + vmax) else "#191919")
        axis.set_xticks(range(table.shape[1]), [f"{v:g}" for v in table.columns])
        axis.set_yticks(range(table.shape[0]), [f"{v:g}" for v in table.index])
        axis.set_xlabel("SOC noise (% per √h)", color=GREY)
        axis.set_ylabel("Voltage noise (mV)", color=GREY)
        axis.set_title(f"{number_of_rc}RC model: mean SOC RMSE on the tuning cycles (%)", fontsize=10, loc="left")
        axis.tick_params(colors=GREY)
    figure.colorbar(image, ax=axes, shrink=0.8, label="% SOC")
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


CONDITION_STYLE = {"start_100": ("#257de0", "right start"),
                   "start_60": ("#f47230", "starts at 60 % (truth 100 %)"),
                   "offset_plus_50ma": ("#00b894", "+50 mA sensor offset")}


def plot_cycle(traces, main_rc, key, output_path):
    """Reference SOC and the EKF in the three situations on one cycle."""
    trace = traces[(main_rc, key)]
    time_h = trace["time_s"] / 3600.0
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    axes[0].plot(time_h, trace["reference"], color="#191919", linewidth=2.0, label="reference SOC")
    for condition, (colour, label) in CONDITION_STYLE.items():
        estimate = trace[condition]["estimate"]
        axes[0].plot(time_h, estimate, color=colour, linewidth=1.0, label=f"EKF, {label}")
        axes[1].plot(time_h, estimate - trace["reference"], color=colour, linewidth=1.0, label=label)
    band = 2 * trace["start_100"]["std"]
    axes[1].fill_between(time_h, -band, band, color="#bbbbbb", alpha=0.35, linewidth=0,
                         label="EKF's own ± 2 std (right start)")
    axes[1].axhline(0.0, color="#bbbbbb", linewidth=0.8)
    axes[1].set_ylim(-6, 6)
    axes[0].set_ylabel("SOC (%)", color=GREY)
    axes[1].set_ylabel("EKF minus\nreference (% SOC)", color=GREY)
    axes[1].set_xlabel("Time (h)", color=GREY)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    for axis in axes:
        style_axis(axis)
    temperature_c, name = key
    figure.suptitle(f"EKF ({main_rc}RC model) on {name} at {temperature_c} °C "
                    f"(error panel clipped at ±6 %)", x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_recovery(traces, main_rc, output_path):
    """First minutes from the 60 % start: EKF against coulomb counting."""
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for key in [(25, "UDDS"), (-20, "UDDS")]:
        trace = traces[(main_rc, key)]
        shown = trace["time_s"] <= 120.0
        error = trace["start_60"]["estimate"][shown] - trace["reference"][shown]
        axis.plot(trace["time_s"][shown], error, color=TEMPERATURE_COLOURS[key[0]], linewidth=1.2,
                  marker="o", markersize=2, label=f"EKF, UDDS at {key[0]} °C")
    axis.axhline(-40.0, color=GREY, linewidth=1.2, linestyle="--", label="coulomb counting (stays at -40 %)")
    axis.axhspan(-RECOVERY_BAND_PERCENT, RECOVERY_BAND_PERCENT, color="#e5e5e5", alpha=0.6, linewidth=0,
                 label=f"±{RECOVERY_BAND_PERCENT:.0f} % band")
    axis.set_xscale("symlog", linthresh=1.0)
    axis.set_xlim(0.0, 120.0)
    axis.set_xlabel("Time (s; linear up to 1 s, log scale after)", color=GREY)
    axis.set_ylabel("Estimate minus reference (% SOC)", color=GREY)
    axis.set_title("Start at 60 % when the cell is full: first 2 minutes", fontsize=10, loc="left")
    axis.legend(frameon=False, fontsize=9, loc="lower right")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_rmse_by_temperature(errors, main_rc, output_path):
    """Test set SOC RMSE per temperature: both models, right start, and the
    main model with the sensor offset."""
    test = errors[errors["set"] == "test"]
    temperatures = sorted(test["ambient_temperature_c"].unique())
    positions = np.arange(len(temperatures))
    bars = [(1, "start_100", MODEL_COLOURS[1], "1RC, right start"),
            (2, "start_100", MODEL_COLOURS[2], "2RC, right start"),
            (main_rc, "offset_plus_50ma", "#00b894", f"{main_rc}RC, +50 mA offset")]
    width = 0.27
    figure, axis = plt.subplots(figsize=(10, 4.8))
    for number, (number_of_rc, condition, colour, label) in enumerate(bars):
        part = test[(test["number_of_rc"] == number_of_rc) & (test["condition"] == condition)]
        offset = (number - 1) * width
        means = [part.loc[part["ambient_temperature_c"] == t, "rmse_percent"].mean() for t in temperatures]
        axis.bar(positions + offset, means, width=width - 0.03, color=colour, label=label)
        for position, temperature in zip(positions + offset, temperatures):
            values = part.loc[part["ambient_temperature_c"] == temperature, "rmse_percent"]
            axis.plot(np.full(len(values), position), values, "o", markersize=3, color="#191919", alpha=0.5)
    axis.set_xticks(positions, [f"{t} °C" for t in temperatures])
    axis.set_ylabel("SOC RMSE (%)", color=GREY)
    axis.set_title("EKF on the test cycles (bars: mean, dots: single cycles)", fontsize=10, loc="left")
    axis.legend(frameon=False, fontsize=9)
    style_axis(axis)
    axis.grid(False, axis="x")
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def compare_with_coulomb_counting(errors, main_rc):
    """Test set: EKF (main model) against coulomb counting from Stage 3,
    in the same three situations."""
    stage3 = pd.read_csv(REPO_DIR / "results" / "stage3" / "coulomb_counting_errors.csv")
    stage3 = stage3[stage3["drive_cycle"].isin(TEST_CYCLES)]
    stage3_case = {"start_100": "as_logged", "start_60": "start_60", "offset_plus_50ma": "offset_plus_50ma"}
    rows = []
    for condition in CONDITIONS:
        ekf = errors[(errors["set"] == "test") & (errors["number_of_rc"] == main_rc)
                     & (errors["condition"] == condition)]
        counting = stage3[stage3["case"] == stage3_case[condition]]
        for method, part in [("coulomb counting", counting), (f"EKF {main_rc}RC", ekf)]:
            rows.append({"condition": condition, "method": method, "cycles": len(part),
                         "mean_rmse_percent": part["rmse_percent"].mean(),
                         "worst_max_abs_error_percent": part["max_abs_error_percent"].max(),
                         "mean_abs_final_error_percent": part["final_error_percent"].abs().mean()})
    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    capacity_ah = json.loads((STAGE1_DIR / "stage1_summary.json").read_text())["reference_capacity_ah"]
    cycles = usable_drive_cycles()
    models = {number_of_rc: load_grid_model(STAGE2_DIR, number_of_rc, capacity_ah) for number_of_rc in (1, 2)}

    tuning = tune(cycles, models)
    tuning.to_csv(OUTPUT_DIR / "tuning_grid.csv", index=False, float_format="%.4f")
    plot_tuning(tuning, OUTPUT_DIR / "tuning_grid.png")
    best = tuning.loc[tuning.groupby("number_of_rc")["score_percent"].idxmin()]
    chosen = {int(row.number_of_rc): NoiseSettings(voltage_noise_v=row.voltage_noise_mv / 1000.0,
                                                   soc_noise_percent_per_sqrt_h=row.soc_noise_percent_per_sqrt_h)
              for row in best.itertuples()}
    main_rc = int(best.loc[best["score_percent"].idxmin(), "number_of_rc"])

    errors, traces = final_runs(cycles, models, chosen)
    errors.to_csv(OUTPUT_DIR / "ekf_errors.csv", index=False, float_format="%.4f")
    test = errors[errors["set"] == "test"]
    by_temperature = test.groupby(["number_of_rc", "condition", "ambient_temperature_c"]).agg(
        cycles=("rmse_percent", "size"), mean_rmse_percent=("rmse_percent", "mean"),
        worst_max_abs_error_percent=("max_abs_error_percent", "max"),
        worst_recovery_time_s=("recovery_time_s", "max"),
        worst_max_abs_error_after_1min_percent=("max_abs_error_after_1min_percent", "max")).reset_index()
    by_temperature.to_csv(OUTPUT_DIR / "error_by_temperature.csv", index=False, float_format="%.3f")
    comparison = compare_with_coulomb_counting(errors, main_rc)
    comparison.to_csv(OUTPUT_DIR / "ekf_against_coulomb_counting.csv", index=False, float_format="%.3f")

    plot_cycle(traces, main_rc, (25, "UDDS"), OUTPUT_DIR / "ekf_udds_25degc.png")
    plot_cycle(traces, main_rc, (-20, "UDDS"), OUTPUT_DIR / "ekf_udds_n20degc.png")
    plot_recovery(traces, main_rc, OUTPUT_DIR / "recovery_from_60.png")
    plot_rmse_by_temperature(errors, main_rc, OUTPUT_DIR / "soc_rmse_by_temperature.png")

    def summary_of(part):
        return {"cycles": int(len(part)), "mean_rmse_percent": round(float(part["rmse_percent"].mean()), 3),
                "worst_max_abs_error_percent": round(float(part["max_abs_error_percent"].max()), 3),
                "worst_recovery_time_s": round(float(part["recovery_time_s"].max()), 2),
                "worst_max_abs_error_after_1min_percent":
                    round(float(part["max_abs_error_after_1min_percent"].max()), 3)}

    summary = {
        "tuning_cycles": int((cycles["set"] == "tuning").sum()),
        "test_cycles": int((cycles["set"] == "test").sum()),
        "chosen_settings": {f"{n}rc": {"voltage_noise_mv": 1000 * s.voltage_noise_v,
                                       "soc_noise_percent_per_sqrt_h": s.soc_noise_percent_per_sqrt_h,
                                       "tuning_score_percent": round(float(best.loc[best["number_of_rc"] == n,
                                                                                    "score_percent"].iloc[0]), 3)}
                            for n, s in chosen.items()},
        "main_model": f"{main_rc}rc",
        "test_set": {f"{n}rc_{condition}": summary_of(test[(test["number_of_rc"] == n)
                                                          & (test["condition"] == condition)])
                     for n in (1, 2) for condition in CONDITIONS},
    }
    (OUTPUT_DIR / "stage4_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(comparison.round(3).to_string(index=False))
    print(by_temperature.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
