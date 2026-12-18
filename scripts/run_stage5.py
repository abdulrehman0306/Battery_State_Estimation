"""Stage 5: neural network SOC estimator, and all three methods compared.

Data split (by drive cycle and temperature, never by random samples):
    training:   Mixed1 to Mixed6 at the training temperatures
    validation: Mixed7 and Mixed8 at the training temperatures (early stopping)
    test:       UDDS, HWFET, LA92, US06 at all six temperatures (as in Stage 4)

Two networks, each trained three times with different random seeds:
    without_10c:  never sees 10 degC (a temperature between training
                  temperatures). This is the main network.
    without_n20c: never sees -20 degC (colder than any training temperature).
Each network is then tested on the temperature it never saw and on the
ones it did.

Training uses one sample per second (every 10th logged sample); the test
uses every logged sample, like the other methods.

Outputs in results/stage5/:
    nn_errors.csv            every network, seed, test cycle and situation
    nn_training_history.csv  training and validation error per epoch
    unseen_temperature.csv   seen against unseen temperature
    method_comparison.csv    the one comparison table (test set)
    method_comparison_by_temperature.csv
    stage5_summary.json
    nn_<network>_seed<n>.pt  trained network weights
    method_comparison.png, nn_training.png, methods_udds_10degc.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.coulomb_counting import coulomb_counting_soc, soc_error_metrics  # noqa: E402
from src.drive_cycles import TEST_CYCLES, usable_drive_cycles  # noqa: E402
from src.ekf import NoiseSettings, load_grid_model, run_ekf  # noqa: E402
from src.lg_data import clean_test, load_test  # noqa: E402
from src.neural_network import make_features, predict_soc_percent, train_network  # noqa: E402
from src.reference_soc import reference_soc_percent  # noqa: E402

OUTPUT_DIR = REPO_DIR / "results" / "stage5"
STAGE1_DIR = REPO_DIR / "results" / "stage1"
STAGE2_DIR = REPO_DIR / "results" / "stage2"
STAGE3_DIR = REPO_DIR / "results" / "stage3"
STAGE4_DIR = REPO_DIR / "results" / "stage4"

VALIDATION_CYCLES = ["Mixed7", "Mixed8"]
NETWORKS = {"without_10c": 10, "without_n20c": -20}   # name: temperature left out
MAIN_NETWORK = "without_10c"
SEEDS = [0, 1, 2]
TRAINING_STEP = 10                  # use every 10th sample (1 s) for training
OFFSET_A = 0.05                     # the +50 mA sensor offset of Stages 3 and 4
SITUATIONS = ["start_100", "start_60", "offset_plus_50ma"]
SITUATION_LABELS = {"start_100": "right start", "start_60": "starts at 60 % (truth 100 %)",
                    "offset_plus_50ma": "+50 mA current sensor offset"}
METHOD_COLOURS = {"coulomb counting": "#666666", "EKF 2RC": "#f47230", "neural network": "#257de0"}
GREY = "#666666"


def style_axis(axis):
    """Light grid and quiet axes, so the data stands out."""
    axis.grid(True, color="#e5e5e5", linewidth=0.6)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#bbbbbb")
    axis.tick_params(colors=GREY)


def load_all_cycles(cycles, capacity_ah):
    """Measurements, features and reference SOC of every usable cycle."""
    data = {}
    for _, cycle in cycles.iterrows():
        table, _ = clean_test(load_test(cycle["path"]))
        args = (table["time_s"], table["voltage_v"], table["current_a"], table["temperature_c"])
        data[(cycle["ambient_temperature_c"], cycle["descriptor"])] = {
            "set": cycle["set"], "table": table, "features": make_features(*args),
            "reference": reference_soc_percent(table["ah_counter_ah"], capacity_ah)}
    return data


def stack(data, keys):
    """Training-rate features and targets of several cycles, one after another."""
    features = np.concatenate([data[key]["features"][::TRAINING_STEP] for key in keys])
    targets = np.concatenate([data[key]["reference"][::TRAINING_STEP] for key in keys])
    return features, targets


def train_all(data):
    """Train every network with every seed."""
    networks, histories = {}, []
    for name, left_out_c in NETWORKS.items():
        mixed = [key for key, item in data.items() if item["set"] == "tuning" and key[0] != left_out_c]
        training = [key for key in mixed if key[1] not in VALIDATION_CYCLES]
        validation = [key for key in mixed if key[1] in VALIDATION_CYCLES]
        train_x, train_y = stack(data, training)
        validation_x, validation_y = stack(data, validation)
        for seed in SEEDS:
            network, history = train_network(train_x, train_y, validation_x, validation_y, seed=seed)
            networks[(name, seed)] = network
            histories.append(pd.DataFrame(history).assign(network=name, seed=seed))
            best = int(np.argmin(history["validation_rmse_percent"]))
            print(f"{name} seed {seed}: {len(training)} training and {len(validation)} validation cycles, "
                  f"best epoch {best}, validation RMSE {history['validation_rmse_percent'][best]:.2f} %")
    return networks, pd.concat(histories, ignore_index=True)


def test_networks(data, networks):
    """Every network and seed on every test cycle, with and without the offset.

    The network has no start value, so the 60 % start does not exist for
    it: its result there is the same as with the right start.
    """
    rows = []
    for key, item in data.items():
        if item["set"] != "test":
            continue
        table = item["table"]
        offset_features = make_features(table["time_s"], table["voltage_v"], table["current_a"] + OFFSET_A,
                                        table["temperature_c"])
        for (name, seed), network in networks.items():
            for situation, features in [("start_100", item["features"]), ("start_60", item["features"]),
                                        ("offset_plus_50ma", offset_features)]:
                metrics = soc_error_metrics(predict_soc_percent(network, features), item["reference"])
                rows.append({"network": name, "seed": seed, "ambient_temperature_c": key[0],
                             "drive_cycle": key[1], "situation": situation,
                             "temperature_seen_in_training": key[0] != NETWORKS[name], **metrics})
    return pd.DataFrame(rows)


def per_cycle_all_methods(nn_errors):
    """Test set errors of the three methods, one row per cycle and situation.

    Neural network numbers are the mean over the three seeds of the main
    network. Coulomb counting and EKF come from the Stage 3 and 4 results.
    """
    main = nn_errors[nn_errors["network"] == MAIN_NETWORK]
    nn = main.groupby(["ambient_temperature_c", "drive_cycle", "situation"], as_index=False)[
        ["rmse_percent", "max_abs_error_percent"]].mean().assign(method="neural network")

    stage3 = pd.read_csv(STAGE3_DIR / "coulomb_counting_errors.csv")
    case_to_situation = {"as_logged": "start_100", "start_60": "start_60", "offset_plus_50ma": "offset_plus_50ma"}
    counting = stage3[stage3["case"].isin(case_to_situation) & stage3["drive_cycle"].isin(TEST_CYCLES)].copy()
    counting["situation"] = counting["case"].map(case_to_situation)
    counting = counting.assign(method="coulomb counting")

    stage4 = pd.read_csv(STAGE4_DIR / "ekf_errors.csv")
    ekf = stage4[(stage4["set"] == "test") & (stage4["number_of_rc"] == 2)].rename(columns={"condition": "situation"})
    ekf = ekf.assign(method="EKF 2RC")

    columns = ["method", "situation", "ambient_temperature_c", "drive_cycle", "rmse_percent", "max_abs_error_percent"]
    return pd.concat([counting[columns], ekf[columns], nn[columns]], ignore_index=True)


def plot_comparison(by_temperature, output_path):
    """One chart: SOC RMSE per temperature for the three methods, one panel
    per situation."""
    methods = list(METHOD_COLOURS)
    temperatures = sorted(by_temperature["ambient_temperature_c"].unique())
    positions = np.arange(len(temperatures))
    width = 0.27
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for axis, situation in zip(axes, SITUATIONS):
        part = by_temperature[by_temperature["situation"] == situation]
        for number, method in enumerate(methods):
            values = [part.loc[(part["method"] == method) & (part["ambient_temperature_c"] == t),
                               "mean_rmse_percent"].iloc[0] for t in temperatures]
            shown = np.minimum(values, 10.0)
            axis.bar(positions + (number - 1) * width, shown, width=width - 0.03,
                     color=METHOD_COLOURS[method], label=method)
            for position, value in zip(positions + (number - 1) * width, values):
                if value > 10.0:  # bar cut at 10 %: write the real value on it
                    axis.annotate(f"{value:.0f}", (position, 10.0), ha="center", va="top", fontsize=8,
                                  color="#ffffff", xytext=(0, -3), textcoords="offset points")
        axis.set_xticks(positions, [f"{t} °C" for t in temperatures])
        axis.set_title(SITUATION_LABELS[situation], fontsize=10, loc="left")
        axis.set_ylim(0, 10.5)
        style_axis(axis)
        axis.grid(False, axis="x")
    axes[0].set_ylabel("SOC RMSE, mean over test cycles (%)", color=GREY)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    figure.suptitle("Three SOC methods on the test cycles (UDDS, HWFET, LA92, US06); bars cut at 10 %",
                    x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_training(histories, output_path):
    """Training and validation error per epoch for the main network."""
    figure, axis = plt.subplots(figsize=(9, 4.5))
    part = histories[histories["network"] == MAIN_NETWORK]
    for seed, group in part.groupby("seed"):
        first = seed == SEEDS[0]
        axis.plot(group["epoch"], group["train_rmse_percent"], color="#257de0", linewidth=1.0,
                  label="training cycles" if first else None)
        axis.plot(group["epoch"], group["validation_rmse_percent"], color="#f47230", linewidth=1.0,
                  label="validation cycles (Mixed7, Mixed8)" if first else None)
        best = group["validation_rmse_percent"].idxmin()
        axis.plot(group.loc[best, "epoch"], group.loc[best, "validation_rmse_percent"], "o", color="#f47230",
                  markersize=6, label="weights kept (best validation)" if first else None)
    axis.set_xlabel("Epoch (one pass over the training data)", color=GREY)
    axis.set_ylabel("SOC RMSE (%)", color=GREY)
    axis.set_ylim(0, None)
    axis.set_title("Main network, three seeds: training stops when validation stops improving",
                   fontsize=10, loc="left")
    axis.legend(frameon=False, fontsize=9)
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_methods_on_cycle(data, networks, capacity_ah, key, output_path):
    """Reference SOC and the three methods on one test cycle (right start)."""
    item = data[key]
    table = item["table"]
    time_h = (table["time_s"] - table["time_s"].iloc[0]) / 3600.0
    summary4 = json.loads((STAGE4_DIR / "stage4_summary.json").read_text())["chosen_settings"]["2rc"]
    noise = NoiseSettings(voltage_noise_v=summary4["voltage_noise_mv"] / 1000.0,
                          soc_noise_percent_per_sqrt_h=summary4["soc_noise_percent_per_sqrt_h"])
    model = load_grid_model(STAGE2_DIR, 2, capacity_ah)
    estimates = {
        "coulomb counting": coulomb_counting_soc(table["time_s"], table["current_a"], capacity_ah),
        "EKF 2RC": run_ekf(model, table["time_s"], table["current_a"], table["voltage_v"],
                           table["temperature_c"], 100.0, noise)["soc_percent"][:, 0],
        "neural network": predict_soc_percent(networks[(MAIN_NETWORK, SEEDS[0])], item["features"]),
    }
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    axes[0].plot(time_h, item["reference"], color="#191919", linewidth=2.0, label="reference SOC")
    for method, estimate in estimates.items():
        axes[0].plot(time_h, estimate, color=METHOD_COLOURS[method], linewidth=0.9, label=method)
        axes[1].plot(time_h, estimate - item["reference"], color=METHOD_COLOURS[method], linewidth=0.9, label=method)
    axes[1].axhline(0.0, color="#bbbbbb", linewidth=0.8)
    axes[0].set_ylabel("SOC (%)", color=GREY)
    axes[1].set_ylabel("Estimate minus\nreference (% SOC)", color=GREY)
    axes[1].set_xlabel("Time (h)", color=GREY)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left", ncol=3)
    for axis in axes:
        style_axis(axis)
    figure.suptitle(f"{key[1]} at {key[0]} °C, right start (the main network never saw {key[0]} °C; seed 0)",
                    x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    capacity_ah = json.loads((STAGE1_DIR / "stage1_summary.json").read_text())["reference_capacity_ah"]
    cycles = usable_drive_cycles()
    data = load_all_cycles(cycles, capacity_ah)

    networks, histories = train_all(data)
    # Keep the trained weights (a few kB each) so later stages can use the
    # same networks without training them again.
    for (name, seed), network in networks.items():
        torch.save(network.state_dict(), OUTPUT_DIR / f"nn_{name}_seed{seed}.pt")
    histories.to_csv(OUTPUT_DIR / "nn_training_history.csv", index=False, float_format="%.4f")
    nn_errors = test_networks(data, networks)
    nn_errors.to_csv(OUTPUT_DIR / "nn_errors.csv", index=False, float_format="%.4f")

    # Seen against unseen temperature: for each left-out temperature, the
    # network that never saw it against the one that did.
    right = nn_errors[nn_errors["situation"] == "start_100"]
    unseen_rows = []
    for name, left_out_c in NETWORKS.items():
        at_temperature = right[right["ambient_temperature_c"] == left_out_c]
        for network_name, part in at_temperature.groupby("network"):
            per_seed = part.groupby("seed")["rmse_percent"].mean()
            unseen_rows.append({"temperature_c": left_out_c, "network": network_name,
                                "temperature_seen_in_training": network_name != name,
                                "mean_rmse_percent": per_seed.mean(), "lowest_seed_rmse_percent": per_seed.min(),
                                "highest_seed_rmse_percent": per_seed.max(),
                                "mean_max_abs_error_percent": part["max_abs_error_percent"].mean()})
    unseen = pd.DataFrame(unseen_rows)
    unseen.to_csv(OUTPUT_DIR / "unseen_temperature.csv", index=False, float_format="%.3f")

    all_methods = per_cycle_all_methods(nn_errors)
    comparison = all_methods.groupby(["situation", "method"], sort=False).agg(
        cycles=("rmse_percent", "size"), mean_rmse_percent=("rmse_percent", "mean"),
        worst_max_abs_error_percent=("max_abs_error_percent", "max")).reset_index()
    comparison.to_csv(OUTPUT_DIR / "method_comparison.csv", index=False, float_format="%.3f")
    by_temperature = all_methods.groupby(["situation", "method", "ambient_temperature_c"], sort=False).agg(
        mean_rmse_percent=("rmse_percent", "mean"), worst_max_abs_error_percent=("max_abs_error_percent", "max")
    ).reset_index()
    by_temperature.to_csv(OUTPUT_DIR / "method_comparison_by_temperature.csv", index=False, float_format="%.3f")

    plot_comparison(by_temperature, OUTPUT_DIR / "method_comparison.png")
    plot_training(histories, OUTPUT_DIR / "nn_training.png")
    plot_methods_on_cycle(data, networks, capacity_ah, (10, "UDDS"), OUTPUT_DIR / "methods_udds_10degc.png")

    main_right = right[right["network"] == MAIN_NETWORK]
    seed_means = main_right.groupby("seed")["rmse_percent"].mean()
    summary = {
        "training_cycles_per_network": {name: int(sum(1 for k, v in data.items() if v["set"] == "tuning"
                                                      and k[0] != t and k[1] not in VALIDATION_CYCLES))
                                        for name, t in NETWORKS.items()},
        "main_network": MAIN_NETWORK,
        "main_network_test_mean_rmse_percent_per_seed": {int(s): round(float(v), 3) for s, v in seed_means.items()},
        "best_epoch_per_network_and_seed": {f"{n}_seed{s}": int(g.loc[g["validation_rmse_percent"].idxmin(), "epoch"])
                                            for (n, s), g in histories.groupby(["network", "seed"])},
    }
    (OUTPUT_DIR / "stage5_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(unseen.round(2).to_string(index=False))
    print(comparison.round(2).to_string(index=False))
    print(by_temperature[by_temperature["situation"] == "start_100"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
