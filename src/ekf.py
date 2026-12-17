"""Extended Kalman filter (EKF) for SOC, built on the Stage 2 circuit model.

The idea in two steps, repeated for every sample:

1. Predict. Move the state forward with the model: the SOC by coulomb
   counting, the RC voltages by their exact step response. The model is
   not perfect, so the uncertainty of the state (the matrix P) grows a
   little each step, by the process noise Q.
2. Correct. The model also says what the terminal voltage should be for
   the predicted state. Compare it with the measured voltage. The
   difference (the "innovation") is used to nudge the state. How hard to
   nudge is the Kalman gain K. It weighs the state uncertainty P against
   the voltage noise R: if the state is uncertain and the voltage is
   reliable, trust the voltage; if the opposite, trust the prediction.

"Extended" means the voltage is not a straight-line function of the SOC
(the OCV curve bends), so the filter uses its slope at the current
estimate, dOCV/dSOC, as if it were straight there.

State, for the two-RC model: x = [soc_percent, v1_v, v2_v]
(the one-RC model drops v2_v). Current is positive when charging.

    predict:  soc  <- soc + 100 * I * dt / (3600 * capacity)
              v_j  <- a_j * v_j + R_j * (1 - a_j) * I,  a_j = exp(-dt / tau_j)
    voltage:  V    =  OCV(soc, T) + R0 * I + v1 + v2

The filter is written so it can run several settings at once (a "batch"):
every state value is an array with one entry per setting. This makes the
noise tuning fast, because one pass over a drive cycle tests all settings.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

SOC_STEP_PERCENT = 0.5
SOC_GRID_PERCENT = np.arange(0.0, 100.0 + SOC_STEP_PERCENT / 2, SOC_STEP_PERCENT)


@dataclass
class GridModel:
    """The circuit model on a fixed grid: one row per test temperature,
    one column per 0.5 % SOC. Looking values up on a fixed grid is fast,
    which matters when the filter runs a million samples."""

    temperatures_c: np.ndarray
    ocv_v: np.ndarray
    r0_ohm: np.ndarray
    r_ohm: list      # one array per RC pair
    tau_s: list      # one array per RC pair
    capacity_ah: float

    @property
    def number_of_rc(self):
        return len(self.r_ohm)


def build_grid_model(ocv_table, parameter_table, number_of_rc, capacity_ah):
    """Put the Stage 2 OCV curves and fitted parameters on the SOC grid.

    The parameters were fitted at SOC levels about 10 % apart; between
    them they are interpolated linearly, outside them the nearest level
    is used (the same rule as the Stage 2 model).
    """
    temperatures_c = np.sort(ocv_table["temperature_c"].unique()).astype(float)

    def on_grid(table, column):
        rows = []
        for temperature_c in temperatures_c:
            curve = table[table["temperature_c"] == temperature_c].sort_values("soc_percent")
            rows.append(np.interp(SOC_GRID_PERCENT, curve["soc_percent"], curve[column]))
        return np.array(rows)

    pairs = range(1, number_of_rc + 1)
    return GridModel(
        temperatures_c=temperatures_c,
        ocv_v=on_grid(ocv_table, "ocv_v"),
        r0_ohm=on_grid(parameter_table, "r0_ohm"),
        r_ohm=[on_grid(parameter_table, f"r{pair}_ohm") for pair in pairs],
        tau_s=[on_grid(parameter_table, f"tau{pair}_s") for pair in pairs],
        capacity_ah=capacity_ah,
    )


def temperature_weights(model, temperature_c):
    """For each sample: the row of the lower neighbouring test temperature
    and the weight of the upper one (0 = all lower, 1 = all upper)."""
    clipped = np.clip(np.asarray(temperature_c, dtype=float), model.temperatures_c[0], model.temperatures_c[-1])
    upper = np.clip(np.searchsorted(model.temperatures_c, clipped), 1, len(model.temperatures_c) - 1)
    lower = upper - 1
    weight = (clipped - model.temperatures_c[lower]) / (model.temperatures_c[upper] - model.temperatures_c[lower])
    return lower, weight


@dataclass
class NoiseSettings:
    """The tuning knobs of the filter (all standard deviations).

    voltage_noise_v: how far the measured voltage may be from the model
        voltage. This covers model error, not only sensor noise, so it is
        much larger than the sensor's own noise.
    soc_noise_percent_per_sqrt_h: how fast the SOC prediction loses
        accuracy (current sensor and capacity errors). Variance grows by
        this squared per hour.
    rc_noise_v_per_sqrt_s: the same for each RC voltage.
    initial_soc_std_percent: how unsure the filter is about its start SOC.
    initial_rc_std_v: how unsure it is about the start RC voltages.
    """

    voltage_noise_v: float = 0.02
    soc_noise_percent_per_sqrt_h: float = 1.0
    rc_noise_v_per_sqrt_s: float = 0.001
    initial_soc_std_percent: float = 20.0
    initial_rc_std_v: float = 0.01


def run_ekf(model, time_s, current_a, voltage_v, temperature_c, initial_soc_percent, noise):
    """Run the EKF over one measured record.

    Inputs:
        model: GridModel
        time_s, current_a, voltage_v, temperature_c: measured, one per sample
        initial_soc_percent: start SOC the filter assumes; a number or an
            array (one per setting in the batch)
        noise: NoiseSettings, or a list of them (one per setting)
    Output: dict of arrays shaped (samples, settings):
        soc_percent (estimate after each correction),
        soc_std_percent (the filter's own uncertainty, sqrt of P[0, 0]),
        voltage_error_v (measured minus predicted voltage, the innovation)

    The model values (OCV, R0, R_j, tau_j) are looked up once per sample,
    at the predicted SOC, and used for both the correction and the next
    prediction. They change slowly with SOC, so this saves time without
    changing the result in a way that matters.
    """
    noises = noise if isinstance(noise, list) else [noise]
    batch = max(len(noises), np.size(initial_soc_percent))
    if len(noises) == 1:
        noises = noises * batch
    time_s = np.asarray(time_s, dtype=float)
    current_a = np.asarray(current_a, dtype=float)
    voltage_v = np.asarray(voltage_v, dtype=float)
    step_s = np.append(np.diff(time_s), 0.0)
    lower_rows, upper_weights = temperature_weights(model, temperature_c)

    pairs = model.number_of_rc
    size = 1 + pairs
    # All model tables in one array, so one lookup per sample serves them
    # all: rows 0 OCV, 1 R0, then R_j and tau_j of each RC pair.
    tables = np.stack([model.ocv_v, model.r0_ohm] + model.r_ohm + model.tau_s)
    last_column = tables.shape[2] - 2
    columns = np.arange(batch)

    voltage_variance = np.array([n.voltage_noise_v ** 2 for n in noises])
    soc_rate = np.array([n.soc_noise_percent_per_sqrt_h ** 2 / 3600.0 for n in noises])  # per second
    rc_rate = np.array([n.rc_noise_v_per_sqrt_s ** 2 for n in noises])

    # State and its uncertainty, one entry per setting.
    soc = np.broadcast_to(np.asarray(initial_soc_percent, dtype=float), (batch,)).copy()
    rc = np.zeros((pairs, batch))
    covariance = np.zeros((batch, size, size))
    covariance[:, 0, 0] = [n.initial_soc_std_percent ** 2 for n in noises]
    for pair in range(pairs):
        covariance[:, 1 + pair, 1 + pair] = [n.initial_rc_std_v ** 2 for n in noises]
    diagonal = np.arange(1, size)
    h = np.ones((batch, size, 1))      # dV/dstate: [dOCV/dSOC, 1, 1]
    f = np.ones((batch, size, 1))      # state transition: diag(1, a_1, a_2)

    samples = len(time_s)
    soc_out = np.empty((samples, batch))
    std_out = np.empty((samples, batch))
    innovation_out = np.empty((samples, batch))
    charge_per_amp_second = 100.0 / (3600.0 * model.capacity_ah)

    for k in range(samples):
        current = current_a[k]

        # Look up the model at the predicted SOC and the cell temperature.
        weight = upper_weights[k]
        blended = (1.0 - weight) * tables[:, lower_rows[k]] + weight * tables[:, lower_rows[k] + 1]
        position = soc / SOC_STEP_PERCENT
        column = np.minimum(np.maximum(position.astype(int), 0), last_column)
        left = blended[:, column]
        right = blended[:, column + 1]
        slope = right - left
        fraction = position - column
        # OCV continues in a straight line beyond 0 and 100 % (so an
        # estimate outside the range is still pulled back); the
        # parameters keep their edge values.
        ocv = left[0] + fraction * slope[0]
        values = left[1:] + np.clip(fraction, 0.0, 1.0) * slope[1:]
        r0 = values[0]
        rc_resistance = values[1:1 + pairs]
        rc_tau = values[1 + pairs:]

        # Correct: compare the measured voltage with the model voltage.
        predicted_v = ocv + r0 * current + rc.sum(axis=0)
        h[:, 0, 0] = slope[0] / SOC_STEP_PERCENT
        ph = covariance @ h                                    # P H^T
        innovation_variance = (h[:, :, 0] * ph[:, :, 0]).sum(axis=1) + voltage_variance
        gain = ph[:, :, 0] / innovation_variance[:, None]      # K
        innovation = voltage_v[k] - predicted_v
        soc = soc + gain[:, 0] * innovation
        rc = rc + gain[:, 1:].T * innovation
        # P <- P - K S K^T  (the uncertainty shrinks after a measurement)
        covariance = covariance - innovation_variance[:, None, None] * (gain[:, :, None] * gain[:, None, :])

        soc_out[k] = soc
        std_out[k] = np.sqrt(covariance[:, 0, 0])
        innovation_out[k] = innovation

        # Predict: move the state to the next sample with the model.
        decay = np.exp(-step_s[k] / rc_tau)
        rc = decay * rc + rc_resistance * (1.0 - decay) * current
        soc = soc + charge_per_amp_second * current * step_s[k]
        # P <- F P F^T + Q, with F = diag(1, a_1, a_2).
        f[:, 1:, 0] = decay.T
        covariance = covariance * f * f.transpose(0, 2, 1)
        covariance[columns, 0, 0] += soc_rate * step_s[k]
        covariance[:, diagonal, diagonal] += (rc_rate * step_s[k])[:, None]

    return {"soc_percent": soc_out, "soc_std_percent": std_out, "voltage_error_v": innovation_out}


def load_grid_model(stage2_dir, number_of_rc, capacity_ah):
    """Build the GridModel from the Stage 2 result files."""
    ocv_table = pd.read_csv(stage2_dir / "ocv_curves.csv")
    parameter_table = pd.read_csv(stage2_dir / f"parameters_{number_of_rc}rc.csv")
    return build_grid_model(ocv_table, parameter_table, number_of_rc, capacity_ah)
