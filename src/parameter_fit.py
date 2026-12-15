"""Identify the circuit model parameters from the HPPC pulse tests.

The HPPC test of each temperature steps the cell down from full to empty
in SOC levels about 5 to 10 % apart. At every level it does the same thing:

    1 h rest -> pulse block -> 0.9 A discharge to the next level -> 1 h rest
    pulse block = 4 discharge pulses (10 s, 1C to 6C) each followed by 40 s
                  rest, and 4 charge pulses (10 s) each followed by 610 s rest
                  (at low temperature the currents are smaller)

One "segment" is everything from the end of one 1 h rest to the end of
the next: the pulses, the 0.9 A step and the following rest. For every
segment the model parameters (R0, R1, tau1 and for the two-RC model also
R2, tau2) are chosen so that the model voltage matches the measured
voltage as closely as possible (least squares). The result is a table of
parameters against SOC (the SOC of the pulses) for each temperature.

Why the whole segment and not only the pulses: the pulses last 10 s, so
they show the fast processes. The 15 min step and the 1 h rest after it
show the slow ones (lithium diffusion), which matter on a drive cycle that
discharges the cell for hours. Parameters fitted on the pulses alone
predicted the step and rest of the same HPPC test badly (errors of 40 to
90 mV at -20 degC), so they are not used.

The lowest level of each test has no next rest (the step runs to the
cut-off voltage), so it is not fitted. Below the lowest fitted SOC the
model uses the parameters of the lowest fitted level.

The OCV used in the fit is the measured rest voltage at the start of the
segment, plus the change of the OCV curve over the SOC change. The OCV
curve passes through the rest point at the end of the segment too, so an
error in the OCV curve's absolute level cannot leak into the parameters.
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.battery_model import PARAMETERS_1RC, PARAMETERS_2RC, rc_voltage
from src.ocv import MIN_REST_S, REST_CURRENT_LIMIT_A, ocv_from_soc, rest_periods, soc_from_counter

# Allowed range of each parameter in the fit: wide, so the limits only
# stop the fit from running off to meaningless values.
BOUNDS_1RC = {"r0_ohm": (1e-4, 1.0), "r1_ohm": (1e-5, 1.0), "tau1_s": (0.1, 3000.0)}
BOUNDS_2RC = {"r0_ohm": (1e-4, 1.0), "r1_ohm": (1e-5, 1.0), "tau1_s": (0.1, 3000.0),
              "r2_ohm": (1e-5, 1.0), "tau2_s": (0.1, 3000.0)}

# Starting time constants in seconds. A fit can stop in a local minimum,
# so it is started from each of these and the best result is kept.
START_TAUS_1RC = [(10.0,), (100.0,), (1000.0,)]
START_TAUS_2RC = [(2.0, 100.0), (10.0, 300.0), (50.0, 1000.0)]


def pulse_blocks(hppc_table, capacity_ah):
    """Find the pulse blocks of one HPPC test.

    A block starts at the end of a one-hour rest (the first block starts at
    the beginning of the test, with the full cell) and ends at the last
    rest sample before the 1 A discharge to the next SOC level.

    Output: list of (first_index, last_index, soc_percent at start)
    """
    current_a = hppc_table["current_a"].to_numpy()
    ah_counter_ah = hppc_table["ah_counter_ah"].to_numpy()
    end_of_discharge = int(np.argmin(ah_counter_ah))

    long_rests = [period for period in rest_periods(hppc_table, MIN_REST_S) if period[1] <= end_of_discharge]
    starts = [0] + [last for _, last in long_rests]
    region_ends = [first for first, _ in long_rests] + [end_of_discharge]

    blocks = []
    for start, region_end in zip(starts, region_ends):
        resting = np.flatnonzero(np.abs(current_a[start:region_end]) < REST_CURRENT_LIMIT_A)
        if len(resting) == 0:
            continue
        end = start + resting[-1]
        if end - start < 100:
            continue  # no pulses in this region
        blocks.append((start, end, soc_from_counter(ah_counter_ah[start], capacity_ah)))
    return blocks


def block_ocv(block, capacity_ah, ambient_temperature_c, ocv_table):
    """OCV during one block: measured start voltage plus the OCV change."""
    soc_percent = soc_from_counter(block["ah_counter_ah"], capacity_ah)
    ocv_change_v = (ocv_from_soc(soc_percent, ambient_temperature_c, ocv_table)
                    - ocv_from_soc(soc_percent[0], ambient_temperature_c, ocv_table)[0])
    return block["voltage_v"].iloc[0] + ocv_change_v


def model_voltage_constant(values, names, time_s, current_a, ocv_v):
    """Model voltage with one constant parameter set (used in the fit)."""
    parameters = dict(zip(names, values))
    voltage_v = ocv_v + parameters["r0_ohm"] * current_a
    voltage_v = voltage_v + rc_voltage(time_s, current_a, parameters["r1_ohm"], parameters["tau1_s"])
    if "r2_ohm" in parameters:
        voltage_v = voltage_v + rc_voltage(time_s, current_a, parameters["r2_ohm"], parameters["tau2_s"])
    return voltage_v


def sample_weights(time_s):
    """Weight of each sample in the fit: the time it stands for, in seconds.

    The logger records every 0.1 s around the pulses but only every 10 s
    during the 0.9 A step and late in long rests. Without weights the fit
    would care far more about the pulses than about the slow parts. With
    these weights every second of the test counts the same, which is also
    how the drive cycle check counts (one error value every 0.1 s).
    """
    step_s = np.diff(time_s)
    return np.append(step_s, step_s[-1])


def fit_block(block, ocv_v, number_of_rc):
    """Least squares fit of the model parameters to one segment.

    The fit works on the logarithm of each parameter: the values span
    several orders of magnitude (milliohms to ohms, 0.1 s to 3000 s), and
    a log scale treats a factor of two the same at every size.

    Output: dict of fitted parameters plus the fit error rmse_mv
            (time weighted, so it is the RMS error per second of test)
    """
    names = PARAMETERS_1RC if number_of_rc == 1 else PARAMETERS_2RC
    bounds = BOUNDS_1RC if number_of_rc == 1 else BOUNDS_2RC
    time_s = block["time_s"].to_numpy()
    current_a = block["current_a"].to_numpy()
    voltage_v = block["voltage_v"].to_numpy()

    # Starting guess: R0 from the voltage jump at the start of the first
    # pulse, the RC resistances a fraction of it.
    first_pulse = np.flatnonzero(np.abs(current_a) > 0.5)[0]
    jump_v = voltage_v[first_pulse] - voltage_v[max(first_pulse - 1, 0)]
    r0_guess = np.clip(jump_v / current_a[first_pulse], 2e-3, 0.5)
    lower = [np.log(bounds[name][0]) for name in names]
    upper = [np.log(bounds[name][1]) for name in names]

    weights = sample_weights(time_s)
    root_weights = np.sqrt(weights / weights.sum())

    def residual(log_values):
        error_v = model_voltage_constant(np.exp(log_values), names, time_s, current_a, ocv_v) - voltage_v
        return root_weights * error_v

    best = None
    for taus in (START_TAUS_1RC if number_of_rc == 1 else START_TAUS_2RC):
        guess = {"r0_ohm": r0_guess, "r1_ohm": 0.5 * r0_guess, "tau1_s": taus[0],
                 "r2_ohm": 0.5 * r0_guess, "tau2_s": taus[-1]}
        start = [np.log(np.clip(guess[name], *bounds[name])) for name in names]
        result = least_squares(residual, start, bounds=(lower, upper), x_scale=1.0)
        if best is None or result.cost < best.cost:
            best = result

    fitted = dict(zip(names, np.exp(best.x)))
    if number_of_rc == 2 and fitted["tau1_s"] > fitted["tau2_s"]:
        # The two pairs are interchangeable; name the faster one pair 1.
        fitted["r1_ohm"], fitted["r2_ohm"] = fitted["r2_ohm"], fitted["r1_ohm"]
        fitted["tau1_s"], fitted["tau2_s"] = fitted["tau2_s"], fitted["tau1_s"]
    # The weights add up to 1, so the sum of squares is the mean square error.
    fitted["rmse_mv"] = 1000.0 * np.sqrt(np.sum(best.fun ** 2))
    return fitted


def fit_segments(hppc_table, capacity_ah):
    """Index ranges of the segments used in the fit.

    A segment runs from the end of one 1 h rest to the end of the next.
    The lowest SOC level is left out: its step runs to the cut-off voltage
    and there is no measured rest after it to end the segment the same way.

    Output: list of (first_index, last_index, soc_percent at the pulses)
    """
    blocks = pulse_blocks(hppc_table, capacity_ah)
    return [(first, blocks[number + 1][0], soc_percent)
            for number, (first, _, soc_percent) in enumerate(blocks[:-1])]


def fit_hppc_test(hppc_table, ambient_temperature_c, capacity_ah, ocv_table, number_of_rc):
    """Fit every segment of one HPPC test.

    Output: DataFrame, one row per SOC level: temperature_c, soc_percent,
            the parameters, rmse_mv (fit error on that segment)
    """
    rows = []
    for first, last, soc_percent in fit_segments(hppc_table, capacity_ah):
        segment = hppc_table.iloc[first:last + 1].reset_index(drop=True)
        ocv_v = block_ocv(segment, capacity_ah, ambient_temperature_c, ocv_table)
        fitted = fit_block(segment, ocv_v, number_of_rc)
        rows.append({"temperature_c": ambient_temperature_c, "soc_percent": soc_percent, **fitted})
    return pd.DataFrame(rows)
