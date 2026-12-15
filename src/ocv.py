"""Open circuit voltage (OCV) against state of charge, per temperature.

The OCV is the cell voltage after a long rest, when no current flows and
all internal processes have settled. It depends mainly on the SOC, which
is why a BMS can use the voltage to estimate the SOC.

How the curve is built at each temperature (two tests of the LG data):

1. The relaxed rest points of the HPPC test. Before each pulse block the
   cell rests for one hour at a known SOC. The voltage at the end of the
   rest is a direct, but sparse (about every 10 % SOC), OCV measurement.
   The full cell at the start of the test gives the 100 % point.
2. The slow C/20 discharge (0.15 A). It gives a dense curve with the right
   shape, but it sits a little below the OCV, because even 0.15 A needs
   some voltage to push charge out of the cell (up to 76 mV at -20 degC).

The curve is the C/20 discharge voltage plus a correction that is
interpolated between the rest points, so it passes exactly through every
measured rest point and follows the C/20 shape between them.

The charge half of the C/20 test is not used: more charge went in than
came out (up to 0.19 Ah), so its SOC axis cannot be trusted.

Below the lowest rest point of a temperature (24 % at -20 degC, 3 % at
25 degC) the curve is not trusted: near empty, even C/20 is far from rest.
There the 25 degC curve is used, shifted to join the curve of that
temperature without a step.
"""

import numpy as np
import pandas as pd

from src.lg_data import clean_test, load_test
from src.lookup import interpolate_soc_temperature

SOC_GRID_PERCENT = np.arange(0.0, 100.0 + 0.5, 0.5)
MIN_REST_S = 1800.0          # a rest this long counts as an OCV point
REST_CURRENT_LIMIT_A = 0.01  # below this the cell counts as resting


def soc_from_counter(ah_counter_ah, capacity_ah):
    """SOC in percent from an amp-hour counter that is 0 at full charge."""
    return 100.0 + 100.0 * np.asarray(ah_counter_ah, dtype=float) / capacity_ah


def rest_periods(table, min_duration_s):
    """Find the rests (no current) that last at least min_duration_s.

    Output: list of (first_index, last_index) pairs, in time order.
    """
    resting = np.abs(table["current_a"].to_numpy()) < REST_CURRENT_LIMIT_A
    # Edges of the runs of "resting" samples.
    edges = np.flatnonzero(np.diff(np.concatenate(([0], resting.astype(int), [0]))))
    time_s = table["time_s"].to_numpy()
    periods = []
    for first, end in zip(edges[::2], edges[1::2]):
        last = end - 1
        if time_s[last] - time_s[first] >= min_duration_s:
            periods.append((first, last))
    return periods


def hppc_rest_points(hppc_table, capacity_ah):
    """Relaxed OCV points of one HPPC test.

    Only the discharge part of the test is used: the tester resets its
    amp-hour counter when the cell is recharged at the end, after which
    the SOC is no longer known from the counter.

    Output: DataFrame with soc_percent and ocv_v, including the full cell
    at the start (100 %).
    """
    ah_counter_ah = hppc_table["ah_counter_ah"].to_numpy()
    end_of_discharge = int(np.argmin(ah_counter_ah))

    points = [{"soc_percent": 100.0, "ocv_v": hppc_table["voltage_v"].iloc[0]}]
    for first, last in rest_periods(hppc_table, MIN_REST_S):
        if last > end_of_discharge:
            break
        points.append({"soc_percent": soc_from_counter(ah_counter_ah[last], capacity_ah),
                       "ocv_v": hppc_table["voltage_v"].iloc[last]})
    return pd.DataFrame(points).sort_values("soc_percent").reset_index(drop=True)


def c20_discharge_curve(c20_table, capacity_ah):
    """Voltage against SOC during the slow C/20 discharge.

    Output: (soc_percent, voltage_v) as numpy arrays sorted by SOC.
    """
    end_of_discharge = int(np.argmin(c20_table["ah_counter_ah"].to_numpy()))
    discharge = c20_table.iloc[:end_of_discharge + 1]
    discharge = discharge[discharge["current_a"] < -0.1]
    soc_percent = soc_from_counter(discharge["ah_counter_ah"], capacity_ah)
    order = np.argsort(soc_percent)
    return soc_percent[order], discharge["voltage_v"].to_numpy()[order]


def ocv_curve_one_temperature(c20_table, hppc_table, capacity_ah):
    """OCV on SOC_GRID_PERCENT for one temperature.

    Output: (ocv_v on the grid, lowest measured SOC in percent,
             the rest points used)
    """
    c20_soc, c20_voltage = c20_discharge_curve(c20_table, capacity_ah)
    rests = hppc_rest_points(hppc_table, capacity_ah)

    # Keep the rest points that lie inside the C/20 curve. The curve counts
    # as measured only down to the lowest rest point: below it the C/20
    # voltage falls much faster than the OCV (the slow discharge is no longer
    # close to rest when the cell is nearly empty), and there is no rest
    # point left to correct it.
    rests = rests[rests["soc_percent"] >= max(c20_soc.min(), 0.0)]
    lowest_soc = rests["soc_percent"].min()

    # Correction at each rest point: how far the C/20 voltage is below the OCV.
    c20_at_rests = np.interp(rests["soc_percent"], c20_soc, c20_voltage)
    correction_v = rests["ocv_v"].to_numpy() - c20_at_rests

    # Between rest points the correction changes linearly with SOC; beyond
    # the first and last rest point it stays constant.
    grid = SOC_GRID_PERCENT
    correction_on_grid = np.interp(grid, rests["soc_percent"], correction_v)
    ocv_v = np.interp(grid, c20_soc, c20_voltage) + correction_on_grid
    return ocv_v, lowest_soc, rests


def build_ocv_table(files, capacity_ah):
    """OCV against SOC for every test temperature.

    Input:  files from lg_data.list_test_files(), reference capacity in Ah
    Output: (ocv_table, rest_points)
        ocv_table: DataFrame with temperature_c, soc_percent, ocv_v, measured
                   (False where the 25 degC shape was used)
        rest_points: DataFrame of all HPPC rest points used
    """
    curves = {}
    lowest = {}
    all_rests = []
    for temperature_c in sorted(files["ambient_temperature_c"].unique()):
        same = files[files["ambient_temperature_c"] == temperature_c]
        c20 = clean_test(load_test(same[same["kind"] == "c20"].iloc[0]["path"]))[0]
        hppc = clean_test(load_test(same[same["kind"] == "hppc"].iloc[0]["path"]))[0]
        curves[temperature_c], lowest[temperature_c], rests = ocv_curve_one_temperature(c20, hppc, capacity_ah)
        all_rests.append(rests.assign(temperature_c=temperature_c))

    # Below the lowest rest point, use the 25 degC curve (which has rest
    # points down to 3 % SOC), shifted so it joins the curve of this
    # temperature without a step.
    reference = curves[25]
    rows = []
    for temperature_c, ocv_v in curves.items():
        # The grid point just below the lowest rest point is still taken from
        # the measured curve, so the curve passes through that rest point.
        grid_step = SOC_GRID_PERCENT[1] - SOC_GRID_PERCENT[0]
        missing = SOC_GRID_PERCENT < np.floor(lowest[temperature_c] / grid_step) * grid_step
        if missing.any() and temperature_c != 25:
            join = np.flatnonzero(~missing)[0]
            ocv_v[missing] = reference[missing] + (ocv_v[join] - reference[join])
        for soc_percent, value, is_missing in zip(SOC_GRID_PERCENT, ocv_v, missing):
            rows.append({"temperature_c": temperature_c, "soc_percent": soc_percent,
                         "ocv_v": value, "measured": not is_missing})
    return pd.DataFrame(rows), pd.concat(all_rests, ignore_index=True)


def ocv_from_soc(soc_percent, temperature_c, ocv_table):
    """OCV in volts for a given SOC and cell temperature.

    Linear interpolation in SOC and between the two nearest test
    temperatures (see src/lookup.py). Inputs can be numbers or arrays.
    """
    return interpolate_soc_temperature(ocv_table, "ocv_v", soc_percent, temperature_c)
