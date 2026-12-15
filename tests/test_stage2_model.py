"""Stage 2 tests: circuit model, lookup, OCV curves and parameter fit.

The first tests use hand-calculated numbers or a signal made by the model
itself (a check of the code, not measurement data). The tests at the end
need the LG data in data/raw and are skipped without it.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.battery_model import rc_voltage, simulate_voltage
from src.lg_data import LG_DATA_DIR, clean_test, list_test_files, load_test
from src.lookup import interpolate_soc_temperature
from src.parameter_fit import (fit_block, fit_segments, model_voltage_constant, pulse_blocks,
                               sample_weights)

CAPACITY_AH = 2.7782
HAS_DATA = LG_DATA_DIR.exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="LG data not downloaded")


def flat_tables(ocv_v, parameters):
    """OCV and parameter tables that are the same at every SOC and temperature."""
    corners = [(t, s) for t in (0.0, 25.0) for s in (0.0, 100.0)]
    ocv_table = pd.DataFrame([{"temperature_c": t, "soc_percent": s, "ocv_v": ocv_v} for t, s in corners])
    parameter_table = pd.DataFrame([{"temperature_c": t, "soc_percent": s, **parameters} for t, s in corners])
    return ocv_table, parameter_table


def test_rc_voltage_matches_hand_calculation():
    # -2 A for 10 s into R = 10 mOhm, tau = 10 s, then 10 s rest.
    # After the step: v = R * I * (1 - exp(-t / tau)) = 0.01 * -2 * (1 - e^-1)
    # After the rest: that value times exp(-10 / 10).
    time_s = np.arange(21.0)
    current_a = np.where(time_s < 10, -2.0, 0.0)
    voltage_v = rc_voltage(time_s, current_a, 0.01, 10.0)
    after_step_v = 0.01 * -2.0 * (1.0 - math.exp(-1.0))
    assert voltage_v[0] == 0.0
    assert voltage_v[10] == pytest.approx(after_step_v, abs=1e-12)
    assert voltage_v[20] == pytest.approx(after_step_v * math.exp(-1.0), abs=1e-12)


def test_model_voltage_for_a_current_step_matches_hand_calculation():
    # OCV 3.7 V, R0 = 20 mOhm, R1 = 10 mOhm (tau1 = 10 s), R2 = 5 mOhm (tau2 = 100 s).
    # A -2 A discharge starts at t = 0.
    # At t = 0 only R0 acts:  3.7 + 0.02 * -2 = 3.66 V
    # At t = 10 s:            3.7 - 0.04 - 0.02 * (1 - e^-1) - 0.01 * (1 - e^-0.1)
    #                       = 3.7 - 0.04 - 0.0126424 - 0.0009516 = 3.6464060 V
    parameters = {"r0_ohm": 0.02, "r1_ohm": 0.01, "tau1_s": 10.0, "r2_ohm": 0.005, "tau2_s": 100.0}
    ocv_table, parameter_table = flat_tables(3.7, parameters)
    time_s = np.arange(11.0)
    current_a = np.full(11, -2.0)
    soc_percent = np.full(11, 50.0)
    temperature_c = np.full(11, 20.0)

    two_rc = simulate_voltage(time_s, current_a, soc_percent, temperature_c, ocv_table, parameter_table, 2)
    assert two_rc[0] == pytest.approx(3.66, abs=1e-12)
    assert two_rc[10] == pytest.approx(3.6464060, abs=1e-7)

    # The one-RC model ignores R2: 3.7 - 0.04 - 0.0126424 = 3.6473576 V
    one_rc = simulate_voltage(time_s, current_a, soc_percent, temperature_c, ocv_table, parameter_table, 1)
    assert one_rc[10] == pytest.approx(3.6473576, abs=1e-7)


def test_lookup_interpolates_in_soc_and_temperature_and_clamps():
    table = pd.DataFrame({
        "temperature_c": [0.0, 0.0, 20.0, 20.0],
        "soc_percent": [0.0, 100.0, 0.0, 100.0],
        "value": [1.0, 3.0, 5.0, 7.0],
    })
    # Middle of everything: mean of the four corners.
    assert interpolate_soc_temperature(table, "value", 50.0, 10.0)[0] == pytest.approx(4.0)
    # Exactly on a corner.
    assert interpolate_soc_temperature(table, "value", 100.0, 20.0)[0] == pytest.approx(7.0)
    # Outside the table: the nearest edge, no extrapolation.
    assert interpolate_soc_temperature(table, "value", 150.0, -30.0)[0] == pytest.approx(3.0)
    # Arrays work element by element.
    values = interpolate_soc_temperature(table, "value", [0.0, 100.0], [0.0, 20.0])
    assert values == pytest.approx([1.0, 7.0])


def test_sample_weights_are_the_time_steps():
    assert sample_weights(np.array([0.0, 0.1, 0.2, 10.2])) == pytest.approx([0.1, 0.1, 10.0, 10.0])


def test_fit_recovers_known_parameters_from_a_model_made_signal():
    # The "measured" voltage here is made by the model with known
    # parameters, so the fit must find them again. This checks the fit
    # code; it is not measurement data.
    time_s = np.arange(0.0, 2000.0, 0.5)
    current_a = np.zeros_like(time_s)
    current_a[(time_s >= 10) & (time_s < 20)] = -6.0     # discharge pulse
    current_a[(time_s >= 80) & (time_s < 90)] = 3.0      # charge pulse
    current_a[(time_s >= 300) & (time_s < 900)] = -1.0   # long discharge
    ocv_v = np.full_like(time_s, 3.7)
    names = ["r0_ohm", "r1_ohm", "tau1_s", "r2_ohm", "tau2_s"]
    true_values = [0.02, 0.008, 5.0, 0.03, 300.0]
    voltage_v = model_voltage_constant(true_values, names, time_s, current_a, ocv_v)
    block = pd.DataFrame({"time_s": time_s, "current_a": current_a, "voltage_v": voltage_v})

    fitted = fit_block(block, ocv_v, number_of_rc=2)
    for name, true_value in zip(names, true_values):
        assert fitted[name] == pytest.approx(true_value, rel=0.01), name
    assert fitted["rmse_mv"] < 0.01


@needs_data
def test_hppc_25degc_has_one_pulse_block_per_soc_level():
    files = list_test_files()
    hppc_row = files[(files["kind"] == "hppc") & (files["ambient_temperature_c"] == 25)].iloc[0]
    hppc, _ = clean_test(load_test(hppc_row["path"]))
    blocks = pulse_blocks(hppc, CAPACITY_AH)
    # 25 degC: full cell plus 11 one-hour rests before the end of discharge.
    assert len(blocks) == 12
    assert blocks[0][2] == pytest.approx(100.0)
    soc_levels = [soc for _, _, soc in blocks]
    assert all(np.diff(soc_levels) < 0)
    # The lowest level is not fitted (no rest after its step).
    assert len(fit_segments(hppc, CAPACITY_AH)) == 11


@needs_data
def test_ocv_curves_rise_with_soc_and_pass_through_the_rest_points():
    from src.ocv import build_ocv_table, ocv_from_soc

    ocv_table, rest_points = build_ocv_table(list_test_files(), CAPACITY_AH)
    for temperature_c, curve in ocv_table.groupby("temperature_c"):
        assert np.all(np.diff(curve.sort_values("soc_percent")["ocv_v"]) > 0), temperature_c
    model_at_rests = ocv_from_soc(rest_points["soc_percent"], rest_points["temperature_c"], ocv_table)
    # The curve is built through the rest points; the 0.5 % SOC grid and
    # linear interpolation leave a small difference on steep parts.
    assert np.max(np.abs(model_at_rests - rest_points["ocv_v"])) < 0.002
    # A full cell (4.2 V charge, then rest) sits just below 4.2 V.
    full = ocv_table[(ocv_table["soc_percent"] == 100.0)]["ocv_v"]
    assert full.between(4.15, 4.20).all()


@needs_data
def test_r0_at_50_percent_soc_falls_as_temperature_rises():
    # Ion movement in the electrolyte is faster when warm, so the instant
    # resistance must fall from -20 degC to 40 degC.
    from src.ocv import build_ocv_table
    from src.parameter_fit import block_ocv

    files = list_test_files()
    ocv_table, _ = build_ocv_table(files, CAPACITY_AH)
    r0_ohm = []
    for temperature_c in [-20, -10, 0, 10, 25, 40]:
        hppc_row = files[(files["kind"] == "hppc") & (files["ambient_temperature_c"] == temperature_c)].iloc[0]
        hppc, _ = clean_test(load_test(hppc_row["path"]))
        segments = fit_segments(hppc, CAPACITY_AH)
        first, last, _ = min(segments, key=lambda segment: abs(segment[2] - 50.0))
        segment = hppc.iloc[first:last + 1].reset_index(drop=True)
        fitted = fit_block(segment, block_ocv(segment, CAPACITY_AH, temperature_c, ocv_table), 1)
        r0_ohm.append(fitted["r0_ohm"])
    assert all(np.diff(r0_ohm) < 0), r0_ohm
