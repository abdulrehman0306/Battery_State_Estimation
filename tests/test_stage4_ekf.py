"""Stage 4 tests: the extended Kalman filter.

These tests use small made-up models and signals made by the model
itself, to check the filter code. They are not measurement data.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.coulomb_counting import coulomb_counting_soc
from src.ekf import NoiseSettings, build_grid_model, run_ekf

REPO_DIR = Path(__file__).resolve().parent.parent


def linear_model(r0_ohm=0.02, r1_ohm=0.01, tau1_s=20.0, capacity_ah=3.0):
    """A made-up cell: OCV 3.5 V + 7 mV per % SOC, constant parameters,
    the same at 0 and 25 degC."""
    soc = np.array([0.0, 100.0])
    ocv_rows, parameter_rows = [], []
    for temperature_c in (0.0, 25.0):
        for value in soc:
            ocv_rows.append({"temperature_c": temperature_c, "soc_percent": value, "ocv_v": 3.5 + 0.007 * value})
            parameter_rows.append({"temperature_c": temperature_c, "soc_percent": value,
                                   "r0_ohm": r0_ohm, "r1_ohm": r1_ohm, "tau1_s": tau1_s})
    return build_grid_model(pd.DataFrame(ocv_rows), pd.DataFrame(parameter_rows), 1, capacity_ah)


def model_made_signal(model, start_soc_percent=90.0, seconds=1200):
    """Current pulses and the voltage the same model gives for them."""
    time_s = np.arange(0.0, seconds, 1.0)
    current_a = np.where((time_s // 60) % 2 == 0, -3.0, 0.5)
    soc = start_soc_percent + 100.0 * np.concatenate(([0.0], np.cumsum(current_a[:-1]))) / 3600.0 / model.capacity_ah
    v1 = np.zeros_like(time_s)
    decay = np.exp(-1.0 / model.tau_s[0][0, 0])
    for k in range(1, len(time_s)):
        v1[k] = decay * v1[k - 1] + model.r_ohm[0][0, 0] * (1.0 - decay) * current_a[k - 1]
    voltage_v = 3.5 + 0.007 * soc + model.r0_ohm[0, 0] * current_a + v1
    return time_s, current_a, voltage_v, soc


def test_filter_that_ignores_the_voltage_is_coulomb_counting():
    # With an enormous voltage noise the gain is ~0, so the filter only
    # predicts: it must then give exactly the coulomb counting result.
    model = linear_model()
    time_s, current_a, voltage_v, _ = model_made_signal(model)
    noise = NoiseSettings(voltage_noise_v=1e6, soc_noise_percent_per_sqrt_h=0.0)
    output = run_ekf(model, time_s, current_a, voltage_v, np.full_like(time_s, 20.0), 70.0, noise)
    # The filter holds the current of a sample until the next one; that is
    # the left-hand rule, so compare with a left-hand sum here.
    counted = 70.0 + 100.0 * np.concatenate(([0.0], np.cumsum(current_a[:-1]))) / 3600.0 / model.capacity_ah
    assert output["soc_percent"][:, 0] == pytest.approx(counted, abs=1e-6)
    # Coulomb counting with the trapezoid rule differs only by half a step.
    assert np.max(np.abs(counted - coulomb_counting_soc(time_s, current_a, model.capacity_ah, 70.0))) < 0.03


def test_filter_finds_the_true_soc_from_a_wrong_start():
    # The voltage comes from the same model, so once the filter has
    # corrected its start it must follow the true SOC closely.
    model = linear_model()
    time_s, current_a, voltage_v, true_soc = model_made_signal(model, start_soc_percent=90.0)
    output = run_ekf(model, time_s, current_a, voltage_v, np.full_like(time_s, 20.0), 60.0, NoiseSettings())
    error = output["soc_percent"][:, 0] - true_soc
    assert abs(error[0]) < 5.0              # the first voltage already moves it most of the way
    assert np.max(np.abs(error[60:])) < 0.2
    # Its own uncertainty shrinks from the 20 % it started with.
    assert output["soc_std_percent"][-1, 0] < 1.0


def test_batch_members_run_independently():
    # Two settings in one batch must give the same as two separate runs.
    model = linear_model()
    time_s, current_a, voltage_v, _ = model_made_signal(model, seconds=300)
    temperature_c = np.full_like(time_s, 20.0)
    settings = [NoiseSettings(voltage_noise_v=0.01), NoiseSettings(voltage_noise_v=0.1)]
    together = run_ekf(model, time_s, current_a, voltage_v, temperature_c, np.array([60.0, 95.0]), settings)
    alone = run_ekf(model, time_s, current_a, voltage_v, temperature_c, 95.0, settings[1])
    assert together["soc_percent"][:, 1] == pytest.approx(alone["soc_percent"][:, 0], abs=1e-12)


def test_teaching_example_and_the_project_filter_agree():
    # The synthetic teaching script writes the EKF out by hand with one
    # state. The project filter with a negligible RC pair must give the
    # same SOC on the same made-up data.
    spec = importlib.util.spec_from_file_location("example", REPO_DIR / "scripts" / "ekf_synthetic_example.py")
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    time_s, _, current_a, voltage_v = example.make_synthetic_measurements()
    steps = example.scalar_ekf(time_s, current_a, voltage_v, 60.0, start_std_percent=20.0,
                               voltage_noise_v=0.01, soc_noise_percent_per_step=0.01)

    model = linear_model(r0_ohm=example.R0_OHM, r1_ohm=1e-12, tau1_s=1.0, capacity_ah=example.CAPACITY_AH)
    noise = NoiseSettings(voltage_noise_v=0.01, soc_noise_percent_per_sqrt_h=0.01 * 60.0,  # 0.01 % per 1 s step
                          rc_noise_v_per_sqrt_s=0.0, initial_soc_std_percent=20.0, initial_rc_std_v=0.0)
    output = run_ekf(model, time_s, current_a, voltage_v, np.full_like(time_s, 20.0), 60.0, noise)
    assert output["soc_percent"][:, 0] == pytest.approx(steps["soc_percent"].to_numpy(), abs=1e-6)
