"""Stage 5 tests: network inputs, training, and the data split.

The training test uses a small made-up relation, to check the code; it is
not measurement data. The split test needs the LG data in data/raw.
"""

import numpy as np
import pytest

from src.lg_data import LG_DATA_DIR
from src.neural_network import (FEATURE_NAMES, causal_moving_average, make_features, predict_soc_percent,
                                train_network)

needs_data = pytest.mark.skipif(not LG_DATA_DIR.exists(), reason="LG data not downloaded")


def test_moving_average_matches_hand_calculation():
    # A step from 0 to 1 between t = 9 s and t = 10 s, one sample per second.
    # Average over the last 10 s at t = 15 s, i.e. over 5..15 s:
    # 0 from 5 to 9, the trapezoid 0.5 from 9 to 10, 1 from 10 to 15
    # -> (0 + 0.5 + 5) / 10 = 0.55
    time_s = np.arange(0.0, 20.0)
    values = (time_s >= 10).astype(float)
    average = causal_moving_average(time_s, values, 10.0)
    assert average[15] == pytest.approx(0.55)
    # Before any history exists the average is the value itself, and with
    # only part of a window it averages what there is: at t = 2 s, 0.
    assert average[0] == pytest.approx(0.0)
    assert average[2] == pytest.approx(0.0)
    # A constant signal averages to itself.
    assert causal_moving_average(time_s, np.full(20, 3.7), 5.0) == pytest.approx(np.full(20, 3.7))


def test_moving_average_never_looks_into_the_future():
    time_s = np.arange(0.0, 100.0, 0.5)
    values = np.sin(time_s / 7.0)
    changed = values.copy()
    changed[150:] += 10.0  # change only the future part
    before = causal_moving_average(time_s, values, 30.0)
    after = causal_moving_average(time_s, changed, 30.0)
    assert np.array_equal(before[:150], after[:150])


def test_features_have_one_column_per_name_and_start_with_the_raw_signals():
    time_s = np.arange(0.0, 50.0, 0.1)
    voltage_v = 3.7 + 0.01 * np.sin(time_s)
    current_a = -2.0 * np.ones_like(time_s)
    temperature_c = np.full_like(time_s, 25.0)
    features = make_features(time_s, voltage_v, current_a, temperature_c)
    assert features.shape == (len(time_s), len(FEATURE_NAMES))
    assert features[:, 0] == pytest.approx(voltage_v.astype(np.float32))
    assert features[:, 1] == pytest.approx(current_a)
    assert features[:, 2] == pytest.approx(temperature_c)
    # A constant current averages to itself over every window.
    assert features[:, 6:] == pytest.approx(np.full((len(time_s), 3), -2.0))


def test_network_learns_a_simple_made_up_relation():
    # Made-up relation, only to check the training code: SOC rises in a
    # straight line with the first input; the other inputs are noise.
    random = np.random.default_rng(0)
    features = random.normal(size=(4000, len(FEATURE_NAMES))).astype(np.float32)
    soc_percent = 50.0 + 15.0 * features[:, 0]
    # Small batches give enough weight updates (about 2800) in 60 epochs;
    # with the default batch of 512 there would be only 360, too few to
    # finish learning even this simple relation.
    network, history = train_network(features[:3000], soc_percent[:3000], features[3000:], soc_percent[3000:],
                                     seed=0, max_epochs=60, patience=10, batch_size=64)
    predicted = predict_soc_percent(network, features[3000:])
    rmse = np.sqrt(np.mean((predicted - soc_percent[3000:]) ** 2))
    assert rmse < 2.0
    # The kept weights are the ones with the best validation error.
    assert rmse == pytest.approx(min(history["validation_rmse_percent"]), rel=1e-3)


@needs_data
def test_split_keeps_test_cycles_out_of_training():
    from src.drive_cycles import TEST_CYCLES, usable_drive_cycles

    cycles = usable_drive_cycles()
    training = cycles[cycles["set"] == "tuning"]
    test = cycles[cycles["set"] == "test"]
    assert len(training) == 40 and len(test) == 22
    assert set(test["descriptor"]) == set(TEST_CYCLES)
    assert training["descriptor"].str.startswith("Mixed").all()
