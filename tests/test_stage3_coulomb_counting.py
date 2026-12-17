"""Stage 3 tests: coulomb counting and its error metrics.

The first tests use hand-calculated numbers. The last one needs the LG
data in data/raw and is skipped without it.
"""

import numpy as np
import pytest

from src.coulomb_counting import coulomb_counting_soc, soc_error_metrics
from src.lg_data import LG_DATA_DIR, clean_test, list_test_files, load_test
from src.reference_soc import reference_soc_percent

CAPACITY_AH = 2.7782
needs_data = pytest.mark.skipif(not LG_DATA_DIR.exists(), reason="LG data not downloaded")


def test_constant_discharge_matches_hand_calculation():
    # -1 A for 1 h out of a 2 Ah cell takes out 1 Ah = 50 % SOC.
    time_s = np.arange(0.0, 3601.0, 1.0)
    current_a = np.full_like(time_s, -1.0)
    soc_percent = coulomb_counting_soc(time_s, current_a, capacity_ah=2.0)
    assert soc_percent[0] == pytest.approx(100.0)
    assert soc_percent[1800] == pytest.approx(75.0)
    assert soc_percent[-1] == pytest.approx(50.0)


def test_sensor_offset_drifts_by_offset_times_time_over_capacity():
    # A cell at rest (0 A) seen through a sensor reading +0.1 A too much:
    # after 10 h the estimate has gained 0.1 A * 10 h = 1 Ah = 50 % of 2 Ah.
    time_s = np.arange(0.0, 36001.0, 10.0)
    current_a = np.zeros_like(time_s)
    soc_percent = coulomb_counting_soc(time_s, current_a, capacity_ah=2.0, initial_soc_percent=40.0,
                                       current_offset_a=0.1)
    assert soc_percent[-1] == pytest.approx(90.0)
    # The drift is a straight line in time: half way, half the drift.
    assert soc_percent[len(time_s) // 2] == pytest.approx(65.0)


def test_wrong_start_gives_a_constant_error_that_never_shrinks():
    time_s = np.arange(0.0, 1000.0, 0.1)
    current_a = -3.0 * np.abs(np.sin(time_s / 30.0))  # any current profile
    right = coulomb_counting_soc(time_s, current_a, CAPACITY_AH, initial_soc_percent=100.0)
    wrong = coulomb_counting_soc(time_s, current_a, CAPACITY_AH, initial_soc_percent=60.0)
    assert np.allclose(wrong - right, -40.0)


def test_error_metrics_match_hand_calculation():
    # errors: 1, -1, 2, -2 -> RMSE sqrt((1 + 1 + 4 + 4) / 4) = sqrt(2.5)
    metrics = soc_error_metrics([51.0, 49.0, 52.0, 48.0], [50.0, 50.0, 50.0, 50.0])
    assert metrics["rmse_percent"] == pytest.approx(np.sqrt(2.5))
    assert metrics["max_abs_error_percent"] == pytest.approx(2.0)
    assert metrics["final_error_percent"] == pytest.approx(-2.0)


@needs_data
def test_counting_the_logged_current_follows_the_reference_soc():
    # With the right start, coulomb counting of the logged current and the
    # reference SOC (the tester's own counter) differ only by how the two
    # integrate the current. Stage 1 found at most 8.2 mAh at the end of a
    # cycle, which is 0.3 % SOC; 0.5 % leaves room for the largest
    # difference inside a cycle without hiding a real error such as a
    # wrong sign or a factor of 3600 (those give tens of percent).
    files = list_test_files()
    cycles = files[files["kind"] == "drive_cycle"]
    for temperature_c, name in [(25, "UDDS"), (-10, "US06"), (40, "LA92"), (0, "Mixed8")]:
        row = cycles[(cycles["ambient_temperature_c"] == temperature_c) & (cycles["descriptor"] == name)].iloc[0]
        table, _ = clean_test(load_test(row["path"]))
        reference = reference_soc_percent(table["ah_counter_ah"], CAPACITY_AH)
        estimate = coulomb_counting_soc(table["time_s"], table["current_a"], CAPACITY_AH)
        assert soc_error_metrics(estimate, reference)["max_abs_error_percent"] < 0.5, (temperature_c, name)
