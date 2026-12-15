"""Stage 1 tests for the KIT ageing data loader.

The real-data tests are skipped when the ageing archive has not been
downloaded (for example on GitHub Actions).
"""

import pytest

from src.kit_ageing import (
    KIT_DATASET_DIR,
    KIT_TAR_FILE,
    cell_id_from_name,
    describe_condition,
    load_cell_conditions,
    load_checkup_capacity,
    load_pulse_resistance,
)


def test_cell_id_from_file_name():
    assert cell_id_from_name("cell_eocv2_P010_1_S11_C10.csv") == "P010-1"
    assert cell_id_from_name("cell_plsv2_P076_3_S17_C02.csv") == "P076-3"
    # P000 files belong to a side experiment and hold no cell.
    assert cell_id_from_name("cell_eocv2_P000_0_S20_C00.csv") is None


def test_condition_description():
    calendar = {"age_type": "calendar", "temperature_c": 40, "storage_soc_percent": 90}
    assert describe_condition(calendar) == "calendar, 90 % SOC, 40 degC"
    cyclic = {"age_type": "cyclic", "temperature_c": 0, "v_min_v": 3.249, "v_max_v": 4.092,
              "charge_rate_c": 1.67, "discharge_rate_c": 1.0}
    assert describe_condition(cyclic) == "cyclic 3.25-4.09 V, +1.67C/-1.00C, 0 degC"


# ---------------------------------------------------------------------------
# Checks with the real ageing data
# ---------------------------------------------------------------------------

needs_data = pytest.mark.skipif(not (KIT_TAR_FILE.exists() or KIT_DATASET_DIR.exists()),
                                reason="KIT ageing data not downloaded")


@pytest.fixture(scope="module")
def capacity():
    return load_checkup_capacity()


@needs_data
def test_test_matrix_has_76_conditions_with_3_cells_each():
    conditions = load_cell_conditions()
    assert len(conditions) == 228
    assert conditions.groupby("parameter_id").size().eq(3).all()
    assert conditions["age_type"].value_counts().to_dict() == {"cyclic": 144, "calendar": 48, "profile": 36}
    assert sorted(conditions["temperature_c"].unique()) == [0, 10, 25, 40]


@needs_data
def test_new_cells_have_close_to_rated_capacity(capacity):
    # First check-up: 1 A discharge from 4.2 V to 2.5 V of a new 3.0 Ah cell.
    first_capacity_ah = capacity.groupby("cell_id")["capacity_ah"].first()
    assert first_capacity_ah.between(2.85, 3.0).all()
    # Each cell's state of health starts at 100 % (capacity divided by
    # itself; the tolerance only covers floating point rounding).
    first_soh_percent = capacity.groupby("cell_id")["soh_percent"].first()
    assert first_soh_percent.to_numpy() == pytest.approx(100.0, abs=1e-9)


@needs_data
def test_only_the_three_cold_checkups_are_flagged(capacity):
    flagged = capacity[~capacity["valid"]]
    assert sorted(flagged["cell_id"]) == ["P026-1", "P026-2", "P026-3"]
    assert (flagged["start_temperature_c"] < 5.0).all()


@needs_data
def test_pulse_resistance_of_new_cells_is_plausible(capacity):
    # A new 18650 cell has an internal resistance of a few tens of
    # milliohms.
    resistance = load_pulse_resistance(capacity)
    first = resistance.groupby("cell_id").first()
    assert len(first) == 228
    assert first["r_10ms_mohm"].between(10.0, 40.0).all()

    # After 1 s the voltage has fallen further than after 10 ms (the
    # polarisation builds up), so R_1s is larger than R_10ms on average.
    # The difference is small (about 0.6 mOhm) and single cells scatter by
    # about 0.4 mOhm, so the check is on the mean over all 228 cells: it
    # must be positive by more than three standard errors.
    difference_mohm = first["r_1s_mohm"] - first["r_10ms_mohm"]
    standard_error_mohm = difference_mohm.std() / len(difference_mohm) ** 0.5
    assert difference_mohm.mean() > 3.0 * standard_error_mohm
