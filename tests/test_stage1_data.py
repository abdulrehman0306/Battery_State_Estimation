"""Stage 1 tests: file names, cleaning, reference SOC.

The first group uses tiny hand-made tables to check the code itself.
The second group reads the real LG HG2 files and is skipped when the raw
data has not been downloaded (for example on GitHub Actions).
"""

import numpy as np
import pandas as pd
import pytest

from src.lg_data import (
    LG_DATA_DIR,
    check_drive_cycle,
    clean_test,
    file_start_time,
    list_test_files,
    load_test,
    parse_file_name,
)
from src.reference_soc import (
    discharge_capacity_ah,
    integrated_charge_ah,
    reference_capacity_ah,
    reference_soc_percent,
)

# ---------------------------------------------------------------------------
# Checks of the code with small hand-made inputs
# ---------------------------------------------------------------------------


def test_file_name_parts():
    parts = parse_file_name("10-28-18_17.44 551_UDDS_25degC_LGHG2.mat")
    assert parts == {"test_number": 551, "descriptor": "UDDS"}
    # A file without temperature and ending in the name.
    assert parse_file_name("11-14-18_10.06 571_Cap_1C.mat")["descriptor"] == "Cap_1C"


def test_start_time_handles_the_dataset_quirks():
    # Normal month-first name.
    assert file_start_time("11-30-18_01.23 589_UDDS_0degC_LGHG2.mat") == pd.Timestamp("2018-11-30 01:23")
    # Day-first name: "01-12-18" is 1 December 2018, not 12 January.
    assert file_start_time("01-12-18_01.14 589_Charge7.mat") == pd.Timestamp("2018-12-01 01:14")
    # Missing underscore between date and time.
    assert file_start_time("12-24-1822.25 610_Charge5.mat") == pd.Timestamp("2018-12-24 22:25")


def test_reference_soc_hand_calculation():
    # A 2 Ah cell that starts full: after 1 Ah out it is at 50 %,
    # after 2 Ah out it is empty, after 0.5 Ah back in it is at 25 %.
    counter_ah = [0.0, -1.0, -2.0, -1.5]
    soc_percent = reference_soc_percent(counter_ah, capacity_ah=2.0)
    assert np.allclose(soc_percent, [100.0, 50.0, 0.0, 25.0])


def test_reference_soc_ignores_counter_offset_at_start():
    # Only the charge moved during the file counts, not the counter's start value.
    soc_percent = reference_soc_percent([0.3, -0.7], capacity_ah=2.0)
    assert np.allclose(soc_percent, [100.0, 50.0])


def test_integrated_charge_hand_calculation():
    # 3 A discharge for one hour is 3 Ah out of the cell.
    time_s = np.arange(0.0, 3600.0 + 1.0, 1.0)
    current_a = np.full(len(time_s), -3.0)
    assert integrated_charge_ah(time_s, current_a)[-1] == pytest.approx(-3.0)


def test_discharge_capacity_stops_at_end_of_discharge():
    # Discharge to -2.5 Ah, then a charge brings the counter back up:
    # the capacity is the 2.5 Ah of the discharge only.
    table = pd.DataFrame({"ah_counter_ah": [0.0, -1.0, -2.5, -1.0, 0.0]})
    assert discharge_capacity_ah(table) == pytest.approx(2.5)


def test_clean_test_removes_repeated_times_and_missing_values():
    table = pd.DataFrame({
        "time_s":        [0.0, 0.1, 0.1, 0.2, 0.3, 0.3],
        "voltage_v":     [4.2, 4.1, 4.1, np.nan, 4.0, 4.0],
        "current_a":     [0.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        "ah_counter_ah": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "power_w":       [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "temperature_c": [25.0] * 6,
    })
    clean, removed_rows = clean_test(table)
    assert list(clean["time_s"]) == [0.0, 0.1, 0.3]
    assert removed_rows == 3
    assert np.all(np.diff(clean["time_s"]) > 0)


# ---------------------------------------------------------------------------
# Checks with the real LG HG2 data
# ---------------------------------------------------------------------------

needs_data = pytest.mark.skipif(not (LG_DATA_DIR / "25degC").exists(),
                                reason="LG HG2 raw data not downloaded")


@pytest.fixture(scope="module")
def files():
    return list_test_files()


@pytest.fixture(scope="module")
def capacity_ah(files):
    c20 = files[(files["kind"] == "c20") & (files["ambient_temperature_c"] == 25)].iloc[0]
    return reference_capacity_ah(c20["path"])


def load_drive_cycle(files, descriptor, temperature_c):
    row = files[(files["descriptor"] == descriptor) &
                (files["ambient_temperature_c"] == temperature_c)].iloc[0]
    return load_test(row["path"])


@needs_data
def test_all_drive_cycles_and_temperatures_are_found(files):
    drive_cycles = files[files["kind"] == "drive_cycle"]
    assert sorted(drive_cycles["ambient_temperature_c"].unique()) == [-20, -10, 0, 10, 25, 40]
    # 4 standard cycles + 8 mixed cycles at 6 temperatures, minus Mixed3
    # at 0 degC and 10 degC, which are not in the dataset.
    assert len(drive_cycles) == 6 * 12 - 2


@needs_data
def test_reference_capacity_is_close_to_rated(capacity_ah):
    # The cell is sold as 3.0 Ah (to 2.0 V); to 2.8 V the slow discharge
    # gives a little less. Anything outside 2.6-3.0 Ah would mean a bug.
    assert 2.6 < capacity_ah < 3.0


@needs_data
def test_reference_soc_udds_25degc_starts_full_and_ends_as_the_test_plan_says(files, capacity_ah):
    clean, _ = clean_test(load_drive_cycle(files, "UDDS", 25))
    soc_percent = reference_soc_percent(clean["ah_counter_ah"], capacity_ah)

    # The file starts right after a full charge: 100 % and the cell voltage
    # at rest close to the 4.2 V charge limit.
    assert soc_percent[0] == pytest.approx(100.0)
    assert clean["voltage_v"].iloc[0] > 4.15

    # The test plan stops a drive cycle after 95 % of the 1C capacity at
    # that temperature. The first 1C test at 25 degC gave this capacity:
    one_c = files[(files["kind"] == "capacity_1c") & (files["ambient_temperature_c"] == 25)].iloc[0]
    one_c_capacity_ah = discharge_capacity_ah(clean_test(load_test(one_c["path"]))[0])
    expected_end_soc_percent = 100.0 - 100.0 * 0.95 * one_c_capacity_ah / capacity_ah
    assert soc_percent[-1] == pytest.approx(expected_end_soc_percent, abs=0.5)


@needs_data
def test_tester_counter_matches_integrated_current(files):
    # On a file without logging gaps, our own integration of the logged
    # current and the tester's amp-hour counter must agree within 10 mAh.
    for descriptor, temperature_c in [("UDDS", 25), ("US06", -10), ("LA92", 40)]:
        clean, _ = clean_test(load_drive_cycle(files, descriptor, temperature_c))
        counter_ah = clean["ah_counter_ah"].iloc[-1] - clean["ah_counter_ah"].iloc[0]
        integrated_ah = integrated_charge_ah(clean["time_s"], clean["current_a"])[-1]
        assert counter_ah == pytest.approx(integrated_ah, abs=0.01)


@needs_data
def test_quality_check_rejects_exactly_the_known_bad_files(files):
    rejected = set()
    for _, row in files[files["kind"] == "drive_cycle"].iterrows():
        if check_drive_cycle(load_test(row["path"]), row["ambient_temperature_c"]):
            rejected.add((row["ambient_temperature_c"], row["descriptor"]))

    known_bad = {
        (-10, "Mixed4"),   # logger froze for 416 s
        (10, "LA92"),      # test restarted, missing values
        (25, "HWFET"),     # only a 10 minute rest, no drive cycle
        (40, "Mixed4"), (40, "Mixed5"), (40, "Mixed6"), (40, "Mixed7"), (40, "Mixed8"),
        # the 40 degC Mixed4-8 ran at room temperature and stopped after 0.19 Ah
    }
    assert rejected == known_bad
