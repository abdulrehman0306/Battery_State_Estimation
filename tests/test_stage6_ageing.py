"""Stage 6 tests: ageing trends.

The data test needs the KIT result data in data/raw/kit_ageing.
"""

import numpy as np
import pandas as pd
import pytest

from src.ageing_trends import (RECOVERY_EXPERIMENT_CELLS, RECOVERY_EXPERIMENT_CHECKUP, lasting_capacity_rises,
                               value_at)
from src.kit_ageing import KIT_DATASET_DIR, KIT_TAR_FILE, load_checkup_capacity
from src.kit_drives import LOG_ARCHIVE, cut_drive, drive_windows, load_log, reference_soc_percent

needs_data = pytest.mark.skipif(not (KIT_TAR_FILE.exists() or KIT_DATASET_DIR.exists()),
                                reason="KIT ageing data not downloaded")


def test_value_at_interpolates_and_refuses_to_extrapolate():
    # Halfway between (200 cycles, 90 %) and (400 cycles, 80 %) is 85 %.
    assert value_at([0, 200, 400], [100, 90, 80], 300) == pytest.approx(85.0)
    # A cell that stopped at 250 cycles has no value at 300.
    assert np.isnan(value_at([0, 200, 250], [100, 90, 70], 300))


def test_lasting_rise_is_found_but_a_single_rise_is_not():
    # Made-up capacities in Ah, only to check the rule.
    def table(capacities):
        return pd.DataFrame({"cell_id": "X", "checkup_number": range(len(capacities)),
                             "capacity_ah": capacities, "valid": True})

    # One check-up reads 10 mAh high, then the fall continues: not lasting.
    assert lasting_capacity_rises(table([2.90, 2.88, 2.89, 2.85, 2.83])).empty
    # The capacity climbs and stays above a value two check-ups back: lasting.
    rises = lasting_capacity_rises(table([2.90, 2.88, 2.89, 2.895, 2.83]))
    assert list(rises["checkup_number"]) == [3]
    assert rises["rise_mah"].iloc[0] == pytest.approx(15.0)


@needs_data
def test_capacity_falls_monotonically_within_noise_for_every_cell():
    # "Within noise": one check-up may read higher than the one before it
    # (24 such steps in the data, the largest 36 mAh, e.g. from a warmer
    # cell). But a capacity that stays above a value the cell had two or
    # more check-ups earlier would mean the cell recovered. That happens
    # only in the authors' recovery side experiment (rest at 10 % SOC
    # before check-up 24, documented in the dataset readme), so those
    # cells at that check-up are the only allowed exceptions.
    checkups = load_checkup_capacity()
    rises = lasting_capacity_rises(checkups)
    expected = rises["cell_id"].isin(RECOVERY_EXPERIMENT_CELLS) & \
        (rises["checkup_number"] == RECOVERY_EXPERIMENT_CHECKUP)
    assert expected.all(), rises[~expected]

    # And every cell ends below where it started.
    valid = checkups[checkups["valid"]]
    first = valid.groupby("cell_id")["capacity_ah"].first()
    last = valid.groupby("cell_id")["capacity_ah"].last()
    assert (last < first).all()


def test_reference_soc_of_a_drive_matches_hand_calculation():
    # 1 A discharge for one hour from a 2.0 Ah cell: half the charge is
    # out, so 50 % SOC is left.
    time_s = np.arange(0.0, 3601.0, 2.0)
    current_a = np.full(len(time_s), -1.0)
    soc = reference_soc_percent(time_s, current_a, 2.0)
    assert soc[0] == pytest.approx(100.0)
    assert soc[-1] == pytest.approx(50.0)


needs_log = pytest.mark.skipif(not LOG_ARCHIVE.exists(), reason="KIT log data not downloaded")


@needs_log
def test_kit_drives_start_full_and_end_near_empty():
    log = load_log("P071-1")
    # The log is a regular 2 s record without gaps.
    assert np.diff(log["time_s"]) == pytest.approx(2.0)
    windows = drive_windows("P071-1")
    complete = windows[windows["blocks"] >= 10]
    first = cut_drive(log, complete["start_s"].iloc[0], complete["end_s"].iloc[0])
    # Starts a few minutes after a charge to 4.2 V (so a little below it,
    # after the rest) and ends with the cell nearly empty.
    assert 4.15 < first["voltage_v"][0] < 4.2
    assert first["voltage_v"][-1] < 3.4
    # A new cell of about 2.9 Ah: the drive takes out most of the charge.
    charge_out_ah = -np.trapezoid(first["current_a"], first["time_s"]) / 3600.0
    assert 2.3 < charge_out_ah < 2.9
