"""Load the LG 18650HG2 test files from McMaster University.

Each test is one MATLAB file with a struct called "meas". This module
turns one file into a pandas table with clear column names and units,
and lists all files with their temperature and test type.

Sign convention of the tester (kept as it is in the whole project):
    current_a < 0  means the cell is discharging
    current_a > 0  means the cell is charging
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

REPO_DIR = Path(__file__).resolve().parent.parent
LG_DATA_DIR = REPO_DIR / "data" / "raw" / "lg_hg2"

# Folder name -> chamber (ambient) temperature in degrees Celsius.
TEMPERATURE_FOLDERS = {
    "n20degC": -20,
    "n10degC": -10,
    "0degC": 0,
    "10degC": 10,
    "25degC": 25,
    "40degC": 40,
}

# The four standard drive cycles, plus the eight "Mixed" cycles that are
# random mixes of the four.
STANDARD_DRIVE_CYCLES = ["UDDS", "HWFET", "LA92", "US06"]
MIXED_DRIVE_CYCLES = [f"Mixed{number}" for number in range(1, 9)]
DRIVE_CYCLES = STANDARD_DRIVE_CYCLES + MIXED_DRIVE_CYCLES

# Names of the columns in the original file -> names used in this project.
COLUMN_NAMES = {
    "Time": "time_s",
    "Voltage": "voltage_v",
    "Current": "current_a",
    "Ah": "ah_counter_ah",
    "Power": "power_w",
    "Battery_Temp_degC": "temperature_c",
}


def parse_file_name(file_name):
    """Split a test file name into its parts.

    Example: "10-28-18_17.44 551_UDDS_25degC_LGHG2.mat" gives
    test_number 551 and descriptor "UDDS".

    Input:  file name (str)
    Output: dict with test_number (int) and descriptor (str),
            or None if the name does not follow the pattern.
    """
    # The descriptor is the text after "<test number>_", without the
    # temperature and the "_LGHG2" ending (some files lack those).
    match = re.search(r" (\d+)_(.+?)(_n?\d+degC)?(_LGHG2)?\.mat$", file_name)
    if match is None:
        return None
    return {"test_number": int(match.group(1)), "descriptor": match.group(2)}


def test_kind(descriptor):
    """Group a descriptor into a test kind.

    Output is one of: "drive_cycle", "charge", "hppc", "c20", "capacity_1c",
    "discharge_0p5c", "discharge_2c", "pause_cycle", or "other".
    """
    if descriptor in DRIVE_CYCLES:
        return "drive_cycle"
    if descriptor.startswith("Charge"):
        return "charge"
    kinds = {
        "HPPC": "hppc",
        "C20DisCh": "c20",
        "Cap_1C": "capacity_1c",
        "Dis_0p5C": "discharge_0p5c",
        "Dis_2C": "discharge_2c",
        "PausCycl": "pause_cycle",
    }
    return kinds.get(descriptor, "other")


def list_test_files(data_dir=LG_DATA_DIR):
    """List every .mat test file with its temperature and test type.

    Output: pandas DataFrame, one row per file, sorted by temperature and
    by the start time written in the file name.
    """
    rows = []
    for folder_name, ambient_temperature_c in TEMPERATURE_FOLDERS.items():
        for path in sorted((Path(data_dir) / folder_name).glob("*.mat")):
            parts = parse_file_name(path.name)
            descriptor = parts["descriptor"] if parts else "unknown"
            rows.append({
                "ambient_temperature_c": ambient_temperature_c,
                "folder": folder_name,
                "file_name": path.name,
                "path": path,
                "test_number": parts["test_number"] if parts else -1,
                "descriptor": descriptor,
                "kind": test_kind(descriptor),
                "start_time": file_start_time(path.name),
            })
    table = pd.DataFrame(rows)
    return table.sort_values(["ambient_temperature_c", "start_time"]).reset_index(drop=True)


def file_start_time(file_name):
    """Read the test start time from the file name ("MM-DD-YY_HH.MM").

    Two quirks of the dataset are handled here:
    - one file has a missing underscore ("12-24-1822.25");
    - a few 0 degC files are written day first ("01-12-18" is 1 December).
      All tests ran between October and December 2018, so a month below
      10 means the day and month were swapped.
    """
    match = re.match(r"(\d\d)-(\d\d)-(\d\d)_?(\d\d)\.(\d\d)", file_name)
    if match is None:
        return pd.NaT
    month, day, year, hour, minute = (int(value) for value in match.groups())
    if month < 10:
        month, day = day, month
    return pd.Timestamp(year=2000 + year, month=month, day=day, hour=hour, minute=minute)


def load_test(path):
    """Load one test file into a table.

    Input:  path of the .mat file
    Output: pandas DataFrame with the columns
            time_s, voltage_v, current_a, ah_counter_ah, power_w, temperature_c

    Left out on purpose:
    - "Wh": stored as an 8-bit integer in the .mat files, so it has lost
      its resolution;
    - "TimeStamp": the text format changes between files (month first in
      most, day first in some), and time_s already gives the time.
    """
    mat = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    meas = mat["meas"]

    columns = {}
    for original_name, new_name in COLUMN_NAMES.items():
        columns[new_name] = np.atleast_1d(np.asarray(getattr(meas, original_name), dtype=float))
    return pd.DataFrame(columns)


def clean_test(table):
    """Remove the samples that cannot be used.

    Two kinds of samples are removed:
    - rows with missing values;
    - rows whose time is not later than the row before. The tester writes
      the same time twice when a test step changes, repeats the last sample
      at the end of a file, and repeats a frozen value when its logger
      stalls. Keeping those rows would give a time step of zero.

    Input:  table from load_test
    Output: (clean table, number of removed rows)
    """
    rows_before = len(table)
    table = table.dropna()

    # Keep a row only if its time is later than every earlier time.
    # Comparing with the running maximum (not only the previous row) also
    # removes a stretch of samples after the clock jumped back.
    time_s = table["time_s"].to_numpy()
    latest_before = np.maximum.accumulate(np.concatenate(([-np.inf], time_s[:-1])))
    keep = time_s > latest_before

    clean = table[keep].reset_index(drop=True)
    return clean, rows_before - len(clean)


def check_drive_cycle(table, ambient_temperature_c):
    """List the problems that make a drive cycle file unusable.

    A drive cycle is used only if it was logged without interruption, at the
    intended temperature, and from full to (nearly) the end of the test.

    Input:
        table: raw table from load_test (before cleaning)
        ambient_temperature_c: chamber temperature of the test
    Output: list of short problem descriptions (empty list = file is usable)
    """
    problems = []
    time_s = table["time_s"].to_numpy()
    time_step_s = np.diff(time_s)

    if table.isna().any().any():
        problems.append("missing values")
    if (time_step_s < -1.0).any():
        problems.append("test restarted (time jumps back)")
    if time_step_s.max() > 10.0:
        problems.append(f"logging gap of {time_step_s.max():.0f} s")

    # The cell should start at the chamber temperature. A large difference
    # means the test did not run at the temperature in the folder name.
    start_temperature_c = table["temperature_c"].iloc[0]
    if abs(start_temperature_c - ambient_temperature_c) > 5.0:
        problems.append(f"cell started at {start_temperature_c:.0f} degC")

    # A complete drive cycle test removes most of the usable charge
    # (the tests stop at 95 % of the 1C capacity, at least 1.5 Ah here).
    discharged_ah = 0.0 - table["ah_counter_ah"].min()
    if discharged_ah < 1.0:
        problems.append(f"only {discharged_ah:.2f} Ah discharged")
    return problems
