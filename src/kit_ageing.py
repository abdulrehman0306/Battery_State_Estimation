"""Load the KIT cell ageing data (Luh and Blank, RADAR4KIT DOI 10.35097/1969).

228 LG INR18650HG2 cells were aged for up to 600 days under 76 operating
conditions (3 cells per condition): resting at a fixed SOC (calendar
ageing), cycling between voltage limits (cyclic ageing), or driving
profiles (profile ageing), at 0, 10, 25 or 40 degC.

About every three weeks every cell went through a check-up at room
temperature:
- a capacity measurement: full charge to 4.2 V, then discharge at 1 A
  (1/3 C) to 2.5 V, held at 2.5 V until the current falls to 0.15 A;
- pulse tests (+-1 A) and impedance spectra at 10, 30, 50, 70, 90 % SOC.

This module reads three result files of the dataset, straight from their
zip archives:
    cfg.zip        test conditions of each cell
    cell_eocv2.zip one row at the end of each charge or discharge
    cell_plsv2.zip pulse test results
"""

import io
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
KIT_DIR = REPO_DIR / "data" / "raw" / "kit_ageing"
KIT_TAR_FILE = KIT_DIR / "10.35097-1969.tar"
KIT_DATASET_DIR = KIT_DIR / "extracted" / "10.35097-1969" / "data" / "dataset"

NOMINAL_CAPACITY_AH = 3.0  # datasheet value, used for equivalent full cycles

# Codes used in the dataset (from its "Data Structure" spreadsheet).
AGE_TYPES = {1: "calendar", 2: "cyclic", 3: "profile"}
CHECKUP_AT_ROOM_TEMPERATURE = 2   # cyc_condition
DISCHARGE_RUN = 0                 # cyc_charged: 0 = the run was a discharge

# A check-up is meant to run at room temperature. A few were logged with
# the cell near 2 degC; their capacity is lower because of the cold, not
# because of ageing, so they are flagged.
MIN_CHECKUP_TEMPERATURE_C = 15.0

# Cell file names look like "cell_eocv2_P010_1_S11_C10.csv":
# parameter set 10, cell 1 of 3, cycler board 11, channel 10.
CELL_NAME_PATTERN = re.compile(r"P(\d{3})_(\d)_S(\d\d)_C(\d\d)")


def extract_archive_if_needed():
    """Unpack the downloaded .tar file once (the zip files inside stay zipped)."""
    if KIT_DATASET_DIR.exists():
        return
    if not KIT_TAR_FILE.exists():
        raise FileNotFoundError(f"{KIT_TAR_FILE} not found. Run: python scripts/download_data.py --ageing-help")
    with tarfile.open(KIT_TAR_FILE) as archive:
        # filter="data" refuses links and absolute paths inside the archive.
        archive.extractall(KIT_DIR / "extracted", filter="data")


def cell_id_from_name(file_name):
    """Turn a file name into the cell id used in the paper, e.g. "P010-1".

    Returns None for the "P000" files, which belong to a side experiment
    and hold no cell.
    """
    match = CELL_NAME_PATTERN.search(file_name)
    if match is None or match.group(1) == "000":
        return None
    return f"P{match.group(1)}-{match.group(2)}"


def read_cell_files(zip_name):
    """Read every cell CSV file of one zip archive.

    Output: dict {cell_id: DataFrame}
    """
    extract_archive_if_needed()
    tables = {}
    with zipfile.ZipFile(KIT_DATASET_DIR / zip_name) as archive:
        for name in archive.namelist():
            cell_id = cell_id_from_name(name) if name.startswith("cell_") else None
            if cell_id is None:
                continue
            tables[cell_id] = pd.read_csv(io.BytesIO(archive.read(name)), sep=";")
    return tables


def load_cell_conditions():
    """Test conditions of every cell, one row per cell.

    Output columns: cell_id, parameter_id, age_type ("calendar", "cyclic",
    "profile"), temperature_c, storage_soc_percent (calendar cells),
    charge_rate_c and discharge_rate_c (cyclic cells), voltage window,
    profile number (profile cells), and a short text description.
    """
    rows = []
    for cell_id, table in read_cell_files("cfg.zip").items():
        config = table.iloc[0]
        age_type = AGE_TYPES[int(config["age_type"])]
        row = {
            "cell_id": cell_id,
            "parameter_id": int(config["parameter_id"]),
            "age_type": age_type,
            "temperature_c": int(config["age_temp"]),
            "storage_soc_percent": int(config["age_soc"]),
            "charge_rate_c": float(config["age_chg_rate"]),
            "discharge_rate_c": float(config["age_dischg_rate"]),
            "v_min_v": float(config["V_min_cyc_V"]),
            "v_max_v": float(config["V_max_cyc_V"]),
            "profile": int(config["age_profile"]),
        }
        row["description"] = describe_condition(row)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cell_id").reset_index(drop=True)


def describe_condition(condition):
    """Short readable text for one test condition."""
    temperature = f"{condition['temperature_c']} degC"
    if condition["age_type"] == "calendar":
        return f"calendar, {condition['storage_soc_percent']} % SOC, {temperature}"
    if condition["age_type"] == "cyclic":
        return (f"cyclic {condition['v_min_v']:.2f}-{condition['v_max_v']:.2f} V, "
                f"+{condition['charge_rate_c']:.2f}C/-{condition['discharge_rate_c']:.2f}C, {temperature}")
    profiles = {2: "WLTP 10-100 %", 3: "WLTP 10-90 %", 4: "WLTP extra high 10-90 %"}
    return f"profile {profiles.get(condition['profile'], condition['profile'])}, {temperature}"


def load_checkup_capacity():
    """Capacity measured in every check-up of every cell.

    The check-up discharge (1 A to 2.5 V, then constant voltage until
    0.15 A) is one row in the end-of-charge files. Its charge is the
    measured capacity.

    Output: DataFrame, one row per cell and check-up, with
        cell_id, checkup_number (0 = first), time, days_since_start,
        capacity_ah, start_temperature_c,
        equivalent_full_cycles (charge throughput / 2 / nominal capacity),
        soh_percent (capacity / capacity in the cell's first check-up),
        valid (False for check-ups run with a cold cell).
    """
    rows = []
    for cell_id, table in read_cell_files("cell_eocv2.zip").items():
        checkups = table[(table["cyc_condition"] == CHECKUP_AT_ROOM_TEMPERATURE) &
                         (table["cyc_charged"] == DISCHARGE_RUN)]
        for _, checkup in checkups.iterrows():
            # Equivalent full cycles: all charge that went in and out of the
            # cell so far, as a number of full 3 Ah cycles.
            throughput_ah = checkup["total_q_chg_sum_Ah"] + checkup["total_q_dischg_sum_Ah"]
            rows.append({
                "cell_id": cell_id,
                "checkup_number": int(checkup["num_cycles_checkup"]),
                "time": pd.to_datetime(checkup["timestamp_s"], unit="s"),
                "capacity_ah": -checkup["delta_q_Ah"],
                "start_temperature_c": checkup["t_start_degC"],
                "equivalent_full_cycles": throughput_ah / 2.0 / NOMINAL_CAPACITY_AH,
            })

    capacity = pd.DataFrame(rows).sort_values(["cell_id", "time"]).reset_index(drop=True)
    capacity["valid"] = capacity["start_temperature_c"] >= MIN_CHECKUP_TEMPERATURE_C

    # Ageing is measured against each cell's own first check-up, so small
    # differences between new cells do not count as ageing.
    first = capacity.groupby("cell_id")[["time", "capacity_ah"]].transform("first")
    capacity["days_since_start"] = (capacity["time"] - first["time"]).dt.total_seconds() / 86400.0
    capacity["soh_percent"] = 100.0 * capacity["capacity_ah"] / first["capacity_ah"]
    return capacity


def load_pulse_resistance(checkup_capacity):
    """Pulse resistance from the room temperature check-ups.

    Each pulse test gives two resistances from the voltage step of a 1 A
    current pulse: after 10 ms (mostly the ohmic resistance R0) and after
    1 s (R0 plus the fast part of the polarisation).

    Only pulses at room temperature (the cell's operating temperature would
    mix temperature into the ageing trend) and at 50 % SOC are kept.

    Input:  checkup_capacity from load_checkup_capacity (used to number the
            pulse tests by check-up: a pulse test belongs to the last
            capacity measurement before it)
    Output: DataFrame with cell_id, checkup_number, temperature_c,
            r_10ms_mohm, r_1s_mohm, and the growth in percent against the
            cell's first check-up.
    """
    rows = []
    for cell_id, table in read_cell_files("cell_plsv2.zip").items():
        # seq_nr 0 is the first sample of a pulse test; the resistances are
        # stored on that row.
        pulses = table[(table["seq_nr"] == 0) & (table["is_rt"] == 1) & (table["soc_nom"] == 50)]
        checkups = checkup_capacity[checkup_capacity["cell_id"] == cell_id]
        checkup_times = checkups["time"].to_numpy()
        for _, pulse in pulses.iterrows():
            pulse_time = np.datetime64(pd.to_datetime(pulse["timestamp_s"], unit="s"))
            index = np.searchsorted(checkup_times, pulse_time) - 1
            if index < 0:
                continue  # a pulse before the first capacity measurement
            rows.append({
                "cell_id": cell_id,
                "checkup_number": int(checkups["checkup_number"].iloc[index]),
                "temperature_c": pulse["t_avg_degC"],
                "r_10ms_mohm": pulse["r_ref_10ms_mOhm"],
                "r_1s_mohm": pulse["r_ref_1s_mOhm"],
            })

    resistance = pd.DataFrame(rows)
    # If a check-up has more than one 50 % pulse (it happens in the first
    # check-up), keep the last one.
    resistance = resistance.groupby(["cell_id", "checkup_number"], as_index=False).last()
    first = resistance.groupby("cell_id")[["r_10ms_mohm", "r_1s_mohm"]].transform("first")
    resistance["r_10ms_growth_percent"] = 100.0 * (resistance["r_10ms_mohm"] / first["r_10ms_mohm"] - 1.0)
    resistance["r_1s_growth_percent"] = 100.0 * (resistance["r_1s_mohm"] / first["r_1s_mohm"] - 1.0)
    return resistance
