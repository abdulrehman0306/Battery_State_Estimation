"""Drives of aged cells from the KIT log data (Luh and Blank, DOI 10.35097/kww7jv8ajuvchcah).

The WLTP profile cells repeat the same routine for up to 600 days:
    1. charge at their operating temperature to 4.2 V (constant current,
       then constant voltage until the current falls to 0.3 A);
    2. rest a few minutes;
    3. drive half-hour blocks of a WLTP power profile, with short pauses
       between blocks, until the cell is empty (about 15 blocks);
then charge again. About every three weeks the routine stops for a
check-up at room temperature that measures the capacity.

One "drive" here is everything from the end of a charge to the end of
the last WLTP block before the next charge. Only cells that charge to
4.2 V (the "WLTP 10-100 %" conditions) are used, so every drive starts
from a full cell, as the McMaster drive cycles do.

The logs used are the 2 s files (each value is the mean over 2 s) inside
cell_log_age_ultracompr.7z.
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.kit_ageing import KIT_DATASET_DIR, extract_archive_if_needed

REPO_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_DIR / "data" / "raw" / "kit_ageing" / "log_age"
LOG_ARCHIVE = LOG_DIR / "cell_log_age_ultracompr.7z"
EXTRACTED_DIR = LOG_DIR / "extracted"
COMPACT_DIR = LOG_DIR / "compact"

# The log time is counted from the start of the experiment; this is that
# start as a unix time (dataset "Data Structure" sheet, LOG_AGE).
EXPERIMENT_START_UNIX_S = 1665593100

# WLTP 10-100 % cells at 0, 10, 25 and 40 degC (3 cells each).
DRIVE_CELLS = [f"P0{parameter}-{cell}" for parameter in (65, 68, 71, 74) for cell in (1, 2, 3)]

CYCLING_AT_OPERATING_TEMPERATURE = 1   # cyc_condition in the end-of-charge files
FULL_CHARGE_VOLTAGE_V = 4.2


def log_file_name(cell_id):
    """Name of a cell's 2 s log inside the archive, e.g. P071-1 ->
    cell_log_age_2s_P071_1_S11_C03.csv (the board and channel part is
    looked up)."""
    parameter, number = cell_id[1:].split("-")
    pattern = f"cell_log_age_2s_P{parameter}_{number}_"
    names = [p.name for p in EXTRACTED_DIR.glob(pattern + "*.csv")]
    if not names:
        import py7zr  # only needed once, to unpack
        with py7zr.SevenZipFile(LOG_ARCHIVE) as archive:
            names = [n for n in archive.getnames() if n.startswith(pattern)]
            archive.extract(path=EXTRACTED_DIR, targets=names)
    return names[0]


def load_log(cell_id):
    """The 2 s log of one cell as arrays (kept as a compact .npz after the
    first read, because the CSV files are 1-2 GB each).

    Output: dict with time_s (unix time), voltage_v, current_a
            (< 0 = discharge), temperature_c
    """
    COMPACT_DIR.mkdir(parents=True, exist_ok=True)
    compact = COMPACT_DIR / f"{cell_id}.npz"
    if not compact.exists():
        table = pd.read_csv(EXTRACTED_DIR / log_file_name(cell_id), sep=";",
                            usecols=["timestamp_s", "v_raw_V", "i_raw_A", "t_cell_degC"],
                            dtype={"timestamp_s": np.float64, "v_raw_V": np.float32,
                                   "i_raw_A": np.float32, "t_cell_degC": np.float32})
        np.savez(compact, time_s=table["timestamp_s"].to_numpy() + EXPERIMENT_START_UNIX_S,
                 voltage_v=table["v_raw_V"].to_numpy(), current_a=table["i_raw_A"].to_numpy(),
                 temperature_c=table["t_cell_degC"].to_numpy())
    with np.load(compact) as data:
        return {name: data[name] for name in data.files}


def end_of_run_rows(cell_id):
    """The cell's end-of-charge/discharge summary rows (cell_eocv2.zip)."""
    extract_archive_if_needed()
    with zipfile.ZipFile(KIT_DATASET_DIR / "cell_eocv2.zip") as archive:
        parameter, number = cell_id[1:].split("-")
        name = [n for n in archive.namelist() if f"_P{parameter}_{number}_" in n][0]
        return pd.read_csv(io.BytesIO(archive.read(name)), sep=";")


def drive_windows(cell_id):
    """Start and end time of every drive of one cell.

    The summary row of a run is written when the run ends, and holds its
    duration. A drive starts at the end of a charge to 4.2 V and ends at
    the end of the last discharge block before the next charge.

    Output: DataFrame with start_s, end_s (unix time) and blocks (number
            of WLTP blocks in the drive).
    """
    rows = end_of_run_rows(cell_id)
    rows = rows[rows["cyc_condition"] == CYCLING_AT_OPERATING_TEMPERATURE].reset_index(drop=True)
    windows = []
    for index in rows.index[rows["cyc_charged"] == 1]:
        if not np.isclose(rows.loc[index, "v_max_target_V"], FULL_CHARGE_VOLTAGE_V):
            continue
        blocks = []
        following = index + 1
        while following < len(rows) and rows.loc[following, "cyc_charged"] == 0:
            blocks.append(following)
            following += 1
        if blocks:
            windows.append({"start_s": rows.loc[index, "timestamp_s"],
                            "end_s": rows.loc[blocks[-1], "timestamp_s"], "blocks": len(blocks)})
    return pd.DataFrame(windows)


def cut_drive(log, start_s, end_s):
    """The log samples of one drive, with the time starting at 0."""
    keep = (log["time_s"] >= start_s) & (log["time_s"] <= end_s)
    drive = {name: values[keep].astype(float) for name, values in log.items()}
    drive["start_unix_s"] = start_s
    drive["time_s"] = drive["time_s"] - drive["time_s"][0]
    return drive


def reference_soc_percent(time_s, current_a, capacity_ah):
    """SOC the cell really had: full at the start, minus the charge taken
    out, divided by the capacity the cell had at that time (from its
    check-ups). Charge from the 2 s mean currents (trapezoid rule).

    The drive starts after a charge that stopped when the current fell to
    0.3 A at 4.2 V, while the check-up capacity counts from a charge that
    stopped at 0.15 A. So "100 %" here is a little below the check-up's
    full; the same for new and aged drives.
    """
    charge_ah = np.concatenate(([0.0], np.cumsum(0.5 * (current_a[1:] + current_a[:-1]) * np.diff(time_s))))
    return 100.0 + 100.0 * charge_ah / 3600.0 / capacity_ah
