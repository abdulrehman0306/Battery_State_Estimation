"""The usable drive cycles and the fixed split used from Stage 4 on.

Split, by drive cycle (never by random samples):
    tuning / training set: the eight Mixed cycles
    test set:              UDDS, HWFET, LA92 and US06
The same split serves the EKF noise tuning (Stage 4) and the neural
network training (Stage 5), so no method has seen the test cycles.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.lg_data import list_test_files

REPO_DIR = Path(__file__).resolve().parent.parent
STAGE1_DIR = REPO_DIR / "results" / "stage1"
TEST_CYCLES = ["UDDS", "HWFET", "LA92", "US06"]


def usable_drive_cycles():
    """Drive cycle files that passed the Stage 1 quality check.

    Output: DataFrame from list_test_files with an extra column "set"
            ("test" or "tuning").
    """
    quality = pd.read_csv(STAGE1_DIR / "drive_cycle_quality.csv")
    usable = {(row.ambient_temperature_c, row.drive_cycle) for row in quality.itertuples() if row.usable}
    files = list_test_files()
    cycles = files[files["kind"] == "drive_cycle"]
    keep = [(row.ambient_temperature_c, row.descriptor) in usable for row in cycles.itertuples()]
    cycles = cycles[keep].copy()
    cycles["set"] = np.where(cycles["descriptor"].isin(TEST_CYCLES), "test", "tuning")
    return cycles.reset_index(drop=True)
