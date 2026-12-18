"""Capacity fade and resistance growth of the KIT cells, per test condition.

The cells were tested for different lengths of time, so their last
check-ups cannot be compared directly. Instead each cell is compared at
the same point:
    calendar cells (resting):          after 300 days
    cyclic and profile cells (cycled): after 300 equivalent full cycles
The value there is interpolated linearly between the two check-ups
around that point. A cell that stopped before that point has no value.
"""

import numpy as np
import pandas as pd

COMPARE_DAYS = 300.0
COMPARE_CYCLES = 300.0

# Cells of the authors' capacity recovery side experiment (dataset readme
# "Readme v2.pdf", Table 1): rested at 10 % SOC for about 2.5 days just
# before check-up 24, which is checkup_number 23 here (numbering from 0).
# Part of their capacity loss came back for a short time.
RECOVERY_EXPERIMENT_CELLS = ["P002-3", "P003-3", "P004-3", "P006-1", "P007-3", "P008-2",
                             "P010-2", "P011-3", "P012-1", "P014-2", "P015-3", "P016-1"]
RECOVERY_EXPERIMENT_CHECKUP = 23


def value_at(x, y, x_target):
    """y at x_target by linear interpolation; NaN outside the measured range."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or x_target < x[0] or x_target > x[-1]:
        return float("nan")
    return float(np.interp(x_target, x, y))


def lasting_capacity_rises(checkups, lag=2):
    """Check-ups where the capacity is above the lowest value the cell had
    `lag` or more check-ups earlier.

    A single rise from one check-up to the next can come from the
    measurement itself (for example a slightly warmer cell). A capacity
    that stays above an earlier value would mean the cell got better,
    which ageing does not do.

    Input:  check-up table (cell_id, checkup_number, capacity_ah, valid)
    Output: DataFrame of the rises, with the rise in mAh.
    """
    rows = []
    for cell_id, cell in checkups[checkups["valid"]].groupby("cell_id"):
        capacity_ah = cell["capacity_ah"].to_numpy()
        numbers = cell["checkup_number"].to_numpy()
        for index in range(lag, len(capacity_ah)):
            lowest_before_ah = capacity_ah[:index - lag + 1].min()
            if capacity_ah[index] > lowest_before_ah:
                rows.append({"cell_id": cell_id, "checkup_number": int(numbers[index]),
                             "rise_mah": 1000.0 * (capacity_ah[index] - lowest_before_ah)})
    return pd.DataFrame(rows, columns=["cell_id", "checkup_number", "rise_mah"])


def cell_values_at_compare_point(conditions, checkups, resistance):
    """Capacity and resistance of every cell at its comparison point.

    Output: one row per cell with x_name ("days" or "equivalent full
    cycles"), soh_percent and r_10ms_growth_percent at the comparison
    point, and the same at the cell's last check-up.
    """
    valid = checkups[checkups["valid"]]
    with_resistance = valid.merge(resistance[["cell_id", "checkup_number", "r_10ms_growth_percent"]],
                                  on=["cell_id", "checkup_number"], how="left")
    rows = []
    for condition in conditions.itertuples():
        cell = with_resistance[with_resistance["cell_id"] == condition.cell_id]
        if condition.age_type == "calendar":
            x_column, x_target, x_name = "days_since_start", COMPARE_DAYS, "days"
        else:
            x_column, x_target, x_name = "equivalent_full_cycles", COMPARE_CYCLES, "equivalent full cycles"
        cell_r = cell.dropna(subset=["r_10ms_growth_percent"])
        rows.append({
            "cell_id": condition.cell_id,
            "compare_at": f"{x_target:.0f} {x_name}",
            "soh_at_compare_percent": value_at(cell[x_column], cell["soh_percent"], x_target),
            "r_10ms_growth_at_compare_percent": value_at(cell_r[x_column], cell_r["r_10ms_growth_percent"],
                                                         x_target),
            "last_x": cell[x_column].iloc[-1],
            "last_soh_percent": cell["soh_percent"].iloc[-1],
            "last_r_10ms_growth_percent": cell_r["r_10ms_growth_percent"].iloc[-1] if len(cell_r) else np.nan,
        })
    return conditions.merge(pd.DataFrame(rows), on="cell_id")


def by_condition(cell_values):
    """Mean and spread over the three cells of each test condition."""
    grouped = cell_values.groupby(["parameter_id", "age_type", "description", "temperature_c",
                                   "storage_soc_percent", "charge_rate_c", "discharge_rate_c",
                                   "v_min_v", "v_max_v", "profile", "compare_at"], as_index=False)
    return grouped.agg(
        cells=("cell_id", "size"),
        cells_reaching_compare_point=("soh_at_compare_percent", "count"),
        soh_at_compare_percent=("soh_at_compare_percent", "mean"),
        soh_at_compare_min_percent=("soh_at_compare_percent", "min"),
        soh_at_compare_max_percent=("soh_at_compare_percent", "max"),
        r_10ms_growth_at_compare_percent=("r_10ms_growth_at_compare_percent", "mean"),
        last_x_mean=("last_x", "mean"),
        last_soh_percent=("last_soh_percent", "mean"),
        last_r_10ms_growth_percent=("last_r_10ms_growth_percent", "mean"),
    )
