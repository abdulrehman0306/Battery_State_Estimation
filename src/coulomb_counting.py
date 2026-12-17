"""Coulomb counting: SOC from the integral of the measured current.

The idea is simple bookkeeping. Start from a known SOC, then add up all
the charge that flows in or out:

    soc_percent(t) = initial_soc_percent + 100 % * (integral of I dt) / capacity

with I in A (positive = charging), time in hours and capacity in Ah.

It has no way to correct itself. Every error in the inputs stays in the
SOC for good:
- a wrong initial SOC gives a constant SOC error;
- a constant current sensor offset gives an SOC error that grows by
  100 % * offset / capacity every hour;
- a wrong capacity gives an error that grows with the charge moved.
"""

import numpy as np

from src.reference_soc import integrated_charge_ah


def coulomb_counting_soc(time_s, current_a, capacity_ah, initial_soc_percent=100.0, current_offset_a=0.0):
    """SOC in percent by coulomb counting.

    Inputs:
        time_s, current_a: measured time and current (current > 0 = charging)
        capacity_ah: the capacity the estimator assumes, in Ah
        initial_soc_percent: the SOC the estimator assumes at the start
        current_offset_a: a constant error added to the measured current,
            to show what a current sensor offset does (0 = sensor as logged)
    Output: numpy array of SOC in percent. It is not clipped to 0..100 %,
            so an error stays visible even where it would push the SOC out
            of range.
    """
    sensed_current_a = np.asarray(current_a, dtype=float) + current_offset_a
    charge_ah = integrated_charge_ah(time_s, sensed_current_a)
    return initial_soc_percent + 100.0 * charge_ah / capacity_ah


def soc_error_metrics(estimate_percent, reference_percent):
    """Error of an SOC estimate against the reference SOC, in SOC percent.

    Output: dict with rmse_percent, max_abs_error_percent, final_error_percent
            (error = estimate minus reference)
    """
    error = np.asarray(estimate_percent, dtype=float) - np.asarray(reference_percent, dtype=float)
    return {
        "rmse_percent": float(np.sqrt(np.mean(error ** 2))),
        "max_abs_error_percent": float(np.max(np.abs(error))),
        "final_error_percent": float(error[-1]),
    }
