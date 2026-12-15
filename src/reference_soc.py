"""Reference ("true") state of charge from the measured charge.

Definition used in this project
-------------------------------
SOC is the charge still stored in the cell, as a percentage of the
reference capacity:

    soc_percent(t) = 100 % - 100 % * (charge taken out since full) / capacity

- "Full" (100 %) is the end of the tester's standard charge: constant
  current at 1C to 4.2 V, then constant voltage until the current falls to
  50 mA, done at a cell temperature of 22 degC or more. Every drive cycle
  file starts right after such a charge.
- The charge taken out is the tester's own amp-hour counter. The tester
  integrates current internally at a high rate, so its counter does not
  depend on the logged samples (it still counts during a logging gap).
- The capacity is ONE fixed number for the cell: the charge measured in
  the slow C/20 discharge at 25 degC (from full to 2.8 V). A slow discharge
  at room temperature gets out nearly all the charge, so this is the best
  measure of how much charge the cell holds.

Because the capacity is fixed, a cold cell reaches its voltage limit
while it still holds charge: a drive cycle at -20 degC ends at about
40 % SOC, not at 0 %. That is real: the charge is still in the cell, it
just cannot be taken out quickly at that temperature.
"""

import numpy as np

from src.lg_data import clean_test, load_test

SECONDS_PER_HOUR = 3600.0


def discharge_capacity_ah(table):
    """Charge taken out of a full cell until the discharge stops.

    Used for the capacity tests (C/20 and 1C). The file may continue with a
    rest and a charge, so the discharge end is where the amp-hour counter
    reaches its lowest value.

    Input:  table from load_test (counter starts at 0 for a full cell)
    Output: capacity in Ah (positive number)
    """
    ah_counter_ah = table["ah_counter_ah"].to_numpy()
    return -(ah_counter_ah.min() - ah_counter_ah[0])


def reference_capacity_ah(c20_25degc_path):
    """Reference capacity: C/20 discharge capacity at 25 degC, in Ah."""
    table, _ = clean_test(load_test(c20_25degc_path))
    return discharge_capacity_ah(table)


def reference_soc_percent(ah_counter_ah, capacity_ah, initial_soc_percent=100.0):
    """Reference SOC from the tester's amp-hour counter.

    Inputs:
        ah_counter_ah: counter values (0 at the start, negative = discharged)
        capacity_ah: reference capacity in Ah
        initial_soc_percent: SOC at the start of the file (100 after a charge)
    Output: numpy array of SOC values in percent
    """
    ah_counter_ah = np.asarray(ah_counter_ah, dtype=float)
    # The counter normally starts at 0, but subtract its first value to be
    # safe, so only the charge moved during this file counts.
    charge_moved_ah = ah_counter_ah - ah_counter_ah[0]
    return initial_soc_percent + 100.0 * charge_moved_ah / capacity_ah


def integrated_charge_ah(time_s, current_a):
    """Charge moved, found by integrating the logged current over time.

    This is used only as a check of the tester's counter. Trapezoid rule:
    each step adds the average of two neighbouring currents times the step.

    Inputs: time in s, current in A (negative = discharge)
    Output: numpy array of cumulative charge in Ah, starting at 0
    """
    time_s = np.asarray(time_s, dtype=float)
    current_a = np.asarray(current_a, dtype=float)
    step_charge_as = 0.5 * (current_a[1:] + current_a[:-1]) * np.diff(time_s)
    return np.concatenate(([0.0], np.cumsum(step_charge_as))) / SECONDS_PER_HOUR
