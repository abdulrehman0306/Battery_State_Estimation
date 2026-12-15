"""Look up a value that depends on SOC and temperature.

Used for the OCV curve and for the model parameters. The table holds one
curve against SOC for each test temperature (-20, -10, 0, 10, 25, 40 degC).

A value is found in two steps:
1. on the curve of each temperature, linear interpolation in SOC;
2. between the two temperatures next to the cell temperature, linear
   interpolation in temperature.
Outside the table the nearest SOC or temperature is used (no extrapolation).
"""

import numpy as np


def interpolate_soc_temperature(table, value_column, soc_percent, temperature_c):
    """Look up value_column for each pair (soc_percent, temperature_c).

    Inputs:
        table: DataFrame with columns temperature_c, soc_percent, value_column
        soc_percent, temperature_c: numbers or arrays of the same length
    Output: numpy array of looked-up values
    """
    soc_percent = np.atleast_1d(np.asarray(soc_percent, dtype=float))
    temperature_c = np.broadcast_to(np.asarray(temperature_c, dtype=float), soc_percent.shape)

    temperatures = np.sort(table["temperature_c"].unique())
    values_per_temperature = []
    for temperature in temperatures:
        curve = table[table["temperature_c"] == temperature].sort_values("soc_percent")
        values_per_temperature.append(np.interp(soc_percent, curve["soc_percent"], curve[value_column]))
    values_per_temperature = np.array(values_per_temperature)

    # Weight of the upper neighbouring temperature (0 = all lower, 1 = all upper).
    clipped = np.clip(temperature_c, temperatures[0], temperatures[-1])
    upper = np.clip(np.searchsorted(temperatures, clipped), 1, len(temperatures) - 1)
    lower = upper - 1
    weight = (clipped - temperatures[lower]) / (temperatures[upper] - temperatures[lower])

    columns = np.arange(len(soc_percent))
    return ((1.0 - weight) * values_per_temperature[lower, columns]
            + weight * values_per_temperature[upper, columns])
