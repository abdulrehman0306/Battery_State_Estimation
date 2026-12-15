"""Equivalent circuit model (ECM) of the cell, with one or two RC pairs.

The circuit, from the cell's inside to its terminals:

    OCV(SOC) --- R0 --- [R1 || C1] --- [R2 || C2] --- terminal voltage

- OCV(SOC): the voltage source, from src/ocv.py.
- R0: the instant resistance (wires, current collectors, electrolyte).
  The voltage jumps by R0 * I the moment the current changes.
- R1 || C1 and R2 || C2: RC pairs. Each one is a voltage that builds up
  slowly while current flows and decays slowly in a rest, with a time
  constant tau = R * C. They stand for the slower processes inside the
  cell (charge transfer at the electrode surfaces, lithium diffusion).
  The one-RC model has only R1 || C1.

With the sign convention of the data (current > 0 when charging):

    terminal voltage = OCV(SOC) + R0 * I + v_rc1 + v_rc2

Charging pushes the voltage above the OCV, discharging pulls it below.

Each RC voltage follows   dv/dt = -v / tau + I / C.
For a current that is constant during a time step dt, the exact solution is

    v(k+1) = v(k) * exp(-dt / tau) + R * (1 - exp(-dt / tau)) * I(k)

which is used below (no small-step approximation needed).
"""

import numpy as np

from src.lookup import interpolate_soc_temperature
from src.ocv import ocv_from_soc

PARAMETERS_1RC = ["r0_ohm", "r1_ohm", "tau1_s"]
PARAMETERS_2RC = ["r0_ohm", "r1_ohm", "tau1_s", "r2_ohm", "tau2_s"]


def rc_voltage(time_s, current_a, r_ohm, tau_s):
    """Voltage of one RC pair over time, starting at 0 V.

    r_ohm and tau_s may be single numbers or arrays (one value per sample).
    The current of sample k is held until sample k+1.
    """
    time_s = np.asarray(time_s, dtype=float)
    current_a = np.asarray(current_a, dtype=float)
    r_ohm = np.broadcast_to(np.asarray(r_ohm, dtype=float), time_s.shape)
    tau_s = np.broadcast_to(np.asarray(tau_s, dtype=float), time_s.shape)

    step_s = np.diff(time_s)
    decay = np.exp(-step_s / tau_s[:-1])
    gain = r_ohm[:-1] * (1.0 - decay)

    voltage_v = np.zeros(len(time_s))
    for k in range(len(step_s)):
        voltage_v[k + 1] = voltage_v[k] * decay[k] + gain[k] * current_a[k]
    return voltage_v


def model_parameters(parameter_table, soc_percent, temperature_c, names):
    """Look up the model parameters for every sample.

    Output: dict {parameter name: array with one value per sample}
    """
    return {name: interpolate_soc_temperature(parameter_table, name, soc_percent, temperature_c)
            for name in names}


def simulate_voltage(time_s, current_a, soc_percent, temperature_c, ocv_table,
                     parameter_table, number_of_rc):
    """Terminal voltage of the model for a measured current profile.

    Inputs:
        time_s, current_a: measured time and current (current > 0 = charging)
        soc_percent: SOC of every sample (in Stage 2 the reference SOC, so
                     the test checks the model and not an SOC estimate)
        temperature_c: measured cell temperature of every sample
        ocv_table, parameter_table: from src/ocv.py and src/parameter_fit.py
        number_of_rc: 1 or 2
    Output: model voltage in volts, one value per sample
    """
    names = PARAMETERS_1RC if number_of_rc == 1 else PARAMETERS_2RC
    parameters = model_parameters(parameter_table, soc_percent, temperature_c, names)

    voltage_v = ocv_from_soc(soc_percent, temperature_c, ocv_table)
    voltage_v = voltage_v + parameters["r0_ohm"] * np.asarray(current_a, dtype=float)
    voltage_v = voltage_v + rc_voltage(time_s, current_a, parameters["r1_ohm"], parameters["tau1_s"])
    if number_of_rc == 2:
        voltage_v = voltage_v + rc_voltage(time_s, current_a, parameters["r2_ohm"], parameters["tau2_s"])
    return voltage_v
