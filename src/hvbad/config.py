"""Pack layout, sensor rates and the fault catalogue.

All values are illustrative, in the range of a high-power NMC pack.
They are not the specification of any real race-car battery.
"""

from dataclasses import dataclass

# ---------------------------------------------------------------- pack layout
N_CELLS = 96                 # cells in series
CELLS_PER_MODULE = 8
N_MODULES = N_CELLS // CELLS_PER_MODULE          # 12
TEMP_SENSORS_PER_MODULE = 2
N_TEMPS = N_MODULES * TEMP_SENSORS_PER_MODULE     # 24
CELLS_PER_TEMP = CELLS_PER_MODULE // TEMP_SENSORS_PER_MODULE  # 4

# ---------------------------------------------------------------- sensor rates
SIM_HZ = 10                  # simulation step
CELL_V_HZ = 10               # BMS cell voltage frames
CURRENT_HZ = 10              # pack current sensor
TEMP_HZ = 1                  # cell temperature sensors
ISO_PERIOD_S = 5             # insulation monitor: one reading every 5 s
GRID_HZ = 1                  # common time base after synchronisation

SESSION_S = 1200             # one run on bench or track: 20 min

# ---------------------------------------------------------------- data errors
INVALID_VOLTAGE = 6.5535     # 0xFFFF * 0.1 mV: "no value" code from the BMS
VOLTAGE_RANGE = (0.5, 5.5)   # V, measurement range of the cell monitor
TEMP_RANGE = (-30.0, 125.0)  # degC, NTC range; -40 = open-circuit code
CURRENT_RANGE = (-600.0, 600.0)  # A

# ---------------------------------------------------------------- faults
FAULT_TYPES = (
    "internal_short",      # soft internal short circuit: self-discharge + heat
    "contact_resistance",  # degraded weld / busbar: higher resistance of one cell
    "voltage_sensor_drift",  # measurement offset grows over time
    "stuck_voltage_sensor",  # channel freezes at its last value
    "cooling_fault",         # reduced cooling of one module
    "insulation_fault",      # HV-to-chassis insulation resistance drops
)

# which channel group each fault shows up in
FAULT_GROUP = {
    "internal_short": "cell",
    "contact_resistance": "cell",
    "voltage_sensor_drift": "cell",
    "stuck_voltage_sensor": "cell",
    "cooling_fault": "temp",
    "insulation_fault": "iso",
}

GROUPS = ("cell", "temp", "iso")
GROUP_CHANNELS = {"cell": N_CELLS, "temp": N_TEMPS, "iso": 1}


@dataclass(frozen=True)
class DatasetConfig:
    n_sessions: int = 120
    n_train: int = 48        # first sessions: fit models (normal sessions only)
    n_val: int = 24          # next sessions: tune alarm thresholds
    fault_fraction: float = 0.5
    seed: int = 7

    @property
    def n_test(self) -> int:
        return self.n_sessions - self.n_train - self.n_val
