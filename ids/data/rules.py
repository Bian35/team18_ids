"""Numeric rules for training data and dashboard inputs."""

import numpy as np
import pandas as pd

# The forest uses float32 internally, so even finite values must fit that range.
FLOAT32_MAX = float(np.finfo(np.float32).max)

PORT_COLUMNS = {"Destination Port"}
# CICFlowMeter uses -1 when it has no measurement for the initial TCP window.
NOT_OBSERVED_COLUMNS = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}

# Counts and lengths are integers. Rates and averages can be fractional.
WHOLE_NUMBER_COLUMNS = {
    "Destination Port",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Min Packet Length",
    "Max Packet Length",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
}


def rule_text(column):
    """Describe the allowed values for a feature in an error message."""
    if column in PORT_COLUMNS:
        return "a whole number from 0 to 65535"
    if column in NOT_OBSERVED_COLUMNS:
        return "-1 (not observed) or a whole number of 0 or more"
    if column in WHOLE_NUMBER_COLUMNS:
        return "a whole number of 0 or more"
    return "a number of 0 or more"


def missing_cells(data):
    """Flag missing values, infinities and numbers outside the float32 range."""
    values = data.to_numpy(dtype=float)
    # A value such as 1e99 fits in a float64 but overflows a float32.
    return ~np.isfinite(values) | (np.abs(values) > FLOAT32_MAX)


def impossible_cells(data):
    """Flag values that violate the rules for their respective features."""
    values = data.to_numpy(dtype=float)
    # Keep one flag per cell so error messages can identify the record and column.
    impossible = np.zeros(values.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        for position, column in enumerate(data.columns):
            value = values[:, position]
            # Only the initial window fields allow -1.
            if column in NOT_OBSERVED_COLUMNS:
                bad = (value < 0) & (value != -1)
            else:
                bad = value < 0
            # Port numbers range from 0 to 65535 inclusive.
            if column in PORT_COLUMNS:
                bad = bad | (value > 65535)
            if column in WHOLE_NUMBER_COLUMNS:
                # Detect fractions without rounding the input values.
                bad = bad | (value != np.round(value))
            # Leave non-finite values to the missing-value check.
            impossible[:, position] = bad & np.isfinite(value)
    return impossible


def to_numbers(data):
    """Convert features to numbers, marking unparseable cells as NaN."""
    # Preserve each cell's position for error reporting.
    return data.apply(pd.to_numeric, errors="coerce")
