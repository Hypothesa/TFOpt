"""Validate numerical time-series tables without altering scientific scaling."""
import numpy as np

def validate_timeseries(frame, metadata):
    missing=set(metadata)-set(frame.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    from tfopt.processing.timecols import time_columns
    columns=[c for c in frame.columns if c not in metadata]
    if not columns:
        raise ValueError('No time-series columns')
    columns=time_columns(frame.columns, metadata, warn=False)
    values=frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Time series contains missing or non-finite values')
    return columns
