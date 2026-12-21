"""Time columns of input1 and input3, named by their time (or, as before, taken by position).

A header that reads as a finite number is a time (in minutes unless a unit is given): ``0``, ``0.5``, ``4``. The
named columns must be unique and sorted by time; when the caller knows the configured grid and the number of
columns, they must match it. Files whose time headers are not numbers (``x1``..``xN`` or any other labels, the
layout up to now) are still read by position, in file order, and log a warning. A file that mixes numeric and
other time headers is refused. This mirrors PhosKinTime's ``phoskintime.networkmodel.data.time_columns`` (copied,
not imported: the tools do not depend on PhosKinTime). Only the headers are interpreted; values are never changed.
"""
from __future__ import annotations

import logging
import math

import numpy as np

log = logging.getLogger(__name__)

#: Length in minutes of the units a header may be written in.
TIME_UNITS = {"min": 1.0, "h": 60.0, "s": 1.0 / 60.0}
_RTOL = 1e-9


def parse_time_header(name):
    """The time a header names (a finite number), or None."""
    s = str(name).strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def time_columns(columns, ids=("GeneID", "Psite"), *, n=None, grid=None, time_unit="min", what="input", warn=True):
    """The labels of the time columns of a wide table (every column that is not an identifier), in time order.

    Args:
        columns: The table's column labels.
        ids: The identifier columns (not time columns).
        n (int | None): The number of time columns expected (default: ``len(grid)`` when a grid is given).
        grid: Optional time grid in minutes; named columns must be exactly these times (relative tolerance 1e-9).
        time_unit (str): Unit of named headers ("min", "h" or "s").
        what (str): The table's name in messages.
        warn (bool): Log the warning for positional headers.

    Returns:
        list: The labels; for positional files in file order, for named files sorted by time (= file order).

    Raises:
        ValueError: A mix of named and other headers, a wrong number of columns, an unsorted or repeated time, times
            that are not the grid, an unknown unit, or no time columns.
    """
    cols = [c for c in columns if c not in ids]
    if not cols:
        raise ValueError(f"{what}: no time columns")
    if n is None and grid is not None:
        n = len(grid)
    times = [parse_time_header(c) for c in cols]
    if all(t is None for t in times):
        if n is not None and len(cols) != n:
            raise ValueError(f"{what} has {len(cols)} time columns; expected {n}")
        if warn:
            log.warning("%s: time columns %s..%s are read by position; a later version will require headers that "
                        "are the times (0, 0.5, ...).", what, cols[0], cols[-1])
        return cols
    bad = [c for c, t in zip(cols, times) if t is None]
    if bad:
        raise ValueError(f"{what}: time columns mix headers that are times with others ({bad[:3]}); use one style")
    if n is not None and len(cols) != n:
        raise ValueError(f"{what} has {len(cols)} time columns; expected {n}")
    if time_unit not in TIME_UNITS:
        raise ValueError(f"time_unit must be one of {tuple(TIME_UNITS)}, got {time_unit!r}")
    for a, b in zip(times, times[1:]):
        if b == a:
            raise ValueError(f"{what}: two columns of time {a:g}; each time has one column")
        if b < a:
            raise ValueError(f"{what}: time columns are not sorted by time ({a:g} before {b:g})")
    if grid is not None:
        mins = np.asarray(times) * TIME_UNITS[time_unit]
        if not np.allclose(mins, np.asarray(grid, dtype=float), rtol=_RTOL, atol=1e-12):
            raise ValueError(f"{what}: the time columns {times} ({time_unit}) are not the configured time points "
                             f"{list(grid)} (min)")
    return cols
