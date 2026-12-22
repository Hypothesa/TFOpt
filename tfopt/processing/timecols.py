"""Time columns of input1 and input3: every time column is named by its time.

A header that reads as a finite number is a time, in the file's declared ``time_unit`` (``s``, ``min`` or ``h``):
``0``, ``0.5``, ``4``. The columns must be unique and sorted by time. Files whose time columns are named ``x1``..``xN``
(the positional layout of TFOpt 0.2 and earlier) are refused with the command that converts them, ``phoskintime
convert-times``. The model works in minutes. The rules are those of PhosKinTime's CONTRACTS.md section 2 and its
``networkmodel.data.time_columns`` (copied, not imported: the tools do not depend on PhosKinTime). Only the headers
are interpreted here; values are never changed.
"""
from __future__ import annotations

import csv
import math
import re

import numpy as np

#: Spellings accepted for each time unit.
UNIT_NAMES = {"s": ("s", "sec", "second", "seconds"), "min": ("min", "mins", "minute", "minutes"),
              "h": ("h", "hr", "hour", "hours")}
#: The declared units.
TIME_UNITS = tuple(UNIT_NAMES)
_UNIT = {alias: unit for unit, aliases in UNIT_NAMES.items() for alias in aliases}
_POSITIONAL = re.compile(r"^x\d+(_.*)?$", re.IGNORECASE)
_RTOL = 1e-9


def unit_name(time_unit) -> str:
    """The canonical name of a time unit; no unit is assumed.

    Raises:
        ValueError: The unit is missing or unknown.
    """
    unit = _UNIT.get(str(time_unit).strip().lower()) if time_unit is not None else None
    if unit is None:
        raise ValueError(f"time_unit must be declared as one of {', '.join(TIME_UNITS)}, got {time_unit!r}; no unit is "
                         "assumed")
    return unit


def to_minutes(t, time_unit) -> float:
    """A time in minutes (seconds are divided by 60, so 240 s is exactly 4 min)."""
    unit = unit_name(time_unit)
    return float(t) / 60.0 if unit == "s" else float(t) * (60.0 if unit == "h" else 1.0)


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


def format_time(t) -> str:
    """A time as a header: an integer without a decimal point (``4``), else the shortest text that reads back as the
    same number (``0.5``), as PhosKinTime writes them."""
    t = float(t)
    return str(int(t)) if t.is_integer() else repr(t)


def check_header(path) -> None:
    """Refuse a CSV whose header names a column twice (pandas would rename a second ``4`` to ``4.1``: another time)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        cells = [c.strip() for c in next(csv.reader(fh), [])]
    twice = sorted({c for c in cells if cells.count(c) > 1})
    if twice:
        raise ValueError(f"{path}: column(s) {', '.join(map(repr, twice))} appear more than once in the header")


def time_columns(columns, ids=("GeneID", "Psite"), *, n=None, grid=None, time_unit="min", what="input", warn=True):
    """The labels of the time columns of a wide table (every column that is not an identifier), in time order.

    Args:
        columns: The table's column labels.
        ids: The identifier columns (not time columns).
        n (int | None): The number of time columns expected (default: ``len(grid)`` when a grid is given).
        grid: Optional time grid in minutes; the columns must be exactly these times (relative tolerance 1e-9).
        time_unit (str): Unit of the headers ("s", "min" or "h"); the tables TFOpt prepares are in minutes.
        what (str): The table's name in messages.
        warn (bool): Unused; kept for callers of the earlier signature.

    Returns:
        list: The labels, sorted by time (= file order).

    Raises:
        ValueError: Positional headers (x1, x2, ...), a header that is no time, a wrong number of columns, an unsorted
            or repeated time, times that are not the grid, an unknown unit, or no time columns.
    """
    cols = [c for c in columns if c not in ids]
    if not cols:
        raise ValueError(f"{what}: no time columns")
    if n is None and grid is not None:
        n = len(grid)
    positional = [str(c) for c in cols if _POSITIONAL.match(str(c).strip())]
    if positional:
        raise ValueError(f"{what}: time columns are named by position ({positional[0]}..{positional[-1]}). A time column "
                         "is named by its time (0, 0.5, 4). Convert the file once with: phoskintime convert-times "
                         f"{what}.csv --times <one time per column, e.g. 0,0.5,4> --out {what}_times.csv")
    times = [parse_time_header(c) for c in cols]
    bad = [str(c) for c, t in zip(cols, times) if t is None]
    if bad:
        raise ValueError(f"{what}: column(s) {', '.join(bad[:5])} are neither an identifier nor a time; a time column is "
                         "named by its time (0, 0.5, 4)")
    if n is not None and len(cols) != n:
        raise ValueError(f"{what} has {len(cols)} time columns; expected {n}")
    unit_name(time_unit)
    for a, b in zip(times, times[1:]):
        if b == a:
            raise ValueError(f"{what}: two columns of time {a:g}; each time has one column")
        if b < a:
            raise ValueError(f"{what}: time columns are not sorted by time ({a:g} before {b:g})")
    if grid is not None:
        mins = np.asarray([to_minutes(t, time_unit) for t in times])
        if not np.allclose(mins, np.asarray(grid, dtype=float), rtol=_RTOL, atol=1e-12):
            raise ValueError(f"{what}: the time columns {times} ({time_unit}) are not the configured time points "
                             f"{list(grid)} (min)")
    return cols


def grid_minutes(columns, ids=("GeneID", "Psite"), *, time_unit="min", what="input") -> list:
    """The times in minutes of a table's time columns: the file's own headers are the time grid."""
    return [to_minutes(parse_time_header(c), time_unit) for c in time_columns(columns, ids, time_unit=time_unit,
                                                                              what=what)]
