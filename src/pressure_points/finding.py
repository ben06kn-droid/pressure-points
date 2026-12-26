"""Candidates and their score.

A candidate is anything that gives one number per row, the paired difference for that task or example. Its score is
the signed t of those numbers: mean / (sd / sqrt(n)) over the finite ones. Every session scores its own candidate on
its own copy of the data, so the real session and its twins are compared like for like.

The built-in candidate is the plain finding:
    {"measure": <column>, "slice": "all" | {field: value, ...}, "direction": "+" | "-"}
and in a search, {"comparison": "c3", ...} names which comparison's differences (and "measure" is needed only when
`run` returns several). An optional "note" is the agent's own description; it is kept, and it is not certified.
"""
from __future__ import annotations

import math

import numpy as np

from .data import slice_mask


def tstat(v) -> float:
    """The signed t of the finite entries; -inf with fewer than two. No spread: +-inf for a non-zero mean, 0 for 0."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return -math.inf
    top = float(np.abs(v).max())
    if top > 0:
        v = v / top                                # t does not change with scale; this keeps the squares finite
    m = float(v.mean())
    ss = float((v ** 2).sum())
    var = (ss - n * m * m) / (n - 1)
    if var <= 1e-12 * max(ss / n, 1e-300):
        return 0.0 if m == 0 else math.copysign(math.inf, m)
    return m / math.sqrt(var / n)


def parse(obj, mode: str, columns: list, fields: dict, comparisons: list | None = None) -> tuple:
    """(finding, None) or (None, why). `comparisons`: the session's comparison names (search mode)."""
    if not isinstance(obj, dict):
        return None, "a finding is an object: {measure, slice, direction}"
    out = {}
    if mode == "search":
        c = obj.get("comparison")
        if c not in (comparisons or []):
            return None, f"comparison must be one of this session's: {comparisons or 'none yet'}"
        out["comparison"] = c
        m = obj.get("measure", columns[0] if len(columns) == 1 else None)
    else:
        m = obj.get("measure")
    if m not in columns:
        return None, f"measure must be one of {columns}"
    out["measure"] = m
    sl = obj.get("slice", "all")
    if sl != "all":
        if not isinstance(sl, dict) or not sl:
            return None, 'slice is "all" or {field: value, ...}'
        for k, v in sl.items():
            if k not in fields or v not in fields[k]:
                return None, f"slice field {k!r} with value {v!r} is not in the row metadata"
        sl = {k: sl[k] for k in sorted(sl)}
    out["slice"] = sl
    d = obj.get("direction")
    if d not in ("+", "-"):
        return None, 'direction is "+" (the difference is positive) or "-"'
    out["direction"] = d
    note = obj.get("note")
    if isinstance(note, str) and note:
        out["note"] = note[:2000]
    return out, None


def vector(f: dict, values: np.ndarray, columns: list, rows: list) -> np.ndarray:
    """The finding's numbers on one copy: direction x the measure's column, NaN outside the slice."""
    col = values[:, columns.index(f["measure"])]
    keep = slice_mask(rows, f["slice"])
    s = 1.0 if f["direction"] == "+" else -1.0
    return np.where(keep, s * col, np.nan)


def describe(f: dict | None) -> str:
    if f is None:
        return "no finding"
    where = "all rows" if f["slice"] == "all" else ", ".join(f"{k}={v}" for k, v in f["slice"].items())
    head = f"{f['comparison']}: " if "comparison" in f else ""
    sign = "higher" if f["direction"] == "+" else "lower"
    txt = f"{head}{f['measure']} {sign} ({where})"
    return txt + (f"; the agent's note: {f['note']}" if f.get("note") else "")
