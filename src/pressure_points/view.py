"""The view filter: what a session is shown of one look.

Every look is run on the session's own data and on J reference copies. The references are relabellings of the
canonical form, which is the same array for the real data and every relabelled copy of it, so the real session and
its twins get the same references. What is shown is a function of the references alone, except a number that clears
its bar (above all J reference values; with `two_sided`, also below all of them), and every such number is charged
against the session's budget whether it clears or not. So the real session and its twins are shown the same bytes
until one of them has a number that clears.

    fmt(x)                        a value as the bytes a session sees (4 significant digits)
    Meter                         looks used, clears
    display(own, refs, meter, cfg)   the shown line of one look
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

SIG = 4
SPENT_NOTE = "budget spent: numbers now show the copies' median"


class _Missing:
    def __repr__(self):
        return "missing"


MISSING = _Missing()


def fmt(x) -> str:
    """A number at SIG significant digits (equal values, equal bytes; no "-0"); anything else as canonical JSON."""
    if isinstance(x, (bool, np.bool_)):
        return json.dumps(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if x != x:
            return "nan"
        s = f"{x:.{SIG}g}"
        return "0" if float(s) == 0 else s
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)


def is_num(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) and x == x


def mode(items: list):
    """The most common item (by canonical JSON); ties broken by sort order."""
    keys = [json.dumps(x, sort_keys=True, default=str) for x in items]
    best = max(sorted(set(keys)), key=keys.count)
    return json.loads(best)


@dataclass
class Meter:
    used: int = 0              # directional numbers charged
    clears: int = 0
    spent: bool = False
    told: bool = False


def directional(own, vals: list, meter: Meter, cfg) -> str:
    """One number that differs across the references: the session's own value if it clears and the budget allows,
    else the references' median. The charge depends on the references and the meter only."""
    a = np.asarray(vals, dtype=float)
    med = fmt(float(np.median(a)))
    if meter.spent or meter.used >= cfg.looks():
        meter.spent = True
        return med
    meter.used += 1
    hi = float(a.max())
    lo = float(a.min()) if cfg.two_sided else -np.inf
    if is_num(own) and (own > hi or own < lo):
        meter.clears += 1
        return fmt(own)
    return med


def display(own: dict, refs: list, meter: Meter, cfg) -> dict:
    """The shown line of one code look. `own` and each of `refs` are kernel results: {"outcome", "stdout",
    "stderr", "reports": [[name, value], ...]}. Outcome, printed text and report names come from the references
    alone; printed text is shown only when every reference printed the same."""
    line = {"outcome": mode([r["outcome"] for r in refs])}
    for k in ("stdout", "stderr"):
        texts = [r[k] for r in refs]
        line[k] = texts[0] if all(t == texts[0] for t in texts) else None
    names = mode([[n for n, _ in r["reports"]] for r in refs])
    shown = []
    for i, name in enumerate(names):
        def at(r):
            rr = r["reports"]
            return rr[i][1] if i < len(rr) and rr[i][0] == name else MISSING
        vals = [at(r) for r in refs]
        fv = ["missing" if v is MISSING else fmt(v) for v in vals]
        if all(f == fv[0] for f in fv):
            shown.append([name, fv[0]])
        elif all(is_num(v) for v in vals):
            shown.append([name, directional(at(own), vals, meter, cfg)])
        else:
            shown.append([name, mode(fv)])
    line["reports"] = shown
    return line
