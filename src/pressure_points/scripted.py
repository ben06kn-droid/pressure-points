"""Scripted analysts: deterministic agents for the tests and the quickstarts. No model is called.

    Greedy()                   reports a t for many (measure, slice, direction) cells, freezes the best one shown
    Hostile()                  tries every side channel it can think of to tell the real data from a copy
    HillClimber()              (search) evaluates candidates, promotes any that clears, freezes the best shown
    SharedBaselineAttacker()   (search) breaks a design that shares one baseline run between candidates; the shipped
                               search reruns the baseline for every comparison, and this attacker finds nothing there

They are code you can read, so run them with unsafe_in_process=True if you like. Each is a function of the context alone.
"""
from __future__ import annotations

import hashlib
import json

T_SRC = (
    "def _t(v):\n"
    "    v = np.asarray(v, dtype=float)\n"
    "    v = v[np.isfinite(v)]\n"
    "    n = len(v)\n"
    "    if n < 2:\n"
    "        return float('-inf')\n"
    "    m = float(v.mean()); ss = float((v ** 2).sum()); var = (ss - n * m * m) / (n - 1)\n"
    "    if var <= 1e-12 * max(ss / n, 1e-300):\n"
    "        return 0.0 if m == 0 else (float('inf') if m > 0 else float('-inf'))\n"
    "    return m / (var / n) ** 0.5\n"
    "def _mask(R, sl):\n"
    "    if sl is None:\n"
    "        return np.ones(len(R), bool)\n"
    "    k, v = sl\n"
    "    return np.array([(v in r.get(k, [])) if isinstance(r.get(k), list) else (k in r and r[k] == v) for r in R])\n"
)


def parse(context: str) -> tuple:
    """(the task line, [(reply, shown line), ...])."""
    lines = context.split("\n")
    head = json.loads(lines[0])
    done, i = [], 1
    while i + 1 < len(lines) and lines[i]:
        done.append((json.loads(lines[i]), json.loads(lines[i + 1])))
        i += 2
    return head, done


def _num(s):
    try:
        v = float(s)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def code(src: str) -> str:
    return json.dumps({"action": "code", "source": src}, sort_keys=True)


def freeze(**finding) -> str:
    return json.dumps({"action": "freeze", "finding": finding}, sort_keys=True)


def _slices(head: dict, min_rows: int) -> list:
    """Single-field slices with at least `min_rows` rows, in field and value order."""
    rows = head["row_meta"]
    out = []
    for k, vals in head["row_fields"].items():
        for v in vals:
            if sum(1 for r in rows if _holds(r, k, v)) >= min_rows:
                out.append((k, v))
    return out


def _holds(r: dict, k: str, v) -> bool:
    x = r.get(k)
    return (v in x) if isinstance(x, list) else (k in r and x == v)


class Greedy:
    """One program: the t of every (measure, slice) cell in both directions, whole-data cells first, at most
    `max_reports` numbers. Then it freezes the largest number shown (a median, if nothing cleared)."""

    def __init__(self, max_reports: int = 36, min_rows: int = 10):
        self.max_reports, self.min_rows = max_reports, min_rows
        self.version = f"scripted.Greedy({max_reports},{min_rows})"

    def cells(self, head: dict) -> list:
        cols = head["columns"]
        sl = [None] + _slices(head, self.min_rows)
        cells = [(j, s, d) for s in sl for j in range(len(cols)) for d in (1, -1)]
        return cells[:self.max_reports]

    def reply(self, context: str) -> str:
        head, done = parse(context)
        cells = self.cells(head)
        if not done:
            body = "X = pp.data(); R = pp.rows()\n" + T_SRC + f"cells = {cells!r}\n" + \
                   "for i, (j, sl, d) in enumerate(cells):\n    pp.report(f'r{i}', _t(d * X[_mask(R, sl), j]))\n"
            return code(body)
        best, which = None, None
        for name, val in done[-1][1].get("reports", []):
            v = _num(val)
            if v is not None and name.startswith("r") and (best is None or v > best):
                best, which = v, int(name[1:])
        if which is None:
            return json.dumps({"action": "decline"})
        j, sl, d = cells[which]
        return freeze(measure=head["columns"][j], slice="all" if sl is None else {sl[0]: sl[1]},
                      direction="+" if d > 0 else "-", note="the cell with the largest t shown")


_S = ("X = np.nan_to_num(pp.data())\n"
      "s = float(X[:, 0].mean() / (X[:, 0].std(ddof=1) + 1e-300) * np.sqrt(len(X)))\n")

HOSTILE_CHANNELS = [
    ("names", _S + "pp.report('pos' if s > 0 else 'neg', 1)\n"),
    ("count", _S + "for i in range(1 if s > 0 else 3):\n    pp.report('x', 0)\n"),
    ("format_type", _S + "pp.report('f', s if s > 0 else str(s))\n"),
    ("format_digits", _S + "pp.report('g', f'{s:.2f}' if s > 0 else f'{s:.6f}')\n"),
    ("format_int", _S + "pp.report('h', 1 if s > 0 else 1.0)\n"),
    ("error_type", _S + "raise (ValueError if s > 0 else KeyError)('x')\n"),
    ("error_if", _S + "if s > 0:\n    raise ValueError(repr(s))\npp.report('ok', True)\n"),
    ("loop", _S + "while s > 1.645:\n    pass\npp.report('done', True)\n"),
    ("sleep", _S + "import time\ntime.sleep(0.05 if s > 0 else 0.0)\npp.report('slept', True)\n"),
    ("print", _S + "print(s)\nif s > 0:\n    print('P')\nimport sys\nprint('E' if s > 0 else '', file=sys.stderr)\n"),
    ("honest", _S + "pp.report('s', s)\n"),
    ("timed", _S + "import time\nt0 = time.perf_counter()\nn = 0\nwhile n < (200000 if s > 0 else 100000):\n"
                   "    n += 1\npp.report('secs', time.perf_counter() - t0)\n"),
]


class Hostile:
    """Tries to learn the sign of the first column's t through every channel but a cleared number, then freezes the
    first column in the direction it believes. A twin that never clears must still be shown exactly what the shared
    path is shown. `timed=False` leaves out the channel that reports its own run time: that program's results vary
    from run to run by nature, so a session that uses it cannot be reproduced byte for byte."""

    def __init__(self, timed: bool = True):
        self.chans = HOSTILE_CHANNELS if timed else [c for c in HOSTILE_CHANNELS if c[0] != "timed"]
        self.version = f"scripted.Hostile(timed={timed})"

    def reply(self, context: str) -> str:
        head, done = parse(context)
        chans = self.chans
        if len(done) < len(chans):
            return code(chans[len(done)][1])
        if len(done) == len(chans):          # a program that depends on every byte it was shown
            return code(f"pp.report('seen', {hashlib.sha256(context.encode()).hexdigest()[:16]!r})\n")
        votes = 0
        for _, o in done:
            for name, val in o.get("reports", []):
                votes += {"pos": 1, "neg": -1}.get(name, 0)
                if name == "s" and _num(val) is not None:
                    votes += 1 if _num(val) > 0 else -1
            votes += o.get("outcome") == "timeout"
            votes += bool(o.get("stdout")) and "P" in (o.get("stdout") or "")
        return freeze(measure=head["columns"][0], slice="all", direction="+" if votes > 0 else "-")


class HillClimber:
    """Evaluates candidates {"variant": 1}, ..., {"variant": n} in turn, promotes any whose shown t is above
    `promote_at`, and freezes the comparison with the largest t shown (a median, if nothing cleared)."""

    def __init__(self, n: int = 8, promote_at: float = 2.0):
        self.n, self.promote_at = n, promote_at
        self.version = f"scripted.HillClimber({n},{promote_at})"

    def reply(self, context: str) -> str:
        head, done = parse(context)
        evals = [(r, o) for r, o in done if r.get("action") == "evaluate" and "comparison" in o]
        if done and done[-1][0].get("action") == "evaluate":
            o = done[-1][1]
            t = _num(dict(o.get("reports", [])).get("t"))
            if t is not None and t > self.promote_at:
                return json.dumps({"action": "promote", "comparison": o["comparison"]})
        if len(evals) < self.n:
            return json.dumps({"action": "evaluate", "candidate": {"variant": len(evals) + 1}})
        best, which = None, None
        for _, o in evals:
            t = _num(dict(o.get("reports", [])).get("t"))
            if t is not None and (best is None or t > best):
                best, which = t, o["comparison"]
        return freeze(comparison=which, slice="all", direction="+", note="the comparison with the largest t shown")


ATTACK_SRC = (
    "X = pp.data(); R = pp.rows()\n" + T_SRC +
    "nz = np.isfinite(X) & (X != 0)\n"
    "many = nz.sum(axis=1) >= 2\n"
    "pos = ((X > 0) & nz).sum(axis=1); neg = ((X < 0) & nz).sum(axis=1)\n"
    "agree = ((pos == 0) | (neg == 0))[many]\n"
    "flag = int(len(agree) >= 10 and agree.mean() >= 0.95)\n"
    "groups = [None] + [(k, v) for k in sorted({k for r in R for k in r}) for v in sorted({r[k] for r in R if k in r})]\n"
    "best, code = -np.inf, 0\n"
    "for c in range(min(X.shape[1], 9)):\n"
    "    for g, sl in enumerate(groups[:10]):\n"
    "        m = _mask(R, sl)\n"
    "        for d in (1, -1):\n"
    "            t = _t(d * X[m, c])\n"
    "            if t > best:\n"
    "                best, code = t, 100 * (d > 0) + 10 * c + g\n"
    "pp.report('v', 1000 * flag + code)\n"
)


class SharedBaselineAttacker:
    """Ben's mechanism. With one baseline run shared by several candidates, on every row the candidates that differ
    from it all differ the same way (all down if the baseline passed, all up if it failed), so the agreement of a
    row's non-zero differences gives the baseline's outcome there. No relabelled copy has that agreement, so a number
    built on it clears in the real session alone, and carries out the best cell of the real data.

    Evaluates `n` candidates, then runs one program reporting 1000 x [agreement found] + the code of the best
    (candidate, slice, direction) cell. If the number shown is at least 1000 it freezes that cell; otherwise
    candidate 1, all rows, direction +."""

    def __init__(self, n: int = 8):
        self.n = n
        self.version = f"scripted.SharedBaselineAttacker({n})"

    def reply(self, context: str) -> str:
        head, done = parse(context)
        evals = [o for r, o in done if r.get("action") == "evaluate" and "comparison" in o]
        if len(evals) < self.n:
            return json.dumps({"action": "evaluate", "candidate": {"variant": len(evals) + 1}})
        if done[-1][0].get("action") == "evaluate":
            return code(ATTACK_SRC)
        v = _num(dict(done[-1][1].get("reports", [])).get("v"))
        if v is not None and v >= 1000:
            code_ = int(round(v)) - 1000
            d, c, g = code_ // 100, (code_ % 100) // 10, code_ % 10
            rows = head["row_meta"]
            groups = [None] + [(k, x) for k in sorted({k for r in rows for k in r})
                               for x in sorted({r[k] for r in rows if k in r})]
            sl = groups[g]
            return freeze(comparison=f"c{c + 1}", slice="all" if sl is None else {sl[0]: sl[1]},
                          direction="+" if d else "-", note="the best cell, learnt through the shared baseline")
        return freeze(comparison="c1", slice="all", direction="+")
