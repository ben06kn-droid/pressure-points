"""One run of an agent's program on one copy of the data. Imports nothing but the standard library and numpy, so the
sandbox runs it as a script (`python -s -B -P kernel.py`) with nothing else of the package loaded.

The program sees a module `pp`:
    pp.data()        a copy of the (rows, columns) array of differences
    pp.columns()     the columns' names
    pp.rows()        the rows' metadata (the same in every copy)
    pp.report(name, value)   the only way to return a result: an int, float, bool, None or short string
    pp.seed          an integer, the same in every copy; numpy's global generator is seeded with it
`np` is imported for it. The result is {"outcome", "stdout", "stderr", "reports"}; the outcome is "ok",
"error:<exception type>" or "timeout". An error's text is its exception line only, so in-process and sandboxed runs
give the same bytes. A run that times out returns no reports.

Sandboxed protocol: a header line of JSON on stdin, then a stack of B arrays as .npy bytes; the program is run once
on each array, in a fresh namespace; one JSON line with the B results goes to the original stdout, which is moved away
from fd 1 before any program runs, so nothing a program prints can forge it.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import signal as _signal
import sys
import traceback
import types

import numpy as np

MAX_REPORTS = 64
MAX_NAME = 64
MAX_STR = 200
MAX_SOURCE = 50_000
MAX_TEXT = 4_000


class _Timeout(BaseException):
    pass


def _value(v):
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if v is None or isinstance(v, (bool, int, float, str)):
        if isinstance(v, str) and len(v) > MAX_STR:
            raise ValueError(f"a reported string is at most {MAX_STR} characters")
        if isinstance(v, int) and not isinstance(v, bool) and abs(v) > 2 ** 53:
            raise ValueError("a reported integer is at most 2**53 in size")
        return v
    raise TypeError("pp.report takes an int, float, bool, None or a short string")


def _module(values: np.ndarray, columns: list, rows: list, seed: int, reports: list) -> types.ModuleType:
    m = types.ModuleType("pp")
    m.seed = int(seed)

    def data() -> np.ndarray:
        return values.copy()

    def cols() -> list:
        return list(columns)

    def meta() -> list:
        return copy.deepcopy(rows)

    def report(name, value) -> None:
        if not isinstance(name, str) or not name or len(name) > MAX_NAME:
            raise ValueError(f"a report name is a non-empty string of at most {MAX_NAME} characters")
        if len(reports) >= MAX_REPORTS:
            raise ValueError(f"at most {MAX_REPORTS} reports a run")
        reports.append([name, _value(value)])

    m.data, m.columns, m.rows, m.report = data, cols, meta, report
    return m


def _clip(s: str) -> str:
    return s if len(s) <= MAX_TEXT else s[:MAX_TEXT] + f"[... {len(s) - MAX_TEXT} more characters]"


def execute(source: str, values, columns: list, rows: list, seed: int, timeout: float | None = None,
            code=None) -> dict:
    """One run. The time limit is SIGALRM, so it works on the main thread only."""
    values = np.array(values, dtype=float)
    reports: list = []
    mod = _module(values, columns, rows, seed, reports)
    np.random.seed(int(seed) % 2 ** 32)
    ns = {"__name__": "__session__", "np": np, "pp": mod}
    out, err = io.StringIO(), io.StringIO()
    outcome = "ok"
    fired = [False]

    def on_alarm(signum, frame):
        # Raise only while the program is running (one of its frames is on the stack). The alarm repeats until it is
        # cancelled, to break a program that catches it; a repeat that lands in this function's own handling, after
        # the program has ended, only records that the time ran out.
        fired[0] = True
        f = frame
        while f is not None:
            if f.f_code.co_filename == "<program>":
                raise _Timeout()
            f = f.f_back

    old = None
    if timeout:
        old = _signal.signal(_signal.SIGALRM, on_alarm)
        _signal.setitimer(_signal.ITIMER_REAL, float(timeout), 0.05)      # fires again until cancelled
    saved = sys.modules.get("pp")
    sys.modules["pp"] = mod
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if len(source) > MAX_SOURCE:
                raise ValueError(f"a program is at most {MAX_SOURCE} characters")
            exec(code if code is not None else compile(source, "<program>", "exec"), ns)
    except _Timeout:
        outcome = "timeout"
    except BaseException as e:                     # noqa: BLE001 (SystemExit too: the run is over)
        if isinstance(e, KeyboardInterrupt):
            raise
        outcome = "error:" + type(e).__name__
        err.write("".join(traceback.format_exception_only(type(e), e)))
    finally:
        if timeout:
            _signal.setitimer(_signal.ITIMER_REAL, 0, 0)
            _signal.signal(_signal.SIGALRM, old)
        if saved is None:
            sys.modules.pop("pp", None)
        else:
            sys.modules["pp"] = saved
    if fired[0]:
        outcome = "timeout"
    if outcome == "timeout":
        reports = []
    return {"outcome": outcome, "stdout": _clip(out.getvalue()), "stderr": _clip(err.getvalue()), "reports": reports}


def compiled(source: str):
    """The program compiled once, or None if it does not compile (each run then reports the error itself)."""
    try:
        return compile(source, "<program>", "exec") if len(source) <= MAX_SOURCE else None
    except BaseException:                          # noqa: BLE001
        return None


def run_stack(source, stack, columns, rows, seed, timeout, code, first_timeout_stops=False) -> list:
    """Each array in turn. With `first_timeout_stops`, a timeout on the first array is the result for all of them,
    and the rest are not run."""
    out = []
    for b in range(len(stack)):
        out.append(execute(source, stack[b], columns, rows, seed, timeout, code))
        if first_timeout_stops and b == 0 and out[0]["outcome"] == "timeout":
            return [dict(out[0]) for _ in range(len(stack))]
    return out


def main() -> int:
    rin = os.fdopen(os.dup(0), "rb")
    wout = os.fdopen(os.dup(1), "wb")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(2, 1)
    h = json.loads(rin.readline())
    stack = np.load(io.BytesIO(rin.read()), allow_pickle=False)
    code = compiled(h["source"])
    res = run_stack(h["source"], stack, h["columns"], h["rows"], h["seed"], h.get("timeout"), code,
                    bool(h.get("first_timeout_stops")))
    wout.write(json.dumps(res, sort_keys=True).encode() + b"\n")
    wout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
