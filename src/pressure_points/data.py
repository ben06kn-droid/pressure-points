"""What a certificate is about: a fixed paired table (`Table`), or a search that runs systems as it goes (`Search`).

Both are held as blocks: arrays of per-row differences whose columns flip together under a relabelling. A `Table`
is one block. A `Search` adds one block per comparison, and each comparison is a fresh pair of runs on every example:
the candidate, and the current incumbent run again. There is no way to give one baseline run to several candidates,
because sharing a run breaks the null copies (README, "Why every comparison reruns the baseline").
"""
from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import relabel

MAX_SPEC_CHARS = 4000          # a candidate as the agent writes it
ONE_SIGN_MIN = 10              # non-zero values a column needs before one sign for all of them is worth a warning


def one_sign_columns(values, columns) -> list:
    """(column, text) for each column whose non-zero values (at least ONE_SIGN_MIN of them) all have one sign. A
    difference B - A of two versions that are the same system takes either sign, so such a column may not be a
    difference at all (an absolute value, a count, a score of B alone). A real change can do it too: a warning only."""
    out = []
    v = np.asarray(values, dtype=float)
    for j, c in enumerate(columns):
        x = v[:, j]
        x = x[np.isfinite(x) & (x != 0)]
        if len(x) >= ONE_SIGN_MIN and (np.all(x > 0) or np.all(x < 0)):
            sign = "positive" if x[0] > 0 else "negative"
            out.append((c, f"every non-zero value of column {c!r} is {sign} ({len(x)} of them). The test needs "
                           f"each value to be a difference B minus A, which would take either sign if nothing "
                           f"changed; a column that is not a difference (an absolute difference, a count, one "
                           f"version's score) makes the test report a change when there is none. A real, large "
                           f"change can also do this: check the column"))
    return out


def unsigned_zeros(a) -> np.ndarray:
    """The array as floats, every zero's sign bit cleared and every NaN the one canonical NaN. A sign flip turns
    +0.0 into -0.0 and can set a NaN's sign bit, which would otherwise tell a copy from the real data byte for byte."""
    a = np.asarray(a, dtype=float)
    if np.isinf(a).any():
        raise ValueError("entries must be finite or NaN")
    return np.where(np.isnan(a), np.nan, a) + 0.0


def canonical(a) -> np.ndarray:
    """Each row oriented so that its first non-zero finite entry is positive. Every relabelling of the block gives
    the same array, byte for byte. A row of zeros and NaNs is left as it is."""
    a = unsigned_zeros(a)
    if a.size == 0:
        return a
    ok = np.isfinite(a) & (a != 0)
    first = np.argmax(ok, axis=1)
    lead = np.where(ok.any(axis=1), np.sign(a[np.arange(a.shape[0]), first]), 1.0)
    return unsigned_zeros(a * lead[:, None])


def canon_json(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _check_rows(rows, n: int) -> list:
    if rows is None:
        return [{} for _ in range(n)]
    rows = list(rows)
    if len(rows) != n:
        raise ValueError(f"rows has {len(rows)} entries for {n} rows")
    out = []
    for r in rows:
        if not isinstance(r, dict):
            raise TypeError("each row's metadata is a dict of field -> value")
        for k, v in r.items():
            vals = v if isinstance(v, (list, tuple)) else [v]
            if not isinstance(k, str) or not all(isinstance(x, (str, int, bool)) or x is None for x in vals):
                raise TypeError("row metadata: string fields; values str, int, bool, None, or a list of them")
        out.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()})
    canon_json(out)
    return out


def row_fields(rows: list) -> dict:
    """field -> sorted distinct values (list members counted one by one)."""
    f: dict = {}
    for r in rows:
        for k, v in r.items():
            for x in (v if isinstance(v, list) else [v]):
                f.setdefault(k, set()).add(canon_json(x))
    return {k: [json.loads(x) for x in sorted(v)] for k, v in sorted(f.items())}


def slice_mask(rows: list, sl) -> np.ndarray:
    """`sl` is "all" or {field: value, ...}: rows where every field equals the value (or, for a list, holds it)."""
    if sl == "all":
        return np.ones(len(rows), bool)
    m = np.ones(len(rows), bool)
    for k, v in sl.items():
        m &= np.array([(v in r.get(k)) if isinstance(r.get(k), list) else (r.get(k) == v and k in r) for r in rows])
    return m


@dataclass
class Block:
    key: str
    values: np.ndarray            # (n, p) differences, real labels
    canonical: np.ndarray
    detail: dict = field(default_factory=dict)


class OutcomeError(TypeError):
    """`run` returned something that is not an outcome: a bug in `run`, raised to the caller."""


class Table:
    """A paired comparison already run: `values[i, j]` is measure j's difference (B minus A) on row i.

    columns      the measures' names.
    rows         per-row metadata, e.g. {"domain": "Coding", "difficulty": "H"}: fixed before the comparison and not
                 a function of its outcomes. The agent can name slices of it in a finding.
    description  one or two sentences for the agent: what was compared.

    The null copies swap A and B per row, so each row must have been run in the same way under both versions (the
    same number of runs, in comparable conditions)."""

    mode = "table"

    def __init__(self, values, columns, rows=None, description: str = ""):
        v = unsigned_zeros(values)
        if v.ndim != 2:
            raise ValueError("values must be a 2-D array: rows x measures")
        columns = [str(c) for c in columns]
        if len(columns) != v.shape[1] or len(set(columns)) != len(columns):
            raise ValueError("columns must name every measure once")
        self.values, self.columns, self.description = v, columns, str(description)
        self.rows = _check_rows(rows, v.shape[0])
        self.n = v.shape[0]
        for _, text in self.sign_warnings():
            import warnings
            warnings.warn(text, UserWarning, stacklevel=2)

    def sign_warnings(self) -> list:
        return one_sign_columns(self.values, self.columns)

    def describe(self) -> dict:
        return {"mode": "table", "rows": self.n, "columns": self.columns, "description": self.description}


class Search:
    """A search over systems, run as it goes. `run(system, example)` returns one outcome: a number, or a dict of
    numbers (then name them in `measures`). It must make a fresh, random run each time it is called: no cache, no
    fixed seed (deterministic evaluation is not supported in this version). If a candidate is code, `run` must
    execute it in a separate, sandboxed process, never in this one: code in this process can read the secret seed
    (docs/security.md, "Your evaluator runs the agent's candidates").

    examples     what `run` is called on, one per row.
    baseline     the starting system (JSON). Candidates are JSON the agent writes; `run` must accept them or raise.
    rows         per-example metadata, as for `Table`.
    workers      threads used to make the runs of one comparison (1: one at a time).

    Every comparison runs the candidate and the current incumbent once on every example, in an order set per example
    by a seeded coin, and forms candidate minus incumbent."""

    mode = "search"

    def __init__(self, run, examples, baseline, rows=None, measures=None, description: str = "", workers: int = 1):
        if not callable(run):
            raise TypeError("run must be callable as run(system, example)")
        self.run_fn, self.examples = run, list(examples)
        self.n = len(self.examples)
        if self.n < 2:
            raise ValueError("a search needs at least two examples")
        canon_json(baseline)
        self.baseline = json.loads(canon_json(baseline))
        self.measures = [str(m) for m in measures] if measures else None
        self.rows = _check_rows(rows, self.n)
        self.description, self.workers = str(description), max(1, int(workers))

    @property
    def columns(self) -> list:
        return self.measures or ["outcome"]

    def describe(self) -> dict:
        return {"mode": "search", "rows": self.n, "measures": self.columns, "baseline": self.baseline,
                "description": self.description}

    def outcome(self, raw) -> np.ndarray:
        if self.measures is None:
            if isinstance(raw, dict):
                raise OutcomeError("run returned a dict; name its keys in Search(measures=...)")
            vals = [raw]
        else:
            if not isinstance(raw, dict) or set(raw) != set(self.measures):
                raise OutcomeError(f"run must return a dict with exactly the keys {self.measures}")
            vals = [raw[m] for m in self.measures]
        out = []
        for x in vals:
            if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) and x is not None:
                raise OutcomeError("an outcome is a number (or None for a failed run)")
            x = math.nan if x is None else float(x)
            if math.isinf(x):
                raise OutcomeError("an outcome must be finite (or None)")
            out.append(x)
        return np.array(out)


class CandidateRefused(Exception):
    """`run` raised on a candidate: the comparison is refused (the same way for every session that asks)."""


class Universe:
    """The blocks every session draws on, made once each. For a `Search`, a block is made the first time any session
    asks for its key (position in the session, candidate, incumbent), by running the pair on every example. If `run`
    raises, the comparison is refused, and refused again for any session that asks for the same key. (A failed run
    should return None, which becomes a missing value; an exception means the candidate cannot be run.)"""

    def __init__(self, source, seed: int):
        self.source, self.seed = source, int(seed)
        self.blocks: dict = {}
        self.refused: dict = {}
        self.runs = 0
        self._lock = threading.Lock()
        if source.mode == "table":
            self.blocks["table"] = Block("table", source.values, canonical(source.values))

    def block(self, key: str, request=None, allow_new: bool = True) -> Block | None:
        if key in self.blocks:
            return self.blocks[key]
        if key in self.refused:
            raise CandidateRefused(self.refused[key])
        if not allow_new or request is None:
            return None
        try:
            return self._make(key, request)
        except (KeyboardInterrupt, SystemExit, OutcomeError):
            raise
        except Exception as e:                     # noqa: BLE001 (the user's run, on the agent's candidate)
            self.refused[key] = f"run raised {type(e).__name__}: {str(e)[:300]}"
            raise CandidateRefused(self.refused[key]) from None

    def _run(self, system, example):
        with self._lock:
            self.runs += 1
        return self.source.run_fn(system, example)

    def _make(self, key: str, request) -> Block:
        cand, inc = request
        s = self.source
        first = relabel.signs(self.seed, relabel.ORDER, 0, key, s.n) > 0     # True: the candidate runs first

        def pair(i):
            ex = s.examples[i]
            if first[i]:
                a = s.outcome(self._run(cand, ex))
                b = s.outcome(self._run(inc, ex))
            else:
                b = s.outcome(self._run(inc, ex))
                a = s.outcome(self._run(cand, ex))
            return a, b

        if s.workers > 1:
            with ThreadPoolExecutor(s.workers) as pool:
                res = list(pool.map(pair, range(s.n)))
        else:
            res = [pair(i) for i in range(s.n)]
        A = np.array([a for a, _ in res])
        B = np.array([b for _, b in res])
        d = unsigned_zeros(A - B)
        blk = Block(key, d, canonical(d), {"candidate": cand, "incumbent": inc, "candidate_outcomes": A,
                                           "incumbent_outcomes": B, "candidate_first": first})
        self.blocks[key] = blk
        return blk


def comparison_key(position: int, candidate, incumbent) -> str:
    return canon_json([int(position), candidate, incumbent])


def check_spec(x) -> str | None:
    """None if `x` can be a candidate system, else why not."""
    if x is None:
        return "a candidate is a JSON value (not null)"
    try:
        s = canon_json(x)
    except (TypeError, ValueError):
        return "a candidate must be JSON"
    if len(s) > MAX_SPEC_CHARS:
        return f"a candidate is at most {MAX_SPEC_CHARS} characters of JSON"
    return None
