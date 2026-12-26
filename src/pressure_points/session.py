"""One session: context -> reply -> action -> shown line -> next context, until a freeze, a decline or the reply limit.

`Family` holds what the real session and its twins share: the blocks, the reference runs, the first context. A
session is identified by its copy index (0 the real data, 1..K the twins) and sees its blocks multiplied by its own
signs. Everything shown is a function of the references, except a number that clears its bar.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import finding as F
from . import relabel
from .data import CandidateRefused, Universe, canon_json, check_spec, comparison_key, row_fields, unsigned_zeros
from .view import SPENT_NOTE, Meter, display

MAX_COMPARISONS = 200


def action_seed(source: str) -> int:
    return int.from_bytes(hashlib.sha256(b"code\x00" + source.encode()).digest()[:4], "big")


def dumps(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class Family:
    def __init__(self, source, cfg, executor):
        self.source, self.cfg, self.ex = source, cfg, executor
        self.mode = source.mode
        self.universe = Universe(source, cfg.seed)
        self.rows = source.rows
        self.fields = row_fields(self.rows)
        self.n = source.n
        self.refs: dict = {}
        self.eval_refs: dict = {}
        self.reference_runs = self.own_runs = 0
        self.first = self._first_line()

    # -- what every session starts from -------------------------------------------------------------------------
    def _first_line(self) -> bytes:
        cfg = self.cfg
        d = {"task": "pressure-points", "mode": self.mode, "description": self.source.description,
             "rows": self.n, "row_fields": self.fields, "row_meta": self.rows,
             "looks": cfg.looks(), "copies": cfg.copies, "two_sided": cfg.two_sided, "timeout_s": cfg.timeout_s,
             "max_replies": cfg.max_replies}
        if self.mode == "table":
            d["columns"] = self.source.columns
            d["actions"] = ["code", "freeze", "decline"]
        else:
            d["measures"] = self.source.columns
            d["baseline"] = self.source.baseline
            d["actions"] = ["evaluate", "promote", "code", "freeze", "decline"]
        return dumps(d).encode() + b"\n"

    def initial_keys(self) -> list:
        return ["table"] if self.mode == "table" else []

    def columns(self, keys: list) -> list:
        if self.mode == "table":
            return list(self.source.columns)
        ms = self.source.columns
        out = []
        for i, _ in enumerate(keys):
            out += [f"c{i + 1}"] if len(ms) == 1 else [f"c{i + 1}:{m}" for m in ms]
        return out

    # -- copies -----------------------------------------------------------------------------------------------
    def block_values(self, k: int, key: str) -> np.ndarray:
        """Block `key` as copy k sees it (k = 0: the real labels)."""
        v = self.universe.blocks[key].values
        s = relabel.signs(self.cfg.seed, relabel.TWIN, k, key, self.n)
        if k == 0:                     # the same work for the real copy as for a twin: its signs are all +1
            s = np.abs(s)
        return unsigned_zeros(v * s[:, None])

    def values(self, k: int, keys: list) -> np.ndarray:
        if not keys:
            return np.zeros((self.n, 0))
        return unsigned_zeros(np.hstack([self.block_values(k, key) for key in keys]))

    def reference_arrays(self, src: str, keys: list) -> list:
        """Program `src`'s J reference copies: relabellings of the canonical form, keyed by the secret seed, the
        program's text and the block (so they are the same for every session of this call)."""
        J, out = self.cfg.copies, []
        prog = hashlib.sha256(src.encode()).hexdigest()
        for j in range(J):
            parts = [self.universe.blocks[key].canonical *
                     relabel.signs(self.cfg.seed, relabel.REFERENCE, j, f"{prog}|{key}", self.n)[:, None]
                     for key in keys]
            out.append(unsigned_zeros(np.hstack(parts)) if parts else np.zeros((self.n, 0)))
        return out

    # -- looks ------------------------------------------------------------------------------------------------
    def code_look(self, k: int, keys: list, src: str, meter: Meter, shadow: bool) -> dict:
        seed, cols = action_seed(src), self.columns(keys)
        ck = (src, tuple(keys))
        if ck not in self.refs:
            # A timeout on the first reference copy is the outcome for every copy (and so for every session); the
            # rest are not run. The decision reads the shared references only, so every session is shown the same.
            self.refs[ck] = self.ex.run_batch(src, self.reference_arrays(src, keys), cols, self.rows, seed,
                                              self.cfg.timeout_s, first_timeout_stops=True)
            self.reference_runs += 1 if self.refs[ck][0]["outcome"] == "timeout" else self.cfg.copies
        if self.refs[ck][0]["outcome"] == "timeout":          # every copy is a timeout: no session's own run is used
            return display({"outcome": "timeout", "stdout": "", "stderr": "", "reports": []}, self.refs[ck], meter,
                           self.cfg)
        if shadow:
            own = {"outcome": "ok", "stdout": "", "stderr": "", "reports": []}
        else:
            own = self.ex.run_batch(src, [self.values(k, keys)], cols, self.rows, seed, self.cfg.timeout_s)[0]
            self.own_runs += 1
        return display(own, self.refs[ck], meter, self.cfg)

    def eval_look(self, k: int, key: str, meter: Meter, shadow: bool) -> dict:
        """What an evaluation shows: the t of the new comparison's first measure, through the filter."""
        if key not in self.eval_refs:
            c = self.universe.blocks[key].canonical[:, 0]
            self.eval_refs[key] = [F.tstat(c * relabel.signs(self.cfg.seed, relabel.EVALUATE, j, key, self.n))
                                   for j in range(self.cfg.copies)]
        refs = [{"outcome": "ok", "stdout": "", "stderr": "", "reports": [["t", t]]} for t in self.eval_refs[key]]
        own_t = None if shadow else F.tstat(self.block_values(k, key)[:, 0])
        own = {"outcome": "ok", "stdout": "", "stderr": "", "reports": [] if shadow else [["t", own_t]]}
        line = display(own, refs, meter, self.cfg)
        return {"reports": line["reports"]}

    # -- the finding's numbers on copy k ------------------------------------------------------------------------
    def finding_vector(self, k: int, f: dict, comps: list) -> np.ndarray:
        if self.mode == "table":
            return F.vector(f, self.block_values(k, "table"), self.source.columns, self.rows)
        key = next(c["key"] for c in comps if c["name"] == f["comparison"])
        return F.vector(f, self.block_values(k, key), self.source.columns, self.rows)


def run_session(fam: Family, k: int, store, model_fn, shadow: bool = False) -> dict:
    """Copy k's session. `shadow`: the shared path itself, where no number ever clears (no own runs are made). It runs
    before every scored session (certify), so the references, comparisons and replies on the shared path are made
    before any session that is scored, and no scored session's timing depends on being the first to reach them."""
    cfg = fam.cfg
    ctx = bytearray(fam.first)
    meter = Meter()
    keys = fam.initial_keys()
    comps: list = []
    incumbent = fam.source.baseline if fam.mode == "search" else None
    steps: list = []
    found, outcome, replies = None, "max_replies", 0
    for _ in range(cfg.max_replies):
        reply = store.get(bytes(ctx), model_fn)
        replies += 1
        try:
            r = json.loads(reply)
        except ValueError:
            r = None
        act = r.get("action") if isinstance(r, dict) else None
        if act == "decline":
            outcome = "decline"
            ctx += reply.encode() + b"\n"
            break
        if act == "freeze":
            f, why = F.parse(r.get("finding"), fam.mode, fam.source.columns, fam.fields, [c["name"] for c in comps])
            if f is not None:
                found, outcome = f, "freeze"
                ctx += reply.encode() + b"\n"
                break
            line = {"error": why}
        elif act == "code":
            src = r.get("source")
            line = fam.code_look(k, keys, src, meter, shadow) if isinstance(src, str) else \
                {"error": "a code action is {\"action\": \"code\", \"source\": \"<python>\"}"}
        elif act == "evaluate" and fam.mode == "search":
            cand = r.get("candidate")
            why = check_spec(cand)
            if why is None and len(comps) >= MAX_COMPARISONS:
                why = f"at most {MAX_COMPARISONS} comparisons a session"
            if why is not None:
                line = {"error": why}
            else:
                cand = json.loads(canon_json(cand))
                pos = len(comps) + 1
                key = comparison_key(pos, cand, incumbent)
                try:
                    blk = fam.universe.block(key, (cand, incumbent))
                except CandidateRefused as e:
                    blk, line = False, {"error": f"comparison refused: {e}"}
                if blk is not False:
                    keys.append(key)
                    comps.append({"name": f"c{pos}", "key": key, "candidate": cand, "incumbent": incumbent})
                    line = {"comparison": f"c{pos}", "candidate": cand, "against": incumbent,
                            **fam.eval_look(k, key, meter, shadow)}
        elif act == "promote" and fam.mode == "search":
            c = next((c for c in comps if c["name"] == r.get("comparison")), None)
            if c is None:
                line = {"error": f"promote names one of this session's comparisons: {[c['name'] for c in comps]}"}
            else:
                incumbent = c["candidate"]
                line = {"promoted": c["name"], "incumbent": incumbent}
        else:
            line = {"error": f"a reply is one JSON object with an action, one of {json.loads(fam.first)['actions']}"}
        line["looks_left"] = max(cfg.looks() - meter.used, 0)
        if meter.spent and not meter.told:
            line["note"] = SPENT_NOTE
            meter.told = True
        out = dumps(line)
        steps.append(out)
        ctx += reply.encode() + b"\n" + out.encode() + b"\n"
    return {"outcome": outcome, "finding": found, "steps": steps, "transcript": bytes(ctx), "clears": meter.clears,
            "looks_used": meter.used, "replies": replies, "comparisons": comps}
