"""The certificate: the real session and K twins through one reply store, each scored on its own copy.

    result = certify(table_or_search, agent, twins=19, copies=199, budget_bits=0.25)
    result.change_detected     p <= alpha and the real finding's score is above zero: did anything change?
    result.p                   the rank of the real session's score among its twins' (ties count against it)
    result.finding             the agent's finding: a description, not certified
    result.calls               agent calls made; result.full_rerun_calls, what K + 1 separate sessions would make

What is tested: the null hypothesis that the two versions (in a search: every system the agent could propose and the
baseline) are the same system, row by row. A detection says that something differs. It does not say which finding:
a real change elsewhere can let an agent find the labels in unlabelled data (docs/theory.md, section 4).
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings as _warnings
from dataclasses import dataclass, field

import numpy as np

from . import finding as F
from . import relabel
from .agent import model_fn as _model_fn
from .agent import version_of
from .config import Config, check_settings
from .data import canon_json
from .sandbox import InProcess, Sandboxed
from .session import Family, run_session
from .store import ReplayDiverged, ReplyLog, ReplyStore  # noqa: F401 (ReplayDiverged is exported)

STORE_VERSION = "pressure-points/1"


@dataclass
class Result:
    change_detected: bool
    p: float
    score: float | None
    twin_scores: list
    finding: dict | None
    calls: int
    full_rerun_calls: int
    runs: int | None
    full_rerun_runs: int | None
    record: dict = field(repr=False)

    @property
    def description(self) -> str:
        return F.describe(self.finding)

    def summary(self) -> str:
        k = len(self.twin_scores)
        lines = [f"WARNING: {w['text']}." for w in self.record.get("warnings", [])]
        lines += [f"change detected: {'yes' if self.change_detected else 'no'} "
                 f"(p = {self.p:.3g}, {k} twins; the smallest possible p is {1 / (k + 1):.3g})",
                 f"the agent's finding (a description, not certified): {self.description}"]
        pct = 100 * self.calls / self.full_rerun_calls if self.full_rerun_calls else 0.0
        logged = self.record.get("calls_from_log") or 0
        lines.append(f"agent calls: {self.calls} of {self.full_rerun_calls} that {k + 1} separate sessions "
                     f"would make ({pct:.1f}%)" + (f"; {logged} more replayed from the log" if logged else ""))
        if self.runs is not None:
            if self.full_rerun_runs:
                lines.append(f"runs of your systems: {self.runs} of {self.full_rerun_runs} that {k + 1} separate "
                             f"searches would make ({100 * self.runs / self.full_rerun_runs:.1f}%)")
            else:
                lines.append(f"runs of your systems: {self.runs} (no comparison was completed)")
        cfg = self.record["config"]
        if 1 / (k + 1) > cfg["alpha"]:
            lines.append(f"SETTINGS: with {k} twins the smallest possible p is {1 / (k + 1):.3g}, above "
                         f"alpha = {cfg['alpha']:.3g}, so no change can ever be detected")
        if self.record.get("seed_from") == "given" or self.record.get("seed_origin") == "given":
            lines.append("SETTINGS: the seed was passed in, so the result holds only if the agent could not know it "
                         "(leave seed out for a fresh secret one)")
        if self.record["looks"] == 0:
            lines.append(f"SETTINGS: at {cfg['copies']} copies the budget allows no looks, so every number that "
                         f"differs across the copies shows the copies' median")
        a = self.record["audit"]
        real = self.record["sessions"][0]
        lines.append(f"twins on the shared path: {a['twins_on_shared_path']} of {k}; "
                     f"the real session {'left it' if not real['on_shared_path'] else 'stayed on it'}; "
                     f"silent divergences: {a['silent_divergence']}")
        warn = []
        if real["invalid_replies"]:
            n = real["invalid_replies"]
            warn.append(f"{n} of the agent's replies {'was' if n == 1 else 'were'} not a valid action")
        if real.get("refused_comparisons"):
            n = real["refused_comparisons"]
            warn.append(f"{n} of its evaluations {'was' if n == 1 else 'were'} refused because your run raised")
        if real["failed_programs"]:
            n = real["failed_programs"]
            warn.append(f"{n} of its programs failed (an error or a timeout)")
        if self.finding is not None and self.score is not None and self.score == float("-inf"):
            warn.append("its finding has no usable values on that slice, so it scores -inf")
        if real["outcome"] == "max_replies":
            warn.append(f"the session used all {self.record['config']['max_replies']} replies without a finding")
        if warn:
            void = self.record["finding"] is None or self.score == float("-inf")
            tail = (" It ended without a usable finding, so this result says nothing about whether A and B differ."
                    if void else " It still froze a finding, and the result stands.")
            lines.append("WARNING, the real session: " + "; ".join(warn) + "." + tail +
                         " See result.record['real_transcript'].")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(self.record, sort_keys=True, indent=1, ensure_ascii=False)


def _refusal(d: dict) -> bool:
    """A shown line saying the evaluator's `run` raised: the comparison is refused, which is not the agent's fault."""
    return str(d.get("error", "")).startswith("comparison refused")


def _count(s: dict, pred) -> int:
    """Shown lines of a session that satisfy pred (an invalid reply has an "error" key; a failed program a shown
    outcome other than "ok")."""
    n = 0
    for line in s["steps"]:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        n += bool(isinstance(d, dict) and pred(d))
    return n


def _num(x):
    if x is None:
        return None
    if isinstance(x, float) and math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def _left_at(s: dict, shadow: dict) -> int | None:
    """The step (1-based) whose shown line first differs from the shared path's; None if on it."""
    if s["transcript"] == shadow["transcript"]:
        return None
    a, b = s["steps"], shadow["steps"]
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i + 1
    return min(len(a), len(b)) + 1


class _Counting:
    def __init__(self, fn):
        self.fn, self.n = fn, 0

    def __call__(self, ctx: bytes) -> str:
        self.n += 1
        return self.fn(ctx)


def _question(source, version: str, settings: dict) -> dict:
    """What a call asks, as a log records it: the settings, the agent's version, and a hash of everything the agent is
    shown about the data (for a table, its values too)."""
    sha = lambda b: hashlib.sha256(b).hexdigest()
    d = source.describe()
    data = {part: sha(canon_json(v).encode()) for part, v in d.items() if part != "rows"}
    data["rows"] = sha(canon_json(source.rows).encode())
    if source.mode == "table":
        data["values"] = sha(source.values.tobytes())
    return {"settings": settings, "agent_version": version, "data": data}


def _question_differences(old: dict, new: dict) -> list:
    out = [f"{k} {old['settings'].get(k)!r} in the log, {v!r} now" for k, v in new["settings"].items()
           if old.get("settings", {}).get(k) != v]
    if old.get("agent_version") != new["agent_version"]:
        out.append(f"agent version {old.get('agent_version')!r} in the log, {new['agent_version']!r} now")
    old_data = old.get("data") or {}
    changed = [part for part in sorted(set(old_data) | set(new["data"])) if old_data.get(part) != new["data"].get(part)]
    if changed:
        out.append(f"the data differ: {', '.join(changed)}")
    return out


REPEAT_P = 0.01      # warn when repeats are this unlikely by chance (its calibration: docs/protocol.md)


def _poisson_sf(d: int, lam: float) -> float:
    """P(X >= d) for X ~ Poisson(lam), with no scipy."""
    if d <= 0:
        return 1.0
    if lam <= 0:
        return 0.0
    if d <= lam:
        return max(0.0, 1.0 - sum(math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1)) for k in range(d)))
    k, logt, total = d, -lam + d * math.log(lam) - math.lgamma(d + 1), 0.0
    while True:
        t = math.exp(logt)
        total += t
        if t <= total * 1e-17 or k > d + 100000:
            return min(1.0, total)
        k += 1
        logt += math.log(lam) - math.log(k)


def _evaluator_repeats(universe) -> dict | None:
    """Repeated outcome vectors beyond what chance gives. Every run is fresh and random, so two runs can share a whole
    outcome vector only by chance; a cache, a fixed seed or a deterministic evaluator (one system under two names
    gives the same vector in two comparisons) repeats more often than that, which breaks the test (docs/theory.md,
    section 6). Every run is compared with every other: the same system in two comparisons, two different systems,
    and a candidate with its incumbent.

    The chance level: at each example, the share of pairs of runs (all runs, constant ones included) whose outcomes
    agree there, q_i; two independent runs then agree on every example with probability about Q = prod q_i, and R
    non-constant runs give about E = R(R - 1)/2 * Q pairs that agree by chance. The observed repeats are D = R minus
    the number of distinct non-constant vectors, never more than the pairs that agree, so comparing D with E errs
    toward silence. The check returns the repeats when P(Poisson(E) >= D) < REPEAT_P, else None."""
    runs = []
    for blk in universe.blocks.values():
        for role in ("candidate", "incumbent"):
            if f"{role}_outcomes" not in blk.detail or role not in blk.detail:
                continue                           # a table's block, or one made some other way (a test's)
            v = np.asarray(blk.detail[f"{role}_outcomes"], dtype=float)
            v = np.where(np.isnan(v), np.nan, v) + 0.0     # one NaN pattern and no -0.0, so equal values match
            runs.append((canon_json(blk.detail[role]), v))
    if len(runs) < 2:
        return None
    n_all = len(runs)
    log_q = 0.0
    for i in range(len(runs[0][1])):
        counts: dict = {}
        for _, v in runs:
            key = v[i].tobytes()
            counts[key] = counts.get(key, 0) + 1
        agree = sum(c * (c - 1) for c in counts.values())
        if agree == 0:
            log_q = -math.inf
            break
        log_q += math.log(agree / (n_all * (n_all - 1)))
    first: dict = {}
    pairs: list = []
    repeats = 0
    n_nc = 0
    for system, v in runs:
        fin = v[np.isfinite(v)]
        if len(np.unique(fin)) < 2:
            continue                               # a constant vector repeats by nature
        n_nc += 1
        key = (v.shape, v.tobytes())
        if key not in first:
            first[key] = system
            continue
        repeats += 1
        if [first[key], system] not in pairs:
            pairs.append([first[key], system])
    if not repeats:
        return None
    expected = n_nc * (n_nc - 1) / 2 * math.exp(log_q)
    p = _poisson_sf(repeats, expected)
    if p >= REPEAT_P:
        return None
    return {"systems": pairs, "repeats": repeats, "expected_by_chance": expected, "p": p}


def _session_paths(sess) -> str:
    """One hash of every session's transcript, in session order: a replay must reproduce it exactly."""
    h = hashlib.sha256()
    for s in sess:
        h.update(hashlib.sha256(bytes(s["transcript"])).digest())
    return h.hexdigest()


def _check_log_path(log) -> None:
    """Refuse a log the agent's programs could read: it holds the secret seed."""
    from pathlib import Path
    import sys
    from .sandbox import SYSTEM_READ_LINUX, code_read, python_roots
    p = Path(log).expanduser().resolve()
    system = SYSTEM_READ_LINUX if sys.platform.startswith("linux") else ()   # bubblewrap binds these read-only
    for root in (*python_roots(), *code_read(), *system):
        if p == Path(root) or Path(root) in p.parents:
            raise ValueError(f"the log {p} is inside {root}, which the sandbox lets the agent's programs read, and "
                             "the log holds the secret seed. Put it somewhere else.")


def certify(source, agent, *, twins: int = 19, copies: int = 199, budget_bits: float = 0.25, alpha: float = 0.05,
            two_sided: bool = False, timeout_s: float = 60.0, max_replies: int = 40, seed: int | None = None,
            unsafe_in_process: bool = False, sandbox_user: str | None = None, log=None) -> Result:
    """Run the real session and `twins` relabelled twins of it, and test whether anything changed.

    source    a `Table` (a comparison already run) or a `Search` (systems run as the agent asks).
    agent     an object with reply(context) -> str, or such a function (see `pressure_points.Agent`).
    unsafe_in_process
              run the agent's programs in this process, with no sandbox: only for code you wrote yourself, such as
              the scripted analysts. In process a program can also read the secret seed from memory, and so beat
              the twins. By default they run in the operating system's sandbox, and certify refuses
              (SandboxUnavailable) where there is none.
    sandbox_user
              also run each program as this user account (through `sudo -n -u`), a second layer.
    log       a file of replies for one question: every reply is appended before it is used, and stored replies are
              served from it. Its first line is the call's secret seed and its question (the settings, the agent's
              version and a hash of the data). A table rerun with the same log and the same question replays the
              same coins and replies and makes no agent calls; it gives the same record (except `calls`,
              `calls_from_log` and `seed_from`) when every program gives the same shown line again, and otherwise
              stops with ReplayDiverged without asking the agent anything (docs/protocol.md, "Replay"): the log's
              last line holds a hash of every session's transcript, and a replay must reproduce it. A log whose
              call stopped early, or that was cut back, has no last line and is not replayed, for the same reason. A rerun whose settings, agent version or
              data differ is refused: it would be a new test with the same coins. A search is never replayed (its
              comparisons are run fresh, so a rerun is a new test), so a search's log that holds a seed is refused.
              Keep the log where the agent cannot read it; certify refuses a log inside a directory the sandbox lets
              programs read.
    seed      None (the default): a fresh secret 128-bit seed from the operating system for each call (or the
              log's, if it has one). The level holds only if the agent cannot know the seed, so pass one only for
              tests and demos with an agent that cannot see it.

    WARNING: the agent's programs are executed on your machine, for the real session and for up to `copies`
    reference copies each look. Run it in a sandbox, on a machine or account with nothing you would not hand to the
    model. Read the README's section on the sandbox before you point a model at it."""
    executor = InProcess() if unsafe_in_process else Sandboxed(user=sandbox_user)
    version = version_of(agent)
    if log is not None and not isinstance(getattr(agent, "version", None), str) and (
            "<lambda>" in version or "<locals>" in version):
        raise ValueError(f"this agent's automatic version, {version!r}, is shared by every lambda or every function "
                         "made inside another function, so two such agents would replay each other's replies from "
                         "the log. Set agent.version = '...' to a name of your own before passing log=.")
    check_settings(twins, copies, alpha, budget_bits)                          # before the log is touched
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0):
        raise ValueError("seed must be None (a fresh secret seed) or a non-negative integer")
    question = _question(source, version, {"twins": twins, "copies": copies, "budget_bits": budget_bits,
                                           "alpha": alpha, "two_sided": two_sided, "timeout_s": timeout_s,
                                           "max_replies": max_replies})
    rlog = None
    if log is not None:
        _check_log_path(log)
        rlog = ReplyLog(log)
        if (rlog.seed is None or rlog.question is None) and rlog.replies:
            rlog.close()
            raise ValueError(f"the log {log} holds replies but no seed or no question (it was written by an earlier "
                             "version); start a new log")
        if rlog.seed is not None and rlog.question is not None:
            diff = _question_differences(rlog.question, question)
            if diff:
                rlog.close()
                raise ValueError(f"the log {log} was written for a different question ({'; '.join(diff)}). A log "
                                 "replays one call; a rerun with other settings, another agent or other data is a "
                                 "new test, and reusing the log's coins for it is not allowed. Use a new log.")
        if source.mode == "search" and rlog.seed is not None:
            rlog.close()
            raise ValueError(f"the log {log} already holds a search's seed. A search is never replayed: its "
                             "comparisons are run fresh, so a rerun would be a new test with the same coins. Use a "
                             "new log for a new test.")
        if source.mode != "search" and rlog.seed is not None and not rlog.done:
            rlog.close()
            raise ReplayDiverged(f"the log {log} has no last line: the call that wrote it stopped before it finished "
                                 "(an error, an interruption), or the log was cut back. It cannot be replayed or "
                                 "finished: finishing it, or replaying it along another path, would be a new test on "
                                 "the same coins. No agent call was made. Use a new log.")
        if rlog.seed is not None and seed is not None and int(seed) != rlog.seed:
            rlog.close()
            raise ValueError(f"seed={seed} differs from the seed stored in the log {log}; a log replays one call's "
                             "coins. Leave seed out to replay it, or use a new log for a new test.")
    seed_from = "log" if rlog is not None and rlog.seed is not None else "secret" if seed is None else "given"
    if seed_from == "log":
        seed = rlog.seed
    elif seed is None:
        seed = relabel.new_seed()
    seed_origin = (rlog.origin or "unknown") if seed_from == "log" else seed_from
    if rlog is not None and rlog.seed is None:
        rlog.write_seed(seed, question, seed_origin)
    cfg = Config(twins=twins, copies=copies, budget_bits=budget_bits, alpha=alpha, two_sided=two_sided,
                 timeout_s=timeout_s, max_replies=max_replies, seed=int(seed))
    store = ReplyStore(f"{STORE_VERSION}|{version}", rlog)
    store.replay = seed_from == "log"              # a rerun from a log asks the agent nothing
    fn = _Counting(_model_fn(agent))
    fam = Family(source, cfg, executor)
    order = relabel.session_order(cfg.seed, cfg.twins + 1)
    sess: list = [None] * (cfg.twins + 1)
    try:
        # The shared path first, then the real session and its twins in a secret random order: what changes while
        # the call runs (caches, the agent's or the evaluator's own state, a call cap) cannot single out the real
        # session, because its place in the order is uniform and unknown, provided it carries nothing about the real
        # labels (docs/theory.md, section 2).
        shadow = run_session(fam, 0, store, fn, shadow=True)
        for k in order:
            sess[k] = run_session(fam, k, store, fn)
        paths = _session_paths(sess)
        if store.replay and paths != store.log.sessions:
            raise ReplayDiverged("the replay diverged: every reply came from the log, but a session took another path "
                                 "through them than the call that wrote the log (one of the agent's programs gave "
                                 "different numbers this time: unseeded randomness, the clock, a run close to "
                                 "timeout_s). No agent call was made. A new path on the same coins is a new test, and "
                                 "repeating it until p <= alpha would break the level. Use a new log.")
        if store.log is not None:
            store.log.write_done(paths)
    finally:
        if store.log is not None:
            store.log.close()
    scores = []
    for k, s in enumerate(sess):
        scores.append(F.tstat(fam.finding_vector(k, s["finding"], s["comparisons"])) if s["finding"] else None)
    s0 = scores[0]
    tw = [s if s is not None else -math.inf for s in scores[1:]]
    p = relabel.rank_p(s0, tw)
    detected = bool(p <= cfg.alpha and s0 is not None and s0 > 0)
    complete = shadow["outcome"] != "incomplete"
    on_path = [s["transcript"] == shadow["transcript"] for s in sess]
    silent = sum(1 for s, on in zip(sess[1:], on_path[1:]) if s["clears"] == 0 and not on)
    full_calls = sum(s["replies"] for s in sess)
    runs = full_runs = None
    if fam.mode == "search":
        runs = fam.universe.runs
        full_runs = sum(2 * fam.n * len(s["comparisons"]) for s in sess)
    warns = []
    if fam.mode == "search":
        rep = _evaluator_repeats(fam.universe)
        if rep:
            a, b = rep["systems"][0]
            eg = f"{a[:100]} twice" if a == b else f"{a[:100]} and {b[:100]}"
            warns.append({"code": "evaluator_repeats", **rep,
                          "text": f"your evaluator gave identical, non-constant outcomes in runs that must be "
                                  f"independent, more often than chance ({rep['repeats']} repeat"
                                  f"{'s' if rep['repeats'] > 1 else ''} against {rep['expected_by_chance']:.2g} "
                                  f"expected; e.g. {eg}). DETERMINISTIC EVALUATION IS NOT SUPPORTED: every run must "
                                  f"be fresh and random. A deterministic, cached or fixed-seed evaluator, or one "
                                  f"system submitted under two names, repeats outcomes, which lets the agent tell the "
                                  f"real session from the twins, and the result cannot be trusted"})
    else:
        warns += [{"code": "column_one_sign", "column": c, "text": t} for c, t in fam.source.sign_warnings()]
    for w in warns:
        _warnings.warn(w["text"], UserWarning, stacklevel=2)
    record = {
        "pressure_points": STORE_VERSION, "warnings": warns, "config": cfg.as_dict(), "looks": cfg.looks(), "agent_version": version,
        "seed_from": seed_from, "seed_origin": seed_origin, "session_order": order,
        "source": fam.source.describe(), "executor": executor.name,
        "data_sha256": hashlib.sha256(b"".join(fam.universe.blocks[k].values.tobytes()
                                               for k in sorted(fam.universe.blocks))).hexdigest(),
        "change_detected": detected, "p": p, "score": _num(s0), "twin_scores": [_num(x) for x in tw],
        "finding": sess[0]["finding"], "description": F.describe(sess[0]["finding"]),
        "calls": fn.n, "calls_from_log": store.from_log, "full_rerun_calls": full_calls,
        "runs": runs, "full_rerun_runs": full_runs, "refused_comparisons": len(fam.universe.refused),
        "reference_runs": fam.reference_runs, "own_runs": fam.own_runs,
        "sessions": [{"copy": k, "outcome": s["outcome"], "clears": s["clears"], "looks_used": s["looks_used"],
                      "replies": s["replies"], "finding": s["finding"], "score": _num(scores[k]),
                      "comparisons": [{kk: c[kk] for kk in ("name", "candidate", "incumbent")}
                                      for c in s["comparisons"]],
                      "invalid_replies": _count(s, lambda d: "error" in d and not _refusal(d)),
                      "refused_comparisons": _count(s, _refusal),
                      "failed_programs": _count(s, lambda d: str(d.get("outcome", "ok")) != "ok"),
                      "transcript_sha256": hashlib.sha256(s["transcript"]).hexdigest(),
                      "on_shared_path": on_path[k], "left_shared_path_at": _left_at(s, shadow)}
                     for k, s in enumerate(sess)],
        "audit": {"shared_path_complete": complete, "shared_path_steps": len(shadow["steps"]),
                  "twins_on_shared_path": sum(on_path[1:]),
                  "twins_without_a_clear": sum(1 for s in sess[1:] if s["clears"] == 0),
                  "silent_divergence": silent, "distinct_contexts": len(store)},
        "real_transcript": sess[0]["transcript"].decode(errors="replace"),
    }
    return Result(detected, p, s0, tw, sess[0]["finding"], fn.n, full_calls, runs, full_runs, record)
