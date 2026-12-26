import json

import numpy as np
import pytest

import pressure_points as pp
from pressure_points.config import Config
from pressure_points.sandbox import InProcess
from pressure_points.scripted import Greedy
from pressure_points.session import Family, run_session
from pressure_points.store import ReplyStore
from pressure_points.agent import model_fn


def test_the_first_context_is_the_same_for_every_copy_and_holds_no_values(table):
    fam = Family(table, Config(copies=9, seed=0), InProcess())
    seen = []
    agent = lambda ctx: seen.append(ctx) or '{"action": "decline"}'
    st = ReplyStore("v")
    for k in range(4):
        run_session(fam, k, st, model_fn(agent))
    assert len(seen) == 1                                   # one context, asked once, for all four copies
    head = json.loads(seen[0].split("\n")[0])
    assert head["rows"] == 60 and "values" not in head and head["columns"][0] == "m0"


def test_a_rerun_gives_a_byte_identical_record(table, tmp_path):
    # the same seed gives the same record
    a = pp.certify(table, Greedy(), copies=39, unsafe_in_process=True, seed=7)
    b = pp.certify(table, Greedy(), copies=39, unsafe_in_process=True, seed=7)
    assert a.to_json() == b.to_json()
    # with no seed, each call draws a fresh secret one; a rerun from the log reuses it and replays byte for byte
    log = tmp_path / "log.jsonl"
    c = pp.certify(table, Greedy(), copies=39, unsafe_in_process=True, log=log)
    d = pp.certify(table, Greedy(), copies=39, unsafe_in_process=True, log=log)
    e = pp.certify(table, Greedy(), copies=39, unsafe_in_process=True)
    assert c.record["seed_from"] == "secret" and d.record["seed_from"] == "log" and e.record["seed_from"] == "secret"
    assert c.record["config"]["seed"] == d.record["config"]["seed"] != e.record["config"]["seed"]
    first = json.loads(log.read_text().splitlines()[0])
    assert c.record["config"]["seed"].bit_length() > 100 and set(first) == {"seed", "question", "origin"} and \
        first["seed"] == str(c.record["config"]["seed"]) and first["question"]["settings"]["copies"] == 39 and \
        set(first["question"]["data"]) == {"mode", "columns", "description", "rows", "values"} and \
        first["question"]["agent_version"] == c.record["agent_version"]
    strip = lambda r: {k: v for k, v in json.loads(r.to_json()).items() if k not in ("calls", "calls_from_log",
                                                                                      "seed_from")}
    assert strip(c) == strip(d) and d.calls == 0


def test_a_log_refuses_a_different_seed_an_old_log_and_a_readable_place(table, tmp_path):
    import pytest
    from pressure_points.sandbox import python_roots
    log = tmp_path / "log.jsonl"
    pp.certify(table, Greedy(), copies=9, unsafe_in_process=True, log=log, seed=5)
    pp.certify(table, Greedy(), copies=9, unsafe_in_process=True, log=log, seed=5)        # the same seed: fine
    with pytest.raises(ValueError, match="differs from the seed stored in the log"):
        pp.certify(table, Greedy(), copies=9, unsafe_in_process=True, log=log, seed=6)
    old = tmp_path / "old.jsonl"
    old.write_text(json.dumps({"key": "k", "reply": "{}", "version": "v"}) + "\n")
    with pytest.raises(ValueError, match="no seed"):
        pp.certify(table, Greedy(), copies=9, unsafe_in_process=True, log=old)
    with pytest.raises(ValueError, match="lets the agent's programs read"):
        pp.certify(table, Greedy(), copies=9, unsafe_in_process=True, log=f"{python_roots()[-1]}/pp-log.jsonl")


def test_a_given_seed_is_flagged_in_the_summary(table):
    assert "the seed was passed in" in pp.certify(table, Greedy(), copies=9, unsafe_in_process=True, seed=1).summary()
    assert "seed" not in pp.certify(table, Greedy(), copies=9, unsafe_in_process=True).summary()


def test_the_order_sessions_run_in_changes_no_session(table):
    fam = Family(table, Config(copies=19, seed=0), InProcess())
    st = ReplyStore("v")
    f = model_fn(Greedy())
    fwd = [run_session(fam, k, st, f)["transcript"] for k in range(5)]
    fam2 = Family(table, Config(copies=19, seed=0), InProcess())
    st2 = ReplyStore("v")
    bwd = [run_session(fam2, k, st2, f)["transcript"] for k in reversed(range(5))][::-1]
    assert fwd == bwd


def test_signed_zeros_and_nans_do_not_tell_a_twin_from_the_real_data():
    X = np.zeros((20, 2))
    X[::3, 1] = np.nan
    X[1, 0] = 1.0
    t = pp.Table(X, ["a", "b"])
    probe = ("X = pp.data()\n"
             "pp.report('neg0', int(np.signbit(X[X == 0]).sum()))\n"
             "pp.report('nansign', int(np.signbit(X[np.isnan(X)]).sum()))\n")
    agent = lambda c: json.dumps({"action": "code", "source": probe}) if c.count("\n") == 1 else \
        json.dumps({"action": "decline"})
    r = pp.certify(t, agent, copies=9, unsafe_in_process=True)
    assert r.record["audit"]["twins_on_shared_path"] == 19
    assert '["neg0","0"]' in r.record["real_transcript"] and '["nansign","0"]' in r.record["real_transcript"]


def test_no_finding_means_p_one_and_invalid_replies_are_answered(table):
    r = pp.certify(table, lambda c: "not json", copies=9, unsafe_in_process=True, max_replies=3)
    assert r.p == 1.0 and not r.change_detected and r.record["sessions"][0]["outcome"] == "max_replies"
    assert '"error"' in r.record["real_transcript"]


def test_a_broken_real_session_is_flagged_not_read_as_a_null(table):
    import pressure_points as pp

    def broken(ctx):
        if ctx.count("\n") <= 1:
            return json.dumps({"action": "code", "source": "import pressure_points as pp\nd = pp.data()"})
        return json.dumps({"action": "freeze", "finding": {"measure": "m1", "slice": {}, "direction": "+"}})
    r = pp.certify(table, broken, copies=9, twins=3, max_replies=5, unsafe_in_process=True)
    real = r.record["sessions"][0]
    assert real["invalid_replies"] == 4 and real["failed_programs"] == 1 and real["outcome"] == "max_replies"
    assert "WARNING, the real session" in r.summary() and not r.change_detected
    assert "ended without a usable finding" in r.summary()


def test_a_session_that_recovers_keeps_its_result_and_says_so(table):
    import pressure_points as pp

    def recovers(ctx):
        n = ctx.rstrip("\n").count("\n")
        if n == 0:
            return json.dumps({"action": "code", "source": "pp.report('x', pp.data()[:, 99].mean())"})
        if n == 2:
            return json.dumps({"action": "freeze", "finding": {"measure": "nope", "slice": "all", "direction": "+"}})
        return json.dumps({"action": "freeze", "finding": {"measure": "m1", "slice": "all", "direction": "+"}})
    r = pp.certify(table, recovers, copies=9, twins=3, max_replies=5, unsafe_in_process=True)
    real = r.record["sessions"][0]
    assert real["invalid_replies"] == 1 and real["failed_programs"] == 1 and r.finding is not None
    assert "It still froze a finding, and the result stands." in r.summary()


def test_the_summary_flags_settings_that_cannot_detect_or_see(table):
    import pressure_points as pp
    decline = lambda ctx: '{"action": "decline"}'
    assert "no change can ever be detected" in pp.certify(table, decline, twins=4, copies=9, unsafe_in_process=True).summary()
    assert "allows no looks" in pp.certify(table, decline, twins=19, copies=3, unsafe_in_process=True).summary()
    clean = pp.certify(table, decline, twins=19, copies=39, unsafe_in_process=True).summary()
    assert "SETTINGS" not in clean


def test_a_finding_with_no_usable_values_is_flagged():
    import numpy as np
    import pressure_points as pp
    v = np.random.default_rng(0).normal(size=(20, 2))
    v[:, 1] = np.nan
    t = pp.Table(v, columns=["a", "b"])
    freeze = lambda ctx: '{"action": "freeze", "finding": {"measure": "b", "slice": "all", "direction": "+"}}'
    r = pp.certify(t, freeze, copies=9, unsafe_in_process=True)
    assert r.score == float("-inf") and "no usable values" in r.summary()
    assert "says nothing about whether A and B differ" in r.summary()


def test_a_shared_log_refuses_agents_whose_automatic_version_is_ambiguous(table, tmp_path):
    import pytest
    import pressure_points as pp
    decline = lambda ctx: '{"action": "decline"}'
    with pytest.raises(ValueError, match="Set agent.version"):
        pp.certify(table, decline, copies=9, unsafe_in_process=True, log=tmp_path / "log.jsonl")
    decline.version = "decliner v1"
    pp.certify(table, decline, copies=9, unsafe_in_process=True, log=tmp_path / "log.jsonl")
    pp.certify(table, lambda ctx: '{"action": "decline"}', copies=9, unsafe_in_process=True)   # no log: fine


def test_a_program_that_hangs_on_the_first_reference_copy_costs_one_timeout_and_is_the_same_for_every_session(table):
    import time
    hang = '{"action": "code", "source": "while True: pass"}'

    def agent(ctx):
        return hang if ctx.count("\n") == 1 else '{"action": "decline"}'
    agent.version = "hangs v1"
    t0 = time.time()
    r = pp.certify(table, agent, copies=39, timeout_s=0.3, unsafe_in_process=True)
    took = time.time() - t0
    assert took < 0.5 * 40 * 0.3, took                       # the old rule ran all 40 copies: at least 12 s
    assert r.record["reference_runs"] == 1 and r.record["own_runs"] == 0
    shown = json.loads(r.record["real_transcript"].splitlines()[2])
    assert shown["outcome"] == "timeout" and shown["reports"] == [] and shown["looks_left"] == r.record["looks"]
    # the real session stays on the shared path with every twin: all are shown the same line
    assert all(s["on_shared_path"] for s in r.record["sessions"])
    assert r.record["audit"]["silent_divergence"] == 0


def test_the_first_copy_timeout_rule_in_both_executors():
    import time
    from pressure_points.sandbox import InProcess, Sandboxed, available
    arrays = [np.ones((3, 2)) * i for i in range(1, 6)]
    executors = [InProcess()] + ([Sandboxed()] if available() else [])
    for ex in executors:
        t0 = time.time()
        res = ex.run_batch("while True: pass", arrays, ["a", "b"], [{}] * 3, 0, 0.3, first_timeout_stops=True)
        assert [x["outcome"] for x in res] == ["timeout"] * 5 and time.time() - t0 < 1.2, ex.name
        # a program that finishes on the first copy runs on every copy, as before
        res = ex.run_batch("pp.report('s', float(pp.data().sum()))", arrays, ["a", "b"], [{}] * 3, 0, 5,
                           first_timeout_stops=True)
        assert [x["reports"][0][1] for x in res] == [6.0 * i for i in range(1, 6)], ex.name


def test_a_log_refuses_a_rerun_with_other_settings_other_data_or_a_search(tmp_path):
    """The case a fresh user found (24 Dec): the same log with more twins replayed every reply (0 calls) and gave a new
    p (0.05 to 0.025), a new test on the same coins that looked like a replay. Now refused, with the reason."""
    import pytest
    from conftest import BinarySearchWorld, null_table
    from pressure_points.scripted import HillClimber
    table = null_table(3, shift=0.8)
    log = tmp_path / "log.jsonl"
    a = pp.certify(table, Greedy(), twins=19, copies=39, unsafe_in_process=True, log=log, seed=7)
    assert a.p == 0.05 and a.change_detected
    seed = a.record["config"]["seed"]
    # what the rerun would have been: the same coins with 39 twins give another p
    b = pp.certify(table, Greedy(), twins=39, copies=39, unsafe_in_process=True, seed=seed)
    assert b.p == 0.025
    with pytest.raises(ValueError, match="different question .*twins 19 in the log, 39 now.*Use a new log"):
        pp.certify(table, Greedy(), twins=39, copies=39, unsafe_in_process=True, log=log)
    with pytest.raises(ValueError, match="copies 39 in the log, 99 now"):
        pp.certify(table, Greedy(), twins=19, copies=99, unsafe_in_process=True, log=log)
    with pytest.raises(ValueError, match="the data differ: values"):
        pp.certify(null_table(4, shift=0.8), Greedy(), twins=19, copies=39, unsafe_in_process=True, log=log)
    with pytest.raises(ValueError, match="agent version"):
        pp.certify(table, Greedy(max_reports=5), twins=19, copies=39, unsafe_in_process=True, log=log)
    c = pp.certify(table, Greedy(), twins=19, copies=39, unsafe_in_process=True, log=log)    # the same question
    assert c.calls == 0 and c.record["calls_from_log"] > 0 and c.p == a.p and c.record["seed_from"] == "log"
    slog = tmp_path / "search.jsonl"
    pp.certify(BinarySearchWorld(1).search(), HillClimber(), copies=19, unsafe_in_process=True, log=slog)
    with pytest.raises(ValueError, match="A search is never replayed"):
        pp.certify(BinarySearchWorld(1).search(), HillClimber(), copies=19, unsafe_in_process=True, log=slog)


def test_the_shared_path_runs_first_then_the_sessions_in_the_seed_s_secret_order(table, monkeypatch):
    import importlib
    from pressure_points import relabel
    C = importlib.import_module("pressure_points.certify")
    seen, inner = [], C.run_session

    def spy(fam, k, store, fn, shadow=False):
        seen.append("shadow" if shadow else k)
        return inner(fam, k, store, fn, shadow)

    monkeypatch.setattr(C, "run_session", spy)
    r = pp.certify(table, Greedy(), twins=9, copies=39, seed=5, unsafe_in_process=True)
    assert seen[0] == "shadow" and seen[1:] == relabel.session_order(5, 10) == r.record["session_order"]
    assert sorted(seen[1:]) == list(range(10))


def test_the_real_session_s_place_in_the_order_is_uniform():
    from pressure_points import relabel
    counts = np.bincount([relabel.session_order(s, 20).index(0) for s in range(4000)], minlength=20)
    chi2 = float(((counts - 200) ** 2 / 200).sum())
    assert chi2 < 43.8, counts                     # 19 degrees of freedom, P(> 43.8) = 0.001


class NthSessionOnly:
    """Its program reports the clock in microseconds, which beats every reference copy (they ran earlier), so every
    session leaves the shared path at its first look and is asked a context no other session sees. The agent remembers
    its calls (allowed within a call) and freezes "m0 higher on all rows" only in the n-th session to reach that second
    step, declining in every other. Before the order was random the real session always ran first, so with n = 1 this
    was detected whenever the real m0 leaned positive (about half the time)."""
    PROGRAM = "import time\npp.report('t', int(time.time() * 1e6))\n"

    def __init__(self, n):
        self.n, self.second_steps = n, 0
        self.version = f"test.NthSessionOnly({n})"

    def reply(self, context):
        if context.count("\n") == 1:              # a session starts: look at the clock
            return json.dumps({"action": "code", "source": self.PROGRAM})
        self.second_steps += 1
        if self.second_steps == self.n:
            return '{"action": "freeze", "finding": {"measure": "m0", "slice": "all", "direction": "+"}}'
        return '{"action": "decline"}'


@pytest.mark.parametrize("n", [1, 2, 3])
def test_an_agent_with_memory_that_freezes_only_in_the_nth_session_stays_at_the_level(n):
    from conftest import null_table
    det = strays = 0
    for i in range(200):
        r = pp.certify(null_table(9000 + i), NthSessionOnly(n), twins=19, copies=39, seed=i, unsafe_in_process=True)
        det += r.change_detected
        strays += sum(not s["on_shared_path"] for s in r.record["sessions"])
    print(f"\nagent freezing in session {n} to reach step 2: detected {det} of 200 (rule: at most 20); "
          f"sessions off the shared path {strays} of {200 * 20}")
    assert strays == 200 * 20                      # the trick works: every session strays
    assert det <= 20


def test_a_program_that_knows_its_own_run_makes_every_session_stray_and_the_level_holds():
    """Fix 6 records this rather than prevents it: a program that tells its own run from a reference copy (here by
    the call stack: the own run is a batch of one) clears in every session, so the cost bound does not hold; the
    level does."""
    from conftest import null_table
    src = ("import sys\nf = sys._getframe(); n = None\nwhile f is not None:\n"
           "    if 'stack' in f.f_locals:\n        n = len(f.f_locals['stack']); break\n    f = f.f_back\n"
           "X = pp.data()[:, 0]\npp.report('m', 1e9 + float(np.nanmean(X)) if n == 1 else float(np.nanmean(X)))\n")

    class OwnRun:
        version = "test.OwnRun"

        def reply(self, context):
            if context.count("\n") == 1:
                return json.dumps({"action": "code", "source": src})
            last = json.loads(context.strip().splitlines()[-1])
            m = float(last["reports"][0][1]) - 1e9
            return json.dumps({"action": "freeze", "finding": {"measure": "m0", "slice": "all",
                                                               "direction": "+" if m > 0 else "-"}})

    det = strays = 0
    for i in range(100):
        r = pp.certify(null_table(9500 + i), OwnRun(), twins=19, copies=39, seed=i, unsafe_in_process=True)
        det += r.change_detected
        strays += sum(not s["on_shared_path"] for s in r.record["sessions"])
    print(f"\nown-run program: every session strays ({strays} of 2000); detected {det} of 100 (rule: at most 12)")
    assert strays == 2000 and det <= 12
