"""Search mode: the evaluator's structure (C8), and the honest hill-climber's false positives and power (C6, C7).
Rules fixed before the first run."""
import json

import numpy as np
import pytest

import pressure_points as pp
from pressure_points.scripted import HillClimber, parse

from conftest import BinarySearchWorld


class Script:
    """evaluate v1, evaluate v2, promote c1, evaluate v3, evaluate v4, freeze c4."""
    version = "test.Script"
    steps = [{"action": "evaluate", "candidate": {"variant": 1}}, {"action": "evaluate", "candidate": {"variant": 2}},
             {"action": "promote", "comparison": "c1"}, {"action": "evaluate", "candidate": {"variant": 3}},
             {"action": "evaluate", "candidate": {"variant": 4}},
             {"action": "freeze", "finding": {"comparison": "c4", "slice": "all", "direction": "+"}}]

    def reply(self, context):
        return json.dumps(self.steps[len(parse(context)[1])])


def test_c8_every_comparison_runs_both_systems_fresh_on_every_example(monkeypatch):
    log = []

    def run(system, example):
        log.append((json.dumps(system, sort_keys=True), example))
        return float(len(log))                       # every run's outcome is its own serial number

    n = 12
    s = pp.Search(run, list(range(n)), {"variant": 0})
    r = pp.certify(s, Script(), twins=3, copies=9, unsafe_in_process=True)
    comps = r.record["sessions"][0]["comparisons"]
    assert [c["incumbent"] for c in comps] == [{"variant": 0}, {"variant": 0}, {"variant": 1}, {"variant": 1}]
    assert len(log) == r.runs
    # rebuild each comparison's runs from the log: 2n calls, n of each system, each example once per system
    fam_blocks = []
    for start in range(0, len(log), 2 * n):
        chunk = log[start:start + 2 * n]
        systems = {sy for sy, _ in chunk}
        assert len(systems) == 2
        for sy in systems:
            assert sorted(e for s2, e in chunk if s2 == sy) == list(range(n))
        fam_blocks.append(chunk)
    assert len(fam_blocks) == r.runs // (2 * n)


def test_c8_no_run_is_used_in_two_comparisons_and_the_order_follows_the_coin():
    counter = [0]

    def run(system, example):
        counter[0] += 1
        return float(counter[0])

    n = 16
    s = pp.Search(run, list(range(n)), {"variant": 0})
    from pressure_points.config import Config
    from pressure_points.sandbox import InProcess
    from pressure_points.session import Family, run_session
    from pressure_points.store import ReplyStore
    from pressure_points.agent import model_fn
    fam = Family(s, Config(copies=9, seed=0), InProcess())
    run_session(fam, 0, ReplyStore("v"), model_fn(Script()))
    used = []
    blocks = list(fam.universe.blocks.values())
    assert len(blocks) == 4
    for b in blocks:
        A, B, first = b.detail["candidate_outcomes"][:, 0], b.detail["incumbent_outcomes"][:, 0], \
            b.detail["candidate_first"]
        used += list(A) + list(B)
        assert ((A < B) == first).all()              # the earlier serial number is the system that ran first
    assert len(used) == len(set(used)) == 4 * 2 * n
    # the promoted candidate's later runs are new runs, not the runs that won the promotion
    c1, c3 = blocks[0], blocks[2]
    assert c3.detail["incumbent"] == c1.detail["candidate"]
    assert not set(c3.detail["incumbent_outcomes"][:, 0]) & set(c1.detail["candidate_outcomes"][:, 0])
    assert 0.25 < np.mean(np.concatenate([b.detail["candidate_first"] for b in blocks])) < 0.75


def detections(n, better=None):
    hits = 0
    for k in range(n):
        w = BinarySearchWorld(k, better=better)
        r = pp.certify(w.search(), HillClimber(), twins=19, copies=99, seed=k, unsafe_in_process=True)
        hits += r.change_detected
    return hits


def test_c6_hill_climber_false_positives(capsys):
    hits = detections(100)
    with capsys.disabled():
        print(f"\nC6: {hits} of 100 null searches detected (rule: <= 13)")
    assert hits <= 13


def test_c7_hill_climber_planted_improvement(capsys):
    hits = detections(100, better=3)
    with capsys.disabled():
        print(f"\nC7: {hits} of 100 searches with candidate 3 better by 0.3 detected (rule: >= 80)")
    assert hits >= 80


def test_a_candidate_run_cannot_handle_is_refused_the_same_way_for_every_session(monkeypatch):
    # Outcomes come from a seeded generator, so the test is deterministic. Every refused comparison must be one of
    # variant 2's (against whatever incumbent the asking session had), and the real session must see the refusal.
    # (An unseeded version asserted exactly one refusal and failed in about 14% of runs: a session that had promoted
    # variant 1 asked for variant 2 against it, a second comparison, correctly refused as well.)
    from pressure_points import data
    universes, init = [], data.Universe.__init__
    monkeypatch.setattr(data.Universe, "__init__", lambda self, *a, **k: (init(self, *a, **k), universes.append(self))[0])
    rng = np.random.default_rng(20261224)

    def run(system, example):
        if system.get("variant") == 2:
            raise ValueError("no such variant")
        return float(rng.random() < 0.5)
    s = pp.Search(run, list(range(10)), {"variant": 0})
    r = pp.certify(s, HillClimber(n=3), twins=4, copies=9, unsafe_in_process=True)
    keys = [json.loads(k) for k in universes[-1].refused]
    assert r.record["refused_comparisons"] == len(keys) >= 1
    assert all(k[1] == {"variant": 2} for k in keys)
    assert "comparison refused" in r.record["real_transcript"]
    real = r.record["sessions"][0]
    assert real["refused_comparisons"] >= 1 and real["invalid_replies"] == 0
    assert "refused because your run raised" in r.summary() and "not a valid action" not in r.summary()


def test_a_bad_outcome_is_raised_to_the_caller():
    s = pp.Search(lambda sy, ex: "pass", list(range(4)), {"variant": 0})
    with pytest.raises(TypeError):
        pp.certify(s, HillClimber(n=1), twins=2, copies=9, unsafe_in_process=True)


def test_a_cached_or_fixed_seed_evaluator_is_warned_about_and_a_fresh_one_is_not():
    import warnings
    from conftest import BinarySearchWorld
    from pressure_points.scripted import HillClimber

    def search(kind):
        w = BinarySearchWorld(7, n=40)
        cache = {}

        def run(system, example):
            if kind == "fixed_seed":               # the same draws for the same (system, example) every time
                rng = np.random.default_rng([hash(json.dumps(system, sort_keys=True)) % 2 ** 32, example])
                return float(rng.random() < w.rates[example])
            if kind == "cache":
                key = (json.dumps(system, sort_keys=True), example)
                if key not in cache:
                    cache[key] = w.run(system, example)
                return cache[key]
            return w.run(system, example)
        return pp.Search(run, list(range(w.n)), {"variant": 0}, rows=[{"group": i // 10} for i in range(w.n)])

    for kind in ("fixed_seed", "cache", "fresh"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = pp.certify(search(kind), HillClimber(n=3), twins=4, copies=19, unsafe_in_process=True)
        codes = [w["code"] for w in r.record["warnings"]]
        if kind == "fresh":
            assert codes == [] and not any("evaluator" in str(c.message) for c in caught)
        else:
            assert codes == ["evaluator_repeats"], kind
            assert r.summary().startswith("WARNING: your evaluator gave identical")
            assert any("evaluator gave identical" in str(c.message) for c in caught)


def test_one_deterministic_system_under_two_names_is_warned_about():
    """A reviewer's case: the evaluator is deterministic, the baseline's outcomes are constant (so it never repeats a
    non-constant vector), and the agent submits one system under two names. Before the check compared every pair of
    runs, nothing warned, and an agent that compared the two comparisons detected 51 of 100 null searches."""
    import warnings
    values = np.random.default_rng(3).normal(0, 1, 30)

    def run(system, example):
        return 0.0 if system == {"name": "baseline"} else float(values[example])

    class TwoNames:
        version = "test.TwoNames"
        steps = [{"action": "evaluate", "candidate": {"name": "a"}},
                 {"action": "evaluate", "candidate": {"name": "a", "label": "b"}},
                 {"action": "freeze", "finding": {"comparison": "c1", "slice": "all", "direction": "+"}}]

        def reply(self, context):
            return json.dumps(self.steps[len(parse(context)[1])])

    s = pp.Search(run, list(range(30)), {"name": "baseline"})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = pp.certify(s, TwoNames(), twins=4, copies=19, unsafe_in_process=True)
    w = r.record["warnings"]
    assert [x["code"] for x in w] == ["evaluator_repeats"]
    assert w[0]["systems"] == [['{"name":"a"}', '{"label":"b","name":"a"}']]
    assert "DETERMINISTIC EVALUATION IS NOT SUPPORTED" in w[0]["text"]
    assert r.summary().startswith("WARNING: your evaluator gave identical")
    assert any("DETERMINISTIC EVALUATION IS NOT SUPPORTED" in str(c.message) for c in caught)
