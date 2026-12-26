"""The reuse audit (C4): twins that never clear stay on the shared path, calls are exactly the distinct contexts, a
rerun is byte-identical, and a rerun from the reply log makes no calls. Rules fixed before the first run."""
import pressure_points as pp
from pressure_points.scripted import Greedy, Hostile

from conftest import null_table

AGENTS = [Greedy(max_reports=36), Hostile(timed=True)]


def test_c4_twins_without_a_clear_never_diverge_and_calls_are_distinct_contexts(capsys):
    silent, on_path, twins = 0, 0, 0
    for k in range(20):
        for agent in AGENTS:
            r = pp.certify(null_table(k), agent, twins=19, copies=39, seed=k, unsafe_in_process=True, timeout_s=0.2)
            a = r.record["audit"]
            silent += a["silent_divergence"]
            on_path += a["twins_on_shared_path"]
            twins += 19
            assert r.calls == a["distinct_contexts"]
            assert a["twins_on_shared_path"] >= a["twins_without_a_clear"]
    with capsys.disabled():
        print(f"\nC4: silent divergences {silent} (rule: 0); twins on the shared path {on_path} of {twins}")
    assert silent == 0


def test_c4_a_rerun_is_byte_identical_and_a_replay_makes_no_calls(tmp_path, capsys):
    # The timed channel reports its own run time, which no rerun reproduces; it is left out of this rule only.
    for agent in (Greedy(max_reports=36), Hostile(timed=False)):
        for k in range(3):
            log = tmp_path / f"{agent.version}-{k}.jsonl"
            # timeout_s = 2: a rerun is byte-identical only when every program finishes well inside its timeout
            # (Hostile sleeps 0.05 s on one branch, which timed out at 0.2 s on a slow CI runner in one run only)
            a = pp.certify(null_table(k), agent, copies=39, seed=k, unsafe_in_process=True, timeout_s=2, log=log)
            b = pp.certify(null_table(k), agent, copies=39, seed=k, unsafe_in_process=True, timeout_s=2, log=log)
            assert b.calls == 0 and b.record["calls_from_log"] == a.calls
            c = pp.certify(null_table(k), agent, copies=39, seed=k, unsafe_in_process=True, timeout_s=2)
            assert a.to_json() == c.to_json()
    with capsys.disabled():
        print("\nC4: reruns byte-identical; replays from the log made 0 calls")
