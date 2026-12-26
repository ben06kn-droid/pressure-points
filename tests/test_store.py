import threading
import time
from pathlib import Path

import pytest

from pressure_points.store import ReplyLog, ReplyStore


def test_one_call_per_context():
    calls = []
    st = ReplyStore("v")
    f = lambda c: calls.append(c) or "r"
    assert st.get(b"a", f) == st.get(b"a", f) == "r"
    st.get(b"b", f)
    assert len(calls) == 2 and (st.hits, st.misses) == (1, 2)


def test_key_is_the_full_context_and_the_version():
    st = ReplyStore("v")
    assert st.key(b"abc") != st.key(b"abcd")
    assert ReplyStore("v").key(b"a") != ReplyStore("w").key(b"a")


def test_refuses_a_context_that_is_not_bytes_and_a_reply_that_is_not_a_string():
    st = ReplyStore("v")
    with pytest.raises(TypeError):
        st.get("text", lambda c: "r")
    with pytest.raises(TypeError):
        st.get(b"x", lambda c: 1)
    with pytest.raises(ValueError):
        ReplyStore("")


def test_sessions_arriving_together_get_one_draw():
    st, n = ReplyStore("v"), [0]

    def slow(c):
        n[0] += 1
        time.sleep(0.05)
        return f"draw{n[0]}"
    out = []
    ts = [threading.Thread(target=lambda: out.append(st.get(b"ctx", slow))) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert n[0] == 1 and set(out) == {"draw1"}


def test_the_log_replays_without_calls(tmp_path):
    p = tmp_path / "log.jsonl"
    st = ReplyStore("v", ReplyLog(p))
    st.get(b"a", lambda c: "ra")
    st.log.close()
    st2 = ReplyStore("v", ReplyLog(p))
    assert st2.get(b"a", lambda c: pytest.fail("called")) == "ra" and st2.from_log == 1
    st3 = ReplyStore("w", ReplyLog(p))                       # another version: not served
    assert st3.get(b"a", lambda c: "new") == "new"


def test_a_partial_last_line_is_refused(tmp_path):
    from pressure_points import ReplayDiverged
    p = tmp_path / "log.jsonl"
    p.write_bytes(b'{"key": "k", "reply": "r"}\n{"key": "x", "rep')
    with pytest.raises(ReplayDiverged, match="partial line"):
        ReplyLog(p)


class _Agent:
    """Looks once with `program`, then freezes m0 on all rows; counts its calls."""

    def __init__(self, program, version, fail_at=None):
        self.program, self.version, self.calls, self.fail_at = program, version, 0, fail_at

    def reply(self, context):
        import json
        self.calls += 1
        if self.fail_at is not None and self.calls == self.fail_at:
            raise RuntimeError("the model's API went away")
        if context.count("\n") == 1:
            return json.dumps({"action": "code", "source": self.program})
        return '{"action": "freeze", "finding": {"measure": "m0", "slice": "all", "direction": "+"}}'


DETERMINISTIC = "X = pp.data()\npp.report('m', float(np.nanmean(X[:, 0])))\n"
UNSEEDED = "X = pp.data()\npp.report('m', float(np.random.default_rng().standard_normal()))\n"


def test_a_finished_log_is_marked_done_and_replays_with_no_calls(tmp_path, table):
    import json
    import pressure_points as pp
    log = tmp_path / "r.jsonl"
    r1 = pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True, log=log)
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["done"] is True and len(last["sessions"]) == 64
    a = _Agent(DETERMINISTIC, "t.det")
    r2 = pp.certify(table, a, twins=9, copies=39, unsafe_in_process=True, log=log)
    assert a.calls == 0 and r2.p == r1.p and r2.record["sessions"] == r1.record["sessions"]
    assert log.read_text().count('"done"') == 1


def test_a_replay_whose_program_gives_new_numbers_stops_before_asking_the_agent(tmp_path, table):
    import pressure_points as pp
    log = tmp_path / "r.jsonl"
    pp.certify(table, _Agent(UNSEEDED, "t.unseeded"), twins=9, copies=39, unsafe_in_process=True, log=log)
    a = _Agent(UNSEEDED, "t.unseeded")
    with pytest.raises(pp.ReplayDiverged, match="the replay diverged"):
        pp.certify(table, a, twins=9, copies=39, unsafe_in_process=True, log=log)
    assert a.calls == 0


def test_a_log_cut_back_to_its_first_line_cannot_be_finished(tmp_path, table):
    import pressure_points as pp
    log = tmp_path / "r.jsonl"
    pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True, log=log)
    log.write_text(log.read_text().splitlines()[0] + "\n")
    a = _Agent(DETERMINISTIC, "t.det")
    with pytest.raises(pp.ReplayDiverged, match="has no last line"):
        pp.certify(table, a, twins=9, copies=39, unsafe_in_process=True, log=log)
    assert a.calls == 0


def test_a_call_that_stopped_early_cannot_be_finished_from_its_log(tmp_path, table):
    import pressure_points as pp
    log = tmp_path / "r.jsonl"
    with pytest.raises(RuntimeError, match="went away"):
        pp.certify(table, _Agent(DETERMINISTIC, "t.det", fail_at=2), twins=9, copies=39, unsafe_in_process=True,
                   log=log)
    a = _Agent(DETERMINISTIC, "t.det")
    with pytest.raises(pp.ReplayDiverged, match="has no last line"):
        pp.certify(table, a, twins=9, copies=39, unsafe_in_process=True, log=log)
    assert a.calls == 0


def test_a_search_log_that_holds_a_seed_is_refused(tmp_path):
    import pressure_points as pp
    from conftest import BinarySearchWorld
    from pressure_points.scripted import HillClimber
    log = tmp_path / "s.jsonl"
    pp.certify(BinarySearchWorld(0, n=20).search(), HillClimber(n=2), twins=4, copies=19, unsafe_in_process=True,
               log=log)
    log.write_text(log.read_text().splitlines()[0] + "\n")          # even with every reply removed
    with pytest.raises(ValueError, match="never replayed"):
        pp.certify(BinarySearchWorld(0, n=20).search(), HillClimber(n=2), twins=4, copies=19,
                   unsafe_in_process=True, log=log)


def test_a_replay_along_another_path_through_stored_replies_stops_at_the_end(tmp_path, table):
    """Second audit round, angle 3: a session whose number cleared the first time and not on the replay falls back
    onto the shared path, whose replies are all in the log; the replay must not finish with a new result."""
    import json
    import pressure_points as pp
    log = tmp_path / "r.jsonl"
    pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True, log=log)
    lines = log.read_text().splitlines()
    last = json.loads(lines[-1])
    last["sessions"] = "0" * 64                                     # as if the sessions had taken other paths
    log.write_text("\n".join(lines[:-1] + [json.dumps(last)]) + "\n")
    a = _Agent(DETERMINISTIC, "t.det")
    with pytest.raises(pp.ReplayDiverged, match="another path"):
        pp.certify(table, a, twins=9, copies=39, unsafe_in_process=True, log=log)
    assert a.calls == 0


def test_a_log_that_ends_in_a_partial_line_is_refused_not_appended_to(tmp_path, table):
    import pressure_points as pp
    log = tmp_path / "r.jsonl"
    log.write_bytes(b'{"question": null, "se')                     # a stop while the seed line was written
    with pytest.raises(pp.ReplayDiverged, match="partial line"):
        pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True, log=log)
    assert log.read_bytes() == b'{"question": null, "se'


def test_a_log_where_the_sandbox_can_read_is_refused(tmp_path, table, monkeypatch):
    import sys
    import pressure_points as pp
    from pressure_points import sandbox
    with pytest.raises(ValueError, match="the sandbox lets the agent's programs read"):
        pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True,
                   log=Path(sandbox.python_roots()[0]) / "pp-log.jsonl")
    monkeypatch.setattr(sys, "platform", "linux")                   # bubblewrap binds /usr and the like read-only
    with pytest.raises(ValueError, match="inside /usr"):
        pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True,
                   log="/usr/local/pp-log.jsonl")


def test_a_replay_keeps_the_warning_that_the_seed_was_passed_in(tmp_path, table):
    """Third audit round, angle 3: a replay's record said seed_from "log" and dropped the warning."""
    import pressure_points as pp
    log = tmp_path / "r.jsonl"
    r1 = pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True, log=log, seed=7)
    r2 = pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True, log=log)
    assert r1.record["seed_origin"] == r2.record["seed_origin"] == "given" and r2.record["seed_from"] == "log"
    assert "the seed was passed in" in r2.summary()
    r3 = pp.certify(table, _Agent(DETERMINISTIC, "t.det"), twins=9, copies=39, unsafe_in_process=True,
                    log=tmp_path / "s.jsonl")
    assert r3.record["seed_origin"] == "secret" and "the seed was passed in" not in r3.summary()
