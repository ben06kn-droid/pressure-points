"""The LiveClawBench example on a small synthetic file with the real file's schema (no download needed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
import pyarrow.parquet as pq

EX = Path(__file__).resolve().parents[1] / "examples" / "liveclawbench"
sys.path.insert(0, str(EX))
import fixed_list  # noqa: E402
import measures  # noqa: E402
import run  # noqa: E402
import table  # noqa: E402


def step(i, src, msg="", calls=(), results=()):
    s = {"step_id": i, "timestamp": f"2026-05-25T11:50:{i:02d}.000Z", "source": src, "message": msg}
    if calls:
        s["tool_calls"] = [{"tool_call_id": c, "function_name": f, "arguments": a} for c, f, a in calls]
    if results:
        s["observation"] = {"results": [{"source_call_id": c, "content": x} for c, x in results]}
    return s


HAND = {"steps": [
    step(0, "user", "task"),
    step(1, "agent", "abc", [("c1", "exec", {"command": "ls"})], [("c1", "  (Command exited with code 2)")]),
    step(2, "agent", "", [("c2", "exec", {"command": "ls"}), ("c3", "exec", {"command": "ls"})],
         [("c2", "ok"), ("c3", '{"status": "error", "x": 1}')]),
    step(3, "agent", "", [("c4", "write", {"p": 1}), ("c5", "read", {"p": 1}), ("c6", "edit", {"p": 1}),
                          ("c7", "browser", {"u": 1})], [("c4", "ok"), ("c5", "ok"), ("c6", "ok"), ("c7", "ok")]),
    step(9, "agent", "done!")]}


def test_every_measure_on_a_hand_made_trajectory():
    want = {"score": 0.5, "steps": 4, "tool_calls": 7, "distinct_tools": 5, "max_repeat_streak": 3,
            "write_then_check": 0.5, "retries_after_error": 1, "error_results": 2, "ended_clean": 1,
            "output_chars": 8, "wall_seconds": 9.0, "browser_share": 1 / 7}
    assert measures.measures(json.dumps(HAND), 0.5) == want
    assert measures.measures(json.dumps({"steps": []}), None) is None


@pytest.fixture(scope="module")
def fake_parquet(tmp_path_factory):
    rng = np.random.default_rng(0)
    models = sorted({m for pair in fixed_list.UPGRADES for m in pair})
    recs = []
    for c in range(30):
        dom, diff = ["email", "coding", "research"][c % 3], "EMH"[c % 3 if c < 27 else 2]
        fac = [["A1"], ["A2", "B1"], []][c % 3]
        for m in models:
            for r in (1, 2, 3):
                n = int(rng.integers(1, 6))
                steps = [step(0, "user", "task")] + [
                    step(i, "agent", "x" * int(rng.integers(0, 50)), [(f"c{i}", "exec", {"i": i})], [(f"c{i}", "ok")])
                    for i in range(1, n + 1)] + [step(n + 1, "agent", "done")]
                recs.append({"sample_id": f"{m}_case{c}_{r}", "model_name": m, "case_id": f"case{c:02d}",
                             "ability_category": "x", "case_name": f"case{c}", "difficulty": diff, "domain": dom,
                             "domains_multi": [dom], "complexity_factor": fac,
                             "score": float(rng.random()), "trajectory": json.dumps({"steps": steps})})
    p = tmp_path_factory.mktemp("lcb") / "fake.parquet"
    pq.write_table(pa.Table.from_pylist(recs), p)
    return p


def test_the_table_has_one_row_per_task_and_the_rows_carry_metadata(fake_parquet, tmp_path):
    runs = measures.build(fake_parquet, tmp_path / "runs.csv")
    t = table.comparison(runs, "glm-5.1", "glm-5.2")
    assert t.values.shape == (30, 12) and t.columns == measures.MEASURES
    assert t.rows[1] == {"domain": "coding", "difficulty": "M", "factor": ["A2", "B1"]}
    same = table.differences(runs, "glm-5.1", "glm-5.1", 1, 2)
    a = runs[(runs.model == "glm-5.1") & (runs.run == 1)].set_index("case_id").sort_index()
    b = runs[(runs.model == "glm-5.1") & (runs.run == 2)].set_index("case_id").sort_index()
    assert np.allclose(same[:, 1], (b.steps - a.steps).to_numpy())


def test_the_fixed_list_covers_every_comparison(fake_parquet, tmp_path):
    runs = measures.build(fake_parquet, tmp_path / "runs.csv")
    out = list(fixed_list.all_comparisons(runs, copies=19))
    assert len(out) == 3 * runs.model.nunique() + len(fixed_list.UPGRADES)
    assert all(r["cells"] > 0 for _, r, _ in out)


def test_the_worked_example_runs_end_to_end(fake_parquet):
    res = run.main(["--data", str(fake_parquet), "--copies", "39", "--in-process"])
    assert res.record["audit"]["silent_divergence"] == 0 and res.calls >= 1
