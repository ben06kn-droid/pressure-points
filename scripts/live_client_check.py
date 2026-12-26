"""A minimal live check of the shipped Claude client: at most 2 billed calls (hard cap 3).

The real session of one LiveClawBench comparison (Qwen3.5-Plus to Qwen3.6-Plus) runs through the shipped core, with
the agent's programs in the sandbox, stopped after 2 replies. Then the same session is replayed from the reply log
with a fresh store: it must make 0 calls and give the same transcript.

    python scripts/live_client_check.py examples/liveclawbench/data/v0.2.1.parquet
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "liveclawbench"))

from pressure_points.agent import model_fn, version_of  # noqa: E402
from pressure_points.certify import STORE_VERSION  # noqa: E402
from pressure_points import relabel  # noqa: E402
from pressure_points.config import Config  # noqa: E402
from pressure_points.models.anthropic import AnthropicAgent  # noqa: E402
from pressure_points.sandbox import Sandboxed  # noqa: E402
from pressure_points.session import Family, run_session  # noqa: E402
from pressure_points.store import ReplyLog, ReplyStore  # noqa: E402
import run as example  # noqa: E402
import table  # noqa: E402


def main(parquet):
    out = ROOT / "runs" / "live_client_check"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("replies.jsonl", "api_calls.jsonl"):
        (out / f).unlink(missing_ok=True)
    runs = example.runs_table(Path(parquet))
    src = table.comparison(runs, "qwen3.5-397b-a17b", "qwen3.6-plus")
    agent = AnthropicAgent(allow_calls=True, max_calls=3, log_path=out / "api_calls.jsonl")
    key = f"{STORE_VERSION}|{version_of(agent)}"
    fam = Family(src, Config(max_replies=2, seed=relabel.new_seed()), Sandboxed())

    store = ReplyStore(key, ReplyLog(out / "replies.jsonl"))
    s = run_session(fam, 0, store, model_fn(agent))
    store.log.close()
    print(f"1. live: {agent.calls} API calls, {s['replies']} replies, session outcome {s['outcome']}")
    recs = [json.loads(l) for l in (out / "api_calls.jsonl").read_text().splitlines()]
    for i, (rec, shown) in enumerate(zip(recs, s["steps"]), 1):
        print(f"   call {i}: model {rec['model_served']}, request_id {rec['request_id']}, stop {rec['stop_reason']}, "
              f"tokens in/out {rec['input_tokens']}/{rec['output_tokens']}, US${rec['usd_estimate']:.4f}")
        print(f"     reply (parsed): {rec['reply'][:300]}")
        print(f"     shown back: {shown[:300]}")
    stored = (out / "replies.jsonl").read_text().splitlines()
    print(f"2. reply log: {len(stored)} records")

    calls_before = agent.calls
    store2 = ReplyStore(key, ReplyLog(out / "replies.jsonl"))
    s2 = run_session(fam, 0, store2, model_fn(agent))
    store2.log.close()
    same = s2["transcript"] == s["transcript"]
    print(f"3. replay from the log: {agent.calls - calls_before} API calls, {store2.from_log} replies from the log, "
          f"same transcript: {same}")
    ok = agent.calls >= 1 and len(stored) == s["replies"] and agent.calls == calls_before and same
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
