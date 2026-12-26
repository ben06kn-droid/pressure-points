"""The per-run table: 12 measures of each LiveClawBench trajectory (definitions in MEASURES.md).

    python measures.py data/v0.2.1.parquet runs.csv
"""
import json
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MEASURES = ["score", "steps", "tool_calls", "distinct_tools", "max_repeat_streak", "write_then_check",
            "retries_after_error", "error_results", "ended_clean", "output_chars", "wall_seconds", "browser_share"]
JSON_ERR = re.compile(r'^\s*\{\s*("status"\s*:\s*"error"|"error"\s*:|"success"\s*:\s*false)')


def is_error(content) -> bool:
    c = str(content)[:600]
    return bool(JSON_ERR.match(c) or "Command exited with code" in c or c.lstrip().startswith("Validation failed for tool")
                or "Traceback (most recent call last)" in c)


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def measures(traj: str, score) -> dict | None:
    steps = json.loads(traj)["steps"]
    if not steps:
        return None                                              # empty trajectory: dropped
    agent = [s for s in steps if s.get("source") == "agent"]
    calls, results = [], {}
    for s in agent:
        for c in s.get("tool_calls") or []:
            calls.append(c)
        for r in (s.get("observation") or {}).get("results") or []:
            results[r.get("source_call_id")] = r.get("content")
    keys = [(c["function_name"], json.dumps(c.get("arguments"), sort_keys=True, default=str)) for c in calls]
    err = [is_error(results[c["tool_call_id"]]) if c["tool_call_id"] in results else False for c in calls]
    streak = best = 0
    for i, k in enumerate(keys):
        streak = streak + 1 if i and k == keys[i - 1] else 1
        best = max(best, streak)
    names = [c["function_name"] for c in calls]
    writes = [i for i, n in enumerate(names) if n in ("write", "edit")]
    checked = [i for i in writes if i + 1 < len(names) and names[i + 1] in ("read", "exec")]
    last = steps[-1]
    return {"score": score, "steps": len(agent), "tool_calls": len(calls), "distinct_tools": len(set(names)),
            "max_repeat_streak": best,
            "write_then_check": len(checked) / len(writes) if writes else np.nan,
            "retries_after_error": sum(1 for i in range(1, len(calls)) if err[i - 1] and names[i] == names[i - 1]),
            "error_results": sum(err),
            "ended_clean": int(last.get("source") == "agent" and not last.get("tool_calls")),
            "output_chars": sum(len(str(s.get("message") or "")) for s in agent),
            "wall_seconds": (ts(steps[-1]["timestamp"]) - ts(steps[0]["timestamp"])).total_seconds(),
            "browser_share": names.count("browser") / len(names) if names else np.nan}


def build(parquet, out_csv) -> pd.DataFrame:
    t = pq.read_table(parquet).to_pandas()
    rows = []
    for r in t.itertuples(index=False):
        m = measures(r.trajectory, r.score)
        if m is None:
            continue
        rows.append({"model": r.model_name, "case_id": r.case_id, "run": int(r.sample_id.rsplit("_", 1)[1]),
                     "domain": r.domain, "difficulty": r.difficulty,
                     "factors": ";".join(r.complexity_factor), **m})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    df = build(sys.argv[1], sys.argv[2])
    print(len(df), "runs kept")
