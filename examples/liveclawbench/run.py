"""The worked example: one LiveClawBench comparison, the fixed list, then an agent through `pressure_points.certify`.

    python run.py --data data/v0.2.1.parquet                                  # Qwen3.5-Plus to Qwen3.6-Plus, scripted
    python run.py --data data/v0.2.1.parquet --same glm-5.1 1 2               # a null comparison: two runs of one model
    python run.py --data data/v0.2.1.parquet --a glm-5.1 --b glm-5.2 --agent anthropic --allow-calls

The scripted analyst makes no model calls. `--agent anthropic` uses the Claude API (it needs
ANTHROPIC_API_KEY set, and `--allow-calls`; every call is billed to you, at most --max-calls of them).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import pressure_points as pp
from pressure_points.scripted import Greedy

import fixed_list
import measures
import table

HERE = Path(__file__).resolve().parent


def runs_table(parquet: Path) -> pd.DataFrame:
    csv = parquet.with_name(parquet.stem + ".runs.csv")
    if not csv.exists():
        print(f"measuring every trajectory once (seconds to a minute); writing {csv}")
        measures.build(parquet, csv)
    return table.load_runs(csv)


# Display only: the model card's names. The comparison keys and names in the files keep the file's model ids.
CARD_NAMES = {"glm-5.1": "GLM-5.1", "glm-5.2": "GLM-5.2", "kimi-k2.6": "Kimi-K2.6", "kimi-k2.7-code": "Kimi-K2.7-Code",
              "qwen3.5-397b-a17b": "Qwen3.5-Plus", "qwen3.6-plus": "Qwen3.6-Plus", "minimax-m2.7": "MiniMax-M2.7",
              "minimax-m3": "MiniMax-M3", "deepseek-v4-flash": "DeepSeek-V4-Flash", "deepseek-v4-pro": "DeepSeek-V4-Pro"}


def shown_name(a, b, run_a, run_b) -> str:
    card = lambda m: CARD_NAMES.get(m, m)
    return f"{card(a)} to {card(b)}" if run_a is None else f"{card(a)} run {run_b} vs run {run_a}"


def fixed_list_result(runs, a, b, run_a, run_b):
    for spec, res, cells in fixed_list.all_comparisons(runs):
        if (spec["a"], spec["b"], spec["run_a"], spec["run_b"]) == (a, b, run_a, run_b):
            return res, cells
    models = sorted(set(runs["model"]))
    sys.exit("that comparison is not one of the example's 56. The 5 upgrades (--a A --b B, in this direction):\n"
             + "\n".join(f"  --a {x} --b {y}" for x, y in fixed_list.UPGRADES)
             + "\nTwo runs of one model: --same MODEL RUN_A RUN_B (1 2, 1 3 or 2 3), with MODEL one of:\n  "
             + ", ".join(models))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="the downloaded v0.2.1 parquet file")
    ap.add_argument("--a", help="the upgrade's old model (default qwen3.5-397b-a17b); give both --a and --b")
    ap.add_argument("--b", help="the upgrade's new model (default qwen3.6-plus); give both --a and --b")
    ap.add_argument("--same", nargs=3, metavar=("MODEL", "RUN_A", "RUN_B"), help="two runs of one model instead")
    ap.add_argument("--agent", choices=["scripted", "anthropic"], default="scripted")
    ap.add_argument("--allow-calls", action="store_true", help="let --agent anthropic make paid API calls")
    ap.add_argument("--max-calls", type=int, default=60, help="the most API calls allowed (default 60)")
    ap.add_argument("--twins", type=int, default=19, help="twin sessions, K (default 19)")
    ap.add_argument("--copies", type=int, default=199, help="reference copies, J (default 199)")
    ap.add_argument("--seed", type=int, default=None, help="the coins' seed (default: a fresh secret one each run); "
                    "give one only for a repeatable demo with the scripted analyst, never with an agent that could know it")
    ap.add_argument("--log", type=Path, help="reply log: a rerun with the same log makes no agent calls")
    ap.add_argument("--in-process", action="store_true", help="run the scripted analyst's programs without the sandbox")
    a = ap.parse_args(argv)
    if (a.a is None) != (a.b is None):
        ap.error("give both --a and --b (an upgrade's old and new model), or neither for the default upgrade")
    a.a, a.b = a.a or "qwen3.5-397b-a17b", a.b or "qwen3.6-plus"
    runs = runs_table(a.data)
    if a.same:
        m, ra, rb = a.same[0], int(a.same[1]), int(a.same[2])
        args = (m, m, ra, rb)
    else:
        args = (a.a, a.b, None, None)
    fx, cells = fixed_list_result(runs, *args)
    print(f"\n{shown_name(*args)}: {fx['tasks']} tasks, {fx['cells']} cells in the fixed list")
    print(f"  plain report flags {fx['plain_flags']} cells; Bonferroni {fx['bonferroni_flags']}; "
          f"maxT p = {fx['gate_p']:.3g}, {len(fx['gate_certified'])} certified"
          + (" (the 5 largest |t| below)" if fx["gate_certified"] else ""))
    for c in sorted(fx["gate_certified"], key=lambda c: -abs(c["t"]))[:5]:
        print(f"    certified: {c['measure']} on {c['slice']}: mean difference {c['mean_d']:.3g}, t = {c['t']:.2f}")
    if a.agent == "scripted":
        agent, sandbox = Greedy(max_reports=60), not a.in_process
    else:
        from pressure_points.models.anthropic import AnthropicAgent
        log_dir = (a.log.parent if a.log else HERE / "out")
        agent = AnthropicAgent(allow_calls=a.allow_calls, max_calls=a.max_calls, log_path=log_dir / "api_calls.jsonl")
        sandbox = True
    print(f"\ncertify: the {a.agent} analyst, {a.twins} twins, {a.copies} copies a look")
    try:
        res = pp.certify(table.comparison(runs, *args), agent, twins=a.twins, copies=a.copies, seed=a.seed,
                         unsafe_in_process=not sandbox, log=a.log)
    except ValueError as e:
        raise SystemExit(f"run.py: {e}")
    print(res.summary())
    if res.finding:
        f = res.finding
        sl = "all" if f["slice"] == "all" else ";".join(f"{k}={v}" for k, v in sorted(f["slice"].items()))
        c = next((c for c in cells if c["measure"] == f["measure"] and c["slice"] == sl), None)
        print("the finding in the fixed list: " + (
            f"{c['measure']} on {c['slice']}: t = {c['t']:.2f}, maxT-adjusted p = {c['p_gate_adjusted']:.3g} "
            f"({'certified' if c['p_gate_adjusted'] <= 0.05 else 'not certified'})" if c else
            "not one of its cells (it lists slices of at least 10 tasks, one field each)"))
    if a.agent == "anthropic":
        print(f"API calls this run: {agent.calls}, estimated US${agent.usd:.2f}")
    return res


if __name__ == "__main__":
    main()
