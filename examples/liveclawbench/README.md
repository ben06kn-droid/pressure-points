# LiveClawBench example

One comparison of two AI agents on LiveClawBench's 134 tasks, through the fixed-list baseline and then
`pressure_points.certify`. Data and measures: [MEASURES.md](MEASURES.md).

```
pip install ".[example]"          # from the repository root
cd examples/liveclawbench
mkdir -p data
curl -L -o data/v0.2.1.parquet https://huggingface.co/datasets/Mosi-AI/LiveClawbench-trajectories/resolve/c3cfa229a90a8d540c88b9c490ac3dd88db1425a/data/v0.2.1-00000-of-00001.parquet
python data_check.py data/v0.2.1.parquet                     # SHA-256 and counts
python measures.py data/v0.2.1.parquet data/v0.2.1.runs.csv  # 12 measures of every run (a few seconds)
python fixed_list.py data/v0.2.1.runs.csv out/                # all 56 comparisons through the fixed list
python run.py --data data/v0.2.1.parquet                      # Qwen3.5-Plus to Qwen3.6-Plus, scripted analyst
```

- `fixed_list.py` prints, over the 51 same-model run pairs and the 5 upgrades, how often a plain report, Bonferroni
  and maxT flag a change, and writes `out/comparisons.json` and `out/cells.csv`.
- `run.py` prints the fixed list's result for one comparison, then `certify`'s.
  - `--a OLD --b NEW` picks an upgrade; `--same MODEL RUN_A RUN_B` two runs of one model.
  - `--agent anthropic --allow-calls` uses the Claude API (set `ANTHROPIC_API_KEY`; install with
    `pip install ".[anthropic]"`). Every call is billed to you; `--max-calls` caps them (60 by default).
  - `--log replies.jsonl` stores the seed and the replies, so a rerun with the same options makes no agent calls
    (a rerun with other options is refused: use a new log).
  - The scripted analyst's programs run in the sandbox; `--in-process` runs them in this process instead (it is code
    you can read).
