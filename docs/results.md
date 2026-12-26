# Results

[Back to the README](../README.md)

## What it costs, in detail

A check by full reruns costs K extra sessions, one per twin. Here a twin that stays on the shared path costs nothing,
so the cost, as a share of a full rerun, is roughly

    share ≈ 1/(K + 1) + (sessions that stray)/(K + 1) × (fraction of a session each still has to run)

where the sessions that stray are the twins that stray, plus the real session if it leaves the shared path. The
calls saved therefore grow with both the length of the session and the number of twins: about K × L calls avoided
for sessions of L calls, less the strays. More twins give a finer p-value and a lower share, down to a floor set by
straying.

A twin strays when one of its numbers clears the bar by luck. From that point its context differs from the shared
one, so it needs its own agent calls for the rest of its session. The look budget caps how often this happens: a twin
is a relabelled copy of the data, so each number it reports beats all J reference copies with probability at most
1/(J + 1), and at the default 0.25 bits a twin strays with probability at most about 17%. That is a bound on the
average over twins and datasets, not a cap on any one session: one of the three smoke sessions below had 5 of 19
twins stray (26%). With that session's 23 looks the bound was 11.5% a twin, and 5 or more of 19 then has a chance of
about 6%. A session that asks for fewer or stricter looks strays less. A real effect makes the real session leave
the shared path, which is intended, and makes twins stray only a little more often (in the searches below, 5% to
6% of twins strayed with nothing better and 6% to 7% with one candidate better).

**Measured** (session length: the average number of agent replies per session):

| Mode and agent | Twins (K) | Session length | Twins that strayed | Agent calls | Runs of your systems |
|---|---|---|---|---|---|
| Tables, scripted analyst, synthetic nulls (J = 199) | 9 / 19 / 39 / 99 | 2 | 13% to 15% | 17.3% / 12.2% / 9.0% / 8.4% | |
| Search, scripted hill-climber, nothing better (J = 99) | 9 / 19 / 39 | 9 | 5% to 6% | 13.3% / 8.0% / 5.9% | 12.5% / 7.0% / 4.7% |
| Search, scripted hill-climber, one candidate better (J = 99) | 9 / 19 / 39 | 9 | 6% to 7% | 20.1% / 12.1% / 7.6% | 17.6% / 10.1% / 5.7% |
| Claude Opus 5.5 on LiveClawBench, same model, 34 comparisons (J = 199) | 39 | 4.7 | 8% | 8.2% | |
| Claude Opus 5.5 on LiveClawBench, upgrades, 15 sessions (J = 199) | 39 | 4.5 | 9% | 10.7% | |

- In every upgrade session the real session also left the shared path, at its first look; it was meant to.
- The Claude rows are the registered run below, through a model client that does not ship.
- Runs behind each figure: 2,000 for the scripted rows at K = 19, except "one candidate better" (50); 50 at K = 9 and
  K = 39; 200 at K = 99; 34 and 15 for the Claude rows. The share in a single session varies around these averages.
- The scripted table analyst spends 34 of its 34 looks in its first program, so its twins stray at 13% to 15%, close
  to the 17% ceiling, and its share levels off near 7% (half of a two-reply session, for each one that strays).

Two sets of numbers, from two pieces of code.

## This package (v0.1.0)

Each check's rule was written down before it first ran. The rows below are from a clean clone of the final code
(after the coin fix of 24 December 2026) unless marked "before the coin fix": those used explicit seeds with the
earlier derivation and an analyst that never reads them. Checks with a seed give the same figures on every run; the
search checks' figures moved by one when the sessions began to run in a secret order (a comparison's runs are made
when the first session asks for it, so the order decides which of the evaluator's random draws it gets). Synthetic
checks use the scripted analysts, so they test the machinery, not a model. "Detected" means p ≤ 0.05 and the real
score above zero. At an exact 5% level, 100 null runs give at most 13 detections 99.9% of the time, and 200 give at
most 21.

| Check | Setting | Rule | Result |
|---|---|---|---|
| False positives, fast | 100 null tables, 60 tasks × 6 measures, heavy-tailed and correlated, J = 39 | ≤ 13 of 100, under 60 s | 7 of 100, 4.0 s |
| A planted change | the same, one measure shifted | ≥ 90 of 100 | 100 of 100 |
| False positives, full size | 200 null tables, J = 199, 34 looks | ≤ 21 of 200 | 11 of 200 |
| Reuse audit | 20 null tables, a greedy and a hostile analyst (12 side channels) | no silent divergence; calls = distinct contexts; byte-identical reruns; a replay makes 0 calls | all hold |
| Shared-baseline attack | 100 null searches, 8 candidates, J = 99 | shared baseline ≥ 50; shipped ≤ 13 | 94; 5 |
| Hill-climber, null | 100 null searches | ≤ 13 of 100 | 4 of 100 |
| Hill-climber, one better candidate | candidate 3 up by 0.3 in pass rate | ≥ 80 of 100 | 87 of 100 |
| Fixed list on LiveClawBench | all 56 comparisons, against the earlier analysis | identical | identical: all 11,174 cells of the 56, no rounding difference |
| Scripted analyst on LiveClawBench | 51 same-model run pairs; 5 upgrades | ≤ 8 of 51; 4 or 5 of 5 | 0 of 51; 5 of 5 (236 of 2,240 calls, 10.5%) |
| Secret coins: attacks that guess the seed | 100 null tables, 100 null searches; the attacker assumes seed 0 | ≤ 13 of 100 each | 0; 0 |
| Secret coins: the same attacks knowing the seed | positive controls (the tests have power) | ≥ 15; ≥ 25 of 100 | 23; 41 (before the fix, with the public default seed: 17 and 41) |
| Secret coins: the seed never reaches the agent | contexts, the sandbox's input, a program scanning its environment, memory and readable files | no trace | none |
| `pp.compare` and `pp.fixed_list` | against the example's fixed list, same sign flips | identical p | identical |
| `pp.plan` | 2,000 simulated evals at the smallest gain it reports: continuous at 50 tasks, pass/fail at 100 | 880 to 1,120 detected | 997; 1,007 |
| `pp.plan`, few tasks | the same at 6 and 8 tasks, where `compare` is exact; 5 tasks gives inf | 880 to 1,120 detected | 1,020; 1,004 |
| Adversarial audit, in scope | 19 attacks (tests/test_audit.py, marked "in"), 200 null runs each | ≤ 20 of 200 each | all within: 0, 0, 0, 0, 2, 4, 5, 7, 8, 8, 9, 9, 9, 10, 11, 12, 12, 14, 15 |
| Adversarial audit, out of scope but held by the defences | 16 attacks (marked "held"; regression checks, not a promise), 200 null runs each | ≤ 20 of 200 each | all within: eleven 0, then 1, 9, 15, 16, 17 |
| False positives, large, now: tables | 10,000 fresh null tables, J = 199 | 458 to 543 | 508 (5.08%); top place, leave rate and win rate after leaving symmetric |
| False positives, large, now: shared-baseline attacker, shipped search | 2,000 fresh null searches | at most 120; ties broken at random 81 to 120 | 84 (4.2%; 57 runs tied the top twin); broken at random, 107.1 |
| Secret seeds, before the run-order fix: tables | 10,000 fresh null tables, J = 199 | 458 to 543 | 503 (5.03%); top place, leave rate and win rate after leaving symmetric |
| The same, 2,000 tables on reused datasets | 2,000 null tables, J = 199 | 81 to 120 | 122 (6.1%), above the band; the datasets are the first 2,000 of the 10,000 before the fix (see below) |
| Secret seeds, before the run-order fix: shared-baseline attacker, shipped search | 2,000 null searches | 81 to 120 | **63: below the band** (61 runs tied the top twin, and ties count against the real session; broken at random, 86.7) |
| Secret seeds, before the run-order fix: honest hill-climber | 2,000 null searches | 81 to 120 | 88 |
| Before the coin fix: tables | 10,000 null tables, J = 199 | 458 to 543 | 505 (5.05%) |
| Before the coin fix: tables | 2,000 null tables | 81 to 120 | 120 (at the upper edge) |
| Before the coin fix: shared-baseline attacker, shipped search | 2,000 null searches | 81 to 120 | 79 (below the band; ties; broken at random, 108) |
| Before the coin fix: honest hill-climber | 2,000 null searches | 81 to 120 | 83 |

- **Every false-positive read of the table check,** with the datasets (data seeds) it used. Reads on the same
  datasets are not independent: a dataset's chance of detection, over fresh coins, varies from dataset to dataset
  (the level holds averaged over datasets). On the 2,000 datasets two reads share, 54 were detected in both, against
  6 if independent. So reads are pooled only over distinct datasets.

  | Read | Code | Data seeds | Detected | Band | Shares datasets with |
  |---|---|---|---|---|---|
  | the suite's full-size check (`pytest -m slow`), first release build | before the coin fix | 0..199 | 15 of 200 | ≤ 21 | the same check now |
  | the suite's full-size check, now | fixed | 0..199 | 11 of 200 | ≤ 21 | the same check at the first build |
  | null read | before the coin fix | 10000..11999 | 120 of 2,000 | 81 to 120 | none |
  | diagnostic | before the coin fix | 30000..39999 | 505 of 10,000 | 458 to 543 | the 24 Dec read |
  | null read, 24 Dec | fixed, secret seeds | 30000..31999 | 122 of 2,000 (above) | 81 to 120 | the first diagnostic |
  | diagnostic | fixed, secret seeds | 50000..59999 | 503 of 10,000 | 458 to 543 | none |
  | null read, 25 Dec | run order fixed (now) | 80000..89999 | 508 of 10,000 | 458 to 543 | none |

  On the 2,000 datasets the first diagnostic and the 24 Dec read share, the first diagnostic detected 101. Distinct
  datasets, each counted once: taking the latest read of each, 1,668 of 32,200 (5.18%); taking the first diagnostic
  for the shared 2,000 instead, 1,647 (5.11%). Both are within chance of 5% (z about 1.5 and 0.9). The one read of
  the fixed code above its band, 122 of 2,000, is on datasets the earlier code had already detected 101 times; on
  fresh datasets the fixed code gave 503 of 10,000. In the fixed code's 10,000-run diagnostic
  the real session held the top place in 503 runs against 462 to 545 for each twin (p = 0.89), left the shared path
  at 14.0% against the twins' 14.3% (p = 0.35), and after leaving won 33.3% against 32.7% (p = 0.64). In the 25 December read, on the code with the shared path first and the
  sessions in a secret random order (later changes touch the sandbox, replay and compare, not this path), the real
  session held the top place in 508 runs against 449 to 566 for each twin (p = 0.71), left the shared path at 14.5%
  against 14.3% (p = 0.54), and after leaving won 32.5% against 32.7% (p = 0.89).
- **In the 10,000-run table check** (before the coin fix) the real session held the top place in 505 runs, against 459 to 531 for each
  twin, and left the shared path at the twins' rate (14.4% against 14.2%). With pass/fail outcomes the real score
  ties a twin's often (in about 80% of runs), and a tie counts against the real session, so the level there is a
  little under 5%.
- **The fixed list on LiveClawBench** (`fixed_list.py`: 12 measures × up to 18 slices, less cells with under 10 tasks: about 200 a comparison):
  - **51 same-model comparisons** (two runs of one model, so nothing changed): a plain report at p < 0.05 flags a
    change in 51 of 51; Bonferroni in 0 of 51; maxT over the list in 1 of 51.
  - **5 upgrades:** maxT certifies a change in 5 of 5, and so does Bonferroni. On this list Bonferroni did as well.
- **The scripted analyst's 5 upgrade findings,** at K = 19, J = 199 and `--seed 0`, each match a cell the
  fixed list certifies. With other settings it can name a cell the list does not certify, while still detecting a
  change: its finding is a description ([theory.md](theory.md), section 4).

**A registered run with Claude, through a model client that does not ship** (plan, predictions and pass rules
written down before it ran; run once, 25 and 26 December 2026). This package's released code (K = 39, J = 199, the
shipped system prompt, a fresh secret seed for each comparison), with Claude Opus 5.5 at high effort answering through
a command-line client that is not part of the package. Everything except the model call is the package. 34
same-model comparisons (each of the 17 models, run 2 and run 3 against run 1) and 15 upgrade sessions (each of the 5
upgrades three times).

| Comparisons | Detected (rule) | Agent calls (of separate sessions) | In sessions, of 40 | Twins that strayed | Silent divergences (rule) |
|---|---|---|---|---|---|
| Same model, 34 | 0 of 34 (at most 5) | 531 of 6,452 (8.2%) | 3.3 | 8.1% | 0 (0) |
| Upgrades, 15 | 15 of 15 (at least 10) | 289 of 2,703 (10.7%) | 4.3 | 8.9% | 0 (0) |

- All three rules held. All 15 upgrade findings are cells the fixed list certifies: longer output for GLM and
  MiniMax, longer runs for DeepSeek, more runs ending with a final answer for Qwen, more distinct tools for Kimi
  (once on the medium tasks only). 13 had p = 0.025, the smallest possible at K = 39, and 2 had p = 0.05.
- One prediction failed: the same-model cost, predicted at 2% to 4% from the smoke's one same-model session (whose
  twins all stayed on the shared path), was 8.2%. Twins strayed at 8% (at most 8 of 39 in one comparison), within
  the 17% bound. The upgrade cost, predicted at 8% to 20%, held, and so did the predictions for detections (0 to 3
  and 13 to 15) and the call count (820, against about 750).
- The real session left the shared path in all 15 upgrade sessions, at its first look, and in 2 of the 34 same-model
  comparisons; in 33 of those 34 it declined, and in the other it froze a finding that was not detected. The one-sign
  warning fired in the three Qwen upgrade sessions, on `ended_clean`, where the change is real.

**The smoke sessions, before the registered run.** Three sessions of this package's code (K = 19, J = 199, the
shipped system prompt), through the same client.

| Comparison | Detected | The agent's finding | Agent calls (of separate sessions) | Twins on the shared path |
|---|---|---|---|---|
| DeepSeek-V4-Flash, run 2 against run 1 (nothing changed) | no (declined) | none | 5 of 100 | 19 of 19 |
| Qwen3.5-Plus to Qwen3.6-Plus | yes, p = 0.05 | ended with a final answer more often, all tasks (t = 9.3) | 19 of 134 | 17 of 19 |
| GLM-5.1 to GLM-5.2 | yes, p = 0.05 | longer output, all tasks (t = 4.7) | 21 of 85 | 14 of 19 |

- No silent divergence in any of the three. Both findings are cells the fixed list certifies.
- Three sessions are a smoke test, not a result.

**The shipped Claude client, checked live on 2 calls** (`scripts/live_client_check.py`, Claude Opus 5.5 at high
effort, 24 December 2026, on the released system prompt, SHA-256 prefix eb1c73426d74238f): PASS. It authenticated, made 2 calls, sent
the contexts, and its replies were parsed and recorded in the reply log; a replay from the log made 0 calls and gave
the same transcript.

**A counter-example that did not come out** (`examples/counterexample.py`, plan and predictions written down before
it ran, run once): 200 tasks × 20 measures in 10 groups, two measures shifted in one group (a tenth of the tasks),
100 tables a setting; `certify` with the scripted label-blind analyst against `fixed_list` over each measure on all
tasks (list 1) and over every measure in every group (list 2). Detections at 0, 1, 1.5 and 2 sd: certify 2, 6, 24
and 45 of 100; list 1 4, 9, 29 and 56; list 2 5, 95, 100 and 100. The prediction that certify would beat list 1 by
30 at 1 sd failed, and certify named a changed cell in none of its detections. The reason: the analyst asks for 440
numbers in one program, whole-data cells first; a program's report is cut at 64 numbers and the 34-look budget is
spent on the first of them, so no group cell is ever looked at, and certify tests a shorter list 1. Exploration
helps only where the agent spends its looks on the change; this version ships no analyst that does, and the
research harness's scripted toy below is a different setting, not reproduced here.

## The research harness this package was cut from

These numbers come from earlier code. It ran the same method, but the agent froze a program, not a declarative
finding, and it went through a model client that does not ship. They show what the method did, not what this
package's code does.

- **Agent sessions on LiveClawBench** (Claude Opus 5.5, 20 sessions, 19 twins each):
  - a change was detected in 0 of 10 same-model sessions and in 9 of 10 upgrade sessions;
  - 8 of the 9 findings match a cell the fixed list certifies, and the ninth does not;
  - the sessions made 110 of the 1,326 model calls (8.3%) that full reruns would make.
  - Caveats: one benchmark, one model, 20 sessions.
- **Cost with 99 twins: Claude Opus 5.5 sessions on synthetic market panels** (the author's own synthetic data; 405
  runs, each a real session and 99 twins, J = 199, 0.25 bits; about 4.5 agent replies per session):
  - the first 105 runs made 3.0% (55 null runs) and 3.2% (50 runs with a planted effect) of a full rerun's calls,
    leaving out three runs hit by a harness bug, or 6.6% and 5.2% counting them; 4.9% and 4.1% of twins strayed
    (8.3% and 6.1% counting the three);
  - 300 further null runs made 2.4% of a full rerun's calls, and 3.5% of twins strayed.
  - With the same 99 twins, this package's scripted table analyst made 8.4%. The difference is straying: the model
    sessions' twins strayed at 3.5% to 4.9%, the scripted analyst's at 15%.
- **A scripted toy** (2,000 heavy-tailed measures, 200 datasets per setting):
  - a label-blind analyst detected a sparse change (2 measures on 10% of tasks) 185 times in 200 at 4 sd, while maxT
    over a fixed list never reached 80% at any size tried (27 of 200 at 6 sd);
  - it was weaker on diffuse changes (a small shift on every task), where maxT was far better;
  - holding out half the tasks needed 1.25 times the smallest diffuse change that maxT on all of them found;
  - an analyst that recovers the labels and then scans named an unchanged measure in 80% of its detections, which is
    why findings are descriptions. (The 187 of 200 in [theory.md](theory.md) is a different setting: 134 tasks with
    3 runs a version and a 3 sd shift, counted per dataset, not per detection.)

## The worked example: LiveClawBench

[LiveClawBench](https://huggingface.co/datasets/Mosi-AI/LiveClawbench-trajectories) publishes trajectories of 17
models on 134 agent tasks, 3 runs each (MIT licence). The example compares two models, or two runs of one model, on
12 measures of each trajectory: score, steps, tool calls, errors, run time and others
([examples/liveclawbench/MEASURES.md](../examples/liveclawbench/MEASURES.md)).

```
cd examples/liveclawbench
mkdir -p data
curl -L -o data/v0.2.1.parquet https://huggingface.co/datasets/Mosi-AI/LiveClawbench-trajectories/resolve/c3cfa229a90a8d540c88b9c490ac3dd88db1425a/data/v0.2.1-00000-of-00001.parquet
python data_check.py data/v0.2.1.parquet                     # expect sha256_ok: True, counts_ok: True
python measures.py data/v0.2.1.parquet data/v0.2.1.runs.csv  # 12 measures of every run: 6752 runs kept
python fixed_list.py data/v0.2.1.runs.csv out/                # every comparison through the fixed list
python run.py --data data/v0.2.1.parquet                      # qwen3.5-397b-a17b (Qwen3.5-Plus) to qwen3.6-plus, scripted analyst
python run.py --data data/v0.2.1.parquet --same glm-5.1 1 2   # two runs of one model: nothing changed
python run.py --data data/v0.2.1.parquet --agent anthropic --allow-calls --max-calls 60   # billed to you
```

- `run.py` measures the trajectories itself the first time (writing `data/v0.2.1.runs.csv`), so `measures.py` and
  `fixed_list.py` are optional: they show the steps on their own. `fixed_list.py` writes every comparison to
  `out/comparisons.json` and every cell to `out/cells.csv`. "gate" in their field names means maxT: `gate_p`,
  `gate_certified`, and `p_gate_adjusted`, the maxT-adjusted p.
- `run.py` prints the fixed-list baseline for that comparison (its maxT p uses 999 sign flips, so 0.001 is the
  smallest it can print) and the `certify` result. Its options:
  - `--a OLD --b NEW` picks one of the 5 upgrades, in this direction: `glm-5.1` to `glm-5.2`, `kimi-k2.6` to
    `kimi-k2.7-code`, `qwen3.5-397b-a17b` to `qwen3.6-plus` (the default), `minimax-m2.7` to `minimax-m3`,
    `deepseek-v4-flash` to `deepseek-v4-pro`. No other pairs: the example's comparisons are fixed in advance.
  - `--same MODEL RUN_A RUN_B` compares two runs of one model (`1 2`, `1 3` or `2 3`; B is RUN_B), for any of the 17
    models: `deepseek-v4-flash`, `deepseek-v4-pro`, `glm-5.1`, `glm-5.2`, `gpt-5.5`, `kimi-k2.6`, `kimi-k2.7-code`,
    `mimo-v2.5-pro`, `minimax-m2.7`, `minimax-m3`, `opus-4.8`, `qwen3.5-27b`, `qwen3.5-397b-a17b`, `qwen3.5-flash`,
    `qwen3.6-27b`, `qwen3.6-flash`, `qwen3.6-plus`. A name or pair it does not know gets a message listing these.
  - `--twins`, `--copies`, `--seed` (default: a fresh secret seed; give one only for a repeatable demo with the
    scripted analyst), `--log FILE` (a reply log holding the seed, the question and the replies, so a rerun with
    the same options replays the same test and makes no agent calls; other options are refused).
  - The scripted analyst's programs run in the sandbox; `--in-process` runs them in this process.
- More detail: [examples/liveclawbench/README.md](../examples/liveclawbench/README.md). The model named `qwen3.5-397b-a17b` in the files is the model card's Qwen3.5-Plus (its overall
average, 57.0, matches the card's figure for that model and no other's).
