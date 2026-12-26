# The agent protocol and every option

[Back to the README](../README.md)

## How it works

- **Twins.** Besides the real session, `certify` runs K twin sessions (19 by default) of the same agent. Each twin sees
  the data with every task's A and B swapped by a fair coin: its rows' signs are flipped at random. If A and B are the
  same system, the real session is just one more such draw. The p-value is the real finding's rank among the twins'
  findings, so the smallest possible p with 19 twins is 0.05.
- **The agent never sees the data directly.** It writes Python programs. Each program also runs on J relabelled
  reference copies (199 by default), the same copies for every session. A number the program reports is shown as it
  is only if it beats all J copies. Otherwise the agent sees the copies' median. Each such number uses one of the
  agent's looks, whether or not it is shown.
- **The budget** is set in bits (`budget_bits`, 0.25 by default). Each look costs −log₂(1 − 1/(J + 1)) bits, so the
  default is 34 looks at J = 199, 17 at J = 99 and 6 at J = 39 (looks = ⌊budget_bits / bits per look⌋). With
  `two_sided=True` a look costs −log₂(1 − 2/(J + 1)): 17 looks at J = 199. The bits bound how much the shown numbers can reveal by chance, and
  so how often a twin strays ([results.md](results.md#what-it-costs-in-detail)), for programs that do not tell
  their own run from a reference copy. A program can, and then it can make every session stray; the level holds,
  but no cost bound does ([theory.md](theory.md), section 3).
- **Sharing.** Until some number clears its bar, every session sees exactly the same text, so the agent is asked once
  and every session uses the same reply. A twin costs extra calls only after one of its own numbers clears
  (measured costs: [results.md](results.md#what-it-costs-in-detail)).
- **The coins are secret.** Each call draws a fresh 128-bit seed from the operating system; the twins' signs, the
  reference copies and a search's run order are derived from it by a keyed hash (HMAC-SHA256). The agent never sees
  it, so it cannot compute which way any twin's rows were flipped; an agent that could would beat the twins at will.
- **Replay.** Every reply is stored under a hash of the agent's version and the full context, and can be written to a
  log, whose first line is the call's seed and whose last line, once the call has finished, marks it done and holds
  a hash of every session's transcript. For a
  table, a rerun with the same log reuses the seed and makes no agent calls, ever. The agent's programs run again
  on a replay, so it reaches the same contexts only if every program gives the same shown line again. **A replay is
  byte-identical** (the same record except `calls`, which becomes 0, `calls_from_log`, which holds the calls
  replayed, `seed_from`, which becomes `"log"` (`seed_origin` keeps where the log's seed came from, `"secret"` or
  `"given"`, and the summary still warns about a seed that was passed in), and `executor` if you switch between the sandbox and
  `unsafe_in_process`) exactly when every shown line is the same again: no program uses unseeded randomness
  (`np.random.default_rng()` with no seed, `random`, `os.urandom`; `pp.seed` seeds numpy's global generator only),
  the clock, files or the network in a way that changes a shown number at 4 significant digits or an outcome, and no
  program runs close to `timeout_s`. Otherwise the rerun either reaches a context the log does not hold, or takes
  another path through replies the log does hold (a session that cleared the first time and not now falls back onto
  the shared path), and it stops with `pp.ReplayDiverged` without asking the agent anything: at the first missing
  reply, or at the end, when the sessions' transcripts do not match the hash. A new reply, or a new path, on the same
  coins would be a new test, which could be repeated until it passed. Use a new log for a new test. Two calls without
  a log draw different seeds, so they are two tests and can differ; the same explicit `seed` gives byte-identical
  records only for an agent and programs that are deterministic (an agent that samples draws again on the same
  coins: seeds are for tests and demos). A log refuses a different explicit seed. Run one call per log at a time:
  two calls writing the same new log at once are not detected.
- **A log that was cut back, or whose call stopped early** (an error, an interruption), cannot be finished or
  replayed: finishing it would ask the agent new questions on the same coins, replaying it could take a new path
  through the replies it holds, and code cannot tell a crash from a log cut back on purpose. It has no last line, so a
  rerun with it stops with `pp.ReplayDiverged` before any session runs; a log that ends in a partial line is refused
  the same way. Start again with a new log; the old one is still a record of what was asked. A log is not evidence
  against the person who holds it: it is not signed, and whoever holds it can edit it (they hold the seed too). The first line also records the question: the settings (`twins`, `copies`,
  `budget_bits`, `alpha`, `two_sided`, `timeout_s`, `max_replies`), the agent's version, and a hash of each part of the
  data the agent is shown (a table's values, columns, rows and description; a search's baseline, measures, rows and
  description). These are not `result.record["data_sha256"]`, which hashes the values only. A rerun whose question
  differs is refused, with the differences named: with the same coins it would be a new test that can give a new answer
  (with more twins, for example, every reply replays, `calls` is 0, and p changes). One log per question. A new
  agent version is a new question too, so keep the version when you fix a bug in your own code and want to reuse a
  log. **A search is not replayed:** the log holds the agent's replies, not
  your system's runs, and every comparison is run fresh, so a rerun would show the agent new numbers and be a new
  test on the same coins. certify therefore refuses a search's log that already holds a seed: use a new log for a
  new search.

Why this is exact, and why the agent's finding is only a description: [theory.md](theory.md).

## Plug in your agent

An agent is an object with `reply(context: str) -> str`, or a plain function of that shape. The context is the
whole session so far: a first line describing the task (as JSON), then each reply and what it was shown. The reply
is one JSON action; any text around the first JSON object is ignored.

```python
import pressure_points as pp

class MyAgent(pp.Agent):
    version = "my-model-v3 prompt-7 temp-1"     # stored replies are reused only under the same version

    def reply(self, context: str) -> str:
        return my_model(system=pp.SYSTEM_PROMPT, user=context)

table = pp.Table(values, columns=["accuracy", "latency"], rows=[{"suite": "math"}, ...],
                 description="the same agent before and after a prompt change, on 120 tasks")
result = pp.certify(table, MyAgent())
print(result.summary())
```

- **`values`** is a 2-D array of numbers (a numpy array, or a list of lists), one row per task and one column per
  measure: `values[i, j]` is measure j's difference (B minus A) on task i, NaN where missing. Every column must be
  a difference: an absolute difference, a count or one version's score alone makes the test report a change when
  there is none (a test detected such a column in every null table). Swapping the versions must turn each row into
  exactly its negation, bit for bit, and each row must hold its own runs: a run that serves two rows or two columns
  (one A run against several B runs, one row per B run; columns that are variants each minus the same baseline run;
  a task listed twice) ties the rows together and breaks the test, with no warning (a reviewer detected 16 to 20 of
  20 null tables built each of these ways). For several variants, give each its own baseline runs, or use a search,
  which reruns the baseline for every comparison. For the exact negation, use log(B) − log(A), not log(B/A), whose
  rounding marks the computed sign; and
  not a relative change (B − A)/A, one version's rating minus the scale's midpoint, or a column centred, ranked or
  clipped at its own quantiles (reviewers detected most null tables built each of these ways, with no warning). When every non-zero value of a column (at
  least 10 of them) has the same sign, `Table` warns, and so do `certify` (`result.record["warnings"]`, the top of
  `summary()`) and `fixed_list`. A real, large change can do this too, so it is a warning, not a refusal.
- **`rows`** is a list with one dict per row: each task's metadata, fixed before the comparison (domain, difficulty,
  and so on). Fields are strings; values are strings, integers, booleans, None, or a list of them (a task with
  `{"factor": ["A1", "B2"]}` is in the slice `{"factor": "A1"}`). Rows may have different fields. The agent can name
  slices of it.

**What the agent sees.** The context is lines of JSON, one object a line, each ending in a newline (so the
context ends in one too; strip it before counting lines).
- The first line describes the task: `task` (always `"pressure-points"`) and `mode` (`"table"` or `"search"`), `description`, `rows` (the number
  of rows), `columns`, `row_meta` (every row's metadata),
  `row_fields` (every value each field takes), `looks`, `copies`, `max_replies`, `timeout_s`, `two_sided` and the
  `actions`.
- Then, for each reply, two lines: the reply's action, re-serialised as compact JSON (your own spacing and any text
  around it are not kept), and the line it was shown.
- After a program, the shown line is `{"looks_left": 33, "outcome": "ok", "reports": [["name", "0.1234"], ...],
  "stdout": "...", "stderr": "..."}`. `outcome` is `"ok"`, `"error:ValueError"` and so on, or `"timeout"`;
  `stdout` and `stderr` are null when the copies printed different text. A program that fails before it reports anything uses no look; numbers it reported before failing are shown and
  charged as usual.
- When the looks run out, the next shown line whose number differs across the copies adds
  `"note": "budget spent: ..."`; the session goes on, and every later
  number that differs across the copies shows the copies' median.
- After an invalid reply, it is `{"error": "why", "looks_left": 34}`, giving the first problem found. A reply with
  no JSON object is kept in the transcript as sent; one with a JSON object is kept re-serialised, like any other.
- The last reply, a freeze or decline, has no shown line after it.
- Each program has its own reference copies, so a number that cleared in one look can show as a median when another
  program computes it again. A t computed on sign-flipped copies has a median near 0, so a shown `"0"` is usually a
  median, not your value.
- **Nothing in a shown line says whether a number is the session's own value or the copies' median.** That is the
  point: the shown text must not depend on the labels unless a number truly stands out. An agent that freezes on
  the largest shown number may be choosing between medians.

**The actions** (the full protocol, as the agent reads it, is `pp.SYSTEM_PROMPT`; the context's `actions` field
lists only their names, so a model agent needs the system prompt to learn their syntax):
- `{"action": "code", "source": "..."}`: run a program. **In the program, `pp` and `np` (numpy) are already
  defined, and the system prompt tells the agent not to import them:** `import pressure_points as pp` replaces the
  program's `pp` with the package, which has no `report`, and the program fails (importing numpy again is harmless).
  Other installed packages, such as scipy, can be imported.
  - `pp.data()` is the array (rows × columns), `pp.columns()` the list of column names, `pp.rows()` the list of
    row dicts, `pp.seed` an integer, a function of the program's text only (numpy's global generator is already
    seeded with it); it is not the coins' seed and reveals nothing of it.
  - `pp.report(name, value)` reports a number or a short string; at most 64 a program (a 65th raises `ValueError`:
    the program counts as failed, and the first 64 are shown and charged). Every number that differs
    across the copies uses a look. Numbers come back as text, to at most 4 significant digits; a string comes back
    JSON-quoted (`"\"hello\""`), so it cannot be mistaken for a number.
  - Only numbers **above** all copies clear, unless `two_sided=True`. To look for a decrease in one-sided mode,
    report the negated statistic.
  - Printed text is shown only when every copy printed the same, all or nothing for each program: one line that
    differs across the copies makes the whole `stdout` null. The program has no network, no files outside its scratch
    directory, no shared memory and no system services, and on macOS it cannot start a process.
- `{"action": "freeze", "finding": {"measure": "accuracy", "slice": {"suite": "code"}, "direction": "+", "note": "..."}}`:
  end with a finding. `slice` is `"all"` or a dict of field → value (every field must match); `direction` is `"+"`
  (higher under B) or `"-"`; `note` is optional, the agent's description. It is scored by the t statistic of that
  measure over the slice, in that direction. A slice value that no row has is an invalid reply (an error line, and
  the session goes on); a combination of values that each exist but never together is accepted, and scores −inf
  (p = 1, with a warning).
- `{"action": "decline"}`: end with no finding.
- A reply that is not a valid action gets an error line saying why, and the session goes on, up to `max_replies`
  (40 by default). Each of those replies is an agent call, so an agent that never produces a valid action makes
  `max_replies` calls; set it low (`max_replies=3`) while trying out a new agent.

**`certify`'s options:** `twins` (K, 19), `copies` (J, 199), `budget_bits` (0.25), `alpha` (0.05), `two_sided`
(False: only numbers above all copies clear), `timeout_s` (60 s, for each run of a program; the J reference copies run first, one after another, and a
  timeout on the first of them is the outcome for every copy and every session, so a program that never finishes
  costs one `timeout_s`, plus process start-up; one that is slow only on some copies, or that ignores the time limit's
  signal, can cost up to J + 1 of them, after which the whole batch is killed), `max_replies` (40), `seed` (None: a fresh secret
128-bit seed for each call, from which the twins' coins, the reference copies and a search's run order are derived;
the level holds only if the agent cannot know the coins, so pass a seed only for tests and demos with an agent that
cannot see it. One call per question: pass `log=` so a rerun replays the same seed and replies instead of drawing
new ones; every call without the log is a new test, and rerunning until p ≤ 0.05 breaks the 5% level),
`log` (a reply-log file: its first line is the call's secret seed, then the replies; one log per question, kept
where the agent cannot read it), `unsafe_in_process` and `sandbox_user` ([security.md](security.md)). Fewer copies run each program fewer
times, but they cost power: at J = 39 the agent has 6 looks instead of 34, and
a number must beat 39 copies instead of 199, so a real change is easier to miss.

`rows` and `description` are optional, but the agent works only from them and the column names. If an agent's
`reply` raises, `certify` raises the same error, and its log cannot be finished (above): start again with a new log.
A reply must be a string.

**A plain function** works as an agent too. Its version for stored replies is its module and name
(`__main__.my_function` in a script, so the same function imported elsewhere gets another one); set
`my_function.version = "..."` to name it yourself. An `Agent` subclass without a `version` gets its module, class and
`reply` the same way (`__main__.MyAgent.reply`), so instances with different settings share it: give each its own.
Every lambda gets `__main__.<lambda>` and every function made inside another function shares its maker's name, so with
`log=` those must set a `version`; `certify` refuses them otherwise. The scripted analysts the quickstarts use are in `pressure_points.scripted`, for testing your setup
without a model: `from pressure_points.scripted import Greedy, HillClimber`, then `pp.certify(table, Greedy())` for a
table and `pp.certify(search, HillClimber(n=8))` for a search (it proposes `{"variant": 1}` to `{"variant": 8}`, so
your `run` must accept those).

**The rules your agent must keep:**
- **It cannot learn the labels or the seed.** No access to the data files, the reply log or the record, and no memory
  across certify calls on the same data. Memory within one call, randomness and a call cap are allowed: the
  sessions run in a secret random order (docs/theory.md, section 2). The package holds it to one reply per context
  within a call, but it cannot see what the agent reads elsewhere. The guarantee covers an agent that is a function
  of what it is shown; an agent that games the test, itself or through its programs (the clock, leftover state, the
  file system, earlier logs), is out of scope (docs/security.md, "Out of scope").
- **Nothing it is given may say which version is which.** Run order, run ids, timestamps that record the version and
  file names all count. Keep them out of the metadata and the description.
- **Both versions were run the same way on every task:** the same number of runs, in comparable conditions.
- **Anything expensive is computed without labels.** A judge score, an embedding, a learned scorer: compute it once,
  on each run alone, without telling it which version produced the run. The null copies never recompute anything:
  they only flip signs. That is valid only if swapping the two versions on a task flips the sign of that task's row.

### Using Claude

The package ships one model client, for the Claude API:

```python
from pressure_points.models.anthropic import AnthropicAgent

agent = AnthropicAgent(allow_calls=True, max_calls=60, log_path="api_calls.jsonl")   # claude-opus-5-5, effort high
result = pp.certify(table, agent, log="replies.jsonl")
```

- **Credentials:** set `ANTHROPIC_API_KEY`. Install the client with `pip install "pressure-points[anthropic]"`.
- **It makes no call unless `allow_calls=True`,** and never more than `max_calls`. Every call is billed to you. The
  log records each call's request id, tokens and an estimated cost.
- **A refusal counts as an invalid reply,** and the session goes on.
- **Server-side fallbacks are off by default.** With them on, a refused request is answered by another model, and
  then one model is no longer answering every context. Pass `fallbacks="default"` to turn them on. The choice is part
  of the agent's version, so stored replies are never mixed across it.

## Plug in your evaluator: hill-climbing and autoresearch

If your agent proposes systems (prompts, configurations, programs) and you score them on examples, use `Search`.
You supply `run(system, example) -> outcome`. The package does the rest.

```python
def run(system, example):
    """Run `system` once on `example`, fresh, and return its score (a number, or a dict of numbers)."""
    return float(my_pipeline(**system).solve(example) == example.answer)

search = pp.Search(run, examples, baseline={"prompt": "v1"}, rows=[{"source": e.source} for e in examples],
                   description="prompt variants for a maths tutor, scored pass/fail")
result = pp.certify(search, MyAgent())
```

- **What the agent sees.** A search's first line has `measures` and `baseline` in place of `columns`. A search adds
  two actions: `{"action": "evaluate", "candidate": {...}}` runs a candidate (any JSON your `run` accepts) as a new
  comparison named `c1`, `c2`, ... and shows a line with `comparison`, `candidate`, `against` (the incumbent),
  `reports` (its t, named `"t"`: `[["t", "0.351"]]`, under the view filter like any number) and `looks_left`;
  `{"action": "promote", "comparison": "c3"}` makes it the incumbent and shows `{"incumbent": {...}, "looks_left": N,
  "promoted": "c3"}`. `pp.data()` then has one column per comparison, named `c1`, `c2`,
  ...; with several measures, one per comparison and measure, named `c1:pass`, `c1:cost` and so on. A finding names its comparison: `{"comparison": "c3", "slice": "all", "direction": "+"}`.
  If `run` returns a number, the measure is called `outcome`; if it returns a dict, name its keys in
  `Search(..., measures=[...])`. With several measures, an evaluation shows the t of the first, and a finding needs
  `"measure"` too.
- **If `run` raises,** the agent sees `{"error": "comparison refused: ..."}` with the first 300 characters of your
  exception's text, and the summary's warning counts it as a refused evaluation, not as the agent's mistake. Whether
  `run` raises (or returns None), and what the text says, must not depend on the outcomes so far: an evaluator that
  screens out candidates that did not beat the baseline early, or reports running pass rates in its error, lets the
  real labels choose which comparisons the agent sees (docs/theory.md, section 2). A refused evaluation does not use up a comparison name (the next
  one is still `c1` if none succeeded), and the runs it made before raising are counted in the summary's runs.
- **`examples`** can be any Python objects: only `run` sees them, never the agent, which sees `rows`. `baseline` and
  every candidate must be JSON values, since they are shown to the agent and name comparisons.
- **Every comparison is a fresh pair of runs.** When the agent evaluates a candidate, the package runs the candidate
  and the current incumbent once on every example, in a random order per example, and forms candidate minus
  incumbent. A candidate's score is the signed t of those differences. The null copies only flip their signs.
- **After a promotion, the new incumbent is rerun fresh for every later comparison.** The runs that won the
  promotion are never reused as a baseline.
- **There is no way to pass one baseline run for several candidates.** The reason: if two candidates share a baseline
  run, their differences share that run's outcome, and flipping one sign alone changes the joint law. Take three
  copies of one system with pass rate 0.3 on an example. The chance that two candidates both beat a shared baseline
  run is 0.7 × 0.3² = 0.063. In a sign-flipped copy, the same event has chance 0.3 × 0.7² = 0.147. An agent can
  read that difference. The tests include an analyst built to do so: it detected a "change" in 94 of 100 null
  searches against a shared baseline, and 5 of 100 against the shipped search.
- **What it costs:** every comparison is a fresh pair of runs, and the twins add the runs of any comparison a twin
  requests that the real session did not. Measured shares are in [results.md](results.md#what-it-costs-in-detail).
- **`run` must make a fresh, random run each time** (no cache, no fixed seed), and its outcome must not depend on
  which system is the incumbent, or on which system ran before it: a server that keeps one system's prompt cache,
  adapter or warm process for the next request makes neighbouring examples' differences correlated through the random
  run order, which the sign flips destroy (38 of 40 null searches, and 38 of 40 null tables run the same way, were
  detected with a latency measure). Give each system its own server or process, or reset the state between runs. The
  same holds for a table: each task's runs must not depend on the task run before it. If `run` raises, that
  comparison is refused, the same way for every session.
- **The repeats warning.** certify checks what it can: when runs give identical, non-constant outcome vectors (one
  system in two comparisons, two different systems, or a candidate and its incumbent) more often than chance would,
  the result carries a warning (`result.record["warnings"]`, the first lines of `summary()`, and a Python
  `UserWarning`) that says deterministic evaluation is not supported, because that is what a cache, a fixed seed or a
  deterministic evaluator looks like. Chance is judged from how often each example's outcomes agree across all the
  runs: on a small pass/fail eval two honest runs often agree on every example, and that alone does not warn. The
  warning fires when the repeats would happen by chance less than 1 time in 100. Measured on 500 searches a cell,
  with the default 19 twins: honest searches (pass/fail, nothing better or one candidate better) warned in at most 1
  of 500 at 10, 20, 40 and 80 examples; a reviewer's agent that submitted one deterministic system under two names,
  against a baseline whose outcomes were constant (detected in 51 of 100 null searches with no warning before this
  check), was warned about in 500 of 500 at every size with continuous outcomes, and with pass/fail outcomes in 19%
  of searches at 10 examples, 84% at 20 and all at 40 and 80; a cache keyed more coarsely than the system's JSON, in
  40 of 40 (A5-G). The check cannot see a cache that holds only some runs, one that adds noise, or one whose outcomes
  include a fresh measure beside the cached ones (a latency): reviewers detected most null searches with the last,
  with no warning.
- **A fresh run is a run of the whole pipeline, and "the same system" means the same recipe.** Each row must be an
  independent run of everything that is random, training included. If one trained model is scored on many
  examples, the rows share its training noise: two identical recipes trained once each differ by their training
  draws, every row carries that shared difference, and the sign flips, which treat rows as independent, read it as
  a change (in a reviewer's simulation, 46 of 100 null searches, against 7 of 100 with one training run per row).
  For trained models, rows are training runs, not test examples. The same holds for a table.
- **What a detection says:** some system the agent proposed differs from the baseline. It does not say which one.

**Not supported in v0.1, and planned:**
- **Deterministic evaluation,** where a rerun of the baseline gives the same output.
- **A shared baseline with labels shuffled within each example.** This needs its own proof for candidates proposed
  mid-session.
- **A fixed-pool check:** evaluate a fixed set of systems in advance, shuffle the labels within each example and rank
  the largest score. This is the tool for saying which candidate is better.
