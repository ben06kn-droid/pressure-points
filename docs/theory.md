# Why the test is exact, and what it does not say

This page explains the argument behind `pressure_points.certify` in two parts. The first is the claim and its proof
sketch. The second is the limits: what breaks the claim, and why the agent's finding is only a description.

## 1. The setting

**A paired comparison.** Each row i (a task or an example) was run under version A and under version B. The data are
the per-row differences d(i, ·) = B − A, one column per measure.

**The null hypothesis.** A and B are the same system. Then, for each row, swapping which run is called A and which is
B leaves the law of the data unchanged. That swap flips the sign of the row. So under the null the law of the data is
invariant under flipping the signs of any set of rows.

This is a sharp null about the whole law, not "measure m has the same mean". A change in spread, or in correlations
between measures, also makes it false, and a detection may be about such a change.

**Sessions.** An agent explores the data through the package and ends by freezing a finding (a measure, a slice of
rows, a direction) or by declining. The finding's score is its signed t over the slice. The real session runs on the
real data. K twin sessions run the same harness, with the same agent, on relabelled copies: each twin flips the sign
of each row by an independent fair coin. The sessions run one after another, in a secret random order (below). The
p-value is the rank of the real score among the K + 1 scores, with ties counted against the real session:

    p = (1 + #{k : S_k ≥ S_0}) / (K + 1).

A change is detected when p ≤ α and S_0 > 0. With K = 19 the smallest possible p is 0.05.

## 2. The claim

**Theorem.** Assume:
- under the null, the law of the data is invariant under per-row sign flips, given everything the agent and its
  programs bring into the call (their randomness, state left by an earlier call, anything shared with the systems
  that made the data). The agent's programs see full float64 values, so a flip must turn each row into exactly its
  negation, bit for bit, and with the same probability: a column computed as log(B/A) is not (rounding marks which
  sign is the computed one in about half the rows; log(B) − log(A) is exact), nor is one centred, ranked or clipped
  at its own quantiles, or a relative change (B − A)/A (null tables built that way were detected in 40 of 40 runs
  for log(B/A), centred and clipped columns, and in 23 of 40 for a relative change);
- the coins are secret: the twins' signs and the order the sessions run in are drawn from a fresh 128-bit seed (one
  per call, from the operating system, every stream derived by a keyed hash), and nothing the agent, its programs or
  the evaluator can read tells them which session is real, or anything about the coins beyond what each session's own
  copy of the data shows. An agent that could compute the twins' signs could choose its replies so the twins lose (a
  reviewer measured 40% false positives with the old public default seed);
- **everything a session learns about the labels comes through the package,** which hands each session, the real one
  and every twin, its own relabelled copy. Nothing else the agent, its programs or its candidates can read carries the
  real labels: not the clock, not state left by an earlier run, session or call, not the file system, not an earlier
  log. A side channel that carries the real labels gives the real session something no twin has, and breaks
  exchangeability. In a search this includes the user's systems: their runs must not affect each other, and how long
  a run takes must not depend on which system made it (docs/security.md, "Out of scope");
- the harness treats the real session as a twin: each session is handed its own copy of the data through the same
  code (the real copy is multiplied by signs that are all +1), and nothing else the harness does depends on which
  session is real;
- the shared path runs first, then the K + 1 scored sessions run one after another in an order drawn uniformly at
  random from the seed.

Then P(p ≤ α) ≤ ⌊α(K + 1)⌋ / (K + 1) under the null.

**Proof sketch.**
- Let O be the set of all sign-flipped versions of the data, its orbit. Under the null the data are uniform on O
  given O, so the data can be written as σ·x_O, with σ a uniform random sign vector and x_O any fixed point of O.
- The twins see s_k·σ·x_O, with s_k uniform and independent. Given O, the vectors σ, s_1σ, …, s_Kσ are independent
  and uniform.
- Number the scored sessions by their place in time, 1 to K + 1, and let D_i be the sign vector of the session in
  place i and R the place of the real session. The order is uniform and independent of the signs, so D_1, …, D_K+1
  are independent and uniform, and R is uniform and independent of them.
- Whatever happens during the call is a function of D_1, …, D_K+1 and of things independent of R: the agent's own
  randomness, its memory of earlier sessions in this call, and, by the side-channel assumption, anything else it or
  its programs read (the clock, the machine's load, the evaluator's state, timeouts), since none of it carries the
  real labels.
  The session in place i sees only its own data and what earlier sessions left behind (cached replies, reference
  runs, comparisons). So the scores by place, T_1, …, T_K+1, are independent of R.
- For any values of the T_i, at most ⌊α(K + 1)⌋ places have a rank p ≤ α (ties count against each place). R is
  uniform and independent of the T_i, so the real session holds one of them with probability at most
  ⌊α(K + 1)⌋ / (K + 1).

This is the argument of a randomisation test. Hemerik and Goeman (2018) prove that tests built on random
permutations, rather than all of them, are exact; here there is an agent inside the test statistic. The scores need
not be exchangeable: the random order puts the real session in a place no one can know, and that is enough. It
holds for any search: any agent that is a function of what it is shown (and its own randomness), whatever it tries
and however much, including trying many things and keeping the best (p-hacking). It does not hold for an agent or a
program that attacks the test through a side channel; docs/security.md lists the ones the audits found.

**Why the order is random.** Earlier versions ran the real session first. Then anything that changes while the call
runs can pick it out: the first session to reach a program waits for the program's J reference copies, and later
sessions find them cached. A scripted agent whose two programs read the clock, and that froze a finding only when the
gap between them was long, was detected in 968 of 1,000 null tables and in most null searches. With the order random
and secret, the session that waits is the real one with probability 1/(K + 1), and the same agent is detected at the
level. The shared path runs first, so the references, comparisons and replies on it are made before any scored
session, and a scored session waits only where it has left the shared path.

**What the agent, its programs and the evaluator may do.** Because nothing during the call can tell which place is
the real session's, these leave the level unchanged:
- keep memory between sessions within one certify call, or be random (a model at a temperature above zero);
- hit a call cap, a spending limit or a rate limit partway, and decline or fail from then on;
- in a search, an evaluator that is slow, raises, returns None, or stops after a budget, provided each run is fresh
  (below) and the decision to raise, return None or stop, and any text it raises, does not depend on the outcomes of
  the comparison it is running (or is the same when the two systems are swapped). An evaluator that refuses a
  candidate because it did not beat the baseline on the first examples, or whose error message reports pass rates
  so far, keeps only comparisons that the real labels favour: 11 and 5 of 40 null searches were detected that
  way. The refusal text is shown to every session alike, so it must not carry outcomes.

Reading the clock is not on that list. In a table the random order defeated every clock attack the audits tried (the
same agent as above is detected at the level), but that is a defence, not a guarantee: in a search, when the systems'
run time depends on their outcomes, the time a comparison takes carries the real labels, and an agent that timed its
replies was detected in 24 of 40 null searches.

These still break it: anything that can read the seed (the reply log, `result.record`, the certify process's memory,
for example an evaluator that executes the agent's code in that process: docs/security.md); memory across certify
calls on the same data, kept by the agent or by anything its programs or candidates can reach (the real data are the
one copy two calls share, so a program that finds a fingerprint left by an earlier call picks out the real session;
the sandbox closes some such channels and not all, docs/security.md);
labels in the rows or the context; and, in a search, an evaluator whose outcomes depend on its earlier outcomes (a
cache, a fixed seed), which breaks the null's symmetry itself (section 5). In a search the agent writes the systems:
a candidate that ignores the fresh randomness the evaluator gives it, and draws its outcomes from a key the agent
chose, has the baseline's pass rate on average over keys but is a different system for this call, and a detection
of it is a true one in the sharp sense of the null (each run's outcome law the same for both systems), not a false
positive. If that is not the question you mean, give candidates no source of randomness of their own.

**Cost and replay.** Every scored session makes the same agent calls, reference runs, own runs and evaluator runs as
before; the order only changes who makes them first. The shared path now asks the agent and makes its references and
comparisons itself, and the sessions that stay on it reuse them. It costs extra only when every scored session leaves
the shared path before it ends: then the rest of the shared path, at most one session's calls and runs (1/(K + 1) of
a full rerun), is spent on a path no scored session follows. The order is a function of the seed, which the reply
log stores, so a replay from the log runs the sessions in the same order.

## 3. Why the view filter exists: cost, not validity

The level never came from hiding the data. A harness that showed the agent every number would still be exact, as
long as the coins stay secret. The
filter exists so that the twins can share the agent's replies.

- **The canonical form.** Each row is oriented by its first nonzero finite entry. This is the same for the real data
  and for every relabelled copy, because a sign flip of a row does not change it.
- **References.** For each program the agent runs, or candidate it evaluates, the package computes J
  reference copies of the canonical form, each with its own per-row sign flips derived from the secret seed. They are the same for every
  session.
- **What is shown.** A number the program reports is shown as it is only if it is above all J reference values (in
  two-sided mode, also if below all). Otherwise the median of the reference values is shown. Names, printed output
  and errors come from the references, never from the session's own data.
- **So the sessions' contexts are identical** until a number clears its bar in some session. Until then the agent is
  asked once and the reply is reused by every session. A twin leaves the shared path only where one of its numbers
  clears, and only then does it cost extra calls.
- **The budget.** A directional number clears by chance with probability at most tails/(J + 1) under the null. Each
  look is charged −log₂(1 − tails/(J + 1)) bits, and the agent's looks stop when the budget is spent. The default
  budget is 0.25 bits: with J = 199 that is 34 looks. A look is one directional number (a number that differs
  across the reference copies), not one program: a program that reports 10 such numbers uses 10 looks. Under the null, for programs that do not tell their own run
  from a reference copy, the probability that a given twin ever leaves the shared path is at most about L ln 2, for
  a budget of L bits.
- **No cost bound against a hostile program.** A program can tell its own run from a reference copy: the references
  run earlier (a clock beats them all), J of them run in one process and the own run alone in another (a program
  can inspect the call stack, or count its runs), and none of this can be hidden cheaply. Such a program can make
  its own numbers clear in every session. Then every session strays at that look, the agent is asked again for each,
  and a call can cost up to a full rerun (K + 1 sessions, plus the shared path). The level is unaffected (section 2):
  every session runs the same program, the clear depends on nothing but the session's own run, and the real
  session's place in the order is secret. What the sharing saves is measured for cooperative agents
  (results.md); for an agent whose programs behave this way, the bound above does not hold and none is claimed.

The reply store keeps one reply per context within a call: replies are keyed by a hash of the agent's version and
the full context, appended to a log before use, and served from the log on a rerun. The level does not need this
(section 2); the savings do.

## 4. What a detection does not say: which finding

A detection says the two versions differ somewhere. It does not certify the agent's finding.

**Why not.** Suppose one real change exists, on two measures. The data, even without the signs, then show which runs
go together: the rows' shapes carry the labels. An agent can recover the labels from that and scan every other
measure under the recovered labels. The best-looking unchanged measure, on a slice the agent picks, then beats every
twin. The twins do not help, because they all see the same label-free shapes and make the same pick, which is then
tested with random labels in the twins and the true labels in the real session.

**A check of this** (in the research harness, with a scripted analyst; 134 tasks, 3 runs a version, 2,000 measures,
two measures shifted by 3 sd on 10% of the tasks). An analyst that sees only the unordered pairs of runs named an
unchanged measure as "higher in B on this slice" with p ≤ 0.05 in 187 of 200 datasets. Under the global null the
same analyst was detected in 7 of 200.

The same mechanism is known for gene-expression filters: Bourgon, Gentleman and Huber (2010) show that a screen
which ignores the class labels can still break per-gene error control, when the screen and the test are not
independent.

**What does give a specific finding:**
- a list of findings fixed in advance, tested with maxT (Westfall and Young, 1993), as the LiveClawBench example's
  `fixed_list.py` does;
- one confirming run of the agent's finding on new data;
- a holdout: let the agent explore half of the rows, and test its finding on the other half. Where data are cheap
  and plentiful, this is the simpler tool.

## 5. Search mode

In a search the agent proposes systems as it goes. For each comparison the package runs the candidate and the current
incumbent once on every example, in an order set per example by a coin from the secret seed, and forms candidate minus incumbent.

**The null.** Every system the agent could propose is the same system as the baseline. Then, for any candidate κ and
example i, the two runs that make d(κ, i) are exchangeable, and swapping them flips the sign of d(κ, i).

**Why sessions can share runs.** A comparison is identified by its position and (candidate, incumbent). Its runs are made once, the
first time any session asks for it, and every session uses them under its own sign flips. Each comparison's runs are
fresh: no run is used in two comparisons. If, in addition, no run depends on another (the side-channel assumption of
section 2, applied to the user's systems), the collection of all runs is a set of independent pairs, and under the
null its law is invariant under flipping the sign of any set of (comparison, example) pairs. The argument of section
2 then applies with this collection in place of a fixed table.

Fresh is not enough on its own. An evaluator that keeps one prompt-cache slot, so a run is faster when the same
system ran just before, makes each run's latency depend on the previous run's system; the per-example order coin
then turns this into a correlation between neighbouring differences that the sign flips destroy. 38 of 40 null
searches were detected that way, and 38 of 40 null tables run the same way. Such systems are out of scope: give each
system its own server or process, or reset the state between runs.

Fresh also means the whole pipeline, and "the same system" means the same recipe: each row must be an independent run
of everything that is random, training included. If one trained model is scored on many examples, the rows share
its training noise. Two identical recipes trained once each then differ by their training draws; that difference is
in every row, so the rows are not independent pairs, and flipping their signs one by one changes the joint law. A
reviewer's simulation detected 46 of 100 null searches that way, against 7 of 100 with one training run per row. For
trained models, rows are training runs, not test examples. The same holds for a table (section 2's rows).

**What breaks it: one baseline run shared by several candidates.** Then d(κ, i) for different candidates share the
same baseline outcome on example i, and flipping one of them alone changes the joint law. For example, with three
copies of one system whose pass rate on an example is 0.3, the chance that two candidates both beat one shared
baseline run is 0.7 × 0.3² = 0.063, while in a sign-flipped copy the same event has chance 0.3 × 0.7² = 0.147. An
agent can read the difference. The package's tests include an attacking analyst that does: it detected a change in
94 of 100 null searches against a shared-baseline design, and in 5 of 100 against the shipped one. Reusing the run
that won a promotion as the next baseline breaks the argument in the same way, so the package reruns the new
incumbent fresh for every later comparison.

**What a detection says.** Some system the agent proposed differs from the baseline. It does not say which one.

## 6. What the argument assumes, in practice

- **Both versions were run the same way on each row**: the same number of runs, in comparable conditions. A
  before/after comparison across a deploy, with no randomisation, rests on an assumption of no drift, which the test
  cannot check.
- **Nothing in the rows' metadata or in the agent's context records which version is which.** Run order, run ids,
  timestamps that record the arm, and file names are labels in this sense. If the agent's runs still show the change
  itself (it quotes its new instructions, or calls a new tool), the global test holds but its finding is trivial.
- **The agent cannot learn the labels or the seed.** No access to the data files, the reply log or the record, and
  no memory across certify calls on the same data (within one call, memory is allowed: section 2). The sandbox keeps
  its programs away from the files, shared memory, system services and (on macOS) child processes, but the package
  cannot see what an agent reads elsewhere.
- **In search mode, every run is a fresh random run, and no run depends on the one before it** (section 5). A cached
  evaluator reuses runs between comparisons, which breaks the argument as a shared baseline does. A deterministic
  evaluator gives two different systems fixed, different outputs, so the question becomes "are these systems
  identical", which is seldom the one asked. Neither is supported in this version. certify warns when runs give
  exactly the same non-constant outcome vector more often than chance would (judged from how often each example's
  outcomes agree): one system in two comparisons, two systems (one deterministic system under two names), or a
  candidate and its incumbent. In a test, a cached baseline and a fixed-seed evaluator were each detected in about 9
  of 10 null searches, and both were warned about in every one; a reviewer's agent that submitted one deterministic
  system under two names, against a baseline whose outcomes were constant, was detected in 51 of 100 null searches
  before the check compared runs across systems. The check is exact repetition of a whole outcome vector, so a cache
  with a fresh measure beside it (a latency), or a deterministic evaluator whose only repeats are constant vectors,
  escapes it (protocol.md).

## References

- Bourgon, R., Gentleman, R. and Huber, W. (2010). Independent filtering increases detection power for
  high-throughput experiments. *PNAS* 107(21), 9546–9551.
- Hemerik, J. and Goeman, J. (2018). Exact testing with random permutations. *TEST* 27(4), 811–825.
- Westfall, P. H. and Young, S. S. (1993). *Resampling-Based Multiple Testing.* Wiley.
