# Backtests and trading signals

[Back to the README](../README.md)

## How the test reads for a backtest

- **Rows are days.** Each row is one trading day in time order. Each column is a candidate's daily P&L against zero
  (or against a benchmark fixed in advance): the "difference" that `pp.Table` expects.
- **The null hypothesis:** each day's row is as likely to have come with every sign flipped. A relabelled copy (a
  twin) therefore flips the sign of each whole row by a secret fair coin; every column on that day flips together,
  which keeps the correlation between candidates.
- **When symmetric returns give that null, and when not.** Flipping one day's returns flips that day's P&L row
  exactly when each candidate's position for the next day depends on that day's returns through an odd function
  (a one-day reversal, say), times anything that does not depend on signs (volatility, size). Lookbacks of several
  days, betas estimated from signed returns, or costs on turnover break this: a flip then changes the rows' sizes,
  and the table's null is an assumption of its own. The program-based mode planned below flips the returns and
  recomputes every P&L, which needs only symmetric returns.
- **Row metadata must not depend on signs.** Regimes from volatility or the calendar are fine; a trend regime built
  from signed returns tells the agent which way each day went.
- **The agent explores as usual.** It finishes by freezing a finding (a column, a slice of days, a direction) or by
  declining. The finding's score is its signed t over the slice. The p-value is its rank among the twins' scores
  ([theory.md](theory.md)).
- **A detection says that something in the table is not symmetric about zero.** As everywhere in this package, it
  does not certify the agent's finding. To check one signal, test it on days the agent never saw.

## Evidence so far: the research harness, on synthetic market panels

This evidence comes from the earlier research code, not from this package. There the panel held asset returns (rows
days, columns assets), the twins flipped each day's sign across all assets, and the agent wrote signal programs whose
score was the t of a book. The panels are the author's own synthetic data. The runs used Claude Opus 5.5, 405 runs,
each a real session and 99 twins (J = 199, 0.25 bits, about 4.5 agent replies a session).

- **The first 105 runs** made 3.0% (55 null runs) and 3.2% (50 runs with a planted effect) of a full rerun's model
  calls. Those figures leave out three runs hit by a harness bug; counting them, 6.6% and 5.2%. Twins strayed at 4.9%
  and 4.1% (8.3% and 6.1% counting the three).
- **300 further null runs** made 2.4% of a full rerun's calls, and 3.5% of twins strayed.
- **For comparison,** this package's scripted table analyst with the same 99 twins made 8.4%. The difference is
  straying: the model's twins strayed far less than the scripted analyst's 15%.
- **Caveats:** synthetic panels, one model, and figures that describe cost. Details:
  [results.md](results.md#the-research-harness-this-package-was-cut-from).

## The assumption, and where markets bend it

- **With columns of the kind above, the test is exact when returns are symmetric under the null.** Real returns are
  not quite. A drift (an average return above zero) makes a long position look like an edge. Skew makes one sign of a
  day more likely than the other.
- **What this means in practice:** a detection may reflect drift or skew rather than a signal. Scoring P&L net of a
  benchmark fixed in advance reduces the drift's effect. How much it reduces, and what skew does, is what the planned
  test is for.
- **A validity test of the sign flip on real returns is planned.** Until it reports, read a detection on real data
  as conditional on this assumption.

## Status

- **Table mode works today** for P&L columns of the kind described above. Pass them to `pp.certify`.
- **To be ported:** the research harness's program-based search, in which the agent writes a signal program scored
  as the t of a book.
- **Planned:** a worked returns example on synthetic panels.

The rerun principle behind the test is from *The Observable Garden* (Ben Knaster), SSRN 7616559:
<https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7616559>.
