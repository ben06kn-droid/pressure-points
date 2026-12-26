# Reading a result

[Back to the README](../README.md)

## What the quickstarts print

`quickstart.py` runs a scripted analyst on 100 synthetic comparisons where nothing changed and 10 where version B is
better on one kind of task. It prints how many of each were detected. The promise is about the first kind: about 5
in 100, give or take a few. With the shipped seeds it prints 5 of 100 and 10 of 10. It then prints one example
result from each group. The first looks like this:

```
change detected: no (p = 0.75, 19 twins; the smallest possible p is 0.05)
the agent's finding (a description, not certified): latency higher (difficulty=hard); the agent's note: ...
agent calls: 5 of 40 that 20 separate sessions would make (12.5%)
SETTINGS: the seed was passed in, so the result holds only if the agent could not know it (leave seed out for a fresh secret one)
twins on the shared path: 16 of 19; the real session stayed on it; silent divergences: 0
```

The SETTINGS line is there because the quickstarts pass explicit seeds, so their counts repeat; the scripted
analyst cannot read them. With a model agent, leave the seed out.

`quickstart_search.py` does the same for a scripted hill-climber: 10 searches over toy systems where no variant is
better and 10 where variant 3 is. It prints 0 of 10 and 9 of 10, and a sample result from each group like the one
above, with a "runs of your systems" line. The "agent calls" total adds up each session's own length, in a table or a
search, so it need not be a multiple of K + 1.

## The summary, line by line

- **change detected** is the test: p ≤ 0.05 and the real finding's score above zero. p is the real session's rank
  among its twins, p = (1 + the number of twins scoring at least as high) / (K + 1); ties count against the real
  session, and a session with no finding has p = 1. When most sessions freeze the same finding, p can be large even
  though they all agree: what is ranked is the score, not the choice.
- **the agent's finding** is what the agent froze, with its own note. It is a description, printed whether or not a
  change was detected.
- **agent calls** are the calls made, against what the real session and its twins would make as separate sessions.
  On a rerun from a log the line adds how many replies were replayed from it.
- **twins on the shared path** saw exactly what the shared path showed; the others **strayed** (one of their numbers
  cleared its bar). The line also says whether the real session left the shared path. When something changed it
  usually does, but not always: if every session freezes the same finding, the real data can still score above the
  twins with the real session on the shared path, and that detection is just as valid.
- **silent divergences** count twins that saw different text without any number clearing. This should always be 0;
  anything else is a bug in the package, so please report it.
- **runs of your systems** (in a search) are the runs of `run` made, against what separate searches would make.
- **SETTINGS** lines appear when the options make a detection impossible (too few twins for alpha), leave the agent
  no looks, or when you passed a seed yourself (the result then holds only if the agent could not know it).
- **WARNING** lines appear when the real session's agent made invalid replies, its programs failed, its evaluations
  were refused, it ran out of replies, or its finding has no usable values on its slice. A session that ends this way without a finding reads as "no change", so check the warning before reading
  the result as a null; an agent can also recover and freeze a finding, and the result then stands as usual. The
  real session's whole transcript is in `result.record["real_transcript"]` (its first line is the task, with every
  row's metadata; the session starts on the second). Per-session counts, including each session's invalid replies
  and failed programs, are in `result.record["sessions"]` (the real session first).

In code: `result.change_detected`, `result.p`, `result.score` (the real finding's t, signed by its direction), `result.twin_scores`,
`result.finding` (a dict), `result.description` (the finding as text, with the agent's note), `result.calls`, `result.full_rerun_calls`, and in a search
`result.runs` and `result.full_rerun_runs`. With no finding, `finding` and `score` are None and the session scores
−inf for ranking (so do twins with no finding). A finding whose slice has no usable values has `score` equal to the
float −inf, p = 1, and a warning; a slice whose differences are all equal and nonzero scores ±inf. `result.record` holds everything; `result.to_json()` returns it as a JSON
string, with ±inf written as `"inf"` and `"-inf"` (JSON has no infinity). `result.record["real_transcript"]` is one string: the real session's whole context, line by line.
