# Questions

[Back to the README](../README.md)

**1. When does `certify` beat a fixed list or a holdout?**
When you can't write down in advance what to test, and you can't spare data for a holdout. If you can list the tests,
use `pp.fixed_list`: in our own comparison it found a change hitting a tenth of the tasks in 95 of 100 tables,
against 6 for `certify` with a scripted analyst. If data are cheap, let the agent explore half the rows and test its
finding on the other half. More: [results.md](results.md#this-package-v010).

**2. How would I handle one training run scored on thousands of examples?**
Don't use the examples as rows. They all share that one run's training luck, so two identical recipes look
different: 46 of 100 false detections in a simulation, against 7 with one training run per row. Make each row a
separate run of the whole pipeline, training included. `pp.plan` tells you whether you have enough rows. More:
[theory.md, section 5](theory.md#5-search-mode).

**3. How do I certify the winner and the size of its gain?**
`certify` doesn't. A detection says some proposed system differs from the baseline, not which one or by how much. Run
the winner and the baseline again on fresh examples and give the scores to `pp.compare`, which returns the
difference and its p-value. The runs the agent searched can't also test its choice. More:
[functions.md](functions.md).

**4. Isn't this just a permutation test?**
The guarantee is one, yes. What gets permuted is different: not the agent's final finding, which it chose after
looking, but its whole search, rerun on relabelled copies. What's new is the cost. The reruns share the agent's
replies, so the check costs a fraction of running the agent again. More:
[theory.md, section 3](theory.md#3-why-the-view-filter-exists-cost-not-validity).

**5. What does Agent-Agnostic Inference leave for this to add?**
That method reruns the whole agent on re-randomised data, with a sequential version that needs fewer runs. This
package makes each rerun cheap by sharing the agent's replies, and adds a search mode and a sandbox for the agent's
programs. The two costs haven't been compared directly. More: [Prior work](../README.md#prior-work).

**6. How would returns be flipped when volatility clusters, returns are skewed and markets drift?**
Each day is flipped whole, so the test is exact when a day is as likely with every sign reversed. Volatility
clustering alone is fine, because a flip keeps each day's size, as long as a day's size doesn't depend on earlier
signs. Drift and skew break it: drift makes a long position look like an edge. A validity test on real returns is
planned, and until then a detection on real data holds only under that assumption. More:
[finance.md](finance.md#the-assumption-and-where-markets-bend-it).

**7. How do I handle many searches on the same data?**
Each call is one test at 5%, so several calls need a correction: with m calls, test each at 5% divided by m. That
takes more twins, since the smallest possible p is 1/(K + 1); ten calls need 199. The agent must carry nothing from
one call to the next. More: [theory.md, section 2](theory.md#2-the-claim).

**8. What happens with deterministic evaluation?**
It isn't supported yet. With fixed outputs the question becomes "are these two systems identical", and cached runs
break the test the way a shared baseline does. `certify` warns when runs repeat more than chance would allow, but it
can't catch every cache, so make each run fresh and random. More:
[theory.md, section 6](theory.md#6-what-the-argument-assumes-in-practice).
