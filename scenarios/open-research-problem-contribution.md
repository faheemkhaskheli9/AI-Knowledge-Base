---
title: Contributing to an open research problem (picking one and scoring it)
category: scenarios
tags: [research, open-problems, benchmarks, evaluation, reproducibility, problem-selection, low-resource, solo-research]
use_cases:
  - "pick an open AI research problem one person can actually contribute to"
  - "turn a broad problem like 'reliable agents' into something measurable"
  - "decide whether a reported improvement on a benchmark is real"
  - "judge whether a problem is blocked by method, engineering, data or money"
status: draft
last_verified: 2026-12-24
sources:
  - https://github.com/faheemkhaskheli9/Global-Problem-Inventory
  - https://arxiv.org/abs/2310.06770
  - https://arxiv.org/abs/2009.03300
  - https://arxiv.org/abs/2311.09783
  - https://www.claymath.org/millennium-problems/
---

# Contributing to an open research problem (picking one and scoring it)

## Summary
Most "open problems" are too broad to work on: *reliable agents*, *learning from
limited data*, *scientific reproducibility*. This topic is the step before any
modelling — turning one of them into a bounded question with a public benchmark,
a baseline and an acceptance test, so the work produces a result that someone
else can check. It is aimed at one person with a laptop and no lab, which rules
most candidate problems out and is the point.

## Key concepts
- **Feasibility is not importance.** A problem needing a wet lab or a fab is not
  less important, it is differently blocked. Rank candidates by what *you* can
  move, and say that is what the ranking means.
- **The blocker type decides the work.** Scientific (method unknown),
  engineering (method known, not built), economic (cost blocks use), data
  (missing, noisy or unlicensed), institutional (no shared venue or licence).
  Only the middle three are usually solo-sized.
- **A problem without a benchmark is not yet a project.** Either an existing
  public dataset and protocol, or a protocol you write out before running
  anything, with no results claimed until then.
- **Scale, state of the art, handle, blocker.** Four facts, each with a source
  and a date, are enough to decide whether to start. Collect them before coding.
- **A negative result counts.** "This published number did not reproduce" is a
  contribution; plan the write-up for that outcome too.

## When to use / scenarios
- You want to do research rather than ship a feature, and need to choose what.
- A broad goal ("improve agent reliability") has to become a measurable task.
- You are checking whether an area is already crowded before investing months.
- A low-resource language, domain or population is underserved and you want the
  gap stated in numbers rather than asserted.
- **Not for** product work with a deadline: there, pick the approach from
  [[scenario-chooser]] and evaluate against your own data instead.

## Setup & code
No framework. The one piece of machinery worth having early is a check on
whether a difference between two systems is real, before claiming an
improvement. Stdlib bootstrap over per-item scores:

```python
import random, statistics

def bootstrap_diff(a, b, runs=10000, seed=0):
    """95% CI for mean(b) - mean(a) over paired per-item scores."""
    assert len(a) == len(b) and len(a) > 1
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(runs):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(statistics.fmean(b[i] - a[i] for i in idx))
    diffs.sort()
    return diffs[int(0.025 * runs)], diffs[int(0.975 * runs)]

# 200 items, baseline right 60% of the time, candidate 64%
rng = random.Random(1)
base = [1 if rng.random() < 0.60 else 0 for _ in range(200)]
cand = [1 if rng.random() < 0.64 else 0 for _ in range(200)]
lo, hi = bootstrap_diff(base, cand)
print(f"diff 95% CI: [{lo:+.3f}, {hi:+.3f}]  significant: {lo > 0 or hi < 0}")
```

On 200 items a four-point gain is usually not separable from noise: the interval
straddles zero. That result is the argument for a bigger eval set, or for
reporting the gap as unresolved.

## Choosing / trade-offs
- **Existing benchmark vs a new protocol.** Existing means comparability and a
  contamination risk; new means no comparison and nobody to argue with. Prefer
  existing, and write the protocol only where none covers the task.
- **Reproduce vs extend.** Reproducing a published number is cheaper, has a
  clear pass/fail, and is publishable when it fails. Extending needs a baseline
  you trust first.
- **Breadth vs defensibility.** One task measured properly beats five measured
  loosely; a result nobody can check is not a result.
- **Public leaderboard vs private set.** The leaderboard gives a reference point
  and leaks into training data over time. Keep some items back.

## Gotchas
- **Priority labels are not importance rankings.** If a list orders problems by
  solo feasibility, say so wherever the order appears, or readers will read it
  as a claim about what matters.
- **A lab-condition number is not a field number.** Crop-disease accuracy on
  clean leaf photos, manipulation success in simulation, a model's benchmark
  score versus deployment — always state which setting produced the figure.
- **"No data found" is a finding.** Writing it beats filling the line with a
  market-size figure that measures something else.
- **Self-reported and third-party numbers differ.** Label company-published
  results as self-reported; they are selected, and often on a chosen subset.
- **Benchmarks saturate and leak.** Check publication date against the model's
  training cut-off before believing a gain (see [[reading-ai-benchmarks]]).
- **A proof or claim announced is not a claim accepted.** Clay still lists the
  Riemann hypothesis, Navier-Stokes and Birch-Swinnerton-Dyer as active
  problems; record announcements as announcements.

## Related
- [[neuroai-brain-alignment]] - test neuroscience-inspired mechanisms against independent evidence.
- [[agi-capability-evaluation]] - measure generalization and adaptation on held-out tasks.
- [[autonomous-scientific-discovery]] - turn a research question into an audited agent-driven experiment.
- [[reading-ai-benchmarks]] - what a benchmark number means and when to distrust it.
- [[llm-evaluation]] - building the eval set once the problem is bounded.
- [[agent-evaluation]] - task-success and trajectory scoring for agent problems.
- [[lm-evaluation-harness-and-lighteval]] - reproducing a published score on your own hardware.
- [[scenario-chooser]] - for product work, where this topic does not apply.

## References
- Global Problem Inventory, a worked example of a cross-domain problem list with
  explicit feasibility priorities: https://github.com/faheemkhaskheli9/Global-Problem-Inventory
- SWE-bench, an example of a benchmark built from real tasks: https://arxiv.org/abs/2310.06770
- MMLU, and what a saturating benchmark looks like: https://arxiv.org/abs/2009.03300
- Benchmark contamination detection: https://arxiv.org/abs/2311.09783
- Clay Millennium Prize problems, for the difference between announced and
  accepted: https://www.claymath.org/millennium-problems/
