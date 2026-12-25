---
title: Causal discovery
category: ml
tags: [causal-discovery, dag, pc-algorithm, ges, notears, structure-learning, causal-inference]
use_cases:
  - "propose a causal graph from observational data when no expert DAG exists"
  - "check or extend a hand-drawn DAG before using it for effect estimation"
  - "find plausible root causes among correlated monitoring signals"
  - "judge whether a published structure-learning result transfers to your data"
status: draft
last_verified: 2026-12-25
sources:
  - https://github.com/gcastle-hub/dataset
  - https://arxiv.org/pdf/2503.17037
  - https://arxiv.org/pdf/2604.10618
  - https://arxiv.org/pdf/2510.12503
---

# Causal discovery

## Summary
Causal inference needs a graph; causal discovery tries to learn one from data.
Constraint-based methods (PC) test conditional independencies, score-based methods
(GES) search graph space by a score, and continuous methods (NOTEARS) turn the
acyclicity requirement into a differentiable constraint. All of them recover a
*class* of graphs under assumptions you cannot test, so treat the output as a
hypothesis generator feeding expert review, not as the answer.

## Key concepts
- **What is identifiable.** From observational data alone you generally recover an
  equivalence class (a CPDAG), not a unique DAG: some edges stay undirected
  because several orientations imply the same independencies.
- **Core assumptions.** Causal sufficiency (no unmeasured common cause),
  faithfulness (no coincidental cancellations), i.i.d. sampling, and often a
  functional form. Hidden confounding breaks the usual algorithms; FCI-style
  methods relax it at the cost of weaker conclusions.
- **Three families.** PC: independence tests, typically Fisher's Z at a 0.05
  significance level for linear-Gaussian data. GES: greedy search over a score
  such as BIC. NOTEARS: continuous optimisation with an L1 penalty and a smooth
  acyclicity constraint.
- **Benchmarks disagree with each other.** On real alarm data published with the
  gCastle toolbox, PC scored higher F1 than GES and NOTEARS across the datasets;
  a synthetic-data benchmark found NOTEARS far ahead on the kind of data it was
  originally evaluated on. Metric definitions differ too: directed F1 understates
  PC, which returns a CPDAG rather than a DAG.
- **Misspecification matters more than the algorithm.** Work on differentiable
  discovery under misspecified scenarios shows performance degrading well before
  the assumptions are obviously violated.

## When to use / scenarios
- Root-cause analysis over many correlated telemetry or process signals, to
  shortlist candidate causes for a human to check ([[anomaly-detection]]).
- Science and engineering datasets where variables are measured but the mechanism
  is unknown.
- Validating or extending an expert DAG: run discovery, then discuss only the
  edges where algorithm and expert disagree.
- Feature triage before causal effect estimation ([[causal-inference-and-uplift]]).
- **Not** when you can run an experiment. A randomised test answers the question
  that discovery only guesses at ([[statistics-and-ab-testing]]).
- **Not** on time series without a method built for it (lagged dependencies and
  autocorrelation break the i.i.d. assumption).

## Setup & code
Libraries such as causal-learn and gCastle implement these algorithms; the value
of writing the skeleton phase yourself once is understanding what the output can
and cannot say. Below, the PC skeleton phase and orientation of a v-structure on
data generated from a known DAG.

```python
"""PC-style skeleton discovery with partial correlation, on a known graph."""
import itertools

import numpy as np

rng = np.random.default_rng(0)
n = 3000
# True DAG:  X -> Z <- Y ,  Z -> W   (X and Y independent; a collider at Z)
X = rng.normal(size=n)
Y = rng.normal(size=n)
Z = 0.8 * X + 0.9 * Y + rng.normal(0, 0.4, n)
W = 1.1 * Z + rng.normal(0, 0.4, n)
data = np.column_stack([X, Y, Z, W])
names = ["X", "Y", "Z", "W"]


def partial_corr(data, i, j, given):
    """Correlation of i and j after regressing out the conditioning set."""
    if not given:
        r = np.corrcoef(data[:, i], data[:, j])[0, 1]
    else:
        G = np.column_stack([np.ones(len(data)), data[:, list(given)]])
        resid = [data[:, k] - G @ np.linalg.lstsq(G, data[:, k], rcond=None)[0] for k in (i, j)]
        r = np.corrcoef(*resid)[0, 1]
    return r


def independent(data, i, j, given, alpha=0.05):
    """Fisher's z test for zero (partial) correlation."""
    r = np.clip(partial_corr(data, i, j, given), -0.999999, 0.999999)
    z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(len(data) - len(given) - 3)
    # Two-sided normal test without scipy: compare |z| to the 1 - alpha/2 quantile.
    return abs(z) < {0.05: 1.959964, 0.01: 2.575829}[alpha]


p = len(names)
adj = {(i, j) for i, j in itertools.combinations(range(p), 2)}
separating = {}
for size in range(0, p - 1):                      # grow the conditioning set
    for i, j in sorted(adj):
        others = [k for k in range(p) if k not in (i, j)]
        for given in itertools.combinations(others, size):
            if independent(data, i, j, given):
                adj.discard((i, j))
                separating[(i, j)] = set(given)
                break
print("skeleton:", sorted((names[i], names[j]) for i, j in adj))

# Orient colliders: for a non-adjacent pair i,j with common neighbour k not in
# their separating set, orient i -> k <- j.
for (i, j), sep in separating.items():
    common = {k for k in range(p) if ((min(i, k), max(i, k)) in adj
                                     and (min(j, k), max(j, k)) in adj)}
    for k in common - sep:
        print(f"collider: {names[i]} -> {names[k]} <- {names[j]}")
print("remaining edges stay undirected: the data cannot orient them")
```

The last line is the point: `Z -> W` is not orientable from these
independencies, so the honest output is an equivalence class.

## Choosing / trade-offs
- **PC vs GES:** PC is fast and transparent but sensitive to test errors, which
  cascade; GES scores whole graphs and handles weak dependencies better at higher
  cost. Both return equivalence classes.
- **NOTEARS and continuous methods:** scale to more variables and plug into
  gradient-based pipelines, but are sensitive to variable scaling and to
  misspecification; strong published results often come from the synthetic
  settings the method was designed on.
- **Sufficiency vs latent confounders:** FCI-type methods admit hidden common
  causes and return still weaker structures - correct, and often unsatisfying.
- **Algorithm choice vs data quality:** sample size, measurement error and
  selection bias dominate the ranking between methods.

## Gotchas
- Comparing numbers across papers is unreliable unless the metric (directed vs
  skeleton F1, equivalence-class handling) and hyperparameters match.
- Standardising variables changes continuous methods' results; some benchmarks
  are solvable from variance scale alone, which is why unit-free benchmark
  generators exist.
- An edge in the output is not an effect size. Estimate effects separately with a
  method that states its identification assumptions.
- Multiple testing: thousands of independence tests at alpha 0.05 produce
  confident nonsense. Control it, or validate on held-out data.
- Discovery on aggregated data (daily averages, regional totals) can invert
  relationships present in the raw units.
- Never present a discovered graph to stakeholders without the assumption list and
  the undirected edges shown as undirected.

## Related
- [[causal-inference-and-uplift]] - what to do once you have a graph.
- [[probabilistic-graphical-models]] - the graph and independence machinery.
- [[statistics-and-ab-testing]] - the experiment that beats discovery when
  available.
- [[graph-ml-for-fraud]] - a different use of graph structure on the same kind of
  tabular data.
- [[anomaly-detection]] - the monitoring context where root-cause questions arise.

## References
- gCastle benchmark datasets and results: https://github.com/gcastle-hub/dataset
- "Unitless Unrestricted Markov-Consistent SCM Generation: Better Benchmark
  Datasets for Causal Discovery": https://arxiv.org/pdf/2503.17037
- "A comprehensive study on causal discovery between degradation paths":
  https://arxiv.org/pdf/2604.10618
- "The Robustness of Differentiable Causal Discovery in Misspecified Scenarios":
  https://arxiv.org/pdf/2510.12503
