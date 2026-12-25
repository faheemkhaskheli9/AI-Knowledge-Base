---
title: Fairness and bias in machine learning
category: ml
tags: [fairness, bias, demographic-parity, equalized-odds, auditing, slices, compliance, ethics]
use_cases:
  - "audit a model for different error rates between groups before it ships"
  - "choose a fairness metric that matches the harm the decision can cause"
  - "mitigate a measured disparity without destroying utility"
  - "answer a regulator or customer asking whether a model discriminates"
status: draft
last_verified: 2026-12-25
sources:
  - https://arxiv.org/pdf/2208.12606
  - https://arxiv.org/pdf/2609.26955
  - https://arxiv.org/pdf/1909.11869
---

# Fairness and bias in machine learning

## Summary
"Is this model fair?" is not one question. The common statistical definitions -
equal positive rates, equal error rates, equal precision - conflict
mathematically, so a model cannot satisfy all of them at once except in
degenerate cases. The work is therefore to pick the definition that matches the
harm the decision causes, measure it on real slices, report it alongside utility,
and keep measuring after deployment.

## Key concepts
- **Demographic parity:** equal rates of positive prediction across groups.
  Criticised because it can be satisfied by randomising decisions for one group
  while predicting properly for another.
- **Equalized odds:** equal true-positive and false-positive rates across groups,
  i.e. prediction independent of group given the true label.
- **Predictive rate parity:** equal precision across groups.
- **The impossibility result.** For binary classification, equalising these
  metrics simultaneously is only exactly satisfiable with a perfect predictor or
  equal outcome prevalence across groups (Chouldechova; Kleinberg et al.). Any
  claim to satisfy all of them is a claim about your data, not your model.
- **Relaxations.** Work on "approximate" fairness allows small margins between
  metrics, trading exactness for feasibility.
- **Report several metrics together.** Recent evaluations report demographic
  parity difference and equalized odds difference side by side, because a single
  number hides the trade-off.
- **Bias is not only statistical.** Sampling, labelling, proxy features and
  feedback loops each create disparity; so does the deployment context. The
  academic field itself is divided over what "fairness" names.

## When to use / scenarios
- Any model whose output affects a person's access to money, work, housing,
  healthcare, education or liberty ([[hr-and-recruiting]], [[insurance]],
  [[finance]]).
- Before launch, as a gate, and periodically afterwards.
- When a slice-level evaluation shows a subgroup with much worse accuracy, even
  without a protected attribute in the features.
- When answering a regulator, auditor or enterprise customer
  ([[ai-regulation-checklist]]).
- **Not** as a one-off metric on a dashboard: a number without a decision rule
  attached changes nothing.

## Setup & code
Measure first. Compute group rates, the disparities, and the utility cost of each
candidate fix, then choose explicitly. The following uses only the confusion
counts per group, so it works for any model, including an LLM classifier.

```python
"""Group fairness metrics from per-group predictions, and the cost of a fix."""
import numpy as np

rng = np.random.default_rng(0)
n = 4000
group = rng.choice(["A", "B"], size=n, p=[0.75, 0.25])
base = np.where(group == "A", 0.45, 0.30)                 # different prevalence
y = rng.binomial(1, base)
# A model that is slightly worse on the smaller group, as under-represented data tends to be.
score = np.clip(y * 0.6 + rng.normal(0.2, 0.25, n) - (group == "B") * 0.07, 0, 1)


def report(y, score, group, threshold):
    pred = score >= threshold
    rows = {}
    for g in np.unique(group):
        m = group == g
        pos, neg = (y[m] == 1), (y[m] == 0)
        rows[g] = {
            "selection_rate": pred[m].mean(),
            "tpr": pred[m][pos].mean() if pos.any() else float("nan"),
            "fpr": pred[m][neg].mean() if neg.any() else float("nan"),
            "precision": y[m][pred[m]].mean() if pred[m].any() else float("nan"),
        }
    a, b = rows.values()
    return rows, {
        "demographic_parity_difference": abs(a["selection_rate"] - b["selection_rate"]),
        "equalized_odds_difference": max(abs(a["tpr"] - b["tpr"]), abs(a["fpr"] - b["fpr"])),
        "predictive_rate_difference": abs(a["precision"] - b["precision"]),
        "accuracy": float(((score >= threshold) == (y == 1)).mean()),
    }


rows, gaps = report(y, score, group, 0.5)
for g, r in rows.items():
    print(g, {k: round(v, 3) for k, v in r.items()})
print({k: round(v, 3) for k, v in gaps.items()})

# A group-specific threshold closes the selection-rate gap. Note what it costs,
# and that equalising one metric moves the others: that is the impossibility result.
print("\nthreshold B  dp_gap  eo_gap  prate_gap  accuracy")
for t_b in (0.50, 0.46, 0.43, 0.40):
    adjusted = np.where(group == "B", score + (0.5 - t_b), score)
    _, g2 = report(y, adjusted, group, 0.5)
    print(f"{t_b:9.2f} {g2['demographic_parity_difference']:7.3f} "
          f"{g2['equalized_odds_difference']:7.3f} {g2['predictive_rate_difference']:9.3f} "
          f"{g2['accuracy']:9.3f}")
```

Note that group-specific thresholds are themselves legally fraught in some
jurisdictions; the arithmetic tells you the trade-off, not whether you may use it.

## Choosing / trade-offs
- **Which metric:** equalized odds when a false negative or false positive harms
  the individual (screening, fraud, diagnosis); demographic parity when the
  concern is access to an opportunity and base rates are themselves suspect;
  precision parity when the output is a score others act on.
- **Pre-, in- or post-processing:** reweighting or re-sampling data; constrained
  training; adjusting thresholds afterwards. Post-processing is easiest to audit
  and the most visible as differential treatment. Cross-domain evaluations find
  post-processing constraints sometimes help and sometimes harm, so measure on
  your data rather than assuming.
- **Fairness vs accuracy:** usually a real trade-off, sometimes not - a disparity
  caused by too little data for a group is fixed by collecting more, which helps
  both.
- **Aggregate vs intersectional:** gaps often appear only at intersections, where
  samples are small and estimates noisy. Report confidence intervals.

## Gotchas
- Removing the protected attribute does not remove the bias; proxies remain
  ([[feature-selection]]).
- Tiny slices produce wild metric swings. Compute intervals before acting on a gap.
- Optimising a fairness metric on the test set is overfitting with better PR.
- Deployment feedback loops amplify disparity: fewer approvals for a group means
  less data about that group next cycle ([[online-learning-and-concept-drift]]).
- A fair model inside an unfair process is still an unfair process. Audit the
  decision, including the human override.
- Collecting protected attributes to measure fairness has its own legal and
  privacy constraints ([[ai-security-privacy-compliance]]).

## Related
- [[model-evaluation-and-metrics]] - slice-level evaluation this extends.
- [[imbalanced-data]] - why the smaller group is usually the worse-served one.
- [[model-interpretability]] - finding which features drive a disparity.
- [[causal-inference-and-uplift]] - the causal framing of discrimination claims.
- [[model-and-dataset-documentation]] - where the audit result is recorded.
- [[ai-regulation-checklist]] - the obligations attached to these decisions.

## References
- "Pushing the limits of fairness impossibility: Who's the fairest of them all?":
  https://arxiv.org/pdf/2208.12606
- "When Post-Processing Fairness Constraints Help and When They Harm: Evidence
  from Eight Cross-Domain Evaluations": https://arxiv.org/pdf/2609.26955
- "This Thing Called Fairness: Disciplinary Confusion Realizing a Value in
  Technology": https://arxiv.org/pdf/1909.11869
