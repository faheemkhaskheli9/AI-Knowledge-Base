---
title: Machine unlearning
category: concepts
tags: [unlearning, privacy, gdpr, right-to-be-forgotten, tofu, data-deletion, fine-tuning, compliance]
use_cases:
  - "remove a user's data, a licensed corpus or a leaked secret from a trained model"
  - "answer a deletion request for data that is already in model weights"
  - "evaluate whether an unlearning method actually worked, not just looks like it did"
  - "decide between unlearning, filtering at inference and retraining"
status: draft
last_verified: 2026-12-25
sources:
  - https://arxiv.org/abs/2401.06121
  - https://arxiv.org/html/2510.25117v1
  - https://arxiv.org/html/2503.01854v2
  - https://arxiv.org/html/2601.13264v1
---

# Machine unlearning

## Summary
Unlearning tries to make a trained model behave as if specific training data had
never been in its dataset, without retraining from scratch. The demand comes from
deletion rights, revoked licences, copyright claims and leaked secrets baked into
weights. The honest state of the field: methods reliably suppress the target
behaviour, rarely remove the information, and usually cost some general ability.
Treat unlearning as risk reduction with a measured trade-off, not as deletion.

## Key concepts
- **Forget set and retain set.** The data to remove, and the data whose behaviour
  must not change. Every method and every metric is defined against this split.
- **Two axes.** Methods are compared on *forget quality* and *model utility*
  together; a method that destroys the forget set by destroying the model is not
  a success. The TOFU benchmark was built around exactly this pairing.
- **Exact vs approximate.** Exact unlearning means retraining without the data
  (or training in shards so only one shard must be redone). Approximate
  unlearning edits the existing weights and gives no guarantee.
- **Where the edit happens.** Surveys group methods by training stage -
  training-time, post-training and inference-time - and by what they touch:
  data-centric, parameter-centric, architecture-centric and hybrid.
- **Suppression is not removal.** A model that refuses to say a fact may still
  encode it; relearning with a few examples, paraphrased prompts or quantization
  can bring it back.
- **Differential privacy is the preventive cousin:** it bounds what any single
  record can influence up front, instead of removing it later
  ([[federated-learning-and-differential-privacy]]).

## When to use / scenarios
- A data-subject deletion request covers records that were in a fine-tuning set.
- A data licence is revoked or a corpus turns out to be unusable.
- A secret, credential or piece of PII was memorised during training
  ([[pii-redaction-and-pseudonymization]]).
- A model memorised and reproduces a copyrighted passage verbatim.
- **Not** as the first line of defence. Prevention (filtering, deduplication,
  canary tests) is cheaper and far more reliable than unlearning after the fact.
- **Not** when retraining is affordable: for a small fine-tune, dropping the data
  and retraining is both cheaper and actually correct.

## Setup & code
The practical core is measurement, not the edit. Build the forget/retain split,
record a baseline, apply the method, then score both axes - and probe for
relearning. The example uses a tiny logistic-regression model so the dynamics are
visible; the same bookkeeping applies to an LLM fine-tune.

```python
"""Gradient-ascent unlearning on a toy model, scored on both axes."""
import numpy as np

rng = np.random.default_rng(0)
n, d = 400, 6
X = rng.normal(size=(n, d))
w_true = rng.normal(size=d)
y = (X @ w_true > 0).astype(float)
forget = np.zeros(n, dtype=bool)
forget[:20] = True                      # the records to remove


def fit(X, y, w, steps=400, lr=0.3, sign=1.0):
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        w = w + sign * lr * X.T @ (y - p) / len(X)
    return w


def accuracy(w, mask):
    return float((((X[mask] @ w) > 0).astype(float) == y[mask]).mean())


trained = fit(X, y, np.zeros(d))
retrained = fit(X[~forget], y[~forget], np.zeros(d))        # the gold standard
print(f"trained:   retain {accuracy(trained, ~forget):.2f}  forget {accuracy(trained, forget):.2f}")
print(f"retrained: retain {accuracy(retrained, ~forget):.2f}  forget {accuracy(retrained, forget):.2f}")

for steps in (20, 60, 200):
    # Gradient ASCENT on the forget set: push the loss up on those records only.
    unlearned = fit(X[forget], y[forget], trained.copy(), steps=steps, lr=0.3, sign=-1.0)
    # Relearning probe: a few steps on the forget data, as an attacker would.
    relearned = fit(X[forget], y[forget], unlearned.copy(), steps=10, lr=0.3)
    print(f"ascent {steps:3d} steps: retain {accuracy(unlearned, ~forget):.2f} "
          f"forget {accuracy(unlearned, forget):.2f} "
          f"-> after relearning probe {accuracy(relearned, forget):.2f}")
```

Run it and the trade-off is explicit: light ascent barely moves the forget set,
heavy ascent damages retained accuracy, and a short relearning run recovers much
of what was "forgotten". Any unlearning claim without a relearning probe and a
retrained-from-scratch reference is unverified.

## Choosing / trade-offs
- **Retrain vs unlearn:** retraining is the only method with a guarantee; use it
  whenever the training run is affordable or the data sits in a late fine-tuning
  stage you can repeat.
- **Weight edit vs inference-time filter:** a filter or system-prompt rule is
  reversible, cheap and auditable, but the information stays in the weights and a
  jailbreak can reach it.
- **Targeted vs broad forgetting:** removing one entity is tractable; removing a
  capability or a whole domain tends to cost general ability, because learning and
  unlearning are entangled - the TOFU authors found no baseline achieved effective
  unlearning, and later methods report better but still traded-off results.
- **Shard-and-retrain architectures** make exact deletion cheap at the cost of
  training ensembles and some accuracy.

## Gotchas
- Evaluating only on the exact forget prompts overstates success; paraphrases,
  translations and indirect questions often still work.
- Quantization, merging or further fine-tuning can undo an unlearning edit
  ([[model-merging]], [[quantization]]).
- Telling a regulator that data was "unlearned" is a factual claim. Keep the
  evidence: retrained reference, both metrics, relearning probes, dates.
- Unlearning the model does not touch backups, checkpoints, logs, caches or
  embeddings derived from the data. Deletion is a pipeline problem.
- Rarely-seen pretraining documents are what the right to be forgotten
  realistically bites on; large-scale pretraining removal is largely unsolved.
- Benchmarks such as TOFU use fictitious authors (200 synthetic profiles, 20
  question-answer pairs each, with forget sets of 1%, 5% and 10% of the authors)
  precisely so results are clean - your real data will be messier.

## Related
- [[federated-learning-and-differential-privacy]] - bounding each record's
  influence before training, instead of removing it afterwards.
- [[pii-redaction-and-pseudonymization]] - keeping the data out of the training
  set in the first place.
- [[ai-security-privacy-compliance]] - the deletion-request and retention duties
  that create this requirement.
- [[continual-learning]] - the mirror problem: forgetting you did not ask for.
- [[model-merging]] - weight-space edits that can reintroduce removed behaviour.

- See also (SE KB): deletion across every store, not only the model - https://github.com/faheemkhaskheli9/Software-Engineering-KnowledgeBase/blob/main/security/privacy-and-pii-handling.md

## References
- Maini et al., "TOFU: A Task of Fictitious Unlearning for LLMs" (ICLR 2024):
  https://arxiv.org/abs/2401.06121
- "A Survey on Unlearning in Large Language Models": https://arxiv.org/html/2510.25117v1
- "A Survey of Machine Unlearning in Large Language Models": https://arxiv.org/html/2503.01854v2
- "Unlearning in LLMs: Methods, Evaluation, and Open Challenges":
  https://arxiv.org/html/2601.13264v1
