---
title: Offline reinforcement learning
category: concepts
tags: [offline-rl, batch-rl, cql, iql, d4rl, off-policy-evaluation, logged-data, recommendations]
use_cases:
  - "learn a policy from logged decisions when you cannot explore in production"
  - "pick between behaviour cloning, CQL and IQL for a logged dataset"
  - "estimate how a learned policy would perform before letting it act"
  - "decide whether your logged data can support RL at all"
status: draft
last_verified: 2026-12-25
sources:
  - https://ar5iv.arxiv.org/html/2004.07219
  - https://arxiv.org/pdf/2210.07105
  - https://arxiv.org/pdf/2306.00972
  - https://research.google/blog/tackling-open-challenges-in-offline-reinforcement-learning/
---

# Offline reinforcement learning

## Summary
Offline (batch) RL learns a policy from a fixed dataset of logged interactions,
with no environment to explore. That fits the common industrial case - you have
years of logged decisions and outcomes and cannot experiment on customers,
patients or machines. The central difficulty is that the learner will happily
prefer actions the data never took, and nothing in the data can contradict it, so
every practical method constrains the policy toward the behaviour that generated
the data.

## Key concepts
- **Distribution shift on actions.** Q-learning bootstraps from values of actions
  never observed; those values are extrapolated and usually over-optimistic. This
  single failure mode explains most of the field's design choices.
- **Pessimism.** CQL learns a lower bound on expected return, pushing down values
  of unseen actions. IQL avoids querying out-of-distribution actions altogether by
  fitting the value function with expectile regression.
- **Behaviour policy and coverage.** You can only evaluate, and realistically only
  improve on, actions the logging policy sometimes took. Record propensities.
- **Off-policy evaluation (OPE).** Importance sampling, doubly robust estimators
  and fitted Q evaluation give a pre-deployment estimate. They are noisy, and
  high-variance when the new policy diverges from the logged one.
- **Benchmarks.** D4RL was built around setups resembling practical ones - partial
  observability, passively logged data, human demonstrations. Reported rankings
  conflict: CQL leads on AntMaze, Kitchen and most Adroit tasks in its own paper;
  IQL is reported as consistently strongest on AntMaze with long-delayed rewards;
  a tuned CQL variant beats IQL by a wide margin on gym locomotion in another
  benchmark study; a single-file reimplementation library finds ReBRAC, IQL and
  AWAC the most competitive baselines on average.
- **Implementation detail dominates.** The spread between reimplementations of one
  algorithm often exceeds the spread between algorithms.

## When to use / scenarios
- Logged recommendation, pricing, treatment or routing decisions with an outcome
  per decision and no safe way to explore ([[recommender-systems]]).
- Robotics or industrial control with recorded teleoperation or operator logs,
  where a real-robot study showed existing methods evaluated on thousands of
  trajectories collected over hundreds of robot hours.
- Warm-starting a policy before careful online exploration
  ([[multi-armed-bandits]]).
- **Not** when a contextual bandit suffices: if actions do not affect future
  state, bandits are simpler, better understood and easier to evaluate.
- **Not** when the logged policy is near-deterministic: with no action diversity,
  nothing can be learned beyond imitation.

## Setup & code
Before any algorithm, check whether the dataset supports learning: action
coverage, reward sparsity, and how far a candidate policy drifts from the logging
policy. The example builds that check and a weighted off-policy estimate.

```python
"""Can this logged dataset support offline RL? Coverage, drift and an OPE estimate."""
import numpy as np

rng = np.random.default_rng(0)
n, n_actions = 5000, 4
context = rng.integers(0, 3, n)
# Logging policy: mostly action 0, some exploration. Propensities are LOGGED, not guessed.
probs = np.array([0.70, 0.15, 0.10, 0.05])
action = rng.choice(n_actions, size=n, p=probs)
propensity = probs[action]
true_value = np.array([[1.0, 2.0, 0.5, 0.2], [0.4, 0.6, 2.2, 0.3], [1.5, 0.3, 0.4, 2.0]])
reward = rng.normal(true_value[context, action], 0.5)

counts = np.bincount(action, minlength=n_actions)
print("action coverage:", (counts / n).round(3), "| min support:", counts.min())

# A candidate policy: greedy on a per-context mean estimate from the logged data.
means = np.array([[reward[(context == c) & (action == a)].mean() for a in range(n_actions)]
                  for c in range(3)])
target_action = means.argmax(axis=1)
print("logged-greedy policy per context:", target_action, "(true best:", true_value.argmax(axis=1), ")")

# Inverse-propensity and self-normalised estimates of the new policy's value.
match = action == target_action[context]
weights = np.where(match, 1.0 / propensity, 0.0)
ips = (weights * reward).mean()
snips = (weights * reward).sum() / weights.sum()
ess = weights.sum() ** 2 / (weights ** 2).sum()          # effective sample size
print(f"logged policy value {reward.mean():.3f}")
print(f"IPS {ips:.3f} | self-normalised {snips:.3f} | effective sample size {ess:.0f} of {n}")
print("drift: fraction of logged steps the new policy agrees with:", round(match.mean(), 3))
if ess < 0.1 * n:
    print("WARNING: too few effective samples - this estimate cannot support a deployment decision")
```

A low effective sample size is the signal to stop: constrain the policy closer to
the logged behaviour, or collect exploration data under a safe randomised policy
before trying again.

## Choosing / trade-offs
- **Behaviour cloning first.** It is the baseline that must be beaten, and on
  high-quality expert data it often wins outright.
- **CQL vs IQL:** CQL's explicit pessimism is strong where the data is poor but
  has a sensitive conservatism coefficient; IQL avoids out-of-distribution queries
  and is generally the more robust default across tasks. Published rankings flip
  with tuning, so test both on your data.
- **Offline-only vs offline-then-online:** a short, guarded online phase resolves
  most of what OPE cannot, at the cost of real exposure.
- **Model-based offline RL** can extract more from small datasets while adding a
  learned dynamics model that can be confidently wrong ([[world-models]]).
- **Horizon:** long horizons make importance weights explode; shorter effective
  horizons (discounting, hierarchical actions) make evaluation tractable.

## Gotchas
- Evaluating by replaying logs and scoring agreement with the logged action
  measures imitation, not improvement.
- Propensities reconstructed after the fact are usually wrong; log them at
  decision time or lose the ability to evaluate ([[experiment-tracking]]).
- Reward shaping leaks: if the logged reward was computed with information not
  available at decision time, the policy learns the leak
  ([[data-leakage-and-validation-splits]]).
- Benchmark scores do not transfer. Normalised D4RL returns say nothing about your
  domain's data quality.
- Deployment changes the data-generating process, so the next dataset is
  correlated with your policy's mistakes ([[online-learning-and-concept-drift]]).
- Safety constraints must be enforced outside the policy, as hard rules; a reward
  penalty is not a guarantee ([[guardrails-and-safety]]).

## Related
- [[reinforcement-learning]] - the online setting and the vocabulary.
- [[reliable-reinforcement-learning-evaluation]] - how to compare RL results
  without fooling yourself.
- [[multi-armed-bandits]] - the simpler alternative when actions do not change
  state.
- [[causal-inference-and-uplift]] - off-policy evaluation seen as an effect
  estimation problem.
- [[recommender-systems]] - the most common industrial source of logged decisions.
- [[world-models]] - learned dynamics for model-based offline RL.

## References
- Fu et al., "D4RL: Datasets for Deep Data-Driven Reinforcement Learning":
  https://ar5iv.arxiv.org/html/2004.07219
- "CORL: Research-oriented Deep Offline Reinforcement Learning Library":
  https://arxiv.org/pdf/2210.07105
- "Improving and Benchmarking Offline Reinforcement Learning Algorithms":
  https://arxiv.org/pdf/2306.00972
- Google Research, "Tackling Open Challenges in Offline Reinforcement Learning":
  https://research.google/blog/tackling-open-challenges-in-offline-reinforcement-learning/
