---
title: Multi-agent reinforcement learning
category: concepts
tags: [marl, ctde, qmix, mappo, smac, cooperative, self-play, non-stationarity]
use_cases:
  - "train several agents that must cooperate with only local observations"
  - "decide between independent learners, value factorization and a centralized critic"
  - "diagnose training that collapses because every agent's environment is changing"
  - "judge a MARL benchmark result before trusting it"
status: draft
last_verified: 2026-12-25
sources:
  - https://arxiv.org/pdf/1902.04043
  - https://arxiv.org/pdf/2103.01955v4.pdf
  - https://arxiv.org/pdf/2011.09533.pdf
  - https://arxiv.org/pdf/2006.07869.pdf
---

# Multi-agent reinforcement learning

## Summary
Multi-agent RL trains several policies that act in a shared environment: traffic
lights on a corridor, warehouse robots, bidders, players on a team. The new
problem is non-stationarity - from any one agent's view the environment keeps
changing because the others are learning too - plus credit assignment across
agents from a shared reward. The dominant answer is centralized training with
decentralized execution (CTDE): use privileged information while training,
condition the deployed policies only on what each agent can observe.

## Key concepts
- **CTDE.** Training may share other agents' observations or the true state, while
  learned policies are conditioned on local observations at execution time.
- **Independent learners (IQL, IPPO).** Each agent learns alone, treating others
  as part of the environment. Simple, surprisingly strong: IPPO has been reported
  to substantially outperform MAPPO on several hard StarCraft maps.
- **Value factorization (VDN, QMIX).** Decompose a joint value into per-agent
  terms; QMIX extends the additive decomposition to monotonic mixing networks, so
  a greedy joint action is consistent with per-agent greedy actions.
- **Centralized critic (MAPPO, MADDPG).** PPO or DDPG with a value function
  conditioned on the full state, or on concatenated agent observations when no
  state is available.
- **Cooperative vs competitive vs mixed.** Shared reward, zero-sum or general-sum
  change everything: self-play and population-based training belong to the
  competitive side.
- **Benchmarks and their limits.** SMAC replaced one-off toy problems as the
  standard cooperative testbed and is near saturation, with algorithms reaching
  near-perfect scores; SMACv2 procedurally generates scenarios so agents must
  generalise to unseen settings.

## When to use / scenarios
- Decentralised control where each unit sees only part of the world: traffic
  signals, warehouse fleets, energy and grid dispatch, drone teams.
- Market and auction simulation, where other participants also adapt.
- Robotics teams with communication limits ([[vision-language-action-models]] for
  the perception-to-action side).
- Game and simulation AI needing coordinated behaviour ([[mcts-from-scratch]] for
  the planning alternative).
- **Not** when a single controller can see everything and act centrally: one
  policy over the joint action space is simpler and usually better.
- **Not** when agents do not interact. Train one policy and copy it.

## Setup & code
Frameworks implement these algorithms; the thing worth building once is the
smallest environment where coordination is *required*, so you can see
non-stationarity and credit assignment with your own eyes. Below: a two-agent
matrix game where independent learners converge to the wrong equilibrium.

```python
"""Independent learners vs a joint learner on a coordination game."""
import numpy as np

rng = np.random.default_rng(0)
# Climbing-style payoff: the best joint action (0,0) is risky; (1,1) is a safe trap.
PAYOFF = np.array([[11.0, -30.0, 0.0],
                   [-30.0, 7.0, 6.0],
                   [0.0, 0.0, 5.0]])


def independent(steps=20000, lr=0.1, eps=0.2):
    """Each agent keeps its own action values and ignores the other's choice."""
    q = [np.zeros(3), np.zeros(3)]
    for _ in range(steps):
        a = [int(rng.integers(3)) if rng.random() < eps else int(np.argmax(qi)) for qi in q]
        r = PAYOFF[a[0], a[1]]
        for i in range(2):
            q[i][a[i]] += lr * (r - q[i][a[i]])
    return [int(np.argmax(qi)) for qi in q], q


def joint(steps=20000, lr=0.1, eps=0.2):
    """One learner over the joint action space: the centralized-training view."""
    q = np.zeros((3, 3))
    for _ in range(steps):
        if rng.random() < eps:
            a0, a1 = int(rng.integers(3)), int(rng.integers(3))
        else:
            a0, a1 = np.unravel_index(int(np.argmax(q)), q.shape)
        q[a0, a1] += lr * (PAYOFF[a0, a1] - q[a0, a1])
    return list(np.unravel_index(int(np.argmax(q)), q.shape)), q


greedy_ind, q_ind = independent()
greedy_joint, _ = joint()
print("independent learners settle on", greedy_ind, "-> payoff", PAYOFF[tuple(greedy_ind)])
print("joint learner settles on      ", greedy_joint, "-> payoff", PAYOFF[tuple(greedy_joint)])
print("agent 0's own action values:", q_ind[0].round(2),
      "\n  the optimal action looks bad because the partner explores into the -30 cell")
```

That is relative over-generalisation, the reason value factorization and
centralized critics exist: the per-agent value of the right action is poisoned by
the partner's exploration.

## Choosing / trade-offs
- **Independent learners first.** They are the baseline that must be beaten and
  sometimes win; reported rankings between IPPO, MAPPO and QMIX flip with
  implementation and task, and secondary comparisons often disagree with the
  primary papers.
- **QMIX vs centralized critic:** monotonic factorization is sample-efficient in
  cooperative tasks and cannot represent non-monotonic joint values; a
  centralized critic is more general and has a harder credit-assignment job.
- **Parameter sharing** across homogeneous agents cuts sample cost sharply and
  limits behavioural diversity.
- **Communication:** learned message channels help in partially observable tasks
  and add bandwidth, latency and a failure mode at deployment.
- **Simulation fidelity:** MARL needs millions of interactions, so you need a
  fast simulator; the sim-to-real gap is then the project's main risk
  ([[transfer-learning-and-domain-adaptation]]).

## Gotchas
- Reported results are extremely sensitive to implementation details, tuning and
  evaluation protocol; compare within one codebase and across seeds
  ([[reliable-reinforcement-learning-evaluation]]).
- A near-saturated benchmark rewards tuning, not progress. Prefer procedurally
  generated or held-out scenarios.
- Shared reward hides free-riding: one competent agent can carry a team of idle
  ones. Check per-agent contribution.
- Policies trained together co-adapt; swapping in a differently trained teammate
  often collapses performance.
- Deployment is decentralised, so anything the critic saw in training and the
  policy cannot see at execution is a leak, not a feature.

## Related
- [[reinforcement-learning]] - the single-agent foundations and vocabulary.
- [[offline-reinforcement-learning]] - learning from logs when interaction is not
  possible.
- [[reliable-reinforcement-learning-evaluation]] - comparing RL results without
  fooling yourself.
- [[multi-agent-systems]] - the LLM-agent analogue, where coordination is prompted
  rather than learned.
- [[mcts-from-scratch]] - planning instead of learning for multi-player games.

## References
- Samvelyan et al., "The StarCraft Multi-Agent Challenge": https://arxiv.org/pdf/1902.04043
- Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"
  (MAPPO): https://arxiv.org/pdf/2103.01955v4.pdf
- de Witt et al., "Is Independent Learning All You Need in the StarCraft
  Multi-Agent Challenge?": https://arxiv.org/pdf/2011.09533.pdf
- "Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement
  Learning" (QMIX, journal version): https://arxiv.org/pdf/2006.07869.pdf
