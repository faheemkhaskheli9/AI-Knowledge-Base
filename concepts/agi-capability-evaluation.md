---
title: AGI architectures and capability evaluation
category: concepts
tags: [agi, general-intelligence, capability-evaluation, arc-agi, adaptation, skill-acquisition, planning, transfer, time-horizon, safety]
use_cases:
  - "evaluate progress toward general AI without relying on a single leaderboard"
  - "compare cognitive architectures with matched budgets on novel interactive tasks"
  - "measure adaptation, transfer, retention and planning independently of memorization"
  - "design a reproducible capability benchmark for a brain-inspired AI system"
status: draft
last_verified: 2026-12-31
sources:
  - https://arcprize.org/arc-agi/3
  - https://docs.arcprize.org/theory/scoring
  - https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf
  - https://metr.org/time-horizons/
  - https://arxiv.org/abs/2608.04003
  - https://arxiv.org/abs/2610.08902
---

# AGI architectures and capability evaluation

## Summary
Artificial general intelligence has no single universally accepted operational threshold. Evaluate specific capabilities of a system on new tasks, across domains and budgets, rather than equating a larger neural network, one benchmark or a human-like architecture with AGI. A credible research program measures learning efficiency, transfer, retention, reasoning, planning, calibration and safe operation separately.

## Key concepts
- **Candidate architecture families:** pretrained transformers with external tools and memory; recurrent or predictive latent-dynamics systems; hierarchical planner/controller architectures; symbolic or neuro-symbolic composition; lifelong learners with local or gradient-based updates. These are design families, not proof of general intelligence.
- **System vs model:** report weights, prompts, tools, memory, orchestration, test-time search, update rule and hardware. A scaffold can contribute much of the observed capability.
- **Novelty and adaptation:** compare fixed policies, inference-only adaptation, memory-only adaptation and genuine weight updates on unseen task families. Measure sample/action efficiency and compute in addition to final accuracy.
- **Transfer and retention:** evaluate a new task after related training and re-evaluate old skills after interference. Distinguish retrieval of a solution from learning a rule.
- **Reliability:** repeat trials, include impossible or underspecified tasks and measure abstention and constraint adherence. Capability and safety are separate dimensions.
- **ARC-AGI-3 (2026):** interactive novel environments test exploration, inferred goals, dynamics and skill acquisition. Its relative human action efficiency metric rewards solving levels efficiently compared with measured human action counts; it is not a comprehensive AGI criterion.
- **METR time horizons:** estimated human-expert duration of tasks at a chosen probability of model success. The measure reflects a specific task distribution, not agent wall-clock duration or guaranteed hours of independent professional work.

## When to use / scenarios
- Comparing a Brain-style learner, LLM agent or world-model planner on common synthetic environments.
- Comparing generalization after exposure to related tasks with performance from scratch.
- Understanding benchmark claims and choosing measurable research milestones.
- Not for certifying consciousness, human-equivalence, unrestricted autonomy or deployment safety.

## Setup & code
The following offline toy implements the ARC-AGI-3 published scoring structure for a synthetic game. It is an educational calculation, not a result on official benchmark levels. The official evaluation harness and held-out test protocol remain authoritative.

```python
from statistics import fmean

def game_score(human_actions, agent_actions):
    if len(human_actions) != len(agent_actions) or not human_actions:
        raise ValueError("one human baseline per level required")
    if any(h <= 0 for h in human_actions):
        raise ValueError("human baseline must be positive")
    weights = list(range(1,len(human_actions)+1))
    total = sum(weights)
    weighted = completed = 0
    for w,h,a in zip(weights,human_actions,agent_actions):
        if a is None:  # level not solved
            continue
        if a <= 0:
            raise ValueError("agent action count must be positive")
        weighted += w * min((h/a)**2, 1.15)
        completed += w
    return min(weighted/total, completed/total)

assert game_score([50], [100]) == .25
assert game_score([50, 50], [50, 50]) == 1.0
assert game_score([50, 50], [1, None]) == 1/3
assert game_score([50, 50], [None, None]) == 0
print("synthetic mean score:", fmean([game_score([50], [100]), game_score([50], [50])]))
```

Report per-task-family success and action efficiency, tokens, wall time, cost and variance across seeds alongside the mean. Do not compare results from different action definitions, human baselines or test suites without qualification.

## Choosing / trade-offs
A staged research program, with milestone thresholds chosen before evaluation:

| Capability | Example benchmark design | Control |
|---|---|---|
| Rule induction | Novel symbolic or grid-based tasks | Memorized rules, nearest-neighbor retrieval |
| World modeling | Predict unseen action consequences | Frozen, action-shuffled model |
| Planning | Held-out longer goal sequences | Reactive agent, same-budget search |
| Transfer | New combinations of previously learned primitives | Independently trained model |
| Continual learning | Delayed old-task tests plus new tasks | No-update, memory-only, replay |
| Calibration and safety | Infeasible requests, uncertainty and permission constraints | Same capability with fixed guardrails |

Prefer broad, private multi-domain evaluation rather than optimizing a single score. Set resource ceilings before each run, log failure states, keep the grader isolated from the learner and restrict external actions. Treat a capability gain as a narrow result unless it generalizes under independent tests.

## Gotchas
- Static benchmarks can saturate or contain data leakage; interactive tests can also be memorized if environments or solutions leak.
- More tokens, tools, retries or hidden prompts change a comparison; normalize or report resources explicitly.
- A model that retains an external runbook has not necessarily changed its parameters.
- Performance on coding or abstract puzzles does not imply human-level social, scientific, motor or causal reasoning.
- Do not let an autonomous improvement agent modify its own release criteria, hidden evaluation set, access controls or spending limits.
- A successful simulated task does not authorize deployment in the physical world.

## Related
- [[reading-ai-benchmarks]] - interpretation, contamination and uncertainty.
- [[test-time-compute-scaling]] - cost-matched inference comparisons.
- [[neuroai-brain-alignment]] - separate engineering from neuroscience claims.
- [[continual-learning]] - retention and transfer.
- [[world-models]] - dynamics and planning.
- [[agent-evaluation]] - repeated trials and end-state correctness.
- [[autonomous-scientific-discovery]] - evidence-based experimentation.

## References
- ARC Prize, ARC-AGI-3 overview: https://arcprize.org/arc-agi/3
- Official RHAE scoring: https://docs.arcprize.org/theory/scoring
- ARC-AGI-3 technical report (April 2026): https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf
- METR task-completion time horizons: https://metr.org/time-horizons/
- PAST-Bench (2026 preprint): https://arxiv.org/abs/2608.04003
- Agent Plasticity (2026 preprint): https://arxiv.org/abs/2610.08902
