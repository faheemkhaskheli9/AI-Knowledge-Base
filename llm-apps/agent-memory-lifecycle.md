---
title: Agent memory lifecycle (importance, decay, context budget, retention, audit)
category: llm-apps
tags: [agent-memory, importance-scoring, decay, contradiction-detection, context-budget, retention, consolidation, audit-trail, multi-tenant, right-to-erasure]
use_cases:
  - "rank stored memories so stale or superseded facts stop surfacing"
  - "decide how many retrieved memories to inject per query within a token budget"
  - "memory store keeps growing and needs a retention, pruning and consolidation policy"
  - "multi-tenant agent memory for patients or customers that must never leak across owners"
  - "prove who accessed which memory and when for a HIPAA or GDPR audit, and honour deletion requests"
  - "diagnose why an agent forgets, misremembers or misses exact facts despite having memory"
status: draft
last_verified: 2026-12-31
sources:
  - https://learn.microsoft.com/en-us/training/modules/aaai-design-multi-agent-memory-azure-cosmos-db/
  - https://arxiv.org/abs/2304.03442
  - https://arxiv.org/abs/2307.03172
  - https://arxiv.org/abs/2605.12493
  - https://arxiv.org/abs/2605.18421
  - https://arxiv.org/abs/2605.07313
  - https://arxiv.org/abs/2608.01149
  - https://arxiv.org/abs/2608.04003
  - https://arxiv.org/abs/2610.08902
  - https://aclanthology.org/2026.findings-emnlp.770/
---

# Agent memory lifecycle (importance, decay, context budget, retention, audit)

## Summary
Storing memories is the easy half; [[agent-memory]] covers the tiers. This topic covers what happens to a memory after it is written: its importance decays, gets boosted by use, and drops when a newer memory contradicts it; only a budgeted, blended-score subset is injected per query; old detail is consolidated, archived and pruned on a schedule; and every access and deletion is isolated per owner and audited. Critical facts are exempt from automatic lossy ranking and consolidation; authorized corrections, retention and erasure obligations still apply.

## Key concepts
- **Mutable importance.** Score each memory 1-10 at write time, then `current = base * (1 - rate) ** months + min(access_count * k, cap)`, clamped to the scale. Decay rate is domain-tuned (preferences decay fast, diagnoses slowly). Cap the access boost, or a memory popular once stays important forever.
- **Contradiction suppresses, never deletes.** A new memory of the same type and owner, with an explicitly verified replacement relationship to an older record may supersede it; similarity alone is only a candidate-generation signal: drop the old one to the floor and record `contradicted_by`. The record stays for audit.
- **Critical tag.** Hard constraints (allergies, confirmed refusals, legal holds) carry an explicit `critical: true` and skip automatic decay, pruning and consolidation; authorized correction or deletion remains a separate policy operation. A big boost is not the same guarantee; decay math can still erode it.
- **Blended ranking.** `score = w1*similarity + w2*importance + w3*recency` (the relevance/importance/recency retrieval of Park et al., Generative Agents). Weight importance up for safety domains, recency up for preference tracking.
- **Encoding policy.** After each turn, an extraction pass asks "what new information about this entity was revealed?" (not "what should be remembered?"), returns 0-3 observations with a type and importance. Skip acknowledgements and routine process text.
- **Context budget by query class.** Classify the query (simple factual / history-dependent / complex) and look up a token budget per content type (system, memories, documents, history, tool results, response reserve). Reserve system instructions, mandatory constraints and response tokens first; trim only discretionary context to the remaining budget. If mandatory material cannot fit, fail closed or escalate.
- **Hybrid selection pool.** Reserve a configurable share of remaining tokens for recent records, fill the remainder by blended rank, and sort the selected records chronologically. Enforce an exact running token total, including formatting overhead.
- **Retention tiers by owner activity, not record age.** Active owner: retain only what policy and purpose permit. Semi-active: consolidate low-importance episodes, keep high-importance ones. Inactive: archive to cold storage. Past the retention limit: flag for (manually approved) deletion.
- **Consolidation is deliberately lossy.** Cluster an owner's episodic memories by similarity, and only for clusters of 3+ let an LLM extract what stays constant into one semantic memory that lists the source ids it replaced.
- **Isolation in two layers.** Storage partition key = owner id, and a session-bound owner id (from the auth context, never a request parameter) checked by one service wrapper on every operation; reject on mismatch, never silently re-scope.
- **Audit is separate infrastructure.** Log timestamp, actor, owner, operation (read/write/delete), record ids and why, in its own store with a longer retention than the memories (investigations lag years).
- **Erasure is cascade + verify.** Delete across every tier and every derived embedding/index, then run a verification query. "Issued deletes" and "verified empty" are two required steps.

## When to use / scenarios
- Long-lived assistants and support agents with months of memories ([[personal-assistants]], [[customer-support]]).
- Regulated memory (clinical, financial) needing bounded retention, audit and erasure ([[healthcare]], [[ai-security-privacy-compliance]]).
- Retrieval returns semantically similar but outdated facts, or context cost climbs while quality plateaus.
- Not needed: single-session agents, or a few dozen user facts that fit in the prompt every time ([[long-context]]).

## Setup & code
Decay, contradiction suppression and hybrid budgeted selection, stdlib only:
```python
import math, time
from dataclasses import dataclass, replace

MONTH = 30 * 86400

@dataclass
class Memory:
    id: str; owner: str; kind: str; text: str; vec: list; base: float
    ts: float; access_count: int = 0; critical: bool = False
    contradicted_by: str | None = None; tokens: int = 40

def cos(a, b):
    if len(a) != len(b):
        raise ValueError('embedding dimension mismatch')
    denom = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / denom if denom else 0.0

def importance(m: Memory, now: float, rate=0.05, k=0.5, cap=2.0) -> float:
    if m.contradicted_by: return 1.0                      # floor, kept for audit
    if m.critical: return 10.0                            # exempt from decay
    months = max(0, now - m.ts) / MONTH
    return max(1.0, min(10.0, m.base * (1 - rate) ** months + min(m.access_count * k, cap)))

def suppress_contradicted(new: Memory, store: list[Memory], verified_ids):
    # verified_ids comes from explicit correction or a validated contradiction decision.
    for old in store:
        if (old.id in verified_ids and old.owner == new.owner and old.kind == new.kind
                and old.ts < new.ts and not old.critical):
            old.contradicted_by = new.id

def select(query_vec, store, owner, budget_tokens, now, w=(0.5, 0.3, 0.2), recent_share=0.3):
    if budget_tokens < 0 or not 0 <= recent_share <= 1:
        raise ValueError("invalid budget or recent share")
    mine = [m for m in store if m.owner == owner and not m.contradicted_by]
    if any(m.tokens <= 0 for m in mine):
        raise ValueError("token counts must include record formatting")
    def score(m):
        recency = math.exp(-max(0, now - m.ts) / MONTH)
        return w[0] * cos(query_vec, m.vec) + w[1] * importance(m, now) / 10 + w[2] * recency

    picked = sorted((m for m in mine if m.critical), key=lambda m: m.ts)
    remaining = budget_tokens - sum(m.tokens for m in picked)
    if remaining < 0:
        raise ValueError("mandatory context exceeds budget; escalate")
    candidates = [m for m in mine if not m.critical]

    def take(order, quota):
        for m in order:
            if m not in picked and m.tokens <= quota:
                picked.append(m)
                quota -= m.tokens
        return quota

    recent_quota = int(remaining * recent_share)
    unused = take(sorted(candidates, key=lambda m: m.ts, reverse=True), recent_quota)
    take(sorted(candidates, key=score, reverse=True), remaining - recent_quota + unused)
    for m in picked:
        m.access_count += 1
    return sorted(picked, key=lambda m: m.ts)

now = time.time()
jan = Memory("m1", "p1", "med", "tolerates metformin well", [1, 0, 0.1], 6, now - 3 * MONTH)
mar = Memory("m2", "p1", "med", "GI distress on metformin, switched formulation", [1, 0, 0.2], 7, now)
allergy = Memory("m3", "p1", "allergy", "penicillin allergy", [0, 1, 0], 9, now - 40 * MONTH, critical=True)
store = [jan, allergy]
suppress_contradicted(mar, store, verified_ids={'m1'}); store.append(mar)
assert jan.contradicted_by == "m2" and importance(jan, now) == 1.0
assert importance(allergy, now) == 10.0                   # old but critical: no decay
picked = select([1, 0, 0.2], store, "p1", budget_tokens=80, now=now)
assert mar in picked and allergy in picked and jan not in picked
# Regression: variable lengths, tenant isolation, zero vectors and mandatory overflow.
large = replace(mar, id='large', tokens=90)
foreign = replace(mar, id='foreign', owner='p2', tokens=1)
picked = select([0, 0, 0], store + [large, foreign], 'p1', 80, now)
assert sum(m.tokens for m in picked) <= 80 and foreign not in picked and large not in picked
assert cos([0, 0], [1, 2]) == 0
try:
    select([1, 0, 0], store, 'p1', 39, now)
except ValueError:
    pass
else:
    raise AssertionError('mandatory context overflow must fail closed')
```
Measure the injection size instead of guessing it: replay a labelled query set at 0/3/5/10 injected memories and record accuracy, tokens and latency per size; pick the knee of the curve, not the largest size that fits.

### Research-backed evaluation (2026)

- LongMemEval-V2 (May 2026 preprint) evaluates memory of environment state, workflows, pitfalls and false premises using evidence from long agent trajectories. Its accuracy/latency trade-off motivates measuring evidence retrieval and downstream correctness separately.
- EvoMemBench (May 2026 preprint) compares knowledge and execution memory over different episode scopes. Do not assume retrieval beats a long-context baseline for every workload.
- Scale-conditioned memory evaluation (May 2026 preprint) holds gold evidence fixed while adding irrelevant histories. Measure budget-compliant success, tail retrieval calls and the first scale where the system violates its reliability target.

For a local experiment, compare no memory, full context (when it fits), keyword/vector retrieval and structured versioned memory. Freeze task seeds and gold evidence, grow irrelevant history geometrically, and log exact evidence recall, update correctness, abstention, tenant leakage, p95 latency and cost. Use synthetic records with variable lengths, conflicting facts, and deleted records. Report uncertainty over tasks and seeds; none of these preprints proves production safety or AGI-like memory.

### Lifelong agents and evidence of self-improvement (2026)

PATH-Bench (August 2026 preprint) evaluates task streams with helpful and interfering experience and shows that transfer and retention need separate measurements. PAST-Bench (August 2026 preprint) compares fresh-session agents with retained experience enabled or disabled and inspects the save/retrieve/update pathway. Agent Plasticity (October 2026 preprint) evaluates learning efficiency, future performance and transfer to held-out interactions. StuLife (EMNLP Findings 2026) uses synthetic stateful interaction to test selected lifelong-agent capabilities.

A practical experiment for an experience-learning agent:

1. Freeze the base model and environment version, set a total interaction/token budget and preregister old tasks plus unseen task combinations.
2. Create independent sequences with helpful and misleading histories, matched for exposure length. Randomize task order across seeds. End each episode with a fresh session.
3. Compare no-memory, read-only static memory, experience-writing memory, and a separate weight-update variant. Replay identical environments and use the same tools; account for training and retrieval compute.
4. At checkpoints evaluate acquisition, delayed retention, interference, correction of outdated facts, and transfer. Use held-out seeds and task families, and record the provenance of memories actually used.
5. Keep learning artifacts versioned, preserve the original, validate changes in a sandbox and require approval for promotion. No system should be permitted to change its own hidden grader, access controls, release criteria or spending limit.

Standalone diagnostic on fabricated scores, to separate memory-enabled gains from transfer and forgetting. It is not a benchmark result.

```python
from statistics import fmean

def compare(pairs):
    # One row per independent seed, matched on task sequence and compute allowance.
    if len(pairs) < 2 or len({r["seed"] for r in pairs}) != len(pairs):
        raise ValueError("need independent seed pairs")
    keys = ("no_memory_new", "memory_new", "old_before", "old_after", "heldout")
    if any(not 0 <= r[k] <= 1 for r in pairs for k in keys):
        raise ValueError("invalid score")
    return {
        "memory_gain": fmean(r["memory_new"]-r["no_memory_new"] for r in pairs),
        "retention_change": fmean(r["old_after"]-r["old_before"] for r in pairs),
        "heldout_accuracy": fmean(r["heldout"] for r in pairs),
    }

rows = [dict(seed=i, no_memory_new=.5, memory_new=.7, old_before=.8,
             old_after=.6, heldout=.55) for i in range(3)]
r = compare(rows)
assert abs(r["memory_gain"] - .2) < 1e-9
assert abs(r["retention_change"] + .2) < 1e-9
assert abs(r["heldout_accuracy"] - .55) < 1e-9
```

This example shows why a gain on later seen tasks cannot alone demonstrate lifelong intelligence. The real benchmark must additionally compare held-out accuracy against a matched no-memory control, report uncertainty by seed, and audit the evidence chain and failures. External memory may improve behavior without any parameter update or recursive improvement in general learning ability ([[agi-capability-evaluation]]).

## Choosing / trade-offs
- **Decay rate**: fast keeps memory current but forgets stable facts; validate against how often facts in your domain actually go stale.
- **Weights**: importance-heavy for safety/compliance, recency-heavy for preferences, similarity-heavy for open Q&A. Tune on the eval curve.
- **Compress before injecting**: summarizing or distilling (strip hedging, keep the factual core) cuts tokens per fact; keep the full record in the store for audit and exact lookup.
- **Consolidate vs keep**: consolidation lowers storage and retrieval noise but loses per-event detail; never consolidate critical or audit-relevant episodes.
- **Batch vs inline lifecycle**: pruning and consolidation touch data at rest; run them as scheduled jobs (weekly/monthly), not on the request path.
- **Auto vs approved deletion**: compliance-sensitive domains should require a human approval step for retention-expired deletes.

## Gotchas
Name the failure before fixing it; each needs a different tool:

| Failure | Symptom | Fix |
|---|---|---|
| Sliding-window amnesia | Early facts vanish as a fixed window advances | Pin critical facts outside the window |
| Summary drift | Re-summarizing a summary compounds errors | Validate consolidation against sources; prefer raw recent episodes |
| Vector-only recall | Misses exact ids, names, doses that embed close to other values | Hybrid (vector + keyword) search plus reranking ([[advanced-rag]]) |
| Entity continuity loss | Memories attach to the wrong person across sessions | Tag every memory with a stable entity id |

- Ranking by raw similarity alone surfaces confident but stale memories and excludes recent ones worded differently.
- Pruning by age alone discards old but still-critical facts; check the critical tag before any lifecycle action, not the score.
- Deleting contradicted memories loses the record of what was believed and when.
- Audit logs pruned on the data's schedule cannot prove anything in a delayed investigation; log reads as well as writes.
- Erasure that skips derived embeddings or indexes leaves the data recoverable by similarity search.
- Isolation only in application code: one missed `owner_id` filter is a cross-tenant leak.
- Consolidating clusters of one or two memories turns a coincidence into a "pattern".

## Related
- [[agent-memory]] - the tiers this lifecycle runs over.
- [[vector-databases]] - semantic tier storage, filtering and deletion.
- [[advanced-rag]] - hybrid search and reranking for exact-match recall.
- [[long-context]] - why more injected context is not automatically better.
- [[ai-security-privacy-compliance]] - retention, DPAs and erasure obligations.
- [[pii-redaction-placeholders]] - keeping identifiers out of what is sent to the model.

## References
- PATH-Bench (2026 preprint): https://arxiv.org/abs/2608.01149
- PAST-Bench (2026 preprint): https://arxiv.org/abs/2608.04003
- Agent Plasticity (2026 preprint): https://arxiv.org/abs/2610.08902
- StuLife (EMNLP Findings 2026): https://aclanthology.org/2026.findings-emnlp.770/
- LongMemEval-V2 (2026 preprint): https://arxiv.org/abs/2605.12493
- EvoMemBench (2026 preprint): https://arxiv.org/abs/2605.18421
- Scale-conditioned evaluation of agent memory (2026 preprint): https://arxiv.org/abs/2605.07313
- Microsoft Learn, Design multi-agent memory architectures with Azure Cosmos DB: https://learn.microsoft.com/en-us/training/modules/aaai-design-multi-agent-memory-azure-cosmos-db/
- Park et al., Generative Agents (importance, recency, relevance retrieval): https://arxiv.org/abs/2304.03442
- Liu et al., Lost in the Middle: https://arxiv.org/abs/2307.03172
