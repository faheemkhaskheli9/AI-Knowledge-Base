---
title: Task decomposition, prompt chains and agent handoffs
category: llm-apps
tags: [task-decomposition, prompt-chaining, handoffs, planner, plan-and-execute, replanning, granularity, multi-agent]
use_cases:
  - "decide how many agents a workflow needs, or whether to split it at all"
  - "have a planner agent turn a variable request into a dependency-ordered plan of subtasks"
  - "chain extract -> analyse -> write steps with validation between them"
  - "let one specialist agent hand the rest of a task to another without losing context"
  - "stop handoff loops and agents bouncing a task they cannot do"
status: draft
last_verified: 2026-12-31
sources:
  - https://learn.microsoft.com/en-us/training/modules/aaai-apply-task-decomposition-multi-agent-azure/
  - https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/handoff
  - https://www.anthropic.com/engineering/building-effective-agents
  - https://arxiv.org/abs/2606.04874
---

# Task decomposition, prompt chains and agent handoffs

## Summary
How to split one complex request into steps or agents, and how to pass work between them without losing information. It covers prompt chains (fixed steps inside one agent), planner-driven decomposition (an LLM writes the plan at runtime), and handoffs (one specialist passes the rest of the task to another). The core rule: split only at clean interfaces and only when measurements show the split pays for its overhead. [[multi-agent-systems]] covers the topologies; this file covers where to cut and how to hand over.

## Key concepts
- **Prompt chain**: step N's structured output is step N+1's input, inside one agent. *Linear* chains (A -> B -> C) suit natural dependencies. *Branching* chains classify first and then route to a specialised step (for example a valuation method chosen per company profile).
- **Step contract**: each step declares the input schema it accepts and the output schema it produces, and validates its input before working ([[structured-output]]).
- **Static vs dynamic decomposition**: static plans are fixed at design time, which is predictable and easy to debug. A dynamic *planner* (meta-agent) reads the request and an agent registry, then emits a plan. That adapts to varied requests but adds a planning call and makes runs less predictable.
- **Plan-and-execute**: planning and execution are separate phases. The plan (task id, description, assigned agent, `depends_on`, expected output) is a reviewable artefact and an audit trail, so a human or policy check can reject it before anything runs.
- **Reflection / replanning**: after each task (or parallel batch) the planner decides *continue*, *modify remaining tasks* or *replan from current state*. Always validate required postconditions; reserve expensive replanning for explicit failures, unexpected results or low-confidence decisions.
- **Handoff**: a peer-to-peer transfer of control, as opposed to returning results to a hub. The handoff payload needs: the task still to do, the completed work (kept separate), source agent, reason, expected output format, and a deadline.
- **Context collapse**: each summary-of-a-summary loses detail. Rule: raw data is summarised at most once. Pass full structured outputs or shared history, not re-compressed notes.

## When to use / scenarios
- Requests that vary widely in complexity (a one-line lookup vs a multi-source investment memo): use a planner whose plan depth follows its complexity assessment.
- A pipeline where each stage produces a complete artefact (extracted metrics JSON -> peer benchmark -> written commentary): use a chain or a split into agents.
- Regulated domains (finance, healthcare): use plan-and-execute so the plan can be inspected before it touches restricted data.
- A specialist finds mid-task that part of the work is outside its domain (a credit analyst meets convertible securities): use a partial handoff.
- **Do not split** when:
  - subtasks keep re-reading the same data;
  - each step depends on all the earlier ones (no parallelism);
  - the answer needs everything considered together (integrative reasoning such as macro factors that interact);
  - the coordination costs more than the task;
  - one agent already does the job well.

  In the course's macroeconomics example, merging four agents into one gave higher quality and lower latency.
- Nano-tasks (fetch a price, format JSON) are tool calls or plain functions, not agents.

## Setup & code
A plan executor, stdlib only. It validates a planner's JSON plan (unknown agent, missing or cyclic dependencies), runs tasks in dependency order, passes each task only its dependencies' outputs, and caps retries per task:
```python
import json

REGISTRY = {"retriever": "fetch market data", "analyst": "analyse metrics", "writer": "write the thesis"}

def validate(plan, max_tasks=20):
    tasks = plan["subtasks"]
    if not 1 <= len(tasks) <= max_tasks:
        raise ValueError("invalid plan length")
    ids = {t["task_id"] for t in tasks}
    if len(ids) != len(tasks):
        raise ValueError("duplicate task IDs")
    goal = plan["goal_task"]
    if goal not in ids:
        raise ValueError("unknown goal")
    for t in tasks:
        if t["assigned_agent"] not in REGISTRY:
            raise ValueError(f"{t['task_id']}: unknown agent")
        if not isinstance(t["depends_on"], list) or set(t["depends_on"]) - ids:
            raise ValueError(f"{t['task_id']}: invalid dependencies")
    # Topologically sort the entire plan before any agent or side effect runs.
    ordered, seen = [], set()
    while len(ordered) < len(tasks):
        ready = [t for t in tasks if t["task_id"] not in seen
                 and set(t["depends_on"]) <= seen]
        if not ready:
            raise ValueError("dependency cycle")
        ordered.extend(ready)
        seen.update(t["task_id"] for t in ready)
    # Every task must contribute to the explicit goal; reject unrelated actions.
    required = {goal}
    for t in reversed(ordered):
        if t["task_id"] in required:
            required.update(t["depends_on"])
    if required != ids:
        raise ValueError("tasks disconnected from goal")
    return ordered

class TransientError(RuntimeError):
    pass

def execute(plan, run_agent, check_output, max_attempts=2, max_calls=40):
    if max_attempts < 1 or max_calls < 1:
        raise ValueError("invalid execution budget")
    ordered = validate(plan)
    done, calls = {}, 0
    for t in ordered:
        context = {d: done[d] for d in t["depends_on"]}
        for attempt in range(max_attempts):
            if calls >= max_calls:
                raise RuntimeError("call budget exhausted")
            calls += 1
            try:
                result = run_agent(t["assigned_agent"], t["description"], context)
            except TransientError:
                if attempt == max_attempts - 1:
                    raise
                continue
            if not check_output(t, result):
                raise ValueError("output contract failed; replan from verified state")
            done[t["task_id"]] = result
            break
    return done[plan["goal_task"]]

plan = json.loads("""{"goal_task": "T3", "subtasks": [
  {"task_id": "T1", "assigned_agent": "retriever", "description": "prices", "depends_on": []},
  {"task_id": "T2", "assigned_agent": "analyst", "description": "ratios", "depends_on": ["T1"]},
  {"task_id": "T3", "assigned_agent": "writer", "description": "thesis", "depends_on": ["T1", "T2"]}]}""")

def fake_agent(agent, task, context):  # stand-in for an LLM call
    return {"agent": agent, "task": task, "used": sorted(context)}

def check_output(task, result):
    return result["agent"] == task["assigned_agent"] and result["used"] == sorted(task["depends_on"])

result = execute(plan, fake_agent, check_output)
assert result["used"] == ["T1", "T2"], result
# Input order is not execution order or the final output selector.
plan["subtasks"].reverse()
assert execute(plan, fake_agent, check_output) == result

calls = []
def tracked(*args):
    calls.append(args)
    return fake_agent(*args)

# A disconnected cycle is rejected before even valid tasks can run.
for t in plan["subtasks"]:
    if t["task_id"] == "T1":
        t["depends_on"] = ["T3"]
try:
    execute(plan, tracked, check_output)
except ValueError:
    assert not calls
else:
    raise AssertionError("cycle not caught")
print(result)
```
Framework route: Microsoft Agent Framework's `HandoffBuilder` injects handoff tools into each agent and shares the full conversation history with every participant. It lets you restrict who may hand off to whom, and it detects circular routing. In the OpenAI Agents SDK the same idea is `handoffs=[...]` ([[multi-agent-systems]], [[agent-frameworks]]).

### Planning diagnostics and bounded recovery (2026)

The Agent Planning Benchmark (APB, June 2026 preprint) distinguishes plan generation from execution and evaluates plans under irrelevant or broken tools and infeasible tasks. Use separate plan and execution scores: an apparently good plan can fail on tool permissions, while a strong executor can repair a weak plan. Report constraint violations, plan feasibility, correct refusal, task completion, recovery rate and additional calls/cost.

A production recovery policy should classify failures before deciding how to act:

| Failure | Action |
|---|---|
| Transient service failure | Bounded backoff/retry with an idempotency key |
| Invalid tool argument or output | Repair once against schema, then replan |
| Missing permission or approval | Pause or escalate; never bypass |
| Changed world state | Refresh authoritative data and invalidate dependent plan steps |
| Unreachable goal or exhausted budget | Stop with a reason and verified partial results |
| Unknown outcome of external write | Reconcile before retrying; do not assume failure |

Use a single shared budget across original and replacement plans; persist completed work, provenance and operation keys ([[long-running-agents]]). Test a clean baseline plus injected transient errors, bad tool outputs, cycles, duplicate IDs, disconnected actions, unavailable tools, and impossible goals. Compare recovery with an executor that never replans; isolate false recovery claims by checking actual end state. The demo validates graph structure, not authorization or semantic correctness; production policy and typed tool schemas must independently enforce both.

## Choosing / trade-offs
- **Granularity**: coarse (1-2 agents) suits simple or latency-bound tasks. Medium (3-5) suits most analytical workflows. Fine (6+) only pays when the components are truly distinct, and it fails when context is shared throughout. Expect diminishing returns: in the course's illustrative numbers, going from 3 to 6 agents added a few quality points for much more cost.
- **Decide with data**: run the same queries single-agent vs decomposed. Compare latency, calls, tokens and an [[llm-evaluation]] quality score, then compare quality gain per % cost increase. The best granularity often differs by query class (public vs private company vs macro vs quick lookup), so route by class rather than using one architecture for everything.
- **Hub vs handoff**: a hub re-plans after every step, which is easier to bound and debug but costs a round trip and loses specialist judgement. Handoffs are faster and use the specialist's judgement, but they need a protocol and loop limits.
- **Shared history vs explicit payload**: broadcasting full history avoids collapse, but tokens grow with every hop. An explicit structured payload is cheaper but can drop fields, so make the required fields mandatory.

## Gotchas
- **Cut at capability interfaces.** Test: can the next specialist do its step using only this step's output, without knowing how it was produced? Splitting a document "pages 1-50 / 51-end" fails this test.
- **Splitting shared context.** Sending assets, liabilities and equity to three agents breaks debt-to-equity reasoning. One agent should own context that belongs together.
- **Decomposition for show.** Don't add agents to a task that rarely fails with one agent.
- **Validate between chain steps**, both schema and domain-specific invariants, and halt on failure rather than passing corrupted data downstream.
- **Checkpoint expensive steps** (a 45 s filing parse) so a retry of step 3 reuses step 2's cached output. Back off exponentially on transient errors and fail fast on logic errors.
- **Instructions that say "summarise before handing off"** bring context collapse back. Ask for full structured findings instead.
- **Cap handoff depth** at about 3-4 hops. Beyond that, accumulated context hurts quality and cost, so return to the hub for a fresh plan.
- **Cap failed attempts**: after about two failed handoffs to different agents, escalate to the hub or a human. Otherwise agents bounce a task none of them can do.
- **Give each specialist a domain and an out-of-scope list in its instructions**, so it declines and routes back instead of attempting work outside its domain.
- **Log every handoff**: source, target, reason, accepted or rejected, result. A high rejection rate usually means the payload lacks a field. In the course, 40% of currency-risk handoffs were rejected until the payload required currency details.
- **Planner output is untrusted JSON.** Validate agent names and dependencies before executing (the code above), and cap plan length.

## Related
- [[multi-agent-systems]] - topologies (orchestrator-worker, handoffs, agents-as-tools); this file covers where to split and the handoff protocol.
- [[agents]] - the single-agent loop to try first.
- [[structured-output]] - schemas for step contracts and planner plans.
- [[llm-evaluation]] - quality scores for comparing decomposition strategies.
- [[agent-frameworks]] - built-in handoff and workflow orchestration.

## References
- Sun et al., Agent Planning Benchmark (2026 preprint): https://arxiv.org/abs/2606.04874
- Microsoft Learn, Apply task decomposition and agent collaboration strategies in Microsoft Foundry: https://learn.microsoft.com/en-us/training/modules/aaai-apply-task-decomposition-multi-agent-azure/
- Microsoft Agent Framework, Handoff orchestration: https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/handoff
- Anthropic, Building effective agents (prompt chaining, routing, orchestrator-workers): https://www.anthropic.com/engineering/building-effective-agents
