---
title: Generative UI and agent frontends
category: llm-apps
tags: [generative-ui, ag-ui, streaming, sse, human-in-the-loop, frontend, agents, tool-calls]
use_cases:
  - "show what an agent is doing while it works, instead of a spinner"
  - "let an agent render a form, chart or confirmation widget instead of prose"
  - "add an approval step mid-run and resume the agent afterwards"
  - "choose between a bespoke event stream and an agent-UI protocol"
status: draft
last_verified: 2026-12-25
sources:
  - https://github.com/ag-ui-protocol/ag-ui
  - https://techcommunity.microsoft.com/blog/appsonazureblog/ag-ui-the-future-of-agent-driven-user-interfaces/4515769
  - https://www.sanity.io/glossary/ag-ui-agent-user-interaction-protocol
---

# Generative UI and agent frontends

## Summary
An agent that runs for a minute and then prints a paragraph is a bad product. The
frontend needs a running account of what the agent is doing, a way to interrupt
it, and sometimes a real UI component - a form, a chart, a confirm dialog -
chosen by the agent at runtime. That is the "last mile" between agent and user,
and AG-UI (Agent-User Interaction Protocol) is an open, event-based protocol for
it, sitting beside MCP for tools and A2A for agent-to-agent traffic.

## Key concepts
- **Typed event stream.** The agent emits typed JSON events rather than a text
  blob: lifecycle, text-message, tool-call, state, activity and subagent
  categories, with reasoning events documented separately. A UI can show
  `TOOL_CALL_START` / `TOOL_CALL_RESULT` as "searching the catalogue" rather than
  dumping JSON.
- **State diffs, not full state.** Sending patches of agent state keeps the client
  in sync cheaply and makes optimistic UI possible.
- **Interrupts and resumption.** Approval events let the agent pause, ask, and
  resume, which is how a human-in-the-loop gate works without restarting the run.
- **Generative UI vs the transport.** Generative UI is the agent choosing to
  return a widget; the interaction protocol is what carries those events. One
  commentary separates them explicitly: a generative-UI specification such as
  A2UI delivers the widgets, AG-UI carries the events between frontend and
  backend.
- **Transport.** Usually server-sent events; some implementations use WebSockets.
  Either way the stream must survive reconnects.

## When to use / scenarios
- Any agent whose runs take more than a few seconds ([[long-running-agents]]).
- Tool-using agents where the user needs to see and approve side effects before
  they happen ([[guardrails-and-safety]]).
- Structured answers that are better as a component: a comparison table, a
  bookable slot picker, a filter panel.
- Multi-agent systems where a subagent's progress should surface in one timeline
  ([[multi-agent-systems]]).
- **Not** for a single-turn question-and-answer box: plain token streaming is
  enough ([[streaming-and-async-llm-apps]]).
- **Not** when the agent would render arbitrary markup. Generative UI means
  choosing from *your* component registry, with validated props.

## Setup & code
The protocol has SDKs in several languages and framework integrations of varying
maturity, so check the repository before depending on one. Underneath, the server
side is an event emitter and the client side a reducer. Writing that pair by hand
first makes the protocol easy to adopt later.

```python
"""Agent event stream: typed events, a state reducer, and an approval interrupt."""
import json


def agent_run(query, approvals):
    """Yield protocol-style events. A real agent interleaves model tokens."""
    yield {"type": "RUN_STARTED", "run_id": "r1"}
    yield {"type": "TEXT_MESSAGE_CONTENT", "delta": "Looking up "}
    yield {"type": "TEXT_MESSAGE_CONTENT", "delta": "open invoices..."}
    yield {"type": "TOOL_CALL_START", "call_id": "c1", "name": "search_invoices"}
    yield {"type": "STATE_DELTA", "patch": {"found": 3}}
    yield {"type": "TOOL_CALL_RESULT", "call_id": "c1", "result": {"count": 3}}
    # Side effect: ask first, then act on the answer.
    yield {"type": "APPROVAL_REQUESTED", "call_id": "c2", "name": "send_reminders",
           "args": {"count": 3}}
    if approvals.get("c2"):
        yield {"type": "TOOL_CALL_RESULT", "call_id": "c2", "result": {"sent": 3}}
        yield {"type": "STATE_DELTA", "patch": {"reminders_sent": 3}}
    else:
        yield {"type": "TOOL_CALL_CANCELLED", "call_id": "c2"}
    # Generative UI: name a component the frontend already has, with checked props.
    yield {"type": "UI_COMPONENT", "component": "InvoiceTable",
           "props": {"ids": ["INV-1", "INV-2", "INV-3"], "selectable": True}}
    yield {"type": "RUN_FINISHED", "run_id": "r1"}


ALLOWED_COMPONENTS = {"InvoiceTable": {"ids", "selectable"}}


def reduce(events):
    """What a client keeps: text so far, activity log, state, components to render."""
    view = {"text": "", "activity": [], "state": {}, "components": []}
    for e in events:
        kind = e["type"]
        if kind == "TEXT_MESSAGE_CONTENT":
            view["text"] += e["delta"]
        elif kind == "STATE_DELTA":
            view["state"].update(e["patch"])
        elif kind.startswith("TOOL_CALL") or kind.startswith("APPROVAL"):
            view["activity"].append(f"{kind}:{e.get('name', e.get('call_id'))}")
        elif kind == "UI_COMPONENT":
            allowed = ALLOWED_COMPONENTS.get(e["component"])
            if allowed is None or not set(e["props"]) <= allowed:
                view["activity"].append("UI_COMPONENT rejected")   # never render unknown markup
            else:
                view["components"].append(e["component"])
    return view


print(json.dumps(reduce(agent_run("open invoices", {"c2": True})), indent=2))
print(reduce(agent_run("open invoices", {"c2": False}))["activity"])
```

The rejection branch is the security boundary: the model names a component and
supplies props, and the frontend renders only components it already ships.

## Choosing / trade-offs
- **Protocol vs bespoke events:** a shared protocol buys off-the-shelf frontend
  components and portability between agent frameworks; your own schema is smaller
  and fits your UI exactly. The cost of switching later is a reducer rewrite.
- **SSE vs WebSockets:** SSE is simpler, proxy-friendly and one-way; WebSockets
  suit heavy client-to-agent traffic such as live cursors or voice.
- **Server state vs client state:** keeping authoritative state on the server
  makes resumption after a reload easy at the cost of a store per run.
- **Rich generative UI vs text:** components raise completion rates for forms and
  choices, and each one is code you must build, test and keep in sync with the
  agent's vocabulary.

## Gotchas
- Never let the model emit HTML, JavaScript or arbitrary props into the page -
  that is XSS with extra steps. Whitelist components and validate props.
- Streams drop. Give every run an id, keep an event sequence number, and support
  replay from the last seen event; otherwise a reload loses the run.
- Showing raw tool arguments can leak internal identifiers, prompts or customer
  data. Decide per event type what the UI may display.
- An approval dialog that users click through is not a control. Show the actual
  effect and default to deny ([[user-feedback-and-human-review]]).
- Protocol event names and framework support were still moving when this was
  written, and several integrations are listed as in progress; pin versions and
  check the repository.
- Token-level streaming into a component that re-renders on each delta will burn
  the user's CPU. Batch.

## Related
- [[streaming-and-async-llm-apps]] - the transport and backpressure basics this
  builds on.
- [[long-running-agents]] - runs that outlive a request, with checkpoints and
  resumption.
- [[model-context-protocol]] - the tool layer; AG-UI is its user-facing counterpart.
- [[a2a-protocol]] - the agent-to-agent layer, the third side of the triangle.
- [[user-feedback-and-human-review]] - designing approvals and corrections that
  actually inform the system.
- [[agent-frameworks]] - where these event streams are produced.

- See also (SE KB): long-running API calls and how clients poll or stream them - https://github.com/faheemkhaskheli9/Software-Engineering-KnowledgeBase/blob/main/apis/long-running-operations.md

## References
- AG-UI protocol repository: https://github.com/ag-ui-protocol/ag-ui
- Microsoft Tech Community, "AG-UI: the future of agent-driven user interfaces":
  https://techcommunity.microsoft.com/blog/appsonazureblog/ag-ui-the-future-of-agent-driven-user-interfaces/4515769
- Sanity glossary, "AG-UI (Agent-User Interaction Protocol)":
  https://www.sanity.io/glossary/ag-ui-agent-user-interaction-protocol
