---
title: Agentic commerce and agent payments
category: llm-apps
tags: [agents, payments, ap2, commerce, mandates, authorization, a2a, mcp, fido]
use_cases:
  - "let an agent buy something on a user's behalf without handing it a card number"
  - "decide what a merchant must expose for agent-driven purchases"
  - "design the approval, audit trail and dispute path for an agent transaction"
  - "work out which of the competing commerce protocols a project needs"
status: draft
last_verified: 2026-12-25
sources:
  - https://cloud.google.com/blog/products/ai-machine-learning/announcing-agents-to-payments-ap2-protocol/
  - https://techcrunch.com/2025/09/16/google-launches-new-protocol-for-agent-driven-purchases
  - https://blog.google/products-and-platforms/platforms/google-pay/agent-payments-protocol-fido-alliance/
---

# Agentic commerce and agent payments

## Summary
Agentic commerce is an agent completing a purchase for a user: finding the item,
agreeing the price and paying. The hard part is not the model, it is proving
afterwards *who authorised what*. Card networks, merchants and fraud systems were
built around a human at checkout, so the emerging protocols focus on
cryptographically signed records of the user's instruction, carried alongside
existing agent protocols rather than replacing them.

## Key concepts
- **Mandates.** Google's Agent Payments Protocol (AP2) uses signed "mandates"
  that record a user's instructions, targeting authorization, authenticity and
  accountability, and giving each transaction a traceable paper trail.
- **Layering.** AP2 extends the existing A2A and MCP protocols to e-commerce
  ([[a2a-protocol]], [[model-context-protocol]]) rather than defining a new
  transport. Commentators place AP2 as the money-movement layer under broader
  commerce flows such as Google's Universal Commerce Protocol, with OpenAI and
  Stripe's Agentic Commerce Protocol described as the merchant-integration layer.
- **Human-present vs human-absent.** A mandate signed while the user is watching
  is a different risk class from a standing instruction the agent executes later
  ("buy these shoes if they drop below 80"). Protocols distinguish the two
  because liability does.
- **Governance.** Google donated AP2 to the FIDO Alliance, which it says keeps
  the protocol platform-agnostic and community-led.
- **The agent never needs the raw instrument.** The pattern is a scoped,
  auditable credential bound to one mandate, not a stored card number in the
  agent's context.

## When to use / scenarios
- A shopping or procurement assistant that should complete the order, not just
  fill a basket.
- A merchant deciding what to expose so agents can buy: catalogue, price, stock,
  checkout and a machine-readable receipt.
- Subscription or replenishment agents acting on a standing instruction.
- Internal spend: an agent that books travel or buys cloud capacity under a
  budget, where the audit trail matters more than the UX.
- **Not** while the protocols are still moving and your volume is small: a human
  confirmation step on a normal checkout page costs little and removes the whole
  liability question.
- **Not** without limits. Never give an agent an unscoped payment credential.

## Setup & code
The protocols are young and vendor SDKs change, so build your own mandate record
and verification first; it is the part auditors and disputes will touch. The
example signs a mandate with the standard library (HMAC here for a runnable demo;
use asymmetric signatures and a key the agent cannot read in production).

```python
"""A signed purchase mandate: scope, limit, expiry, replay protection."""
import hashlib
import hmac
import json
import time

USER_KEY = b"demo-user-signing-key"          # a real deployment signs in a KMS/HSM


def sign(mandate, key=USER_KEY):
    body = json.dumps(mandate, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def verify(mandate, signature, charge, now=None):
    """A merchant or payment service checks the mandate before taking money."""
    now = now or time.time()
    problems = []
    if not hmac.compare_digest(sign(mandate), signature):
        problems.append("signature does not match")
    if now > mandate["expires_at"]:
        problems.append("mandate expired")
    if charge["amount_cents"] > mandate["max_amount_cents"]:
        problems.append(f"amount {charge['amount_cents']} over limit {mandate['max_amount_cents']}")
    if charge["merchant"] != mandate["merchant"]:
        problems.append("merchant not the one the user authorised")
    if charge["sku"] not in mandate["skus"]:
        problems.append("item not in the mandate")
    return problems


mandate = {
    "mandate_id": "mdt_01",                  # single use: store it and reject replays
    "user_id": "u_42",
    "agent_id": "shopping-agent-v3",
    "merchant": "example-shop",
    "skus": ["SHOE-9-BLACK"],
    "max_amount_cents": 9000,
    "currency": "EUR",
    "human_present": True,
    "expires_at": time.time() + 3600,
}
signature = sign(mandate)

print(verify(mandate, signature, {"merchant": "example-shop", "sku": "SHOE-9-BLACK",
                                  "amount_cents": 7999}) or "authorised")
for bad in ({"merchant": "example-shop", "sku": "SHOE-9-BLACK", "amount_cents": 15000},
            {"merchant": "other-shop", "sku": "SHOE-9-BLACK", "amount_cents": 7999},
            {"merchant": "example-shop", "sku": "WATCH-1", "amount_cents": 500}):
    print(verify(mandate, signature, bad))
```

Log the mandate, the signature, the agent build and the model's reasoning trace
with every charge ([[llm-observability]]); that bundle is what a chargeback or an
internal audit will ask for.

## Choosing / trade-offs
- **Protocol vs plain checkout:** adopting a payments protocol buys
  interoperability and an audit trail; a human-confirmed checkout link buys
  simplicity today and shifts no liability onto you.
- **Signed mandate vs delegated token:** mandates describe intent and survive a
  dispute; a scoped token is simpler but says nothing about what the user asked.
- **One ecosystem vs several:** backing one vendor's stack is faster to ship;
  these protocols overlap and the market has not settled, so keep payment
  authorisation behind your own interface.
- **Tight vs loose mandate scope:** narrow scopes (one SKU, one hour) make agents
  fail often and safely; broad ones make them useful and expensive when wrong.

## Gotchas
- Prompt injection reaches payments here: a product page or review can try to
  talk the agent into a different item, price or merchant. Treat every fetched
  page as untrusted ([[prompt-injection]], [[web-search-and-grounding]]).
- Without replay protection a mandate is a reusable cheque. Make mandate ids
  single use, server-side.
- Price and stock drift between the agent's read and the charge. Re-verify at
  capture; never let the agent assert the price.
- Regulated flows (strong customer authentication, refunds, chargebacks, KYC,
  tax) do not disappear because an agent is driving ([[ai-regulation-checklist]]).
- Secondary write-ups of these protocols conflict and are often dated wrongly.
  Read the primary specification before implementing.
- An agent with a payment instrument is a high-value target. Scope credentials,
  rate-limit, alert on spend, and keep a kill switch.

## Related
- [[a2a-protocol]] - the agent-to-agent layer these payment flows extend.
- [[model-context-protocol]] - how the agent reaches merchant tools and catalogues.
- [[guardrails-and-safety]] - approval gates and spend limits around an acting agent.
- [[prompt-injection]] - the attack that turns a shopping agent against its user.
- [[ecommerce-retail]] - the wider retail scenario this sits inside.
- [[user-feedback-and-human-review]] - designing the human confirmation step.

- See also (SE KB): the payments system behind the agent - https://github.com/faheemkhaskheli9/Software-Engineering-KnowledgeBase/blob/main/case-studies/design-payment-system.md
- See also (SE KB): why a charge must be idempotent - https://github.com/faheemkhaskheli9/Software-Engineering-KnowledgeBase/blob/main/distributed-systems/idempotency-and-exactly-once.md

## References
- Google Cloud, "Announcing the Agent Payments Protocol (AP2)":
  https://cloud.google.com/blog/products/ai-machine-learning/announcing-agents-to-payments-ap2-protocol/
- TechCrunch, "Google launches new protocol for agent-driven purchases" (16 September 2025):
  https://techcrunch.com/2025/09/16/google-launches-new-protocol-for-agent-driven-purchases
- Google, "Agent Payments Protocol and the FIDO Alliance":
  https://blog.google/products-and-platforms/platforms/google-pay/agent-payments-protocol-fido-alliance/
