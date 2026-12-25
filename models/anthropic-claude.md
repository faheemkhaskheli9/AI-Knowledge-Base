---
title: Anthropic Claude models
category: models
tags: [claude, anthropic, llm, api, agents, coding, long-context]
use_cases:
  - "build a coding or agentic assistant on the Claude API"
  - "pick between Claude tiers for a support-ticket triage pipeline on a budget"
  - "run Claude through AWS Bedrock or Google Vertex for a regulated bank or hospital"
  - "analyse 500-page contracts in one prompt for a legal-tech product"
status: draft
last_verified: 2026-12-25
sources:
  - https://platform.claude.com/docs/en/about-claude/models/overview
  - https://platform.claude.com/docs/en/about-claude/pricing
  - https://platform.claude.com/docs/en/about-claude/model-deprecations
---

# Anthropic Claude models

## Summary
Claude is Anthropic's closed-weight LLM family, served via the Claude API and
through Amazon Bedrock, Google Cloud Vertex AI and Microsoft Foundry. It is
strong at agentic coding, long-horizon tool use and long documents. All
current models take text and image input and produce text.

## Key concepts
- Tiers: a largest/slowest tier (Fable), a high-end tier (Opus), a balanced
  tier (Sonnet) and a fastest/cheapest tier (Haiku).
- Model IDs are pinned snapshots; the docs say every ID, including dateless
  ones from the 4.6 generation on, is a pinned snapshot.
- Thinking: newer models use adaptive thinking steered by the `effort`
  parameter (always on for Fable 5.2, Opus 5.6 and Sonnet 5.6; default effort is
  high on Fable, medium on the other tiers); the manual `thinking.type="enabled"` + `budget_tokens` mode is not
  accepted on later models (Haiku 4.5 still uses extended thinking).
- Batch API is 50% off; prompt-cache reads cost 10% of the input price,
  5% on Opus and Sonnet 5.5/5.6 and 2.5% on Fable 5.1/5.2.

Current IDs as of 2026-12-25 (sources: models overview and pricing pages):

| Tier | API ID | Context | Max output | $/MTok in / out |
|---|---|---|---|---|
| Fable 5.2 (largest) | `claude-fable-5-2` | 1M | 128K | 8 / 40 |
| Opus 5.6 | `claude-opus-5-6` | 1M | 128K | 4 / 20 |
| Sonnet 5.6 (balanced) | `claude-sonnet-5-6` | 1M | 128K | 2 / 10 |
| Haiku 5.5 (fastest) | `claude-haiku-5-5` | 1M | 128K | 0.10 / 0.50 for prompts up to 100K tokens; 0.50 / 2.50 above |
| Haiku 4.5 (previous) | `claude-haiku-4-5-20251001` (alias `claude-haiku-4-5`) | 200K | 64K | 1 / 5 |

Haiku 4.5 is still active; its retirement is "not sooner than 2026-10-15", so
plan the move to Haiku 5.5. Fable 5.1 (10 / 50), Opus 5.5 (4 / 20) and Sonnet
5.5 (2 / 10) stay available, as do Fable 5, Opus 4.6 to 5 and Sonnet 4.6/5.
Opus 4.5 (`claude-opus-4-5-20251101`) is deprecated and retires 2027-01-22; use `claude-opus-5-6`. <!-- valid-until: 2027-01-22 -->
Sonnet 4.5 (`claude-sonnet-4-5-20250929`) retired on the Claude API on 2026-11-30: requests now return a 404 `not_found_error`. The recommended replacement is `claude-sonnet-5-6` (deprecations page).

## When to use / scenarios
- Agentic coding, multi-step tool use, computer-use style workflows.
- Long-document work (contracts, filings, codebases) using the 1M window.
- Enterprise teams that must stay inside AWS/GCP/Azure: same models via
  Bedrock/Vertex/Foundry (IDs differ, see overview page).
- High-volume classification/extraction: Haiku tier; escalate hard cases up.
- Not for: on-prem/air-gapped needs (no open weights) - see [[meta-llama]],
  [[qwen]], [[mistral]]; embeddings (Anthropic has no embedding model, see
  [[embedding-models]]).

## Setup & code
```bash
pip install anthropic
export ANTHROPIC_API_KEY=...
```
```python
import anthropic

client = anthropic.Anthropic()
msg = client.messages.create(
    model="claude-sonnet-5-6",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Summarise this invoice policy in 3 bullets: ..."}],
)
print(msg.content[0].text)
```

## Choosing / trade-offs
- Start on Opus 5.6 per Anthropic's guidance; move to Fable only if evals still
  fall short at higher effort; drop to Sonnet/Haiku when latency or cost
  dominate and evals hold.
- Haiku 5.5 is the only current tier priced by prompt length: past 100K prompt
  tokens (cache reads count) the whole request costs five times as much.
- Higher `effort` and thinking raise quality and cost/latency.
- Use cache + batch for repeated prefixes and offline jobs (see
  [[prompt-caching-and-cost]]).

## Gotchas
- Pricing, IDs and retirement dates change; re-check the overview page.
- Sampling parameters are deprecated on Claude 4.7 and later models (Opus 4.7
  onward, including every 5.x model in the table): a non-default `temperature`,
  `top_p` or `top_k` returns a 400 error. The API still accepts them on older
  models such as Haiku 4.5, but the Python SDK v1.0+ removes the three
  parameters, so passing one raises `TypeError` whatever the model. Omit them
  and steer output through the prompt. API version `2026-10-21` removes the
  parameters outright, so sending any value fails there (deprecations page,
  "API parameter deprecations").
- Fable 5.2 and Opus 5.6 carry data-retention requirements; if you need zero
  data retention, the overview page points to Opus 5.5.
- The newer tokenizer yields ~555k words per 1M tokens (fewer than older models).
- Bedrock/Vertex IDs and retirement dates differ from the first-party API.
- Max output above 128K (up to 300K) needs the Message Batches API plus the
  `output-300k-2026-03-24` beta header.
- Pin the ID in production; do not rely on aliases for pre-4.6 models.

## Related
- [[model-selection]] - choosing across providers.
- [[tool-calling]] - Claude tool use.
- [[prompt-caching-and-cost]] - cutting cost on repeated context.
- [[reasoning-models]] - adaptive/extended thinking concepts.
- [[long-context]] - using large windows well.

## References
- https://platform.claude.com/docs/en/about-claude/models/overview
- https://platform.claude.com/docs/en/about-claude/pricing
- https://platform.claude.com/docs/en/about-claude/model-deprecations
