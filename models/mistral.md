---
title: Mistral models
category: models
tags: [mistral, open-weights, apache-2, ocr, voxtral, embeddings, europe]
use_cases:
  - "use a European-hosted LLM API for GDPR-sensitive workloads"
  - "self-host an Apache-2.0 multimodal model for internal tooling"
  - "run OCR on scanned invoices with a dedicated OCR model"
  - "deploy a small Ministral model on a laptop or edge box"
status: draft
last_verified: 2026-12-25
sources:
  - https://docs.mistral.ai/models
  - https://docs.mistral.ai/models/model-cards/mistral-small-4-0-26-03
  - https://docs.mistral.ai/resources/release-note/2026-10-06-mistral-large-4-public-preview
  - https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview
  - https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B
  - https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
  - https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview
---

# Mistral models

## Summary
Mistral AI (France) ships a mix of open-weight models and
"Premier" API-only models, via its La Plateforme API and cloud marketplaces.
The lineup covers general LLMs, small edge models, OCR, speech, code,
embeddings and moderation. Smaller open models use Apache 2.0; since Mistral
Large 4 the largest ones ship under a restricted "ecosystem" licence.

## Key concepts
- Open-weight (Apache 2.0): Mistral Small 4 (119B total, 6.5B active, 256K
  context, `reasoning_effort` of `none` or `high`), Ministral 3 (3B/8B/14B),
  Voxtral Mini Transcribe Realtime, Shieldstral 1.0 and the older Large 3.
- Mistral Large 4 (public preview since 2026-10-06): sparse MoE with about 1T
  total and 49B active parameters, 1M context, text and image input, and
  low/medium/high reasoning effort.
- Mistral 5 Nano (95B total, 6.7B active) and Flash (422B total, 24B active):
  public preview since 2026-12-17, 1M context, text and image input. They were
  pretrained jointly with NVIDIA; the weights are named `NemoChonk-*-Preview`.
- Ecosystem Open-Weight License (Large 4 and Mistral 5): commercial use is
  allowed, but offering the model itself as a service needs a separate licence.
  Trade press also reports a company-revenue threshold for Mistral 5; read the
  licence file before you plan on it ([[model-licenses]]).
- Premier (API-only): OCR 4.1/OCR 3, Voxtral Mini Transcribe 2, Codestral,
  Mistral Embed, Codestral Embed, Mistral Moderation 2.
- The catalogue page also lists third-party Z.ai GLM 5.3 (`zai-glm-5-3`, open,
  1M context).

Current IDs as of 2026-12-25 (sources: models page read through search results,
and the Hugging Face cards):

| Model | API ID | License |
|---|---|---|
| Mistral Large 4 (preview) | `mistral-large-4` | Mistral Ecosystem Open-Weight |
| Mistral 5 Nano / Flash (preview) | see the release note | Mistral 5 Ecosystem Open-Weight |
| Mistral Small 4 | `mistral-small-2603` | Apache 2.0 |
| Mistral Medium 3.5 | `mistral-medium-3-5` (also `mistral-medium-2604`); deprecated 2026-10-31, retires 2027-04-30, replaced by Large 4 <!-- valid-until: 2027-04-30 --> | Modified MIT |
| Mistral Large 3 | `mistral-large-2512`; deprecated 2026-10-31, retires 2027-04-30, replaced by Large 4 <!-- valid-until: 2027-04-30 --> | Apache 2.0 |
| Ministral 3 14B / 8B / 3B | `ministral-3-14b-2512`, `-8b-`, `-3b-` | Apache 2.0 |

Small 4 lists at $0.15 / $0.60 per 1M input / output tokens. Sources disagreed on
the Large 4 price, so take it from the pricing page.

## When to use / scenarios
- EU data-residency preference or vendor diversification away from US labs.
- Self-hosting with a clean Apache 2.0 license (Small 4, Ministral).
- Document digitisation: dedicated OCR models ([[ocr]], [[document-parsing]]).
- Speech: Voxtral for transcription/TTS ([[speech-to-text]]).
- Not for: the absolute frontier on agentic coding; benchmark against
  [[anthropic-claude]] / [[openai-gpt]] first.

## Setup & code
```bash
pip install mistralai
export MISTRAL_API_KEY=...
```
```python
import os
from mistralai import Mistral

client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
r = client.chat.complete(
    model="mistral-small-2603",
    messages=[{"role": "user", "content": "Extract the total from: 'Invoice total EUR 1,240.50'"}],
)
print(r.choices[0].message.content)
```
(If the SDK major version differs, check the docs; the 1.x client shown uses
`Mistral(...).chat.complete`.)

## Choosing / trade-offs
- Small 4 for cost-efficient general use; Large 4 for quality, if preview status
  and its licence are acceptable; Mistral 5 Nano when you want 1M context on one
  H100/H200 (per its card); Ministral for edge ([[small-language-models]]).
- Open weights give control; API gives zero ops and Premier-only features.

## Gotchas
- Dated IDs (`-2603`) are snapshots; aliases such as `-latest` may move.
- "Premier" models have a more restrictive commercial license than Apache ones.
- Retirement of an API ID does not affect weights you host: Apache-licensed
  Large 3 stays usable after its API ID is gone.
- Self-hosting Large 4 (about 1T parameters) or Mistral 5 Flash (the card lists
  8x H100 or 4x H200) needs serious GPU memory ([[inference-servers-vllm]]).

## Related
- [[model-licenses]] - Apache vs modified-MIT vs community licenses.
- [[model-selection]] - when to pick Mistral.
- [[small-language-models]] - Ministral for edge.

## References
- Models and deprecation table: https://docs.mistral.ai/models
- Small 4 card: https://docs.mistral.ai/models/model-cards/mistral-small-4-0-26-03
- Large 4 release note: https://docs.mistral.ai/resources/release-note/2026-10-06-mistral-large-4-public-preview
- Mistral 5 release note: https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview
- Large 4 weights: https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B
- Mistral 5 licence terms (press): https://www.infoworld.com/article/4263203/mistral-5-open-weight-models-put-a-1b-revenue-gate-on-enterprise-use.html
