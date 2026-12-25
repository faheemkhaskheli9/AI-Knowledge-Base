---
title: Meta Llama models
category: models
tags: [llama, meta, open-weights, moe, self-hosting, community-license]
use_cases:
  - "self-host an open-weight LLM for on-prem document Q&A"
  - "fine-tune a Llama model on proprietary support transcripts"
  - "check whether Llama's license allows our commercial product"
  - "run an open multimodal model behind our firewall for a hospital"
status: draft
last_verified: 2026-12-25
sources:
  - https://huggingface.co/meta-llama
  - https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/
  - https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE
  - https://ai.meta.com/blog/introducing-muse-spark-meta-model-api/
  - https://huggingface.co/meta-models
---

# Meta Llama models

## Summary
Llama is Meta's family of open-weight LLMs, distributed on Hugging Face under a
custom "Llama Community License" (not an OSI open-source license). Llama 4 is
the newest open generation visible on Meta's Hugging Face org: natively
multimodal mixture-of-experts models. No new Llama generation has appeared since
April 2025: Meta's newer work ships under the **Muse** name, partly as an API
(Muse Spark) and partly as open weights on a separate Hugging Face org.

## Key concepts
- Llama 4 Scout: 17B active parameters, 16 experts. Llama 4 Maverick: 17B
  active, 128 experts (source: Meta HF org page).
- Muse (2026): Muse Spark is the closed API model (Muse Spark 1.1 launched at
  $1.25 / $4.25 per 1M input / output tokens). The `meta-models` HF org has open
  weights: `Muse-Glimmer-1.5-30B` (December 2026; Apache 2.0, dense 30B, image
  and video input, 1M+ context, NVFP4 and INT4 variants for local use), the
  earlier `Muse-Glimmer-30B`, and `Muse-Spark-Open-816B-A42B` (gated, own
  licence). None of these uses the Llama licence.
- Older generations remain popular and easy to run: Llama 3.1 (8B-405B), 3.2
  (1B/3B text, 11B/90B vision), 3.3 (70B text).
- Companion safety models: Llama Guard, Prompt Guard.
- Access is gated: accept the license on the HF repo page, then `huggingface-cli
  login`.
- License is custom. The Llama 4 Community License grants free use,
  modification and redistribution, but: include the license and a "Built with
  Llama" notice when you distribute; start the name of any model trained or
  fine-tuned on Llama (or its outputs) with "Llama" if you distribute it;
  follow the Acceptable Use Policy; and if your products had over 700M monthly
  active users on the release date, you need a separate license from Meta
  (Llama 4 LICENSE in meta-llama/llama-models). Older generations have their
  own license versions; see [[model-licenses]].

## When to use / scenarios
- On-prem or VPC deployments where data cannot go to an API (healthcare,
  finance, government).
- Fine-tuning on domain data with LoRA ([[fine-tuning-and-peft]]).
- Edge/local use with small Llama 3.2 1B/3B ([[small-language-models]]).
- Not for: projects needing a permissive license with no conditions - prefer
  Apache/MIT models such as [[qwen]], [[mistral]] (Apache variants), [[deepseek]].
- Check whether newer open models (Qwen, DeepSeek, Gemma) beat Llama 4 on your
  evals; in 2026 several do on cost/quality.

## Setup & code
```bash
pip install transformers accelerate
huggingface-cli login   # after accepting the license on the model page
```
```python
from transformers import pipeline

pipe = pipeline("text-generation", model="meta-llama/Llama-3.3-70B-Instruct", device_map="auto")
out = pipe([{"role": "user", "content": "List 3 risks of self-hosting LLMs."}], max_new_tokens=200)
print(out[0]["generated_text"][-1]["content"])
```
For serving use vLLM ([[inference-servers-vllm]]) or Ollama ([[ollama]]).

## Choosing / trade-offs
- MoE models need memory for all experts even though few are active; check
  VRAM for the total parameter count, not the active count.
- 70B dense needs multi-GPU or aggressive quantization ([[quantization]]).
- Hosted Llama (cloud providers) trades privacy for zero ops.

## Gotchas
- "Open weights" is not "open source"; conditions apply.
- Gated downloads fail in CI without a token.
- Context-length claims differ by deployment; verify on the model card.
- Chat templates differ between Llama versions; use `apply_chat_template`.

## Related
- [[safety-classifier-models]] - Llama Guard and Prompt Guard compared with other safety classifiers.
- [[model-licenses]] - license comparison.
- [[model-selection]] - open vs closed.
- [[huggingface-transformers]] - loading models.
- [[mixture-of-experts]] - why active != total params.

## References
- Muse Glimmer 1.5 card: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B
- Muse Spark API: https://ai.meta.com/blog/introducing-muse-spark-meta-model-api/
- https://huggingface.co/meta-llama
- https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/
- https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE
