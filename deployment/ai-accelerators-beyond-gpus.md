---
title: AI accelerators beyond GPUs (TPU, Trainium, Maia)
category: deployment
tags: [tpu, trainium, inferentia, maia, hardware, inference, cost, capacity, xla]
use_cases:
  - "decide whether to serve a model on TPUs or Trainium instead of GPUs"
  - "estimate whether a cheaper accelerator hour is actually cheaper per token"
  - "port an inference workload to a non-CUDA accelerator without rewriting the model"
  - "plan capacity when GPUs of the size you want are unobtainable"
status: draft
last_verified: 2026-12-25
sources:
  - https://blog.google/products/google-cloud/ironwood-tpu-age-of-inference/
  - https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-google-tpu-things-to-know/
  - https://thenextweb.com/news/google-ironwood-tpu-inference-cloud-next
---

# AI accelerators beyond GPUs (TPU, Trainium, Maia)

## Summary
Every large cloud now sells its own AI silicon alongside Nvidia GPUs: Google TPUs,
AWS Trainium and Inferentia, Microsoft Maia. For inference on a model the vendor's
stack already supports, they can be markedly cheaper per token and - often more
decisive - actually available. The cost is portability: you leave CUDA, and with
it most custom kernels, niche libraries and the assumption that any GitHub
repository will just run.

## Key concepts
- **Memory bandwidth decides decode throughput,** not peak FLOPS. Google reports
  Ironwood (its seventh-generation TPU, described as its first optimised for
  inference) at 192 GB of HBM3e per chip and 7.37 TB/s of HBM bandwidth per chip,
  4.5x Trillium's, with about 4.6 petaFLOPS of peak FP8 compute and pods scaling
  to 9,216 chips.
- **The interconnect is the product.** A pod with a fast fabric lets one model
  span many chips; comparing single chips misses what large-model serving buys.
- **Compiler, not kernels.** TPUs run through XLA and Trainium through its own
  compiler: you express the model in a supported framework and the compiler emits
  device code. A hand-written CUDA kernel has no equivalent.
- **Support matrix first.** Mainstream transformer architectures in JAX/PyTorch
  are well covered; a new attention variant, a custom quantization scheme or an
  exotic sampler may not be.
- **Numerics differ.** FP8 and FP4 support, rounding and default accumulation
  differ per chip, so outputs are not bit-identical to a GPU run.
- **Vendor specs are peak marketing figures.** Benchmark your model, your batch
  size and your sequence lengths ([[llm-load-testing-and-benchmarking]]).

## When to use / scenarios
- Steady, high-volume inference of a well-supported model, where a 20-40% cost
  change is real money.
- You cannot get GPU capacity in the region or quantity you need.
- You are already deep in one cloud's managed stack and the model is offered
  there ([[managed-cloud-ai-platforms]]).
- Large-scale training where the vendor's pod fabric and reserved capacity beat
  what you can rent in GPUs.
- **Not** for research with fast-changing custom kernels, or anything depending on
  a CUDA-only library.
- **Not** for small or spiky traffic: engineering time to port dwarfs the savings.

## Setup & code
Serving on these devices means using the vendor's runtime and a supported model
revision. Before any port, do the arithmetic that decides it: cost per million
tokens, including the throughput you actually measure, not the quoted FLOPS.

```python
"""Does the cheaper accelerator win? Compare on cost per million output tokens."""
HOURS = 3600


def cost_per_million_tokens(price_per_hour, chips, tokens_per_second, utilisation=0.6):
    """Measured decode throughput for the whole replica, not a per-chip peak."""
    tokens_per_hour = tokens_per_second * HOURS * utilisation
    return price_per_hour * chips / tokens_per_hour * 1e6


# Replace every number with your own quote and your own measured throughput.
options = [
    # name, price per chip-hour, chips per replica, measured tokens/s per replica
    ("gpu-baseline", 3.20, 8, 2400),
    ("accelerator-a", 1.90, 8, 1700),
    ("accelerator-b", 2.40, 4, 1100),
]
for name, price, chips, throughput in options:
    usd = cost_per_million_tokens(price, chips, throughput)
    print(f"{name:14s} {usd:7.2f} USD per 1M output tokens "
          f"({throughput / chips:.0f} tok/s per chip)")

# The port only pays back if the saving clears the engineering cost.
baseline = cost_per_million_tokens(3.20, 8, 2400)
best = min(cost_per_million_tokens(p, c, t) for _, p, c, t in options[1:])
monthly_tokens = 2_000e6
saving = (baseline - best) * monthly_tokens / 1e6
print(f"monthly saving at {monthly_tokens / 1e6:.0f}M tokens: {saving:,.0f} USD")
print(f"break-even on 3 engineer-weeks (~30k USD): {30000 / saving:.1f} months"
      if saving > 0 else "no saving: stay on the baseline")
```

Run the same comparison at your real p95 input length and batch size; throughput
on short prompts says nothing about a long-context workload
([[disaggregated-prefill-and-kv-cache-offloading]]).

## Choosing / trade-offs
- **Price per hour vs throughput:** a 40% cheaper chip that serves 30% fewer
  tokens is a 15% saving, not 40%. Always normalise per token.
- **Committed capacity vs on-demand:** these chips are usually cheapest on a
  one- or three-year commitment, which is also a lock-in decision.
- **Portability vs peak efficiency:** staying on PyTorch plus a compiler keeps you
  able to leave; vendor-specific serving stacks squeeze out more.
- **One accelerator vs a mix:** running GPU and non-GPU replicas behind one
  gateway hedges capacity risk at the cost of two serving stacks to maintain
  ([[llm-gateways-and-routing]]).
- **Generation timing:** vendors preview successors well before availability -
  Google previewed an eighth-generation TPU architecture while Ironwood was
  reaching general availability - so check what you can actually buy today.

## Gotchas
- A model card's "supported" often means one revision in one framework. Confirm
  your exact architecture, quantization and sampler.
- Cold starts and weight loading differ: large HBM is useless if loading weights
  takes minutes per replica ([[model-weight-loading-and-cold-starts]]).
- Outputs will not match GPU outputs token for token. Re-run your evals on the
  target hardware before swapping traffic ([[llm-evaluation]]).
- Quotas, not prices, are often the blocker; reserved capacity can take weeks.
- Observability tooling is GPU-centric. Check that your metrics exist on the
  device before you depend on them ([[inference-server-and-gpu-metrics]]).
- Comparative claims between vendors (for example one chip's FP4 performance
  against a competitor's) come from whichever vendor is announcing. Treat them as
  claims, and benchmark.

## Related
- [[gpu-cloud-options]] - renting GPUs, the baseline these are compared against.
- [[inference-servers-vllm]] - the serving layer you are porting.
- [[llm-load-testing-and-benchmarking]] - measuring the throughput the cost
  arithmetic needs.
- [[cost-and-latency]] - the wider cost picture, including caching and routing.
- [[quantizing-llms-for-serving]] - numeric formats, which differ per accelerator.
- [[energy-and-carbon-footprint-of-ai]] - the other per-token number these chips change.

## References
- Google, "Ironwood: The first Google TPU for the age of inference":
  https://blog.google/products/google-cloud/ironwood-tpu-age-of-inference/
- Google, "3 things to know about Ironwood, our latest TPU":
  https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-google-tpu-things-to-know/
- The Next Web, "Google splits its next TPU in two": https://thenextweb.com/news/google-ironwood-tpu-inference-cloud-next
