---
title: Energy and carbon footprint of AI
category: deployment
tags: [sustainability, energy, carbon, pue, water, reporting, efficiency, cost]
use_cases:
  - "estimate the energy and carbon cost of serving a feature, per request"
  - "answer a procurement or sustainability questionnaire about an AI feature"
  - "cut the footprint of an existing LLM deployment without hurting quality"
  - "judge a published per-prompt energy figure before quoting it"
status: draft
last_verified: 2026-12-25
sources:
  - https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference
  - https://arxiv.org/abs/2508.15734v1
  - https://blog.google/company-news/outreach-and-initiatives/sustainability/google-ai-energy-efficiency/
---

# Energy and carbon footprint of AI

## Summary
Sooner or later someone asks what an AI feature costs the planet, usually in a
procurement questionnaire or a sustainability report. Published per-prompt figures
vary by orders of magnitude because they measure different things: some count only
the accelerator, others include idle capacity, host machines and data-centre
overhead. The engineering answer is to build your own estimate from tokens, device
power and grid intensity, state its boundary, and note that the same changes that
cut energy - batching, caching, smaller models - also cut your bill.

## Key concepts
- **Boundary is everything.** Google's published methodology counts active
  accelerator power, host system energy, idle machine capacity and data-centre
  overhead; on that basis it puts the median Gemini Apps text prompt at 0.24 Wh,
  0.03 gCO2e and 0.26 mL of water, substantially lower than many public estimates
  of narrower or broader scope.
- **PUE** (power usage effectiveness) scales IT power to facility power; Google
  reports a fleet-wide average of 1.09. Multiply device energy by PUE to get
  facility energy.
- **Grid intensity** (gCO2e/kWh) varies by region and hour, so the same workload
  emits several times more in one region than another. Market-based and
  location-based accounting give different answers; say which you used.
- **Efficiency moves fast.** Google reports the energy and total carbon footprint
  of its median text prompt falling 33x and 44x respectively over a recent
  12-month period, so a figure more than a year old is not usable.
- **Training vs inference.** Published inference methodologies often exclude
  training entirely; amortising training over served requests is a separate,
  assumption-heavy calculation.
- **Water.** Cooling consumes water, reported through water usage effectiveness,
  and matters more than carbon in some regions.

## When to use / scenarios
- A customer, investor or regulator asks for the footprint of an AI feature.
- Choosing between a hosted API and self-hosting, where you control utilisation.
- Capacity planning in a region with constrained grid or water supply.
- Justifying efficiency work: the same levers cut cost and footprint, so the
  business case is usually already there ([[cost-and-latency]]).
- **Not** for comparing vendors on their own published numbers. Different
  boundaries make those figures incomparable.

## Setup & code
Estimate from what you can measure: tokens served, measured throughput per device,
device power, PUE and grid intensity. Keep the boundary explicit in the output so
nobody quotes the number without it.

```python
"""Per-request energy and carbon, with the boundary written into the result."""


def footprint(tokens, tokens_per_second, device_watts, host_watts=200.0,
              utilisation=0.6, pue=1.1, grid_g_per_kwh=350.0):
    """Energy (Wh) and carbon (gCO2e) for one request.

    Boundary: accelerator + host + idle capacity (via utilisation) + facility
    overhead (via PUE). Excludes training, networking, client device, embodied
    emissions of the hardware.
    """
    device_seconds = tokens / tokens_per_second
    it_watts = device_watts + host_watts
    wh = it_watts * device_seconds / 3600 / utilisation * pue
    return wh, wh / 1000 * grid_g_per_kwh


for name, tokens, tps, watts in [("short answer, 8B model", 300, 160, 350),
                                 ("long answer, 70B model", 1200, 45, 700),
                                 ("agent run, 20 LLM calls", 20 * 900, 45, 700)]:
    wh, co2 = footprint(tokens, tps, watts)
    print(f"{name:26s} {wh:7.3f} Wh  {co2:6.2f} gCO2e")

# The levers, in order of effect. Each also cuts the invoice.
base_wh, _ = footprint(1200, 45, 700)
print(f"\nbaseline                 {base_wh:.3f} Wh")
print(f"cache hit (40% of calls) {base_wh * 0.6:.3f} Wh   # prompt or semantic cache")
print(f"smaller model, same task {footprint(1200, 160, 350)[0]:.3f} Wh")
print(f"higher utilisation 0.6->0.85 {footprint(1200, 45, 700, utilisation=0.85)[0]:.3f} Wh")
print(f"cleaner region 350->50 g/kWh {footprint(1200, 45, 700, grid_g_per_kwh=50)[1]:.2f} gCO2e")
```

Device power should come from your own telemetry, not a datasheet maximum
([[inference-server-and-gpu-metrics]]); throughput from a load test at your real
sequence lengths ([[llm-load-testing-and-benchmarking]]).

## Choosing / trade-offs
- **Smaller model vs bigger model:** routing easy traffic to a small model is
  usually the single largest cut, measured against quality on your evals
  ([[small-language-models]], [[llm-gateways-and-routing]]).
- **Batching vs latency:** higher batch sizes raise utilisation and cut energy per
  token, at the cost of time-to-first-token.
- **Caching:** a cache hit is close to free in both senses
  ([[prompt-caching-and-cost]], [[semantic-caching]]).
- **Region choice:** moving inference to a low-carbon region cuts emissions
  without touching the model, but may conflict with data-residency rules.
- **Self-hosted vs API:** self-hosting gives you measurable, controllable
  utilisation; a hosted API at high aggregate utilisation may well be lower per
  request than your half-idle cluster.
- **Reasoning and agents:** long chains multiply tokens per task. Measure per
  completed task, not per call ([[test-time-compute-scaling]]).

## Gotchas
- Quoting a vendor's per-prompt figure for your own workload is wrong twice: the
  boundary and the model differ.
- Point-in-time figures age fast. Google's own numbers are described as a
  point-in-time analysis of May 2025 data, with the water figure applying its 2024
  fleetwide water usage effectiveness, and it states the results have not been
  verified by an independent third party.
- Idle capacity dominates a low-traffic deployment: a reserved GPU doing nothing
  still draws power, so utilisation is a footprint metric.
- Embodied emissions of the hardware are excluded from most published figures.
- Averages hide the tail. A handful of long-context agent runs can outweigh
  millions of short prompts.
- Do not state a footprint without its boundary and date; a sustainability claim
  is a factual claim and may be a regulated one ([[ai-regulation-checklist]]).

## Related
- [[cost-and-latency]] - the same levers, measured in money.
- [[llm-cost-calculator]] - the token arithmetic this reuses.
- [[ai-accelerators-beyond-gpus]] - hardware choices that change energy per token.
- [[quantizing-llms-for-serving]] - fewer bits, less memory traffic, less energy.
- [[inference-server-and-gpu-metrics]] - where the power and utilisation numbers
  come from.
- [[ai-regulation-checklist]] - disclosure duties that may apply to these claims.

## References
- Google Cloud, "Measuring the environmental impact of AI inference":
  https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference
- "Measuring the environmental impact of delivering AI at Google scale" (arXiv):
  https://arxiv.org/abs/2508.15734v1
- Google, "Our approach to energy innovation and AI's environmental footprint":
  https://blog.google/company-news/outreach-and-initiatives/sustainability/google-ai-energy-efficiency/
