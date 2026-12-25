---
title: AI weather forecasting
category: ml
tags: [weather, forecasting, aifs, graphcast, gencast, ensembles, crps, science, geospatial]
use_cases:
  - "decide whether to use an AI weather model instead of a physical NWP forecast"
  - "add wind, temperature or precipitation forecasts to an energy or logistics model"
  - "score a probabilistic forecast properly instead of with RMSE alone"
  - "understand why a data-driven forecast degraded after an upstream analysis change"
status: draft
last_verified: 2026-12-25
sources:
  - https://www.ecmwf.int/en/about/media-centre/aifs-blog/2026/farewell-external-ai-models
  - https://www.ecmwf.int/en/forecasts/datasets/aifs-machine-learning-data
  - https://www.noaa.gov/news-release/noaa-deploys-new-generation-of-ai-driven-global-weather-models
---

# AI weather forecasting

## Summary
Data-driven weather models learn the map from one atmospheric state to the next
from reanalysis data, then roll that map forward. They produce a global forecast
in minutes on one accelerator, where a physical model needs a supercomputer, and
they are now operational: ECMWF runs its own AIFS, and NOAA has deployed an
AI-driven global suite. For most applications you consume these forecasts rather
than train one, so the engineering problem is ingestion, scoring and knowing the
failure modes.

## Key concepts
- **Autoregressive rollout.** The model predicts the state a few hours ahead and
  is fed its own output, so errors compound with lead time and fields drift
  toward blurry, over-smoothed means.
- **Deterministic vs probabilistic.** A single trajectory minimises RMSE by
  blurring; ensemble/diffusion models sample plausible trajectories and are the
  right tool for extremes and for anything with a cost asymmetry.
- **The initial state still comes from physics.** Data-driven models are
  initialised from an operational analysis, so data assimilation remains the
  physical centres' job and the AI model inherits its quality. ECMWF reported
  that data-driven models lost skill after an upstream change of initial
  conditions, with GraphCast showing the largest RMSE degradation.
- **Not every field is predicted.** ECMWF cites Aurora's lack of precipitation
  forecasts as limiting its utility. Check the variable list before designing
  around a model.
- **Proper scoring.** Use CRPS (or a threshold-based Brier score) for ensembles;
  RMSE on an ensemble mean rewards exactly the smoothing you want to avoid.

## When to use / scenarios
- Energy: day-ahead wind and solar generation, demand forecasting, hedging.
- Logistics and agriculture: routing, spraying and harvest windows where a
  cheap, frequently refreshed forecast beats a 6-hourly one.
- Any downstream model that needs many forecast scenarios: sampling 50 members
  from a fast model is affordable where running 50 physical members is not.
- Screening and research: thousands of rollouts for sensitivity studies.
- **Not** for severe-weather warnings on your own authority. Operational centres
  issue warnings; a self-run rollout is an input, not a product.
- **Not** when you need a variable the model does not output, or guaranteed
  physical conservation. Use the physical forecast ([[time-series-forecasting]]
  for the general framing).

## Setup & code
ECMWF publishes AIFS forecast data as a dataset you can pull like any other
product, and research models publish weights on GitHub. Start by consuming a
public forecast; train nothing. The work that pays off is scoring the forecast
against observations on *your* variable, at *your* lead times.

```python
"""Score a deterministic forecast and an ensemble properly on the same truth."""
import numpy as np

rng = np.random.default_rng(0)
truth = np.array([11.2, 13.8, 9.1, 15.4, 12.0])          # observed 2m temperature
deterministic = np.array([11.9, 12.9, 10.2, 13.9, 12.6])  # one smoothed trajectory
ensemble = deterministic[:, None] + rng.normal(0, 1.6, size=(truth.size, 50))


def crps(members, observed):
    """Continuous ranked probability score, ensemble form. Lower is better;
    with one member it reduces to absolute error, so it compares the two fairly."""
    m = np.sort(members, axis=1)
    accuracy = np.abs(m - observed[:, None]).mean(axis=1)
    spread = np.abs(m[:, :, None] - m[:, None, :]).mean(axis=(1, 2)) / 2
    return accuracy - spread


rmse = np.sqrt(((deterministic - truth) ** 2).mean())
print(f"deterministic RMSE {rmse:.2f} C")
print(f"deterministic CRPS {crps(deterministic[:, None], truth).mean():.2f} C")
print(f"ensemble CRPS      {crps(ensemble, truth).mean():.2f} C")

# Decision-relevant check: does the ensemble get the tail right?
threshold = 14.0
predicted_p = (ensemble > threshold).mean(axis=1)
observed = (truth > threshold).astype(float)
print(f"Brier score for >{threshold} C: {((predicted_p - observed) ** 2).mean():.3f}")
print(f"ensemble spread {ensemble.std(axis=1).mean():.2f} C vs error "
      f"{np.abs(ensemble.mean(axis=1) - truth).mean():.2f} C")
```

The last two lines are the calibration check to run every week: if mean spread is
far below mean error, the ensemble is overconfident and your downstream risk
numbers are wrong.

## Choosing / trade-offs
- **Operational AI model vs research weights:** ECMWF's AIFS Single has been
  operational since 25 February 2025 and its ensemble since 1 July 2025, upgraded
  to AIFS ENS v2 on 12 May 2026; research models age fast. ECMWF stopped
  producing graphical products from Aurora, FourCastNet, GraphCast and
  Pangu-Weather alongside the v2 implementation, noting they are increasingly out
  of date and that GraphCast and FourCastNet have been superseded by
  probabilistic models from their own research groups.
- **Self-hosting vs consuming:** running a rollout yourself buys custom lead
  times and many members; consuming a published forecast buys reliability and no
  GPU bill.
- **Fine-tuning on local observations** can fix systematic bias at your sites at
  the cost of a retraining pipeline; NOAA built its AI-driven suite on GraphCast
  as an initial foundation and fine-tuned it on its own Global Data Assimilation
  System analyses, launching in February 2026.
- **Global vs limited-area:** global models at ~0.25 degrees miss convective and
  terrain-driven detail; downscaling or a local model is a separate step.

## Gotchas
- Benchmarks are usually reported against reanalysis, not station observations.
  Your site's error will be larger.
- Model skill is not stationary: an upstream analysis or model-version change
  shifts the error distribution, so pin versions and re-baseline after upgrades.
- Over-smoothing means a deterministic AI forecast systematically understates
  extremes; never feed one into a tail-risk calculation.
- Reported resolutions and configurations differ between write-ups of the same
  model. Confirm on the provider's own page before building around a number.
- Licences on research weather models vary and some forbid operational or
  commercial use ([[model-licenses]]).

## Related
- [[time-series-forecasting]] - the general forecasting framing, baselines and
  backtesting discipline.
- [[geospatial-ml]] - working with gridded and georeferenced data.
- [[satellite-and-remote-sensing]] - the observational side of Earth data.
- [[physics-informed-neural-networks]] - the other route to learned physics,
  constraint-based rather than data-driven.
- [[conformal-prediction-and-uncertainty]] - putting calibrated intervals on a
  downstream model that consumes these forecasts.

## References
- ECMWF, "Farewell to the external AI models" (AIFS blog, 2026):
  https://www.ecmwf.int/en/about/media-centre/aifs-blog/2026/farewell-external-ai-models
- ECMWF, "AIFS machine learning data":
  https://www.ecmwf.int/en/forecasts/datasets/aifs-machine-learning-data
- NOAA, "NOAA deploys new generation of AI-driven global weather models":
  https://www.noaa.gov/news-release/noaa-deploys-new-generation-of-ai-driven-global-weather-models
