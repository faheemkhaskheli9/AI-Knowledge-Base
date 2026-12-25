---
title: Model cards and dataset documentation
category: deployment
tags: [model-cards, datasheets, documentation, governance, compliance, annex-iv, transparency, mlops]
use_cases:
  - "write a model card that is actually useful to the next team"
  - "document a training or evaluation dataset before it becomes undocumented forever"
  - "cover the technical-documentation questions an auditor or customer will ask"
  - "generate documentation from the pipeline instead of writing it by hand"
status: draft
last_verified: 2026-12-25
sources:
  - https://arxiv.org/html/2508.08804v1
  - https://arxiv.org/pdf/2611.26050
  - https://arxiv.org/pdf/2305.18615
---

# Model cards and dataset documentation

## Summary
A model card says what a model is for, what it was trained and evaluated on, and
where it fails; a datasheet does the same for a dataset. They started as community
proposals and have become de-facto practice, which is why regulators, customers
and security reviewers now ask for them. Most published cards cover the technical
basics and skip exactly the parts that matter later: limitations, safety
evaluation and environmental impact.

## Key concepts
- **Model card:** intended use, out-of-scope use, training data summary,
  evaluation data and metrics broken down by relevant slice, limitations, ethical
  considerations, contact and version.
- **Datasheet:** questions on a dataset's purpose, composition, collection
  process, distribution, maintenance and impact - the framework that set the
  de-facto standard for dataset documentation.
- **Slice-level results, not one number.** A single accuracy figure hides the
  subgroup where the model fails ([[fairness-and-bias-in-ml]]).
- **Known gaps in practice.** Studies scoring published model cards against
  regulatory documentation requirements find the technical details usually
  present while safety and interpretability information is largely missing, and
  sections such as limitations and environmental impact rarely filled.
- **Coverage follows attention:** one study of a public model hub found 86% of the
  100 most-downloaded datasets documented, against 7.9% of datasets with no
  downloads. Documentation does not happen by itself.
- **Lifecycle, not a launch artefact.** Research templates aimed at regulatory
  technical documentation argue that existing card formats do not cover the whole
  lifecycle; the card has to be updated at each retrain and evaluation.

## When to use / scenarios
- Publishing a model or dataset internally or externally.
- Answering a vendor security or procurement questionnaire.
- Preparing technical documentation for a regulated deployment
  ([[ai-regulation-checklist]]).
- Handover: the card is what the next team reads instead of asking you.
- Before deprecating a model, so the replacement inherits known limitations.
- **Not** as a substitute for evaluation. A card reports results; it does not
  create them ([[llm-evaluation]], [[model-evaluation-and-metrics]]).

## Setup & code
Generate the card from the pipeline so it cannot drift: the training run already
knows the dataset hash, the metrics, the slices and the model version. Hand-write
only the judgement sections, and fail the build when a required section is empty.

```python
"""Render a model card from run metadata, and refuse to ship an incomplete one."""
REQUIRED = ["intended_use", "out_of_scope_use", "training_data", "evaluation",
            "slice_metrics", "limitations", "owner"]


def render(card):
    missing = [k for k in REQUIRED if not card.get(k)]
    if missing:
        raise ValueError(f"model card incomplete: {', '.join(missing)}")
    lines = [f"# {card['name']} v{card['version']}", "",
             f"Owner: {card['owner']} | documented: {card['documented_on']}", ""]
    for key in REQUIRED:
        if key == "slice_metrics":
            lines += ["## Metrics by slice", "", "| slice | n | accuracy |", "|---|---|---|"]
            lines += [f"| {s} | {v['n']} | {v['accuracy']:.3f} |"
                      for s, v in card["slice_metrics"].items()]
            worst = min(card["slice_metrics"].items(), key=lambda kv: kv[1]["accuracy"])
            lines += ["", f"Worst slice: {worst[0]} at {worst[1]['accuracy']:.3f}.", ""]
        else:
            lines += [f"## {key.replace('_', ' ').capitalize()}", "", str(card[key]), ""]
    return "\n".join(lines)


card = {
    "name": "support-ticket-router", "version": "4.2", "owner": "ml-platform@example",
    "documented_on": "2026-12-25",
    "intended_use": "Route inbound support tickets to one of 12 queues.",
    "out_of_scope_use": "Not for prioritisation, staffing or any decision about a person.",
    "training_data": "tickets-2024-2026 (sha256 a1b2c3), English and German only.",
    "evaluation": "Held-out month, macro-F1 0.81; baseline keyword router 0.62.",
    "slice_metrics": {"english": {"n": 8200, "accuracy": 0.86},
                      "german": {"n": 1100, "accuracy": 0.74},
                      "long tickets >2k chars": {"n": 450, "accuracy": 0.69}},
    "limitations": "Degrades on mixed-language and very long tickets; unseen queues "
                   "are routed to the catch-all; no measurement after product renames.",
}
print(render(card)[:400], "...")
try:
    render({**card, "limitations": ""})
except ValueError as e:
    print("CI gate:", e)
```

Store the card next to the model version in the registry
([[model-registry-and-versioning]]) so every deployed artefact has one.

## Choosing / trade-offs
- **Template depth vs completion:** long regulatory templates get abandoned; a
  short card everyone fills beats an exhaustive one nobody does. Start short,
  gate it in CI, extend when a real question exposes a gap.
- **Generated vs written:** generated fields stay true and read like a database
  dump; the judgement sections must be written by a person.
- **Public vs internal cards:** internal cards can name customers, incidents and
  weak slices; a public card is a product claim and will be read adversarially.
- **One card per model vs per version:** per version is correct and only
  sustainable if generated.

## Gotchas
- A card copied from a previous model and lightly edited is worse than none; it
  launders stale claims.
- "Intended use" is the field that limits liability and the one most often left
  vague. Write the out-of-scope list first.
- Dataset documentation written after collection is guesswork. Capture provenance,
  consent and licence at collection time ([[data-labeling-and-synthetic-data]]).
- Evaluation sections age the moment the data distribution moves
  ([[online-learning-and-concept-drift]]).
- Standardisation is incomplete: one analysis notes the European Commission's
  draft standardisation request refrains from calling for standards on data,
  model or system documentation, leaving the technical detail open. Do not assume
  your template satisfies a specific legal requirement; check the obligation
  itself ([[ai-regulation-checklist]]).
- Cards are often the only place a model's licence is recorded. Record it
  ([[model-licenses]]).

## Related
- [[model-registry-and-versioning]] - where the card lives and how it is versioned.
- [[mlops-lifecycle]] - the pipeline that should emit the card automatically.
- [[fairness-and-bias-in-ml]] - the slice analysis a card has to report.
- [[ai-regulation-checklist]] - the obligations that turn documentation into a
  requirement.
- [[energy-and-carbon-footprint-of-ai]] - the environmental-impact section, with
  numbers you can actually compute.
- [[experiment-tracking]] - the run metadata the card is generated from.

- See also (SE KB): documentation that stays true because it is generated - https://github.com/faheemkhaskheli9/Software-Engineering-KnowledgeBase/blob/main/practices/documentation-practices.md

## References
- "TechOps: Technical Documentation Templates for the AI Act":
  https://arxiv.org/html/2508.08804v1
- "Studying AI Act Mentions: A first look at the impact of the European Union's AI
  regulation on Hugging Face": https://arxiv.org/pdf/2611.26050
- "Stronger Together: on the Articulation of Ethical Charters, Legal Tools, and
  Technical Documentation in ML": https://arxiv.org/pdf/2305.18615
