---
title: Scientific research agents (literature search, citation checking, simulated hypothesis tests)
category: llm-apps
tags: [research-agent, literature-review, citation-verification, openalex, crossref, arxiv, retraction, hypothesis-testing, simulation, reproducibility]
use_cases:
  - "build a literature-review agent whose references and quotes can be trusted"
  - "detect invented, mismatched or retracted references in a paper"
  - "let an LLM propose hypotheses and test them in simulation without fooling itself"
status: draft
last_verified: 2026-12-29
sources:
  - https://developers.openalex.org/guides/authentication
  - https://help.openalex.org/access/pricing/
  - https://semanticscholar.org/product/api
  - https://arxiv.org/abs/2602.23452
  - https://arxiv.org/html/2602.06718
  - https://arxiv.org/pdf/2602.05930
---

# Scientific research agents (literature search, citation checking, simulated hypothesis tests)

## Summary
A research agent is a fixed pipeline (search, read, note, write, audit) more than a free agent loop. Trust comes from checks done by code: quotes matched against the source text, references looked up in databases, and statistics with a decision rule fixed in advance. The LLM proposes; code decides.

## Key concepts
- **Paper databases**: OpenAlex (search, abstracts, open-access PDF links, `is_retracted`), Crossref (DOI records; `updated-by` entries carry Retraction Watch retractions), arXiv (preprints, Atom XML). Semantic Scholar offers a keyed API with an introductory limit of 1 request per second.
- **OpenAlex budget**: a free key gives $1 of usage per day; without a key, $0.10 per day shared per IP address. A search request reported a cost of $0.001 in its response headers (checked 2026-12-29).
- **Fabricated references are common**: GhostCite tested 13 LLMs and reports hallucination rates from 14.23% to 94.93%. Another study analysed 100 fabricated citations found in 53 accepted NeurIPS 2025 papers. CiteAudit is a benchmark for detecting them.
- **Quote-first notes**: every note or verdict carries an exact quote; if the quote is not in the source text, drop the note.
- **2x2 mechanism test**: run control and treatment, each with the proposed cause on and off. If the effect stays with the cause off, the explanation is wrong even though the effect is real.

## When to use / scenarios
- Literature reviews, reference checks before submission, claim checks against cited papers.
- Simulated hypothesis tests for processes a small model can represent (queues, spread, learning). Results show what follows from the assumptions, not what is true in the world.

## Setup & code
Match a quote against PDF text while ignoring line breaks and hyphenation, but keeping signs and decimals:
```python
import re
import unicodedata

def squash(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"(?<!\w)[-\u2212](?=\d)", "~", s)      # minus sign, not a hyphen
    s = re.sub(r"(?<=\d)[.](?=\d)", "\u00b7", s)        # decimal point, not a full stop
    return re.sub(r"[^\w~\u00b7<>=%]|_", "", s)

page = "Accuracy reached 0.92 on the test\nset, a signifi-\ncant gain. Change was -0.5 points."
print(squash("0.92 on the test set, a significant gain") in squash(page))
print(squash("Change was 0.5 points") in squash(page))
# Expected output:
# True
# False
```

## Choosing / trade-offs
- **Fixed pipeline vs agent loop**: the pipeline has a known cost and is easy to audit; use a loop only for open-ended follow-up searches, with a cap.
- **Small vs strong model**: in one build, a small model was fine for notes and claim checks, but its simulation code repeatedly failed review; a stronger model for the few design and coding calls fixed that.

## Gotchas
- **An outage is not a missing paper.** Report "could not check", never "not found", when a database fails.
- **DOI present but wrong**: compare the title at the DOI with the cited title.
- **One decision rule, written by code.** If the LLM also writes a refutation rule, the plan and the verdict can contradict each other.
- **Foregone conclusions**: LLMs like to give one condition a handicap and then "find" it worse. Review plans before locking them.
- **Repairing crashed code**: show the model the error only, never the results, or it will tune towards a positive finding.
- **Slow downloads**: an HTTP read timeout only fires on silence; add an overall deadline.
- **Papers and generated code are untrusted**: see [[prompt-injection]] and [[sandboxed-code-execution]].

## Related
- [[autonomous-scientific-discovery]] - experiment protocols, controls and discovery benchmarks.
- [[web-search-and-grounding]] - web search tools and deep-research agents.
- [[hallucination-and-grounding]] - why models invent sources.
- [[long-document-summarization]] - reading papers longer than the context.
- [[sandboxed-code-execution]] - running generated simulations safely.

## References
- OpenAlex authentication: https://developers.openalex.org/guides/authentication
- OpenAlex pricing: https://help.openalex.org/access/pricing/
- Semantic Scholar API: https://semanticscholar.org/product/api
- CiteAudit: https://arxiv.org/abs/2602.23452
- GhostCite: https://arxiv.org/html/2602.06718
- Fabricated citations at NeurIPS 2025: https://arxiv.org/pdf/2602.05930
