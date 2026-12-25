---
title: Protein structure prediction and AI drug discovery
category: ml
tags: [proteins, alphafold, boltz, structure-prediction, binding-affinity, docking, drug-discovery, science]
use_cases:
  - "predict the 3D structure of a protein, or of a protein with a ligand bound"
  - "rank candidate molecules by predicted binding affinity before running assays"
  - "decide between a closed API model and an open-weight co-folding model"
  - "build a screening pipeline around a structure predictor without over-trusting it"
status: draft
last_verified: 2026-12-25
sources:
  - https://pmc.ncbi.nlm.nih.gov/articles/PMC11601547
  - https://jclinic.mit.edu/boltz-2-towards-accurate-and-efficient-binding-affinity-prediction/
  - https://www.csail.mit.edu/news/mit-releases-breakthrough-protein-binding-affinity-model-expanding-role-ai-drug-discovery
---

# Protein structure prediction and AI drug discovery

## Summary
Structure prediction turns an amino-acid sequence into 3D coordinates, and
co-folding models extend that to a complex: protein plus ligand, nucleic acid
or another protein. The current generation also scores how tightly a candidate
molecule binds, which is what a screening campaign actually needs. These models
replace weeks of wet-lab or free-energy computation with minutes of inference,
but they output a *hypothesis* with a confidence score, not a measurement.

## Key concepts
- **Structure vs co-folding.** AlphaFold2-era models fold a single chain;
  AlphaFold 3 and its open counterparts predict a joint structure for proteins,
  ligands, nucleic acids and ions in one pass.
- **Confidence scores.** Per-residue and per-interface confidences ship with the
  prediction. Low-confidence regions are often genuinely disordered, so treat
  them as a signal rather than noise, and never use mean confidence alone.
- **Affinity prediction.** Boltz-2 adds binding-affinity prediction on top of
  structure. Its authors report an average Pearson correlation of 0.62 on the
  held-out FEP+ (OpenFE) benchmark, comparable to free-energy perturbation while
  being over 1000x faster.
- **Open vs closed.** AlphaFold 3 was published in *Nature* without releasing
  code, which prompted a public letter from more than a thousand researchers.
  Boltz-1 was released as a fully open, commercially usable model reaching
  AlphaFold3's reported accuracy levels; Boltz-2 is open source under MIT,
  including code, weights and training data.
- **Licensing is the real constraint.** For commercial work the licence, not the
  benchmark table, usually decides the model. See [[model-licenses]].

## When to use / scenarios
- You have a sequence and no experimental structure, and you need a starting
  model for design, mutagenesis or docking.
- You have thousands of candidate ligands and want to triage them before
  ordering compounds: predict the complex, score affinity, keep the top slice
  for physics-based or wet-lab validation.
- You want to flag which parts of a designed protein are likely flexible.
- **Not** when the question is about a large conformational change between
  states: Boltz-2's authors note it struggles with those, and single-structure
  predictors give one snapshot, not an ensemble.
- **Not** as evidence of efficacy or safety. Predicted affinity is a prior for
  which experiment to run next.

## Setup & code
Open co-folding models run from GitHub with published weights; both the MIT
Jameel Clinic post and the CSAIL announcement link the Boltz release. Model
inference needs a GPU and MSA inputs, so the useful local work is usually
*around* the prediction: parsing the output, filtering by confidence and
turning coordinates into features. That part is plain Python.

```python
"""Filter a predicted structure by per-residue confidence and build a contact map."""
import numpy as np

# A predictor writes mmCIF/PDB with a confidence value in the B-factor column.
# Minimal stand-in: residue id, CA coordinate, per-residue confidence (0-100).
residues = [
    (1, (0.0, 0.0, 0.0), 95.1), (2, (3.8, 0.2, 0.1), 92.4),
    (3, (7.4, 1.1, 0.4), 88.0), (4, (10.9, 2.6, 1.0), 41.2),
    (5, (13.9, 4.9, 1.8), 38.7), (6, (16.1, 7.9, 2.1), 71.3),
    (7, (6.9, 4.6, 3.2), 90.2),
]
ids = np.array([r[0] for r in residues])
xyz = np.array([r[1] for r in residues], dtype=float)
confidence = np.array([r[2] for r in residues], dtype=float)

CONFIDENT = 70.0          # below this, the model is unsure where the residue is
low = ids[confidence < CONFIDENT]
print("low-confidence residues (likely flexible or wrong):", low.tolist())

# Contact map over confident residues only: distances below 8 A between CA atoms.
keep = confidence >= CONFIDENT
d = np.linalg.norm(xyz[keep, None, :] - xyz[None, keep, :], axis=-1)
contact = (d < 8.0) & ~np.eye(keep.sum(), dtype=bool)
pairs = [(int(ids[keep][i]), int(ids[keep][j]))
         for i, j in zip(*np.nonzero(np.triu(contact))) if ids[keep][j] - ids[keep][i] > 2]
print("long-range contacts:", pairs)
print(f"mean confidence {confidence.mean():.1f}; fraction confident {keep.mean():.0%}")
```

A screening pipeline then looks like: enumerate candidates -> predict complex ->
drop low interface confidence -> rank by predicted affinity -> validate the top
slice physically. Record the model version with every prediction, as you would a
model registry entry ([[model-registry-and-versioning]]).

## Choosing / trade-offs
- **Closed API vs open weights:** an API gives you the vendor's latest model with
  no GPU bill; open weights let you screen millions of candidates, fine-tune on
  your own assay data and keep structures off third-party servers.
- **Predicted affinity vs free-energy perturbation:** FEP is the reference method
  and far slower; the reported ~1000x speed-up at comparable correlation on a
  held-out benchmark is why prediction is used for triage and FEP for the final
  few.
- **One structure vs an ensemble:** sampling several predictions (different
  seeds, MSA subsampling) gives a crude conformational spread at linear cost.
- **Confidence threshold:** a strict cut-off throws away true but flexible
  regions; a loose one lets hallucinated loops into downstream docking.

## Gotchas
- A high-confidence structure can still be the wrong *state* (apo vs holo,
  inactive vs active). Confidence measures agreement, not biological relevance.
- Benchmark numbers come from held-out targets. Your targets may resemble the
  training set, which flatters results, or be unlike anything in it, which hurts.
- Affinity models are trained largely on curated public assay data, whose units,
  protocols and censoring differ; calibrate on your own assays before ranking.
- Training-data licences and weight licences differ. Check both before using a
  prediction in a commercial programme ([[model-licenses]]).
- Sequence and structure data can be confidential. Treat a hosted predictor like
  any other third-party processor ([[ai-security-privacy-compliance]]).
- These models are research tools. Clinical or diagnostic use carries its own
  regulatory burden ([[ai-regulation-checklist]], [[medical-imaging]]).

## Related
- [[graph-neural-networks]] - the message-passing machinery underneath most
  structure and molecule models.
- [[machine-learning-interatomic-potentials]] - the same "learned surrogate for
  physics" idea, at the level of atoms and forces.
- [[model-licenses]] - deciding whether a model's weights may be used
  commercially.
- [[bayesian-deep-learning-and-uncertainty]] - how to read and calibrate the
  confidence a scientific model reports.
- [[medical-imaging]] - the clinical-AI neighbour, with its regulatory framing.

- See also (SE KB): a screening campaign is a batch pipeline - https://github.com/faheemkhaskheli9/Software-Engineering-KnowledgeBase/blob/main/data/batch-and-stream-processing.md

## References
- Abramson et al., "Accurate structure prediction of biomolecular interactions
  with AlphaFold 3", *Nature* (2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC11601547
- MIT Jameel Clinic, "Boltz-2: towards accurate and efficient binding affinity
  prediction": https://jclinic.mit.edu/boltz-2-towards-accurate-and-efficient-binding-affinity-prediction/
- MIT CSAIL, "MIT releases breakthrough protein-binding affinity model":
  https://www.csail.mit.edu/news/mit-releases-breakthrough-protein-binding-affinity-model-expanding-role-ai-drug-discovery
