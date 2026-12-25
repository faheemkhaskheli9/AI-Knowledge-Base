---
title: Machine-learning interatomic potentials
category: ml
tags: [materials, chemistry, mlip, mace, molecular-dynamics, dft, foundation-models, science]
use_cases:
  - "run molecular dynamics at near-DFT accuracy without the DFT cost"
  - "screen candidate materials or structures before committing compute to DFT"
  - "fine-tune a foundation potential on a small set of your own calculations"
  - "check whether a learned potential is trustworthy outside its training domain"
status: draft
last_verified: 2026-12-25
sources:
  - https://arxiv.org/abs/2401.00096
  - https://arxiv.org/html/2412.13088v2
  - https://arxiv.org/html/2508.17936v1
---

# Machine-learning interatomic potentials

## Summary
A machine-learning interatomic potential (MLIP) learns the energy of an atomic
configuration, and forces as its gradient, from quantum-chemistry reference data.
It replaces a density-functional-theory (DFT) call in a molecular-dynamics or
relaxation loop with a neural-network forward pass, buying orders of magnitude in
speed at a small accuracy cost. "Foundation" potentials are pre-trained on large
public datasets of inorganic structures and used zero-shot or fine-tuned on a
handful of your own calculations.

## Key concepts
- **Energy first, forces by differentiation.** The model predicts a scalar energy
  and forces are its negative gradient with respect to positions. This makes
  forces conservative, which matters for stable dynamics; predicting forces
  directly does not.
- **Equivariance.** Rotating a structure must rotate the forces and leave the
  energy unchanged. Equivariant message-passing architectures build this in
  rather than learning it, which is why they need less data.
- **Foundation potentials.** MACE-MP-0 was trained on Materials Project data (a
  public database of around 150k inorganic crystals) and can be used out of the
  box or as the starting point for fine-tuning on a small number of
  application-specific data points. Later MACE models are pre-trained on the
  larger OMat24 dataset and multi-head fine-tuned on smaller specialised sets.
- **Dataset coverage decides transfer.** OMat24 extends beyond near-equilibrium
  structures, unlike Alexandria and MPtrj, while covering the same 89 elements;
  a potential cannot be trusted on chemistry or geometries absent from its data.
- **Multi-fidelity and multi-head training** lets one model absorb datasets
  computed with different DFT settings without averaging them into nonsense.

## When to use / scenarios
- Molecular dynamics over nanoseconds or thousands of atoms, where ab-initio MD
  is unaffordable.
- High-throughput screening: relax ten thousand candidate structures with the
  potential, re-run the shortlist in DFT.
- Property prediction loops inside an optimiser or generative design search
  ([[black-box-and-evolutionary-optimization]]).
- Fine-tuning for one material family where you can afford a few hundred DFT
  reference calculations.
- **Not** for electronic properties the potential does not model (band gaps,
  excited states, charge transfer) unless the model explicitly targets them.
- **Not** as a replacement for DFT validation of any result you will publish or
  build on.

## Setup & code
Foundation potentials ship as pip-installable packages with downloadable weights
and plug into standard MD engines through an ASE-style calculator interface.
Before trusting any potential, check the invariances and the force consistency
yourself; the following does that on an analytic Lennard-Jones potential, which
stands in for the learned model.

```python
"""Force consistency and rotation invariance: the two checks every MLIP must pass."""
import numpy as np


def energy(positions, epsilon=1.0, sigma=1.0):
    """Lennard-Jones total energy; stands in for a learned energy model."""
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    iu = np.triu_indices(len(positions), k=1)
    r = d[iu]
    return float(4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6).sum())


def forces(positions, h=1e-5):
    """Forces as -dE/dx, by central differences (autograd in a real model)."""
    f = np.zeros_like(positions)
    for i in range(positions.shape[0]):
        for k in range(3):
            shifted = positions.copy()
            shifted[i, k] += h
            plus = energy(shifted)
            shifted[i, k] -= 2 * h
            f[i, k] = -(plus - energy(shifted)) / (2 * h)
    return f


rng = np.random.default_rng(0)
pos = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.5, 1.0, 0.0], [0.4, 0.3, 1.2]])

f = forces(pos)
print("net force (should be ~0 by Newton's third law):", np.abs(f.sum(axis=0)).max() < 1e-6)

# Rotation: energy invariant, forces equivariant.
theta = 0.7
rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
print("energy invariant:", abs(energy(pos @ rot.T) - energy(pos)) < 1e-9)
print("forces equivariant:", np.allclose(forces(pos @ rot.T), f @ rot.T, atol=1e-5))

# Domain check: compress the cluster far beyond training geometries.
close = pos * 0.45
print(f"energy at 0.45x spacing: {energy(close):.1f} (extrapolation regime)")
```

In a real pipeline, swap `energy`/`forces` for the potential's calculator, run
the same three checks, and add a committee or ensemble disagreement metric to
flag configurations outside the training domain during the MD run.

## Choosing / trade-offs
- **Foundation potential zero-shot vs fine-tuned:** zero-shot costs nothing and
  is often good enough for screening; fine-tuning on a few hundred of your own
  DFT points usually wins clearly on one material family, and published
  multi-head fine-tunes report improvements over the general model.
- **Accuracy vs speed:** bigger message-passing models and more interaction
  layers cost inference time in the inner MD loop, which you pay per step.
- **Universal vs bespoke:** a potential fitted to one system can beat a general
  one inside it and is worthless outside it.
- **Licence and data provenance:** weights and their training data carry
  different terms; check both ([[model-licenses]]).

## Gotchas
- Benchmarks are usually reported on relaxed or near-equilibrium structures. MD
  visits high-energy geometries that may be unlike anything in training, where
  the potential can produce unphysically attractive forces and collapse the cell.
- Long-range electrostatics and dispersion are often truncated at a cutoff;
  charged or polar systems need a model that treats them explicitly.
- Error on energies can look excellent while force errors, which drive the
  dynamics, are poor. Report both.
- Different DFT functionals and settings are not interchangeable reference data;
  mixing them without a multi-fidelity scheme biases the model.
- A stable-looking trajectory is not validation. Check conserved quantities and
  re-run snapshots in DFT.

## Related
- [[graph-neural-networks]] - the message-passing architectures these potentials
  are built from.
- [[physics-informed-neural-networks]] - the complementary approach: constrain
  the network with the governing equations instead of fitting reference data.
- [[protein-structure-and-drug-discovery]] - the same surrogate-for-physics idea
  applied to biomolecules.
- [[transfer-learning-and-domain-adaptation]] - the framing for fine-tuning a
  foundation potential on a small local dataset.
- [[out-of-distribution-detection]] - flagging configurations the potential was
  never trained on.

## References
- Batatia et al., "A foundation model for atomistic materials chemistry":
  https://arxiv.org/abs/2401.00096
- "Taming Multi-Domain, -Fidelity Data: Towards Foundation Models for Atomistic
  Scale Simulations": https://arxiv.org/html/2412.13088v2
- "Graph atomic cluster expansion for foundational machine learning interatomic
  potentials": https://arxiv.org/html/2508.17936v1
