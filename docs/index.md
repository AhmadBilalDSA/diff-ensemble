# DiffEnsemble

**Differentiable structural ensemble prediction for flexible and intrinsically disordered proteins.**

DiffEnsemble predicts the *ensemble* of conformations a flexible or disordered
protein samples in solution, and trains that prediction end-to-end against experimental
data. A Flax variational autoencoder generates backbone torsions, a
differentiable NeRF engine turns them into 3D coordinates, and JAX biophysical
kernels compute ensemble-averaged observables — so the error against an
experimental SAXS profile backpropagates all the way into the generative model.

![Canonical backbones built from torsions, a sampled 120-member ensemble, and Flory scaling of the generated prior](assets/hero.png)

<small>Left: α-helix, β-strand and polyproline-II backbones built from canonical
(φ, ψ); the rise per residue matches textbook values. Centre: 120 conformers from
one vmapped forward pass. Right: the generated prior follows Flory-like scaling.</small>

---

## Why ensembles?

An intrinsically disordered protein (IDP) has no single structure, so methods
that predict one static model cannot describe it. The same holds, less
absolutely, for any protein whose behaviour in solution is not captured by one
conformer: a flexible interdomain linker, a mobile loop, a multidomain protein
whose domains reorient.

SAXS, NMR and smFRET all measure *ensemble averages*, so recovering coordinates
from them is an underdetermined inverse problem — see [Theory](theory.md) for how
DiffEnsemble sets it up.

## Install

```bash
pip install diff-ensemble
```

## Next steps

- **[Getting Started](getting-started.md)** — generate an ensemble, export a
  multi-model PDB, and train against your own SAXS profile.
- **[Theory](theory.md)** — the VAE, the ELBO, and the biophysical forward models.
- **[API Reference](api/index.md)** — every public function.

## Status

DiffEnsemble is **alpha** software and an active research project.

| Capability | Status |
|---|---|
| VAE ensemble generation | Available |
| Differentiable backbone geometry (NeRF) | Available |
| SAXS forward model (Debye) + training loop | Available |
| Multi-model PDB export | Available |
| Residual dipolar couplings (RDCs) | Available — ensemble-averaged and differentiable |
| Chemical shifts | Planned — upstream predicts C$\alpha$ only ([#9](https://github.com/elkins-lab/diff-ensemble/issues/9)) |
| Pretrained weights | Not yet published; train on your own data |

The test suite verifies that generated backbones reproduce canonical secondary
structure geometry, that the prior obeys Flory-like scaling, and that the ensemble
$\sqrt{\langle R_g^2 \rangle}$ from coordinates agrees with a Guinier fit of the
computed SAXS profile. Benchmarks
that need a trained model (Sic1 $R_g$, CASP16 T1200 RDC Q-factors) are tracked as
explicit `xfail` targets rather than passing assertions.
