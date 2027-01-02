# 🧬 DiffEnsemble

[![PyPI version](https://img.shields.io/pypi/v/diff-ensemble.svg)](https://pypi.org/project/diff-ensemble/)
[![Tests](https://github.com/elkins-lab/diff-ensemble/actions/workflows/test.yml/badge.svg)](https://github.com/elkins-lab/diff-ensemble/actions/workflows/test.yml)
[![Docs](https://github.com/elkins-lab/diff-ensemble/actions/workflows/docs.yml/badge.svg)](https://elkins-lab.github.io/diff-ensemble/)
[![codecov](https://codecov.io/gh/elkins-lab/diff-ensemble/branch/main/graph/badge.svg)](https://codecov.io/gh/elkins-lab/diff-ensemble)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python versions](https://img.shields.io/pypi/pyversions/diff-ensemble)](https://pypi.org/project/diff-ensemble/)
[![JAX](https://img.shields.io/badge/backend-JAX-9cf.svg)](https://github.com/google/jax)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/type%20checked-mypy-blue)](https://mypy-lang.org/)

**DiffEnsemble** generates conformational ensembles of **flexible and intrinsically disordered proteins** and refines them against solution-state experiments. The generative model (a VAE over backbone torsions) and the SAXS forward model are both written in JAX, so the whole pipeline is differentiable end-to-end: experimental data flows back as gradients into the ensemble, on CPU, GPU or TPU.

![DiffEnsemble: canonical backbones built from torsions, a sampled 120-member ensemble, and Flory scaling of the generated prior](https://raw.githubusercontent.com/elkins-lab/diff-ensemble/main/docs/assets/hero.png)

<sub>Left: α-helix, β-strand and polyproline-II backbones built by the differentiable geometry engine from canonical (φ, ψ) — the rise per residue matches textbook values. Centre: 120 conformers from one vmapped forward pass. Right: the generated prior follows Flory-like scaling. Reproduce with <a href="https://github.com/elkins-lab/diff-ensemble/blob/main/docs/assets/make_hero.py"><code>docs/assets/make_hero.py</code></a>.</sub>

---

## 🚀 For Machine Learning Engineers

### Generative Architecture
DiffEnsemble utilizes a **Variational Autoencoder (VAE)** implemented in **Flax** to learn the conformational manifold of flexible proteins.
- **Encoder**: Maps sequence-derived features to a latent Gaussian distribution $(\mu, \sigma)$.
- **Latent Space**: Enables efficient sampling of diverse structural states.
- **Decoder**: Predicts a set of $(\phi, \psi)$ backbone torsions that define the protein's fold.

### End-to-End Differentiability
Built entirely on **JAX**, the entire pipeline—from the VAE weights to the final biophysical observable—is auto-differentiable.
- **Biophysical Loss**: We compute the gradient of the error between predicted ensemble-averaged spectra and experimental data (SAXS/NMR) to update model weights directly.
- **Vectorized Sampling**: Leveraging JAX's `vmap`, we generate and process ensembles of 100+ structures in parallel on GPUs/TPUs.

---

## 🧪 For Structural Biologists

### The "Ensemble" Concept
Unlike AlphaFold, which predicts a single static structure, a conformationally heterogeneous protein exists as a "cloud" of interconverting states. DiffEnsemble predicts this **structural ensemble**, which is what solution experiments actually measure.

The clearest case is an intrinsically disordered protein (IDP), which has no stable fold at all, and IDPs are the primary target. The same machinery applies wherever a single structure is the wrong model — flexible interdomain linkers, mobile loops, and multidomain proteins whose domains reorient. The CASP16 T1200 benchmark below is one of these: two ordered SpA domains joined by a flexible linker, not an IDP.

### Differentiable Physics Engine
We use the **NeRF (Natural Extension Reference Frame)** algorithm to convert predicted torsions into 3D Cartesian coordinates, with idealised bond geometry and a fixed *trans* peptide bond. These coordinates are then passed to **DiffBiophys** kernels to calculate:
- **SAXS**: Small-Angle X-ray Scattering profiles via the Debye formula. ✅ Available
- **NMR — RDCs**: ✅ ensemble-averaged Residual Dipolar Couplings, differentiable end-to-end. `get_ensemble_amide_rdc` reconstructs amide N–H vectors from the backbone; `get_ensemble_rdc` handles any bond given as an atom-index pair.
- **NMR — chemical shifts**: 🚧 *Planned*. `get_ensemble_chemical_shifts` still raises `NotImplementedError`: upstream predicts Cα only, while the declared signature promises six nuclei ([#9](https://github.com/elkins-lab/diff-ensemble/issues/9)).

### Current Status

DiffEnsemble is **alpha** software and an active research project. The generative
model, the differentiable geometry engine and the SAXS training loop work
end-to-end; the pretrained weights and NMR observables do not exist yet. Today
you train a model on your own data — there is no published checkpoint to
download. Contributions and benchmark data are very welcome.

### Validation

What the test suite establishes today, on an **untrained** model:
- **Geometric correctness**: generated backbones reproduce the canonical α-helix, β-strand and polyproline-II rise per residue; φ/ψ measured back out of the Cartesian coordinates match the values that went in; Cα–Cα spacing is 3.80 Å across the *trans* peptide bond.
- **Polymer Physics**: the VAE prior follows Flory-like scaling, $R_g \propto N^{\nu}$ with $\nu \approx 0.56$ (ideal good-solvent value: 0.588).
- **Mutually consistent size measures**: the ensemble satisfies the ideal-chain relation $\langle R_{ee}^2 \rangle \approx 6 \langle R_g^2 \rangle$.
- **Internal consistency**: the ensemble $\sqrt{\langle R_g^2 \rangle}$ computed from coordinates agrees with a Guinier fit of the computed SAXS profile, converging on it as $q \to 0$, and the Kratky profile shows the expected disorder signature.

Benchmarks that require a **trained** model are present as explicitly
`xfail`-marked targets rather than passing assertions, so the gap is visible:
- **Sic1** (Forman-Kay Group, *JACS 2020*): experimental $R_g \approx 30.5$ Å. The untrained prior gives ≈19.7 Å.
- **CASP16 T1200** (Montelione Group): SpA domain-linker-domain RDC Q-factor against BMRB 53002. The forward path now runs on a 120-residue SpA ensemble; the benchmark itself awaits the experimental RDC table ([#13](https://github.com/elkins-lab/diff-ensemble/issues/13)) and a trained model ([#10](https://github.com/elkins-lab/diff-ensemble/issues/10)).

---

## 🛠️ Quick Start

```bash
pip install diff-ensemble
```

```python
import jax
import jax.numpy as jnp

from diff_ensemble import EnsembleVAE, save_ensemble_to_pdb

# Initialize model (90 residues, 32 latent dims, 100 models)
model = EnsembleVAE(seq_len=90, latent_dim=32, ensemble_size=100)
rng = jax.random.PRNGKey(0)

# Example sequence features — replace with a real PSSM or one-hot encoding
batch_x = jnp.ones((1, 90, 4))

# Initialize parameters (one-time cost; load a checkpoint instead once trained)
params = model.init(rng, batch_x, rng)["params"]

# Generate a structural ensemble from sequence features
torsions, mean, logvar = model.apply({"params": params}, batch_x, rng)
coords = model.generate_coordinates(torsions)  # Shape: (100, 270, 3)

# Save the cloud to a multi-model PDB for visualization
save_ensemble_to_pdb(coords, "ensemble_cloud.pdb")
```

> The model above is **untrained** — it samples the VAE prior. See
> [Training from Experimental Data](https://elkins-lab.github.io/diff-ensemble/getting-started/#training-from-experimental-data)
> to fit an ensemble to your own SAXS profile.

## 📚 References

1. **Kingma & Welling (2013)**: *Auto-Encoding Variational Bayes*.
2. **Gomes et al. (2020)**: *Conformational Ensembles of an IDP Consistent with NMR, SAXS, and smFRET* (Forman-Kay Lab).
3. **McBride et al. (2025)**: *Predicting Pose Distribution of Protein Domains* (Montelione Lab).
4. **Parsons et al. (2005)**: *Practical conversion from torsion space to Cartesian space for in silico protein synthesis*. J. Comput. Chem. 26(10), 1063–1068.

## 🛠 Software Architecture

The project is structured for modularity and high-performance execution:

*   **`diff_ensemble/model.py`**: The Flax-based VAE architecture (Encoder/Decoder).
*   **`diff_ensemble/observables.py`**: Forward biophysical kernels and multi-objective loss functions.
*   **`diff_ensemble/train.py`**: The training orchestration and optimization loop using Optax.
*   **`diff_ensemble/io.py`**: PDB trajectory export and multi-model stack management.
*   **`diff_ensemble/ensemble.py`**: High-level API for population-weighted averaging.

---

## 🤝 Contributing & Support

We welcome contributions from both the Machine Learning and Structural Biology communities!
*   **Bugs/Features:** Please open an issue on the GitHub repository.
*   **Questions:** Visit our [Documentation](https://elkins-lab.github.io/diff-ensemble/) or reach out via GitHub Discussions.

---

## ⚖️ License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🔗 Related Projects

DiffEnsemble depends on and integrates with:

- [diff-biophys](https://github.com/elkins-lab/diff-biophys) — Differentiable JAX kernels for SAXS/NMR (core dependency)
- [synth-pdb](https://github.com/elkins-lab/synth-pdb) — Synthetic structure generation for training data
- [synth-nmr](https://github.com/elkins-lab/synth-nmr) — NMR observables for experimental targets
- [synth-saxs](https://github.com/elkins-lab/synth-saxs) — SAXS profile simulation
- [torsion-tuner](https://github.com/elkins-lab/torsion-tuner) — Single-structure refinement counterpart

---

## 📖 Citation

```bibtex
@software{diff_ensemble,
  author  = {Elkins, George},
  title   = {DiffEnsemble: Differentiable structural ensemble prediction for flexible and disordered proteins},
  year    = {2027},
  url     = {https://github.com/elkins-lab/diff-ensemble},
  version = {0.2.0}
}
```

## 📖 Tutorials

Get started immediately with our interactive Jupyter notebooks:

*   **[Quick Start: Differentiable IDP Ensemble Prediction](examples/quickstart_ensemble.ipynb)**: Train a VAE to predict structural ensembles constrained by SAXS data.
    [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/diff-ensemble/blob/main/examples/quickstart_ensemble.ipynb)
