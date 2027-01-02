"""Biophysical forward kernels and loss functions for DiffEnsemble.

All functions operate on JAX arrays and are end-to-end differentiable,
enabling gradient-based optimisation through experimental observables.
"""

from typing import cast

import jax
import jax.numpy as jnp
from diff_biophys.ensemble import Ensemble
from diff_biophys.nmr import calculate_rdc_from_tensor, nh_bond_vectors
from diff_biophys.saxs.kernels import debye_saxs

# ---------------------------------------------------------------------------
# SAXS observable
# ---------------------------------------------------------------------------


def get_ensemble_saxs(
    coords: jnp.ndarray,
    q_values: jnp.ndarray,
    form_factors: jnp.ndarray,
) -> jnp.ndarray:
    """Calculate ensemble-averaged SAXS intensity via the Debye formula.

    Args:
        coords: ``(M, N, 3)`` coordinates where *M* is ensemble size and *N*
            is atom count.
        q_values: ``(Q,)`` scattering vector magnitudes in Å⁻¹.
        form_factors: ``(N, Q)`` atomic form factors.
    Returns:
        ``(Q,)`` ensemble-averaged intensity.
    """
    ensemble = Ensemble(coords)
    # observable_fn signature: (N, 3) → (Q,)
    return cast(jnp.ndarray, ensemble.calculate_average(debye_saxs, q_values, form_factors))


# ---------------------------------------------------------------------------
# NMR observables
# ---------------------------------------------------------------------------


def _unit_bond_vectors(coords: jnp.ndarray, bond_vectors: jnp.ndarray) -> jnp.ndarray:
    """Unit vectors for each atom-index pair, for every model in an ensemble.

    Args:
        coords: `(M, N, 3)` ensemble coordinates.
        bond_vectors: `(K, 2)` atom-index pairs.

    Returns:
        `(M, K, 3)` unit vectors pointing from the first atom of each pair to
        the second.
    """
    start = coords[:, bond_vectors[:, 0], :]  # (M, K, 3)
    end = coords[:, bond_vectors[:, 1], :]  # (M, K, 3)
    vecs = end - start
    norms = jnp.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / jnp.maximum(norms, 1e-8)


def get_ensemble_rdc(
    coords: jnp.ndarray,
    bond_vectors: jnp.ndarray,
    alignment_tensor: jnp.ndarray,
    weights: jnp.ndarray | None = None,
) -> jnp.ndarray:
    r"""Calculate ensemble-averaged Residual Dipolar Couplings (RDCs).

    The RDC of a conformer is the projection of its bond vector onto the Saupe
    order tensor, $D = D_\max \sum_{ij} v_i S_{ij} v_j$. The ensemble value is
    the **average of the per-conformer RDCs**, not the RDC of an average
    structure: the projection is quadratic in $v$, so the two differ whenever
    the ensemble is not rigid, and the difference is largest for a disordered
    chain.

    !!! note
        This computes RDCs for bonds **between atoms present in `coords`**.
        An N–CA–C backbone holds no hydrogens, so amide N–H couplings — the
        most commonly measured kind — cannot be addressed by index pair. Use
        [get_ensemble_amide_rdc][diff_ensemble.observables.get_ensemble_amide_rdc]
        for those.

    Args:
        coords: `(M, N, 3)` ensemble coordinates.
        bond_vectors: `(K, 2)` atom-index pairs defining each bond for which
            RDCs are measured. Indices address the atom axis of `coords`.
        alignment_tensor: `(3, 3)` Saupe order tensor *S* for the alignment
            medium used in the experiment. Should be symmetric and traceless.
        weights: Optional `(M,)` ensemble weights. Uniform when omitted.

    Returns:
        `(K,)` ensemble-averaged RDC values, in the units of
        `alignment_tensor` (Hz for a tensor scaled by $D_\max$ in Hz).

    Raises:
        ValueError: If any array has the wrong shape.
    """
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"Expected coords shape (M, N, 3), got {coords.shape}")
    if bond_vectors.ndim != 2 or bond_vectors.shape[-1] != 2:
        raise ValueError(f"Expected bond_vectors shape (K, 2), got {bond_vectors.shape}")
    if alignment_tensor.shape != (3, 3):
        raise ValueError(f"Expected alignment_tensor shape (3, 3), got {alignment_tensor.shape}")
    n_atoms = coords.shape[1]
    # Bounds are checked here because JAX clamps out-of-range indices silently,
    # which would return a plausible RDC for a bond that does not exist.
    if int(jnp.max(bond_vectors)) >= n_atoms or int(jnp.min(bond_vectors)) < 0:
        raise ValueError(
            f"bond_vectors indexes atoms outside coords: got indices in "
            f"[{int(jnp.min(bond_vectors))}, {int(jnp.max(bond_vectors))}] "
            f"for {n_atoms} atoms."
        )

    unit_vecs = _unit_bond_vectors(coords, bond_vectors)  # (M, K, 3)
    per_model = jax.vmap(calculate_rdc_from_tensor, in_axes=(0, None))(
        unit_vecs, alignment_tensor
    )  # (M, K)
    return cast(jnp.ndarray, jnp.average(per_model, axis=0, weights=weights))


def get_ensemble_amide_rdc(
    coords: jnp.ndarray,
    alignment_tensor: jnp.ndarray,
    weights: jnp.ndarray | None = None,
) -> jnp.ndarray:
    r"""Calculate ensemble-averaged amide N–H RDCs from backbone coordinates.

    The amide hydrogen is absent from an N–CA–C backbone, so its position is
    reconstructed from the peptide-plane geometry: H lies anti-parallel to the
    bisector of the N→CA and N→C(i−1) bonds.

    !!! warning
        Residue 0 has no preceding carbonyl, so no amide N–H vector is defined
        for it, and the N-terminus is an NH₃⁺ group in any case. The returned
        array therefore **starts at residue 1**: element `k` is the N–H RDC of
        residue `k + 1`, and the length is `n_residues - 1`.

    Args:
        coords: `(M, 3 * n_residues, 3)` ensemble coordinates in N–CA–C order.
        alignment_tensor: `(3, 3)` Saupe order tensor *S*.
        weights: Optional `(M,)` ensemble weights. Uniform when omitted.

    Returns:
        `(n_residues - 1,)` ensemble-averaged amide N–H RDCs, for residues
        1 onwards.

    Raises:
        ValueError: If `coords` is not a 3-D array of N–CA–C triples, or holds
            fewer than two residues.
    """
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"Expected coords shape (M, 3 * n_residues, 3), got {coords.shape}")
    n_atoms = coords.shape[1]
    if n_atoms % 3 != 0:
        raise ValueError(f"Atom count ({n_atoms}) must be a multiple of 3 for an N-CA-C backbone.")
    if n_atoms // 3 < 2:
        raise ValueError(f"Need at least 2 residues for an amide N-H vector, got {n_atoms // 3}.")
    if alignment_tensor.shape != (3, 3):
        raise ValueError(f"Expected alignment_tensor shape (3, 3), got {alignment_tensor.shape}")

    # (M, n_residues, 3) unit N->H vectors; residue 0 is a non-physical fallback.
    nh_vecs = jax.vmap(nh_bond_vectors)(coords)[:, 1:, :]
    per_model = jax.vmap(calculate_rdc_from_tensor, in_axes=(0, None))(
        nh_vecs, alignment_tensor
    )  # (M, n_residues - 1)
    return cast(jnp.ndarray, jnp.average(per_model, axis=0, weights=weights))


def get_ensemble_chemical_shifts(
    coords: jnp.ndarray,
    sequence: jnp.ndarray,
) -> jnp.ndarray:
    """Calculate ensemble-averaged backbone chemical shifts.

    !!! note
        This function requires the `diff_biophys.nmr.shifts` kernel, which is
        planned for a future release. Calling it will raise
        `NotImplementedError` until the kernel is available.

    Args:
        coords: ``(M, N, 3)`` ensemble coordinates.
        sequence: ``(seq_len,)`` integer-encoded amino-acid sequence
            (0 = ALA, …, 19 = VAL).

    Returns:
        ``(seq_len, 6)`` ensemble-averaged chemical shifts for backbone nuclei
        (Hα, Hβ, C, Cα, Cβ, N) in ppm.

    Raises:
        NotImplementedError: Until the ``diff_biophys.nmr`` module is released.
    """
    raise NotImplementedError(
        "Chemical shift calculation requires the diff_biophys.nmr.shifts kernel, "
        "which is not yet available.  Track progress at "
        "https://github.com/elkins-lab/diff-ensemble/issues."
    )


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------


def kld_loss(mean: jnp.ndarray, logvar: jnp.ndarray) -> jnp.ndarray:
    """KL divergence between the encoder posterior and a unit Gaussian prior.

    Uses the closed-form expression for Gaussian KL:
    ``-0.5 * Σ (1 + log σ² − μ² − σ²)``.

    Args:
        mean: ``(latent_dim,)`` posterior mean.
        logvar: ``(latent_dim,)`` posterior log-variance.

    Returns:
        Scalar KL divergence (non-negative).
    """
    return -0.5 * jnp.sum(1 + logvar - jnp.square(mean) - jnp.exp(logvar))


def biophysical_loss(
    predicted_saxs: jnp.ndarray,
    experimental_saxs: jnp.ndarray,
) -> jnp.ndarray:
    """Normalised MSE between predicted and experimental SAXS profiles.

    Both profiles are normalised to their first data point (I(q=0) = 1) before
    comparison, making the loss invariant to absolute intensity scale.

    Args:
        predicted_saxs: ``(Q,)`` predicted SAXS intensities.
        experimental_saxs: ``(Q,)`` experimental SAXS intensities.

    Returns:
        Scalar mean-squared error after normalisation.
    """
    pred = predicted_saxs / (predicted_saxs[0] + 1e-10)
    exp = experimental_saxs / (experimental_saxs[0] + 1e-10)
    return jnp.mean(jnp.square(pred - exp))
