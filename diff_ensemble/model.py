from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
from diff_biophys.geometry.nerf import chain_nerf

# ---------------------------------------------------------------------------
# Bond geometry constants (Å and radians) for an idealised backbone
# ---------------------------------------------------------------------------
_B_N_CA: float = 1.458  # N–Cα bond length
_B_CA_C: float = 1.525  # Cα–C bond length
_B_C_N: float = 1.329  # C–N bond length (peptide)

_A_C_N_CA: float = 2.124  # 121.7°
_A_N_CA_C: float = 1.941  # 111.2°
_A_CA_C_N: float = 2.030  # 116.3°

_OMEGA: float = jnp.pi  # Trans peptide bond

# Idealised geometry for the first residue (N, Cα, C of residue 0).  NeRF needs
# three seed atoms before it can place atom 4, so these are positioned
# analytically: N at the origin, Cα along +x at the ideal N–Cα distance, and C
# in the xy-plane at the ideal Cα–C distance and ∠(N, Cα, C) bond angle.
_INIT_COORDS = jnp.array(
    [
        [0.0, 0.0, 0.0],
        [_B_N_CA, 0.0, 0.0],
        [
            _B_N_CA - _B_CA_C * jnp.cos(_A_N_CA_C),
            _B_CA_C * jnp.sin(_A_N_CA_C),
            0.0,
        ],
    ]
)


def build_backbone_coords(torsions: jnp.ndarray) -> jnp.ndarray:
    """Convert backbone torsions (φ, ψ) to N–Cα–C Cartesian coordinates.

    Atoms are emitted in the order ``N, Cα, C`` per residue, so residue *i*
    occupies indices ``3i, 3i + 1, 3i + 2``.

    The peptide geometry follows the standard IUPAC definitions, in which each
    dihedral is named for the four atoms that define it:

    * ``ψ_i``  = ∠(N_i, Cα_i, C_i, N_{i+1})     — places ``N_{i+1}``
    * ``ω_i``  = ∠(Cα_i, C_i, N_{i+1}, Cα_{i+1}) — places ``Cα_{i+1}``
    * ``φ_{i+1}`` = ∠(C_i, N_{i+1}, Cα_{i+1}, C_{i+1}) — places ``C_{i+1}``

    ω is held fixed at π (the *trans* peptide bond).  Because φ of the first
    residue and ψ of the last residue have no flanking atoms, they are
    undefined and the corresponding entries of ``torsions`` are ignored.

    Args:
        torsions: ``(ensemble_size, seq_len, 2)`` array where the last axis is
            ``[phi, psi]`` in radians.

    Returns:
        ``(ensemble_size, seq_len * 3, 3)`` Cartesian coordinates for all
        backbone heavy atoms (N, Cα, C) in each model of the ensemble.
    """
    if torsions.ndim != 3 or torsions.shape[-1] != 2:
        raise ValueError(
            f"Expected torsions shape (ensemble_size, seq_len, 2), got {torsions.shape}"
        )
    _, n_res, _ = torsions.shape

    if n_res < 2:
        raise ValueError(
            f"Need at least 2 residues to build a backbone, got seq_len={n_res}. "
            "A single residue has no peptide bond, so no torsion is defined."
        )

    # Pre-compute the *static* geometry arrays once, outside vmap.  Residue 0 is
    # supplied via _INIT_COORDS, so NeRF places the 3*(n_res - 1) atoms of
    # residues 1..n_res-1.  Per placed residue the order is (N, Cα, C).
    n_placed = n_res - 1
    bonds = jnp.array([_B_C_N, _B_N_CA, _B_CA_C] * n_placed)  # (3*n_placed,)
    angles = jnp.array([_A_CA_C_N, _A_C_N_CA, _A_N_CA_C] * n_placed)  # (3*n_placed,)
    omega_vec = jnp.full((n_placed,), _OMEGA)

    def _build_one(torsion_pair: jnp.ndarray) -> jnp.ndarray:
        """Build one structure from ``(n_res, 2)`` torsions."""
        phi = torsion_pair[:, 0]  # (n_res,)
        psi = torsion_pair[:, 1]  # (n_res,)

        # For each placed residue i+1 the dihedral order is (ψ_i, ω_i, φ_{i+1}).
        dihedrals = jnp.stack([psi[:n_placed], omega_vec, phi[1:]], axis=1).reshape(-1)

        return cast(jnp.ndarray, chain_nerf(_INIT_COORDS, bonds, angles, dihedrals))

    return cast(jnp.ndarray, jax.vmap(_build_one)(torsions))  # (ensemble_size, 3*n_res, 3)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    """Maps sequence features to latent distribution parameters (μ, log σ²)."""

    latent_dim: int
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Forward pass.

        Args:
            x: ``(batch_size, seq_len, features)`` sequence feature tensor.

        Returns:
            Tuple of ``(mean, logvar)`` each shaped ``(batch_size, latent_dim)``.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected x shape (batch_size, seq_len, features), got {x.shape}")
        batch_size = x.shape[0]
        x = x.reshape((batch_size, -1))

        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)

        mean = nn.Dense(self.latent_dim)(x)
        logvar = nn.Dense(self.latent_dim)(x)
        return mean, logvar


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


class Decoder(nn.Module):
    """Maps latent samples to protein backbone torsions (φ, ψ)."""

    seq_len: int
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, z: jnp.ndarray) -> jnp.ndarray:
        """Forward pass.

        Args:
            z: ``(ensemble_size, latent_dim)`` latent samples.

        Returns:
            ``(ensemble_size, seq_len, 2)`` torsion angles in radians.
        """
        if z.ndim != 2:
            raise ValueError(f"Expected z shape (ensemble_size, latent_dim), got {z.shape}")
        ensemble_size = z.shape[0]

        x = nn.Dense(self.hidden_dim)(z)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)

        # Output φ and ψ for each residue; tanh squashes to (−π, π).
        torsions = nn.Dense(self.seq_len * 2)(x)
        torsions = jnp.tanh(torsions) * jnp.pi

        return torsions.reshape((ensemble_size, self.seq_len, 2))


# ---------------------------------------------------------------------------
# EnsembleVAE
# ---------------------------------------------------------------------------


class EnsembleVAE(nn.Module):
    """Variational Autoencoder for generating protein structural ensembles.

    The model encodes sequence features into a latent Gaussian distribution,
    draws ``ensemble_size`` samples, and decodes each sample into a set of
    backbone torsion angles.  Coordinates are obtained by calling
    [build_backbone_coords][diff_ensemble.model.build_backbone_coords].

    Attributes:
        seq_len: Number of residues in the protein.
        latent_dim: Dimensionality of the latent space.
        ensemble_size: Number of conformations to sample per forward pass.
        hidden_dim: Width of the hidden layers in the encoder and decoder.
    """

    seq_len: int
    latent_dim: int
    ensemble_size: int = 100
    hidden_dim: int = 256

    def setup(self) -> None:
        self.encoder = Encoder(latent_dim=self.latent_dim, hidden_dim=self.hidden_dim)
        self.decoder = Decoder(seq_len=self.seq_len, hidden_dim=self.hidden_dim)

    def __call__(self, x: jnp.ndarray, rng: Any) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Forward pass: encode → reparameterise → decode.

        Args:
            x: ``(1, seq_len, features)`` sequence features.  Batch size must
                be 1; EnsembleVAE generates diversity through the ensemble
                dimension, not the batch dimension.
            rng: JAX PRNG key used for latent sampling.

        Returns:
            Tuple of ``(torsions, mean, logvar)`` where

            * ``torsions``: ``(ensemble_size, seq_len, 2)``
            * ``mean``:     ``(latent_dim,)``
            * ``logvar``:   ``(latent_dim,)``
        """
        mean_batch, logvar_batch = self.encoder(x)  # (batch_size, latent_dim)

        # EnsembleVAE processes one sequence at a time; squeeze the batch dim
        # so broadcasting with the ensemble axis is unambiguous.
        mean = mean_batch[0]  # (latent_dim,)
        logvar = logvar_batch[0]  # (latent_dim,)

        std = jnp.exp(0.5 * logvar)
        eps = jax.random.normal(rng, (self.ensemble_size, self.latent_dim))
        z = mean + eps * std  # (ensemble_size, latent_dim) ✓

        torsions = self.decoder(z)  # (ensemble_size, seq_len, 2)
        return torsions, mean, logvar

    def generate_coordinates(self, torsions: jnp.ndarray) -> jnp.ndarray:
        """Convert backbone torsions to N–Cα–C Cartesian coordinates.

        Delegates to the module-level [build_backbone_coords][diff_ensemble.model.build_backbone_coords] function,
        which is safe to call inside or outside a JIT-compiled context.

        Args:
            torsions: ``(ensemble_size, seq_len, 2)`` torsion angles.

        Returns:
            ``(ensemble_size, seq_len * 3, 3)`` Cartesian coordinates.
        """
        return build_backbone_coords(torsions)
