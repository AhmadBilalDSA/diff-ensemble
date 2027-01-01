"""High-level API for ensemble prediction and population-weighted averaging.

[EnsemblePredictor][diff_ensemble.ensemble.EnsemblePredictor] wraps a trained [EnsembleVAE][diff_ensemble.model.EnsembleVAE]
and provides a convenient interface for:

* Generating structural ensembles from sequence features.
* Computing population-weighted ensemble averages of arbitrary observables.
* Computing standard structural statistics (Rg, end-to-end distance).

Both structural statistics are reported as root-mean-square ensemble values —
$\\sqrt{\\langle R_g^2 \\rangle}$ and
$\\sqrt{\\langle R_{ee}^2 \\rangle}$ — matching what experiment and
polymer theory are defined in terms of.  See [compute_rg][diff_ensemble.ensemble.EnsemblePredictor.compute_rg]
and [compute_end_to_end_distance][diff_ensemble.ensemble.EnsemblePredictor.compute_end_to_end_distance].
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from diff_ensemble.model import EnsembleVAE, build_backbone_coords


class EnsemblePredictor:
    """High-level wrapper for a trained [EnsembleVAE][diff_ensemble.model.EnsembleVAE].

    Args:
        model: An [EnsembleVAE][diff_ensemble.model.EnsembleVAE] instance.
        params: Trained Flax parameter dict (from ``model.init`` or a
            checkpoint).

    Example:
        ```python
        import jax
        import jax.numpy as jnp

        from diff_ensemble import EnsembleVAE, EnsemblePredictor

        model = EnsembleVAE(seq_len=90, latent_dim=32, ensemble_size=100)
        rng = jax.random.PRNGKey(0)
        params = model.init(rng, jnp.ones((1, 90, 4)), rng)["params"]

        predictor = EnsemblePredictor(model, params)
        coords = predictor.predict(jnp.ones((1, 90, 4)), rng)
        print(predictor.compute_rg(coords))
        ```
    """

    def __init__(self, model: EnsembleVAE, params: dict[str, Any]) -> None:
        self.model = model
        self.params = params

    # ------------------------------------------------------------------
    # Ensemble generation
    # ------------------------------------------------------------------

    def predict(
        self,
        sequence_features: jnp.ndarray,
        rng: Any,
        n_samples: int | None = None,
    ) -> jnp.ndarray:
        """Generate a structural ensemble from sequence features.

        Args:
            sequence_features: ``(1, seq_len, features)`` input tensor.
            rng: JAX PRNG key.
            n_samples: If provided, overrides the model's default
                ``ensemble_size`` by creating a temporary model variant.
                When ``None`` the model's ``ensemble_size`` is used.

        Returns:
            ``(ensemble_size, seq_len * 3, 3)`` Cartesian coordinates for all
            backbone atoms (N, Cα, C) in each generated conformation.
        """
        if n_samples is not None and n_samples != self.model.ensemble_size:
            # Create a lightweight variant with the requested ensemble size.
            tmp_model = EnsembleVAE(
                seq_len=self.model.seq_len,
                latent_dim=self.model.latent_dim,
                ensemble_size=n_samples,
                hidden_dim=self.model.hidden_dim,
            )
            out = tmp_model.apply({"params": self.params}, sequence_features, rng)
        else:
            out = self.model.apply({"params": self.params}, sequence_features, rng)

        torsions, _, _ = out  # type: ignore[misc]  # Flax apply return is untyped
        return build_backbone_coords(torsions)

    # ------------------------------------------------------------------
    # Population-weighted averaging
    # ------------------------------------------------------------------

    def compute_population_average(
        self,
        observable_fn: Callable[..., jnp.ndarray],
        coords: jnp.ndarray,
        weights: jnp.ndarray | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> jnp.ndarray:
        """Compute a population-weighted ensemble average of an observable.

        Args:
            observable_fn: A function with signature
                ``(coords_single: (N, 3), *args, **kwargs) -> (...)`` that
                computes the observable for a single conformation.
            coords: ``(M, N, 3)`` ensemble coordinates.
            weights: ``(M,)`` population weights (must sum to 1).  Defaults to
                uniform weights (``1/M`` each).
            *args: Extra positional arguments forwarded to ``observable_fn``.
            **kwargs: Extra keyword arguments forwarded to ``observable_fn``.

        Returns:
            Observable averaged over the ensemble.
        """
        ensemble_size = coords.shape[0]

        if weights is None:
            weights = jnp.ones(ensemble_size) / ensemble_size

        # vmap over the ensemble dimension.
        per_model_obs = jax.vmap(lambda c: observable_fn(c, *args, **kwargs))(coords)
        # Weighted average: weights shape (M,) broadcast over observable dims.
        return jnp.average(per_model_obs, axis=0, weights=weights)

    # ------------------------------------------------------------------
    # Structural statistics
    # ------------------------------------------------------------------

    def compute_rg(
        self,
        coords: jnp.ndarray,
        weights: jnp.ndarray | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        r"""Compute the ensemble-averaged radius of gyration.

        The ensemble value is the root-mean-square radius of gyration,
        $\sqrt{\langle R_g^2 \rangle}$, **not** the mean of the per-model
        $R_g$.  This is the quantity a scattering experiment reports: the
        ensemble-averaged intensity is the population-weighted sum of the
        per-conformer intensities, and the Guinier expansion
        $I(q) \approx I(0)\exp(-q^2 R_g^2 / 3)$ is linear in
        $R_g^2$, so a Guinier fit of an ensemble recovers
        $\sqrt{\langle R_g^2 \rangle}$.

        By Jensen's inequality $\sqrt{\langle R_g^2 \rangle} \ge
        \langle R_g \rangle$, with equality only for a perfectly monodisperse
        ensemble.  The gap grows with conformational heterogeneity, so it is
        widest for exactly the disordered ensembles this package targets —
        which is why the mean is not a safe substitute.  Use
        ``rg_per_model.mean()`` if the plain mean is what you want.

        [compute_end_to_end_distance][diff_ensemble.ensemble.EnsemblePredictor.compute_end_to_end_distance] follows the same convention and
        returns $\sqrt{\langle R_{ee}^2 \rangle}$.  The two are related
        by $\langle R_{ee}^2 \rangle = 6 \langle R_g^2 \rangle$ for an
        ideal chain — a relation that holds between the mean squares, not
        between the means.

        Args:
            coords: ``(M, N, 3)`` ensemble coordinates.
            weights: ``(M,)`` population weights.  Defaults to uniform.

        Returns:
            ``(rms_rg, rg_per_model)`` — the population-weighted
            root-mean-square Rg and the per-model Rg array (both in Ångströms).
        """
        ensemble_size = coords.shape[0]
        if weights is None:
            weights = jnp.ones(ensemble_size) / ensemble_size

        center = jnp.mean(coords, axis=1, keepdims=True)  # (M, 1, 3)
        sq_dist = jnp.sum((coords - center) ** 2, axis=-1)  # (M, N)
        rg_sq_per_model = jnp.mean(sq_dist, axis=1)  # (M,) — Rg² per conformer
        rg_per_model = jnp.sqrt(rg_sq_per_model)  # (M,)

        # Average Rg², then take the root: sqrt(<Rg²>), not <Rg>.
        rms_rg = jnp.sqrt(jnp.average(rg_sq_per_model, weights=weights))

        return rms_rg, rg_per_model

    def compute_end_to_end_distance(
        self,
        coords: jnp.ndarray,
        weights: jnp.ndarray | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        r"""Compute the ensemble-averaged end-to-end distance.

        Measures the distance between the N-terminal N atom (index 0) and the
        C-terminal C atom (last atom) of each backbone model.

        As with [compute_rg][diff_ensemble.ensemble.EnsemblePredictor.compute_rg], the ensemble value is the root-mean-square
        distance $\sqrt{\langle R_{ee}^2 \rangle}$, **not** the mean of
        the per-model $R_{ee}$.  Polymer theory is written in terms of
        the mean *square*: an ideal chain obeys
        $\langle R_{ee}^2 \rangle = N b^2$ and
        $\langle R_{ee}^2 \rangle = 6 \langle R_g^2 \rangle$, and Flory
        scaling $\langle R_{ee}^2 \rangle^{1/2} \propto N^{\nu}$ is
        defined on the same quantity.  Averaging the distances instead would
        not satisfy those relations.

        By Jensen's inequality $\sqrt{\langle R_{ee}^2 \rangle} \ge
        \langle R_{ee} \rangle$, with equality only for a monodisperse
        ensemble.  Use ``ree_per_model.mean()`` if the plain mean is what you
        want.

        Args:
            coords: ``(M, N, 3)`` ensemble coordinates.
            weights: ``(M,)`` population weights.  Defaults to uniform.

        Returns:
            ``(rms_ree, ree_per_model)`` — the population-weighted
            root-mean-square R_ee and the per-model values (both in Ångströms).
        """
        ensemble_size = coords.shape[0]
        if weights is None:
            weights = jnp.ones(ensemble_size) / ensemble_size

        ree_per_model = jnp.linalg.norm(coords[:, -1, :] - coords[:, 0, :], axis=-1)

        # Average R_ee², then take the root: sqrt(<R_ee²>), not <R_ee>.
        rms_ree = jnp.sqrt(jnp.average(jnp.square(ree_per_model), weights=weights))

        return rms_ree, ree_per_model
