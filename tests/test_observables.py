import jax
import jax.numpy as jnp
import pytest
from diff_biophys.nmr import calculate_q_factor, calculate_rdc_from_tensor, fit_saupe_tensor

from diff_ensemble.model import build_backbone_coords
from diff_ensemble.observables import (
    biophysical_loss,
    get_ensemble_amide_rdc,
    get_ensemble_chemical_shifts,
    get_ensemble_rdc,
    get_ensemble_saxs,
    kld_loss,
)

# A symmetric, traceless Saupe tensor, scaled to realistic RDC magnitudes.
_SAUPE = jnp.array([[2.0, 0.3, -0.1], [0.3, -1.2, 0.4], [-0.1, 0.4, -0.8]]) * 1e-4


def _ensemble(n_models: int = 8, n_res: int = 20, seed: int = 0) -> jnp.ndarray:
    """A genuinely varied backbone ensemble."""
    torsions = jax.random.uniform(
        jax.random.PRNGKey(seed), (n_models, n_res, 2), minval=-jnp.pi, maxval=jnp.pi
    )
    return build_backbone_coords(torsions)


# ---------------------------------------------------------------------------
# SAXS observable
# ---------------------------------------------------------------------------


class TestGetEnsembleSaxs:
    def test_output_shape(self):
        """get_ensemble_saxs should return (Q,) intensity array."""
        m, n, q = 5, 30, 20
        coords = jnp.zeros((m, n, 3))
        q_values = jnp.linspace(0.01, 0.5, q)
        form_factors = jnp.ones((n, q))

        intensities = get_ensemble_saxs(coords, q_values, form_factors)
        assert intensities.shape == (q,)
        assert bool(jnp.all(jnp.isfinite(intensities)))

    def test_zero_distance_limit(self):
        """When all atoms are at the origin, I(q) should be (sum f_i)^2."""
        m, n, q = 2, 3, 5
        coords = jnp.zeros((m, n, 3))
        q_values = jnp.linspace(0.01, 0.5, q)
        form_factors = jnp.ones((n, q)) * 2.0  # f_i = 2

        # Debye formula: sum_i sum_j f_i f_j sinc(q r_ij)
        # If r_ij = 0, sinc(0) = 1.
        # I(q) = (sum f_i)^2 = (3 * 2)^2 = 36
        intensities = get_ensemble_saxs(coords, q_values, form_factors)
        assert bool(jnp.allclose(intensities, 36.0))


# ---------------------------------------------------------------------------
# kld_loss (existing tests preserved)
# ---------------------------------------------------------------------------


class TestKldLoss:
    def test_zero_at_unit_gaussian(self):
        """KLD should be 0 when the posterior is a unit Gaussian."""
        latent_dim = 8
        mean = jnp.zeros(latent_dim)
        logvar = jnp.zeros(latent_dim)  # log(1) = 0
        loss = kld_loss(mean, logvar)
        assert float(loss) == pytest.approx(0.0, abs=1e-5)

    def test_positive_for_non_unit(self):
        """KLD must be non-negative for any non-unit Gaussian."""
        mean = jnp.array([1.0, -2.0, 0.5])
        logvar = jnp.array([0.5, -0.5, 1.0])
        loss = kld_loss(mean, logvar)
        assert float(loss) >= 0.0

    def test_increases_with_mean_offset(self):
        """Larger mean offset → larger KLD."""
        logvar = jnp.zeros(4)
        loss_small = kld_loss(jnp.ones(4) * 0.1, logvar)
        loss_large = kld_loss(jnp.ones(4) * 5.0, logvar)
        assert float(loss_large) > float(loss_small)


# ---------------------------------------------------------------------------
# biophysical_loss (existing tests preserved, zero-denom guard added)
# ---------------------------------------------------------------------------


class TestBiophysicalLoss:
    def test_zero_for_identical_profiles(self):
        """Loss must be zero when predicted == experimental."""
        profile = jnp.array([1.0, 0.8, 0.6, 0.4, 0.2])
        loss = biophysical_loss(profile, profile)
        assert float(loss) == pytest.approx(0.0, abs=1e-6)

    def test_scale_invariance(self):
        """Loss should be identical after rescaling either profile."""
        pred = jnp.array([2.0, 1.6, 1.2, 0.8, 0.4])
        exp = jnp.array([1.0, 0.8, 0.6, 0.4, 0.2])
        # pred is exactly 2× exp — both normalise to the same curve
        loss = biophysical_loss(pred, exp)
        assert float(loss) == pytest.approx(0.0, abs=1e-6)

    def test_positive_for_different_shapes(self):
        """Loss must be positive when profiles differ in shape."""
        pred = jnp.array([1.0, 0.9, 0.8, 0.7, 0.6])
        exp = jnp.array([1.0, 0.5, 0.2, 0.1, 0.05])
        loss = biophysical_loss(pred, exp)
        assert float(loss) > 0.0

    def test_near_zero_first_element_does_not_produce_nan(self):
        """The 1e-10 guard in the normalisation denominator must prevent NaN/Inf."""
        pred = jnp.array([1e-15, 0.5, 0.3, 0.1])
        exp = jnp.array([1.0, 0.8, 0.5, 0.2])
        loss = biophysical_loss(pred, exp)
        assert bool(jnp.isfinite(loss)), "Loss must remain finite with near-zero first element"


# ---------------------------------------------------------------------------
# RDC observable
# ---------------------------------------------------------------------------


class TestAmideRdc:
    def test_skips_residue_zero(self):
        """Residue 0 has no preceding carbonyl, so it carries no amide N-H."""
        n_res = 12
        coords = _ensemble(n_models=3, n_res=n_res)
        rdcs = get_ensemble_amide_rdc(coords, _SAUPE)
        assert rdcs.shape == (n_res - 1,)

    def test_rigid_conformer_round_trips_to_zero_q_factor(self):
        """A fitted Saupe tensor must reproduce the RDCs it was fitted to."""
        from diff_biophys.nmr import nh_bond_vectors

        coords = _ensemble(n_models=1, n_res=20)
        rdcs = get_ensemble_amide_rdc(coords, _SAUPE)
        nh = nh_bond_vectors(coords[0])[1:]
        refit = calculate_rdc_from_tensor(nh, fit_saupe_tensor(nh, rdcs))
        assert float(calculate_q_factor(refit, rdcs)) < 1e-5

    def test_ensemble_average_differs_from_mean_structure(self):
        """RDCs are quadratic in the bond vector, so the two are not the same.

        This is the whole reason an ensemble calculation is needed: averaging
        the structures first and then computing one RDC gives a different —
        and wrong — answer for anything that is not rigid.
        """
        coords = _ensemble(n_models=8, n_res=20)
        ensemble_avg = get_ensemble_amide_rdc(coords, _SAUPE)
        mean_structure = get_ensemble_amide_rdc(jnp.mean(coords, axis=0, keepdims=True), _SAUPE)
        scale = float(jnp.max(jnp.abs(ensemble_avg)))
        assert float(jnp.max(jnp.abs(ensemble_avg - mean_structure))) > 0.1 * scale

    def test_degenerate_weights_select_one_conformer(self):
        coords = _ensemble(n_models=8, n_res=16)
        weights = jnp.array([1.0] + [0.0] * 7)
        selected = get_ensemble_amide_rdc(coords, _SAUPE, weights=weights)
        first_only = get_ensemble_amide_rdc(coords[:1], _SAUPE)
        assert jnp.allclose(selected, first_only, atol=1e-12)

    def test_is_differentiable_and_jittable(self):
        """The point of the package: gradients must flow back to the torsions."""
        torsions = jax.random.uniform(jax.random.PRNGKey(1), (4, 16, 2), minval=-3.0, maxval=3.0)

        def loss(t):
            return jnp.sum(get_ensemble_amide_rdc(build_backbone_coords(t), _SAUPE) ** 2)

        grad = jax.grad(loss)(torsions)
        assert bool(jnp.all(jnp.isfinite(grad)))
        assert float(jnp.max(jnp.abs(grad))) > 0.0
        assert jax.jit(lambda c: get_ensemble_amide_rdc(c, _SAUPE))(
            build_backbone_coords(torsions)
        ).shape == (15,)

    @pytest.mark.parametrize(
        "coords, message",
        [
            (jnp.zeros((4, 3)), "coords shape"),
            (jnp.zeros((2, 10, 3)), "multiple of 3"),
            (jnp.zeros((2, 3, 3)), "at least 2 residues"),
        ],
    )
    def test_rejects_malformed_coords(self, coords, message):
        with pytest.raises(ValueError, match=message):
            get_ensemble_amide_rdc(coords, _SAUPE)

    def test_rejects_wrong_tensor_shape(self):
        with pytest.raises(ValueError, match="alignment_tensor shape"):
            get_ensemble_amide_rdc(_ensemble(n_models=2, n_res=6), jnp.eye(2))


class TestRdcByIndexPair:
    def test_computes_rdcs_for_backbone_bonds(self):
        n_res = 12
        coords = _ensemble(n_models=4, n_res=n_res)
        pairs = jnp.stack(
            [jnp.arange(0, 3 * n_res, 3), jnp.arange(1, 3 * n_res, 3)], axis=1
        )  # N -> CA
        rdcs = get_ensemble_rdc(coords, pairs, _SAUPE)
        assert rdcs.shape == (n_res,)
        assert bool(jnp.all(jnp.isfinite(rdcs)))

    def test_out_of_range_index_is_rejected(self):
        """JAX clamps out-of-range indices, so an unchecked bad index would
        silently return a plausible RDC for a bond that does not exist."""
        coords = _ensemble(n_models=2, n_res=4)  # 12 atoms
        pairs = jnp.array([[0, 99]])
        with pytest.raises(ValueError, match="outside coords"):
            get_ensemble_rdc(coords, pairs, _SAUPE)

    def test_negative_index_is_rejected(self):
        coords = _ensemble(n_models=2, n_res=4)
        with pytest.raises(ValueError, match="outside coords"):
            get_ensemble_rdc(coords, jnp.array([[-1, 2]]), _SAUPE)

    def test_rejects_malformed_bond_vectors(self):
        coords = _ensemble(n_models=2, n_res=4)
        with pytest.raises(ValueError, match="bond_vectors shape"):
            get_ensemble_rdc(coords, jnp.zeros((5, 3), dtype=jnp.int32), _SAUPE)

    def test_rejects_malformed_coords(self):
        with pytest.raises(ValueError, match="coords shape"):
            get_ensemble_rdc(jnp.zeros((6, 3)), jnp.array([[0, 1]]), _SAUPE)

    def test_rejects_wrong_tensor_shape(self):
        coords = _ensemble(n_models=2, n_res=4)
        with pytest.raises(ValueError, match="alignment_tensor shape"):
            get_ensemble_rdc(coords, jnp.array([[0, 1]]), jnp.eye(2))


# ---------------------------------------------------------------------------
# Chemical shifts — still a stub (see issue #9)
# ---------------------------------------------------------------------------


class TestChemicalShiftStub:
    def test_raises_not_implemented(self):
        """Upstream predicts Calpha only; this stub promises six nuclei."""
        with pytest.raises(NotImplementedError, match="diff_biophys.nmr"):
            get_ensemble_chemical_shifts(jnp.zeros((5, 10, 3)), jnp.zeros(5, dtype=jnp.int32))

    def test_error_message_mentions_issue_tracker(self):
        with pytest.raises(NotImplementedError, match="github.com/elkins"):
            get_ensemble_chemical_shifts(jnp.zeros((1, 3, 3)), jnp.zeros(1, dtype=jnp.int32))
