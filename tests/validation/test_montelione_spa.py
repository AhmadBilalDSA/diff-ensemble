"""CASP16 T1200 (SpA) validation scaffolding.

Reference: McBride et al. (2025), Montelione Group.
Protein: SpA (Staphylococcal protein A) with WT Linker (KADNKF).

The RDC Q-factor metric below is implemented and unit-tested, and the RDC
forward calculation now runs for real (`diff_biophys.nmr` shipped in 0.4.0).
The end-to-end benchmark against BMRB 53002 still cannot run: the experimental
RDC table is not in the repository, and the model is untrained. That benchmark
is marked `xfail` so the gap stays visible instead of being asserted against
placeholder data.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diff_biophys.nmr import fit_saupe_tensor, nh_bond_vectors

from diff_ensemble.model import EnsembleVAE
from diff_ensemble.observables import get_ensemble_amide_rdc

# SpA ZLBT-C construct: two domains plus the WT linker, ~120 residues.
SEQ_LEN = 120


def calculate_rdc_q_factor(predicted_rdcs: jnp.ndarray, experimental_rdcs: jnp.ndarray) -> float:
    """
    Calculate the RDC Q-factor (Cornilescu et al., 1998), a standard Montelione group metric.
    Q = sqrt(sum((D_obs - D_calc)^2) / sum(D_obs^2))
    """
    numerator = jnp.sum((experimental_rdcs - predicted_rdcs) ** 2)
    denominator = jnp.sum(experimental_rdcs**2)
    return float(jnp.sqrt(numerator / (denominator + 1e-10)))


# ---------------------------------------------------------------------------
# Q-factor metric — real unit tests
# ---------------------------------------------------------------------------


class TestRdcQFactor:
    def test_perfect_agreement_is_zero(self):
        """Identical predicted and observed RDCs give Q = 0."""
        obs = jnp.array([10.0, -5.0, 3.2, -8.1])
        assert calculate_rdc_q_factor(obs, obs) == pytest.approx(0.0, abs=1e-6)

    def test_known_value(self):
        """Q is the RMS deviation normalised by the RMS of the observed values."""
        obs = jnp.array([3.0, 4.0])  # sum of squares = 25
        pred = jnp.array([0.0, 0.0])  # deviation sum of squares = 25
        assert calculate_rdc_q_factor(pred, obs) == pytest.approx(1.0, rel=1e-5)

    def test_scale_invariance(self):
        """Scaling both datasets by the same factor leaves Q unchanged."""
        obs = jnp.array([10.0, -5.0, 3.0])
        pred = jnp.array([9.0, -6.0, 2.0])
        base = calculate_rdc_q_factor(pred, obs)
        scaled = calculate_rdc_q_factor(pred * 7.0, obs * 7.0)
        assert scaled == pytest.approx(base, rel=1e-5)

    def test_worse_prediction_gives_larger_q(self):
        """Q increases monotonically as the prediction degrades."""
        obs = jnp.array([10.0, -5.0, 3.0, -8.0])
        close = calculate_rdc_q_factor(obs + 0.5, obs)
        far = calculate_rdc_q_factor(obs + 5.0, obs)
        assert close < far


# ---------------------------------------------------------------------------
# Ensemble geometry at the T1200 chain length
# ---------------------------------------------------------------------------


def _generate_spa_ensemble(ensemble_size: int = 50):
    model = EnsembleVAE(seq_len=SEQ_LEN, latent_dim=32, ensemble_size=ensemble_size)
    rng = jax.random.PRNGKey(42)
    params = model.init(rng, jnp.ones((1, SEQ_LEN, 4)), rng)["params"]
    out = model.apply({"params": params}, jnp.ones((1, SEQ_LEN, 4)), rng)
    return model.generate_coordinates(out[0])


def test_spa_ensemble_is_well_formed():
    """An untrained SpA-length ensemble produces finite, diverse geometry."""
    coords = _generate_spa_ensemble()
    assert coords.shape == (50, SEQ_LEN * 3, 3)
    assert np.all(np.isfinite(np.asarray(coords)))

    center = jnp.mean(coords, axis=1, keepdims=True)
    rg_sq_per_model = jnp.mean(jnp.sum((coords - center) ** 2, axis=-1), axis=1)
    rg_per_model = jnp.sqrt(rg_sq_per_model)
    # Report sqrt(<Rg^2>), the SAXS-comparable ensemble average.
    rms_rg = float(jnp.sqrt(jnp.mean(rg_sq_per_model)))
    print(f"Untrained SpA (T1200) Rg: {rms_rg:.2f} A")
    assert rms_rg > 0.0
    assert float(jnp.std(rg_per_model)) > 0.1, "Ensemble shows no conformational spread"


def test_rdc_forward_path_runs_on_the_spa_ensemble():
    """The RDC forward calculation works end-to-end on a 120-residue ensemble.

    This is what `test_rdc_kernel_is_not_yet_available` used to assert the
    absence of. It does not check accuracy — that is the benchmark below — only
    that the path from torsions to amide RDCs runs, stays finite, and carries
    gradients.
    """
    coords = _generate_spa_ensemble()
    saupe = jnp.array([[2.0, 0.3, -0.1], [0.3, -1.2, 0.4], [-0.1, 0.4, -0.8]]) * 1e-4

    rdcs = get_ensemble_amide_rdc(coords, saupe)
    assert rdcs.shape == (SEQ_LEN - 1,)
    assert bool(jnp.all(jnp.isfinite(rdcs)))
    assert float(jnp.max(jnp.abs(rdcs))) > 0.0, "All-zero RDCs would mean no alignment"

    grad = jax.grad(lambda c: jnp.sum(get_ensemble_amide_rdc(c, saupe) ** 2))(coords)
    assert bool(jnp.all(jnp.isfinite(grad)))


@pytest.mark.xfail(
    strict=False,
    raises=OSError,
    reason=(
        "Needs the BMRB 53002 experimental RDC table, which is not in the repository, "
        "and a model trained against it (see issues #10 and #13). The forward kernel "
        "itself now works: see test_rdc_forward_path_runs_on_the_spa_ensemble."
    ),
)
def test_spa_rdc_q_factor_benchmark():
    """Benchmark: ensemble RDC Q-factor against BMRB 53002 should be < 0.3.

    Q < 0.3 is the accepted threshold for a high-quality ensemble fit.
    """
    coords = _generate_spa_ensemble()

    # The alignment tensor is not known a priori: it is fitted to the
    # experimental RDCs, which is why the data file has to be loaded first.
    experimental = jnp.asarray(np.loadtxt("bmrb_53002_rdc.dat"))
    nh = jax.vmap(nh_bond_vectors)(coords)[:, 1:, :]
    alignment_tensor = fit_saupe_tensor(jnp.mean(nh, axis=0), experimental)
    predicted = get_ensemble_amide_rdc(coords, alignment_tensor)
    q_factor = calculate_rdc_q_factor(predicted, experimental)
    print(f"SpA RDC Q-factor: {q_factor:.3f}")
    assert q_factor < 0.3
