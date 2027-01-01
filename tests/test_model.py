import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis.extra.numpy import arrays

from diff_ensemble.model import Decoder, Encoder, build_backbone_coords

# Hypothesis needs bounds that are exact in float32 when it fills float32 arrays
PI_32 = float(np.float32(np.pi))

# ---------------------------------------------------------------------------
# build_backbone_coords — shape contract and coordinate correctness
# ---------------------------------------------------------------------------


class TestBuildBackboneCoords:
    @pytest.mark.parametrize("ensemble_size", [1, 7, 10])
    @pytest.mark.parametrize("seq_len", [2, 12, 50])
    def test_output_shape(self, ensemble_size, seq_len):
        """Output must be (ensemble_size, seq_len * 3, 3)."""
        torsions = jnp.zeros((ensemble_size, seq_len, 2))
        coords = build_backbone_coords(torsions)
        assert coords.shape == (ensemble_size, seq_len * 3, 3)

    @pytest.mark.parametrize("ensemble_size, seq_len", [(3, 5), (1, 10)])
    def test_first_atom_at_origin(self, ensemble_size, seq_len):
        """The first atom (N of residue 1) is always placed at the origin."""
        torsions = jnp.zeros((ensemble_size, seq_len, 2))
        coords = build_backbone_coords(torsions)
        # First atom of every model should be (0, 0, 0)
        assert bool(jnp.allclose(coords[:, 0, :], jnp.zeros((ensemble_size, 3)), atol=1e-5))

    @settings(deadline=None)
    @given(
        arrays(
            np.float32, (3, 10, 2), elements=st.floats(min_value=-PI_32, max_value=PI_32, width=32)
        )
    )
    def test_coordinates_are_finite(self, np_torsions):
        """Random torsions should never produce NaN or Inf coordinates."""
        torsions = jnp.array(np_torsions)
        coords = build_backbone_coords(torsions)
        assert bool(jnp.all(jnp.isfinite(coords)))

    def test_different_torsions_give_different_coords(self):
        """Two distinct torsion sets must produce distinct coordinate sets."""
        torsions_a = jnp.zeros((1, 5, 2))
        torsions_b = jnp.ones((1, 5, 2)) * 0.5
        coords_a = build_backbone_coords(torsions_a)
        coords_b = build_backbone_coords(torsions_b)
        assert not bool(jnp.allclose(coords_a, coords_b))

    def test_invalid_torsions_shape(self):
        """Ensure exception is raised for invalid torsion shapes."""
        with pytest.raises(ValueError, match="Expected torsions shape"):
            build_backbone_coords(jnp.zeros((10, 20)))  # Missing dimension


# ---------------------------------------------------------------------------
# Encoder and Decoder — in isolation
# ---------------------------------------------------------------------------


class TestEncoder:
    @pytest.mark.parametrize("batch_size", [1, 4])
    @pytest.mark.parametrize("seq_len", [5, 10])
    @pytest.mark.parametrize("features", [2, 4])
    @pytest.mark.parametrize("latent_dim", [8, 16])
    def test_output_shapes(self, batch_size, seq_len, features, latent_dim):
        """Encoder must return two tensors both shaped (batch_size, latent_dim)."""
        hidden_dim = 32

        encoder = Encoder(latent_dim=latent_dim, hidden_dim=hidden_dim)
        rng = jax.random.PRNGKey(0)
        x = jnp.ones((batch_size, seq_len, features))
        params = encoder.init(rng, x)["params"]  # type: ignore[index]
        mean, logvar = encoder.apply({"params": params}, x)  # type: ignore[misc]

        assert mean.shape == (batch_size, latent_dim)  # type: ignore[union-attr]
        assert logvar.shape == (batch_size, latent_dim)  # type: ignore[union-attr]

    def test_mean_and_logvar_are_different(self):
        """Mean and log-variance heads should produce different values."""
        encoder = Encoder(latent_dim=8, hidden_dim=32)
        rng = jax.random.PRNGKey(1)
        x = jnp.ones((1, 5, 4))
        params = encoder.init(rng, x)["params"]  # type: ignore[index]
        mean, logvar = encoder.apply({"params": params}, x)  # type: ignore[misc]
        assert not bool(jnp.allclose(mean, logvar))  # type: ignore[arg-type]

    def test_invalid_input_shape(self):
        """Ensure exception is raised for invalid x shapes."""
        encoder = Encoder(latent_dim=8, hidden_dim=32)
        rng = jax.random.PRNGKey(0)
        x_init = jnp.ones((1, 5, 4))
        params = encoder.init(rng, x_init)["params"]  # type: ignore[index]

        with pytest.raises(ValueError, match="Expected x shape"):
            encoder.apply({"params": params}, jnp.ones((5, 4)))  # Missing batch dim


class TestDecoder:
    @pytest.mark.parametrize("ensemble_size", [1, 8])
    @pytest.mark.parametrize("seq_len", [5, 10])
    @pytest.mark.parametrize("latent_dim", [8, 16])
    def test_output_shape(self, ensemble_size, seq_len, latent_dim):
        """Decoder must return (ensemble_size, seq_len, 2) torsion tensor."""
        decoder = Decoder(seq_len=seq_len, hidden_dim=32)
        rng = jax.random.PRNGKey(0)
        z = jnp.ones((ensemble_size, latent_dim))
        params = decoder.init(rng, z)["params"]  # type: ignore[index]
        torsions = decoder.apply({"params": params}, z)  # type: ignore[misc]
        assert torsions.shape == (ensemble_size, seq_len, 2)  # type: ignore[union-attr]

    @settings(deadline=None)
    @given(
        arrays(
            np.float32, (10, 16), elements=st.floats(min_value=-100.0, max_value=100.0, width=32)
        )
    )
    def test_torsions_bounded_in_pi(self, np_z):
        """tanh * π activation keeps all torsions in the closed interval [−π, π]."""
        seq_len = 10
        decoder = Decoder(seq_len=seq_len, hidden_dim=64)
        rng = jax.random.PRNGKey(2)
        z = jnp.array(np_z)
        params = decoder.init(rng, z)["params"]  # type: ignore[index]
        torsions = decoder.apply({"params": params}, z)  # type: ignore[misc]
        assert bool(jnp.all(torsions >= -jnp.pi))  # type: ignore[operator]
        assert bool(jnp.all(torsions <= jnp.pi))  # type: ignore[operator]

    def test_invalid_input_shape(self):
        """Ensure exception is raised for invalid z shapes."""
        decoder = Decoder(seq_len=10, hidden_dim=32)
        rng = jax.random.PRNGKey(0)
        z_init = jnp.ones((1, 16))
        params = decoder.init(rng, z_init)["params"]  # type: ignore[index]

        with pytest.raises(ValueError, match="Expected z shape"):
            decoder.apply({"params": params}, jnp.ones((16,)))  # Missing ensemble dim


# ---------------------------------------------------------------------------
# build_backbone_coords — geometric correctness against known conformations
# ---------------------------------------------------------------------------


def _dihedral(p0, p1, p2, p3):
    """Signed dihedral ∠(p0, p1, p2, p3) in degrees (IUPAC convention)."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def _bond_angle(a, b, c):
    """Bond angle ∠(a, b, c) in degrees."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _build_uniform(phi_deg, psi_deg, n_res):
    """Build a single chain with identical (φ, ψ) at every residue."""
    torsions = np.tile([[np.radians(phi_deg), np.radians(psi_deg)]], (n_res, 1))
    return np.asarray(build_backbone_coords(jnp.array(torsions)[None]))[0]


class TestBackboneGeometry:
    """The torsions that go in must be the torsions measured back out.

    Regression guard for the dihedral→atom assignment.  An off-by-one in the
    (ψ, ω, φ) interleaving still yields finite coordinates of the right shape,
    so only measuring the angles back out of the structure catches it.
    """

    @pytest.mark.parametrize(
        "phi_deg, psi_deg",
        [(-57.0, -47.0), (-139.0, 135.0), (-75.0, 145.0), (-120.0, 60.0)],
    )
    def test_torsions_are_recovered_from_coordinates(self, phi_deg, psi_deg):
        n_res = 8
        coords = _build_uniform(phi_deg, psi_deg, n_res)

        for i in range(1, n_res):
            phi = _dihedral(coords[3 * i - 1], coords[3 * i], coords[3 * i + 1], coords[3 * i + 2])
            assert phi == pytest.approx(phi_deg, abs=0.5), f"φ wrong at residue {i}"

        for i in range(n_res - 1):
            psi = _dihedral(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2], coords[3 * i + 3])
            assert psi == pytest.approx(psi_deg, abs=0.5), f"ψ wrong at residue {i}"

    def test_peptide_bond_is_trans(self):
        """ω must stay fixed at 180° regardless of the predicted φ/ψ."""
        n_res = 8
        coords = _build_uniform(-63.0, 112.0, n_res)
        for i in range(n_res - 1):
            omega = _dihedral(
                coords[3 * i + 1], coords[3 * i + 2], coords[3 * i + 3], coords[3 * i + 4]
            )
            assert abs(omega) == pytest.approx(180.0, abs=0.5), f"ω not trans at residue {i}"

    def test_bond_lengths_and_angles_are_ideal(self):
        """Every residue, including the first, uses the idealised geometry."""
        n_res = 6
        coords = _build_uniform(-57.0, -47.0, n_res)

        for i in range(n_res):
            n_atom, ca, c = coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]
            assert np.linalg.norm(ca - n_atom) == pytest.approx(1.458, abs=1e-3)
            assert np.linalg.norm(c - ca) == pytest.approx(1.525, abs=1e-3)
            assert _bond_angle(n_atom, ca, c) == pytest.approx(111.2, abs=0.1)

        for i in range(n_res - 1):
            c, n_next = coords[3 * i + 2], coords[3 * i + 3]
            assert np.linalg.norm(n_next - c) == pytest.approx(1.329, abs=1e-3)

    def test_consecutive_ca_distance(self):
        """Cα(i)–Cα(i+1) is 3.80 Å across a trans peptide bond."""
        coords = _build_uniform(-139.0, 135.0, 8)
        ca = coords[1::3]
        dists = np.linalg.norm(np.diff(ca, axis=0), axis=-1)
        assert np.allclose(dists, 3.80, atol=0.01), f"Cα–Cα distances: {dists}"

    @pytest.mark.parametrize(
        "name, phi_deg, psi_deg, rise",
        [
            ("alpha helix", -57.0, -47.0, 1.5),
            ("beta strand", -139.0, 135.0, 3.4),
            ("polyproline II", -75.0, 145.0, 3.1),
        ],
    )
    def test_secondary_structure_rise_per_residue(self, name, phi_deg, psi_deg, rise):
        """Canonical (φ, ψ) must reproduce the textbook axial rise per residue."""
        n_res = 30
        ca = _build_uniform(phi_deg, psi_deg, n_res)[1::3]
        axis = ca[-1] - ca[0]
        axis = axis / np.linalg.norm(axis)
        projection = ca @ axis
        observed = (projection[-1] - projection[0]) / (n_res - 1)
        assert observed == pytest.approx(rise, abs=0.15), (
            f"{name}: rise {observed:.2f} Å/residue, expected ≈{rise} Å/residue"
        )


def test_single_residue_raises_clear_error():
    """seq_len < 2 must raise a clear message, not an IndexError from the NeRF kernel."""
    with pytest.raises(ValueError, match="at least 2 residues"):
        build_backbone_coords(jnp.zeros((2, 1, 2)))
