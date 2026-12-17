"""Unit tests for Samples container."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from unxt import Q, ustrip

from harv.kepler.orbits import (
    astrometric_orbit_at_times,
    rv_at_times,
    thiele_innes_unit,
)
from harv.models.parameterizations.rv import SqrtEccRV, StandardRV
from harv.samplers.samples import Samples, _MetadataView, pad_and_stack_samples


def _make_astro_samples() -> Samples:
    """Helper: astrometry Samples with 3 draws."""
    nonlinear = {
        "period": Q(jnp.array([10.0, 100.0, 1000.0]), "day"),
        "eccentricity": Q(jnp.array([0.1, 0.2, 0.3]), ""),
        "phase_peri": Q(jnp.array([0.0, 0.25, 0.5]), ""),
        "cos_i": Q(jnp.array([0.5, 0.6, 0.7]), ""),
        "arg_peri": Q(jnp.array([0.5, 1.0, 1.5]), "rad"),
        "lon_asc_node": Q(jnp.array([1.0, 2.0, 3.0]), "rad"),
    }
    linear = {
        "ra0": Q(jnp.array([10.0, 11.0, 12.0]), "mas"),
        "dec0": Q(jnp.array([20.0, 21.0, 22.0]), "mas"),
        "pmra": Q(jnp.array([5.0, 6.0, 7.0]), "mas/yr"),
        "pmdec": Q(jnp.array([-3.0, -2.0, -1.0]), "mas/yr"),
        "parallax": Q(jnp.array([10.0, 11.0, 12.0]), "mas"),
        "semi_major_axis": Q(jnp.array([1.0, 1.1, 1.2]), "mas"),
    }
    return Samples(
        nonlinear=nonlinear,
        linear=linear,
        model_type="AlongScanAstrometryModel",
        metadata={"time_ref": 0.0},
    )


class TestSamplesCreation:
    """Tests for creating Samples objects."""

    def test_basic_creation(self):
        """Test creating a basic Samples object."""
        samples = _make_astro_samples()

        assert samples.n_samples == 3
        assert samples.model_type == "AlongScanAstrometryModel"

    def test_n_samples_property(self):
        """Test that n_samples returns correct value."""
        nonlinear = {
            "period": Q(jnp.array([100.0, 200.0]), "day"),
            "eccentricity": Q(jnp.array([0.1, 0.2]), ""),
            "phase_peri": Q(jnp.array([0.0, 0.5]), ""),
            "arg_peri": Q(jnp.array([1.0, 2.0]), "rad"),
        }
        linear = {
            "rv_semiamp": Q(jnp.array([1.0, 3.0]), "km/s"),
            "v_sys": Q(jnp.array([2.0, 4.0]), "km/s"),
        }

        samples = Samples(
            nonlinear=nonlinear,
            linear=linear,
            model_type="RVModel",
            metadata={},
        )

        assert samples.n_samples == 2
        assert len(samples) == 2

    def test_n_samples_without_nonlinear_columns(self):
        """A null model has only linear columns; no columns at all means zero rows."""
        samples = Samples(nonlinear={}, linear={"v_sys": Q(jnp.zeros((4, 3)), "km/s")})
        assert samples.n_samples == 3
        assert samples.batch_shape == (4,)
        empty = Samples(nonlinear={}, linear={})
        assert empty.n_samples == 0
        assert empty.batch_shape == ()


class TestSamplesAccess:
    """Tests for accessing parameters from Samples."""

    @pytest.fixture
    def astrometry_samples(self):
        """Create sample astrometry Samples object."""
        return _make_astro_samples()

    def test_getitem_nonlinear(self, astrometry_samples):
        """Test accessing nonlinear parameters returns Q."""
        ecc = astrometry_samples["eccentricity"]
        assert isinstance(ecc, Q)
        assert ecc.shape == (3,)
        assert jnp.allclose(ecc.value, jnp.array([0.1, 0.2, 0.3]))

    def test_getitem_linear(self, astrometry_samples):
        """Test accessing linear parameters."""
        parallax = astrometry_samples["parallax"]
        assert isinstance(parallax, Q)
        assert parallax.shape == (3,)

    def test_getitem_period_and_log_period(self, astrometry_samples):
        """Test period (stored) and log10_period (derived)."""
        period = astrometry_samples["period"]
        assert isinstance(period, Q)
        assert jnp.allclose(period.value, jnp.array([10.0, 100.0, 1000.0]))

        log10_period = astrometry_samples["log10_period"]
        expected = jnp.array([1.0, 2.0, 3.0])
        assert jnp.allclose(log10_period, expected)

    def test_getitem_invalid_key(self, astrometry_samples):
        """Test that invalid key raises KeyError."""
        with pytest.raises(KeyError, match="not found"):
            _ = astrometry_samples["invalid_param"]

    def test_getitem_int_positive(self, astrometry_samples):
        """Positive integer index returns a length-1 Samples for that row."""
        s = astrometry_samples[0]
        assert s.n_samples == 1
        assert jnp.allclose(s["eccentricity"].value, jnp.array([0.1]))

    def test_getitem_int_negative(self, astrometry_samples):
        """Negative integer index returns the row counted from the end."""
        s_last = astrometry_samples[-1]
        assert s_last.n_samples == 1
        assert jnp.allclose(s_last["eccentricity"].value, jnp.array([0.3]))

        s_second_to_last = astrometry_samples[-2]
        assert s_second_to_last.n_samples == 1
        assert jnp.allclose(s_second_to_last["eccentricity"].value, jnp.array([0.2]))

    def test_getitem_int_first_negative(self, astrometry_samples):
        """``samples[-n_samples]`` is equivalent to ``samples[0]``."""
        n = astrometry_samples.n_samples
        assert jnp.allclose(
            astrometry_samples[-n]["eccentricity"].value,
            astrometry_samples[0]["eccentricity"].value,
        )

    def test_getitem_int_out_of_range_raises(self, astrometry_samples):
        """Out-of-range int (positive or negative) raises IndexError."""
        n = astrometry_samples.n_samples
        with pytest.raises(IndexError, match="out of range"):
            _ = astrometry_samples[n]
        with pytest.raises(IndexError, match="out of range"):
            _ = astrometry_samples[-(n + 1)]

    def test_getitem_slice(self, astrometry_samples):
        """Slice indexing returns a Samples with the sliced rows."""
        s = astrometry_samples[:2]
        assert s.n_samples == 2
        assert jnp.allclose(s["eccentricity"].value, jnp.array([0.1, 0.2]))

    def test_keys_method(self, astrometry_samples):
        """Test keys() returns all parameter names."""
        keys = astrometry_samples.keys()
        assert isinstance(keys, list)
        assert "period" in keys
        assert "log10_period" in keys
        assert "eccentricity" in keys
        assert "parallax" in keys
        assert "semi_major_axis_AU" in keys
        # 6 nonlinear + 6 linear + 4 derived
        # (log10_period, time_peri, inclination, semi_major_axis_AU) = 16
        assert len(keys) == 16

    def test_joint_rv_gaia_keys_all_work(self, astrometry_samples):
        """RV + Gaia joint samples get the mass keys despite namespaced jitters.

        Their linear names don't collide, so they stay bare, and only the
        per-component jitters are namespaced.
        """
        n = astrometry_samples.n_samples
        ones = jnp.ones(n)
        joint = Samples(
            nonlinear={
                **astrometry_samples.nonlinear,
                "rv.jitter": Q(ones, "km/s"),
                "astrom.jitter": Q(ones, "mas"),
            },
            linear={**astrometry_samples.linear, "rv_semiamp": Q(ones, "km/s")},
            model_type="JointModel",
        )
        keys = joint.keys()
        assert {"binary_mass_function", "semi_major_axis_AU"} <= set(keys)
        assert set(joint.median()) == set(keys)
        # Joint RV + Gaia uses the astrometric mass function, ignoring sin_i.
        m1 = Q(1.0, "Msun")
        expected = astrometry_samples.companion_mass(m1).value
        assert jnp.allclose(joint.companion_mass(m1).value, expected)
        assert jnp.allclose(joint.companion_mass(m1, sin_i=0.1).value, expected)

    def test_keys_skip_derived_keys_without_bare_inputs(self):
        """Per-component periods, SqrtEccRV, and a bare input with a namespaced copy."""
        ones = jnp.ones(2)
        per_star_periods = Samples(
            nonlinear={
                "primary.period": Q(ones, "day"),
                "secondary.period": Q(ones, "day"),
            },
            linear={
                "primary.rv_semiamp": Q(ones, "km/s"),
                "secondary.rv_semiamp": Q(ones, "km/s"),
            },
            model_type="JointModel",
        )
        sqrt_ecc = Samples(
            nonlinear={
                "period": Q(ones, "day"),
                "sqrte_cosw": Q(0.1 * ones, ""),
                "sqrte_sinw": Q(0.1 * ones, ""),
                "mean_longitude": Q(ones, "rad"),
            },
            linear={"rv_semiamp": Q(ones, "km/s")},
            model_type="RVModel",
        )
        bare_and_namespaced = Samples(
            nonlinear={
                "period": Q(ones, "day"),
                "eccentricity": Q(0.1 * ones, ""),
                "astro.eccentricity": Q(0.2 * ones, ""),
            },
            linear={"rv_semiamp": Q(ones, "km/s")},
            model_type="JointModel",
        )
        assert "log10_period" not in per_star_periods
        assert "binary_mass_function" not in sqrt_ecc
        assert "binary_mass_function" not in bare_and_namespaced
        for s in (per_star_periods, sqrt_ecc, bare_and_namespaced):
            assert set(s.median()) == set(s.keys())

    def test_unit_conversion_angles(self):
        """Test that angles are returned with correct units."""
        nonlinear = {
            "period": Q(jnp.array([100.0]), "day"),
            "eccentricity": Q(jnp.array([0.1]), ""),
            "phase_peri": Q(jnp.array([0.0]), ""),
            "arg_peri": Q(jnp.array([1.57]), "rad"),
            "lon_asc_node": Q(jnp.array([3.14]), "rad"),
        }
        linear = {
            "rv_semiamp": Q(jnp.array([1.0]), "km/s"),
            "v_sys": Q(jnp.array([2.0]), "km/s"),
        }

        samples = Samples(
            nonlinear=nonlinear,
            linear=linear,
            model_type="RVModel",
            metadata={},
        )

        arg_peri = samples["arg_peri"]
        assert isinstance(arg_peri, Q)
        assert str(arg_peri.unit) == "rad"


class TestMetadataView:
    """Tests for the Q-aware ``samples.meta`` read view."""

    def test_q_reassembly(self):
        view = _MetadataView({"time_ref": 100.0, "time_ref_unit": "day"})
        v = view["time_ref"]
        assert isinstance(v, Q)
        assert float(ustrip("day", v)) == 100.0
        assert str(v.unit) == "d"

    def test_plain_scalar_passthrough(self):
        view = _MetadataView({"num_chains": 4, "name": "rv_run"})
        assert view["num_chains"] == 4
        assert view["name"] == "rv_run"

    def test_missing_key_raises(self):
        view = _MetadataView({"time_ref": 0.0, "time_ref_unit": "day"})
        with pytest.raises(KeyError):
            _ = view["missing"]

    def test_get_default(self):
        view = _MetadataView({"time_ref": 0.0, "time_ref_unit": "day"})
        assert view.get("missing", 7) == 7
        # ``get`` should still reassemble the Q for present keys.
        assert isinstance(view.get("time_ref"), Q)

    def test_iter_hides_unit_companions(self):
        view = _MetadataView({"time_ref": 0.0, "time_ref_unit": "day", "num_chains": 2})
        assert sorted(view) == ["num_chains", "time_ref"]
        assert list(view.keys()) == ["time_ref", "num_chains"]
        assert len(view) == 2

    def test_contains_hides_unit_companions(self):
        view = _MetadataView({"time_ref": 0.0, "time_ref_unit": "day"})
        assert "time_ref" in view
        assert "time_ref_unit" not in view  # companion is hidden
        assert "missing" not in view

    def test_unit_without_base_is_visible(self):
        # A "_unit"-suffixed key with no matching base is a normal entry.
        view = _MetadataView({"orphan_unit": "day"})
        assert "orphan_unit" in view
        assert view["orphan_unit"] == "day"
        assert list(view) == ["orphan_unit"]

    def test_items_reassembles(self):
        view = _MetadataView({"time_ref": 0.0, "time_ref_unit": "day", "num_chains": 2})
        items = dict(view.items())
        assert isinstance(items["time_ref"], Q)
        assert items["num_chains"] == 2

    def test_samples_meta_property(self):
        samples = Samples(
            nonlinear={
                "period": Q(jnp.array([100.0]), "day"),
                "eccentricity": Q(jnp.array([0.1]), ""),
                "phase_peri": Q(jnp.array([0.0]), ""),
                "arg_peri": Q(jnp.array([1.0]), "rad"),
            },
            linear={
                "rv_semiamp": Q(jnp.array([1.0]), "km/s"),
                "v_sys": Q(jnp.array([2.0]), "km/s"),
            },
            model_type="RVModel",
            metadata={"time_ref": 50.0, "time_ref_unit": "day", "num_chains": 1},
        )
        time_ref = samples.meta["time_ref"]
        assert isinstance(time_ref, Q)
        assert float(ustrip("day", time_ref)) == 50.0
        assert samples.meta["num_chains"] == 1


class TestSamplesRepr:
    """Tests for Samples string representation."""

    def test_repr(self):
        """Test __repr__ method."""
        nonlinear = {
            "period": Q(jnp.array([100.0, 200.0]), "day"),
            "eccentricity": Q(jnp.array([0.1, 0.2]), ""),
            "phase_peri": Q(jnp.array([0.0, 0.5]), ""),
            "arg_peri": Q(jnp.array([1.0, 2.0]), "rad"),
        }
        linear = {
            "rv_semiamp": Q(jnp.array([1.0, 3.0]), "km/s"),
            "v_sys": Q(jnp.array([2.0, 4.0]), "km/s"),
        }

        samples = Samples(
            nonlinear=nonlinear,
            linear=linear,
            model_type="RVModel",
            metadata={},
        )

        repr_str = repr(samples)
        assert "n_samples=2" in repr_str
        assert "model_type='RVModel'" in repr_str
        assert "parameters=" in repr_str


class TestSamplesJAX:
    """Tests for JAX compatibility."""

    def test_pytree_flatten_unflatten(self):
        """Test that Samples is a valid JAX pytree."""
        samples = _make_astro_samples()
        leaves, treedef = jax.tree_util.tree_flatten(samples)
        reconstructed = jax.tree_util.tree_unflatten(treedef, leaves)
        assert reconstructed.n_samples == samples.n_samples
        assert jnp.allclose(
            reconstructed["eccentricity"].value, samples["eccentricity"].value
        )


class TestSamplesToArviz:
    """Tests for Samples.to_arviz chain-reshape behaviour."""

    def test_single_chain_shape(self):
        """Without num_chains metadata, to_arviz produces (1, n_samples) arrays."""
        pytest.importorskip("arviz")
        samples = Samples(
            nonlinear={
                "period": Q(jnp.array([100.0, 101.0, 99.5, 100.5]), "day"),
                "eccentricity": Q(jnp.array([0.1, 0.15, 0.12, 0.11]), ""),
                "phase_peri": Q(jnp.array([0.3, 0.31, 0.29, 0.28]), ""),
                "arg_peri": Q(jnp.array([1.0, 1.1, 0.9, 1.2]), "rad"),
            },
            linear={
                "rv_semiamp": Q(jnp.array([10.0, 11.0, 9.5, 10.5]), "km/s"),
                "v_sys": Q(jnp.array([5.0, 5.1, 4.9, 5.2]), "km/s"),
            },
            model_type="RVModel",
            metadata={},
        )
        idata = samples.to_arviz(["period", "eccentricity"])
        period_arr = idata.posterior["period"].values
        assert period_arr.shape == (1, 4)

    def test_multi_chain_shape(self):
        """With num_chains=2 in metadata, to_arviz produces (2, n_per_chain) arrays."""
        pytest.importorskip("arviz")
        # 6 samples = 2 chains x 3 draws
        samples = Samples(
            nonlinear={
                "period": Q(jnp.arange(6, dtype=float) + 100.0, "day"),
                "eccentricity": Q(jnp.full(6, 0.1), ""),
                "phase_peri": Q(jnp.full(6, 0.3), ""),
                "arg_peri": Q(jnp.full(6, 1.0), "rad"),
            },
            linear={
                "rv_semiamp": Q(jnp.full(6, 10.0), "km/s"),
                "v_sys": Q(jnp.full(6, 0.0), "km/s"),
            },
            model_type="RVModel",
            metadata={"num_chains": 2},
        )
        idata = samples.to_arviz(["period"])
        period_arr = idata.posterior["period"].values
        assert period_arr.shape == (2, 3)

    def test_indivisible_falls_back_to_one_chain(self):
        """When n_samples % num_chains != 0, fall back to a single chain."""
        pytest.importorskip("arviz")
        samples = Samples(
            nonlinear={
                "period": Q(jnp.array([100.0, 101.0, 99.5]), "day"),
                "eccentricity": Q(jnp.full(3, 0.1), ""),
                "phase_peri": Q(jnp.full(3, 0.3), ""),
                "arg_peri": Q(jnp.full(3, 1.0), "rad"),
            },
            linear={
                "rv_semiamp": Q(jnp.full(3, 10.0), "km/s"),
                "v_sys": Q(jnp.full(3, 0.0), "km/s"),
            },
            model_type="RVModel",
            metadata={"num_chains": 2},  # 3 % 2 != 0
        )
        with pytest.warns(UserWarning, match="not divisible by num_chains"):
            idata = samples.to_arviz(["period"])
        period_arr = idata.posterior["period"].values
        assert period_arr.shape == (1, 3)


def _make_rv_samples_with_signs(K_values: list[float]) -> Samples:
    """RV-only Samples with controllable rv_semiamp signs."""
    n = len(K_values)
    return Samples(
        nonlinear={
            "period": Q(jnp.full(n, 100.0), "day"),
            "eccentricity": Q(jnp.full(n, 0.3), ""),
            "phase_peri": Q(jnp.full(n, 0.25), ""),
            "arg_peri": Q(jnp.linspace(0.5, 2.5, n), "rad"),
        },
        linear={
            "rv_semiamp": Q(jnp.asarray(K_values), "km/s"),
            "v_sys": Q(jnp.full(n, 5.0), "km/s"),
        },
        model_type="RVModel",
        metadata={"time_ref": 0.0, "time_ref_unit": "day"},
    )


def _make_astro_samples_with_signs(a_values: list[float]) -> Samples:
    """Astrometry-only Samples with controllable semi_major_axis signs."""
    n = len(a_values)
    return Samples(
        nonlinear={
            "period": Q(jnp.full(n, 300.0), "day"),
            "eccentricity": Q(jnp.full(n, 0.3), ""),
            "phase_peri": Q(jnp.full(n, 0.1), ""),
            "arg_peri": Q(jnp.linspace(0.5, 2.5, n), "rad"),
            "cos_i": Q(jnp.full(n, 0.4), ""),
            "lon_asc_node": Q(jnp.full(n, 0.8), "rad"),
        },
        linear={
            "ra0": Q(jnp.zeros(n), "mas"),
            "dec0": Q(jnp.zeros(n), "mas"),
            "pmra": Q(jnp.zeros(n), "mas/yr"),
            "pmdec": Q(jnp.zeros(n), "mas/yr"),
            "parallax": Q(jnp.full(n, 5.0), "mas"),
            "semi_major_axis": Q(jnp.asarray(a_values), "mas"),
        },
        model_type="AlongScanAstrometryModel",
        metadata={"time_ref": 0.0, "time_ref_unit": "day"},
    )


def _make_joint_samples_with_signs(
    K_values: list[float], a_values: list[float]
) -> Samples:
    """Joint RV+astrometry Samples with controllable K and a signs."""
    assert len(K_values) == len(a_values)
    n = len(K_values)
    return Samples(
        nonlinear={
            "period": Q(jnp.full(n, 300.0), "day"),
            "eccentricity": Q(jnp.full(n, 0.3), ""),
            "phase_peri": Q(jnp.full(n, 0.1), ""),
            "arg_peri": Q(jnp.linspace(0.5, 2.5, n), "rad"),
            "cos_i": Q(jnp.full(n, 0.4), ""),
            "lon_asc_node": Q(jnp.full(n, 0.8), "rad"),
        },
        linear={
            "rv_semiamp": Q(jnp.asarray(K_values), "km/s"),
            "v_sys": Q(jnp.zeros(n), "km/s"),
            "ra0": Q(jnp.zeros(n), "mas"),
            "dec0": Q(jnp.zeros(n), "mas"),
            "pmra": Q(jnp.zeros(n), "mas/yr"),
            "pmdec": Q(jnp.zeros(n), "mas/yr"),
            "parallax": Q(jnp.full(n, 5.0), "mas"),
            "semi_major_axis": Q(jnp.asarray(a_values), "mas"),
        },
        model_type="JointModel",
        metadata={"time_ref": 0.0, "time_ref_unit": "day"},
    )


class TestSamplesWrapAngles:
    """Tests for Samples.wrap_angles."""

    def test_rv_only_flips_negative_K(self):
        """Negative rv_semiamp entries flip to positive; arg_peri shifts by pi."""
        samples = _make_rv_samples_with_signs([-10.0, 12.0, -8.0, 5.0])
        old_omega = samples["arg_peri"].value
        wrapped = samples.wrap_angles()
        new_K = wrapped["rv_semiamp"].value
        new_omega = wrapped["arg_peri"].value
        assert bool((new_K >= 0).all())
        # Flipped indices: 0, 2.  Positive entries unchanged.
        assert jnp.allclose(new_K, jnp.array([10.0, 12.0, 8.0, 5.0]))
        expected_omega = jnp.where(
            jnp.array([True, False, True, False]),
            jnp.mod(old_omega + jnp.pi, 2 * jnp.pi),
            old_omega,
        )
        assert jnp.allclose(new_omega, expected_omega)

    def test_astrometry_only_flips_negative_a(self):
        """When no rv_semiamp present, fall back to semi_major_axis trigger."""
        samples = _make_astro_samples_with_signs([-1.5, 2.0, -0.5])
        old_omega = samples["arg_peri"].value
        wrapped = samples.wrap_angles()
        new_a = wrapped["semi_major_axis"].value
        new_omega = wrapped["arg_peri"].value
        assert bool((new_a >= 0).all())
        assert jnp.allclose(new_a, jnp.array([1.5, 2.0, 0.5]))
        expected_omega = jnp.where(
            jnp.array([True, False, True]),
            jnp.mod(old_omega + jnp.pi, 2 * jnp.pi),
            old_omega,
        )
        assert jnp.allclose(new_omega, expected_omega)

    def test_joint_flips_both_K_and_a_together(self):
        """In a joint fit, K<0 implies a flip on both K and a."""
        # K and a both negative for first two, both positive for last two.
        samples = _make_joint_samples_with_signs(
            K_values=[-10.0, -8.0, 5.0, 7.0],
            a_values=[-2.0, -1.5, 1.0, 1.2],
        )
        wrapped = samples.wrap_angles()
        assert jnp.allclose(
            wrapped["rv_semiamp"].value, jnp.array([10.0, 8.0, 5.0, 7.0])
        )
        assert jnp.allclose(
            wrapped["semi_major_axis"].value, jnp.array([2.0, 1.5, 1.0, 1.2])
        )

    def test_rv_invariance(self):
        """rv_at_times produces identical signals before and after wrap_angles."""
        samples = _make_rv_samples_with_signs([-10.0, 12.0, -8.0])
        wrapped = samples.wrap_angles()
        times = Q(jnp.linspace(0.0, 300.0, 25), "day")
        for i in range(samples.n_samples):
            kwargs_orig = {
                "period": samples["period"][i],
                "eccentricity": samples["eccentricity"][i],
                "time_peri": samples["time_peri"][i],
                "arg_peri": samples["arg_peri"][i],
                "rv_semiamp": samples["rv_semiamp"][i],
                "v_sys": samples["v_sys"][i],
            }
            kwargs_wrap = {
                "period": wrapped["period"][i],
                "eccentricity": wrapped["eccentricity"][i],
                "time_peri": wrapped["time_peri"][i],
                "arg_peri": wrapped["arg_peri"][i],
                "rv_semiamp": wrapped["rv_semiamp"][i],
                "v_sys": wrapped["v_sys"][i],
            }
            rv_orig = rv_at_times(times, **kwargs_orig)
            rv_wrap = rv_at_times(times, **kwargs_wrap)
            assert jnp.allclose(rv_orig.value, rv_wrap.value, atol=1e-10)

    def test_astrometry_invariance(self):
        """astrometric_orbit_at_times unchanged after wrap_angles."""
        samples = _make_astro_samples_with_signs([-1.5, 2.0, -0.5])
        wrapped = samples.wrap_angles()
        times = Q(jnp.linspace(0.0, 600.0, 25), "day")
        for i in range(samples.n_samples):
            kwargs_orig = {
                "period": samples["period"][i],
                "eccentricity": samples["eccentricity"][i],
                "time_peri": samples["time_peri"][i],
                "arg_peri": samples["arg_peri"][i],
                "cos_i": samples["cos_i"][i],
                "lon_asc_node": samples["lon_asc_node"][i],
                "semi_major_axis": samples["semi_major_axis"][i],
            }
            kwargs_wrap = {
                "period": wrapped["period"][i],
                "eccentricity": wrapped["eccentricity"][i],
                "time_peri": wrapped["time_peri"][i],
                "arg_peri": wrapped["arg_peri"][i],
                "cos_i": wrapped["cos_i"][i],
                "lon_asc_node": wrapped["lon_asc_node"][i],
                "semi_major_axis": wrapped["semi_major_axis"][i],
            }
            dra_orig, ddec_orig = astrometric_orbit_at_times(times, **kwargs_orig)
            dra_wrap, ddec_wrap = astrometric_orbit_at_times(times, **kwargs_wrap)
            assert jnp.allclose(dra_orig.value, dra_wrap.value, atol=1e-10)
            assert jnp.allclose(ddec_orig.value, ddec_wrap.value, atol=1e-10)

    def test_no_op_when_all_positive(self):
        """wrap_angles is a no-op when no entries need flipping."""
        samples = _make_rv_samples_with_signs([10.0, 12.0, 8.0])
        wrapped = samples.wrap_angles()
        assert jnp.allclose(wrapped["rv_semiamp"].value, samples["rv_semiamp"].value)
        assert jnp.allclose(wrapped["arg_peri"].value, samples["arg_peri"].value)

    def test_no_op_when_arg_peri_absent(self):
        """wrap_angles is a no-op when arg_peri is missing from nonlinear."""
        samples = Samples(
            nonlinear={
                "period": Q(jnp.array([100.0, 200.0]), "day"),
                "eccentricity": Q(jnp.array([0.1, 0.2]), ""),
                "phase_peri": Q(jnp.array([0.0, 0.5]), ""),
            },
            linear={
                "rv_semiamp": Q(jnp.array([-1.0, 3.0]), "km/s"),
                "v_sys": Q(jnp.array([2.0, 4.0]), "km/s"),
            },
            model_type="RVModel",
            metadata={},
        )
        wrapped = samples.wrap_angles()
        assert wrapped is samples

    def test_wrapped_omega_is_in_canonical_range(self):
        """Shifted arg_peri values land in [0, 2*pi)."""
        # arg_peri values near 2*pi-epsilon -> +pi -> wrap into low end of range.
        samples = Samples(
            nonlinear={
                "period": Q(jnp.array([100.0, 100.0]), "day"),
                "eccentricity": Q(jnp.array([0.1, 0.1]), ""),
                "phase_peri": Q(jnp.array([0.0, 0.0]), ""),
                "arg_peri": Q(jnp.array([6.0, 0.5]), "rad"),
            },
            linear={
                "rv_semiamp": Q(jnp.array([-1.0, -1.0]), "km/s"),
                "v_sys": Q(jnp.array([0.0, 0.0]), "km/s"),
            },
            model_type="RVModel",
            metadata={},
        )
        wrapped = samples.wrap_angles()
        new_omega = wrapped["arg_peri"].value
        assert bool(((new_omega >= 0) & (new_omega < 2 * jnp.pi)).all())

    def test_sb2_flips_both_K_with_shared_arg_peri(self):
        """SB2 namespaced rv_semiamps flip in lockstep with the shared omega.

        Trigger is the FIRST rv_semiamp-suffixed key (insertion order).
        For samples where it's negative, both K_primary and K_secondary
        are flipped and arg_peri is shifted by pi; positive-trigger samples
        are untouched.
        """
        old_omega_val = jnp.array([1.0, 1.0, 1.0, 1.0])
        samples = Samples(
            nonlinear={
                "period": Q(jnp.full(4, 100.0), "day"),
                "eccentricity": Q(jnp.full(4, 0.3), ""),
                "phase_peri": Q(jnp.full(4, 0.25), ""),
                "arg_peri": Q(old_omega_val, "rad"),
            },
            linear={
                "primary.rv_semiamp": Q(jnp.array([-10.0, 12.0, -8.0, 5.0]), "km/s"),
                "secondary.rv_semiamp": Q(jnp.array([+5.0, -3.0, +4.0, -2.0]), "km/s"),
                "v_sys": Q(jnp.zeros(4), "km/s"),
            },
            model_type="JointModel",
            metadata={},
        )
        wrapped = samples.wrap_angles()

        # Trigger is primary.rv_semiamp -> negative at indices 0 and 2.
        flip_mask = jnp.array([True, False, True, False])

        # Primary K is non-negative everywhere after the wrap.
        new_K1 = wrapped["primary.rv_semiamp"].value
        assert bool((new_K1 >= 0).all())
        assert jnp.allclose(new_K1, jnp.array([10.0, 12.0, 8.0, 5.0]))

        # Secondary K: flipped sign on the same indices as primary.
        new_K2 = wrapped["secondary.rv_semiamp"].value
        assert jnp.allclose(new_K2, jnp.array([-5.0, -3.0, -4.0, -2.0]))

        # arg_peri shifted by pi at the flipped indices, untouched otherwise.
        new_omega = wrapped["arg_peri"].value
        expected_omega = jnp.where(
            flip_mask, jnp.mod(old_omega_val + jnp.pi, 2 * jnp.pi), old_omega_val
        )
        assert jnp.allclose(new_omega, expected_omega)

        # v_sys (shared, unrelated) is unchanged.
        assert jnp.allclose(wrapped["v_sys"].value, jnp.zeros(4))

    def test_joint_sb2_with_semi_major_axis(self):
        """SB2 + astrometry: arg_peri shift then lon_asc_node shift."""
        samples = Samples(
            nonlinear={
                "period": Q(jnp.full(3, 300.0), "day"),
                "eccentricity": Q(jnp.full(3, 0.3), ""),
                "phase_peri": Q(jnp.full(3, 0.1), ""),
                "arg_peri": Q(jnp.linspace(0.5, 2.5, 3), "rad"),
                "cos_i": Q(jnp.full(3, 0.4), ""),
                "lon_asc_node": Q(jnp.full(3, 0.8), "rad"),
            },
            linear={
                "primary.rv_semiamp": Q(jnp.array([-10.0, 8.0, -6.0]), "km/s"),
                "secondary.rv_semiamp": Q(jnp.array([+4.0, -3.0, +2.0]), "km/s"),
                "semi_major_axis": Q(jnp.array([1.5, -2.0, 0.5]), "mas"),
                "v_sys": Q(jnp.zeros(3), "km/s"),
            },
            model_type="JointModel",
            metadata={},
        )
        wrapped = samples.wrap_angles()

        # Step 1 (arg_peri shift) is triggered by primary.rv_semiamp, negative
        # at indices 0 and 2; it flips both rv_semiamp keys and semi_major_axis
        # on those samples.
        assert jnp.allclose(
            wrapped["primary.rv_semiamp"].value, jnp.array([10.0, 8.0, 6.0])
        )
        assert jnp.allclose(
            wrapped["secondary.rv_semiamp"].value, jnp.array([-4.0, -3.0, -2.0])
        )
        # Step 2 (lon_asc_node shift) then flips every still-negative
        # semi_major_axis, so a >= 0 holds on all samples.
        assert jnp.allclose(
            wrapped["semi_major_axis"].value, jnp.array([1.5, 2.0, 0.5])
        )
        assert bool((wrapped["semi_major_axis"].value >= 0).all())

    def test_joint_mixed_signs_makes_K_and_a_positive(self):
        """All four (K, a) sign combinations wrap to K >= 0 and a >= 0."""
        samples = _make_joint_samples_with_signs(
            K_values=[10.0, -10.0, 9.0, -8.0],
            a_values=[2.0, 2.5, -1.5, -2.0],
        )
        wrapped = samples.wrap_angles()
        assert bool((wrapped["rv_semiamp"].value >= 0).all())
        assert bool((wrapped["semi_major_axis"].value >= 0).all())

    def test_joint_mixed_signs_orbit_invariance(self):
        """Joint wrap with mixed K/a signs leaves RV and astrometric orbits intact."""
        samples = _make_joint_samples_with_signs(
            K_values=[10.0, -10.0, 9.0, -8.0],
            a_values=[2.0, 2.5, -1.5, -2.0],
        )
        wrapped = samples.wrap_angles()
        rv_times = Q(jnp.linspace(0.0, 300.0, 25), "day")
        astro_times = Q(jnp.linspace(0.0, 600.0, 25), "day")
        # atol is loose enough to absorb float32 roundoff from the angle
        # arithmetic; a genuine sign error would be an O(1) discrepancy.
        for i in range(samples.n_samples):
            rv_orig = rv_at_times(
                rv_times,
                samples["period"][i],
                samples["eccentricity"][i],
                samples["time_peri"][i],
                samples["arg_peri"][i],
                samples["rv_semiamp"][i],
                samples["v_sys"][i],
            )
            rv_wrap = rv_at_times(
                rv_times,
                wrapped["period"][i],
                wrapped["eccentricity"][i],
                wrapped["time_peri"][i],
                wrapped["arg_peri"][i],
                wrapped["rv_semiamp"][i],
                wrapped["v_sys"][i],
            )
            assert jnp.allclose(rv_orig.value, rv_wrap.value, atol=1e-4)

            dra_orig, ddec_orig = astrometric_orbit_at_times(
                astro_times,
                samples["period"][i],
                samples["eccentricity"][i],
                samples["time_peri"][i],
                samples["arg_peri"][i],
                samples["cos_i"][i],
                samples["lon_asc_node"][i],
                samples["semi_major_axis"][i],
            )
            dra_wrap, ddec_wrap = astrometric_orbit_at_times(
                astro_times,
                wrapped["period"][i],
                wrapped["eccentricity"][i],
                wrapped["time_peri"][i],
                wrapped["arg_peri"][i],
                wrapped["cos_i"][i],
                wrapped["lon_asc_node"][i],
                wrapped["semi_major_axis"][i],
            )
            assert jnp.allclose(dra_orig.value, dra_wrap.value, atol=1e-4)
            assert jnp.allclose(ddec_orig.value, ddec_wrap.value, atol=1e-4)

    def test_per_component_arg_peri_raises(self):
        """Multiple per-component arg_peri keys aren't supported (yet)."""
        samples = Samples(
            nonlinear={
                "period": Q(jnp.full(2, 100.0), "day"),
                "eccentricity": Q(jnp.full(2, 0.3), ""),
                "phase_peri": Q(jnp.full(2, 0.25), ""),
                "primary.arg_peri": Q(jnp.array([1.0, 2.0]), "rad"),
                "secondary.arg_peri": Q(jnp.array([1.0, 2.0]), "rad"),
            },
            linear={
                "primary.rv_semiamp": Q(jnp.array([-10.0, 5.0]), "km/s"),
                "secondary.rv_semiamp": Q(jnp.array([4.0, -3.0]), "km/s"),
                "v_sys": Q(jnp.zeros(2), "km/s"),
            },
            model_type="JointModel",
            metadata={},
        )
        with pytest.raises(NotImplementedError, match="multiple per-component"):
            samples.wrap_angles()

    def test_angles_in_degrees_shift_by_half_a_turn(self):
        """arg_peri / lon_asc_node stored in deg shift by 180 deg, not by 3.14."""
        rad = _make_joint_samples_with_signs(
            K_values=[10.0, -10.0, 9.0, -8.0],
            a_values=[2.0, 2.5, -1.5, -2.0],
        )
        angles = ("arg_peri", "lon_asc_node")
        deg = Samples(
            nonlinear={
                k: v.uconvert("deg") if k in angles else v
                for k, v in rad.nonlinear.items()
            },
            linear=rad.linear,
            model_type=rad.model_type,
            metadata=rad.metadata,
        )
        wrapped_rad, wrapped_deg = rad.wrap_angles(), deg.wrap_angles()
        for k in angles:
            assert wrapped_deg[k].unit == deg[k].unit
            assert jnp.allclose(
                ustrip("rad", wrapped_deg[k]), ustrip("rad", wrapped_rad[k])
            )

    def test_dimensionless_angles_are_read_as_radians(self):
        """A bare angle prior stores arg_peri with unit ''; it wraps as radians."""
        rad = _make_rv_samples_with_signs([-10.0, 12.0, -8.0])
        bare = Samples(
            nonlinear={**rad.nonlinear, "arg_peri": Q(rad["arg_peri"].value, "")},
            linear=rad.linear,
            model_type=rad.model_type,
            metadata=rad.metadata,
        )
        wrapped = bare.wrap_angles()
        assert wrapped["arg_peri"].unit == bare["arg_peri"].unit
        assert jnp.allclose(
            wrapped["arg_peri"].value, rad.wrap_angles()["arg_peri"].value
        )

    @pytest.mark.parametrize("lam_unit", ["rad", "deg"])
    def test_sqrt_ecc_flips_negative_K(self, lam_unit):
        """SqrtEccRV twin: negate K and both sqrte_*, shift mean_longitude by pi."""
        lam_rad = jnp.array([0.4, 5.9, 2.0])
        samples = Samples(
            nonlinear={
                "period": Q(jnp.full(3, 100.0), "day"),
                "sqrte_cosw": Q(jnp.array([0.3, -0.2, 0.1]), ""),
                "sqrte_sinw": Q(jnp.array([0.4, 0.5, -0.6]), ""),
                "mean_longitude": Q(lam_rad, "rad").uconvert(lam_unit),
            },
            linear={
                "rv_semiamp": Q(jnp.array([-10.0, -8.0, 5.0]), "km/s"),
                "v_sys": Q(jnp.zeros(3), "km/s"),
            },
            model_type="RVModel",
            metadata={},
        )
        wrapped = samples.wrap_angles()

        flip = jnp.array([True, True, False])
        sign = jnp.where(flip, -1.0, 1.0)
        assert jnp.allclose(wrapped["rv_semiamp"].value, jnp.array([10.0, 8.0, 5.0]))
        for k in ("sqrte_cosw", "sqrte_sinw"):
            assert jnp.allclose(wrapped[k].value, sign * samples[k].value)
        assert wrapped["mean_longitude"].unit == samples["mean_longitude"].unit
        expected = jnp.where(flip, jnp.mod(lam_rad + jnp.pi, 2 * jnp.pi), lam_rad)
        assert jnp.allclose(ustrip("rad", wrapped["mean_longitude"]), expected)

    def test_sqrt_ecc_matches_standard_rv_wrap(self):
        """Wrapping in SqrtEccRV coordinates is the StandardRV wrap, converted."""
        std = _make_rv_samples_with_signs([-10.0, 12.0, -8.0, 5.0])
        via_sqe = (
            std.convert_parameterization(source=StandardRV(), target=SqrtEccRV())
            .wrap_angles()
            .convert_parameterization(source=SqrtEccRV(), target=StandardRV())
        )
        direct = std.wrap_angles()

        assert jnp.allclose(via_sqe["rv_semiamp"].value, direct["rv_semiamp"].value)
        assert jnp.allclose(
            jnp.mod(ustrip("rad", via_sqe["arg_peri"]), 2 * jnp.pi),
            ustrip("rad", direct["arg_peri"]),
        )
        assert jnp.allclose(
            jnp.mod(ustrip("", via_sqe["phase_peri"]), 1.0),
            jnp.mod(ustrip("", direct["phase_peri"]), 1.0),
        )

    def test_sqrt_ecc_wrap_traces_under_jit(self):
        """The SqrtEccRV wrap branches on keys and units only, so it jits."""
        sqe = _make_rv_samples_with_signs([-10.0, 12.0, -8.0]).convert_parameterization(
            source=StandardRV(), target=SqrtEccRV()
        )
        eager = sqe.wrap_angles()
        jitted = eqx.filter_jit(lambda s: s.wrap_angles())(sqe)
        for k in ("rv_semiamp", "sqrte_cosw", "sqrte_sinw", "mean_longitude"):
            assert jnp.allclose(jitted[k].value, eager[k].value)


def _make_ti_samples(n: int = 4) -> Samples:
    """Helper: Thiele-Innes Samples with known Campbell elements."""
    a0 = jnp.ones(n) * 2.0
    arg_peri = jnp.linspace(0.2, 1.5, n)
    lon_asc_node = jnp.linspace(0.5, 2.0, n)
    cos_i = jnp.linspace(0.3, 0.8, n)

    A_arr, B_arr, F_arr, G_arr = jax.vmap(
        lambda w, lon_node, ci: thiele_innes_unit(
            jnp.cos(w), jnp.sin(w), jnp.cos(lon_node), jnp.sin(lon_node), ci
        )
    )(arg_peri, lon_asc_node, cos_i)

    return (
        Samples(
            nonlinear={
                "period": Q(jnp.ones(n) * 365.0, "day"),
                "eccentricity": Q(jnp.zeros(n), ""),
                "phase_peri": Q(jnp.zeros(n), ""),
            },
            linear={
                "ti_A": Q(A_arr * a0, "mas"),
                "ti_B": Q(B_arr * a0, "mas"),
                "ti_F": Q(F_arr * a0, "mas"),
                "ti_G": Q(G_arr * a0, "mas"),
                "ra0": Q(jnp.zeros(n), "mas"),
                "dec0": Q(jnp.zeros(n), "mas"),
                "pmra": Q(jnp.zeros(n), "mas/yr"),
                "pmdec": Q(jnp.zeros(n), "mas/yr"),
                "parallax": Q(jnp.ones(n), "mas"),
            },
            model_type="AlongScanAstrometryModel",
            metadata={},
        ),
        a0,
        arg_peri,
        lon_asc_node,
        cos_i,
    )


class TestSamplesAstrometricMirror:
    """Tests for Samples.with_astrometric_mirror."""

    def test_interleaves_mirrors_with_shifted_angles_and_negated_K(self):
        samples = _make_joint_samples_with_signs(
            K_values=[10.0, -8.0, 5.0], a_values=[2.0, 1.5, -1.0]
        )
        both = samples.with_astrometric_mirror()
        assert both.n_samples == 6
        assert both.ln_likelihood is None
        for name in ("arg_peri", "lon_asc_node"):
            old = samples[name].value
            new = both[name].value
            assert jnp.allclose(new[0::2], old)
            assert jnp.allclose(new[1::2], jnp.mod(old + jnp.pi, 2 * jnp.pi))
        assert jnp.allclose(
            both["rv_semiamp"].value[1::2], -samples["rv_semiamp"].value
        )
        assert jnp.allclose(
            both["semi_major_axis"].value[1::2], samples["semi_major_axis"].value
        )

    def test_mirror_of_mirror_is_the_original(self):
        samples = _make_joint_samples_with_signs(
            K_values=[10.0, -8.0], a_values=[2.0, 1.5]
        )
        twice = samples.with_astrometric_mirror().with_astrometric_mirror()
        for name in ("arg_peri", "lon_asc_node"):
            assert jnp.allclose(twice[name].value[3::4], samples[name].value)
        assert jnp.allclose(
            twice["rv_semiamp"].value[3::4], samples["rv_semiamp"].value
        )

    def test_mirror_leaves_astrometric_orbit_and_rv_curve_unchanged(self):
        """The mirror is an exact symmetry of the untied model."""
        samples = _make_joint_samples_with_signs(K_values=[10.0], a_values=[2.0])
        both = samples.with_astrometric_mirror()
        times = Q(jnp.linspace(0.0, 600.0, 25), "day")

        def predict(i):
            orbit = {
                "period": both["period"][i],
                "eccentricity": both["eccentricity"].value[i],
                "time_peri": both["phase_peri"].value[i] * both["period"][i],
                "arg_peri": both["arg_peri"][i],
            }
            sky = astrometric_orbit_at_times(
                times,
                **orbit,
                cos_i=both["cos_i"].value[i],
                lon_asc_node=both["lon_asc_node"][i],
                semi_major_axis=both["semi_major_axis"][i],
            )
            rv = rv_at_times(
                times,
                **orbit,
                rv_semiamp=both["rv_semiamp"][i],
                v_sys=Q(0.0, "km/s"),
            )
            return [ustrip("mas", sky[0]), ustrip("mas", sky[1]), ustrip("km/s", rv)]

        for original, mirrored in zip(predict(0), predict(1), strict=True):
            assert jnp.allclose(original, mirrored, atol=1e-10)

    def test_mirror_respects_angle_units(self):
        samples = _make_joint_samples_with_signs(K_values=[10.0], a_values=[2.0])
        in_deg = Samples(
            nonlinear={
                **samples.nonlinear,
                "arg_peri": Q([30.0], "deg"),
                "lon_asc_node": Q([200.0], "deg"),
            },
            linear=samples.linear,
            model_type=samples.model_type,
        )
        both = in_deg.with_astrometric_mirror()
        assert jnp.allclose(both["arg_peri"].to("deg").value, jnp.array([30.0, 210.0]))
        assert jnp.allclose(
            both["lon_asc_node"].to("deg").value, jnp.array([200.0, 20.0])
        )

    def test_mirror_keeps_the_padding_mask_of_batched_samples(self):
        batched, mask = pad_and_stack_samples(
            [
                _make_joint_samples_with_signs(
                    K_values=[10.0, 9.0, 8.0], a_values=[2.0, 1.0, 3.0]
                ),
                _make_joint_samples_with_signs(K_values=[5.0], a_values=[1.0]),
            ]
        )
        both = batched.with_astrometric_mirror()
        assert both["arg_peri"].shape == (2, 6)
        assert both.n_samples == 6
        # Each mirror sits next to its original, so the mask doubles by repeat.
        both_mask = np.repeat(mask, 2, axis=-1)
        assert np.array_equal(np.isfinite(both["rv_semiamp"].value), both_mask)

    def test_rv_only_samples_have_no_astrometric_mirror(self):
        with pytest.raises(ValueError, match="lon_asc_node"):
            _make_rv_samples_with_signs([10.0]).with_astrometric_mirror()


class TestThieleInnesToCampbell:
    def test_noop_when_no_ti_params(self):
        s = _make_astro_samples()
        assert s.thiele_innes_to_campbell() is s

    def test_replaces_ti_with_campbell_keys(self):
        s, *_ = _make_ti_samples()
        converted = s.thiele_innes_to_campbell()
        assert "semi_major_axis" in converted.linear
        for k in ("arg_peri", "lon_asc_node", "cos_i"):
            assert k in converted.nonlinear
        for k in ("ti_A", "ti_B", "ti_F", "ti_G"):
            assert k not in converted.linear

    def test_semi_major_axis_recovery(self):
        s, a0_true, *_ = _make_ti_samples()
        converted = s.thiele_innes_to_campbell()
        a0_rec = converted["semi_major_axis"].value
        assert jnp.allclose(a0_rec, a0_true, atol=1e-5)

    def test_angle_sums_recovered(self):
        """TI constants are invariant under (ω,Ω)→(ω+π,Ω+π), so only ω+Ω
        and ω-Ω can be uniquely recovered, not ω and Ω individually."""
        s, _, arg_peri_true, lon_asc_node_true, _ = _make_ti_samples()
        converted = s.thiele_innes_to_campbell()
        w_rec = converted["arg_peri"].value
        O_rec = converted["lon_asc_node"].value

        # ω+Ω and ω-Ω are invariants of the ambiguous pair
        sum_rec = jnp.mod(w_rec + O_rec, 2 * jnp.pi)
        sum_true = jnp.mod(arg_peri_true + lon_asc_node_true, 2 * jnp.pi)
        diff_rec = jnp.mod(w_rec - O_rec, 2 * jnp.pi)
        diff_true = jnp.mod(arg_peri_true - lon_asc_node_true, 2 * jnp.pi)

        assert jnp.allclose(sum_rec, sum_true, atol=1e-4)
        assert jnp.allclose(diff_rec, diff_true, atol=1e-4)

    def test_round_trip_ti_constants(self):
        """Converting Campbell→TI→Campbell→TI should reproduce the original TI."""
        s, *_ = _make_ti_samples()
        converted = s.thiele_innes_to_campbell()
        # Rebuild TI from the recovered Campbell elements
        w_rec = converted["arg_peri"].value
        lon_asc_node_rec = converted["lon_asc_node"].value
        ci_rec = converted["cos_i"].value
        a0_rec = converted["semi_major_axis"].value
        A_rt, B_rt, F_rt, G_rt = jax.vmap(
            lambda w, lon_node, ci: thiele_innes_unit(
                jnp.cos(w), jnp.sin(w), jnp.cos(lon_node), jnp.sin(lon_node), ci
            )
        )(w_rec, lon_asc_node_rec, ci_rec)
        unit = str(s.linear["ti_A"].unit)
        A_orig = ustrip(unit, s.linear["ti_A"])
        B_orig = ustrip(unit, s.linear["ti_B"])
        F_orig = ustrip(unit, s.linear["ti_F"])
        G_orig = ustrip(unit, s.linear["ti_G"])
        assert jnp.allclose(A_rt * a0_rec, A_orig, atol=1e-4)
        assert jnp.allclose(B_rt * a0_rec, B_orig, atol=1e-4)
        assert jnp.allclose(F_rt * a0_rec, F_orig, atol=1e-4)
        assert jnp.allclose(G_rt * a0_rec, G_orig, atol=1e-4)

    def test_cos_i_recovery(self):
        s, _, _, _, cos_i_true = _make_ti_samples()
        converted = s.thiele_innes_to_campbell()
        cos_i_rec = converted["cos_i"].value
        # Convention: cos_i ≥ 0
        assert jnp.all(cos_i_rec >= 0)
        assert jnp.allclose(cos_i_rec, cos_i_true, atol=1e-5)

    def test_preserves_nonlinear_and_non_ti_linear(self):
        s, *_ = _make_ti_samples()
        converted = s.thiele_innes_to_campbell()
        # Nonlinear unchanged
        assert jnp.allclose(converted["period"].value, s["period"].value)
        # Non-TI linear params preserved
        assert jnp.allclose(converted["ra0"].value, s["ra0"].value)
        assert jnp.allclose(converted["parallax"].value, s["parallax"].value)


def _make_rv_samples(
    periods,
    K,
    *,
    with_logprobs: bool = False,
    model_type: str = "RVModel",
    linear_extension_names: tuple[str, ...] = (),
) -> Samples:
    """RV Samples with a given period vector and constant K."""
    n = len(periods)
    nonlinear = {
        "period": Q(jnp.asarray(periods), "day"),
        "eccentricity": Q(jnp.full((n,), 0.1), ""),
        "phase_peri": Q(jnp.full((n,), 0.0), ""),
        "arg_peri": Q(jnp.full((n,), 1.0), "rad"),
    }
    linear = {
        "rv_semiamp": Q(jnp.full((n,), float(K)), "km/s"),
        "v_sys": Q(jnp.full((n,), 0.0), "km/s"),
    }
    kw: dict = {}
    if with_logprobs:
        kw["ln_likelihood"] = jnp.arange(n, dtype=jnp.float32)
        kw["ln_prior"] = -jnp.arange(n, dtype=jnp.float32)
    return Samples(
        nonlinear=nonlinear,
        linear=linear,
        model_type=model_type,
        metadata={"time_ref": 0.0},
        linear_extension_names=linear_extension_names,
        **kw,
    )


class TestBatchedSamples:
    """n_samples / batch_shape support for batched parameter arrays."""

    def test_n_samples_uses_trailing_axis_1d(self):
        s = _make_rv_samples([10.0, 20.0, 30.0], 5.0)
        assert s.n_samples == 3
        assert s.batch_shape == ()

    def test_n_samples_uses_trailing_axis_batched(self):
        # Hand-build a (3, 7) batched Samples by stacking.
        s = Samples(
            nonlinear={
                "period": Q(jnp.zeros((3, 7)) + 100.0, "day"),
                "eccentricity": Q(jnp.zeros((3, 7)) + 0.1, ""),
                "phase_peri": Q(jnp.zeros((3, 7)), ""),
            },
            linear={
                "rv_semiamp": Q(jnp.zeros((3, 7)) + 5.0, "km/s"),
                "v_sys": Q(jnp.zeros((3, 7)), "km/s"),
            },
            model_type="RVModel",
            metadata={"time_ref": 0.0},
        )
        assert s.n_samples == 7
        assert s.batch_shape == (3,)


class TestPadAndStackSamples:
    """Behaviour of ``pad_and_stack_samples``."""

    def test_basic_shape_and_mask(self):
        s1 = _make_rv_samples([10.0, 20.0, 30.0, 40.0], 5.0)
        s2 = _make_rv_samples([100.0] * 7, 6.0)
        s3 = _make_rv_samples([1.0, 2.0, 3.0, 4.0, 5.0], 7.0)

        stacked, mask = pad_and_stack_samples([s1, s2, s3])

        assert stacked.batch_shape == (3,)
        assert stacked.n_samples == 7
        assert mask.shape == (3, 7)
        assert int(mask.sum()) == 4 + 7 + 5

        # Per-entry mask layout: True up to s_i.n_samples, False after.
        assert bool(mask[0, 3]) is True
        assert bool(mask[0, 4]) is False
        assert bool(mask[2, 4]) is True
        assert bool(mask[2, 5]) is False

        # Values land in the right (entity, sample) slots.
        period_pad = stacked["period"]
        assert float(period_pad.value[0, 0]) == 10.0
        assert float(period_pad.value[1, 6]) == 100.0
        assert float(period_pad.value[2, 4]) == 5.0
        # Padded slot is NaN.
        assert jnp.isnan(period_pad.value[0, 4])

    def test_units_and_metadata_round_trip(self):
        s1 = _make_rv_samples([10.0, 20.0], 5.0, linear_extension_names=("offset",))
        s2 = _make_rv_samples([30.0], 6.0, linear_extension_names=("offset",))
        stacked, _mask = pad_and_stack_samples([s1, s2])

        assert str(stacked.nonlinear["period"].unit) == "d"
        assert str(stacked.linear["rv_semiamp"].unit) == "km / s"
        assert stacked.model_type == "RVModel"
        assert stacked.linear_extension_names == ("offset",)
        assert stacked.metadata == s1.metadata

    def test_logprobs_when_all_present(self):
        s1 = _make_rv_samples([10.0, 20.0], 5.0, with_logprobs=True)
        s2 = _make_rv_samples([30.0, 40.0, 50.0], 6.0, with_logprobs=True)
        stacked, mask = pad_and_stack_samples([s1, s2])

        assert stacked.ln_likelihood is not None
        assert stacked.ln_prior is not None
        assert stacked.ln_likelihood.shape == (2, 3)

        # Padded position uses -inf.
        assert bool(jnp.isneginf(stacked.ln_likelihood[0, 2]))
        # Real values preserved.
        assert float(stacked.ln_likelihood[1, 2]) == 2.0
        assert float(stacked.ln_prior[1, 2]) == -2.0
        # Mask agrees with padded positions.
        assert int(mask.sum()) == 2 + 3

    def test_logprobs_inconsistent_becomes_none(self):
        s1 = _make_rv_samples([10.0, 20.0], 5.0, with_logprobs=True)
        s2 = _make_rv_samples([30.0], 6.0, with_logprobs=False)
        stacked, _mask = pad_and_stack_samples([s1, s2])
        assert stacked.ln_likelihood is None
        assert stacked.ln_prior is None

    def test_mismatched_model_type_raises(self):
        s1 = _make_rv_samples([10.0], 5.0, model_type="RVModel")
        s2 = _make_rv_samples([20.0], 6.0, model_type="AlongScanAstrometryModel")
        with pytest.raises(ValueError, match="model_type"):
            pad_and_stack_samples([s1, s2])

    def test_mismatched_keys_raise(self):
        s1 = _make_rv_samples([10.0], 5.0)
        s2 = _make_rv_samples([20.0], 6.0)
        # Drop a nonlinear key from s2.
        bad = Samples(
            nonlinear={k: v for k, v in s2.nonlinear.items() if k != "arg_peri"},
            linear=s2.linear,
            model_type=s2.model_type,
            metadata=s2.metadata,
            linear_extension_names=s2.linear_extension_names,
        )
        with pytest.raises(ValueError, match="nonlinear keys"):
            pad_and_stack_samples([s1, bad])

    def test_mismatched_units_raise(self):
        s1 = _make_rv_samples([10.0, 20.0], 5.0)
        s2 = _make_rv_samples([30.0, 40.0], 6.0)
        # Replace s2.period with a Q in hours.
        bad_nonlinear = dict(s2.nonlinear)
        bad_nonlinear["period"] = Q(s2.nonlinear["period"].value, "hr")
        bad = Samples(
            nonlinear=bad_nonlinear,
            linear=s2.linear,
            model_type=s2.model_type,
            metadata=s2.metadata,
            linear_extension_names=s2.linear_extension_names,
        )
        with pytest.raises(ValueError, match="unit"):
            pad_and_stack_samples([s1, bad])

    def test_mismatched_extension_names_raise(self):
        s1 = _make_rv_samples([10.0], 5.0, linear_extension_names=("offset_a",))
        s2 = _make_rv_samples([20.0], 6.0, linear_extension_names=("offset_b",))
        with pytest.raises(ValueError, match="linear_extension_names"):
            pad_and_stack_samples([s1, s2])

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            pad_and_stack_samples([])

    def test_pytree_jittable(self):
        s1 = _make_rv_samples([10.0, 20.0], 5.0)
        s2 = _make_rv_samples([30.0, 40.0, 50.0], 6.0)
        stacked, mask = pad_and_stack_samples([s1, s2])

        @jax.jit
        def masked_period_sum(samples: Samples, m: jax.Array) -> jax.Array:
            return jnp.where(m, samples["period"].value, 0.0).sum()

        out = float(masked_period_sum(stacked, mask))
        expected = 10.0 + 20.0 + 30.0 + 40.0 + 50.0
        assert jnp.allclose(out, expected)
