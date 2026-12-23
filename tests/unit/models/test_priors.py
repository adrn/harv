"""Unit tests for rejection sampling priors."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from unxt import Q
from unxt.quantity import ustrip

import harv.models as hm
from harv.distributions import QD, JointPrior, joint
from harv.models._helpers import (
    _evaluate_nonlinear_log_prior,
    _nonlinear_groups,
    pinned_linear_names,
)
from harv.models.parameterizations.base import AbstractParameterization
from harv.models.parameterizations.gaia import ThieleInnesGaiaAstrometry
from harv.models.priors import (
    HarvPrior,
    ParallaxDependentProperMotionPrior,
    PeriodDependentSemiMajorAxisPrior,
    default_sb2_prior,
)
from harv.models.priors.callables import PeriodDependentKPrior
from harv.stats import HalfNormalDisk, PeriodicUniform, UnitDisk
from harv.stats.eccentricity import HALF_NORMAL_ECC

# Common default_rv kwargs used throughout tests
_DEFAULT_RV_KWARGS = {
    "period_min": Q(50.0, "day"),
    "period_max": Q(200.0, "day"),
    "sigma_K0": Q(30.0, "km/s"),
    "sigma_v0": Q(30.0, "km/s"),
}

# Common default_gaia_astrometry kwargs used throughout tests
_DEFAULT_ASTRO_KWARGS = {
    "period_min": Q(50.0, "day"),
    "period_max": Q(200.0, "day"),
    "sigma_a0": Q(1e3, "AU"),
    "sigma_parallax": Q(100.0, "mas"),
    "sigma_pos": Q(1e3, "mas"),
    "sigma_vtan": Q(200.0, "km/s"),
}


class TestHarvPriorAstrometry:
    """Tests for astrometry-only priors."""

    def test_default_gaia_astrometry_creation(self):
        """Test creating default Gaia astrometry prior."""
        prior = hm.StandardGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS)
        assert "cos_i" in prior.nonlinear_priors
        assert "lon_asc_node" in prior.nonlinear_priors
        assert "arg_peri" in prior.nonlinear_priors

    def test_astrometry_prior_sampling(self):
        """Test sampling from astrometry prior."""
        prior = hm.StandardGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS)
        key = jr.key(42)

        samples = prior.sample_nonlinear(key=key, n_samples=100)

        assert set(samples.keys()) == {
            "period",
            "eccentricity",
            "phase_peri",
            "cos_i",
            "arg_peri",
            "lon_asc_node",
        }
        assert samples["period"].shape == (100,)
        assert samples["eccentricity"].shape == (100,)

        # Check ranges
        assert (samples["eccentricity"] >= 0).all()
        assert (samples["eccentricity"] < 1).all()
        assert (samples["phase_peri"] >= 0).all()
        assert (samples["phase_peri"] <= 1).all()
        assert (samples["cos_i"] >= -1).all()
        assert (samples["cos_i"] <= 1).all()

    def test_custom_period_bounds(self):
        """Test custom period bounds."""
        prior = hm.StandardGaiaAstrometry().default_prior(
            period_min=Q(1.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_a0=Q(1e3, "AU"),
            sigma_parallax=Q(100.0, "mas"),
            sigma_pos=Q(1e3, "mas"),
            sigma_vtan=Q(200.0, "km/s"),
        )
        key = jr.key(123)

        samples = prior.sample_nonlinear(key=key, n_samples=1000)

        assert (samples["period"] >= 1.0).all()
        assert (samples["period"] <= 1000.0).all()

    def test_linear_prior_structure(self):
        """Test linear prior is a dict with correct keys and types."""
        prior = hm.StandardGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS)

        assert isinstance(prior.linear_priors, dict)
        assert set(prior.linear_priors.keys()) == {
            "ra0",
            "dec0",
            "pmra",
            "pmdec",
            "parallax",
            "semi_major_axis",
        }
        # parallax should be HalfNormal (explicit)
        assert isinstance(prior.linear_priors["parallax"], QD)
        # semi_major_axis should be PeriodDependentSemiMajorAxisPrior (callable)
        assert isinstance(
            prior.linear_priors["semi_major_axis"],
            PeriodDependentSemiMajorAxisPrior,
        )
        # ra0/dec0 should be QuantityDistribution wrapping Normal
        for key in ("ra0", "dec0"):
            assert isinstance(prior.linear_priors[key], QD)
            assert isinstance(prior.linear_priors[key].distribution, dist.Normal)
        # pmra/pmdec should be ParallaxDependentProperMotionPrior (callable)
        for key in ("pmra", "pmdec"):
            assert isinstance(
                prior.linear_priors[key],
                ParallaxDependentProperMotionPrior,
            )


class TestHarvPriorRV:
    """Tests for RV-only priors."""

    def test_default_rv_creation(self):
        """Test creating default RV prior."""
        prior = hm.StandardRV().default_prior(**_DEFAULT_RV_KWARGS)

        assert "arg_peri" in prior.nonlinear_priors
        assert "cos_i" not in prior.nonlinear_priors
        assert "lon_asc_node" not in prior.nonlinear_priors

    def test_rv_with_extension_priors(self):
        """Test RV prior with multi-instrument offset extension priors."""
        prior = hm.StandardRV().default_prior(
            **_DEFAULT_RV_KWARGS,
            espresso=QD(dist.Normal(0, 5.0), "km/s"),
            harps=QD(dist.Normal(0, 10.0), "km/s"),
        )

        # Extension priors are stored in extension_priors, not linear_priors
        assert "espresso" in prior.extension_priors
        assert "harps" in prior.extension_priors
        # They are not in linear_priors (routing happens at run-time)
        assert "espresso" not in prior.linear_priors
        assert "harps" not in prior.linear_priors

    def test_rv_prior_sampling(self):
        """Test sampling from RV prior."""
        prior = hm.StandardRV().default_prior(**_DEFAULT_RV_KWARGS)
        key = jr.key(42)

        samples = prior.sample_nonlinear(key=key, n_samples=100)

        assert set(samples.keys()) == {
            "period",
            "eccentricity",
            "phase_peri",
            "arg_peri",
        }
        assert samples["arg_peri"].shape == (100,)


class TestDefaultEccentricityPrior:
    """Every default prior puts the half-normal on eccentricity (spec §StandardRV)."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda: hm.StandardRV().default_prior(**_DEFAULT_RV_KWARGS),
            lambda: default_sb2_prior(**_DEFAULT_RV_KWARGS),
            lambda: hm.StandardGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS),
            lambda: ThieleInnesGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS),
        ],
        ids=[
            "StandardRV",
            "sb2",
            "StandardGaiaAstrometry",
            "ThieleInnesGaiaAstrometry",
        ],
    )
    def test_eccentricity_is_half_normal(self, make):
        assert make().nonlinear_priors["eccentricity"] is HALF_NORMAL_ECC

    def test_sqrt_ecc_rv_is_half_normal_disk(self):
        prior = hm.SqrtEccRV().default_prior(**_DEFAULT_RV_KWARGS)
        for name in ("sqrte_cosw", "sqrte_sinw"):
            assert isinstance(prior.nonlinear_priors[name].distribution, HalfNormalDisk)


class TestDefaultPeriodicPriors:
    """Every default angle and phase prior is PeriodicUniform (§PeriodicUniform)."""

    @pytest.mark.parametrize(
        ("make", "angles", "phases"),
        [
            (
                lambda: hm.StandardRV().default_prior(**_DEFAULT_RV_KWARGS),
                ("arg_peri",),
                ("phase_peri",),
            ),
            (
                lambda: hm.SqrtEccRV().default_prior(**_DEFAULT_RV_KWARGS),
                ("mean_longitude",),
                (),
            ),
            (
                lambda: default_sb2_prior(**_DEFAULT_RV_KWARGS),
                ("arg_peri",),
                ("phase_peri",),
            ),
            (
                lambda: hm.StandardGaiaAstrometry().default_prior(
                    **_DEFAULT_ASTRO_KWARGS
                ),
                ("arg_peri", "lon_asc_node"),
                ("phase_peri",),
            ),
            (
                lambda: ThieleInnesGaiaAstrometry().default_prior(
                    **_DEFAULT_ASTRO_KWARGS
                ),
                (),
                ("phase_peri",),
            ),
        ],
        ids=[
            "StandardRV",
            "SqrtEccRV",
            "sb2",
            "StandardGaiaAstrometry",
            "ThieleInnesGaiaAstrometry",
        ],
    )
    def test_angles_and_phases_are_periodic(self, make, angles, phases):
        prior = make()
        for name in angles:
            d = prior.nonlinear_priors[name]
            assert isinstance(d, QD)
            assert str(d.unit) == "rad"
            assert isinstance(d.distribution, PeriodicUniform)
            assert (d.distribution.low, d.distribution.high) == (0.0, 2 * np.pi)
        for name in phases:
            d = prior.nonlinear_priors[name]
            assert isinstance(d, PeriodicUniform)
            assert (d.low, d.high) == (0.0, 1.0)
        # The prior keeps its periodic supports through a filter_jit round trip.
        assert eqx.tree_equal(eqx.filter_jit(lambda p: p)(prior), prior)


class TestParameterOverrides:
    """Tests for overriding nonlinear and linear priors via **kwargs."""

    def test_rv_override_nonlinear(self):
        """Nonlinear prior can be overridden via kwargs."""
        custom_ecc = dist.Uniform(0.0, 0.5)
        prior = hm.StandardRV().default_prior(
            **_DEFAULT_RV_KWARGS, eccentricity=custom_ecc
        )
        assert prior.nonlinear_priors["eccentricity"] is custom_ecc

    def test_rv_override_linear(self):
        """Linear prior can be overridden via kwargs (omit conflicting sigma_K0)."""
        custom_K = QD(dist.Normal(0.0, 50.0), "km/s")
        kwargs = {k: v for k, v in _DEFAULT_RV_KWARGS.items() if k != "sigma_K0"}
        prior = hm.StandardRV().default_prior(**kwargs, rv_semiamp=custom_K)
        assert prior.linear_priors["rv_semiamp"] is custom_K

    def test_rv_override_both(self):
        """Nonlinear and linear overrides can be combined."""
        custom_ecc = dist.Uniform(0.0, 0.3)
        custom_v0 = QD(dist.Normal(0.0, 5.0), "km/s")
        # Omit sigma_v0 since v_sys is being overridden directly.
        kwargs = {k: v for k, v in _DEFAULT_RV_KWARGS.items() if k != "sigma_v0"}
        prior = hm.StandardRV().default_prior(
            **kwargs, eccentricity=custom_ecc, v_sys=custom_v0
        )
        assert prior.nonlinear_priors["eccentricity"] is custom_ecc
        assert prior.linear_priors["v_sys"] is custom_v0

    def test_rv_unknown_kwarg_becomes_extension_prior(self):
        """Unknown kwarg is accepted and stored in extension_priors."""
        bogus_dist = dist.Normal(0, 1)
        prior = hm.StandardRV().default_prior(**_DEFAULT_RV_KWARGS, bogus=bogus_dist)
        assert "bogus" in prior.extension_priors
        assert prior.extension_priors["bogus"] is bogus_dist

    def test_astro_override_nonlinear(self):
        """Nonlinear prior can be overridden in astrometry constructor."""
        custom_cos_i = dist.Uniform(0.0, 1.0)
        prior = hm.StandardGaiaAstrometry().default_prior(
            **_DEFAULT_ASTRO_KWARGS, cos_i=custom_cos_i
        )
        assert prior.nonlinear_priors["cos_i"] is custom_cos_i

    def test_astro_override_linear(self):
        """Linear prior can be overridden in astrometry constructor."""
        # HalfNormal is non-Gaussian → explicitly sampled → dependent callables work
        custom_parallax = QD(dist.HalfNormal(0.5), "mas")
        kwargs = {
            k: v for k, v in _DEFAULT_ASTRO_KWARGS.items() if k != "sigma_parallax"
        }
        prior = hm.StandardGaiaAstrometry().default_prior(
            **kwargs, parallax=custom_parallax
        )
        assert prior.linear_priors["parallax"] is custom_parallax

    def test_astro_unknown_kwarg_becomes_extension_prior(self):
        """Unknown kwarg is accepted and stored in extension_priors."""
        fake_dist = dist.Normal(0, 1)
        prior = hm.StandardGaiaAstrometry().default_prior(
            **_DEFAULT_ASTRO_KWARGS, fake=fake_dist
        )
        assert "fake" in prior.extension_priors
        assert prior.extension_priors["fake"] is fake_dist

    def test_astro_override_parallax_omits_sigma_parallax(self):
        """Passing parallax= directly lets sigma_parallax be omitted."""
        custom_parallax = QD(dist.Normal(5.0, 0.5), "mas")
        kwargs = {
            k: v for k, v in _DEFAULT_ASTRO_KWARGS.items() if k != "sigma_parallax"
        }
        prior = hm.StandardGaiaAstrometry().default_prior(
            **kwargs, parallax=custom_parallax
        )
        assert prior.linear_priors["parallax"] is custom_parallax

    def test_astro_override_pos_omits_sigma_pos(self):
        """Passing ra0= and dec0= directly lets sigma_pos be omitted."""
        custom_ra0 = QD(dist.Normal(0.0, 10.0), "mas")
        custom_dec0 = QD(dist.Normal(0.0, 10.0), "mas")
        kwargs = {k: v for k, v in _DEFAULT_ASTRO_KWARGS.items() if k != "sigma_pos"}
        prior = hm.StandardGaiaAstrometry().default_prior(
            **kwargs, ra0=custom_ra0, dec0=custom_dec0
        )
        assert prior.linear_priors["ra0"] is custom_ra0
        assert prior.linear_priors["dec0"] is custom_dec0

    def test_astro_override_semi_major_axis_omits_sigma_a0(self):
        """Passing semi_major_axis= directly lets sigma_a0 be omitted."""
        custom_sma = QD(dist.HalfNormal(5.0), "mas")
        kwargs = {k: v for k, v in _DEFAULT_ASTRO_KWARGS.items() if k != "sigma_a0"}
        prior = hm.StandardGaiaAstrometry().default_prior(
            **kwargs, semi_major_axis=custom_sma
        )
        assert prior.linear_priors["semi_major_axis"] is custom_sma

    def test_astro_override_pmra_pmdec_omits_sigma_vtan(self):
        """Passing pmra= and pmdec= directly lets sigma_vtan be omitted."""
        custom_pmra = QD(dist.Normal(0.0, 10.0), "mas/yr")
        custom_pmdec = QD(dist.Normal(0.0, 10.0), "mas/yr")
        kwargs = {k: v for k, v in _DEFAULT_ASTRO_KWARGS.items() if k != "sigma_vtan"}
        prior = hm.StandardGaiaAstrometry().default_prior(
            **kwargs, pmra=custom_pmra, pmdec=custom_pmdec
        )
        assert prior.linear_priors["pmra"] is custom_pmra
        assert prior.linear_priors["pmdec"] is custom_pmdec

    def test_astro_conflict_raises_parallax(self):
        """Providing both parallax= and sigma_parallax= raises TypeError."""

        custom_parallax = QD(dist.Normal(5.0, 0.5), "mas")
        with pytest.raises(TypeError, match="Cannot specify both"):
            hm.StandardGaiaAstrometry().default_prior(
                **_DEFAULT_ASTRO_KWARGS, parallax=custom_parallax
            )

    def test_astro_conflict_raises_sigma_a0(self):
        """Providing both semi_major_axis= and sigma_a0= raises TypeError."""

        custom_sma = QD(dist.HalfNormal(5.0), "mas")
        with pytest.raises(TypeError, match="Cannot specify both"):
            hm.StandardGaiaAstrometry().default_prior(
                **_DEFAULT_ASTRO_KWARGS, semi_major_axis=custom_sma
            )

    def test_astro_missing_all_raises(self):
        """Omitting sigma_parallax and parallax= raises TypeError."""

        kwargs = {
            k: v for k, v in _DEFAULT_ASTRO_KWARGS.items() if k != "sigma_parallax"
        }
        with pytest.raises(TypeError, match="Must specify either"):
            hm.StandardGaiaAstrometry().default_prior(**kwargs)


class TestPriorValidation:
    """Tests for prior validation."""

    def test_prior_can_be_created_with_any_params(self):
        """Test that priors can be created with any combination of params.

        Validation of required params happens in the sampler, not the prior.
        """
        # Missing orientation params are fine at prior level
        HarvPrior(
            nonlinear_priors={
                "period": dist.LogUniform(1.0, 1000.0),
                "eccentricity": dist.Beta(0.867, 3.03),
                "phase_peri": dist.Uniform(0, 1),
            },
            linear_priors={
                "rv_semiamp": dist.Normal(0.0, 1000.0),
                "v_sys": dist.Normal(0.0, 1000.0),
            },
        )

    def test_prior_with_all_params(self):
        """Test creating a prior with all optional params."""
        HarvPrior(
            nonlinear_priors={
                "period": dist.LogUniform(1.0, 1000.0),
                "eccentricity": dist.Beta(0.867, 3.03),
                "phase_peri": dist.Uniform(0, 1),
                "cos_i": dist.Uniform(-1, 1),
                "arg_peri": dist.Uniform(0, 6.28),
                "lon_asc_node": dist.Uniform(0, 6.28),
            },
            linear_priors={
                "ra0": dist.Normal(0.0, 1000.0),
                "dec0": dist.Normal(0.0, 1000.0),
                "pmra": dist.Normal(0.0, 1000.0),
                "pmdec": dist.Normal(0.0, 1000.0),
                "parallax": dist.Normal(0.0, 1000.0),
                "semi_major_axis": dist.Normal(0.0, 1000.0),
            },
        )


class TestDictLinearPrior:
    """Tests for dict-form linear prior."""

    def test_dict_linear_prior_is_dict(self):
        """Dict with all Normal entries is stored as dict."""
        prior = HarvPrior(
            nonlinear_priors={
                "period": dist.LogUniform(1.0, 1000.0),
                "eccentricity": dist.Beta(0.867, 3.03),
                "phase_peri": dist.Uniform(0, 1),
                "arg_peri": dist.Uniform(0, 6.28),
            },
            linear_priors={
                "rv_semiamp": dist.Normal(0.0, 100.0),
                "v_sys": dist.Normal(0.0, 50.0),
            },
        )
        assert isinstance(prior.linear_priors, dict)
        assert set(prior.linear_priors.keys()) == {"rv_semiamp", "v_sys"}

    def test_dict_with_delta(self):
        """Delta entries are accepted in dict-form linear prior."""
        prior = HarvPrior(
            nonlinear_priors={
                "period": dist.LogUniform(1.0, 1000.0),
                "eccentricity": dist.Beta(0.867, 3.03),
                "phase_peri": dist.Uniform(0, 1),
                "arg_peri": dist.Uniform(0, 6.28),
            },
            linear_priors={
                "rv_semiamp": dist.Delta(10.0),
                "v_sys": dist.Normal(0.0, 50.0),
            },
        )
        assert isinstance(prior.linear_priors, dict)

    def test_dict_with_mixed_types(self):
        """All three categories (Gaussian, Delta, explicit) in one dict."""
        prior = HarvPrior(
            nonlinear_priors={
                "period": dist.LogUniform(1.0, 1000.0),
                "eccentricity": dist.Beta(0.867, 3.03),
                "phase_peri": dist.Uniform(0, 1),
                "cos_i": dist.Uniform(-1, 1),
                "arg_peri": dist.Uniform(0, 6.28),
                "lon_asc_node": dist.Uniform(0, 6.28),
            },
            linear_priors={
                "ra0": dist.Normal(0.0, 1000.0),
                "dec0": dist.Normal(0.0, 1000.0),
                "pmra": dist.Normal(0.0, 100.0),
                "pmdec": dist.Normal(0.0, 100.0),
                "parallax": dist.Delta(5.0),
                "semi_major_axis": dist.HalfNormal(10.0),
            },
        )
        assert isinstance(prior.linear_priors, dict)
        assert len(prior.linear_priors) == 6

    def test_default_rv_has_dict_linear_prior(self):
        """default_rv returns a prior with dict-form linear_priors."""
        prior = hm.StandardRV().default_prior(**_DEFAULT_RV_KWARGS)
        assert isinstance(prior.linear_priors, dict)

    def test_dict_with_quantity_distribution(self):
        """QuantityDistribution entries in dict are accepted."""
        prior = HarvPrior(
            nonlinear_priors={
                "period": dist.LogUniform(1.0, 1000.0),
                "eccentricity": dist.Beta(0.867, 3.03),
                "phase_peri": dist.Uniform(0, 1),
                "arg_peri": dist.Uniform(0, 6.28),
            },
            linear_priors={
                "rv_semiamp": QD(dist.HalfNormal(100.0), "km/s"),
                "v_sys": QD(dist.Normal(0.0, 50.0), "km/s"),
            },
        )
        assert isinstance(prior.linear_priors, dict)
        assert set(prior.linear_priors.keys()) == {"rv_semiamp", "v_sys"}


class TestPriorProperties:
    """Tests for prior property methods."""

    def test_parameter_counting_rv_with_extension_priors(self):
        """Test that RV with extension priors still has 4 nonlinear parameters."""
        rv_prior_offsets = hm.StandardRV().default_prior(
            **_DEFAULT_RV_KWARGS,
            inst2=QD(dist.Normal(0, 5), "km/s"),
        )
        assert "inst2" in rv_prior_offsets.extension_priors
        # inst2 is NOT in linear_priors until routing happens at run-time
        assert "inst2" not in rv_prior_offsets.linear_priors

    def test_reproducible_sampling(self):
        """Test that sampling is reproducible with same seed."""
        prior = hm.StandardRV().default_prior(**_DEFAULT_RV_KWARGS)

        samples1 = prior.sample_nonlinear(key=jr.key(42), n_samples=100)
        samples2 = prior.sample_nonlinear(key=jr.key(42), n_samples=100)

        # Should be identical
        assert (samples1["period"] == samples2["period"]).all()
        assert (samples1["eccentricity"] == samples2["eccentricity"]).all()


class TestParameterizationDefaultPriors:
    """Tests for ``parameterization.default_prior(...)`` on each parameterization.

    Each concrete parameterization owns its default-prior construction; these
    tests cover the parameter sets and override behavior of all four supported
    parameterizations.
    """

    def test_standard_rv_keys(self):
        prior = hm.StandardRV().default_prior(**_DEFAULT_RV_KWARGS)
        assert sorted(prior.nonlinear_priors.keys()) == [
            "arg_peri",
            "eccentricity",
            "period",
            "phase_peri",
        ]
        assert sorted(prior.linear_priors.keys()) == ["rv_semiamp", "v_sys"]

    def test_sqrt_ecc_rv_keys(self):
        prior = hm.SqrtEccRV().default_prior(**_DEFAULT_RV_KWARGS)
        assert sorted(prior.nonlinear_priors.keys()) == [
            "mean_longitude",
            "period",
            "sqrte_cosw",
            "sqrte_sinw",
        ]
        assert sorted(prior.linear_priors.keys()) == ["rv_semiamp", "v_sys"]

    def test_sqrt_ecc_sampling_ranges(self):
        prior = hm.SqrtEccRV().default_prior(**_DEFAULT_RV_KWARGS)
        samples = prior.sample_nonlinear(key=jr.key(0), n_samples=200)
        for key in ("sqrte_cosw", "sqrte_sinw"):
            assert samples[key].shape == (200,)
            assert (samples[key] >= -1.0).all()
            assert (samples[key] <= 1.0).all()

    def test_sqrt_ecc_override_together(self):
        custom = dist.Uniform(-0.5, 0.5)
        prior = hm.SqrtEccRV().default_prior(
            **_DEFAULT_RV_KWARGS, sqrte_cosw=custom, sqrte_sinw=custom
        )
        assert prior.nonlinear_priors["sqrte_cosw"] is custom
        assert prior.nonlinear_priors["sqrte_sinw"] is custom

    def test_sqrte_cosw_override_alone_raises(self):
        with pytest.raises(ValueError, match="override all of"):
            hm.SqrtEccRV().default_prior(
                **_DEFAULT_RV_KWARGS, sqrte_cosw=dist.Uniform(-0.5, 0.5)
            )

    def test_standard_gaia_keys(self):
        prior = hm.StandardGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS)
        assert sorted(prior.nonlinear_priors.keys()) == [
            "arg_peri",
            "cos_i",
            "eccentricity",
            "lon_asc_node",
            "period",
            "phase_peri",
        ]
        assert sorted(prior.linear_priors.keys()) == [
            "dec0",
            "parallax",
            "pmdec",
            "pmra",
            "ra0",
            "semi_major_axis",
        ]

    def test_thiele_innes_keys(self):
        prior = ThieleInnesGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS)
        assert sorted(prior.nonlinear_priors.keys()) == [
            "eccentricity",
            "period",
            "phase_peri",
        ]
        assert sorted(prior.linear_priors.keys()) == [
            "dec0",
            "parallax",
            "pmdec",
            "pmra",
            "ra0",
            "ti_A",
            "ti_B",
            "ti_F",
            "ti_G",
        ]

    def test_thiele_innes_ti_priors_use_period_dependent_scale(self):
        """Each TI constant should default to PeriodDependentSemiMajorAxisPrior."""
        prior = ThieleInnesGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS)
        for name in ("ti_A", "ti_B", "ti_F", "ti_G"):
            assert isinstance(
                prior.linear_priors[name], PeriodDependentSemiMajorAxisPrior
            )

    def test_thiele_innes_ti_override(self):
        custom = QD(dist.Normal(0.0, 1.0), "mas")
        ti = {f"ti_{c}": custom for c in "ABFG"}
        prior = ThieleInnesGaiaAstrometry().default_prior(**_DEFAULT_ASTRO_KWARGS, **ti)
        assert all(prior.linear_priors[n] is custom for n in ti)
        # The exact prior's reference is isotropic: all four or none.
        with pytest.raises(TypeError, match="together"):
            ThieleInnesGaiaAstrometry().default_prior(
                **_DEFAULT_ASTRO_KWARGS, ti_A=custom
            )
        prior = ThieleInnesGaiaAstrometry(orientation_prior="gaussian").default_prior(
            **_DEFAULT_ASTRO_KWARGS, ti_A=custom
        )
        assert prior.linear_priors["ti_A"] is custom

    @pytest.mark.parametrize(
        ("orientation", "factor"), [("exact", 2**0.5), ("gaussian", 1.0)]
    )
    def test_thiele_innes_reference_scale(self, orientation, factor):
        """The exact prior's reference is sqrt(2) sigma_a on each constant."""
        prior = ThieleInnesGaiaAstrometry(orientation_prior=orientation).default_prior(
            **_DEFAULT_ASTRO_KWARGS
        )
        sigma = prior.linear_priors["ti_A"].sigma_a0
        assert float(sigma / _DEFAULT_ASTRO_KWARGS["sigma_a0"]) == pytest.approx(factor)

    def test_abstract_default_prior_raises(self):
        """The base-class stub raises NotImplementedError."""

        class Bogus(AbstractParameterization):
            def params(self):
                return ()

        with pytest.raises(NotImplementedError, match="default_prior"):
            Bogus().default_prior()


class TestDefaultSB2Prior:
    """Tests for the module-level ``default_sb2_prior`` factory."""

    def test_creation_and_keys(self):

        prior = default_sb2_prior(**_DEFAULT_RV_KWARGS)
        assert sorted(prior.nonlinear_priors.keys()) == [
            "arg_peri",
            "eccentricity",
            "period",
            "phase_peri",
        ]
        assert sorted(prior.linear_priors.keys()) == [
            "primary.rv_semiamp",
            "secondary.rv_semiamp",
            "v_sys",
        ]

    def test_custom_component_names(self):

        prior = default_sb2_prior(**_DEFAULT_RV_KWARGS, component_names=("A", "B"))
        assert sorted(prior.linear_priors.keys()) == [
            "A.rv_semiamp",
            "B.rv_semiamp",
            "v_sys",
        ]


class TestPeriodDependentKPrior:
    """Direct tests of the ``LinearPriorCallable`` dict contract for sigma_K."""

    prior = PeriodDependentKPrior(sigma_K0=Q(30.0, "km/s"), period_ref=Q(100.0, "day"))

    @pytest.mark.parametrize(
        ("period_day", "ecc"), [(100.0, 0.0), (400.0, 0.3), (25.0, 0.6)]
    )
    def test_scale_matches_closed_form(self, period_day, ecc):
        """sigma_K(P, e) = sigma_K0 * (P/period_ref)**(-1/3) * (1 - e**2)**(-1/2)."""
        qd = self.prior({"period": Q(period_day, "day"), "eccentricity": ecc})

        expected = (
            30.0 * (period_day / 100.0) ** (-1.0 / 3.0) * (1.0 - ecc**2) ** (-0.5)
        )
        assert qd.unit == "km / s"
        assert np.isclose(float(qd.distribution.scale), expected)
        assert float(qd.distribution.loc) == 0.0

    def test_period_unit_agnostic(self):
        """The same physical period gives the same scale in any time unit."""
        qd_yr = self.prior({"period": Q(2.0, "yr"), "eccentricity": 0.2})
        qd_day = self.prior(
            {"period": Q(ustrip("day", Q(2.0, "yr")), "day"), "eccentricity": 0.2}
        )
        assert np.isclose(
            float(qd_yr.distribution.scale), float(qd_day.distribution.scale)
        )

    def test_jit_and_vmap(self):
        """The dict input stays traceable under jit and vmap over parameters."""

        def scale_of(period_day, ecc):
            qd = self.prior({"period": Q(period_day, "day"), "eccentricity": ecc})
            return qd.distribution.scale

        periods = jnp.array([100.0, 400.0, 25.0])
        eccs = jnp.array([0.0, 0.3, 0.6])

        jitted = jax.jit(scale_of)(periods[0], eccs[0])
        assert np.isclose(float(jitted), float(scale_of(periods[0], eccs[0])))

        batched = jax.vmap(scale_of)(periods, eccs)
        expected = [float(scale_of(p, e)) for p, e in zip(periods, eccs, strict=True)]
        assert np.allclose(np.asarray(batched), expected)


class TestPeriodDependentSemiMajorAxisPrior:
    """Direct tests of the ``LinearPriorCallable`` dict contract for sigma_a."""

    prior = PeriodDependentSemiMajorAxisPrior(
        sigma_a0=Q(5.0, "AU"), period_ref=Q(100.0, "day")
    )
    fixed = PeriodDependentSemiMajorAxisPrior(
        sigma_a0=Q(5.0, "AU"), period_ref=Q(100.0, "day"), scale_parallax=Q(10.0, "mas")
    )

    def test_scale_matches_closed_form(self):
        """sigma_a(P, plx) = sigma_a0 * (P/period_ref)**(2/3) * plx (parallax unit)."""
        qd = self.prior(
            {
                "period": Q(400.0, "day"),
                "eccentricity": 0.1,
                "parallax": Q(10.0, "mas"),
            }
        )

        # 1 AU at 1 mas parallax subtends 1 mas, so the product is already angular.
        expected = 5.0 * 4.0 ** (2.0 / 3.0) * 10.0
        assert qd.unit == "mas"
        assert np.isclose(float(qd.distribution.scale), expected)
        assert float(qd.distribution.loc) == 0.0

    def test_no_eccentricity_dependence(self):
        """Unlike the RV amplitude, sigma_a does not depend on eccentricity."""
        base = {"period": Q(400.0, "day"), "parallax": Q(10.0, "mas")}
        scales = [
            float(self.prior({**base, "eccentricity": e}).distribution.scale)
            for e in (0.0, 0.5, 0.9)
        ]
        assert np.allclose(scales, scales[0])

    def test_missing_parallax_raises(self):
        """A marginalized parallax is absent from the dict -> actionable KeyError."""
        with pytest.raises(KeyError, match=r"requires 'parallax'.*scale_parallax"):
            self.prior({"period": Q(400.0, "day"), "eccentricity": 0.1})

    def test_scale_parallax_sets_the_width(self):
        """A fixed parallax replaces the sampled one and is dropped from requires."""
        base = {"period": Q(400.0, "day"), "eccentricity": 0.1}
        sampled = self.prior({**base, "parallax": Q(10.0, "mas")})
        assert self.prior.requires == ("period", "eccentricity", "parallax")
        assert self.fixed.requires == ("period", "eccentricity")
        # No parallax in the dict, and a sampled one is ignored.
        for params in (base, {**base, "parallax": Q(99.0, "mas")}):
            qd = self.fixed(params)
            assert qd.unit == "mas"
            assert np.isclose(
                float(qd.distribution.scale), float(sampled.distribution.scale)
            )

    def test_scale_parallax_jit_vmap_and_pytree(self):
        # `requires` reads pytree structure, so it survives flatten/unflatten.
        assert jax.tree.map(lambda x: x, self.fixed).requires == (
            "period",
            "eccentricity",
        )

        def scale_of(prior, period_day):
            qd = prior({"period": Q(period_day, "day"), "eccentricity": 0.0})
            return qd.distribution.scale

        periods = jnp.array([100.0, 400.0, 25.0])
        expected = 5.0 * (np.asarray(periods) / 100.0) ** (2.0 / 3.0) * 10.0
        batched = jax.jit(jax.vmap(scale_of, in_axes=(None, 0)))(self.fixed, periods)
        assert np.allclose(np.asarray(batched), expected)


class TestParallaxDependentProperMotionPrior:
    """Direct tests of the ``LinearPriorCallable`` dict contract for sigma_mu."""

    prior = ParallaxDependentProperMotionPrior(sigma_v0=Q(50.0, "km/s"))

    def test_scale_matches_closed_form(self):
        """sigma_mu(plx) = sigma_v0 [AU/yr] * plx, in parallax_unit / yr."""
        qd = self.prior({"parallax": Q(10.0, "mas")})

        # 1 AU/yr == 4.74047 km/s, so 50 km/s is 50 / 4.74047 AU/yr.
        expected = (50.0 / 4.740470446) * 10.0
        assert qd.unit == "mas/yr"
        assert np.isclose(float(qd.distribution.scale), expected, rtol=1e-5)
        assert float(qd.distribution.loc) == 0.0

    def test_scales_linearly_with_parallax(self):
        """Twice the parallax (half the distance) -> twice the proper-motion scale."""
        near = float(self.prior({"parallax": Q(20.0, "mas")}).distribution.scale)
        far = float(self.prior({"parallax": Q(10.0, "mas")}).distribution.scale)
        assert np.isclose(near, 2.0 * far)

    def test_missing_parallax_raises(self):
        with pytest.raises(KeyError, match="requires 'parallax'"):
            self.prior({"period": Q(400.0, "day")})

    def test_scale_parallax_sets_the_width(self):
        fixed = ParallaxDependentProperMotionPrior(
            sigma_v0=Q(50.0, "km/s"), scale_parallax=Q(10.0, "mas")
        )
        assert self.prior.requires == ("parallax",)
        assert fixed.requires == ()
        expected = float(self.prior({"parallax": Q(10.0, "mas")}).distribution.scale)
        for params in ({}, {"parallax": Q(99.0, "mas")}):
            qd = fixed(params)
            assert qd.unit == "mas/yr"
            assert np.isclose(float(qd.distribution.scale), expected)
        assert np.isclose(
            float(jax.jit(lambda p: p({}).distribution.scale)(fixed)), expected
        )


@pytest.mark.parametrize(
    "build",
    [
        lambda plx: ParallaxDependentProperMotionPrior(
            sigma_v0=Q(50.0, "km/s"), scale_parallax=plx
        ),
        lambda plx: PeriodDependentSemiMajorAxisPrior(
            sigma_a0=Q(1.0, "AU"), period_ref=Q(1.0, "yr"), scale_parallax=plx
        ),
    ],
    ids=["proper-motion", "semi-major-axis"],
)
class TestScaleParallaxValidation:
    """Catalog parallaxes can be <= 0 or NaN; that must fail loudly, not as -inf."""

    PARAMS: ClassVar[dict] = {"period": Q(1.0, "yr"), "eccentricity": 0.0}

    @pytest.mark.parametrize("plx", [-5.0, 0.0, float("nan")])
    def test_bad_value_raises_eagerly_and_under_jit(self, build, plx):
        def width(v):
            return build(Q(v, "mas"))(self.PARAMS).distribution.scale

        for fn in (width, jax.jit(width)):
            with pytest.raises(Exception, match="scale_parallax must be positive"):
                fn(plx)

    def test_non_angle_raises(self, build):
        with pytest.raises(TypeError, match="scale_parallax must be an angle"):
            build(Q(5.0, "AU"))


_GAIA_PARAMETERIZATIONS = [
    hm.StandardGaiaAstrometry(),
    ThieleInnesGaiaAstrometry(orientation_prior="gaussian"),
]


@pytest.mark.parametrize(
    "parameterization", _GAIA_PARAMETERIZATIONS, ids=["standard", "thiele-innes"]
)
class TestScaleParallaxDefaultPrior:
    """``default_prior(scale_parallax=...)`` lets ``parallax`` marginalize."""

    def test_parallax_marginalized_with_scale_parallax(self, parameterization):
        prior = parameterization.default_prior(
            **_DEFAULT_ASTRO_KWARGS, scale_parallax=Q(2.16, "mas")
        )
        model = hm.AlongScanAstrometryModel(parameterization=parameterization)
        assert pinned_linear_names(prior.linear_priors) == frozenset()
        assert "parallax" in model.marginalized_params(prior.linear_priors)
        assert "parallax" not in model.explicit_params(prior.linear_priors)
        # The parallax keeps its own broad prior; only the widths are fixed.
        plx = prior.linear_priors["parallax"].distribution
        assert isinstance(plx, dist.HalfNormal)
        assert float(plx.scale) == 100.0

    def test_default_still_pins_parallax(self, parameterization):
        prior = parameterization.default_prior(**_DEFAULT_ASTRO_KWARGS)
        model = hm.AlongScanAstrometryModel(parameterization=parameterization)
        assert pinned_linear_names(prior.linear_priors) == frozenset({"parallax"})
        assert "parallax" in model.explicit_params(prior.linear_priors)


class TestJointPrior:
    """``joint(...)`` entries: one distribution shared by several names."""

    @staticmethod
    def _prior() -> HarvPrior:
        return HarvPrior(
            nonlinear_priors={
                "period": QD(dist.LogUniform(2.0, 1000.0), "day"),
                **joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk()),
            },
            linear_priors={},
        )

    def test_default_prior_joint_override(self):
        # The documented override path: replace the pair through ``**joint``.
        mvn = dist.MultivariateNormal(jnp.zeros(2), 0.01 * jnp.eye(2))
        prior = hm.SqrtEccRV().default_prior(
            period_min=Q(2.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(50.0, "km/s"),
            **joint(("sqrte_cosw", "sqrte_sinw"), mvn),
        )
        assert prior.nonlinear_priors["sqrte_cosw"].distribution is mvn

    def test_ln_prior_shape_with_only_the_joint(self):
        prior = HarvPrior(
            nonlinear_priors=joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk()),
            linear_priors={},
        )
        s = prior.sample_nonlinear(7, key=jr.key(0))
        assert _evaluate_nonlinear_log_prior(prior.nonlinear_priors, s).shape == (7,)

    def test_ln_prior_with_numpyro_validation(self):
        prior = self._prior()
        s = prior.sample_nonlinear(5, key=jr.key(0))
        # numpyro >= 0.22 validates by default; enable it explicitly anyway so the
        # test doesn't depend on global state (the context manager restores it).
        with numpyro.validation_enabled(is_validate=True):
            lp = _evaluate_nonlinear_log_prior(prior.nonlinear_priors, s)
        assert lp.shape == (5,)
        assert bool(jnp.all(jnp.isfinite(lp)))

    def test_tree_at_partial_override_raises_downstream(self):
        # eqx.tree_at skips __check_init__; the grouping helper must still catch it.
        prior = hm.SqrtEccRV().default_prior(**_DEFAULT_RV_KWARGS)
        bad = eqx.tree_at(
            lambda p: p.nonlinear_priors["sqrte_cosw"], prior, dist.Uniform(-1, 1)
        )
        with pytest.raises(ValueError, match="exactly one"):
            bad.sample_nonlinear(3, key=jr.key(0))
        with pytest.raises(ValueError, match="exactly one"):
            _nonlinear_groups(bad.nonlinear_priors)

    @pytest.mark.parametrize(
        "other",
        [
            UnitDisk(),  # a different distribution
            QD(HalfNormalDisk(), ("", "deg")),  # same distribution, different units
        ],
    )
    def test_tree_at_conflicting_joint_copy_raises_downstream(self, other):
        prior = hm.SqrtEccRV().default_prior(**_DEFAULT_RV_KWARGS)
        bad = eqx.tree_at(
            lambda p: p.nonlinear_priors["sqrte_sinw"],
            prior,
            joint(("sqrte_cosw", "sqrte_sinw"), other)["sqrte_sinw"],
        )
        with pytest.raises(ValueError, match="different distribution"):
            bad.sample_nonlinear(3, key=jr.key(0))
        with pytest.raises(ValueError, match="different distribution"):
            _nonlinear_groups(bad.nonlinear_priors)

    def test_harvprior_with_joint_rebuilds_under_jit(self):
        d = dist.MultivariateNormal(jnp.zeros(2), 0.01 * jnp.eye(2))
        prior = HarvPrior(nonlinear_priors=joint(("a", "b"), d), linear_priors={})
        rebuilt = eqx.filter_jit(
            lambda p: HarvPrior(
                nonlinear_priors=dict(p.nonlinear_priors), linear_priors={}
            )
        )(prior)
        assert rebuilt.nonlinear_priors["a"].names == ("a", "b")

    def test_partial_joint_raises(self):
        with pytest.raises(ValueError, match="override all of"):
            HarvPrior(
                nonlinear_priors={
                    "sqrte_cosw": JointPrior(("sqrte_cosw", "sqrte_sinw"), UnitDisk())
                },
                linear_priors={},
            )

    @pytest.mark.parametrize(
        "nonlinear",
        [
            # Same names, different distributions (no single one to sample).
            {
                "sqrte_cosw": JointPrior(("sqrte_cosw", "sqrte_sinw"), UnitDisk()),
                "sqrte_sinw": JointPrior(
                    ("sqrte_cosw", "sqrte_sinw"),
                    dist.MultivariateNormal(jnp.zeros(2), jnp.eye(2)),
                ),
            },
            # A joint stored under a key that is not one of its names.
            {"foo": joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk())["sqrte_cosw"]}
            | joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk()),
        ],
    )
    def test_joint_must_be_one_shared_object(self, nonlinear):
        with pytest.raises(ValueError, match="Joint prior over"):
            HarvPrior(nonlinear_priors=nonlinear, linear_priors={})

    def test_joint_for_unknown_names_raises(self):
        # e.g. StandardRV().default_prior(..., **joint(("sqrte_cosw", "sqrte_sinw"), d))
        # the names are not StandardRV's, so the override lands in
        # extension_priors and would be silently dropped. The test-suite beartype
        # hook rejects that at the annotation, so bypass it to reach the check.
        prior = HarvPrior(nonlinear_priors={}, linear_priors={})
        object.__setattr__(
            prior, "extension_priors", joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk())
        )
        with pytest.raises(TypeError, match="not a nonlinear parameter"):
            prior.__check_init__()

    def test_joint_in_linear_priors_raises(self):
        # e.g. StandardRV().default_prior(..., **joint(("rv_semiamp", "v_sys"), ...)).
        # The beartype hook rejects that at the annotation; bypass it to reach the
        # check that production code (without the hook) relies on.
        mvn = QD(dist.MultivariateNormal(jnp.zeros(2), jnp.eye(2)), ("km/s", "km/s"))
        prior = HarvPrior(nonlinear_priors={}, linear_priors={})
        object.__setattr__(prior, "linear_priors", joint(("rv_semiamp", "v_sys"), mvn))
        with pytest.raises(TypeError, match="not a nonlinear parameter"):
            prior.__check_init__()

    def test_rebuild_after_tree_round_trip(self):
        # A tree op gives each name its own (equal) copy; rebuilding must still pass.
        prior = jax.tree.map(lambda x: x, self._prior())
        rebuilt = HarvPrior(
            nonlinear_priors=dict(prior.nonlinear_priors), linear_priors={}
        )
        assert set(rebuilt.nonlinear_priors) == {"period", "sqrte_cosw", "sqrte_sinw"}

    def test_sample_nonlinear_splits_inside_disk(self):
        samples = self._prior().sample_nonlinear(500, key=jr.key(1))
        assert samples["sqrte_cosw"].shape == samples["sqrte_sinw"].shape == (500,)
        assert bool(
            jnp.all(samples["sqrte_cosw"] ** 2 + samples["sqrte_sinw"] ** 2 < 1)
        )

    def test_ln_prior_counts_joint_once(self):
        prior = self._prior()
        model = hm.RVModel(parameterization=hm.SqrtEccRV())
        samples = prior.sample(100, key=jr.key(2), model=model, return_logprobs=True)
        period = ustrip("day", samples["period"])
        expected = dist.LogUniform(2.0, 1000.0).log_prob(period) - jnp.log(jnp.pi)
        np.testing.assert_allclose(samples.ln_prior, expected)

    def test_jit_and_vmap(self):
        # The prior is a jit *argument*, so it must flatten as a pytree (a dict
        # mixing str and tuple keys could not -- the reason for ``joint``).
        prior = self._prior()
        draw = eqx.filter_jit(lambda p, k: p.sample_nonlinear(10, key=k))
        out = jax.vmap(lambda k: draw(prior, k))(jr.split(jr.key(3), 4))
        assert out["sqrte_cosw"].shape == out["sqrte_sinw"].shape == (4, 10)
        assert bool(jnp.all(out["sqrte_cosw"] ** 2 + out["sqrte_sinw"] ** 2 < 1))
