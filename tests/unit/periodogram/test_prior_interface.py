"""Tests for the periodogram's explicit-prior interface.

The periodogram takes a standard ``HarvPrior`` built from a Fourier
parameterization — there are no data-driven defaults and no hidden scale
assumptions. These tests cover prior validation, period-dependent amplitude
priors, and linear-column extensions.
"""

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv.models as hm
import harv.periodogram as hp
from harv.data import SourceData
from harv.distributions import QuantityDistribution as QD
from harv.models.astrometry import GaiaAstrometryModel
from harv.models.priors.callables import (
    PeriodDependentKPrior,
    PeriodDependentSemiMajorAxisPrior,
)
from harv.periodogram.core import _bind_prior_params
from harv.samplers._prior_resolution import effective_linear_prior_from_prior
from harv.simulate import simulate_gaia_epoch_astrometry, simulate_rv_sb1_data

RV_KW = {
    "period_min": Q(1.0, "day"),
    "period_max": Q(5000.0, "day"),
    "sigma_amp": Q(30.0, "km/s"),
    "sigma_v0": Q(50.0, "km/s"),
}
GAIA_KW = {
    "period_min": Q(1.0, "day"),
    "period_max": Q(5000.0, "day"),
    "sigma_amp": Q(20.0, "mas"),
    "sigma_pos": Q(500.0, "mas"),
    "sigma_pm": Q(500.0, "mas/yr"),
    "sigma_parallax": Q(500.0, "mas"),
}


def _rv():
    data, _ = simulate_rv_sb1_data(
        seed=7,
        n_obs=40,
        period=Q(37.0, "day"),
        eccentricity=0.2,
        rv_semiamp=Q(6.0, "km/s"),
        rv_err=Q(0.2, "km/s"),
    )
    return data


def _gaia():
    data, _ = simulate_gaia_epoch_astrometry(
        seed=3,
        n_obs=80,
        period=Q(100.0, "day"),
        eccentricity=0.2,
        semi_major_axis=Q(2.0, "mas"),
        parallax=Q(20.0, "mas"),
        mu_alpha=Q(15.0, "mas/yr"),
        mu_delta=Q(-8.0, "mas/yr"),
        al_error=Q(0.05, "mas"),
    )
    return data


class TestPriorValidation:
    def test_keplerian_prior_rejected(self):
        # A StandardRV prior has extra nonlinear params the Fourier trial
        # model cannot scan.
        data = _rv()
        bad = hm.StandardRV().default_prior(
            period_min=Q(1.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(10.0, "km/s"),
        )
        with pytest.raises(TypeError, match="no nonlinear parameters besides"):
            hp.periodogram(data, prior=bad, period_min=Q(5.0, "day"))

    def test_unknown_linear_name_rejected(self):
        data = _rv()
        prior = hm.FourierRV(n_terms=2).default_prior(**RV_KW)
        prior.linear_priors["bogus"] = QD(dist.Normal(0.0, 1.0), "km/s")
        with pytest.raises(TypeError, match="not parameters of"):
            hp.periodogram(data, prior=prior, period_min=Q(5.0, "day"))

    def test_missing_linear_entry_rejected(self):
        data = _rv()
        prior = hm.FourierRV(n_terms=2).default_prior(**RV_KW)
        del prior.linear_priors["sin_amp_2"]
        with pytest.raises(TypeError, match="missing entries"):
            hp.periodogram(data, prior=prior, period_min=Q(5.0, "day"))

    def test_prior_for_wrong_n_terms_rejected(self):
        # A 1-term prior cannot drive a 2-term model.
        data = _rv()
        prior = hm.FourierRV(n_terms=1).default_prior(**RV_KW)
        with pytest.raises(TypeError, match="missing entries"):
            hp.periodogram(data, prior=prior, period_min=Q(5.0, "day"), n_terms=2)


class TestPeriodDependentAmplitudePrior:
    def test_callable_amplitude_prior_resolves_per_period(self):
        """A LinearPriorCallable amplitude prior is resolved at each trial period.

        It flows through the standard model machinery with no special
        plumbing, and tilts Delta relative to a constant-scale prior.
        """
        data = _rv()
        k_prior = PeriodDependentKPrior(
            sigma_K0=Q(30.0, "km/s"), period_ref=Q(1.0, "yr")
        )
        tilted = hm.FourierRV(n_terms=1).default_prior(
            period_min=Q(1.0, "day"),
            period_max=Q(5000.0, "day"),
            sigma_v0=Q(50.0, "km/s"),
            cos_amp_1=k_prior,
            sin_amp_1=k_prior,
        )
        flat = hm.FourierRV(n_terms=1).default_prior(**RV_KW)
        f = hp.frequency_grid(data, period_min=Q(5.0, "day"))
        r_tilt = hp.periodogram(data, f, prior=tilted, n_terms=1)
        r_flat = hp.periodogram(data, f, prior=flat, n_terms=1)
        assert jnp.all(jnp.isfinite(r_tilt.delta_ln_likelihood))
        # The period-dependent prior genuinely changes the statistic:
        assert not jnp.allclose(r_tilt.delta_ln_likelihood, r_flat.delta_ln_likelihood)


class TestExtensions:
    def test_multi_survey_offset_columns(self):
        """Survey offsets ride the standard extension machinery."""
        data = _rv()
        n = data.time.shape[0]
        indicator = np.zeros((n, 1))
        indicator[n // 2 :, 0] = 1.0
        ext = hm.MultiSurveyOffset(
            indicator_matrix=jnp.asarray(indicator), instrument_names=("b",)
        )
        prior = hm.FourierRV(n_terms=1).default_prior(
            **RV_KW, b=QD(dist.Normal(0.0, 5.0), "km/s")
        )
        result = hp.periodogram(
            data,
            prior=prior,
            period_min=Q(5.0, "day"),
            n_terms=1,
            extensions=(ext,),
        )
        assert jnp.all(jnp.isfinite(result.delta_ln_likelihood))

    def test_missing_extension_prior_raises(self):
        data = _rv()
        n = data.time.shape[0]
        indicator = np.zeros((n, 1))
        indicator[n // 2 :, 0] = 1.0
        ext = hm.MultiSurveyOffset(
            indicator_matrix=jnp.asarray(indicator), instrument_names=("b",)
        )
        prior = hm.FourierRV(n_terms=1).default_prior(**RV_KW)
        with pytest.raises(ValueError, match="Missing required prior"):
            hp.periodogram(
                data,
                prior=prior,
                period_min=Q(5.0, "day"),
                n_terms=1,
                extensions=(ext,),
            )

    @pytest.mark.parametrize(
        ("ext", "ext_prior"),
        [
            (hm.Jitter("km/s"), {"jitter": QD(dist.HalfNormal(0.5), "km/s")}),
            (
                hm.OutlierMixture(scale=Q(10.0, "km/s")),
                {"outlier_fraction": dist.Beta(1.0, 10.0)},
            ),
        ],
        ids=["jitter", "outlier-mixture"],
    )
    def test_nonlinear_extension_rejected(self, ext, ext_prior):
        # These add a nonlinear parameter the periodogram cannot scan.
        data = _rv()
        prior = hm.FourierRV(n_terms=1).default_prior(**RV_KW, **ext_prior)
        with pytest.raises(TypeError, match="nonlinear parameter"):
            hp.periodogram(
                data,
                prior=prior,
                period_min=Q(5.0, "day"),
                n_terms=1,
                extensions=(ext,),
            )


class TestContainerPriors:
    def test_mapping_missing_entry_raises(self):
        gaia = _gaia()
        rv, _ = simulate_rv_sb1_data(
            seed=11,
            n_obs=30,
            period=Q(100.0, "day"),
            eccentricity=0.2,
            rv_semiamp=Q(5.0, "km/s"),
            rv_err=Q(0.3, "km/s"),
        )
        source = SourceData(gaia=gaia, rv=rv)
        priors = {"gaia": hm.FourierGaiaAstrometry(n_terms=2).default_prior(**GAIA_KW)}
        with pytest.raises(TypeError, match="no entry for dataset"):
            hp.periodogram(source, prior=priors, period_min=Q(20.0, "day"))


GAIA_BASE = {k: v for k, v in GAIA_KW.items() if k != "sigma_amp"}


def _gaia_tilted_prior(n_terms: int = 1, **extra: object):
    """Gaia prior whose amplitudes need a parallax to resolve."""
    return hm.FourierGaiaAstrometry(n_terms=n_terms).default_prior(
        **GAIA_BASE, sigma_a0=Q(0.1, "AU"), period_ref=Q(1.0, "yr"), **extra
    )


class TestPriorParams:
    """Values a callable prior needs but the periodogram does not scan over."""

    def test_parallax_makes_the_gaia_tilted_prior_usable(self):
        data = _gaia()
        grid = hp.frequency_grid(data, period_min=Q(20.0, "day"))
        result = hp.periodogram(
            data,
            grid,
            prior=_gaia_tilted_prior(),
            n_terms=1,
            prior_params={"parallax": Q(20.0, "mas")},
        )
        assert jnp.all(jnp.isfinite(result.delta_ln_likelihood))

    def test_missing_parallax_is_a_readable_error(self):
        """Not a KeyError from inside a jit trace."""
        data = _gaia()
        grid = hp.frequency_grid(data, period_min=Q(20.0, "day"))
        with pytest.raises(TypeError, match="prior_params"):
            hp.periodogram(data, grid, prior=_gaia_tilted_prior(), n_terms=1)

    def test_a_typo_is_caught_rather_than_ignored(self):
        """Unrecognized keys are ignored downstream, so the probe must catch it."""
        data = _gaia()
        grid = hp.frequency_grid(data, period_min=Q(20.0, "day"))
        with pytest.raises(TypeError, match="prior_params"):
            hp.periodogram(
                data,
                grid,
                prior=_gaia_tilted_prior(),
                n_terms=1,
                prior_params={"parralax": Q(20.0, "mas")},
            )

    @pytest.mark.parametrize("key", ["period", "eccentricity"])
    def test_scan_owned_keys_are_rejected(self, key):
        data = _rv()
        grid = hp.frequency_grid(data, period_min=Q(5.0, "day"))
        prior = hm.FourierRV(n_terms=1).default_prior(**RV_KW)
        with pytest.raises(TypeError, match="may not contain"):
            hp.periodogram(
                data, grid, prior=prior, n_terms=1, prior_params={key: Q(1.0, "day")}
            )

    def test_parallax_column_stays_marginalized(self):
        """The regression guard for the trap this design exists to avoid.

        Routing prior_params through ``_nl`` would make ``log_prob``'s auto mode
        reclassify ``parallax`` as an explicit, *fixed* column -- a different
        model, silently, and invisible to any peak-location assertion.
        """
        model = GaiaAstrometryModel(
            parameterization=hm.FourierGaiaAstrometry(n_terms=1)
        )
        flat = hm.FourierGaiaAstrometry(n_terms=1).default_prior(**GAIA_KW)
        lp_flat = effective_linear_prior_from_prior(flat, model) or {}
        lp_bound = _bind_prior_params(
            effective_linear_prior_from_prior(_gaia_tilted_prior(), model) or {},
            {"parallax": Q(20.0, "mas")},
        )
        marg_flat = set(model._auto_marginalized_names(lp_flat))
        marg_bound = set(model._auto_marginalized_names(lp_bound))
        assert "parallax" in marg_bound
        assert marg_flat == marg_bound


class TestAmplitudeScaleSelection:
    """sigma_K0/period_ref and sigma_amp are mutually exclusive alternatives."""

    def test_period_dependent_is_available_for_rv(self):
        prior = hm.FourierRV(n_terms=1).default_prior(
            period_min=Q(1.0, "day"),
            period_max=Q(5000.0, "day"),
            sigma_K0=Q(0.15, "km/s"),
            period_ref=Q(1.0, "yr"),
            sigma_v0=Q(50.0, "km/s"),
        )
        assert isinstance(prior.linear_priors["cos_amp_1"], PeriodDependentKPrior)

    def test_period_dependent_is_available_for_gaia(self):
        prior = _gaia_tilted_prior()
        assert isinstance(
            prior.linear_priors["ti_A_1"], PeriodDependentSemiMajorAxisPrior
        )

    def test_both_scales_is_an_error(self):
        with pytest.raises(TypeError, match="Cannot specify both"):
            hm.FourierRV(n_terms=1).default_prior(
                **RV_KW, sigma_K0=Q(0.15, "km/s"), period_ref=Q(1.0, "yr")
            )

    def test_half_a_scale_is_an_error(self):
        with pytest.raises(TypeError, match="must be given together"):
            hm.FourierRV(n_terms=1).default_prior(
                period_min=Q(1.0, "day"),
                period_max=Q(5000.0, "day"),
                sigma_K0=Q(0.15, "km/s"),
                sigma_v0=Q(50.0, "km/s"),
            )

    def test_overriding_every_amplitude_needs_no_scale(self):
        """A complete set of per-column overrides is a complete specification."""
        kp = PeriodDependentKPrior(sigma_K0=Q(0.15, "km/s"), period_ref=Q(1.0, "yr"))
        prior = hm.FourierRV(n_terms=1).default_prior(
            period_min=Q(1.0, "day"),
            period_max=Q(5000.0, "day"),
            sigma_v0=Q(50.0, "km/s"),
            cos_amp_1=kp,
            sin_amp_1=kp,
        )
        assert prior.linear_priors["cos_amp_1"] is kp


class TestProfileModeValidation:
    """``prior=False`` turns the prior machinery off; it must not half-apply."""

    def test_prior_params_rejected(self):
        data = _rv()
        with pytest.raises(TypeError, match="prior_params cannot be used"):
            hp.periodogram(
                data,
                prior=False,
                period_min=Q(5.0, "day"),
                prior_params={"parallax": Q(10.0, "mas")},
            )

    def test_false_rejected_inside_a_per_dataset_mapping(self):
        """Summing a log Bayes factor and a 0.5*dchi2 has no meaning."""
        source = SourceData(gaia=_gaia(), rv=_rv())
        with pytest.raises(TypeError, match="cannot appear inside a per-dataset"):
            hp.periodogram(
                source,
                prior={
                    "gaia": False,
                    "rv": hm.FourierRV(n_terms=2).default_prior(**RV_KW),
                },
                period_min=Q(20.0, "day"),
            )
