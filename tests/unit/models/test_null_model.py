"""Unit tests for harv.models.null_model."""

import jax.numpy as jnp
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv.models as hm
from harv import RVData
from harv.distributions import QD
from harv.models.priors.callables import (
    ParallaxDependentProperMotionPrior,
    PeriodDependentKPrior,
)


def _rv_prior(**kwargs: object) -> hm.HarvPrior:
    scales = {"sigma_v0": Q(50.0, "km/s")} if "v_sys" not in kwargs else {}
    return hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        **scales,
        **kwargs,
    )


def _gaia_prior(**kwargs: object) -> hm.HarvPrior:
    return hm.StandardGaiaAstrometry().default_prior(
        period_min=Q(10.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_a0=Q(5.0, "AU"),
        sigma_parallax=Q(30.0, "mas"),
        sigma_pos=Q(100.0, "mas"),
        sigma_vtan=Q(50.0, "km/s"),
        **kwargs,
    )


@pytest.mark.parametrize("parameterization", [hm.StandardRV(), hm.SqrtEccRV()])
def test_rv_maps_to_constant_velocity(parameterization):
    jitter = hm.Jitter(obs_unit="km/s")
    model = hm.RVModel(parameterization=parameterization, extensions=(jitter,))
    prior = _rv_prior(jitter=QD(dist.HalfNormal(1.0), "km/s"))

    null, null_prior = hm.null_model(model, prior)

    assert null == hm.RVModel(
        parameterization=hm.FourierRV(n_terms=0), extensions=(jitter,)
    )
    assert null_prior.nonlinear_priors == {}
    assert null_prior.linear_priors == {"v_sys": prior.linear_priors["v_sys"]}
    assert null_prior.extension_priors == prior.extension_priors


@pytest.mark.parametrize(
    "parameterization",
    [hm.StandardGaiaAstrometry(), hm.FourierGaiaAstrometry(n_terms=2)],
)
def test_gaia_maps_to_five_parameter_solution(parameterization):
    model = hm.AlongScanAstrometryModel(
        parameterization=parameterization, pm_time_unit="day"
    )
    prior = _gaia_prior()

    null, null_prior = hm.null_model(model, prior)

    assert null.parameterization == hm.FourierGaiaAstrometry(n_terms=0)
    assert null.pm_time_unit == "day"
    # The proper-motion callables read parallax, which the null keeps, so they
    # stay; semi_major_axis has no column in the null model, so it goes.
    assert set(null_prior.linear_priors) == {"ra0", "dec0", "pmra", "pmdec", "parallax"}
    assert isinstance(
        null_prior.linear_priors["pmra"], ParallaxDependentProperMotionPrior
    )
    assert null_prior.linear_priors["parallax"] is prior.linear_priors["parallax"]
    assert "parallax" in null.explicit_params(null_prior.linear_priors)


def test_extension_linear_priors_are_kept():
    n = 6
    indicator = jnp.zeros((n, 1)).at[3:, 0].set(1.0)
    offset = hm.MultiSurveyOffset(
        indicator_matrix=indicator, instrument_names=("b",), obs_unit="km/s"
    )
    model = hm.RVModel(extensions=(offset,))
    prior = _rv_prior(b=QD(dist.Normal(0.0, 5.0), "km/s"))

    null, null_prior = hm.null_model(model, prior)

    assert null.extensions == (offset,)
    assert null_prior.extension_priors == {"b": prior.extension_priors["b"]}


def test_callable_reading_a_dropped_parameter_raises():
    k_prior = PeriodDependentKPrior(sigma_K0=Q(30.0, "km/s"), period_ref=Q(1.0, "yr"))
    prior = _rv_prior(v_sys=k_prior)
    with pytest.raises(ValueError, match=r"'v_sys' reads \['eccentricity', 'period'\]"):
        hm.null_model(hm.RVModel(), prior)


def test_undeclared_reader_is_not_caught():
    # Only `requires` is checked (docs/spec.md, "Null models"): a callable that
    # reads period without declaring it fails when the null model is evaluated.
    def v_sys_prior(params: dict) -> QD:
        return QD(dist.Normal(0.0, 10.0 * params["period"].value), "km/s")

    null, null_prior = hm.null_model(hm.RVModel(), _rv_prior(v_sys=v_sys_prior))
    assert null_prior.linear_priors["v_sys"] is v_sys_prior
    data = RVData(
        time=Q(jnp.linspace(0.0, 10.0, 5), "day"),
        rv=Q(jnp.zeros(5), "km/s"),
        rv_err=Q(jnp.ones(5), "km/s"),
    )
    with pytest.raises(KeyError, match="period"):
        null.log_prob({}, data, linear_priors=null_prior.linear_priors)


def test_joint_model_not_implemented():
    joint = hm.JointModel.for_sb2(
        prior=hm.default_sb2_prior(
            period_min=Q(2.0, "day"),
            period_max=Q(100.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(50.0, "km/s"),
        )
    )
    with pytest.raises(NotImplementedError, match="JointModel"):
        hm.null_model(joint, _rv_prior())
