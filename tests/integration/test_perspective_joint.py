"""Shared ``mu_r`` across two sources (spec §`PerspectiveAcceleration`, §JointModel
parameter namespacing).

Two stars in exact uniform 3-D motion with one radial velocity and parallax (as for
a wide binary over a few years), each projected exactly onto its own tangent plane.
A ``JointModel`` sharing ``mu_r`` and ``parallax`` must peak at the true ``mu_r``, and
the sampler must draw ``mu_r`` once, under its bare name.
"""

import astropy.units as apu
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from astropy.time import Time
from unxt import Q

import harv
from harv.data import SystemData
from harv.models.parameterizations import FourierGaiaAstrometry

MAS = (1 * apu.mas).to_value(apu.rad)
T_REF = Time("J2017.5", scale="tcb").jd  # day
PLX = 548.0  # mas
MU_R = (-110.0 * apu.km / apu.s * PLX * apu.mas / apu.au).to_value(
    1 / apu.yr, equivalencies=apu.dimensionless_angles()
)  # for v_r = -110 km/s


def _star(ra, dec, pm, seed):
    """AL data of uniform 3-D motion, exactly projected, with 0.1 mas noise."""
    a0, d0 = np.radians(ra), np.radians(dec)
    p = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    e_a = np.array([-np.sin(a0), np.cos(a0), 0.0])
    e_d = np.cross(p, e_a)
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(-2.6, 2.6, 100))  # yr from T_REF
    r = p[None] + t[:, None] * (pm[0] * MAS * e_a + pm[1] * MAS * e_d + MU_R * p)[None]
    xi, eta = (r @ e_a) / (r @ p) / MAS, (r @ e_d) / (r @ p) / MAS
    theta, pf = rng.uniform(0, 2 * np.pi, t.size), rng.uniform(-1, 1, t.size)
    y = xi * np.sin(theta) + eta * np.cos(theta) + PLX * pf / (1 + MU_R * t)
    return harv.AlongScanAstrometryData(
        time=Q(T_REF + (t * apu.yr).to_value(apu.day), "day"),
        al_position=Q(y + rng.normal(0, 0.1, t.size), "mas"),
        al_position_err=Q(np.full(t.size, 0.1), "mas"),
        scan_angle=Q(theta, "rad"),
        parallax_factor=jnp.asarray(pf),
        time_ref=Q(T_REF, "day"),
        reference=(ra, dec),
    )


@pytest.fixture(scope="module")
def setup():
    data = SystemData(
        a=_star(270.0, 4.7, (-800.0, 10_300.0), seed=1),
        b=_star(270.01, 4.69, (-750.0, 10_250.0), seed=2),
    )

    def comp():
        return harv.AlongScanAstrometryModel(
            parameterization=FourierGaiaAstrometry(n_terms=0),
            extensions=(harv.PerspectiveAcceleration(),),
        )

    model = harv.JointModel(
        components={"a": comp(), "b": comp()},
        shared_params=("mu_r",),
        shared_linear_params=("parallax",),
    )
    linear = {"parallax": harv.QD(dist.Normal(0.0, 1000.0), "mas")}
    for c in "ab":
        linear |= {f"{c}.{k}": harv.QD(dist.Normal(0.0, 1000.0), "mas")
                   for k in ("ra0", "dec0")}  # fmt: skip
        linear |= {f"{c}.{k}": harv.QD(dist.Normal(0.0, 20_000.0), "mas/yr")
                   for k in ("pmra", "pmdec")}  # fmt: skip
    return model, data, linear


def test_joint_likelihood_peaks_at_the_true_mu_r(setup):
    model, data, linear = setup
    grid = MU_R * np.linspace(0.8, 1.2, 81)
    lp = jax.jit(
        jax.vmap(lambda m: model.log_prob({"mu_r": m}, data, linear_priors=linear))
    )(jnp.asarray(grid))
    assert grid[int(jnp.argmax(lp))] == pytest.approx(MU_R, rel=0.01)


def test_sampler_draws_shared_mu_r_once(setup):
    model, data, linear = setup
    prior = harv.HarvPrior(
        nonlinear_priors={},
        linear_priors=linear,
        extension_priors={
            "mu_r": harv.QD(dist.Uniform(1.2 * MU_R, 0.8 * MU_R), "1/yr")
        },
    )
    samples = harv.RejectionSampler(prior, model).run(
        data, key=jax.random.key(0), n_prior_samples=20_000, max_posterior_samples=64
    )
    assert "mu_r" in samples.nonlinear
    assert not {"a.mu_r", "b.mu_r"} & set(samples.nonlinear)
    mu_r = np.asarray(samples["mu_r"].value)
    assert np.median(mu_r) == pytest.approx(MU_R, rel=0.02)


def _prior(linear, unit="1/yr"):
    return harv.HarvPrior(
        nonlinear_priors={},
        linear_priors=linear,
        extension_priors={"mu_r": harv.QD(dist.Uniform(1.2 * MU_R, 0.8 * MU_R), unit)},
    )


@pytest.mark.parametrize("marginalized", [True, False])
def test_numpyro_passes_shared_mu_r_as_a_raw_value(setup, marginalized):
    model, data, linear = setup
    prior = _prior(linear)
    init = harv.RejectionSampler(prior, model).run(
        data, key=jax.random.key(0), n_prior_samples=20_000, max_posterior_samples=8
    )
    samples = harv.NumpyroSampler(prior, model).run(
        data,
        key=jax.random.key(1),
        init_samples=init,
        marginalized=marginalized,
        num_chains=1,
        num_warmup=20,
        num_samples=20,
        progress_bar=False,
    )
    assert np.all(np.isfinite(np.asarray(samples["mu_r"].value)))


def test_shared_mu_r_units_must_agree(setup):
    model, data, linear = setup
    with pytest.raises(ValueError, match="reads it in"):
        harv.RejectionSampler(_prior(linear, unit="1/day"), model).run(
            data, key=jax.random.key(0), n_prior_samples=100
        )


def test_shared_extension_param_units_must_agree(setup):
    _, data, linear = setup

    def comp(obs_unit):
        return harv.AlongScanAstrometryModel(
            parameterization=FourierGaiaAstrometry(n_terms=0),
            extensions=(harv.Jitter(obs_unit),),
        )

    mixed = harv.JointModel(
        components={"a": comp("mas"), "b": comp("arcsec")},
        shared_params=("jitter",),
        shared_linear_params=("parallax",),
    )
    prior = harv.HarvPrior(
        nonlinear_priors={},
        linear_priors=linear,
        extension_priors={"jitter": dist.HalfNormal(1.0)},
    )
    with pytest.raises(ValueError, match="different units"):
        harv.RejectionSampler(prior, mixed).run(
            data, key=jax.random.key(0), n_prior_samples=100
        )
