"""Samplers under the PeriodicUniform angle and phase defaults (§PeriodicUniform)."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.diagnostics import split_gelman_rubin
from numpyro.distributions.transforms import biject_to
from numpyro.infer import NUTS
from unxt import Q
from unxt.quantity import ustrip

import harv
import harv.models as hm
from harv import QD
from harv.data import RVData
from harv.kepler.orbits import rv_at_times
from harv.models.priors import HarvPrior
from harv.samplers.numpyro import _latent_sites, _periodic_sites, _unconstrain_site
from harv.samplers.samples import Samples
from harv.stats import PeriodicUniform

TWO_PI = 2 * np.pi
PRIOR = hm.StandardRV().default_prior(
    period_min=Q(70.0, "day"),
    period_max=Q(90.0, "day"),
    sigma_K0=Q(20.0, "km/s"),
    sigma_v0=Q(20.0, "km/s"),
)
TRUTH = {"period": 80.0, "eccentricity": 0.5, "phase_peri": 0.3, "arg_peri": 0.01}
INIT = Samples(
    nonlinear={
        "period": Q([TRUTH["period"]], "day"),
        "eccentricity": Q([TRUTH["eccentricity"]], ""),
        "phase_peri": Q([TRUTH["phase_peri"]], ""),
        "arg_peri": Q([TRUTH["arg_peri"]], "rad"),
    },
    linear={"rv_semiamp": Q([10.0], "km/s"), "v_sys": Q([0.0], "km/s")},
    model_type="RVModel",
)


@pytest.fixture(scope="module")
def data():
    """An e = 0.5 orbit with omega just above the 0 = 2 pi wall."""
    t = Q(jnp.linspace(0.0, 300.0, 25), "day")
    period = Q(TRUTH["period"], "day")
    rv = rv_at_times(
        t,
        period,
        TRUTH["eccentricity"],
        TRUTH["phase_peri"] * period,
        Q(TRUTH["arg_peri"], "rad"),
        Q(10.0, "km/s"),
        Q(0.0, "km/s"),
    )
    noise = Q(np.random.default_rng(1).normal(0.0, 0.5, 25), "km/s")
    err = Q(jnp.full(25, 0.5), "km/s")
    return RVData(time=t, rv=rv + noise, rv_err=err, time_ref=Q(0.0, "day"))


@pytest.mark.parametrize("x", [jnp.asarray(0.5), jnp.array([0.0, 3.0, TWO_PI])])
def test_unconstrain_site_adds_a_trailing_axis(x):
    support = PeriodicUniform(0.0, TWO_PI).support
    u = _unconstrain_site("arg_peri", x, support)
    assert u.shape == (*x.shape, 2)
    np.testing.assert_allclose(jnp.cos(biject_to(support)(u)), jnp.cos(x), atol=1e-12)


def test_unconstrain_site_handles_a_to_event_site():
    support = PeriodicUniform(jnp.zeros(2), jnp.full(2, TWO_PI)).to_event(1).support
    x = jnp.array([[0.1, 6.2], [3.0, 0.0]])  # two chains, two angles each
    u = _unconstrain_site("v", x, support)
    assert u.shape == (2, 2, 2)
    np.testing.assert_allclose(jnp.cos(biject_to(support)(u)), jnp.cos(x), atol=1e-12)


def test_unconstrain_site_rejects_values_outside_the_interval():
    support = PeriodicUniform(0.0, TWO_PI).support
    with pytest.raises(ValueError, match="outside its prior support"):
        _unconstrain_site("arg_peri", jnp.array([1.0, -0.5]), support)


def test_optimize_rejects_a_warm_start_outside_the_interval(data):
    outside = Samples(
        nonlinear={**INIT.nonlinear, "arg_peri": Q([-0.5], "rad")},
        linear=INIT.linear,
        model_type="RVModel",
    )
    with pytest.raises(ValueError, match="outside its prior support"):
        harv.NumpyroSampler(PRIOR, harv.RVModel()).optimize(
            outside, data, key=jax.random.key(0)
        )


def test_periodic_sites_are_the_latent_periodic_ones():
    def model():
        numpyro.sample("w", PeriodicUniform(0.0, TWO_PI))
        numpyro.sample("x", dist.Uniform(0.0, TWO_PI))
        numpyro.sample("obs", PeriodicUniform(0.0, 1.0), obs=0.3)
        # Two angles in one site: the support is independent(periodic, 1).
        numpyro.sample("v", PeriodicUniform(jnp.zeros(2), jnp.ones(2)).to_event(1))

    assert _periodic_sites(_latent_sites(model)) == ["w", "v"]


class _KernelBuiltError(Exception):
    pass


class _RecordingNUTS(NUTS):
    """Records its constructor kwargs and stops ``run`` before any sampling."""

    calls: ClassVar[list[dict]] = []

    def __init__(self, model: object, **kwargs: object) -> None:
        self.calls.append(kwargs)
        raise _KernelBuiltError


UNIFORM_PRIOR = HarvPrior(
    nonlinear_priors={
        **PRIOR.nonlinear_priors,
        "phase_peri": dist.Uniform(0.0, 1.0),
        "arg_peri": QD(dist.Uniform(0.0, TWO_PI), "rad"),
    },
    linear_priors=PRIOR.linear_priors,
)


@pytest.mark.parametrize(
    ("prior", "kernel_kwargs", "expected"),
    [
        (PRIOR, None, {("arg_peri",), ("phase_peri",)}),
        (PRIOR, {"dense_mass": False}, False),
        (
            PRIOR,
            {"dense_mass": [("period", "eccentricity")]},
            [("period", "eccentricity")],
        ),
        (UNIFORM_PRIOR, None, None),
    ],
    ids=["default", "user-false", "user-blocks", "no-periodic-sites"],
)
def test_run_gives_each_periodic_site_a_dense_mass_block(
    data, prior, kernel_kwargs, expected
):
    with pytest.raises(_KernelBuiltError):
        harv.NumpyroSampler(prior, harv.RVModel()).run(
            data,
            key=jax.random.key(0),
            init_samples=INIT,
            num_chains=1,
            kernel=_RecordingNUTS,
            kernel_kwargs=kernel_kwargs,
            progress_bar=False,
        )
    dense = _RecordingNUTS.calls[-1].get("dense_mass")
    assert (set(dense) if kernel_kwargs is None and dense else dense) == expected


def test_nuts_chain_crosses_the_wall(data):
    """One chain samples a posterior pinned at omega = 0 on both sides of 2 pi."""
    out = harv.NumpyroSampler(PRIOR, harv.RVModel()).run(
        data,
        key=jax.random.key(0),
        init_samples=INIT,
        num_chains=1,
        num_warmup=300,
        num_samples=600,
        progress_bar=False,
    )
    w = np.asarray(ustrip("rad", out["arg_peri"]))
    assert np.all((w >= 0.0) & (w <= TWO_PI))
    upper = w > np.pi  # just below 2 pi, i.e. just below 0
    assert 0.15 < upper.mean() < 0.85
    assert np.count_nonzero(np.diff(upper)) >= 10
    # Wrapped to (-pi, pi], the chain is one well-mixed mode around 0.
    wrapped = np.angle(np.exp(1j * w))
    assert abs(np.mean(wrapped)) < 0.1
    assert split_gelman_rubin(wrapped[None]) < 1.1


def test_rejection_output_is_bit_identical_to_uniform_defaults(data):
    old, new = (
        harv.RejectionSampler(prior, harv.RVModel()).run(
            data, key=jax.random.key(5), n_prior_samples=4096, return_logprobs=True
        )
        for prior in (UNIFORM_PRIOR, PRIOR)
    )
    assert old.n_samples > 0
    for field in ("nonlinear", "linear", "ln_likelihood", "ln_prior"):
        assert eqx.tree_equal(getattr(old, field), getattr(new, field)), field
