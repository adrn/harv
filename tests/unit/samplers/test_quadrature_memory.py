"""The exact Thiele-Innes prior's quadrature must not scale memory with the batch.

docs/spec.md §`batch_size` and GPU support: draws and likelihoods of a model with a
prior correction run in fixed-size chunks. These tests compile, but do not run, the
large batches.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from unxt import Q

import harv
from harv.models._helpers import _vmap_corrected
from harv.models.parameterizations import ThieleInnesGaiaAstrometry
from harv.simulate.astrometry import simulate_gaia_epoch_astrometry


@pytest.fixture(scope="module")
def setup():
    data, _ = simulate_gaia_epoch_astrometry(
        seed=5,
        n_obs=30,
        period=Q(300.0, "day"),
        eccentricity=0.2,
        semi_major_axis=Q(0.3, "mas"),
        inclination=Q(50.0, "deg"),
        parallax=Q(10.0, "mas"),
        al_error=Q(1.0, "mas"),
    )
    param = ThieleInnesGaiaAstrometry()
    prior = param.default_prior(
        period_min=Q(100.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_a0=Q(0.5, "AU"),
        sigma_parallax=Q(20.0, "mas"),
        sigma_pos=Q(100.0, "mas"),
        sigma_vtan=Q(100.0, "km/s"),
        scale_parallax=Q(10.0, "mas"),
    )
    model = harv.AlongScanAstrometryModel(parameterization=param)
    return data, model, harv.RejectionSampler(prior, model)


def _temp_gb(fn, *args) -> float:  # noqa: ANN002
    compiled = jax.jit(fn).lower(*args).compile()
    return compiled.memory_analysis().temp_size_in_bytes / 1e9


def test_posterior_draws_are_chunked(setup):
    data, model, sampler = setup
    n = 8000  # 2.3 GB if every sample's quadrature nodes are held at once
    nl = sampler.prior.sample_nonlinear(n, key=jax.random.key(0))
    gb = _temp_gb(
        lambda k, x: sampler._vmap_conditional_linear(
            model, k, x, None, data, sampler.prior.linear_priors
        ),
        jax.random.split(jax.random.key(1), n),
        nl,
    )
    assert gb < 0.6


def test_likelihood_batches_are_chunked(setup):
    data, model, sampler = setup
    # 2.2 GB in one vmap at the default batch size
    nl = sampler.prior.sample_nonlinear(100_000, key=jax.random.key(0))
    gb = _temp_gb(
        lambda x: sampler._evaluate_log_likelihoods_one_batch(
            model, x, sampler.prior.linear_priors, None, data
        ),
        nl,
    )
    assert gb < 0.6


def test_chunks_give_the_same_values(setup):
    data, model, sampler = setup
    nl = sampler.prior.sample_nonlinear(7, key=jax.random.key(0))
    nl["period"] = Q(nl["period"], "day")

    def lp(x):
        return model.log_prob(x, data, linear_priors=sampler.prior.linear_priors)

    np.testing.assert_allclose(
        _vmap_corrected(model, lp, nl, 3), jax.vmap(lp)(nl), rtol=1e-12
    )
    assert jnp.isfinite(lp({k: v[0] for k, v in nl.items()}))
