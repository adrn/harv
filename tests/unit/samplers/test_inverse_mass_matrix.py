"""Tests for NumpyroSampler.inverse_mass_matrix().

The matrix is the inverse Hessian of numpyro's potential energy at one sample,
laid out as numpyro's dense mass matrix (sites sorted by name, each raveled).
High-SNR SqrtEccRV data make the posterior close to Gaussian in unconstrained
space, and its joint ``sqrte_cosw,sqrte_sinw`` site fills two rows.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from unxt import Q

import harv.models as hm
import harv.samplers.numpyro as hn
from harv.data import RVData
from harv.kepler.orbits import rv_at_times
from harv.models.rv import RVModel
from harv.samplers.numpyro import NumpyroSampler
from harv.samplers.samples import Samples

PERIOD, ECC, ARG_PERI, PHASE_PERI = 40.0, 0.2, 1.1, 0.3
# Sorted site names: the block key and the row order.
SITES = ("mean_longitude", "period", "sqrte_cosw,sqrte_sinw")


@pytest.fixture(scope="module")
def case():
    """High-SNR SqrtEccRV data, its sampler, and a warm start near the mode."""
    t = jnp.linspace(0.0, 150.0, 40)
    rv = rv_at_times(
        Q(t, "day"),
        Q(PERIOD, "day"),
        ECC,
        Q(PHASE_PERI * PERIOD, "day"),
        Q(ARG_PERI, "rad"),
        Q(10.0, "km/s"),
        Q(0.0, "km/s"),
    )
    noise = np.random.default_rng(1).normal(0.0, 0.2, 40)
    data = RVData(
        time=Q(t, "day"),
        rv=rv + Q(noise, "km/s"),
        rv_err=Q(jnp.full(40, 0.2), "km/s"),
    )
    prior = hm.SqrtEccRV().default_prior(
        period_min=Q(10.0, "day"),
        period_max=Q(100.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(30.0, "km/s"),
    )
    sampler = NumpyroSampler(prior, RVModel(parameterization=hm.SqrtEccRV()))
    # The true orbit, nudged off it.
    x = math.sqrt(ECC) * math.cos(ARG_PERI) + 0.03
    y = math.sqrt(ECC) * math.sin(ARG_PERI) - 0.02
    mean_longitude = (ARG_PERI - 2 * math.pi * PHASE_PERI) % (2 * math.pi) + 0.05
    warm = Samples(
        nonlinear={
            "period": Q(jnp.array([40.1]), "day"),
            "sqrte_cosw": Q(jnp.array([x]), ""),
            "sqrte_sinw": Q(jnp.array([y]), ""),
            "mean_longitude": Q(jnp.array([mean_longitude]), "rad"),
        },
        linear={
            "rv_semiamp": Q(jnp.array([10.0]), "km/s"),
            "v_sys": Q(jnp.array([0.0]), "km/s"),
        },
        model_type="RVModel",
        metadata={"time_ref": 0.0},
    )
    best = sampler.optimize(warm, data, key=jax.random.key(0)).map_sample()
    return sampler, data, warm, best, sampler.inverse_mass_matrix(best, data)


@pytest.fixture(scope="module")
def fixed_metric_run(case):
    """A NUTS run that keeps the matrix: adapt_mass_matrix=False."""
    sampler, data, _, best, m = case
    return sampler.run(
        data,
        init_samples=best,
        key=jax.random.key(1),
        num_chains=1,
        num_warmup=300,
        num_samples=2000,
        progress_bar=False,
        kernel_kwargs={
            "dense_mass": True,
            "inverse_mass_matrix": m,
            "adapt_mass_matrix": False,
        },
    )


def test_shape_symmetric_positive_definite(case):
    sampler, data, _, best, m = case
    _, model, _ = sampler._marginalized_inits(best, data)
    shapes = hn._latent_shapes(model, jax.random.key(0))
    d = sum(math.prod(s) for s in shapes.values())

    assert list(m) == [SITES]
    inv = np.asarray(m[SITES])
    assert d == 4  # the joint site is two unconstrained coordinates
    assert inv.shape == (d, d)
    np.testing.assert_allclose(inv, inv.T)
    assert np.linalg.eigvalsh(inv).min() > 0


def test_numpyro_accepts_the_layout(fixed_metric_run):
    assert fixed_metric_run.n_samples == 2000
    for name, q in fixed_metric_run.nonlinear.items():
        assert np.isfinite(np.asarray(q.value)).all(), name


def test_matches_the_nuts_covariance(case, fixed_metric_run):
    """The matrix is the NUTS draws' covariance in unconstrained space.

    The draws are stacked in hand-written sorted order, so a row order other
    than numpyro's would show here as eigenvalues far from one.
    """
    sampler, _, _, _, m = case
    nl = fixed_metric_run.nonlinear
    u = hn._unconstrain_init_params(
        {
            "mean_longitude": nl["mean_longitude"].value,
            "period": nl["period"].value,
            "sqrte_cosw,sqrte_sinw": jnp.stack(
                [nl["sqrte_cosw"].value, nl["sqrte_sinw"].value], axis=-1
            ),
        },
        sampler.prior,
    )
    draws = np.column_stack(
        [u["mean_longitude"], u["period"], u["sqrte_cosw,sqrte_sinw"]]
    )
    # Whiten the draws' covariance by the matrix: identity if they agree.
    chol = np.linalg.cholesky(np.asarray(m[SITES]))
    whitened = np.linalg.solve(chol, np.linalg.solve(chol, np.cov(draws.T)).T)
    eig = np.linalg.eigvalsh(whitened)
    assert eig.min() > 0.75
    assert eig.max() < 1.33


def test_off_mode_sample_raises(case):
    """A warm start BFGS has not refined sits where the curvature is indefinite."""
    sampler, data, warm, _, _ = case
    with pytest.raises(ValueError, match=r"not positive definite.*optimize"):
        sampler.inverse_mass_matrix(warm, data)


def test_needs_exactly_one_sample(case):
    sampler, data, _, best, _ = case
    with pytest.raises(ValueError, match="exactly one sample, got 2"):
        sampler.inverse_mass_matrix(best[np.array([0, 0])], data)


def test_missing_site_raises(case):
    sampler, data, _, best, _ = case
    lacking = Samples(
        nonlinear={k: v for k, v in best.nonlinear.items() if k != "mean_longitude"},
        linear=dict(best.linear),
        model_type="RVModel",
        metadata={"time_ref": 0.0},
    )
    with pytest.raises(ValueError, match=r"lacks the sampled site\(s\) \['mean_long"):
        sampler.inverse_mass_matrix(lacking, data)
