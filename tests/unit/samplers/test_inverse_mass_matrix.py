"""Tests for NumpyroSampler.inverse_mass_matrix().

The matrix is the inverse Hessian of numpyro's potential energy at its minimum,
found by BFGS from one sample, laid out as numpyro's dense mass matrix (sites
sorted by name, each raveled). High-SNR SqrtEccRV data make the posterior close
to Gaussian in unconstrained space, and its joint ``sqrte_cosw,sqrte_sinw`` site
fills two rows.
"""

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.flatten_util import ravel_pytree
from unxt import Q

import harv.models as hm
import harv.samplers.numpyro as hn
from harv import QD
from harv.data import RVData
from harv.kepler.orbits import rv_at_times
from harv.models.extensions import Jitter
from harv.models.rv import RVModel
from harv.samplers.numpyro import NumpyroSampler
from harv.samplers.samples import Samples, pad_and_stack_samples

PERIOD, ECC, ARG_PERI, PHASE_PERI = 40.0, 0.2, 1.1, 0.3
# Sorted site names: the block key and the row order.
SITES = ("mean_longitude", "period", "sqrte_cosw,sqrte_sinw")


def _data() -> RVData:
    """High-SNR RV data, rv_err equal to the injected noise, time_ref 0."""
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
    return RVData(
        time=Q(t, "day"),
        rv=rv + Q(noise, "km/s"),
        rv_err=Q(jnp.full(40, 0.2), "km/s"),
        time_ref=Q(0.0, "day"),
    )


@pytest.fixture(scope="module")
def case():
    """SqrtEccRV sampler, a warm start near the mode, and its optimized sample."""
    data = _data()
    prior = hm.SqrtEccRV().default_prior(
        period_min=Q(10.0, "day"),
        period_max=Q(100.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(30.0, "km/s"),
        # A plain Uniform, not the default PeriodicUniform: the covariance test
        # maps NUTS draws back to unconstrained space, and a periodic site's
        # draws keep only the angle, not the radius of its 2-D point.
        mean_longitude=QD(dist.Uniform(0.0, 2 * math.pi), "rad"),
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
    shapes = hn._latent_shapes(hn._latent_sites(model))
    d = sum(math.prod(s) for s in shapes.values())

    assert list(m) == [SITES]
    inv = np.asarray(m[SITES])
    assert d == 4  # the joint site is two unconstrained coordinates
    assert inv.shape == (d, d)
    np.testing.assert_array_equal(inv, inv.T)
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


def test_unrefined_start_finds_the_same_mode(case):
    """optimize is a good start, not a requirement: BFGS finds the mode itself."""
    sampler, data, warm, _, m = case
    np.testing.assert_allclose(
        sampler.inverse_mass_matrix(warm, data)[SITES], m[SITES], rtol=1e-3
    )


def test_saddle_raises(case, monkeypatch):
    """A Hessian with a negative eigenvalue raises; nothing is clipped."""
    sampler, data, _, best, _ = case
    _, model, init = sampler._marginalized_inits(best, data)
    u0, _, _ = hn._ravel_inits(init, hn._latent_shapes(hn._latent_sites(model)), 1)
    signs = jnp.array([1.0, -1.0, 1.0, 1.0])

    def saddle(model, args, kwargs, params):
        # Zero gradient at the sample, so BFGS stays there.
        return jnp.sum(signs * (ravel_pytree(params)[0] - u0[0]) ** 2)

    monkeypatch.setattr(hn, "potential_energy", saddle)
    with pytest.raises(ValueError, match=r"not positive definite.*saddle"):
        sampler.inverse_mass_matrix(best, data)


def test_nonfinite_curvature_raises(case):
    """NaN from the model has its own error, which does not suggest optimize."""
    sampler, data, _, best, _ = case
    nan_period = Samples(
        nonlinear={**best.nonlinear, "period": Q(jnp.array([jnp.nan]), "day")},
        linear=dict(best.linear),
        model_type="RVModel",
        metadata={"time_ref": 0.0},
    )
    with pytest.raises(ValueError, match="could not be evaluated") as err:
        sampler.inverse_mass_matrix(nan_period, data)
    assert "optimize" not in str(err.value)


@pytest.mark.parametrize("verbose", [True, False])
def test_nonconvergence_warns_only_when_verbose(case, verbose):
    sampler, data, _, best, _ = case
    sampler = NumpyroSampler(sampler.prior, sampler.model, verbose=verbose)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        # One pass is compared against an infinite loss, so it never converges.
        sampler.inverse_mass_matrix(best, data, max_passes=1)
    messages = [str(w.message) for w in record]
    assert any("BFGS did not converge" in msg for msg in messages) is verbose


def test_needs_exactly_one_sample(case):
    sampler, data, _, best, _ = case
    with pytest.raises(ValueError, match=r"exactly one unbatched sample.*n_samples=2"):
        sampler.inverse_mass_matrix(best[np.array([0, 0])], data)


def test_batched_sample_raises(case):
    """A (2, 1) batch has n_samples == 1 but is not one sample."""
    sampler, data, _, best, _ = case
    batched, _ = pad_and_stack_samples([best, best])
    assert batched.n_samples == 1
    with pytest.raises(ValueError, match=r"batch_shape=\(2,\)"):
        sampler.inverse_mass_matrix(batched, data)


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


# ---------------------------------------------------------------------------
# A site whose best constrained value is on the edge of its support
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def jitter_case():
    """A HalfNormal jitter on data whose rv_err already explains the scatter."""
    data = _data()
    prior = hm.StandardRV().default_prior(
        period_min=Q(10.0, "day"),
        period_max=Q(100.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(30.0, "km/s"),
        jitter=QD(dist.HalfNormal(1.0), "km/s"),
    )
    sampler = NumpyroSampler(prior, RVModel(extensions=(Jitter(obs_unit="km/s"),)))
    warm = Samples(
        nonlinear={
            "period": Q(jnp.array([40.05]), "day"),
            "eccentricity": Q(jnp.array([0.22]), ""),
            "phase_peri": Q(jnp.array([0.31]), ""),
            "arg_peri": Q(jnp.array([1.15]), "rad"),
            "jitter": Q(jnp.array([0.3]), "km/s"),
        },
        linear={
            "rv_semiamp": Q(jnp.array([10.0]), "km/s"),
            "v_sys": Q(jnp.array([0.0]), "km/s"),
        },
        model_type="RVModel",
        metadata={"time_ref": 0.0},
    )
    best = sampler.optimize(warm, data, key=jax.random.key(0)).map_sample()
    return sampler, data, best


def test_edge_of_support_variance_is_order_one(jitter_case):
    """The log-jitter variance is O(1), as NUTS finds, not the tail's ~1e6.

    optimize (no log-Jacobian) drives the jitter to ~0, deep in the exp tail of
    its unconstrained coordinate, where the curvature is near zero. At the
    potential's own minimum it is not.
    """
    sampler, data, best = jitter_case
    assert float(best.nonlinear["jitter"].value[0]) < 1e-3  # the edge case
    m = sampler.inverse_mass_matrix(best, data)
    (sites,) = m
    # arg_peri and phase_peri are PeriodicUniform, two coordinates each.
    _, model, _ = sampler._marginalized_inits(best, data)
    shapes = hn._latent_shapes(hn._latent_sites(model))
    j = sum(math.prod(shapes[s]) for s in sites[: sites.index("jitter")])
    var = float(m[sites][j, j])
    assert 0.1 < var < 10.0

    post = sampler.run(
        data,
        init_samples=best,
        key=jax.random.key(1),
        num_chains=1,
        num_warmup=500,
        num_samples=2000,
        progress_bar=False,
    )
    nuts_var = float(np.var(np.log(np.asarray(post.nonlinear["jitter"].value))))
    # The log-jitter posterior is skewed, so the Laplace width is only close.
    assert 0.25 < var / nuts_var < 4.0


def test_numpyro_accepts_periodic_sites(jitter_case):
    """The default angle priors are 2-D sites; numpyro takes their layout."""
    sampler, data, best = jitter_case
    m = sampler.inverse_mass_matrix(best, data)
    (sites,) = m
    assert m[sites].shape == (7, 7)  # 2 + 1 + 1 + 1 + 2: two periodic sites
    post = sampler.run(
        data,
        init_samples=best,
        key=jax.random.key(2),
        num_chains=1,
        num_warmup=20,
        num_samples=20,
        progress_bar=False,
        kernel_kwargs={
            "dense_mass": True,
            "inverse_mass_matrix": m,
            "adapt_mass_matrix": False,
        },
    )
    for name, q in post.nonlinear.items():
        assert np.isfinite(np.asarray(q.value)).all(), name
