"""NumpyroSampler.run forwards progress_bar, kernel_kwargs and mcmc_kwargs."""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import numpyro.infer
import pytest
from numpyro.infer import NUTS
from unxt import Q

import harv
import harv.models as hm

TINY = {"num_chains": 1, "num_warmup": 5, "num_samples": 10}


@pytest.fixture(scope="module")
def setup():
    t = jnp.linspace(0.0, 300.0, 12)
    data = harv.RVData(
        time=Q(t, "day"),
        rv=Q(5.0 * jnp.sin(2 * jnp.pi * t / 100.0), "km/s"),
        rv_err=Q(jnp.full(12, 0.5), "km/s"),
    )
    prior = hm.StandardRV().default_prior(
        period_min=Q(50.0, "day"),
        period_max=Q(200.0, "day"),
        sigma_K0=Q(10.0, "km/s"),
        sigma_v0=Q(10.0, "km/s"),
    )
    init = harv.RejectionSampler(prior, harv.RVModel()).run(
        data, key=jax.random.key(0), n_prior_samples=2000, top_k=1
    )
    return harv.NumpyroSampler(prior, harv.RVModel()), data, init


def test_kwargs_reach_kernel_and_mcmc(setup, monkeypatch):
    sampler, data, init = setup
    seen = {}

    def kernel_spy(model, **kw: float):
        seen["kernel"] = kw
        return NUTS(model, **kw)

    real_mcmc = numpyro.infer.MCMC

    def mcmc_spy(*args, **kw):  # noqa: ANN002, ANN003
        seen["mcmc"] = kw
        return real_mcmc(*args, **kw)

    monkeypatch.setattr(numpyro.infer, "MCMC", mcmc_spy)
    post = sampler.run(
        data,
        init_samples=init,
        key=jax.random.key(1),
        kernel=kernel_spy,
        kernel_kwargs={"target_accept_prob": 0.9},
        mcmc_kwargs={"thinning": 2},
        progress_bar=False,
        **TINY,
    )
    assert seen["kernel"] == {"target_accept_prob": 0.9}
    assert seen["mcmc"]["progress_bar"] is False
    assert seen["mcmc"]["thinning"] == 2
    assert post.n_samples == 5  # thinning took effect


def test_duplicate_kwarg_raises(setup):
    sampler, data, init = setup
    with pytest.raises(TypeError, match="progress_bar"):
        sampler.run(
            data,
            init_samples=init,
            key=jax.random.key(1),
            mcmc_kwargs={"progress_bar": False},
            **TINY,
        )


def test_run_inits_only_the_model_sites(setup, monkeypatch):
    """With every linear parameter marginalized, numpyro gets no linear inits.

    numpyro keeps any init key as a coordinate, so a marginalized name became a
    flat dimension that never U-turns and every NUTS tree ran to max depth.
    """
    sampler, data, init = setup
    seen = {}
    real_run = numpyro.infer.MCMC.run

    def run_spy(self, rng_key, *args, init_params=None, **kw):  # noqa: ANN002, ANN003
        seen["keys"] = sorted(init_params)
        return real_run(self, rng_key, *args, init_params=init_params, **kw)

    monkeypatch.setattr(numpyro.infer.MCMC, "run", run_spy)
    sampler.run(
        data, init_samples=init, key=jax.random.key(1), progress_bar=False, **TINY
    )
    assert seen["keys"] == ["arg_peri", "eccentricity", "period", "phase_peri"]


def test_run_drops_inits_extra_model_fixes(setup, monkeypatch):
    """A linear parameter extra_model fixes is a deterministic site, not a coordinate.

    With marginalized=False every linear parameter has an init value, but the one
    extra_model fixes is no sample site, so it must not reach numpyro.
    """
    sampler, data, init = setup
    seen = {}
    real_run = numpyro.infer.MCMC.run

    def run_spy(self, rng_key, *args, init_params=None, **kw):  # noqa: ANN002, ANN003
        seen["keys"] = sorted(init_params)
        return real_run(self, rng_key, *args, init_params=init_params, **kw)

    def extra_model(pars: dict) -> dict:
        return {"rv_semiamp": numpyro.sample("K_scale", dist.HalfNormal(10.0))}

    monkeypatch.setattr(numpyro.infer.MCMC, "run", run_spy)
    sampler.run(
        data,
        init_samples=init,
        key=jax.random.key(2),
        marginalized=False,
        extra_model=extra_model,
        extra_init_params={"K_scale": jnp.asarray(5.0)},
        progress_bar=False,
        **TINY,
    )
    assert "rv_semiamp" not in seen["keys"]
    assert {"K_scale", "v_sys"} <= set(seen["keys"])
