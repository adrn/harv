"""NumpyroSampler.run: what it forwards to numpyro.

progress_bar, kernel_kwargs and mcmc_kwargs, and which init keys reach MCMC.run.
"""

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
from harv.samplers.numpyro import _latent_sites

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


def _toy_model() -> None:
    a = numpyro.sample("a", dist.Normal(0.0, 1.0))
    numpyro.sample("b", dist.HalfNormal(1.0))
    numpyro.deterministic("c", 2.0 * a)
    numpyro.factor("f", -(a**2))
    numpyro.sample("y", dist.Normal(a, 1.0), obs=0.5)


def test_latent_sites_keeps_only_unobserved_sample_sites():
    assert set(_latent_sites(_toy_model)) == {"a", "b"}


def test_latent_sites_of_a_model_with_none_is_empty():
    def null_model() -> None:
        numpyro.factor("ln_lik", -1.0)
        numpyro.sample("y", dist.Normal(0.0, 1.0), obs=0.5)

    assert _latent_sites(null_model) == {}


@pytest.fixture
def init_keys(monkeypatch):
    """Record the init_params keys NumpyroSampler.run hands to MCMC.run."""
    seen: dict[str, list[str]] = {}
    real_run = numpyro.infer.MCMC.run

    def run_spy(self, rng_key, *args, init_params=None, **kw):  # noqa: ANN002, ANN003
        seen["keys"] = sorted(init_params)
        return real_run(self, rng_key, *args, init_params=init_params, **kw)

    monkeypatch.setattr(numpyro.infer.MCMC, "run", run_spy)
    return seen


def test_run_inits_only_the_model_sites(setup, init_keys):
    """With every linear parameter marginalized, numpyro gets no linear inits.

    numpyro keeps any init key as a coordinate, so a marginalized name became a
    flat dimension that never U-turns and every NUTS tree ran to max depth.
    """
    sampler, data, init = setup
    sampler.run(
        data, init_samples=init, key=jax.random.key(1), progress_bar=False, **TINY
    )
    assert init_keys["keys"] == ["arg_peri", "eccentricity", "period", "phase_peri"]


def _fix_rv_semiamp(pars: dict) -> dict:
    return {"rv_semiamp": numpyro.sample("K_scale", dist.HalfNormal(10.0))}


def test_run_drops_inits_extra_model_fixes(setup, init_keys):
    """A linear parameter extra_model fixes is a deterministic site, not a coordinate.

    With marginalized=False every linear parameter has an init value, but the one
    extra_model fixes is no sample site, so it must not reach numpyro.
    """
    sampler, data, init = setup
    sampler.run(
        data,
        init_samples=init,
        key=jax.random.key(2),
        marginalized=False,
        extra_model=_fix_rv_semiamp,
        extra_init_params={"K_scale": jnp.asarray(5.0)},
        progress_bar=False,
        **TINY,
    )
    assert "rv_semiamp" not in init_keys["keys"]
    assert {"K_scale", "v_sys"} <= set(init_keys["keys"])


def test_extra_init_params_for_no_site_raises(setup):
    """A user init value that no sample site takes is an error, not dropped."""
    sampler, data, init = setup
    with pytest.raises(ValueError, match=r"\['m2'\], which are not sample sites"):
        sampler.run(
            data,
            init_samples=init,
            key=jax.random.key(3),
            extra_model=_fix_rv_semiamp,
            extra_init_params={"K_scale": jnp.asarray(5.0), "m2": jnp.asarray(1.0)},
            progress_bar=False,
            **TINY,
        )
