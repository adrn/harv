"""NumpyroSampler.run: what it forwards to numpyro.

progress_bar, kernel_kwargs and mcmc_kwargs, and which init keys reach MCMC.run.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import numpyro.infer
import pytest
from numpyro.infer import NUTS
from unxt import Q
from unxt.quantity import AllowValue, ustrip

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


@pytest.mark.parametrize("as_dict", [False, True])
def test_inverse_mass_matrix_without_dense_mass_runs(setup, as_dict):
    """harv's periodic mass blocks must not conflict with the caller's matrix."""
    sampler, data, init = setup
    sites = ("arg_peri", "eccentricity", "period", "phase_peri")
    m = jnp.ones(6)  # the two periodic sites have two coordinates each
    post = sampler.run(
        data,
        init_samples=init,
        key=jax.random.key(1),
        kernel_kwargs={"inverse_mass_matrix": {sites: m} if as_dict else m},
        progress_bar=False,
        **TINY,
    )
    assert jnp.isfinite(post["period"].value).all()


def test_nonlinear_delta_prior_is_fixed_not_sampled():
    """The circular nuisance companion of docs/at-scale.md, under NUTS."""
    t = jnp.linspace(0.0, 300.0, 20)
    data = harv.RVData(
        time=Q(t, "day"),
        rv=Q(5.0 * jnp.sin(2 * jnp.pi * t / 100.0), "km/s"),
        rv_err=Q(jnp.full(20, 0.5), "km/s"),
    )
    nuisance = hm.KeplerianCompanion(hm.ThieleInnesRV(), name="b")
    ext_priors, linear_b = nuisance.default_prior(
        period_min=Q(300.0, "day"),
        period_max=Q(3000.0, "day"),
        sigma_K0=Q(10.0, "km/s"),
        eccentricity=dist.Delta(0.0),
        phase_peri=dist.Delta(0.0),
    )
    base = hm.ThieleInnesRV().default_prior(
        period_min=Q(50.0, "day"),
        period_max=Q(200.0, "day"),
        sigma_K0=Q(10.0, "km/s"),
        sigma_v0=Q(10.0, "km/s"),
    )
    prior = harv.HarvPrior(
        nonlinear_priors=base.nonlinear_priors,
        linear_priors={**base.linear_priors, **linear_b},
        extension_priors=ext_priors,
    )
    model = harv.RVModel(parameterization=hm.ThieleInnesRV(), extensions=(nuisance,))
    init = harv.RejectionSampler(prior, model, batch_size=2000).run(
        data, key=jax.random.key(0), n_prior_samples=10_000, top_k=1
    )
    sampler = harv.NumpyroSampler(prior, model)
    best = sampler.optimize(init, data, key=jax.random.key(1))
    post = sampler.run(
        data,
        init_samples=best,
        key=jax.random.key(2),
        num_chains=1,
        num_warmup=50,
        num_samples=20,
        progress_bar=False,
    )
    for s in (best, post):
        for name in ("eccentricity_b", "phase_peri_b"):
            assert s[name].shape == (s.n_samples,)
            assert (jnp.asarray(ustrip(AllowValue, "", s[name])) == 0.0).all()
        assert jnp.isfinite(s["rv_kcosw_b"].value).all()
    assert jnp.unique(post["period"].value).size > 10  # the chain moves
    (sites,) = sampler.inverse_mass_matrix(best, data)
    assert "eccentricity_b" not in sites


@pytest.mark.parametrize("method", ["run", "optimize"])
def test_all_delta_model_points_to_the_rejection_sampler(setup, method):
    """With every nonlinear parameter fixed there is nothing for NUTS to move."""
    _, data, _ = setup
    prior = hm.ThieleInnesRV().default_prior(
        period=harv.QD(dist.Delta(100.0), "day"),
        eccentricity=dist.Delta(0.0),
        phase_peri=dist.Delta(0.0),
        sigma_K0=Q(10.0, "km/s"),
        sigma_v0=Q(10.0, "km/s"),
    )
    model = harv.RVModel(parameterization=hm.ThieleInnesRV())
    init = harv.RejectionSampler(prior, model, batch_size=100).run(
        data, key=jax.random.key(0), n_prior_samples=100, top_k=1
    )
    sampler = harv.NumpyroSampler(prior, model)
    call = {
        "run": partial(sampler.run, data, init_samples=init, **TINY),
        "optimize": partial(sampler.optimize, init, data),
    }[method]
    with pytest.raises(ValueError, match="no parameters to sample"):
        call(key=jax.random.key(1))


def _rv_prior(nonlinear=None, linear=None):
    """StandardRV's default prior with some entries replaced."""
    base = hm.StandardRV().default_prior(
        period_min=Q(50.0, "day"),
        period_max=Q(200.0, "day"),
        sigma_K0=Q(10.0, "km/s"),
        sigma_v0=Q(10.0, "km/s"),
    )
    return harv.HarvPrior(
        nonlinear_priors={**base.nonlinear_priors, **(nonlinear or {})},
        linear_priors={**base.linear_priors, **(linear or {})},
    )


ALL_FIXED = {
    "period": harv.QD(dist.Delta(100.0), "day"),
    "arg_peri": dist.Delta(0.3),
    **harv.joint(("eccentricity", "phase_peri"), dist.Delta(jnp.zeros(2), event_dim=1)),
}
LINEAR_FIXED = {
    "rv_semiamp": harv.QD(dist.Delta(5000.0), "m/s"),  # not the model's km/s
    "v_sys": harv.QD(dist.Delta(1.0), "km/s"),
}


def _init(prior, data):
    return harv.RejectionSampler(prior, harv.RVModel(), batch_size=2000).run(
        data, key=jax.random.key(0), n_prior_samples=4000, top_k=1
    )


@pytest.mark.parametrize(
    "delta",
    [
        dist.Delta(jnp.array([0.1, 0.2]), event_dim=1),
        dist.Delta(jnp.array([0.1, 0.2])).to_event(1),
    ],
    ids=["event_dim", "to_event"],
)
def test_joint_delta_prior_is_fixed_not_sampled(setup, delta):
    """A joint Delta fixes each of its names, as a scalar one does."""
    _, data, _ = setup
    prior = _rv_prior(harv.joint(("eccentricity", "phase_peri"), delta))
    init = _init(prior, data)
    sampler = harv.NumpyroSampler(prior, harv.RVModel())
    best = sampler.optimize(init, data, key=jax.random.key(1))
    (sites,) = sampler.inverse_mass_matrix(best, data)
    assert set(sites) == {"period", "arg_peri"}
    post = sampler.run(
        data, init_samples=best, key=jax.random.key(2), progress_bar=False, **TINY
    )
    for s in (best, post):
        for name, value in (("eccentricity", 0.1), ("phase_peri", 0.2)):
            assert s[name].shape == (s.n_samples,)
            assert (jnp.asarray(ustrip(AllowValue, "", s[name])) == value).all()


@pytest.mark.parametrize("path", ["explicit", "full", "extra_model", "optimize"])
def test_fixed_linear_delta_is_not_a_sample_site(setup, path):
    """A Delta linear prior that is not marginalized is fixed on every path."""
    _, data, _ = setup
    prior = _rv_prior(linear={"v_sys": LINEAR_FIXED["v_sys"]})
    init = _init(prior, data)
    names = None if path == "full" else ()
    sampler = harv.NumpyroSampler(prior, harv.RVModel(), marginalized_names=names)
    if path == "optimize":
        post = sampler.optimize(init, data, key=jax.random.key(1))
        (sites,) = sampler.inverse_mass_matrix(post, data)
        assert "v_sys" not in sites
        assert "rv_semiamp" in sites
    else:
        kwargs = {}
        if path == "full":
            kwargs = {"marginalized": False}
        if path == "extra_model":
            kwargs = {
                "extra_model": lambda _: {"rv_semiamp": jnp.asarray(5.0)},
                "extra_init_params": {},
            }
        post = sampler.run(
            data,
            init_samples=init,
            key=jax.random.key(1),
            progress_bar=False,
            **kwargs,
            **TINY,
        )
    assert (post["v_sys"].to("km/s").value == 1.0).all()
    assert jnp.isfinite(post["rv_semiamp"].value).all()


@pytest.mark.parametrize("path", ["explicit", "full", "extra_model", "optimize"])
def test_all_fixed_model_is_refused_on_every_path(setup, path):
    """Fixed linear parameters do not count as something for MCMC to move."""
    _, data, _ = setup
    prior = _rv_prior(ALL_FIXED, LINEAR_FIXED)
    init = _init(_rv_prior(ALL_FIXED), data)
    names = None if path == "full" else ()
    sampler = harv.NumpyroSampler(prior, harv.RVModel(), marginalized_names=names)
    call = partial(sampler.run, data, init_samples=init, **TINY)
    if path == "full":
        call = partial(call, marginalized=False)
    if path == "extra_model":
        call = partial(
            call,
            extra_model=lambda _: {"rv_semiamp": jnp.asarray(5.0)},
            extra_init_params={},
        )
    if path == "optimize":
        call = partial(sampler.optimize, init, data)
    with pytest.raises(ValueError, match="no parameters to sample"):
        call(key=jax.random.key(1))


def test_fixed_linear_delta_is_read_in_the_model_unit(setup):
    """5000 m/s fixes K at 5 km/s when it is not marginalized."""
    _, data, _ = setup
    prior = _rv_prior(linear={"rv_semiamp": LINEAR_FIXED["rv_semiamp"]})
    init = _init(prior, data)
    explicit, marginalized = (
        harv.NumpyroSampler(prior, harv.RVModel(), marginalized_names=names).optimize(
            init, data, key=jax.random.key(1)
        )
        for names in (("v_sys",), None)
    )
    assert jnp.allclose(explicit["rv_semiamp"].to("km/s").value, 5.0)
    # Fixing it through the marginalized path is the same model.
    assert jnp.allclose(explicit.ln_likelihood, marginalized.ln_likelihood, atol=1e-3)


def test_joint_model_samples_each_components_callable_prior(setup):
    """Two components' unmarginalized period-dependent K priors are two sites."""
    _, data, _ = setup
    base = _rv_prior()
    model = hm.JointModel(
        components={"a": harv.RVModel(), "b": harv.RVModel()},
        shared_params=tuple(base.nonlinear_priors),
    )
    prior = harv.HarvPrior(
        nonlinear_priors=base.nonlinear_priors,
        linear_priors={
            f"{c}.{n}": d for c in "ab" for n, d in base.linear_priors.items()
        },
    )
    both = harv.SourceData(a=data, b=data)
    init = harv.RejectionSampler(prior, model, batch_size=2000).run(
        both, key=jax.random.key(0), n_prior_samples=4000, top_k=1
    )
    sampler = harv.NumpyroSampler(
        prior, model, marginalized_names=("a.v_sys", "b.v_sys")
    )
    post = sampler.run(
        both, init_samples=init, key=jax.random.key(1), progress_bar=False, **TINY
    )
    for c in "ab":
        assert jnp.isfinite(post[f"{c}.rv_semiamp"].value).all()
