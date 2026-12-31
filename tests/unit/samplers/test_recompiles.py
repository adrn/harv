"""``RejectionSampler`` reuses its compiled code across datasets (spec §Algorithm)."""

import dataclasses
from typing import Any

import jax
import jax.random as jr
import numpy as np
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv.models as hm
from harv.data import AlongScanAstrometryData, RVData, SourceData
from harv.distributions import QD
from harv.models._helpers import _evaluate_nonlinear_log_prior, _padded_size
from harv.models.extensions import PerspectiveAcceleration
from harv.samplers import RejectionSampler, rejection
from harv.samplers.rejection import _subsample_indices
from harv.simulate import simulate_gaia_epoch_astrometry, simulate_rv_sb1_data

KEY = jr.key(0)
PERIODS = {"period_min": Q(2.0, "day"), "period_max": Q(1000.0, "day")}
ASTRO_SCALES = {
    "sigma_a0": Q(0.02, "AU"),
    "sigma_parallax": Q(50.0, "mas"),
    "sigma_pos": Q(100.0, "mas"),
    "sigma_vtan": Q(100.0, "km/s"),
    "scale_parallax": Q(10.0, "mas"),
}


def _rv(seed: int) -> RVData:
    return simulate_rv_sb1_data(
        seed=seed,
        n_obs=8,
        period=Q(30.0, "day"),
        rv_semiamp=Q(2.0, "km/s"),
        rv_err=Q(2.0, "km/s"),
    )[0]


def _astro(seed: int) -> AlongScanAstrometryData:
    return simulate_gaia_epoch_astrometry(
        seed=seed,
        n_obs=30,
        period=Q(400.0, "day"),
        semi_major_axis=Q(0.05, "mas"),
        parallax=Q(10.0, "mas"),
        al_error=Q(0.1, "mas"),
    )[0]


def _rv_sampler() -> RejectionSampler:
    prior = hm.StandardRV().default_prior(
        **PERIODS, sigma_K0=Q(5.0, "km/s"), sigma_v0=Q(5.0, "km/s")
    )
    return RejectionSampler(prior, hm.RVModel(), batch_size=250)


def _astro_sampler(**kwargs: Any) -> RejectionSampler:
    ti = hm.ThieleInnesAstrometry(**kwargs)
    return RejectionSampler(
        ti.default_prior(**PERIODS, **ASTRO_SCALES),
        hm.AlongScanAstrometryModel(parameterization=ti),
        batch_size=100,
    )


def _run_rv(seed: int, **kwargs: Any) -> Any:
    return _rv_sampler().run(_rv(seed), key=KEY, n_prior_samples=1000, **kwargs)


def _run_rv_library(seed: int, **kwargs: Any) -> Any:
    sampler = _rv_sampler()
    library = sampler.prior.sample(1000, key=jr.key(1), model=sampler.model)
    return sampler.run_with_samples(_rv(seed), library, key=KEY, **kwargs)


def _run_astro(seed: int, **kwargs: Any) -> Any:
    return _astro_sampler().run(_astro(seed), key=KEY, n_prior_samples=200, **kwargs)


@pytest.mark.parametrize("cap", [None, 5])
@pytest.mark.parametrize(
    ("run", "seeds"),
    [(_run_rv, (4, 6)), (_run_rv_library, (6, 7)), (_run_astro, (0, 1))],
)
def test_new_accepted_count_does_not_recompile(run, seeds, cap, count_compiles):
    """Two datasets whose accepted counts differ, but round to the same size."""
    counts = [run(seed).n_samples for seed in seeds]
    assert counts[0] != counts[1]
    assert _padded_size(counts[0]) == _padded_size(counts[1])
    # These two options evaluate more, eagerly, on the accepted rows.
    kwargs = {"return_logprobs": True, "ignore_non_finite": True}
    jax.clear_caches()
    run(seeds[0], max_posterior_samples=cap, **kwargs)
    with count_compiles() as compiles:
        samples = run(seeds[1], max_posterior_samples=cap, **kwargs)
    assert compiles.count == 0
    assert samples.n_samples == (cap or counts[1])
    assert samples.ln_prior.shape == samples["period"].shape == (samples.n_samples,)


@pytest.mark.parametrize("run", [_run_rv, _run_rv_library])
def test_n_requested_samples_does_not_recompile(run, count_compiles):
    """Two datasets that accept 27-41 rows, all from the first chunk.

    The numbers differ, but merging them compiles for the same power of two.
    """
    kwargs = {"return_logprobs": True, "ignore_non_finite": True}
    jax.clear_caches()
    run(8, n_requested_samples=5, **kwargs)
    with count_compiles() as compiles:
        samples = run(9, n_requested_samples=5, **kwargs)
    assert compiles.count == 0
    assert samples.n_samples == 5


@pytest.mark.parametrize(
    "option", ["top_k", "max_posterior_samples", "n_requested_samples"]
)
def test_fixed_output_size_is_not_padded(option, monkeypatch):
    """No row is evaluated only to be dropped: its cost can dominate the run."""
    rows = []
    draw = RejectionSampler._vmap_conditional_linear

    def spy_draw(self, model, keys, *args: Any):
        rows.append(keys.shape[0])
        return draw(self, model, keys, *args)

    def spy_ln_prior(priors, samples):
        rows.append(samples["period"].shape[0])
        return _evaluate_nonlinear_log_prior(priors, samples)

    monkeypatch.setattr(RejectionSampler, "_vmap_conditional_linear", spy_draw)
    monkeypatch.setattr(rejection, "_evaluate_nonlinear_log_prior", spy_ln_prior)
    samples = _run_rv(4, return_logprobs=True, **{option: 5})
    assert samples.n_samples == 5
    assert rows == [5, 5]


def _joint_sampler() -> RejectionSampler:
    astro = hm.StandardAstrometry().default_prior(**PERIODS, **ASTRO_SCALES)
    linear = {f"astro.{name}": p for name, p in astro.linear_priors.items()}
    linear["rv.v_sys"] = QD(dist.Normal(0.0, 5.0), "km/s")
    model = hm.JointModel.for_rv_and_astrometry(
        components={"rv": hm.RVModel(), "astro": hm.AlongScanAstrometryModel()}
    )
    prior = hm.HarvPrior(astro.nonlinear_priors, linear)
    return RejectionSampler(prior, model, batch_size=100)


@pytest.mark.parametrize("library", [False, True])
@pytest.mark.parametrize("joint", [False, True])
def test_new_reference_does_not_recompile(joint, library, count_compiles):
    """Each source has its own ``reference``."""
    sampler = _joint_sampler() if joint else _astro_sampler()

    def run(seed: int) -> Any:
        data = dataclasses.replace(_astro(seed), reference=(10.0 + seed, 20.0))
        if joint:
            data = SourceData(astro=data, rv=_rv(seed))
        with count_compiles() as compiles:
            if library:
                rows = sampler.prior.sample(200, key=KEY, model=sampler.model)
                sampler.run_with_samples(data, rows, key=KEY, top_k=8)
            else:
                sampler.run(data, key=KEY, n_prior_samples=200, top_k=8)
        return compiles.count

    assert run(0) > 0
    assert run(1) == 0


def test_corrected_data_still_refuse_perspective_acceleration():
    """The sampler drops ``reference`` only, not that the data were corrected."""
    ti = hm.ThieleInnesAstrometry()
    prior = ti.default_prior(
        **PERIODS, **ASTRO_SCALES, mu_r=QD(dist.Normal(0.0, 1e-6), "1/yr")
    )
    model = hm.AlongScanAstrometryModel(
        parameterization=ti, extensions=(PerspectiveAcceleration(),)
    )
    data = _astro(0).with_perspective_correction(Q(50.0, "km/s"), Q(10.0, "mas"))
    with pytest.raises(ValueError, match="already corrected"):
        RejectionSampler(prior, model, batch_size=100).run(
            data, key=KEY, n_prior_samples=100
        )


@pytest.mark.parametrize("n", [0, 1, 5, 13])
def test_padding_keeps_linear_draws(n: int):
    """Padded rows change neither the draws nor their number, down to no rows."""
    sampler = _rv_sampler()
    model, priors, data = sampler.model, sampler.prior.linear_priors, _rv(0)
    rows = {k: v[:n] for k, v in sampler.prior.sample_nonlinear(20, key=KEY).items()}
    got = sampler._sample_linear_parameters(
        model, KEY, rows, None, data, priors, n_samples=n, padded_size=16
    )
    assert {k: v.shape for k, v in got.items()} == dict.fromkeys(
        ("rv_semiamp", "v_sys"), (n,)
    )
    if n:
        want = sampler._vmap_conditional_linear(
            model, jr.split(KEY, n), rows, None, data, priors
        )
        for name, v in want.items():
            np.testing.assert_allclose(got[name].value, v, rtol=1e-12)


def test_padded_size():
    sizes = {0: 1, 1: 1, 2: 2, 3: 4, 4096: 4096, 4097: 8192, 8192: 8192, 8193: 12288}
    assert {n: _padded_size(n) for n in sizes} == sizes


def test_subsample_takes_typed_and_legacy_keys():
    """Distinct rows, the same ones for a legacy key of the same seed."""
    typed = _subsample_indices(jr.key(4), 50, 20)
    assert len(set(typed.tolist())) == 20
    assert typed.min() >= 0
    assert typed.max() < 50
    np.testing.assert_array_equal(typed, _subsample_indices(jr.PRNGKey(4), 50, 20))
    assert typed.tolist() != _subsample_indices(jr.key(5), 50, 20).tolist()
