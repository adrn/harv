"""``periodogram`` reuses its compiled kernel across calls of the same shapes."""

import dataclasses
import gc
import weakref
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv.models as hm
import harv.periodogram as hp
from harv.distributions import QD
from harv.periodogram import core
from harv.simulate import simulate_gaia_epoch_astrometry, simulate_rv_sb1_data

GRID = hp.frequency_grid(
    time_span=Q(1000.0, "day"), period_min=Q(20.0, "day"), n_grid=32
)
PERIODS = {"period_min": Q(1.0, "day"), "period_max": Q(5000.0, "day")}


def _rv(seed: int) -> Any:
    return simulate_rv_sb1_data(seed=seed, n_obs=20, period=Q(37.0, "day"))[0]


def _astrometry(seed: int) -> Any:
    return simulate_gaia_epoch_astrometry(
        seed=seed, n_obs=40, period=Q(100.0, "day"), parallax=Q(20.0, "mas")
    )[0]


def _rv_prior(**kwargs: Any) -> Any:
    if "v_sys" not in kwargs:
        kwargs["sigma_v0"] = Q(50.0, "km/s")
    return hm.FourierRV(n_terms=1).default_prior(**PERIODS, **kwargs)


def _astrometry_prior(**kwargs: Any) -> Any:
    return hm.FourierAstrometry(n_terms=1).default_prior(
        **PERIODS,
        sigma_pos=Q(500.0, "mas"),
        sigma_pm=Q(500.0, "mas/yr"),
        sigma_parallax=Q(500.0, "mas"),
        **kwargs,
    )


# Each case builds its arguments anew, as a loop over sources does.
CASES = {
    "rv-marginal": (_rv, lambda: {"prior": _rv_prior(sigma_amp=Q(30.0, "km/s"))}),
    "rv-profile": (_rv, lambda: {"prior": False}),
    "astrometry-marginal": (
        _astrometry,
        lambda: {"prior": _astrometry_prior(sigma_amp=Q(20.0, "mas"))},
    ),
    "astrometry-profile": (_astrometry, lambda: {"prior": False}),
    "callable-prior-params": (
        _astrometry,
        lambda: {
            "prior": _astrometry_prior(sigma_a0=Q(0.1, "AU"), period_ref=Q(1.0, "yr")),
            "prior_params": {"parallax": Q(20.0, "mas")},
        },
    ),
    # A callable prior on a base column: the base model is scanned too.
    "callable-base-prior": (
        _rv,
        lambda: {
            "prior": _rv_prior(
                sigma_amp=Q(30.0, "km/s"),
                v_sys=hm.PeriodDependentKPrior(
                    sigma_K0=Q(5.0, "km/s"), period_ref=Q(1.0, "yr")
                ),
            )
        },
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_repeat_scan_does_not_recompile(case, count_compiles):
    simulate, kwargs = CASES[case]
    first, other = simulate(1), simulate(2)
    hp.periodogram(first, GRID, n_terms=1, **kwargs())
    with count_compiles() as same_data:
        hp.periodogram(first, GRID, n_terms=1, **kwargs())
    with count_compiles() as new_data:
        hp.periodogram(other, GRID, n_terms=1, **kwargs())
    assert (same_data.count, new_data.count) == (0, 0)


def test_new_reference_does_not_recompile(count_compiles):
    """Every real source has its own ``reference``."""
    simulate, kwargs = CASES["astrometry-marginal"]
    first, other = (
        dataclasses.replace(simulate(seed), reference=(10.0 + seed, 20.0))
        for seed in (1, 2)
    )
    hp.periodogram(first, GRID, n_terms=1, **kwargs())
    with count_compiles() as compiles:
        hp.periodogram(other, GRID, n_terms=1, **kwargs())
    assert compiles.count == 0


@pytest.mark.parametrize("case", ["rv-marginal", "callable-base-prior"])
def test_grids_of_one_padded_size_share_a_kernel(case, count_compiles):
    """The default grid size follows the baseline, so it differs between sources."""
    simulate, kwargs = CASES[case]
    data = simulate(1)
    grid = hp.frequency_grid(
        time_span=Q(1000.0, "day"), period_min=Q(20.0, "day"), n_grid=64
    )
    whole = hp.periodogram(data, grid, n_terms=1, **kwargs())
    with count_compiles() as compiles:
        part = hp.periodogram(data, grid[:40], n_terms=1, **kwargs())
    assert "jit(scan_kernel)" not in compiles.names
    assert part.delta_ln_likelihood.shape == (40,)
    np.testing.assert_allclose(
        part.delta_ln_likelihood, whole.delta_ln_likelihood[:40], rtol=1e-12
    )
    base = jnp.broadcast_to(whole.ln_likelihood_base, 64)
    np.testing.assert_allclose(
        jnp.broadcast_to(part.ln_likelihood_base, 40), base[:40], rtol=1e-12
    )


def test_padding_under_user_transforms(monkeypatch):
    """A caller's ``jit`` compiles for the grid's own size, so nothing is padded."""
    sizes = []
    scan = core._scan_ln_likelihood

    def spy(model, dataset, linear_priors, p_vals, *args: Any):
        sizes.append(p_vals.shape[0])
        return scan(model, dataset, linear_priors, p_vals, *args)

    def run(data: Any) -> Any:
        return hp.periodogram(data, GRID[:20], prior=False).delta_ln_likelihood

    monkeypatch.setattr(core, "_scan_ln_likelihood", spy)
    data = _rv(1)
    want = run(data)
    np.testing.assert_allclose(jax.jit(run)(data), want, rtol=1e-10)
    stacked = jax.tree.map(lambda x: x[None], data)
    np.testing.assert_allclose(jax.vmap(run)(stacked)[0], want, rtol=1e-10)
    # One period for the base model, then the grid: eager, under jit, under vmap.
    assert sizes == [1, 32, 1, 20, 1, 32]


def test_kernels_of_discarded_functions_are_freed():
    """A loop that defines a prior function per call must not keep them all."""

    def scan() -> weakref.ref:
        def v_sys(params: dict[str, Any]) -> QD:
            return QD(dist.Normal(0.0, 50.0), "km/s")

        prior = _rv_prior(sigma_amp=Q(30.0, "km/s"), v_sys=v_sys)
        hp.periodogram(_rv(1), GRID, n_terms=1, prior=prior)
        return weakref.ref(v_sys)

    ref = scan()
    gc.collect()
    assert ref() is not None  # kept for reuse, by the bounded cache alone
    core._scan_kernel.cache_clear()
    gc.collect()
    assert ref() is None
    assert core._scan_kernel.cache_info().maxsize is not None


def _amplitude_prior(params: dict[str, Any]) -> QD:
    # The negative power fails on an integer array.
    return QD(dist.Normal(0.0, 1 / params["scale"] ** -1), "km/s")


@pytest.mark.parametrize("number", [float, int])
def test_new_python_numbers_do_not_recompile(number, count_compiles):
    """New Python numbers in the priors, ``prior_params`` and ``fixed_params``.

    The results differ, so the new values are used rather than the first ones.
    """
    data = _rv(1)

    def run(jitter: float = 1, scale: float = 10, sigma_v0: float = 50) -> Any:
        result = hp.periodogram(
            data,
            GRID,
            prior=_rv_prior(
                cos_amp_1=_amplitude_prior,
                sin_amp_1=_amplitude_prior,
                v_sys=QD(dist.Normal(0.0, number(sigma_v0)), "km/s"),
            ),
            n_terms=1,
            extensions=(hm.Jitter("km/s"),),
            fixed_params={"jitter": number(jitter)},
            prior_params={"scale": number(scale)},
        )
        return result.delta_ln_likelihood + result.ln_likelihood_base

    first = run()
    with count_compiles() as again:
        others = run(jitter=2), run(scale=20), run(sigma_v0=5)
    assert again.count == 0
    assert not any((first == other).any() for other in others)
