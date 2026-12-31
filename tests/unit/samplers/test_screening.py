"""``skip_negligible_samples`` changes a run's cost, not its result (spec §Algorithm).

The library sizes and samplers repeat across tests so that they share compiled code.
"""

import dataclasses
import functools
from pathlib import Path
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
from harv.models.extensions import KeplerianCompanion
from harv.samplers import RejectionSampler, Samples, make_prior_cache, rejection
from harv.simulate import simulate_gaia_epoch_astrometry, simulate_rv_sb1_data

KEY = jr.key(0)
N = 8192
BATCH = 4096
FIRST_PASS = 1024
PERIODS = {"period_min": Q(200.0, "day"), "period_max": Q(800.0, "day")}
ORBIT = {"period": Q(400.0, "day"), "eccentricity": 0.2}
ASTRO_SCALES = {
    "sigma_parallax": Q(50.0, "mas"),
    "sigma_pos": Q(100.0, "mas"),
    "sigma_vtan": Q(100.0, "km/s"),
    "scale_parallax": Q(10.0, "mas"),
}
TI = hm.ThieleInnesAstrometry()
TI_RV = hm.ThieleInnesRV()


@functools.cache
def _astro(seed: int = 0, a0: float = 0.5) -> AlongScanAstrometryData:
    return simulate_gaia_epoch_astrometry(
        seed=seed,
        n_obs=30,
        **ORBIT,
        semi_major_axis=Q(a0, "mas"),
        parallax=Q(10.0, "mas"),
        al_error=Q(0.1, "mas"),
    )[0]


@functools.cache
def _rv(seed: int = 0) -> RVData:
    return simulate_rv_sb1_data(
        seed=seed,
        n_obs=12,
        baseline=Q(900.0, "day"),
        **ORBIT,
        rv_semiamp=Q(6.0, "km/s"),
        rv_err=Q(1.0, "km/s"),
    )[0]


def _astro_prior(**kwargs: Any) -> hm.HarvPrior:
    scales = {"sigma_a0": Q(0.02, "AU"), **ASTRO_SCALES, **kwargs}
    return TI.default_prior(**PERIODS, **scales)


def _rv_prior() -> hm.HarvPrior:
    return TI_RV.default_prior(
        **PERIODS, sigma_K0=Q(5.0, "km/s"), sigma_v0=Q(5.0, "km/s")
    )


def _astro_case() -> tuple[Any, ...]:
    return _astro_prior(), hm.AlongScanAstrometryModel(parameterization=TI), _astro()


def _rv_case() -> tuple[Any, ...]:
    return _rv_prior(), hm.RVModel(parameterization=TI_RV), _rv()


def _companion_case() -> tuple[Any, ...]:
    ext = KeplerianCompanion(TI, name="b")
    ext_priors, linear = ext.default_prior(
        period_min=Q(100.0, "day"),
        period_max=Q(150.0, "day"),
        sigma_a0=Q(0.005, "AU"),
        sigma_parallax=Q(50.0, "mas"),
        scale_parallax=Q(10.0, "mas"),
    )
    prior = _astro_prior()
    prior = hm.HarvPrior(
        prior.nonlinear_priors, {**prior.linear_priors, **linear}, ext_priors
    )
    model = hm.AlongScanAstrometryModel(parameterization=TI, extensions=(ext,))
    return prior, model, _astro()


def _joint_case() -> tuple[Any, ...]:
    astro, rv = _astro_prior(), _rv_prior()
    linear = {f"astro.{k}": p for k, p in astro.linear_priors.items()}
    linear |= {f"rv.{k}": p for k, p in rv.linear_priors.items()}
    model = hm.JointModel(
        components={
            "rv": hm.RVModel(parameterization=TI_RV),
            "astro": hm.AlongScanAstrometryModel(parameterization=TI),
        },
        shared_params=("period", "eccentricity", "phase_peri"),
    )
    data = SourceData(rv=_rv(), astro=_astro())
    return hm.HarvPrior(astro.nonlinear_priors, linear), model, data


CASES = {
    "astrometry": _astro_case,
    "rv": _rv_case,
    "two_companions": _companion_case,
    "joint": _joint_case,
}


def _on_off(prior: Any, model: Any, **fields: Any) -> tuple[RejectionSampler, ...]:
    """The same sampler with ``skip_negligible_samples`` on and off."""
    return tuple(
        RejectionSampler(
            prior, model, **{"batch_size": BATCH, **fields}, skip_negligible_samples=on
        )
        for on in (True, False)
    )


def _run(sampler: RejectionSampler, data: Any, library: Any, **kwargs: Any) -> Samples:
    """One run with all it can report, on fresh draws, a library or a cache file."""
    kwargs |= {"key": KEY, "return_logprobs": True, "return_evidence_stats": True}
    if library is None:
        return sampler.run(data, **{"n_prior_samples": N, **kwargs})
    return sampler.run_with_samples(data, library, **kwargs)


def _assert_same(on: Samples, off: Samples) -> None:
    """The same rows and draws, and equal likelihoods and evidence statistics."""
    assert on.n_samples == off.n_samples
    for name in (*off.nonlinear, *off.linear):
        np.testing.assert_allclose(on[name].value, off[name].value, rtol=1e-12)
    # The two compile the likelihood separately. On x86 they round differently, by
    # 2e-10 nats here (one ulp of a sum near 1e6).
    np.testing.assert_allclose(on.ln_likelihood, off.ln_likelihood, rtol=0, atol=1e-8)
    assert on.metadata.keys() == off.metadata.keys()
    assert on.metadata["n_prior_samples"] == off.metadata["n_prior_samples"]
    for name, value in off.metadata.items():
        if isinstance(value, str):  # newer pytest cannot approximate these
            assert on.metadata[name] == value
        else:
            assert on.metadata[name] == pytest.approx(value, rel=1e-8, abs=1e-8), name


@pytest.fixture
def exact_rows(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Sizes of the exact evaluations made outside ``run``'s own compiled loop."""
    sizes: list[int] = []

    def spy(name: str, i_rows: int) -> None:
        method = getattr(RejectionSampler, name)

        def wrapped(self: RejectionSampler, *args: Any, **kwargs: Any) -> Any:
            column = next(iter(args[i_rows].values()))
            if not kwargs.get("upper_bound") and not isinstance(
                column, jax.core.Tracer
            ):
                sizes.append(column.shape[0])
            return method(self, *args, **kwargs)

        monkeypatch.setattr(RejectionSampler, name, wrapped)

    spy("_evaluate_log_likelihoods_one_batch", 1)
    spy("_evaluate_flat", 1)
    return sizes


@pytest.mark.parametrize("case", CASES)
def test_matches_unscreened(case: str, tmp_path: Path, exact_rows: list[int]):
    """Every path accepts the same rows and reports the same evidence."""
    prior, model, data = CASES[case]()
    library = prior.sample(N, key=jr.key(1), model=model)
    cache = tmp_path / "cache.h5"
    make_prior_cache(prior, model, N, cache, key=jr.key(1))
    on, off = _on_off(prior, model, max_samples_in_memory=BATCH)
    for source, kwargs in (
        (None, {"n_prior_samples": BATCH}),
        (None, {}),  # two chunks
        (None, {"n_requested_samples": 2}),
        (library, {}),
        (cache, {}),
    ):
        exact_rows.clear()
        got = _run(on, data, source, **kwargs)
        assert set(exact_rows) == {FIRST_PASS}  # skipped rows, in every chunk
        want = _run(off, data, source, **kwargs)
        assert want.n_samples > 1
        _assert_same(got, want)


@pytest.mark.parametrize("top_k", [16, 1024, 3000, 5000])
def test_top_k_matches_unscreened(top_k: int, exact_rows: list[int]):
    """The ``top_k`` best rows are all evaluated, however small their weights."""
    prior, model, data = _astro_case()
    library = prior.sample(N, key=jr.key(1), model=model)
    on, off = _on_off(prior, model)
    got = _run(on, data, library, top_k=top_k)
    # Screening cannot save anything if top_k is more than half the rows.
    assert exact_rows[0] == (FIRST_PASS if top_k < N / 2 else N)
    want = _run(off, data, library, top_k=top_k)
    assert np.isfinite(want.ln_likelihood).all()
    _assert_same(got, want)


def _with_nan_periods(library: Samples, rows: slice) -> Samples:
    period = library["period"].value.at[rows].set(np.nan)
    nonlinear = {**library.nonlinear, "period": Q(period, "day")}
    return dataclasses.replace(library, nonlinear=nonlinear)


@pytest.mark.filterwarnings("ignore:Out-of-support")
def test_top_k_with_too_few_finite_rows(exact_rows: list[int]):
    """The rest of the ``top_k`` rows are the first non-finite ones."""
    prior, model, data = _astro_case()
    library = prior.sample(N, key=jr.key(1), model=model)
    library = _with_nan_periods(library, slice(10, None))
    on, off = _on_off(prior, model, min_evidence_ess=0.0)
    kwargs = {"top_k": 16, "ignore_non_finite": True}
    got = _run(on, data, library, **kwargs)
    assert exact_rows == [FIRST_PASS, N]
    want = _run(off, data, library, **kwargs)
    assert np.isfinite(want.ln_likelihood).sum() == 10
    _assert_same(got, want)


def test_nan_row_is_not_screened_away(exact_rows: list[int]):
    """It makes the run accept nothing, unless ``ignore_non_finite`` drops it."""
    prior, model, data = _astro_case()
    # Short, because on CPU jnp.max can lose a NaN in an array of thousands of rows.
    library = prior.sample(1000, key=jr.key(1), model=model)
    library = _with_nan_periods(library, slice(17, 18))
    on, off = _on_off(prior, model, batch_size=250, min_evidence_ess=0.0)
    for ignore in (True, False):
        exact_rows.clear()
        got, want = (
            s.run_with_samples(data, library, key=KEY, ignore_non_finite=ignore)
            for s in (on, off)
        )
        assert set(exact_rows) == {250, 1000}  # on, then off
        assert got.n_samples == want.n_samples
        assert (want.n_samples > 1) == ignore


def test_falls_back_when_nothing_can_be_skipped(exact_rows: list[int]):
    """Without a signal no row is negligible: the first pass is the only extra cost."""
    prior, model, _ = _astro_case()
    data = _astro(a0=1e-6)
    on, off = _on_off(prior, model)
    got = _run(on, data, None)
    assert exact_rows == [FIRST_PASS, N]
    _assert_same(got, _run(off, data, None))


def test_screening_skips_most_rows(exact_rows: list[int]):
    """A detected orbit: the exact rule runs on under 5% of the rows, not on none."""
    prior, model, _ = _astro_case()
    sampler = _on_off(prior, model, min_evidence_ess=0.0)[0]
    n = 100_000
    sampler.run(_astro(a0=2.0), key=KEY, n_prior_samples=n)
    assert set(exact_rows) == {FIRST_PASS}
    assert FIRST_PASS < sum(exact_rows) < FIRST_PASS + 0.05 * n


def test_second_run_compiles_nothing(count_compiles: Any, exact_rows: list[int]):
    """However many rows the second dataset keeps."""
    prior, model, _ = _astro_case()
    sampler = _on_off(prior, model)[0]
    kept = []
    for a0 in (0.5, 0.4):
        exact_rows.clear()
        with count_compiles() as compiles:
            _run(sampler, _astro(a0=a0), None, top_k=16)
        kept.append(len(exact_rows))
    assert kept[0] != kept[1]
    assert compiles.count == 0


def test_errors_of_the_exact_rule_are_kept():
    """The bound accepts reference priors that the exact rule refuses."""
    prior, model, data = _astro_case()
    linear = {f"ti_{c}": QD(dist.Normal(0.0, 1.0), "mas") for c in "ABFG"}
    linear["ti_A"] = QD(dist.Normal(0.0, 2.0), "mas")
    prior = hm.HarvPrior(prior.nonlinear_priors, {**prior.linear_priors, **linear})
    for sampler in _on_off(prior, model):
        with pytest.raises(RuntimeError, match="priors of one scale"):
            _run(sampler, data, None)


def test_switch_off_never_calls_the_bound(monkeypatch: pytest.MonkeyPatch):
    def refuse(*_: Any) -> None:
        raise RuntimeError("asked for a bound")

    monkeypatch.setattr(hm.ThieleInnesRV, "linear_log_prior_correction_bound", refuse)
    jax.clear_caches()  # a compiled run would not call the hook again
    prior, model, data = _rv_case()
    on, off = _on_off(prior, model)
    assert _run(off, data, None).n_samples > 1
    with pytest.raises(RuntimeError, match="asked for a bound"):
        _run(on, data, None)


def test_nothing_sampled_is_not_screened(monkeypatch: pytest.MonkeyPatch):
    """Its one likelihood is exact, even if the model had something to skip."""
    monkeypatch.setattr(rejection, "_integrates_correction", lambda _: True)
    rv = hm.StandardRV().default_prior(
        **PERIODS, sigma_K0=Q(5.0, "km/s"), sigma_v0=Q(5.0, "km/s")
    )
    null, prior = hm.null_model(hm.RVModel(), rv)
    samples = _run(_on_off(prior, null)[0], _rv(), None)
    expected = float(null.log_prob({}, _rv(), linear_priors=prior.linear_priors))
    assert samples.metadata["ln_Z_int"] == pytest.approx(expected, rel=1e-12)
