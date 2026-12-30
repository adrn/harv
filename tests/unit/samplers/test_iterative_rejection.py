"""Tests for ``n_requested_samples`` (spec §Iterative rejection).

Covers the doubling chunk schedule, stopping early with exactly the requested
count, the shortfall warning at the cap, agreement with a fixed-library run,
evidence statistics over the library drawn, the argument errors, both
``run_with_samples`` branches, reproducibility, and the null model.
"""

from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy.stats import ks_2samp
from unxt import Q

import harv.models as hm
from harv.models import RVModel
from harv.samplers import RejectionSampler, make_prior_cache
from harv.samplers.rejection import (
    _doubling_chunk_sizes,
    _prior_monte_carlo_evidence_stats,
)
from harv.simulate import simulate_rv_sb1_data

BATCH = 250


def _data():
    data, _ = simulate_rv_sb1_data(
        seed=1,
        n_obs=6,
        baseline=Q(200.0, "day"),
        period=Q(30.0, "day"),
        rv_semiamp=Q(5.0, "km/s"),
        rv_err=Q(2.0, "km/s"),
    )
    return data


def _prior() -> hm.HarvPrior:
    return hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
    )


def _sampler(cap: int | None = None, batch_size: int = BATCH) -> RejectionSampler:
    return RejectionSampler(
        _prior(), RVModel(), batch_size=batch_size, max_samples_in_memory=cap
    )


def _spy_draws(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, np.ndarray]]:
    """Record (size, ln L) of every chunk ``run`` draws."""
    calls: list[tuple[int, np.ndarray]] = []
    draw = RejectionSampler._sample_prior_and_evaluate_batched

    def spy(self, model, key, n, *args: object):
        rows, ll = draw(self, model, key, n, *args)
        calls.append((n, np.asarray(ll)))
        return rows, ll

    monkeypatch.setattr(RejectionSampler, "_sample_prior_and_evaluate_batched", spy)
    return calls


class TestSchedule:
    @pytest.mark.parametrize(
        ("n_total", "batch_size", "cap", "expected"),
        [
            (2000, 250, 1000, [250, 500, 1000, 250]),
            (100, 250, None, [100]),
            (3000, 1000, 3000, [1000, 2000]),
            # 2**20 rounded down to a multiple of the batch, not padded up.
            (
                3_100_000,
                100_000,
                None,
                [100_000, 200_000, 400_000, 800_000, 1_000_000, 600_000],
            ),
            # A batch above 2**20 is its own cap.
            (5_000_000, 2_000_000, None, [2_000_000, 2_000_000, 1_000_000]),
        ],
    )
    def test_sizes(self, n_total, batch_size, cap, expected):
        sizes = _doubling_chunk_sizes(n_total, batch_size, cap)
        assert sizes == expected
        assert sum(sizes) == n_total

    def test_run_draws_doubling_chunks(self, monkeypatch: pytest.MonkeyPatch):
        calls = _spy_draws(monkeypatch)
        # A request no library this size can meet, so every chunk is drawn.
        with pytest.warns(UserWarning, match="n_requested_samples=100000"):
            _sampler(cap=1000).run(
                _data(), key=jr.key(0), n_prior_samples=3100, n_requested_samples=10**5
            )
        assert [n for n, _ in calls] == [250, 500, 1000, 1000, 350]


class TestRun:
    def test_stops_early_with_exactly_n(self, monkeypatch: pytest.MonkeyPatch):
        calls = _spy_draws(monkeypatch)
        out = _sampler().run(
            _data(), key=jr.key(0), n_prior_samples=10**6, n_requested_samples=64
        )
        drawn = sum(n for n, _ in calls)
        assert out.n_samples == 64
        assert drawn < 10**6
        assert out.metadata["n_prior_samples"] == drawn
        assert type(out.metadata["n_prior_samples"]) is int
        assert [n for n, _ in calls] == _doubling_chunk_sizes(10**6, BATCH, None)[
            : len(calls)
        ]
        assert len(np.unique(np.asarray(out["period"].value))) == 64

    def test_cap_returns_all_accepted_and_warns(self):
        kwargs = {"key": jr.key(0), "n_prior_samples": 2000}
        with pytest.warns(UserWarning, match=r"only \d+ of 2000 prior draws"):
            out = _sampler().run(_data(), n_requested_samples=10**4, **kwargs)
        assert out.metadata["n_prior_samples"] == 2000
        assert 0 < out.n_samples < 10**4

    def test_agrees_with_a_fixed_library_run(self):
        fixed = _sampler(batch_size=1000).run(
            _data(), key=jr.key(0), n_prior_samples=200_000
        )
        it = _sampler(batch_size=1000).run(
            _data(), key=jr.key(1), n_prior_samples=200_000, n_requested_samples=256
        )
        assert fixed.n_samples > 1000
        assert it.n_samples == 256
        p = ks_2samp(np.log(fixed["period"].value), np.log(it["period"].value)).pvalue
        assert p > 1e-3

    def test_evidence_stats_cover_the_drawn_library(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        calls = _spy_draws(monkeypatch)
        out = _sampler().run(
            _data(),
            key=jr.key(2),
            n_prior_samples=10**6,
            n_requested_samples=32,
            return_evidence_stats=True,
        )
        whole = _prior_monte_carlo_evidence_stats(
            jnp.concatenate([jnp.asarray(ll) for _, ll in calls])
        )
        assert out.metadata["n_prior_samples"] == whole["n_prior_samples"] < 10**6
        for name in ("ln_Z_int", "ln_Z_int_ess", "max_ln_likelihood"):
            np.testing.assert_allclose(out.metadata[name], whole[name], rtol=1e-10)

    def test_reproducible_from_the_key(self):
        kwargs = {"key": jr.key(3), "n_requested_samples": 32, "return_logprobs": True}
        a = _sampler().run(_data(), n_prior_samples=10**6, **kwargs)
        b = _sampler().run(_data(), n_prior_samples=10**6, **kwargs)
        # A different budget that leaves the drawn chunks whole: same rows.
        c = _sampler().run(_data(), n_prior_samples=10**7, **kwargs)
        for other in (b, c):
            np.testing.assert_array_equal(a["period"].value, other["period"].value)
            np.testing.assert_array_equal(
                a["rv_semiamp"].value, other["rv_semiamp"].value
            )
            np.testing.assert_array_equal(a.ln_likelihood, other.ln_likelihood)
        assert a.metadata == b.metadata == c.metadata

    def test_null_model(self):
        null, null_prior = hm.null_model(RVModel(), _prior())
        out = RejectionSampler(null_prior, null, batch_size=BATCH).run(
            _data(), key=jr.key(0), n_prior_samples=10**5, n_requested_samples=100
        )
        # Equal likelihoods accept every row: one chunk is enough.
        assert out.n_samples == 100
        assert out.metadata["n_prior_samples"] == BATCH


class TestRunWithSamples:
    def test_in_memory_stops_early(self, monkeypatch: pytest.MonkeyPatch):
        library = _prior().sample(20_000, key=jr.key(5), model=RVModel())
        sizes: list[int] = []
        evaluate = RejectionSampler._evaluate_flat

        def spy(self, prepared, flat, data):
            sizes.append(int(next(iter(flat.values())).shape[0]))
            return evaluate(self, prepared, flat, data)

        monkeypatch.setattr(RejectionSampler, "_evaluate_flat", spy)
        out = _sampler().run_with_samples(
            _data(), library, key=jr.key(0), n_requested_samples=32
        )
        assert out.n_samples == 32
        assert sizes == _doubling_chunk_sizes(20_000, BATCH, None)[: len(sizes)]
        assert out.metadata["n_prior_samples"] == sum(sizes) < 20_000

    def test_in_memory_cap_warns(self):
        library = _prior().sample(1000, key=jr.key(5), model=RVModel())
        with pytest.warns(UserWarning, match=r"of 1000 prior draws"):
            out = _sampler().run_with_samples(
                _data(), library, key=jr.key(0), n_requested_samples=10**4
            )
        assert out.metadata["n_prior_samples"] == 1000

    @pytest.mark.parametrize("randomize", [True, False])
    def test_hdf5_stops_without_reading_the_rest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, randomize: bool
    ):
        path = tmp_path / "cache.h5"
        make_prior_cache(
            _prior(), RVModel(), 20_000, path, key=jr.key(5), batch_size=BATCH
        )
        n_read = 0
        evaluate = RejectionSampler._evaluate_log_likelihoods_one_batch

        def spy(self, *args: object):
            nonlocal n_read
            n_read += 1
            return evaluate(self, *args)

        monkeypatch.setattr(
            RejectionSampler, "_evaluate_log_likelihoods_one_batch", spy
        )
        out = _sampler().run_with_samples(
            _data(),
            path,
            key=jr.key(0),
            n_requested_samples=32,
            randomize_prior_order=randomize,
        )
        assert out.n_samples == 32
        assert n_read < 20_000 // BATCH
        assert out.metadata["n_prior_samples"] == n_read * BATCH


class TestErrors:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_requested_samples": 10, "top_k": 5},
            {"n_requested_samples": 10, "max_posterior_samples": 5},
        ],
    )
    def test_mutually_exclusive(self, kwargs):
        with pytest.raises(ValueError, match="mutually exclusive"):
            _sampler().run(_data(), key=jr.key(0), n_prior_samples=1000, **kwargs)
        library = _prior().sample(100, key=jr.key(0), model=RVModel())
        with pytest.raises(ValueError, match="mutually exclusive"):
            _sampler().run_with_samples(_data(), library, key=jr.key(0), **kwargs)

    @pytest.mark.parametrize("n", [0, -3])
    def test_n_must_be_positive(self, n: int):
        with pytest.raises(ValueError, match="n_requested_samples must be a positive"):
            _sampler().run(
                _data(), key=jr.key(0), n_prior_samples=1000, n_requested_samples=n
            )
