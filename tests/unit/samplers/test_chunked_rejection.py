"""Tests for ``RejectionSampler(max_samples_in_memory=...)`` (spec §``run``).

Covers :class:`harv.samplers.rejection._LibraryStream` on a fixed library split
into chunks against the whole library (evidence statistics, top-k, and the
rejection accepted set for the same uniforms), that ``run`` below the cap is
bit-identical to a sampler without one, the chunked ``run`` end to end, and the
argument errors.
"""

import itertools

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from unxt import Q

import harv.models as hm
from harv.data import RVData
from harv.models import RVModel
from harv.samplers import RejectionSampler, Samples
from harv.samplers.rejection import (
    _LibraryStream,
    _accept_mask,
    _prior_monte_carlo_evidence_stats,
    _subsample_indices,
    _top_k_indices,
)

N = 1000
# Whole, even, ragged (with one-row chunks), and many chunks smaller than top_k.
SPLITS = [[N], [300, 300, 400], [1, 499, 7, 493], [10] * 100]


def _library() -> tuple[dict[str, jax.Array], jax.Array]:
    """A third of the rows at -inf, a run of exact ties, the max in the last row."""
    rng = np.random.default_rng(0)
    ll = rng.normal(-5.0, 1.0, N)
    ll[::3] = -np.inf
    ll[100:110] = ll[100]
    ll[-1] = ll.max() + 1.0
    rows = {"a": jnp.arange(N, dtype=float), "b": jnp.asarray(rng.uniform(size=N))}
    return rows, jnp.asarray(ll)


def _stream(
    rows: dict[str, jax.Array],
    ll: jax.Array,
    sizes: list[int],
    *,
    top_k: int | None,
    uniforms: jax.Array | None = None,
    ignore_non_finite: bool = False,
) -> _LibraryStream:
    stream = _LibraryStream(top_k=top_k, ignore_non_finite=ignore_non_finite)
    for start, stop in itertools.pairwise(np.cumsum([0, *sizes])):
        stream = stream.add(
            {k: v[start:stop] for k, v in rows.items()},
            ll[start:stop],
            None if uniforms is None else uniforms[start:stop],
        )
    return stream


def _assert_selected(
    stream: _LibraryStream,
    rows: dict[str, jax.Array],
    ll: jax.Array,
    sel: jax.Array,
) -> None:
    got_rows, got_ll = stream.selected()
    assert got_rows.keys() == rows.keys()
    for name, v in rows.items():
        np.testing.assert_array_equal(got_rows[name], v[sel])
    np.testing.assert_array_equal(got_ll, ll[sel])


class TestLibraryStream:
    @pytest.mark.parametrize("sizes", SPLITS)
    def test_evidence_stats_match_the_whole_library(self, sizes: list[int]):
        rows, ll = _library()
        streamed = _stream(rows, ll, sizes, top_k=8).evidence_stats()
        whole = _prior_monte_carlo_evidence_stats(ll)
        for name in ("ln_Z_int", "ln_Z_int_mcse", "ln_Z_int_ess", "max_ln_likelihood"):
            np.testing.assert_allclose(streamed[name], whole[name], rtol=1e-12)
        assert streamed["n_prior_samples"] == N
        assert type(streamed["n_prior_samples"]) is int

    # 700 > the 667 finite rows, so the selection ends in tied -inf rows.
    @pytest.mark.parametrize("top_k", [1, 16, 700])
    @pytest.mark.parametrize("sizes", SPLITS)
    def test_top_k_matches_one_selection(self, sizes: list[int], top_k: int):
        rows, ll = _library()
        stream = _stream(rows, ll, sizes, top_k=top_k)
        _assert_selected(stream, rows, ll, _top_k_indices(ll, top_k))

    @pytest.mark.parametrize("sizes", SPLITS)
    def test_rejection_matches_rejection_step(self, sizes: list[int]):
        """Same uniforms, same accepted rows, in library order."""
        rows, ll = _library()
        key = jr.key(3)
        mask = RejectionSampler._rejection_step(key, ll)
        stream = _stream(
            rows, ll, sizes, top_k=None, uniforms=jr.uniform(key, ll.shape)
        )
        assert 10 < int(mask.sum()) < N // 2  # a non-trivial accepted set
        _assert_selected(stream, rows, ll, mask)

    @pytest.mark.parametrize("row", [0, 7_777, 19_999])
    def test_one_nan_in_a_long_library_accepts_nothing(self, row: int):
        """On CPU, ``jnp.max`` loses a NaN among 4096 or more values (jax 0.11.2)."""
        ll = jnp.zeros(20_000).at[row].set(jnp.nan)
        key = jr.key(0)
        assert not RejectionSampler._rejection_step(key, ll).any()
        uniforms = jr.uniform(key, ll.shape)
        stream = _stream({"a": ll}, ll, [10_000] * 2, top_k=None, uniforms=uniforms)
        assert stream.selected()[1].size == 0
        for stats in (_prior_monte_carlo_evidence_stats(ll), stream.evidence_stats()):
            assert jnp.isnan(stats["max_ln_likelihood"])

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    @pytest.mark.parametrize("ignore_non_finite", [False, True])
    def test_non_finite_matches_rejection_step(
        self, value: float, ignore_non_finite: bool
    ):
        """A NaN or +inf max accepts nothing, unless ignore_non_finite drops it."""
        rows, ll = _library()
        ll = ll.at[500].set(value)
        key = jr.key(4)
        reference = ll
        if ignore_non_finite:
            reference = jnp.where(jnp.isfinite(ll), ll, -jnp.inf)
        mask = RejectionSampler._rejection_step(key, reference)
        stream = _stream(
            rows,
            ll,
            SPLITS[1],
            top_k=None,
            uniforms=jr.uniform(key, ll.shape),
            ignore_non_finite=ignore_non_finite,
        )
        assert bool(mask.any()) == ignore_non_finite
        _assert_selected(stream, rows, reference, mask)
        whole = _prior_monte_carlo_evidence_stats(reference)
        np.testing.assert_allclose(
            stream.evidence_stats()["ln_Z_int"], whole["ln_Z_int"], rtol=1e-12
        )

    def test_unchanged_max_leaves_kept_chunks_alone(self):
        """A chunk below the running max is appended; earlier ones are not copied."""
        rows, ll = _library()  # the max is in the last row
        u = jr.uniform(jr.key(7), ll.shape)
        first = _stream(rows, ll, [N], top_k=None, uniforms=u)
        head = {k: v[:100] for k, v in rows.items()}
        second = first.add(head, ll[:100] - 10.0, u[:100])
        assert len(second.candidates) == 2
        (old_rows, old_ll, old_u), (new_rows, new_ll, new_u) = (
            first.candidates[0],
            second.candidates[0],
        )
        assert new_ll is old_ll
        assert new_u is old_u
        assert all(new_rows[k] is old_rows[k] for k in rows)
        # A higher max re-tests the kept chunks, and prunes them.
        third = second.add(
            {k: v[:1] for k, v in rows.items()}, ll[-1:] + 5.0, jnp.zeros(1)
        )
        assert third.candidates[0][1].size < old_ll.size

    @pytest.mark.parametrize("sizes", SPLITS)
    def test_selected_subset_matches_joining_first(self, sizes: list[int]):
        """The per-chunk gather picks what indexing the joined candidates would."""
        rows, ll = _library()
        key, sub_key = jr.key(3), jr.key(8)
        mask = RejectionSampler._rejection_step(key, ll)
        stream = _stream(
            rows, ll, sizes, top_k=None, uniforms=jr.uniform(key, ll.shape)
        )
        idx = _subsample_indices(sub_key, int(mask.sum()), 5)
        got_rows, got_ll = stream.selected(5, sub_key)
        for name, v in rows.items():
            np.testing.assert_array_equal(got_rows[name], v[mask][idx])
        np.testing.assert_array_equal(got_ll, ll[mask][idx])

    def test_accept_mask_under_jit_and_vmap(self):
        u = jr.uniform(jr.key(5), (4, 6))
        ll = jnp.log(jr.uniform(jr.key(6), (4, 6)))
        eager = jnp.stack([_accept_mask(u[i], ll[i], ll[i].max()) for i in range(4)])
        batched = jax.jit(jax.vmap(_accept_mask))(u, ll, ll.max(axis=1))
        np.testing.assert_array_equal(batched, eager)


def _data() -> RVData:
    rng = np.random.default_rng(1)
    return RVData(
        time=Q(jnp.linspace(0.0, 100.0, 8), "day"),
        rv=Q(jnp.asarray(rng.normal(0.0, 2.0, 8)), "km/s"),
        rv_err=Q(jnp.full(8, 2.0), "km/s"),
    )


def _prior() -> hm.HarvPrior:
    return hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
    )


def _sampler(cap: int | None) -> RejectionSampler:
    return RejectionSampler(
        _prior(), RVModel(), batch_size=250, max_samples_in_memory=cap
    )


def _arrays(s: Samples) -> dict[str, np.ndarray]:
    out = {k: np.asarray(q.value) for k, q in (*s.nonlinear.items(), *s.linear.items())}
    if s.ln_likelihood is not None:
        out["ln_likelihood"] = np.asarray(s.ln_likelihood)
    return out


class TestRun:
    # 1500 pads the last batch; 2000 sits exactly on the cap.
    @pytest.mark.parametrize("n", [1500, 2000])
    @pytest.mark.parametrize("top_k", [None, 16])
    def test_below_the_cap_is_bit_identical(self, n: int, top_k: int | None):
        kwargs = {
            "key": jr.key(0),
            "n_prior_samples": n,
            "top_k": top_k,
            "return_logprobs": True,
            "return_evidence_stats": True,
        }
        capped = _sampler(2000).run(_data(), **kwargs)
        plain = _sampler(None).run(_data(), **kwargs)
        a, b = _arrays(capped), _arrays(plain)
        assert a.keys() == b.keys()
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        assert capped.metadata == plain.metadata

    def test_chunked_top_k_and_rejection_read_the_same_library(self):
        """Same key, same chunks: identical evidence, and the best row is accepted."""
        kwargs = {"key": jr.key(0), "n_prior_samples": 1700, "return_logprobs": True}
        sampler = _sampler(500)  # chunks of 500, 500, 500, 200
        top = sampler.run(_data(), top_k=16, **kwargs)
        rej = sampler.run(_data(), return_evidence_stats=True, **kwargs)

        assert top.n_samples == 16
        assert np.all(np.diff(np.asarray(top.ln_likelihood)) <= 0)
        assert 0.0 < top.metadata["weight_captured"] <= 1.0
        for meta in (top.metadata, rej.metadata):
            assert meta["n_prior_samples"] == 1700
            assert type(meta["n_prior_samples"]) is int
        for name in ("ln_Z_int", "ln_Z_int_ess", "max_ln_likelihood"):
            assert rej.metadata[name] == top.metadata[name]
        best = float(top.ln_likelihood[0])
        assert best == top.metadata["max_ln_likelihood"]
        assert best == float(jnp.max(rej.ln_likelihood))

    def test_chunked_evidence_agrees_with_unchunked(self):
        kwargs = {"key": jr.key(1), "n_prior_samples": 4000, "top_k": 8}
        chunked = _sampler(1000).run(_data(), **kwargs).metadata
        whole = _sampler(None).run(_data(), **kwargs).metadata
        sigma = np.hypot(chunked["ln_Z_int_mcse"], whole["ln_Z_int_mcse"])
        assert abs(chunked["ln_Z_int"] - whole["ln_Z_int"]) < 5 * sigma

    def test_max_posterior_samples_keeps_the_same_rows(self):
        """The stream's trim picks the rows that trimming its full output would."""
        key = jr.key(2)
        sampler = _sampler(500)
        full = sampler.run(_data(), key=key, n_prior_samples=1700)
        capped = sampler.run(
            _data(), key=key, n_prior_samples=1700, max_posterior_samples=3
        )
        assert full.n_samples > 3
        assert capped.n_samples == 3
        idx = _subsample_indices(key, full.n_samples, 3)
        np.testing.assert_array_equal(capped["period"].value, full["period"].value[idx])

    def test_last_chunk_is_drawn_at_its_own_size(self, monkeypatch: pytest.MonkeyPatch):
        """1100 draws in chunks of 500: the last is 100, not a third 500."""
        sizes = []
        draw = RejectionSampler._sample_prior_and_evaluate_batched

        def spy(self, model, key, n, *args: object):
            sizes.append(n)
            return draw(self, model, key, n, *args)

        monkeypatch.setattr(RejectionSampler, "_sample_prior_and_evaluate_batched", spy)
        out = _sampler(500).run(
            _data(), key=jr.key(0), n_prior_samples=1100, return_evidence_stats=True
        )
        assert sizes == [500, 500, 100]
        assert out.metadata["n_prior_samples"] == 1100

    @pytest.mark.parametrize("top_k", [None, 8])
    def test_null_model_with_nothing_to_sample(self, top_k: int | None):
        """Every chunk is an empty sample dict; the evidence is still exact."""
        null, null_prior = hm.null_model(RVModel(), _prior())
        kwargs = {
            "key": jr.key(0),
            "n_prior_samples": 1100,
            "top_k": top_k,
            "return_evidence_stats": True,
        }
        chunked = RejectionSampler(
            null_prior, null, batch_size=250, max_samples_in_memory=500
        ).run(_data(), **kwargs)
        whole = RejectionSampler(null_prior, null, batch_size=250).run(
            _data(), **kwargs
        )
        np.testing.assert_allclose(
            chunked.metadata["ln_Z_int"], whole.metadata["ln_Z_int"], rtol=1e-12
        )
        assert chunked.metadata["n_prior_samples"] == 1100
        # Equal likelihoods: rejection accepts every row.
        assert chunked.n_samples == whole.n_samples == (top_k or 1100)


class TestErrors:
    # 500.0 and True are the cases a bare `cap % batch_size` check lets through.
    @pytest.mark.parametrize("cap", [0, -250, 100, 300, 500.0, 1e3, True])
    def test_cap_must_be_a_positive_integer_multiple_of_batch_size(self, cap):
        with pytest.raises(ValueError, match="positive integer multiple of batch"):
            _sampler(cap)

    def test_top_k_above_the_cap(self):
        with pytest.raises(ValueError, match="exceeds max_samples_in_memory"):
            _sampler(500).run(_data(), key=jr.key(0), n_prior_samples=400, top_k=501)


def test_top_k_stream_keeps_the_column_order() -> None:
    """The jitted fold must not sort the columns: jit sorts the keys of a dict."""
    stream = _LibraryStream(top_k=2, ignore_non_finite=False)
    for start in (0.0, 3.0):
        ll = jnp.arange(start, start + 3.0)
        stream = stream.add({"period": ll, "eccentricity": -ll}, ll)
    rows, ll = stream.selected()
    assert list(rows) == ["period", "eccentricity"]
    assert rows["period"].tolist() == [5.0, 4.0]
    assert rows["eccentricity"].tolist() == [-5.0, -4.0]
    assert ll.tolist() == [5.0, 4.0]
