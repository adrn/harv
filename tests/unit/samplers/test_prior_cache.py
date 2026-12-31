"""Tests for the pre-computed prior-sample workflow.

Covers:

- :meth:`HarvPrior.sample` — keys, shapes, units, optional ``ln_prior``,
  ``model_type`` propagation, JointModel support.
- :func:`make_prior_cache` — chunked HDF5 write with round-trip via
  :meth:`Samples.from_hdf5`.
- :meth:`RejectionSampler.run_with_samples` — in-memory and HDF5-path
  branches, key-mismatch validation, parity between disk-sequential and
  in-memory reads, behaviour of ``randomize_prior_order``.
"""

from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv.models as hm
from harv.data import RVData
from harv.distributions import QD
from harv.models import AlongScanAstrometryModel, JointModel, RVModel
from harv.models.extensions import Jitter
from harv.models.priors import HarvPrior, default_sb2_prior
from harv.samplers import RejectionSampler, Samples, make_prior_cache
from harv.samplers.rejection import _subsample_indices


def _rv_data(n: int = 6, *, seed: int = 0) -> RVData:
    rng = np.random.default_rng(seed)
    return RVData(
        time=Q(jnp.linspace(0.0, 100.0, n), "day"),
        rv=Q(jnp.asarray(rng.normal(0.0, 5.0, n)), "km/s"),
        rv_err=Q(jnp.full(n, 1.0), "km/s"),
    )


def _rv_prior() -> HarvPrior:
    return hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
    )


def _rv_prior_with_jitter() -> HarvPrior:
    return hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
        jitter=QD(dist.HalfNormal(1.0), "km/s"),
    )


class TestHarvPriorSample:
    def test_returns_samples_container(self):
        samples = _rv_prior().sample(100, key=jr.key(0), model=RVModel())
        assert isinstance(samples, Samples)
        assert samples.n_samples == 100
        assert samples.model_type == "RVModel"

    def test_keys_match_base_nonlinear(self):
        samples = _rv_prior().sample(64, key=jr.key(0), model=RVModel())
        assert set(samples.nonlinear) == {
            "period",
            "eccentricity",
            "phase_peri",
            "arg_peri",
        }
        # Default Gaussian linear priors are marginalized — no explicit-linear
        # draws appear in `samples.linear` in this path.
        assert samples.linear == {}

    def test_period_units_round_trip(self):
        samples = _rv_prior().sample(32, key=jr.key(0), model=RVModel())
        assert str(samples.nonlinear["period"].unit) == "d"
        # Period values lie inside [period_min, period_max).
        values = np.asarray(samples.nonlinear["period"].value)
        assert (values >= 2.0).all()
        assert (values <= 1000.0).all()

    def test_extension_nonlinear_drawn(self):
        """Jitter (extension nonlinear) appears in the sample dict."""
        model = RVModel(extensions=(Jitter(obs_unit="km/s"),))
        samples = _rv_prior_with_jitter().sample(50, key=jr.key(0), model=model)
        assert "jitter" in samples.nonlinear
        assert samples.nonlinear["jitter"].shape == (50,)

    def test_return_logprobs_populates_ln_prior(self):
        samples = _rv_prior().sample(
            32, key=jr.key(0), model=RVModel(), return_logprobs=True
        )
        assert samples.ln_prior is not None
        assert samples.ln_prior.shape == (32,)
        # Posterior-only field; never populated by prior sampling.
        assert samples.ln_likelihood is None

    def test_ln_prior_omitted_by_default(self):
        samples = _rv_prior().sample(32, key=jr.key(0), model=RVModel())
        assert samples.ln_prior is None
        assert samples.ln_likelihood is None

    def test_explicit_linear_appears_in_linear(self):
        """Non-Gaussian linear priors are sampled explicitly into Samples.linear."""
        # Astrometry's default parallax prior is HalfNormal — explicit.
        prior = hm.StandardAstrometry().default_prior(
            period_min=Q(100.0, "day"),
            period_max=Q(3000.0, "day"),
            sigma_a0=Q(5.0, "AU"),
            sigma_parallax=Q(10.0, "mas"),
            sigma_pos=Q(100.0, "mas"),
            sigma_vtan=Q(50.0, "km/s"),
        )
        samples = prior.sample(24, key=jr.key(0), model=AlongScanAstrometryModel())
        assert "parallax" in samples.linear
        assert samples.linear["parallax"].shape == (24,)
        assert str(samples.linear["parallax"].unit) == "mas"

    def test_joint_model_data_type(self):
        prior = default_sb2_prior(
            period_min=Q(2.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(50.0, "km/s"),
        )
        joint = JointModel.for_sb2(prior)
        samples = prior.sample(16, key=jr.key(0), model=joint)
        assert samples.model_type == "JointModel"
        assert samples.n_samples == 16


class TestMakePriorCache:
    def test_round_trip_via_from_hdf5(self, tmp_path: Path):
        path = tmp_path / "cache.h5"
        make_prior_cache(
            _rv_prior(),
            RVModel(),
            n_samples=500,
            filename=path,
            key=jr.key(0),
            batch_size=100,
        )

        loaded = Samples.from_hdf5(path)
        assert loaded.n_samples == 500
        assert set(loaded.nonlinear) == {
            "period",
            "eccentricity",
            "phase_peri",
            "arg_peri",
        }
        assert str(loaded.nonlinear["period"].unit) == "d"
        assert loaded.model_type == "RVModel"

    def test_joint_prior_round_trip(self, tmp_path: Path):
        """A joint ``(sqrte_cosw, sqrte_sinw)`` prior is cached per name and reused."""
        path = tmp_path / "cache.h5"
        param = hm.SqrtEccRV()
        prior = param.default_prior(
            period_min=Q(2.0, "day"),
            period_max=Q(100.0, "day"),
            sigma_K0=Q(5.0, "km/s"),
            sigma_v0=Q(5.0, "km/s"),
        )
        model = RVModel(parameterization=param)
        make_prior_cache(
            prior, model, n_samples=256, filename=path, key=jr.key(0), batch_size=128
        )

        loaded = Samples.from_hdf5(path)
        assert set(loaded.nonlinear) == {
            "period",
            "sqrte_cosw",
            "sqrte_sinw",
            "mean_longitude",
        }
        sqrte_cosw = np.asarray(loaded.nonlinear["sqrte_cosw"].value)
        sqrte_sinw = np.asarray(loaded.nonlinear["sqrte_sinw"].value)
        assert np.all(sqrte_cosw**2 + sqrte_sinw**2 < 1)

        samples = RejectionSampler(prior, model).run_with_samples(
            _rv_data(), path, top_k=4, key=jr.key(1)
        )
        assert np.isfinite(samples.metadata["max_ln_likelihood"])

    def test_writes_ln_prior_when_requested(self, tmp_path: Path):
        path = tmp_path / "cache.h5"
        make_prior_cache(
            _rv_prior(),
            RVModel(),
            n_samples=128,
            filename=path,
            key=jr.key(0),
            batch_size=64,
            return_logprobs=True,
        )
        loaded = Samples.from_hdf5(path)
        assert loaded.ln_prior is not None
        assert loaded.ln_prior.shape == (128,)

    def test_with_extension(self, tmp_path: Path):
        """Extension nonlinear params (jitter) make it into the cache."""
        path = tmp_path / "cache.h5"
        model = RVModel(extensions=(Jitter(obs_unit="km/s"),))
        make_prior_cache(
            _rv_prior_with_jitter(),
            model,
            n_samples=256,
            filename=path,
            key=jr.key(0),
            batch_size=64,
        )
        loaded = Samples.from_hdf5(path)
        assert "jitter" in loaded.nonlinear
        assert loaded.nonlinear["jitter"].shape == (256,)

    def test_preserves_x64_dtype(self, tmp_path: Path):
        """Datasets keep the sample dtype (float64 under x64), not silent float32."""
        path = tmp_path / "cache.h5"
        with jax.enable_x64(new_val=True):
            prior = _rv_prior()
            make_prior_cache(
                prior,
                RVModel(),
                n_samples=200,
                filename=path,
                key=jr.key(0),
                batch_size=100,
                return_logprobs=True,
            )

        with h5py.File(path, "r") as f:
            assert f["nonlinear"]["period"].dtype == np.float64
            assert f["ln_prior"].dtype == np.float64

    def test_marginalized_names_cache_includes_explicit_linear(self, tmp_path: Path):
        """A cache built with a marginalized_names subset writes the explicit linear."""
        path = tmp_path / "cache.h5"
        prior = _rv_prior()
        make_prior_cache(
            prior,
            RVModel(),
            n_samples=400,
            filename=path,
            key=jr.key(0),
            batch_size=200,
            marginalized_names=("rv_semiamp",),
        )
        loaded = Samples.from_hdf5(path)
        # v_sys is not marginalized -> sampled explicitly -> written to disk.
        assert "v_sys" in loaded.linear

        sampler = RejectionSampler(
            prior, RVModel(), batch_size=200, marginalized_names=("rv_semiamp",)
        )
        out = sampler.run_with_samples(
            _rv_data(), path, key=jax.random.key(0), randomize_prior_order=False
        )
        assert out.n_samples > 0

    def test_rejects_zero_or_negative(self, tmp_path: Path):
        path = tmp_path / "cache.h5"
        with pytest.raises(ValueError, match="n_samples"):
            make_prior_cache(
                _rv_prior(),
                RVModel(),
                n_samples=0,
                filename=path,
                key=jr.key(0),
            )
        with pytest.raises(ValueError, match="batch_size"):
            make_prior_cache(
                _rv_prior(),
                RVModel(),
                n_samples=10,
                filename=path,
                key=jr.key(0),
                batch_size=0,
            )


class TestRunWithSamplesInMemory:
    def test_basic_call(self):
        prior = _rv_prior()
        model = RVModel()
        sampler = RejectionSampler(prior, model, batch_size=200)
        pri = prior.sample(1000, key=jr.key(0), model=model)

        out = sampler.run_with_samples(_rv_data(), pri, key=jax.random.key(42))
        assert isinstance(out, Samples)
        # Linear params get resampled from the conditional posterior.
        assert set(out.linear) == {"rv_semiamp", "v_sys"}

    def test_returns_logprobs(self):
        prior = _rv_prior()
        model = RVModel()
        sampler = RejectionSampler(prior, model, batch_size=200)
        pri = prior.sample(1000, key=jr.key(0), model=model)

        out = sampler.run_with_samples(
            _rv_data(), pri, key=jax.random.key(42), return_logprobs=True
        )
        assert out.ln_likelihood is not None
        assert out.ln_prior is not None
        assert out.ln_likelihood.shape == (out.n_samples,)

    def test_key_mismatch_raises(self):
        """A Samples that doesn't match the (prior, model) keyset raises."""
        prior = _rv_prior()
        sampler = RejectionSampler(prior, RVModel(), batch_size=200)
        # Build a Samples missing the 'eccentricity' key.
        pri = prior.sample(50, key=jr.key(0), model=RVModel())
        broken_nonlinear = {
            k: v for k, v in pri.nonlinear.items() if k != "eccentricity"
        }
        broken = Samples(
            nonlinear=broken_nonlinear,
            linear=pri.linear,
            model_type=pri.model_type,
            linear_extension_names=pri.linear_extension_names,
        )
        with pytest.raises(ValueError, match="Missing"):
            sampler.run_with_samples(_rv_data(), broken, key=jax.random.key(42))

    def test_extension_in_memory(self):
        """In-memory branch handles a Jitter extension."""
        prior = _rv_prior_with_jitter()
        model = RVModel(extensions=(Jitter(obs_unit="km/s"),))
        sampler = RejectionSampler(prior, model, batch_size=200)
        pri = prior.sample(1000, key=jr.key(0), model=model)
        out = sampler.run_with_samples(_rv_data(), pri, key=jax.random.key(42))
        assert "jitter" in out.nonlinear

    def test_superset_samples_extra_keys_ignored(self):
        """A superset in-memory Samples (extra unused keys) is accepted.

        Mirrors the disk-path behaviour: a jitter cache fed to a non-jitter
        sampler ignores the extra ``jitter`` key rather than raising.
        """
        prior_j = _rv_prior_with_jitter()
        model_j = RVModel(extensions=(Jitter(obs_unit="km/s"),))
        pri = prior_j.sample(1000, key=jr.key(0), model=model_j)
        assert "jitter" in pri.nonlinear  # the extra key

        prior_nj = _rv_prior()
        sampler = RejectionSampler(prior_nj, RVModel(), batch_size=200)
        out = sampler.run_with_samples(_rv_data(), pri, key=jax.random.key(0))
        assert out.n_samples > 0
        assert "jitter" not in out.nonlinear

    def test_marginalized_names_subset_round_trips(self):
        """A cache built for a custom marginalized_names subset is consumable.

        With ``marginalized_names=("rv_semiamp",)`` only ``rv_semiamp`` is
        analytically marginalized; the (Gaussian) ``v_sys`` must be sampled
        explicitly and appear in ``Samples.linear`` so the sampler can consume
        it.
        """
        prior = _rv_prior()
        marg = ("rv_semiamp",)
        pri = prior.sample(
            1000, key=jr.key(0), model=RVModel(), marginalized_names=marg
        )
        assert "v_sys" in pri.linear

        sampler = RejectionSampler(
            prior, RVModel(), batch_size=200, marginalized_names=marg
        )
        out = sampler.run_with_samples(_rv_data(), pri, key=jax.random.key(42))
        assert out.n_samples > 0


class TestRunWithSamplesFromHdf5:
    def test_disk_matches_in_memory_sequential(self, tmp_path: Path):
        """Disk and in-memory paths read the same rows with the same likelihoods.

        Their accepted rows differ: the disk path draws its rejection uniforms
        per batch, the in-memory path one array for the whole library (spec
        §``run_with_samples``). So compare what both compute from the whole
        library, and check the disk path accepts library rows only.
        """
        prior = _rv_prior_with_jitter()
        model = RVModel(extensions=(Jitter(obs_unit="km/s"),))
        sampler = RejectionSampler(prior, model, batch_size=200)

        path = tmp_path / "cache.h5"
        make_prior_cache(
            prior,
            model,
            n_samples=1000,
            filename=path,
            key=jr.key(0),
            batch_size=200,
        )
        loaded = Samples.from_hdf5(path)

        data = _rv_data()
        kwargs = {"key": jax.random.key(42), "return_evidence_stats": True}
        disk = sampler.run_with_samples(
            data, path, randomize_prior_order=False, **kwargs
        )
        mem = sampler.run_with_samples(data, loaded, **kwargs)

        for name in ("ln_Z_int", "ln_Z_int_ess", "max_ln_likelihood"):
            np.testing.assert_allclose(
                disk.metadata[name], mem.metadata[name], rtol=1e-10
            )
        assert disk.metadata["n_prior_samples"] == mem.metadata["n_prior_samples"]
        assert disk.n_samples > 0
        assert set(np.asarray(disk["period"].value)) <= set(
            np.asarray(loaded["period"].value)
        )

    def test_parameter_order_is_the_declaration_order(self, tmp_path: Path):
        """Both paths order parameters as declared, never in set order.

        Set order changes between processes with ``PYTHONHASHSEED``, so results
        written by different processes (harv-hq's shards and MPI ranks) would
        disagree on column order.
        """
        prior = _rv_prior_with_jitter()
        model = RVModel(extensions=(Jitter(obs_unit="km/s"),))
        sampler = RejectionSampler(prior, model, batch_size=200)
        path = tmp_path / "cache.h5"
        make_prior_cache(prior, model, 400, path, key=jr.key(0), batch_size=200)
        expected = [*prior.nonlinear_priors, "jitter"]
        for cache in (path, Samples.from_hdf5(path)):
            samples = sampler.run_with_samples(
                _rv_data(), cache, key=jr.key(1), top_k=8
            )
            assert list(samples.nonlinear) == expected

    def test_randomize_accepts_the_same_rows(self, tmp_path: Path):
        """Read order changes only the order of the accepted rows.

        A batch's rejection uniforms are keyed by its position in the file, not
        by when it is read (spec §``run_with_samples``).
        """
        prior = _rv_prior()
        sampler = RejectionSampler(prior, RVModel(), batch_size=200)

        path = tmp_path / "cache.h5"
        make_prior_cache(
            prior,
            RVModel(),
            n_samples=2000,
            filename=path,
            key=jr.key(0),
            batch_size=200,
        )

        data = _rv_data()
        disk_rand = sampler.run_with_samples(data, path, key=jax.random.key(42))
        disk_seq = sampler.run_with_samples(
            data, path, key=jax.random.key(42), randomize_prior_order=False
        )
        assert disk_seq.n_samples > 1
        np.testing.assert_array_equal(
            np.sort(np.asarray(disk_rand["period"].value)),
            np.sort(np.asarray(disk_seq["period"].value)),
        )

    def test_max_posterior_samples_keeps_the_same_rows(self, tmp_path: Path):
        """The stream's trim picks the rows that trimming its full output would."""
        prior = _rv_prior()
        sampler = RejectionSampler(prior, RVModel(), batch_size=200)
        path = tmp_path / "cache.h5"
        make_prior_cache(prior, RVModel(), 2000, path, key=jr.key(0), batch_size=200)
        key = jax.random.key(42)
        full = sampler.run_with_samples(_rv_data(), path, key=key)
        capped = sampler.run_with_samples(
            _rv_data(), path, key=key, max_posterior_samples=3
        )
        assert full.n_samples > 3
        idx = _subsample_indices(key, full.n_samples, 3)
        np.testing.assert_array_equal(capped["period"].value, full["period"].value[idx])

    # 600 > batch_size: the first batches are kept whole before any pruning.
    @pytest.mark.parametrize("top_k", [64, 600])
    def test_streamed_top_k_matches_the_whole_library(self, tmp_path: Path, top_k: int):
        """Merging per batch picks the same rows, in the same order, as one top-k
        over the in-memory library, with the same evidence statistics."""
        prior = _rv_prior()
        sampler = RejectionSampler(prior, RVModel(), batch_size=200)
        path = tmp_path / "cache.h5"
        make_prior_cache(prior, RVModel(), 2000, path, key=jr.key(0), batch_size=200)
        kwargs = {"key": jax.random.key(1), "top_k": top_k}
        streamed = sampler.run_with_samples(
            _rv_data(), path, randomize_prior_order=False, **kwargs
        )
        whole = sampler.run_with_samples(_rv_data(), Samples.from_hdf5(path), **kwargs)
        np.testing.assert_array_equal(streamed["period"].value, whole["period"].value)
        # The same rows, but evaluated by different compiled programs (one batch at
        # a time from disk vs. the batched loop in memory), so the log-likelihoods
        # agree to rounding, not bit for bit: on Linux CPUs one can differ by an ulp.
        np.testing.assert_allclose(
            streamed.ln_likelihood, whole.ln_likelihood, rtol=1e-12, atol=0
        )
        for name in ("ln_Z_int", "ln_Z_int_ess", "weight_captured"):
            np.testing.assert_allclose(
                streamed.metadata[name], whole.metadata[name], rtol=1e-10
            )
        assert streamed.metadata["n_prior_samples"] == 2000

    def test_path_can_be_str_or_pathlike(self, tmp_path: Path):
        """run_with_samples accepts both ``str`` and ``Path``."""
        prior = _rv_prior()
        sampler = RejectionSampler(prior, RVModel(), batch_size=200)

        path = tmp_path / "cache.h5"
        make_prior_cache(
            prior,
            RVModel(),
            n_samples=400,
            filename=path,
            key=jr.key(0),
            batch_size=200,
        )

        data = _rv_data()
        out_str = sampler.run_with_samples(
            data, str(path), key=jax.random.key(7), randomize_prior_order=False
        )
        out_path = sampler.run_with_samples(
            data, path, key=jax.random.key(7), randomize_prior_order=False
        )
        assert out_str.n_samples == out_path.n_samples

    def test_disk_extra_keys_allowed(self, tmp_path: Path):
        """A superset cache (extra unused keys) is accepted, not rejected.

        A cache built for a jitter model carries an extra ``jitter`` key. A
        sampler with no jitter prior expects a subset of those keys, so the
        extra key is ignored and consumption succeeds.
        """
        prior_j = _rv_prior_with_jitter()
        model_j = RVModel(extensions=(Jitter(obs_unit="km/s"),))
        path = tmp_path / "cache.h5"
        make_prior_cache(
            prior_j,
            model_j,
            n_samples=200,
            filename=path,
            key=jr.key(0),
            batch_size=200,
        )

        # Now try to consume it with a sampler that has no jitter prior:
        prior_nj = _rv_prior()
        sampler = RejectionSampler(prior_nj, RVModel(), batch_size=200)
        # Should succeed because the cache has *extra* keys (jitter), which
        # are unused. The expected_keys is a subset of available. Verify:
        out = sampler.run_with_samples(
            _rv_data(), path, key=jax.random.key(0), randomize_prior_order=False
        )
        assert out.n_samples > 0
