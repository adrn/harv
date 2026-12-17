"""Sampling the null model of harv.models.null_model.

The null model has no nonlinear parameters. With nothing sampled at all (RV
without jitter), every prior draw has the same likelihood, so the rejection
sampler's evidence is exact; see docs/spec.md, "Null models".
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv.models as hm
from harv import RVData, RejectionSampler
from harv.distributions import QD
from harv.samplers import NumpyroSampler, Samples, make_prior_cache
from harv.samplers._prior_resolution import effective_linear_prior_from_prior
from harv.simulate import simulate_gaia_epoch_astrometry

N_OBS = 16


def _rv_data(jitter: float = 0.0) -> RVData:
    rng = np.random.default_rng(11)
    time = np.sort(rng.uniform(0.0, 300.0, N_OBS))
    err = np.full(N_OBS, 0.5)
    rv = 3.0 + rng.normal(0.0, np.sqrt(err**2 + jitter**2))
    return RVData(time=Q(time, "day"), rv=Q(rv, "km/s"), rv_err=Q(err, "km/s"))


def _rv_prior(**kwargs: object) -> hm.HarvPrior:
    return hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
        **kwargs,
    )


def _run(prior, model, data, **kwargs: object) -> Samples:
    return RejectionSampler(prior, model).run(
        data, key=jax.random.key(0), return_evidence_stats=True, **kwargs
    )


class TestNothingSampled:
    """RV null without jitter: no sample site at all."""

    def test_evidence_is_the_likelihood(self):
        data = _rv_data()
        null, null_prior = hm.null_model(hm.RVModel(), _rv_prior())
        samples = _run(
            null_prior, null, data, n_prior_samples=1000, return_logprobs=True
        )

        expected = float(
            null.log_prob({}, data, linear_priors=null_prior.linear_priors)
        )
        meta = samples.metadata
        assert meta["ln_Z_int"] == pytest.approx(expected, rel=1e-12)
        assert meta["max_ln_likelihood"] == pytest.approx(expected, rel=1e-12)
        assert meta["ln_Z_int_ess"] == pytest.approx(1000, rel=1e-9)
        assert meta["ln_Z_int_mcse"] < 1e-6
        # Every row is accepted, each with its own conditional v_sys draw.
        assert samples.n_samples == 1000
        assert samples.nonlinear == {}
        assert float(jnp.std(samples["v_sys"].value)) > 0.0
        assert np.allclose(samples.ln_likelihood, expected, rtol=1e-12, atol=0)
        assert np.array_equal(samples.ln_prior, np.zeros(1000))

    def test_max_posterior_samples_caps_the_rows(self):
        null, null_prior = hm.null_model(hm.RVModel(), _rv_prior())
        samples = _run(
            null_prior, null, _rv_data(), n_prior_samples=1000, max_posterior_samples=50
        )
        assert samples.n_samples == 50
        assert samples.metadata["n_prior_samples"] == 1000

    def test_linear_draws_match_the_conditional(self):
        # Two correlated linear parameters, v_sys and an instrument offset, so
        # the check covers the covariance and not only a variance.
        data = _rv_data()
        indicator = jnp.zeros((N_OBS, 1)).at[N_OBS // 2 :, 0].set(1.0)
        offset = hm.MultiSurveyOffset(indicator, ("b",), "km/s")
        model = hm.RVModel(extensions=(offset,))
        null, null_prior = hm.null_model(
            model, _rv_prior(b=QD(dist.Normal(0.0, 5.0), "km/s"))
        )
        n = 40_000
        samples = _run(null_prior, null, data, n_prior_samples=n)
        draws = np.stack([samples["v_sys"].value, samples["b"].value], axis=-1)

        # The Gaussian conditional posterior, computed directly.
        X = np.asarray(null._full_design_matrix({}, data))
        y = np.asarray(data.rv.value)
        c_inv = np.diag(1.0 / np.asarray(data.rv_err.value) ** 2)
        cov = np.linalg.inv(X.T @ c_inv @ X + np.diag(1.0 / np.array([50.0, 5.0]) ** 2))
        mean = cov @ X.T @ c_inv @ y

        se = np.sqrt(np.diag(cov) / n)
        assert np.all(np.abs(draws.mean(axis=0) - mean) < 5 * se)
        assert np.allclose(np.cov(draws.T), cov, rtol=0.05, atol=0.0)

    def test_summary_has_no_nonlinear_table(self):
        null, null_prior = hm.null_model(hm.RVModel(), _rv_prior())
        text = RejectionSampler(null_prior, null).summary()
        assert "Nonlinear parameters" not in text
        assert "0 sampled, 1 marginalized" in text


def test_jitter_null_evidence_matches_quadrature():
    data = _rv_data(jitter=1.0)
    jitter_prior = dist.HalfNormal(1.0)
    model = hm.RVModel(extensions=(hm.Jitter(obs_unit="km/s"),))
    null, null_prior = hm.null_model(model, _rv_prior(jitter=QD(jitter_prior, "km/s")))

    samples = _run(null_prior, null, data, n_prior_samples=100_000)
    assert "jitter" in samples.nonlinear
    assert samples.n_samples > 0

    # One-dimensional integral over the jitter prior.
    lp = effective_linear_prior_from_prior(null_prior, null)
    s = jnp.linspace(1e-6, 8.0, 4001)
    ln_l = jax.vmap(lambda x: null.log_prob({"jitter": x}, data, linear_priors=lp))(s)
    ln_z = jax.scipy.special.logsumexp(ln_l + jitter_prior.log_prob(s)) + jnp.log(
        s[1] - s[0]
    )
    meta = samples.metadata
    assert abs(meta["ln_Z_int"] - float(ln_z)) < 5 * meta["ln_Z_int_mcse"] + 1e-3


class TestGaiaNull:
    @staticmethod
    def _setup(**prior_kwargs: object) -> tuple:
        data, _ = simulate_gaia_epoch_astrometry(
            seed=3,
            n_obs=40,
            period=Q(100.0, "day"),
            eccentricity=0.2,
            semi_major_axis=Q(0.0, "mas"),
            parallax=Q(20.0, "mas"),
            mu_alpha=Q(15.0, "mas/yr"),
            mu_delta=Q(-8.0, "mas/yr"),
            al_error=Q(0.5, "mas"),
        )
        prior = hm.StandardGaiaAstrometry().default_prior(
            period_min=Q(10.0, "day"),
            period_max=Q(1000.0, "day"),
            sigma_a0=Q(5.0, "AU"),
            sigma_parallax=Q(30.0, "mas"),
            sigma_pos=Q(100.0, "mas"),
            sigma_vtan=Q(50.0, "km/s"),
            **prior_kwargs,
        )
        null, null_prior = hm.null_model(hm.AlongScanAstrometryModel(), prior)
        return data, null, null_prior

    def test_sampled_parallax(self):
        # The default proper-motion priors read parallax, so it is drawn from its
        # prior like a nonlinear parameter and the evidence is a Monte Carlo sum.
        data, null, null_prior = self._setup()
        samples = _run(null_prior, null, data, n_prior_samples=20_000)
        assert samples.nonlinear == {}
        assert set(samples.linear) == {"ra0", "dec0", "pmra", "pmdec", "parallax"}
        assert samples.metadata["ln_Z_int_ess"] < 20_000
        assert np.isfinite(samples.metadata["ln_Z_int"])
        assert abs(float(samples.median("parallax").value) - 20.0) < 1.0

    def test_scale_parallax_leaves_nothing_to_sample(self):
        data, null, null_prior = self._setup(scale_parallax=Q(20.0, "mas"))
        samples = _run(null_prior, null, data, n_prior_samples=500)
        expected = null.log_prob({}, data, linear_priors=null_prior.linear_priors)
        assert samples.metadata["ln_Z_int"] == pytest.approx(float(expected), rel=1e-12)
        assert samples.n_samples == 500


class TestNoPriorLibrary:
    """With nothing to sample, prior libraries are refused in favour of run()."""

    @staticmethod
    def _null() -> tuple:
        return hm.null_model(hm.RVModel(), _rv_prior())

    def test_prior_sample(self):
        null, null_prior = self._null()
        with pytest.raises(
            ValueError, match=r"nothing to sample.*RejectionSampler\.run"
        ):
            null_prior.sample(100, key=jax.random.key(0), model=null)

    def test_make_prior_cache(self, tmp_path):
        null, null_prior = self._null()
        path = tmp_path / "null.h5"
        with pytest.raises(
            ValueError, match=r"nothing to sample.*RejectionSampler\.run"
        ):
            make_prior_cache(
                null_prior, null, 100, path, key=jax.random.key(0), return_logprobs=True
            )
        assert not path.exists()

    def test_run_with_samples_in_memory(self):
        # A companion library carries columns the null does not use; it is
        # refused for the same reason as an empty one.
        null, null_prior = self._null()
        library = _rv_prior().sample(100, key=jax.random.key(0), model=hm.RVModel())
        sampler = RejectionSampler(null_prior, null)
        with pytest.raises(
            ValueError, match=r"nothing to sample.*RejectionSampler\.run"
        ):
            sampler.run_with_samples(_rv_data(), library, key=jax.random.key(1))

    def test_run_with_samples_hdf5(self, tmp_path):
        null, null_prior = self._null()
        path = tmp_path / "companion.h5"
        make_prior_cache(_rv_prior(), hm.RVModel(), 100, path, key=jax.random.key(0))
        sampler = RejectionSampler(null_prior, null)
        with pytest.raises(
            ValueError, match=r"nothing to sample.*RejectionSampler\.run"
        ):
            sampler.run_with_samples(_rv_data(), path, key=jax.random.key(1))


class TestNumpyro:
    def test_no_sample_site_raises(self):
        data = _rv_data()
        null, null_prior = hm.null_model(hm.RVModel(), _rv_prior())
        init = _run(null_prior, null, data, n_prior_samples=10)
        sampler = NumpyroSampler(null_prior, null)
        with pytest.raises(ValueError, match="Use RejectionSampler") as run_err:
            sampler.run(data, key=jax.random.key(1), init_samples=init)
        assert "marginalized=False" in str(run_err.value)
        # optimize has no `marginalized` argument, so it is not suggested there.
        with pytest.raises(ValueError, match="Use RejectionSampler") as opt_err:
            sampler.optimize(init[:1], data, key=jax.random.key(1))
        assert "marginalized=False" not in str(opt_err.value)

    @pytest.mark.parametrize("jitter", [False, True])
    def test_runs_when_there_is_a_site(self, jitter):
        # With jitter the marginalized model samples jitter; without, the
        # unmarginalized model samples v_sys.
        data = _rv_data(jitter=1.0)
        exts = (hm.Jitter(obs_unit="km/s"),) if jitter else ()
        kwargs = {"jitter": QD(dist.HalfNormal(1.0), "km/s")} if jitter else {}
        null, null_prior = hm.null_model(
            hm.RVModel(extensions=exts), _rv_prior(**kwargs)
        )
        init = _run(null_prior, null, data, n_prior_samples=1000)
        samples = NumpyroSampler(null_prior, null).run(
            data,
            key=jax.random.key(1),
            init_samples=init,
            marginalized=jitter,
            num_warmup=100,
            num_samples=100,
            num_chains=1,
            progress_bar=False,
        )
        assert samples.n_samples == 100
        assert ("jitter" in samples) == jitter
        assert abs(float(samples.median("v_sys").value) - 3.0) < 1.5
