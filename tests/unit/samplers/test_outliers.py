"""The outlier-mixture estimator (``harv.samplers._outliers``) and its sampler plumbing.

The estimate must be unbiased for the marginal likelihood, which for small N is the
exact sum over all 2^N flag vectors of p(b | f) G(theta, b)
(``docs/outlier-likelihood.md``, Eqs. marginal-sum and unbiased).
"""

import itertools

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.special import logsumexp
from scipy.stats import ks_2samp
from unxt import Q

import harv
import harv.models as hm
from harv import GaiaAstrometryData, GaiaAstrometryModel, JointModel, RVData, RVModel
from harv.data import SourceData
from harv.distributions import QD
from harv.models.extensions import OutlierMixture
from harv.models.extensions.outliers import FLAG_KEY
from harv.models.parameterizations import ThieleInnesGaiaAstrometry
from harv.samplers import NumpyroSampler, RejectionSampler, Samples, rejection
from harv.samplers import _outliers as outliers_module
from harv.samplers._outliers import (
    estimate_log_likelihood,
    has_outlier_mixture,
    with_flags,
)

RV_LP = {
    "rv_semiamp": QD(dist.Normal(5.0, 5.0), "km/s"),
    "v_sys": QD(dist.Normal(0.0, 10.0), "km/s"),
}
RV_NL = {
    "period": Q(100.0, "day"),
    "eccentricity": 0.3,
    "phase_peri": 0.1,
    "arg_peri": Q(1.0, "rad"),
}


def _rv(n=8, seed=0, err=1.0) -> RVData:
    """RV points from a K = 6 km/s orbit with two outliers."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 200, n))
    model_rv = 6.0 * np.cos(2 * np.pi * t / 100.0 + 0.3)
    rv = model_rv + rng.normal(0, err, n)
    rv[[1, n - 2]] += [15.0, -12.0]
    return RVData(time=Q(t, "day"), rv=Q(rv, "km/s"), rv_err=Q(np.full(n, err), "km/s"))


def _exact_ln_marginal(model, values, data, linear_priors, f, n, flag_key=FLAG_KEY):
    """ln sum_b p(b|f) G(theta, b), enumerating all 2^n flag vectors."""
    flags = jnp.array(list(itertools.product([0.0, 1.0], repeat=n)))
    ln_g = jax.vmap(
        lambda b: model.log_prob(
            {**values, flag_key: b}, data, linear_priors=linear_priors
        )
    )(flags)
    k = flags.sum(1)
    return logsumexp(ln_g + k * jnp.log(f) + (n - k) * jnp.log1p(-f))


def _check_unbiased(model, values, data, linear_priors, exact, n_keys=4000):
    est = jax.jit(
        jax.vmap(
            lambda k: estimate_log_likelihood(
                model, values, data, linear_priors, None, k
            )[0]
        )
    )(jr.split(jr.key(1), n_keys))
    ratio = np.exp(np.asarray(est) - float(exact))
    mean, se = ratio.mean(), ratio.std() / np.sqrt(n_keys)
    assert abs(mean - 1.0) < 4 * se + 1e-3, (mean, se)
    return ratio


class TestEstimator:
    def test_unbiased_for_an_rv_model(self):
        model = RVModel(extensions=(OutlierMixture(scale=Q(10.0, "km/s")),))
        values = {**RV_NL, "outlier_fraction": 0.2}
        data = _rv()
        exact = _exact_ln_marginal(model, values, data, RV_LP, 0.2, 8)
        ratio = _check_unbiased(model, values, data, RV_LP, exact)
        assert 0.5 < np.median(ratio) < 2.0  # typical draws are accurate, too

    def test_unbiased_with_a_jacobian_correction(self):
        """ThieleInnes with the correction: ln G(theta, b) must carry it too."""
        rng = np.random.default_rng(3)
        n = 8
        pos = rng.normal(0.0, 0.2, n)
        pos[2] += 3.0
        data = GaiaAstrometryData(
            time=Q(np.linspace(0.0, 1200.0, n), "day"),
            al_position=Q(pos, "mas"),
            al_position_err=Q(np.full(n, 0.2), "mas"),
            scan_angle=Q(rng.uniform(0, 2 * np.pi, n), "rad"),
            parallax_factor=jnp.asarray(rng.uniform(-1, 1, n)),
        )
        ti = ThieleInnesGaiaAstrometry(a_floor=0.01, apply_jacobian_correction=True)
        model = GaiaAstrometryModel(
            parameterization=ti, extensions=(OutlierMixture(scale=Q(2.0, "mas")),)
        )
        lp = {
            "ra0": QD(dist.Normal(0.0, 5.0), "mas"),
            "dec0": QD(dist.Normal(0.0, 5.0), "mas"),
            "pmra": QD(dist.Normal(0.0, 5.0), "mas/yr"),
            "pmdec": QD(dist.Normal(0.0, 5.0), "mas/yr"),
            "parallax": QD(dist.Normal(2.0, 1.0), "mas"),
            **{f"ti_{c}": QD(dist.Normal(0.0, 1.0), "mas") for c in "ABFG"},
        }
        values = {
            "period": Q(400.0, "day"),
            "eccentricity": 0.2,
            "phase_peri": 0.3,
            "outlier_fraction": 0.15,
        }
        exact = _exact_ln_marginal(model, values, data, lp, 0.15, n)
        _check_unbiased(model, values, data, lp, exact)

    @pytest.mark.parametrize("tied", [True, False], ids=["joint-path", "per-component"])
    def test_unbiased_for_a_joint_model(self, tied):
        rng = np.random.default_rng(42)
        n_ast = 10
        astro = GaiaAstrometryData(
            time=Q(np.linspace(0.0, 1500.0, n_ast), "day"),
            al_position=Q(rng.normal(0.0, 0.3, n_ast), "mas"),
            al_position_err=Q(np.full(n_ast, 0.1), "mas"),
            scan_angle=Q(rng.uniform(0, 2 * np.pi, n_ast), "rad"),
            parallax_factor=jnp.asarray(rng.uniform(-1, 1, n_ast)),
        )
        data = SourceData(rv=_rv(6, seed=4), astro=astro)
        model = JointModel.for_rv_and_gaia(
            components={
                "rv": RVModel(extensions=(OutlierMixture(scale=Q(10.0, "km/s")),)),
                "astro": GaiaAstrometryModel(),
            }
        )
        lp = {
            "astro.ra0": QD(dist.Normal(0.0, 10.0), "mas"),
            "astro.dec0": QD(dist.Normal(0.0, 10.0), "mas"),
            "astro.pmra": QD(dist.Normal(0.0, 20.0), "mas/yr"),
            "astro.pmdec": QD(dist.Normal(0.0, 20.0), "mas/yr"),
            "astro.parallax": QD(dist.Normal(5.0, 1.0), "mas"),
            "astro.semi_major_axis": QD(dist.Normal(0.0, 2.0), "mas"),
            "rv.v_sys": QD(dist.Normal(0.0, 10.0), "km/s"),
        }
        if not tied:
            lp["rv.rv_semiamp"] = QD(dist.Normal(0.0, 30.0), "km/s")
        values = {
            "period": Q(100.0, "day"),
            "eccentricity": 0.3,
            "phase_peri": 0.1,
            "arg_peri": Q(1.0, "rad"),
            "lon_asc_node": Q(2.0, "rad"),
            "cos_i": 0.4,
            "astro.parallax": jnp.asarray(5.0),
            "rv.outlier_fraction": 0.2,
        }
        exact = _exact_ln_marginal(model, values, data, lp, 0.2, 6, f"rv.{FLAG_KEY}")
        _check_unbiased(model, values, data, lp, exact, n_keys=2000)
        _, flags = estimate_log_likelihood(model, values, data, lp, None, jr.key(0))
        assert set(flags) == {"rv"}
        assert flags["rv"].shape == (6,)

    def test_deterministic_given_the_key(self):
        model = RVModel(extensions=(OutlierMixture(scale=Q(10.0, "km/s")),))
        values = {**RV_NL, "outlier_fraction": 0.2}
        a = estimate_log_likelihood(model, values, _rv(), RV_LP, None, jr.key(7))
        b = estimate_log_likelihood(model, values, _rv(), RV_LP, None, jr.key(7))
        assert jnp.array_equal(a[0], b[0])
        assert jnp.array_equal(a[1], b[1])

    def test_flags_reproduce_the_flag_conditional_marginal(self, monkeypatch):
        """The returned flags are the ones G(theta, b) was evaluated at.

        With the proposal set to the prior pmf (ALPHA = 1), p(b|f) / pi(b) = 1 and
        the estimate is exactly G(theta, b) at the returned flags.
        """
        monkeypatch.setattr(outliers_module, "ALPHA", 1.0)
        model = RVModel(extensions=(OutlierMixture(scale=Q(10.0, "km/s")),))
        values = {**RV_NL, "outlier_fraction": 0.2}
        for seed in range(5):
            ln_hat, b = estimate_log_likelihood(
                model, values, _rv(), RV_LP, None, jr.key(seed)
            )
            assert set(np.unique(np.asarray(b))) <= {0.0, 1.0}
            ln_g = model.log_prob(
                with_flags(model, values, b), _rv(), linear_priors=RV_LP
            )
            assert jnp.allclose(ln_hat, ln_g, rtol=1e-12)

    def test_flags_flag_the_obvious_outlier(self):
        model = RVModel(extensions=(OutlierMixture(scale=Q(10.0, "km/s")),))
        values = {**RV_NL, "outlier_fraction": 0.2}
        _, b = estimate_log_likelihood(model, values, _rv(), RV_LP, None, jr.key(3))
        assert float(b[1]) == 1.0  # the 15-sigma outlier


def test_has_outlier_mixture():
    assert has_outlier_mixture(
        RVModel(extensions=(OutlierMixture(scale=Q(1, "km/s")),))
    )
    assert not has_outlier_mixture(RVModel())


# --- the samplers ---------------------------------------------------------------------

SCALE = Q(10.0, "km/s")


def _prior():
    return hm.StandardRV().default_prior(
        period_min=Q(50.0, "day"),
        period_max=Q(200.0, "day"),
        sigma_K0=Q(10.0, "km/s"),
        sigma_v0=Q(10.0, "km/s"),
        outlier_fraction=dist.Beta(1.0, 10.0),
    )


def _outlier_model() -> RVModel:
    return RVModel(extensions=(OutlierMixture(scale=SCALE),))


class TestRejectionSampler:
    def test_run_samples_the_fraction_and_identifies_the_outliers(self):
        data = _rv(16, seed=5)
        s = RejectionSampler(_prior(), _outlier_model()).run(
            data, key=jr.key(0), n_prior_samples=2**17, top_k=64
        )
        assert set(s.nonlinear) >= {"period", "outlier_fraction"}
        assert set(s.linear) == {"rv_semiamp", "v_sys"}
        assert bool(jnp.all(jnp.isfinite(s.ln_likelihood)))
        p_out = np.average(
            np.asarray(s.outlier_probability(data, _outlier_model())),
            axis=0,
            weights=np.asarray(s["weight"]),
        )
        assert p_out[[1, 14]].min() > 0.9  # the injected outliers
        assert np.delete(p_out, [1, 14]).max() < 0.5

    def test_matches_rejection_on_the_exact_marginal(self):
        """Same prior library: rejection on Ghat vs on the exact 2^N sum (KS)."""
        data, model, prior = _rv(5, seed=2, err=3.0), _outlier_model(), _prior()
        library = prior.sample(2**17, key=jr.key(11), model=model)
        got = RejectionSampler(prior, model).run_with_samples(
            data, library, key=jr.key(12)
        )
        values = {
            k: (q if k in ("period", "arg_peri") else q.value)
            for k, q in library.nonlinear.items()
        }
        lp = prior.linear_priors
        flags = jnp.array(list(itertools.product([0.0, 1.0], repeat=5)))
        k_out = flags.sum(1)

        def ln_exact(v):
            ln_g = jax.vmap(
                lambda b: model.log_prob({**v, FLAG_KEY: b}, data, linear_priors=lp)
            )(flags)
            f = v["outlier_fraction"]
            return logsumexp(ln_g + k_out * jnp.log(f) + (5 - k_out) * jnp.log1p(-f))

        ln_l = jax.jit(lambda vs: jax.lax.map(ln_exact, vs, batch_size=1024))(values)
        u = jr.uniform(jr.key(13), ln_l.shape)
        keep = np.asarray(jnp.log(u) < ln_l - ln_l.max())
        assert keep.sum() > 100
        assert got.n_samples > 100
        for name in ("period", "outlier_fraction"):
            exact_draws = np.asarray(library.nonlinear[name].value)[keep]
            p = ks_2samp(exact_draws, np.asarray(got.nonlinear[name].value)).pvalue
            assert p > 0.01, (name, p)

    def test_in_memory_and_disk_libraries_agree(self, tmp_path):
        data, model, prior = _rv(10, seed=1), _outlier_model(), _prior()
        sampler = RejectionSampler(prior, model, batch_size=1000)
        path = tmp_path / "prior.h5"
        harv.make_prior_cache(prior, model, 5000, path, key=jr.key(1))
        library = Samples.from_hdf5(path)
        runs = [
            sampler.run_with_samples(data, library, key=jr.key(2), top_k=20),
            sampler.run_with_samples(
                data, path, key=jr.key(2), top_k=20, randomize_prior_order=True
            ),
            sampler.run_with_samples(
                data, path, key=jr.key(2), top_k=20, randomize_prior_order=False
            ),
        ]
        for other in runs[1:]:
            for group in ("nonlinear", "linear"):
                for k, q in getattr(runs[0], group).items():
                    np.testing.assert_allclose(
                        getattr(other, group)[k].value, q.value, rtol=1e-10
                    )
            np.testing.assert_allclose(other.ln_likelihood, runs[0].ln_likelihood)

    def test_selected_rows_reproduce_their_stored_estimates(self):
        """A selected row's flags are re-derived from fold_in(fold_in(key, 5), i)."""
        data, model, prior = _rv(10, seed=1), _outlier_model(), _prior()
        library = prior.sample(3000, key=jr.key(1), model=model)
        key = jr.key(2)
        s = RejectionSampler(prior, model, batch_size=1000).run_with_samples(
            data, library, key=key, top_k=10
        )
        lib_period = np.asarray(library.nonlinear["period"].value)
        for j in range(s.n_samples):
            i = int(np.flatnonzero(lib_period == s.nonlinear["period"].value[j])[0])
            values = {
                k: (q[i] if k in ("period", "arg_peri") else q.value[i])
                for k, q in library.nonlinear.items()
            }
            flag_key = jr.fold_in(jr.fold_in(key, 5), i)
            ln_hat, _ = estimate_log_likelihood(
                model, values, data, prior.linear_priors, None, flag_key
            )
            assert jnp.allclose(ln_hat, s.ln_likelihood[j], rtol=1e-10)

    def test_chunk_rows_carry_their_global_draw_index(self):
        """A chunk at ``offset`` keys row j's flags by ``offset + j`` (chunked run)."""
        data, model, prior = _rv(10, seed=1), _outlier_model(), _prior()
        sampler = RejectionSampler(prior, model, batch_size=100)
        prepared = rejection._prepare_sampler_model(prior, model, None)
        flag_key = jr.key(7)
        rows, ln_l = sampler._sample_prior_and_evaluate_batched(
            model,
            jr.key(1),
            150,
            prepared.nonlinear_extension_priors,
            prepared.effective_linear_prior or {},
            prepared.effective_marginalized_names,
            data,
            flag_key=flag_key,
            offset=jnp.asarray(1000),
        )
        index = rows.pop(rejection._DRAW_INDEX)
        np.testing.assert_array_equal(index, 1000 + np.arange(150))
        wrapped = rejection._wrap_unit_values(
            rows, prior.nonlinear_priors, model._base_nonlinear_names()
        )
        ln_hat = jax.vmap(
            lambda v, k: estimate_log_likelihood(
                model, v, data, prior.linear_priors, None, k
            )[0]
        )(wrapped, rejection._flag_keys(flag_key, index))
        np.testing.assert_allclose(ln_hat, ln_l, rtol=1e-10)

    @pytest.mark.parametrize("top_k", [None, 10])
    def test_chunked_run(self, top_k):
        data, model, prior = _rv(10, seed=1), _outlier_model(), _prior()
        s = RejectionSampler(
            prior, model, batch_size=500, max_samples_in_memory=1000
        ).run(data, key=jr.key(0), n_prior_samples=2500, top_k=top_k)
        assert s.n_samples > 0
        assert rejection._DRAW_INDEX not in s.nonlinear
        assert np.isfinite(np.asarray(s.linear["v_sys"].value)).all()

    def test_summary_describes_the_extension(self):
        text = RejectionSampler(_prior(), _outlier_model()).summary()
        assert "OutlierMixture(scale=10 km / s)" in text
        assert "outlier_fraction (ext)" in text

    def test_requires_an_outlier_fraction_prior(self):
        prior = hm.StandardRV().default_prior(
            period_min=Q(50.0, "day"),
            period_max=Q(200.0, "day"),
            sigma_K0=Q(10.0, "km/s"),
            sigma_v0=Q(10.0, "km/s"),
        )
        with pytest.raises(ValueError, match="outlier_fraction"):
            RejectionSampler(prior, _outlier_model()).run(
                _rv(), key=jr.key(0), n_prior_samples=100
            )


class TestNumpyroSampler:
    @pytest.fixture(scope="class")
    def init(self):
        data = _rv(16, seed=5)
        s = RejectionSampler(_prior(), _outlier_model()).run(
            data, key=jr.key(0), n_prior_samples=2**15, top_k=4
        )
        return data, s

    def test_marginalized_run_and_optimize_raise(self, init):
        data, s = init
        sampler = NumpyroSampler(_prior(), _outlier_model())
        with pytest.raises(NotImplementedError, match="marginalized=False"):
            sampler.run(data, key=jr.key(1), init_samples=s, marginalized=True)
        with pytest.raises(NotImplementedError, match="marginalized=False"):
            sampler.optimize(s, data, key=jr.key(1))

    def test_explicit_run_samples_the_mixture(self, init):
        data, s = init
        out = NumpyroSampler(_prior(), _outlier_model()).run(
            data,
            key=jr.key(1),
            init_samples=s,
            marginalized=False,
            num_chains=1,
            num_warmup=100,
            num_samples=100,
            progress_bar=False,
        )
        f = np.asarray(out.nonlinear["outlier_fraction"].value)
        assert f.shape == (100,)
        assert np.all((f > 0) & (f < 1))
        assert {"rv_semiamp", "v_sys"} <= set(out.linear)
