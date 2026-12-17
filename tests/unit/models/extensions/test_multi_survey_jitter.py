"""Unit tests for the MultiSurveyJitter extension (per-instrument jitter)."""

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import pytest
from unxt import Q

import harv.models as hm
from harv.data import AlongScanAstrometryData, RVData, SourceData
from harv.distributions import QuantityDistribution as QD
from harv.models import RVModel
from harv.models.extensions import (
    AbstractExtension,
    Jitter,
    MultiSurveyJitter,
    MultiSurveyOffset,
)
from harv.samplers import RejectionSampler
from harv.samplers.samples import Samples

try:
    import matplotlib.pyplot as plt

    from harv.plot import plot_rv

    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# Two instruments, 3 + 2 observations, stacked in that order.
INDEX = jnp.array([0, 0, 0, 1, 1])
NAMES = ("keck", "apf")

NL_ORBIT = {
    "period": Q(100.0, "day"),
    "eccentricity": 0.2,
    "phase_peri": 0.1,
    "arg_peri": Q(1.0, "rad"),
}
LINEAR_PRIORS = {
    "rv_semiamp": QD(dist.Normal(5.0, 5.0), "km/s"),
    "v_sys": QD(dist.Normal(0.0, 10.0), "km/s"),
}


def _rv(times, rv, err, time_ref=None) -> RVData:
    kwargs = {} if time_ref is None else {"time_ref": Q(time_ref, "day")}
    return RVData(
        time=Q(jnp.asarray(times, dtype=float), "day"),
        rv=Q(jnp.asarray(rv, dtype=float), "km/s"),
        rv_err=Q(jnp.asarray(err, dtype=float), "km/s"),
        **kwargs,
    )


@pytest.fixture
def source_data() -> SourceData:
    return SourceData(
        keck=_rv([0.0, 40.0, 90.0], [1.0, -2.0, 0.5], [0.5, 0.5, 0.5]),
        apf=_rv([20.0, 70.0], [1.5, -1.5], [0.3, 0.3]),
    )


@pytest.fixture
def stacked(source_data) -> RVData:
    return source_data.stacked_by_type(RVData)


# ======================================================================
# Construction and parameters
# ======================================================================


class TestConstruction:
    def test_is_extension(self):
        assert isinstance(MultiSurveyJitter(INDEX, NAMES), AbstractExtension)

    def test_extra_params(self):
        ext = MultiSurveyJitter(INDEX, NAMES, "km/s")
        params = ext.extra_params()
        assert [p.name for p in params] == ["jitter_keck", "jitter_apf"]
        assert all(not p.linear for p in params)
        assert all(p.unit == "km/s" for p in params)

    def test_custom_prefix(self):
        ext = MultiSurveyJitter(INDEX, NAMES, prefix="s_")
        assert ext.param_names() == ("s_keck", "s_apf")

    def test_accepts_lists(self):
        ext = MultiSurveyJitter([0, 1, 1], ["keck", "apf"])
        assert isinstance(ext.instrument_index, jax.Array)
        assert ext.instrument_names == ("keck", "apf")

    def test_index_must_be_1d(self):
        with pytest.raises(ValueError, match="1-d"):
            MultiSurveyJitter(jnp.zeros((3, 2), dtype=int), NAMES)

    def test_index_must_be_integer(self):
        with pytest.raises(TypeError, match="integer"):
            MultiSurveyJitter(jnp.array([0.0, 1.0]), NAMES)

    def test_names_must_be_nonempty(self):
        with pytest.raises(ValueError, match="at least one"):
            MultiSurveyJitter(jnp.array([0, 0]), ())

    def test_names_must_be_unique(self):
        with pytest.raises(ValueError, match="unique"):
            MultiSurveyJitter(INDEX, ("keck", "keck"))


# ======================================================================
# Hooks
# ======================================================================


class TestHooks:
    def test_modify_design_matrix_passthrough(self):
        ext = MultiSurveyJitter(INDEX, NAMES)
        X = jnp.ones((5, 2))
        assert jnp.array_equal(ext.modify_design_matrix(X, None, {}), X)

    def test_modify_covariance_diagonal(self):
        ext = MultiSurveyJitter(INDEX, NAMES)
        cov = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ext.modify_covariance(
            cov, None, {"jitter_keck": 2.0, "jitter_apf": 3.0}
        )
        assert jnp.allclose(result, jnp.array([5.0, 6.0, 7.0, 13.0, 14.0]))

    def test_modify_covariance_full_only_touches_diagonal(self):
        ext = MultiSurveyJitter(INDEX, NAMES)
        cov = jnp.full((5, 5), 0.1) + jnp.eye(5)
        result = ext.modify_covariance(
            cov, None, {"jitter_keck": 2.0, "jitter_apf": 3.0}
        )
        expected = cov + jnp.diag(jnp.array([4.0, 4.0, 4.0, 9.0, 9.0]))
        assert jnp.allclose(result, expected)

    def test_single_instrument_matches_jitter(self):
        cov = jnp.array([1.0, 4.0, 9.0])
        multi = MultiSurveyJitter(jnp.zeros(3, dtype=int), ("keck",))
        assert jnp.allclose(
            multi.modify_covariance(cov, None, {"jitter_keck": 0.7}),
            Jitter().modify_covariance(cov, None, {"jitter": 0.7}),
        )

    def test_under_jit_and_vmap(self):
        ext = MultiSurveyJitter(INDEX, NAMES)
        cov = jnp.ones(5)

        @jax.jit
        @jax.vmap
        def _cov(a, b):
            return ext.modify_covariance(cov, None, {"jitter_keck": a, "jitter_apf": b})

        result = _cov(jnp.array([0.0, 1.0]), jnp.array([2.0, 3.0]))
        assert result.shape == (2, 5)
        assert jnp.allclose(result[1], jnp.array([2.0, 2.0, 2.0, 10.0, 10.0]))


# ======================================================================
# With RVModel
# ======================================================================


class TestWithRVModel:
    def test_param_roles(self, source_data):
        model = RVModel(
            extensions=(MultiSurveyJitter.from_source_data(source_data, RVData),)
        )
        assert {"jitter_keck", "jitter_apf"} <= set(model._all_nonlinear_names())
        assert not {"jitter_keck", "jitter_apf"} & set(model._all_linear_names())

    def test_log_prob_matches_hand_inflated_errors(self, source_data, stacked):
        """Per-instrument jitter == no extension with sqrt(err**2 + s_inst**2)."""
        jitters = {"jitter_keck": 0.3, "jitter_apf": 1.2}
        model = RVModel(
            extensions=(MultiSurveyJitter.from_source_data(source_data, RVData),)
        )
        lp = model.log_prob(
            {**NL_ORBIT, **jitters}, stacked, linear_priors=LINEAR_PRIORS
        )

        s = jnp.array([0.3, 0.3, 0.3, 1.2, 1.2])
        err = jnp.sqrt(stacked.rv_err.value**2 + s**2)
        inflated = RVData(
            time=stacked.time,
            rv=stacked.rv,
            rv_err=Q(err, "km/s"),
            time_ref=stacked.time_ref,
        )
        lp_ref = RVModel().log_prob(NL_ORBIT, inflated, linear_priors=LINEAR_PRIORS)
        assert jnp.allclose(lp, lp_ref)

    def test_equal_jitters_match_shared_jitter(self, source_data, stacked):
        multi = RVModel(
            extensions=(MultiSurveyJitter.from_source_data(source_data, RVData),)
        )
        shared = RVModel(extensions=(Jitter(),))
        lp_multi = multi.log_prob(
            {**NL_ORBIT, "jitter_keck": 0.7, "jitter_apf": 0.7},
            stacked,
            linear_priors=LINEAR_PRIORS,
        )
        lp_shared = shared.log_prob(
            {**NL_ORBIT, "jitter": 0.7}, stacked, linear_priors=LINEAR_PRIORS
        )
        assert jnp.allclose(lp_multi, lp_shared)

    def test_zero_jitters_match_no_extension(self, source_data, stacked):
        multi = RVModel(
            extensions=(MultiSurveyJitter.from_source_data(source_data, RVData),)
        )
        lp_multi = multi.log_prob(
            {**NL_ORBIT, "jitter_keck": 0.0, "jitter_apf": 0.0},
            stacked,
            linear_priors=LINEAR_PRIORS,
        )
        lp_none = RVModel().log_prob(NL_ORBIT, stacked, linear_priors=LINEAR_PRIORS)
        assert jnp.allclose(lp_multi, lp_none)

    def test_with_offsets_no_name_clash(self, source_data):
        stacked, indicator, offset_names = source_data.indicator_data_by_type(
            RVData, reference="keck"
        )
        model = RVModel(
            extensions=(
                MultiSurveyOffset(indicator, offset_names, "km/s"),
                MultiSurveyJitter.from_source_data(source_data, RVData, "km/s"),
            )
        )
        assert "apf" in model._all_linear_names()
        assert "jitter_apf" in model._all_nonlinear_names()
        lp = model.log_prob(
            {**NL_ORBIT, "jitter_keck": 0.2, "jitter_apf": 0.5},
            stacked,
            linear_priors={**LINEAR_PRIORS, "apf": QD(dist.Normal(0.0, 5.0), "km/s")},
        )
        assert jnp.isfinite(lp)

    def test_rejection_sampler_requires_all_jitter_priors(self, source_data, stacked):
        ext = MultiSurveyJitter.from_source_data(source_data, RVData, "km/s")
        prior = hm.StandardRV().default_prior(
            period_min=Q(1.0, "day"),
            period_max=Q(1_000.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(50.0, "km/s"),
            jitter_keck=QD(dist.HalfNormal(1.0), "km/s"),
        )
        sampler = RejectionSampler(prior, RVModel(extensions=(ext,)))
        with pytest.raises(ValueError, match="jitter_apf"):
            sampler.run(
                stacked,
                n_prior_samples=8,
                max_posterior_samples=2,
                key=jax.random.key(0),
            )


# ======================================================================
# Convenience constructors
# ======================================================================


class TestFromSourceData:
    def test_index_and_names(self, source_data):
        ext = MultiSurveyJitter.from_source_data(source_data, RVData, "km/s")
        assert ext.instrument_names == ("keck", "apf")
        assert ext.instrument_index.tolist() == [0, 0, 0, 1, 1]
        assert ext.obs_unit == "km/s"

    def test_ignores_other_data_types(self):
        gaia = AlongScanAstrometryData(
            time=Q(jnp.array([0.0, 100.0]), "day"),
            al_position=Q(jnp.array([0.1, -0.2]), "mas"),
            al_position_err=Q(jnp.array([0.01, 0.01]), "mas"),
            scan_angle=Q(jnp.array([0.5, 1.2]), "rad"),
            parallax_factor=jnp.array([0.3, -0.1]),
        )
        data = SourceData(
            keck=_rv([0.0, 10.0], [1.0, 2.0], [0.1, 0.1]),
            gaia=gaia,
            apf=_rv([5.0], [1.0], [0.1]),
        )
        ext = MultiSurveyJitter.from_source_data(data, RVData)
        assert ext.instrument_names == ("keck", "apf")
        assert ext.instrument_index.tolist() == [0, 0, 1]

    def test_order_matches_stacked_by_type(self, source_data):
        ext = MultiSurveyJitter.from_source_data(source_data, RVData)
        stacked = source_data.stacked_by_type(RVData)
        # keck rows carry keck's errors (0.5), apf rows apf's (0.3).
        expected_err = jnp.where(ext.instrument_index == 0, 0.5, 0.3)
        assert jnp.allclose(stacked.rv_err.value, expected_err)

    def test_prefix_passed_through(self, source_data):
        ext = MultiSurveyJitter.from_source_data(source_data, RVData, prefix="s_")
        assert ext.param_names() == ("s_keck", "s_apf")


class TestPriors:
    def test_default_for_all(self):
        ext = MultiSurveyJitter(INDEX, NAMES, "km/s")
        d = QD(dist.HalfNormal(1.0), "km/s")
        assert ext.priors(d) == {"jitter_keck": d, "jitter_apf": d}

    def test_per_instrument_override(self):
        ext = MultiSurveyJitter(INDEX, NAMES, "km/s")
        d = QD(dist.HalfNormal(1.0), "km/s")
        wide = QD(dist.HalfNormal(5.0), "km/s")
        priors = ext.priors(d, apf=wide)
        assert priors["jitter_keck"] is d
        assert priors["jitter_apf"] is wide

    def test_all_overrides_without_default(self):
        ext = MultiSurveyJitter(INDEX, NAMES, "km/s")
        d = QD(dist.HalfNormal(1.0), "km/s")
        assert set(ext.priors(keck=d, apf=d)) == {"jitter_keck", "jitter_apf"}

    def test_unknown_instrument_raises(self):
        ext = MultiSurveyJitter(INDEX, NAMES)
        with pytest.raises(ValueError, match="Unknown instrument"):
            ext.priors(dist.HalfNormal(1.0), harps=dist.HalfNormal(1.0))

    def test_missing_without_default_raises(self):
        ext = MultiSurveyJitter(INDEX, NAMES)
        with pytest.raises(ValueError, match="apf"):
            ext.priors(keck=dist.HalfNormal(1.0))

    def test_feeds_default_prior(self):
        ext = MultiSurveyJitter(INDEX, NAMES, "km/s")
        prior = hm.StandardRV().default_prior(
            period_min=Q(1.0, "day"),
            period_max=Q(1_000.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(50.0, "km/s"),
            **ext.priors(QD(dist.HalfNormal(1.0), "km/s")),
        )
        assert {"jitter_keck", "jitter_apf"} <= set(prior.extension_priors)


# ======================================================================
# Plotting
# ======================================================================

N = 10  # mock posterior draws


def _jitter_samples(jitters: dict[str, float]) -> Samples:
    nonlinear = {
        "period": Q(jnp.linspace(90.0, 110.0, N), "day"),
        "eccentricity": Q(jnp.linspace(0.0, 0.3, N), ""),
        "phase_peri": Q(jnp.linspace(0.0, 1.0, N), ""),
        "arg_peri": Q(jnp.linspace(0.0, 3.14, N), "rad"),
        **{k: Q(jnp.full(N, v), "km/s") for k, v in jitters.items()},
    }
    linear = {
        "rv_semiamp": Q(jnp.linspace(3.0, 7.0, N), "km/s"),
        "v_sys": Q(jnp.linspace(-1.0, 1.0, N), "km/s"),
    }
    return Samples(
        nonlinear=nonlinear,
        linear=linear,
        model_type="RVModel",
        metadata={"time_ref": 0.0},
    )


def _errorbar_heights(ax) -> list[float]:
    """Full height of the first error bar in every errorbar line collection."""
    heights = []
    for coll in ax.collections:
        segments = coll.get_segments() if hasattr(coll, "get_segments") else []
        heights.extend(float(seg[1, 1] - seg[0, 1]) for seg in segments)
    return heights


def _two_instruments(n: int = 6) -> SourceData:
    return SourceData(
        a=_rv(jnp.linspace(0.0, 100.0, n), jnp.zeros(n), jnp.full(n, 0.5), 50.0),
        b=_rv(jnp.linspace(1.0, 101.0, n), jnp.zeros(n), jnp.full(n, 0.5), 50.0),
    )


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib is required for plotting")
class TestPlotRV:
    # Widened bar = 2 * sqrt(0.5**2 + jitter**2).
    EXPECTED_A = 2 * (0.25 + 1.0**2) ** 0.5
    EXPECTED_B = 2 * (0.25 + 3.0**2) ** 0.5

    def _model(self, data):
        return RVModel(
            extensions=(MultiSurveyJitter.from_source_data(data, RVData, "km/s"),)
        )

    def test_source_data_uses_each_instruments_jitter(self):
        data = _two_instruments()
        samples = _jitter_samples({"jitter_a": 1.0, "jitter_b": 3.0})
        ax = plot_rv(samples, data, model=self._model(data), n_samples=2)
        heights = _errorbar_heights(ax)
        assert any(h == pytest.approx(self.EXPECTED_A) for h in heights)
        assert any(h == pytest.approx(self.EXPECTED_B) for h in heights)
        plt.close("all")

    def test_stacked_data_plots(self):
        data = _two_instruments()
        samples = _jitter_samples({"jitter_a": 1.0, "jitter_b": 3.0})
        ax = plot_rv(
            samples,
            data.stacked_by_type(RVData),
            model=self._model(data),
            n_samples=2,
        )
        heights = _errorbar_heights(ax)
        assert any(h == pytest.approx(self.EXPECTED_A) for h in heights)
        assert any(h == pytest.approx(self.EXPECTED_B) for h in heights)
        plt.close("all")

    def test_unmatched_dataset_names_raise(self):
        model = self._model(_two_instruments())
        renamed = SourceData(x=_two_instruments()["a"], y=_two_instruments()["b"])
        samples = _jitter_samples({"jitter_a": 1.0, "jitter_b": 3.0})
        with pytest.raises(ValueError, match="Cannot plot dataset 'x'"):
            plot_rv(samples, renamed, model=model, n_samples=2)
        plt.close("all")
