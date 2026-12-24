"""Tests for NumpyroSampler.optimize().

Refines posterior samples to the local MAP with one jitted, vmapped BFGS solve
over all of them. Tests verify that refined samples have higher posterior
density than the warm-start input, that batching changes neither the result
nor the number of traces, and that the joint model path is supported.
"""

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as ndist
import pytest
from numpyro.infer.util import log_density
from unxt import Q

import harv.models as hm
import harv.samplers.numpyro as hn
from harv.data import AlongScanAstrometryData, RVData, SourceData
from harv.distributions import QD
from harv.kepler.orbits import (
    astrometric_orbit_at_times,
    campbell_from_thiele_innes,
    mean_anomaly,
    rv_at_times,
    thiele_innes_from_campbell,
    true_anomaly_from_mean,
)
from harv.kepler.orbits import (
    astrometric_orbit_at_times as _astrom,
)
from harv.models._helpers import _evaluate_nonlinear_log_prior
from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.extensions import Jitter
from harv.models.joint import JointModel
from harv.models.parameterizations.gaia import ThieleInnesGaiaAstrometry
from harv.models.priors import HarvPrior
from harv.models.rv import RVModel
from harv.samplers.numpyro import NumpyroSampler
from harv.samplers.samples import Samples

# ---------------------------------------------------------------------------
# Synthetic RV fixture: a single off-mode "warm-start" sample
# ---------------------------------------------------------------------------


TRUE_PERIOD = Q(73.2, "day")
TRUE_ECC = 0.18
TRUE_PHASE_PERI = 0.42
TRUE_ARG_PERI = Q(1.1, "rad")
TRUE_K = Q(8.0, "km/s")
TRUE_V_SYS = Q(-0.3, "km/s")


@pytest.fixture(scope="module")
def rv_data_and_truth():
    """Synthetic RV data generated from a known orbit."""
    times = Q(jnp.linspace(0.0, 200.0, 20), "day")
    time_peri = TRUE_PHASE_PERI * TRUE_PERIOD
    rv_true = rv_at_times(
        times, TRUE_PERIOD, TRUE_ECC, time_peri, TRUE_ARG_PERI, TRUE_K, TRUE_V_SYS
    )
    rng = np.random.default_rng(0)
    noise = Q(jnp.asarray(rng.normal(0.0, 0.5, size=20)), "km/s")
    rv = rv_true + noise
    rv_err = Q(jnp.ones(20) * 0.5, "km/s")
    return RVData(time=times, rv=rv, rv_err=rv_err)


@pytest.fixture
def rv_sampler(rv_data_and_truth):
    """NumpyroSampler configured for the synthetic RV data."""
    prior = hm.StandardRV().default_prior(
        period_min=Q(30.0, "day"),
        period_max=Q(150.0, "day"),
        sigma_K0=Q(20.0, "km/s"),
        sigma_v0=Q(20.0, "km/s"),
    )
    return NumpyroSampler(prior, RVModel())


@pytest.fixture(scope="module")
def off_mode_sample() -> Samples:
    return Samples(
        nonlinear={
            "period": Q(jnp.array([74.5]), "day"),
            "eccentricity": Q(jnp.array([0.25]), ""),
            "phase_peri": Q(jnp.array([0.50]), ""),
            "arg_peri": Q(jnp.array([1.4]), "rad"),
        },
        linear={
            "rv_semiamp": Q(jnp.array([7.0]), "km/s"),
            "v_sys": Q(jnp.array([0.5]), "km/s"),
        },
        model_type="RVModel",
        metadata={"time_ref": 0.0},
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rv_case(rv_data_and_truth):
    prior = hm.StandardRV().default_prior(
        period_min=Q(30.0, "day"),
        period_max=Q(150.0, "day"),
        sigma_K0=Q(20.0, "km/s"),
        sigma_v0=Q(20.0, "km/s"),
    )
    sampler = NumpyroSampler(prior, RVModel())
    warm = Samples(
        nonlinear={
            "period": Q(jnp.array([74.5, 72.0]), "day"),
            "eccentricity": Q(jnp.array([0.25, 0.10]), ""),
            "phase_peri": Q(jnp.array([0.50, 0.35]), ""),
            "arg_peri": Q(jnp.array([1.4, 0.8]), "rad"),
        },
        linear={
            "rv_semiamp": Q(jnp.array([7.0, 9.0]), "km/s"),
            "v_sys": Q(jnp.array([0.5, -0.8]), "km/s"),
        },
        model_type="RVModel",
        metadata={"time_ref": 0.0},
    )
    refined = sampler.optimize(warm, rv_data_and_truth, key=jax.random.key(0))
    return sampler, rv_data_and_truth, warm, refined


@pytest.fixture(scope="module")
def rv_map_case(rv_data_and_truth, off_mode_sample):
    """Cached single-sample RV MAP used by deterministic-mean checks."""
    prior = hm.StandardRV().default_prior(
        period_min=Q(30.0, "day"),
        period_max=Q(150.0, "day"),
        sigma_K0=Q(20.0, "km/s"),
        sigma_v0=Q(20.0, "km/s"),
    )
    sampler = NumpyroSampler(prior, RVModel())
    refined = sampler.optimize(
        off_mode_sample, rv_data_and_truth, key=jax.random.key(0)
    )
    return sampler, rv_data_and_truth, refined


class TestNumpyroSamplerOptimize:
    """Tests for NumpyroSampler.optimize()."""

    def test_refines_to_higher_logposterior(self, rv_case):
        """Refined samples have higher (or equal) ln_posterior than warm starts."""

        rv_sampler, rv_data_and_truth, off_mode_samples, refined = rv_case

        model = rv_sampler.model
        prior_nl = rv_sampler.prior.nonlinear_priors
        eff_lp = rv_sampler.prior.linear_priors

        for i in range(off_mode_samples.n_samples):
            warm_nl = {
                "period": off_mode_samples.nonlinear["period"][i],
                "eccentricity": off_mode_samples.nonlinear["eccentricity"][i].value,
                "phase_peri": off_mode_samples.nonlinear["phase_peri"][i].value,
                "arg_peri": off_mode_samples.nonlinear["arg_peri"][i],
            }
            warm_lik = float(
                model.log_prob(warm_nl, rv_data_and_truth, linear_priors=eff_lp)
            )
            warm_prior = float(
                _evaluate_nonlinear_log_prior(
                    prior_nl,
                    {
                        "period": warm_nl["period"].value,
                        "eccentricity": warm_nl["eccentricity"],
                        "phase_peri": warm_nl["phase_peri"],
                        "arg_peri": warm_nl["arg_peri"].value,
                    },
                )
            )
            warm_lpost = warm_lik + warm_prior
            refined_lpost = float(refined.ln_posterior[i])
            assert refined_lpost >= warm_lpost - 1e-3, (
                f"sample {i}: refined ln_post={refined_lpost} did not improve "
                f"over warm-start ln_post={warm_lpost}"
            )

    def test_refines_toward_truth(self, rv_case):
        """Period of refined samples is closer to the true period."""
        *_, off_mode_samples, refined = rv_case

        true_p = float(TRUE_PERIOD.value)
        warm_dp = np.abs(
            np.asarray(off_mode_samples.nonlinear["period"].value) - true_p
        )
        refined_dp = np.abs(np.asarray(refined.nonlinear["period"].value) - true_p)
        # At least one of the warm samples should refine closer to truth.
        assert (refined_dp <= warm_dp + 1e-3).any()

    def test_preserves_sample_count_and_keys(self, rv_case):
        """Refined Samples has same shape and key set as input."""
        *_, off_mode_samples, refined = rv_case
        assert refined.n_samples == off_mode_samples.n_samples
        assert set(refined.nonlinear) == set(off_mode_samples.nonlinear)
        assert set(refined.linear) == set(off_mode_samples.linear)
        assert refined.ln_likelihood is not None
        assert refined.ln_prior is not None
        assert refined.ln_likelihood.shape == (off_mode_samples.n_samples,)

    def test_linear_params_are_deterministic(self, rv_map_case):
        """Linear params at the MAP are the conditional mean (no RNG wobble).

        Different ``seed`` arguments should produce identical linear values
        because ``optimize`` returns the conditional posterior mean for the
        marginalized linear parameters.
        """
        rv_sampler, rv_data_and_truth, refined = rv_map_case
        nonlinear_values = {
            "period": refined.nonlinear["period"][0],
            "eccentricity": refined.nonlinear["eccentricity"][0].value,
            "phase_peri": refined.nonlinear["phase_peri"][0].value,
            "arg_peri": refined.nonlinear["arg_peri"][0],
        }

        mean_a = rv_sampler.model.sample_conditional_linear(
            nonlinear_values,
            rv_data_and_truth,
            key=jax.random.key(1),
            linear_priors=rv_sampler.prior.linear_priors,
            use_mean=True,
        )
        mean_b = rv_sampler.model.sample_conditional_linear(
            nonlinear_values,
            rv_data_and_truth,
            key=jax.random.key(999),
            linear_priors=rv_sampler.prior.linear_priors,
            use_mean=True,
        )

        for name in refined.linear:
            assert jnp.allclose(
                mean_a[name],
                mean_b[name],
                rtol=1e-5,
                atol=1e-6,
            ), f"linear param {name} differs between seeds"
            assert jnp.allclose(
                mean_a[name],
                refined.linear[name].value[0],
                rtol=1e-5,
                atol=1e-6,
            ), f"linear param {name} does not match optimize() output"

    def test_empty_samples_raises(self, rv_sampler, rv_data_and_truth):
        """Calling optimize() on an empty Samples raises ValueError."""
        empty = Samples(
            nonlinear={
                "period": Q(jnp.array([]), "day"),
                "eccentricity": Q(jnp.array([]), ""),
                "phase_peri": Q(jnp.array([]), ""),
                "arg_peri": Q(jnp.array([]), "rad"),
            },
            linear={
                "rv_semiamp": Q(jnp.array([]), "km/s"),
                "v_sys": Q(jnp.array([]), "km/s"),
            },
            model_type="RVModel",
            metadata={},
        )
        with pytest.raises(ValueError, match="no samples"):
            rv_sampler.optimize(empty, rv_data_and_truth, key=jax.random.key(0))


@pytest.fixture(scope="module")
def rv_one_at_a_time(rv_case):
    """rv_case's warm starts optimized one call each, and loss traces per call.

    The last count is for all of them in one call. A Python side effect in
    ``log_density``, which only the loss calls, counts the traces.
    """
    sampler, data, warm, _ = rv_case
    calls: list[None] = []

    def counting_log_density(*args: object, **kwargs: object) -> object:
        calls.append(None)
        return log_density(*args, **kwargs)

    singles, counts = [], []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hn, "log_density", counting_log_density)
        for part in [warm[i : i + 1] for i in range(warm.n_samples)] + [warm]:
            calls.clear()
            singles.append(sampler.optimize(part, data, key=jax.random.key(0)))
            counts.append(len(calls))
    return singles[:-1], counts


class TestOptimizeBatched:
    """All samples share one jitted, vmapped BFGS solve."""

    def test_loss_traces_do_not_grow_with_samples(self, rv_one_at_a_time):
        _, counts = rv_one_at_a_time
        assert counts[0] > 0
        assert counts == [counts[0]] * len(counts)

    def test_batched_matches_one_at_a_time(self, rv_case, rv_one_at_a_time):
        # Equal ln_posterior is the contract; the parameters may wander a little
        # along a flat direction (e.g. arg_peri near e = 0), and one that runs to
        # a boundary (e -> 0, ~1e-13) is only equal absolutely.
        *_, refined = rv_case
        singles, _ = rv_one_at_a_time
        for i, single in enumerate(singles):
            np.testing.assert_allclose(
                refined.ln_posterior[i], single.ln_posterior[0], rtol=1e-8
            )
            for name in refined.nonlinear:
                np.testing.assert_allclose(
                    refined.nonlinear[name].value[i],
                    single.nonlinear[name].value[0],
                    rtol=1e-3,
                    atol=1e-9,
                    err_msg=name,
                )


def test_site_missing_from_samples_is_optimized(rv_data_and_truth, off_mode_sample):
    """A jitter site the warm start lacks starts from a uniform draw and refines."""
    prior = hm.StandardRV().default_prior(
        period_min=Q(30.0, "day"),
        period_max=Q(150.0, "day"),
        sigma_K0=Q(20.0, "km/s"),
        sigma_v0=Q(20.0, "km/s"),
        jitter=QD(ndist.HalfNormal(1.0), "km/s"),
    )
    sampler = NumpyroSampler(prior, RVModel(extensions=(Jitter(obs_unit="km/s"),)))
    assert "jitter" not in off_mode_sample.nonlinear
    # max_passes=0 returns the starting point itself; the same key draws the
    # same starting jitter.
    start, refined = (
        sampler.optimize(
            off_mode_sample, rv_data_and_truth, key=jax.random.key(0), max_passes=m
        )
        for m in (0, 2)
    )
    assert refined.nonlinear["jitter"].shape == (1,)
    assert bool(jnp.isfinite(refined.ln_posterior).all())
    assert float(refined.ln_posterior[0]) > float(start.ln_posterior[0])
    assert not np.isclose(
        float(refined.nonlinear["jitter"].value[0]),
        float(start.nonlinear["jitter"].value[0]),
    )


def test_nan_warm_start_raises(rv_case):
    sampler, data, warm, _ = rv_case
    bad = Samples(
        nonlinear={**warm.nonlinear, "eccentricity": Q(jnp.array([0.1, jnp.nan]), "")},
        linear=warm.linear,
        model_type="RVModel",
    )
    with pytest.raises(
        ValueError, match=r"sample\(s\) \[1\], whose values include NaN"
    ):
        sampler.optimize(bad, data, key=jax.random.key(0))


def test_float32_warm_start(
    rv_sampler, rv_data_and_truth, off_mode_sample, rv_map_case
):
    """A float32 warm start is cast to the loss's dtype rather than failing."""
    *_, refined64 = rv_map_case

    def f32(values: dict[str, Q]) -> dict[str, Q]:
        return {k: Q(v.value.astype(jnp.float32), v.unit) for k, v in values.items()}

    sample32 = Samples(
        nonlinear=f32(off_mode_sample.nonlinear),
        linear=f32(off_mode_sample.linear),
        model_type="RVModel",
    )
    assert sample32.nonlinear["period"].value.dtype == jnp.float32
    refined32 = rv_sampler.optimize(sample32, rv_data_and_truth, key=jax.random.key(0))
    np.testing.assert_allclose(
        refined32.ln_posterior, refined64.ln_posterior, rtol=1e-6
    )


def test_missing_parallax_is_redrawn_until_finite():
    """A negative parallax draw makes the parallax-scaled priors undefined.

    The default proper-motion and semi-major-axis priors read the explicit
    parallax site, so a warm start without parallax draws it on (-2, 2) mas and
    about half the draws give a NaN log density. Those samples redraw, as
    numpyro's ``find_valid_initial_params`` does, rather than fail. With 16
    samples, a first draw with no negative parallax has odds of 2**-16.
    """
    n_obs, n = 20, 16
    data = AlongScanAstrometryData(
        time=Q(jnp.linspace(0.0, 1000.0, n_obs), "day"),
        al_position=Q(jnp.zeros(n_obs), "mas"),
        al_position_err=Q(jnp.full(n_obs, 0.1), "mas"),
        scan_angle=Q(jnp.linspace(0.0, 6.0, n_obs), "rad"),
        parallax_factor=jnp.sin(jnp.linspace(0.0, 12.0, n_obs)),
    )
    prior = hm.StandardGaiaAstrometry().default_prior(
        period_min=Q(100.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_a0=Q(1.0, "AU"),
        sigma_pos=Q(10.0, "mas"),
        sigma_vtan=Q(50.0, "km/s"),
        parallax=QD(ndist.Normal(1.0, 1.0), "mas"),
    )
    values = {
        "period": Q(300.0, "day"),
        "eccentricity": Q(0.2, ""),
        "phase_peri": Q(0.3, ""),
        "arg_peri": Q(1.0, "rad"),
        "lon_asc_node": Q(2.0, "rad"),
        "cos_i": Q(0.5, ""),
    }
    samples = Samples(
        nonlinear={k: Q(jnp.full(n, v.value), v.unit) for k, v in values.items()},
        linear={},
        model_type="AlongScanAstrometryModel",
    )
    refined = NumpyroSampler(prior, AlongScanAstrometryModel()).optimize(
        samples, data, key=jax.random.key(0), max_passes=1
    )
    assert bool(jnp.isfinite(refined.ln_posterior).all())


def test_ravel_inits():
    shapes = {"a": (), "b": (2,)}
    init = {"a": jnp.array([0.5, -0.5, 1.5], dtype=jnp.float32)}
    u0, missing, unravel = hn._ravel_inits(init, shapes, 3)
    assert u0.shape == (3, 3)
    assert u0.dtype == jnp.result_type(float)
    np.testing.assert_array_equal(missing, [False, True, True])
    rows = [unravel(u) for u in u0]
    np.testing.assert_allclose([r["a"] for r in rows], init["a"])
    assert np.isnan(np.stack([r["b"] for r in rows])).all()  # until drawn

    # A single sample's init is a scalar per site.
    u1, _, _ = hn._ravel_inits({"a": jnp.asarray(0.5)}, {"a": ()}, 1)
    np.testing.assert_allclose(u1, [[0.5]])


class TestDrawMissing:
    # Column 1 is missing; the loss is undefined where it is negative.
    missing = jnp.array([False, True])

    @staticmethod
    def loss(u: jax.Array) -> jax.Array:
        return jnp.where(u[1] < 0, jnp.nan, jnp.sum(u**2))

    def test_redraws_only_the_missing_columns_of_bad_rows(self):
        # With 12 rows, a first draw with no negative value has odds of 2**-12.
        u0 = jnp.stack([jnp.linspace(-1.0, 1.0, 12), jnp.full(12, jnp.nan)], axis=1)
        u, bad = hn._draw_missing(self.loss, u0, self.missing, jax.random.key(0))
        assert not bad.any()
        np.testing.assert_array_equal(u[:, 0], u0[:, 0])
        assert np.all((u[:, 1] >= 0.0) & (u[:, 1] < 2.0))

    def test_reports_rows_no_draw_fixes(self):
        u0 = jnp.array([[jnp.nan, jnp.nan], [0.5, jnp.nan]])
        _, bad = hn._draw_missing(
            self.loss, u0, self.missing, jax.random.key(0), tries=5
        )
        np.testing.assert_array_equal(bad, [True, False])


class TestBfgsRestarts:
    def test_quadratic_converges(self):
        c = jnp.array([1.0, -2.0, 3.0])
        u, change = hn._bfgs_restarts(
            lambda u: jnp.sum((u - c) ** 2), jnp.zeros(3), 10, 1e-8
        )
        np.testing.assert_allclose(u, c, atol=1e-6)
        assert change < 1e-8

    @pytest.fixture
    def step_by_one(self, monkeypatch):
        """Each "BFGS pass" moves +1 along every axis; the loss decides the rest."""
        monkeypatch.setattr(
            hn,
            "minimize",
            lambda loss, u, **_: SimpleNamespace(x=u + 1.0, fun=loss(u + 1.0)),
        )

    @pytest.mark.usefixtures("step_by_one")
    def test_nan_pass_keeps_the_best_finite_point(self):
        def loss(u: jax.Array) -> jax.Array:
            return jnp.where(u[0] > 1.5, jnp.nan, -u[0])  # downhill, then NaN

        u, change = hn._bfgs_restarts(loss, jnp.zeros(1), 5, 1e-4)
        assert 1.0 <= u[0] <= 1.5  # the first pass, or a finite step past it
        assert not change < 1e-4

    @pytest.mark.usefixtures("step_by_one")
    def test_uphill_pass_never_replaces_the_start(self):
        def bowl(u: jax.Array) -> jax.Array:
            return jnp.sum(u**2)

        u, _ = hn._bfgs_restarts(bowl, jnp.zeros(2), 3, 1e-4)
        np.testing.assert_allclose(u, [0.0, 0.0])

    def test_pass_is_scored_at_the_point_it_returns(self):
        """jax's BFGS can report the loss of a point other than the one it returns.

        A log-scale coordinate, flat below the mode and overflowing above it, plus
        a stiff direction: from some of these starts a pass ends where the loss is
        inf (or no better) while it reports a good one. Every start must recover.
        """

        def loss(u: jax.Array) -> jax.Array:
            return 0.5 * jnp.exp(2 * u[0]) - u[0] + 5e3 * (u[1] - 1.0) ** 2

        starts = jnp.stack([jnp.linspace(-20.0, -5.0, 61), jnp.full(61, 1.01)], 1)

        @jax.jit
        @jax.vmap
        def run(u: jax.Array) -> tuple[jax.Array, jax.Array]:
            return hn._bfgs_restarts(loss, u, 10, 1e-4)

        u, change = run(starts)
        np.testing.assert_allclose(u, np.tile([0.0, 1.0], (61, 1)), atol=1e-3)
        assert np.all(change < 1e-4)


def test_latent_shapes():
    def model() -> None:
        numpyro.sample("a", ndist.Normal(0.0, 1.0))
        # A simplex has one unconstrained coordinate fewer than constrained.
        numpyro.sample("w", ndist.Dirichlet(jnp.ones(3)))
        numpyro.factor("ln_lik", 0.0)

    assert hn._latent_shapes(hn._latent_sites(model)) == {"a": (), "w": (2,)}


# ---------------------------------------------------------------------------
# JointModel path
# ---------------------------------------------------------------------------


@pytest.fixture
def joint_sampler_and_data():
    """Combined RV + astrometry JointModel sampler + data."""
    n_ast = 8
    times_ast = Q(jnp.linspace(0.0, 1000.0, n_ast), "day")
    astro_data = AlongScanAstrometryData(
        time=times_ast,
        al_position=Q(jnp.zeros(n_ast), "mas"),
        al_position_err=Q(jnp.ones(n_ast) * 0.1, "mas"),
        scan_angle=Q(jnp.linspace(0.0, 3.14, n_ast), "rad"),
        parallax_factor=jnp.full(n_ast, 0.5),
    )
    n_rv = 4
    times_rv = Q(jnp.linspace(0.0, 800.0, n_rv), "day")
    rv_data = RVData(
        time=times_rv,
        rv=Q(jnp.zeros(n_rv), "km/s"),
        rv_err=Q(jnp.ones(n_rv) * 1.0, "km/s"),
    )

    linear = {
        "astro.ra0": QD(ndist.Normal(0.0, 100.0), "mas"),
        "astro.dec0": QD(ndist.Normal(0.0, 100.0), "mas"),
        "astro.pmra": QD(ndist.Normal(0.0, 50.0), "mas/yr"),
        "astro.pmdec": QD(ndist.Normal(0.0, 50.0), "mas/yr"),
        "astro.parallax": QD(ndist.Normal(3.0, 1.0), "mas"),
        "astro.semi_major_axis": QD(ndist.Normal(0.0, 50.0), "mas"),
        "rv.rv_semiamp": QD(ndist.Normal(0.0, 30.0), "km/s"),
        "rv.v_sys": QD(ndist.Normal(0.0, 30.0), "km/s"),
    }
    nonlinear = {
        "period": QD(ndist.Normal(300.0, 50.0), "day"),
        "eccentricity": ndist.TruncatedNormal(0.3, 0.2, low=0.0, high=1.0),
        "phase_peri": ndist.Uniform(0.0, 1.0),
        "cos_i": ndist.Uniform(-1.0, 1.0),
        "arg_peri": QD(ndist.Uniform(0.0, 2.0 * jnp.pi), "rad"),
        "lon_asc_node": QD(ndist.Uniform(0.0, 2.0 * jnp.pi), "rad"),
    }
    prior = HarvPrior(nonlinear_priors=nonlinear, linear_priors=linear)
    joint = JointModel.for_rv_and_gaia(
        components={"astro": AlongScanAstrometryModel(), "rv": RVModel()}
    )
    return NumpyroSampler(prior, joint), SourceData(astro=astro_data, rv=rv_data)


@pytest.fixture
def joint_off_mode_samples() -> Samples:
    """One warm-start sample for the JointModel."""
    nonlinear = {
        "period": Q(jnp.array([310.0]), "day"),
        "eccentricity": Q(jnp.array([0.20]), ""),
        "phase_peri": Q(jnp.array([0.50]), ""),
        "arg_peri": Q(jnp.array([1.4]), "rad"),
        "cos_i": Q(jnp.array([0.30]), ""),
        "lon_asc_node": Q(jnp.array([2.0]), "rad"),
    }
    linear = {
        "ra0": Q(jnp.array([0.5]), "mas"),
        "dec0": Q(jnp.array([0.5]), "mas"),
        "pmra": Q(jnp.array([1.0]), "mas/yr"),
        "pmdec": Q(jnp.array([1.0]), "mas/yr"),
        "parallax": Q(jnp.array([3.5]), "mas"),
        "semi_major_axis": Q(jnp.array([2.0]), "mas"),
        "rv_semiamp": Q(jnp.array([4.0]), "km/s"),
        "v_sys": Q(jnp.array([0.0]), "km/s"),
    }
    return Samples(
        nonlinear=nonlinear,
        linear=linear,
        model_type="JointModel",
        metadata={"time_ref": 0.0},
    )


class TestNumpyroSamplerOptimizeJoint:
    """Tests for NumpyroSampler.optimize() with a JointModel."""

    def test_optimize_jointmodel(self, joint_sampler_and_data, joint_off_mode_samples):
        """optimize() works for JointModel and populates logprobs."""
        sampler, data = joint_sampler_and_data
        refined = sampler.optimize(
            joint_off_mode_samples, data, key=jax.random.key(0), max_passes=2
        )
        assert refined.n_samples == 1
        assert refined.ln_likelihood is not None
        assert refined.ln_prior is not None
        assert jnp.isfinite(refined.ln_posterior).all()


# ---------------------------------------------------------------------------
# Thiele-Innes parameterization path -- regression for Gaia BH3-style bug
# ---------------------------------------------------------------------------


@pytest.fixture(scope="class")
def ti_data_and_truth():
    """Synthetic Gaia astrometry data from a known orbit, TI design."""
    n = 30
    # Baseline ~600 days, period ~400 days -> ~1.5 orbits (well-conditioned
    # enough that BFGS converges reliably; the test still exercises the
    # conditional-mean code path).
    times = Q(jnp.linspace(0.0, 600.0, n), "day")
    scan_angle = Q(jnp.linspace(0.0, 6.0 * jnp.pi, n) % (2 * jnp.pi), "rad")
    parallax_factor = jnp.sin(jnp.linspace(0.0, 4.0 * jnp.pi, n))

    true_period = Q(400.0, "day")
    true_ecc = 0.3
    true_phase = 0.4
    true_arg_peri = Q(0.8, "rad")
    true_cos_i = Q(0.6, "")
    true_Omega = Q(1.5, "rad")
    true_a = Q(2.0, "mas")
    true_pmra = Q(8.0, "mas/yr")
    true_pmdec = Q(-4.0, "mas/yr")
    true_parallax = Q(3.0, "mas")

    time_peri = true_phase * true_period
    dra, ddec = astrometric_orbit_at_times(
        times,
        true_period,
        true_ecc,
        time_peri,
        true_arg_peri,
        true_cos_i,
        true_Omega,
        true_a,
    )
    sin_psi = jnp.sin(scan_angle.value)
    cos_psi = jnp.cos(scan_angle.value)
    dt_yr = (times.value - 0.0) / 365.25
    al_truth = (
        dra.value * sin_psi
        + ddec.value * cos_psi
        + true_pmra.value * dt_yr * sin_psi
        + true_pmdec.value * dt_yr * cos_psi
        + true_parallax.value * parallax_factor
    )
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.05, size=n)
    al = Q(jnp.asarray(al_truth + noise), "mas")
    al_err = Q(jnp.ones(n) * 0.05, "mas")
    data = AlongScanAstrometryData(
        time=times,
        al_position=al,
        al_position_err=al_err,
        scan_angle=scan_angle,
        parallax_factor=parallax_factor,
    )
    # Pre-compute true TI constants for the warm-start fixture.
    ti_A, ti_B, ti_F, ti_G = thiele_innes_from_campbell(
        true_a, true_arg_peri, true_Omega, true_cos_i
    )
    return data, {
        "period": true_period,
        "eccentricity": true_ecc,
        "phase_peri": true_phase,
        "arg_peri": true_arg_peri,
        "cos_i": true_cos_i,
        "lon_asc_node": true_Omega,
        "semi_major_axis": true_a,
        "pmra": true_pmra,
        "pmdec": true_pmdec,
        "parallax": true_parallax,
        "ti_A": ti_A,
        "ti_B": ti_B,
        "ti_F": ti_F,
        "ti_G": ti_G,
    }


@pytest.fixture(scope="class")
def ti_sampler(ti_data_and_truth):
    """NumpyroSampler with TI parameterization."""
    prior = HarvPrior(
        nonlinear_priors={
            "period": QD(ndist.Normal(400.0, 50.0), "day"),
            "eccentricity": ndist.TruncatedNormal(0.3, 0.2, low=0.0, high=1.0),
            "phase_peri": ndist.Uniform(0.0, 1.0),
        },
        linear_priors={
            "ra0": QD(ndist.Normal(0.0, 100.0), "mas"),
            "dec0": QD(ndist.Normal(0.0, 100.0), "mas"),
            "pmra": QD(ndist.Normal(0.0, 50.0), "mas/yr"),
            "pmdec": QD(ndist.Normal(0.0, 50.0), "mas/yr"),
            "parallax": QD(ndist.Normal(3.0, 1.0), "mas"),
            "ti_A": QD(ndist.Normal(0.0, 10.0), "mas"),
            "ti_B": QD(ndist.Normal(0.0, 10.0), "mas"),
            "ti_F": QD(ndist.Normal(0.0, 10.0), "mas"),
            "ti_G": QD(ndist.Normal(0.0, 10.0), "mas"),
        },
    )
    model = AlongScanAstrometryModel(
        parameterization=ThieleInnesGaiaAstrometry(orientation_prior="gaussian")
    )
    return NumpyroSampler(prior, model)


@pytest.fixture(scope="class")
def ti_off_mode_samples(ti_data_and_truth) -> Samples:
    """Warm-start sample near truth in TI coordinates."""
    _, truth = ti_data_and_truth
    nonlinear = {
        "period": Q(jnp.array([float(truth["period"].value) * 1.02]), "day"),
        "eccentricity": Q(jnp.array([float(truth["eccentricity"]) + 0.05]), ""),
        "phase_peri": Q(jnp.array([float(truth["phase_peri"]) + 0.03]), ""),
    }
    linear = {
        "ra0": Q(jnp.array([0.0]), "mas"),
        "dec0": Q(jnp.array([0.0]), "mas"),
        "pmra": Q(jnp.array([float(truth["pmra"].value) + 0.5]), "mas/yr"),
        "pmdec": Q(jnp.array([float(truth["pmdec"].value) - 0.5]), "mas/yr"),
        "parallax": Q(jnp.array([float(truth["parallax"].value) + 0.2]), "mas"),
        "ti_A": Q(jnp.array([float(truth["ti_A"].value) * 1.1]), "mas"),
        "ti_B": Q(jnp.array([float(truth["ti_B"].value) * 1.1]), "mas"),
        "ti_F": Q(jnp.array([float(truth["ti_F"].value) * 1.1]), "mas"),
        "ti_G": Q(jnp.array([float(truth["ti_G"].value) * 1.1]), "mas"),
    }
    return Samples(
        nonlinear=nonlinear,
        linear=linear,
        model_type="AlongScanAstrometryModel",
        metadata={"time_ref": 0.0},
    )


@pytest.fixture(scope="class")
def ti_case(ti_sampler, ti_data_and_truth, ti_off_mode_samples):
    """Cached TI optimize result reused across assertions."""
    data, truth = ti_data_and_truth
    refined = ti_sampler.optimize(ti_off_mode_samples, data, key=jax.random.key(0))
    campbell = refined.thiele_innes_to_campbell()
    return ti_sampler, data, truth, refined, campbell


class TestNumpyroSamplerOptimizeThieleInnes:
    """Regression tests for the TI parameterization + sub-orbit coverage case.

    The Gaia BH3 case study uses ThieleInnesGaiaAstrometry with sub-orbit data
    coverage. The conditional posterior over (ti_A, ti_B, ti_F, ti_G) is highly
    correlated; a random draw can be far from the conditional mean along the
    degenerate direction, and the nonlinear TI -> Campbell conversion amplifies
    that noise. `optimize` must return the conditional posterior mean (= MAP)
    for linear parameters, not a random draw.
    """

    def test_optimize_ti_returns_valid_campbell(self, ti_case):
        """After optimize, TI -> Campbell conversion gives valid elements.

        With the ``use_mean=True`` policy the converted Campbell elements are
        deterministic and physically valid: ``semi_major_axis > 0``, ``cos_i``
        in ``[-1, 1]`` (signed so prograde/retrograde orbits round-trip), and
        angles in ``[0, 2pi]``.
        """
        _, _, _, _, campbell = ti_case
        a = campbell.linear["semi_major_axis"][0].value
        cos_i = campbell.nonlinear["cos_i"][0].value
        arg_peri = campbell.nonlinear["arg_peri"][0].value
        omega = campbell.nonlinear["lon_asc_node"][0].value
        assert float(a) > 0.0
        assert -1.0 <= float(cos_i) <= 1.0
        assert 0.0 <= float(arg_peri) < 2 * float(jnp.pi) + 1e-6
        assert 0.0 <= float(omega) < 2 * float(jnp.pi) + 1e-6

    def test_optimize_ti_linear_params_deterministic(self, ti_case):
        """TI constants returned by optimize are RNG-free (conditional mean)."""
        ti_sampler, data, _, refined, _ = ti_case
        nonlinear_values = {
            "period": refined.nonlinear["period"][0],
            "eccentricity": refined.nonlinear["eccentricity"][0].value,
            "phase_peri": refined.nonlinear["phase_peri"][0].value,
        }

        mean_a = ti_sampler.model.sample_conditional_linear(
            nonlinear_values,
            data,
            key=jax.random.key(1),
            linear_priors=ti_sampler.prior.linear_priors,
            use_mean=True,
        )
        mean_b = ti_sampler.model.sample_conditional_linear(
            nonlinear_values,
            data,
            key=jax.random.key(999),
            linear_priors=ti_sampler.prior.linear_priors,
            use_mean=True,
        )
        for name in ("ti_A", "ti_B", "ti_F", "ti_G", "ra0", "dec0", "parallax"):
            assert jnp.allclose(
                mean_a[name],
                mean_b[name],
                rtol=1e-5,
                atol=1e-6,
            ), f"{name} differs across seeds"
            assert jnp.allclose(
                mean_a[name],
                refined.linear[name].value[0],
                rtol=1e-5,
                atol=1e-6,
            ), f"{name} does not match optimize() output"


@pytest.fixture(scope="class")
def bh3_like_data_and_truth():
    """Synthetic Gaia AL data with sub-orbit baseline (~30% of one period)."""

    n = 60
    true_period = Q(4000.0, "day")
    baseline = Q(1200.0, "day")  # ~30% of one orbit
    times = Q(jnp.linspace(0.0, float(baseline.value), n), "day")
    # Use explicit time_ref=0 so phase_peri matches the data-generation convention.
    # (Default time_ref is mean(times), which would shift the orbital phase.)
    time_ref = Q(0.0, "day")
    rng = np.random.default_rng(42)
    scan_angle = Q(jnp.asarray(rng.uniform(0.0, 2 * jnp.pi, n)), "rad")
    parallax_factor = jnp.asarray(rng.uniform(-1.0, 1.0, n))

    true_ecc = 0.7
    true_phase = 0.1
    true_arg_peri = Q(1.5, "rad")
    true_cos_i = Q(0.93, "")  # ~22 deg, similar to BH3
    true_Omega = Q(2.2, "rad")
    true_a = Q(3.0, "mas")
    true_pmra = Q(-5.0, "mas/yr")
    true_pmdec = Q(3.0, "mas/yr")
    true_parallax = Q(1.67, "mas")
    true_ra0 = Q(0.0, "mas")
    true_dec0 = Q(0.0, "mas")

    # Note: the model internally interprets phase_peri as relative to
    # data.time_ref, so the absolute time_peri used here must be
    # time_ref + phase*period.
    time_peri = time_ref + true_phase * true_period
    dra, ddec = _astrom(
        times,
        true_period,
        true_ecc,
        time_peri,
        true_arg_peri,
        true_cos_i,
        true_Omega,
        true_a,
    )
    sin_psi = jnp.sin(scan_angle.value)
    cos_psi = jnp.cos(scan_angle.value)
    dt_yr = (times.value - float(time_ref.value)) / 365.25
    al_truth = (
        true_ra0.value * sin_psi
        + true_dec0.value * cos_psi
        + dra.value * sin_psi
        + ddec.value * cos_psi
        + true_pmra.value * dt_yr * sin_psi
        + true_pmdec.value * dt_yr * cos_psi
        + true_parallax.value * parallax_factor
    )
    sigma_al = 0.1  # mas
    noise = rng.normal(0.0, sigma_al, size=n)
    al = Q(jnp.asarray(al_truth + noise), "mas")
    al_err = Q(jnp.ones(n) * sigma_al, "mas")
    data = AlongScanAstrometryData(
        time=times,
        al_position=al,
        al_position_err=al_err,
        scan_angle=scan_angle,
        parallax_factor=parallax_factor,
        time_ref=time_ref,
    )

    ti_A, ti_B, ti_F, ti_G = thiele_innes_from_campbell(
        true_a, true_arg_peri, true_Omega, true_cos_i
    )
    return data, {
        "period": true_period,
        "eccentricity": true_ecc,
        "phase_peri": true_phase,
        "arg_peri": true_arg_peri,
        "cos_i": true_cos_i,
        "lon_asc_node": true_Omega,
        "semi_major_axis": true_a,
        "ra0": true_ra0,
        "dec0": true_dec0,
        "pmra": true_pmra,
        "pmdec": true_pmdec,
        "parallax": true_parallax,
        "ti_A": ti_A,
        "ti_B": ti_B,
        "ti_F": ti_F,
        "ti_G": ti_G,
        "sigma_al": sigma_al,
    }


@pytest.fixture(scope="class")
def bh3_ti_sampler(bh3_like_data_and_truth):
    """TI sampler with BH3-like setup."""
    prior = HarvPrior(
        nonlinear_priors={
            "period": QD(ndist.LogUniform(1000.0, 10_000.0), "day"),
            "eccentricity": ndist.TruncatedNormal(0.5, 0.4, low=0.0, high=1.0),
            "phase_peri": ndist.Uniform(0.0, 1.0),
        },
        linear_priors={
            "ra0": QD(ndist.Normal(0.0, 100.0), "mas"),
            "dec0": QD(ndist.Normal(0.0, 100.0), "mas"),
            "pmra": QD(ndist.Normal(0.0, 50.0), "mas/yr"),
            "pmdec": QD(ndist.Normal(0.0, 50.0), "mas/yr"),
            "parallax": QD(ndist.Normal(1.67, 0.07), "mas"),
            "ti_A": QD(ndist.Normal(0.0, 100.0), "mas"),
            "ti_B": QD(ndist.Normal(0.0, 100.0), "mas"),
            "ti_F": QD(ndist.Normal(0.0, 100.0), "mas"),
            "ti_G": QD(ndist.Normal(0.0, 100.0), "mas"),
        },
    )
    model = AlongScanAstrometryModel(
        parameterization=ThieleInnesGaiaAstrometry(orientation_prior="gaussian")
    )
    return NumpyroSampler(prior, model)


@pytest.fixture(scope="class")
def bh3_warm_start(bh3_like_data_and_truth) -> Samples:
    """Warm-start near truth in TI coordinates (off by a few %)."""
    _, t = bh3_like_data_and_truth
    return Samples(
        nonlinear={
            "period": Q(jnp.array([float(t["period"].value) * 1.02]), "day"),
            "eccentricity": Q(jnp.array([float(t["eccentricity"]) - 0.05]), ""),
            "phase_peri": Q(jnp.array([float(t["phase_peri"]) + 0.02]), ""),
        },
        linear={
            "ra0": Q(jnp.array([0.0]), "mas"),
            "dec0": Q(jnp.array([0.0]), "mas"),
            "pmra": Q(jnp.array([float(t["pmra"].value) + 0.3]), "mas/yr"),
            "pmdec": Q(jnp.array([float(t["pmdec"].value) - 0.3]), "mas/yr"),
            "parallax": Q(jnp.array([float(t["parallax"].value)]), "mas"),
            "ti_A": Q(jnp.array([float(t["ti_A"].value) * 1.05]), "mas"),
            "ti_B": Q(jnp.array([float(t["ti_B"].value) * 1.05]), "mas"),
            "ti_F": Q(jnp.array([float(t["ti_F"].value) * 1.05]), "mas"),
            "ti_G": Q(jnp.array([float(t["ti_G"].value) * 1.05]), "mas"),
        },
        model_type="AlongScanAstrometryModel",
        metadata={"time_ref": 0.0},
    )


@pytest.fixture(scope="class")
def bh3_case(bh3_ti_sampler, bh3_like_data_and_truth, bh3_warm_start):
    """Cached BH3-like optimize result reused by both regression paths."""
    data, truth = bh3_like_data_and_truth
    refined = bh3_ti_sampler.optimize(bh3_warm_start, data, key=jax.random.key(0))
    campbell = refined.thiele_innes_to_campbell()
    return data, truth, refined, campbell


class TestNumpyroSamplerOptimizeThieleInnesSubOrbit:
    """Regression for the Gaia BH3 case: TI fit with sub-orbit baseline.

    Generates synthetic Gaia AL data with a known orbit, observation baseline
    much shorter than the period (~30% coverage), and verifies that after
    `optimize`:

    1. The design-matrix prediction at the refined TI values matches the data.
    2. The Campbell-path prediction (`thiele_innes_to_campbell` ->
       `astrometric_orbit_at_times`) ALSO matches the data.

    If (1) passes but (2) fails, the bug is in the TI -> Campbell conversion
    or `astrometric_orbit_at_times`. If neither passes, the bug is in the
    marginalization / prior alignment.
    """

    def test_design_matrix_prediction_matches_data(self, bh3_case):
        """The orbit predicted by design-matrix @ refined TI values fits data."""

        data, truth, refined, _ = bh3_case

        # Build the same TI design matrix the likelihood uses
        period = float(refined.nonlinear["period"][0].value)
        ecc = float(refined.nonlinear["eccentricity"][0].value)
        phase = float(refined.nonlinear["phase_peri"][0].value)
        time_peri = phase * period
        dt = data.time.value - 0.0 - time_peri  # time_ref=0 by default
        M = mean_anomaly(Q(dt, "day"), Q(period, "day"))
        sin_f, cos_f = true_anomaly_from_mean(M, ecc)
        sin_f = jnp.asarray(
            jnp.asarray(sin_f) if not hasattr(sin_f, "value") else sin_f.value
        )
        cos_f = jnp.asarray(
            jnp.asarray(cos_f) if not hasattr(cos_f, "value") else cos_f.value
        )

        psi = data.scan_angle.value
        sin_psi = jnp.sin(psi)
        cos_psi = jnp.cos(psi)
        dt_yr = data.time.value / 365.25
        pf = data.parallax_factor

        param = ThieleInnesGaiaAstrometry(orientation_prior="gaussian")
        X = param.design_matrix(
            sin_f, cos_f, dt_yr, sin_psi, cos_psi, pf, {"eccentricity": ecc}
        )
        lin = jnp.array(
            [
                float(refined.linear["ra0"][0].value),
                float(refined.linear["dec0"][0].value),
                float(refined.linear["pmra"][0].value),
                float(refined.linear["pmdec"][0].value),
                float(refined.linear["parallax"][0].value),
                float(refined.linear["ti_A"][0].value),
                float(refined.linear["ti_B"][0].value),
                float(refined.linear["ti_F"][0].value),
                float(refined.linear["ti_G"][0].value),
            ]
        )
        al_pred_dm = X @ lin
        resid_dm = jnp.asarray(data.al_position.value) - al_pred_dm
        max_resid_dm = float(jnp.max(jnp.abs(resid_dm)))
        sigma = truth["sigma_al"]
        assert max_resid_dm < 10.0 * sigma, (
            f"Design-matrix path: max |residual| = {max_resid_dm:.3f} mas "
            f">> {10 * sigma:.3f} mas (10*sigma). The TI fit itself is wrong."
        )

    def test_retrograde_orbit_roundtrip(self, bh3_like_data_and_truth):
        """Regression: TI -> Campbell -> TI must be exact for cos_i < 0.

        The Gaia BH3 case showed a 'diagonal flip' in the plotted sky orbit
        when the fitted TI corresponded to a retrograde orbit (cos_i < 0).
        Root cause was ``cos_i = |v/a_0^2|`` in ``campbell_from_thiele_innes``
        silently flipping the sign. Verify the round-trip is exact for an
        explicitly negative-cos_i orbit.
        """

        _, truth = bh3_like_data_and_truth
        a = truth["semi_major_axis"]
        arg_peri = truth["arg_peri"]
        omega = truth["lon_asc_node"]
        # Flip cos_i to the retrograde branch (mirror across i=90 deg).
        cos_i_retro = Q(-float(truth["cos_i"].value), "")

        ti_A, ti_B, ti_F, ti_G = thiele_innes_from_campbell(
            a, arg_peri, omega, cos_i_retro
        )
        camp = campbell_from_thiele_innes(ti_A, ti_B, ti_F, ti_G)
        assert float(camp["cos_i"].value) < 0.0, (
            "campbell_from_thiele_innes must preserve cos_i sign for retrograde "
            "orbits; got "
            f"cos_i = {float(camp['cos_i'].value)}"
        )
        A_rt, B_rt, F_rt, G_rt = thiele_innes_from_campbell(
            camp["semi_major_axis"],
            camp["arg_peri"],
            camp["lon_asc_node"],
            camp["cos_i"],
        )
        for name, orig, rt in (
            ("A", ti_A, A_rt),
            ("B", ti_B, B_rt),
            ("F", ti_F, F_rt),
            ("G", ti_G, G_rt),
        ):
            assert jnp.allclose(orig.value, rt.value, atol=1e-5), (
                f"TI {name} did not round-trip: orig={orig.value}, rt={rt.value}"
            )

    def test_campbell_path_prediction_matches_data(self, bh3_case):
        """After TI -> Campbell, astrometric_orbit_at_times fits data.

        If `test_design_matrix_prediction_matches_data` passes but this one
        fails, the bug is in `thiele_innes_to_campbell` /
        `campbell_from_thiele_innes` / `astrometric_orbit_at_times` consistency.
        """

        data, truth, _, campbell = bh3_case

        dra, ddec = astrometric_orbit_at_times(
            data.time,
            campbell.nonlinear["period"][0],
            campbell.nonlinear["eccentricity"][0],
            campbell["time_peri"][0],
            campbell.nonlinear["arg_peri"][0],
            campbell.nonlinear["cos_i"][0],
            campbell.nonlinear["lon_asc_node"][0],
            campbell.linear["semi_major_axis"][0],
        )
        sin_psi = jnp.sin(data.scan_angle.value)
        cos_psi = jnp.cos(data.scan_angle.value)
        dt_yr = data.time.value / 365.25

        ra0 = float(campbell.linear["ra0"][0].value)
        dec0 = float(campbell.linear["dec0"][0].value)
        pmra = float(campbell.linear["pmra"][0].value)
        pmdec = float(campbell.linear["pmdec"][0].value)
        parallax = float(campbell.linear["parallax"][0].value)

        al_pred = (
            ra0 * sin_psi
            + dec0 * cos_psi
            + (pmra * dt_yr) * sin_psi
            + (pmdec * dt_yr) * cos_psi
            + parallax * data.parallax_factor
            + dra.value * sin_psi
            + ddec.value * cos_psi
        )
        resid = jnp.asarray(data.al_position.value) - jnp.asarray(al_pred)
        max_resid = float(jnp.max(jnp.abs(resid)))
        sigma = truth["sigma_al"]
        assert max_resid < 10.0 * sigma, (
            f"Campbell path: max |residual| = {max_resid:.3f} mas "
            f">> {10 * sigma:.3f} mas (10*sigma)."
        )


class TestOptimizeConvergenceWarningVerbosity:
    """The BFGS non-convergence warning is advisory: opt-in via ``verbose``.

    ``max_passes=1`` guarantees non-convergence -- the loop compares against
    ``prev_loss = inf`` on its only pass, so ``last_change`` is always ``inf``.
    """

    def test_silent_by_default(self, rv_sampler, rv_data_and_truth, off_mode_sample):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            refined = rv_sampler.optimize(
                off_mode_sample, rv_data_and_truth, key=jax.random.key(0), max_passes=1
            )
        assert refined.n_samples == 1

    def test_warns_when_verbose(self, rv_sampler, rv_data_and_truth, off_mode_sample):
        loud = NumpyroSampler(rv_sampler.prior, rv_sampler.model, verbose=True)
        with pytest.warns(UserWarning, match="BFGS did not converge"):
            loud.optimize(
                off_mode_sample, rv_data_and_truth, key=jax.random.key(0), max_passes=1
            )
