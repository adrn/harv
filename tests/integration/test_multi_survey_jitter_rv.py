"""Integration tests for per-instrument jitter (MultiSurveyJitter) on multi-survey RV.

The point of the extension is that one noisy instrument should not inflate the
errors of the others, as a single shared jitter does.  The likelihood tests use
data with no orbital signal (K = 0, with K marginalized), so the fitted jitters
depend only on the noise, not on the orbit parameters chosen.
"""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest
import quaxed.numpy as jnp
from unxt import Q, unit

import harv.models as hm
from harv.data import RVData, SourceData
from harv.distributions import QD
from harv.models.extensions import Jitter, MultiSurveyJitter, MultiSurveyOffset
from harv.models.rv import RVModel
from harv.samplers.rejection import RejectionSampler
from harv.simulate.rv import simulate_rv_multi_survey_data

RV_ERR = 1.0  # reported error for both instruments, km/s
HARPS_EXCESS = 4.0  # true unreported noise on harps only, km/s


def _with_excess_noise(source_data: SourceData, name: str, sigma: float, seed: int):
    """Add unreported Gaussian noise to one instrument (errors left unchanged)."""
    rng = np.random.default_rng(seed)
    datasets = dict(source_data.items())
    ds = datasets[name]
    noise = rng.normal(0.0, sigma, ds.n_obs)
    datasets[name] = RVData(
        time=ds.time,
        rv=ds.rv + Q(noise, "km/s"),
        rv_err=ds.rv_err,
        time_ref=ds.time_ref,
    )
    return SourceData(**datasets)


def _simulate(seed: int, n_obs: int, rv_semiamp: float):
    source_data, truth = simulate_rv_multi_survey_data(
        instruments={"keck": None, "harps": Q(2.0, "km/s")},
        seed=seed,
        n_obs_per_instrument=n_obs,
        period=Q(80.0, "day"),
        eccentricity=0.1,
        rv_semiamp=Q(rv_semiamp, "km/s"),
        v_sys=Q(0.0, "km/s"),
        rv_err=Q(RV_ERR, "km/s"),
    )
    return _with_excess_noise(source_data, "harps", HARPS_EXCESS, seed + 100), truth


class TestJitterLikelihood:
    """Grid maximum of the (K-marginalized) likelihood over the jitters."""

    @pytest.fixture(scope="class")
    def setup(self):
        source_data, _ = _simulate(seed=5, n_obs=40, rv_semiamp=0.0)
        stacked, indicator, offset_names = source_data.indicator_data_by_type(
            RVData, reference="keck"
        )
        offset = MultiSurveyOffset(indicator, offset_names, "km/s")
        linear_priors = {
            "rv_semiamp": QD(dist.Normal(0.0, 10.0), "km/s"),
            "v_sys": QD(dist.Normal(0.0, 10.0), "km/s"),
            "harps": QD(dist.Normal(0.0, 10.0), "km/s"),
        }
        nl = {
            "period": Q(80.0, "day"),
            "eccentricity": 0.1,
            "phase_peri": 0.3,
            "arg_peri": Q(1.0, "rad"),
        }
        multi = RVModel(
            extensions=(
                offset,
                MultiSurveyJitter.from_source_data(source_data, RVData, "km/s"),
            )
        )
        shared = RVModel(extensions=(offset, Jitter(obs_unit="km/s")))
        grid = jnp.linspace(0.0, 8.0, 81)

        def lp_multi(a, b):
            vals = {**nl, "jitter_keck": a, "jitter_harps": b}
            return multi.log_prob(vals, stacked, linear_priors=linear_priors)

        def lp_shared(s):
            vals = {**nl, "jitter": s}
            return shared.log_prob(vals, stacked, linear_priors=linear_priors)

        A, B = jnp.meshgrid(grid, grid, indexing="ij")
        surface = jax.jit(jax.vmap(lp_multi))(A.ravel(), B.ravel()).reshape(A.shape)
        shared_curve = jax.jit(jax.vmap(lp_shared))(grid)
        return grid, surface, shared_curve

    def test_noisy_instrument_gets_large_jitter(self, setup):
        grid, surface, _ = setup
        i, j = np.unravel_index(int(jnp.argmax(surface)), surface.shape)
        best_keck, best_harps = float(grid[i]), float(grid[j])
        assert abs(best_harps - HARPS_EXCESS) < 1.5
        assert best_keck < 1.2

    def test_shared_jitter_is_pulled_up_by_noisy_instrument(self, setup):
        grid, surface, shared_curve = setup
        i, j = np.unravel_index(int(jnp.argmax(surface)), surface.shape)
        best_shared = float(grid[int(jnp.argmax(shared_curve))])
        # The shared jitter sits between the two per-instrument values, i.e. it
        # inflates keck's errors well beyond what keck's own data support.
        assert float(grid[i]) + 0.5 < best_shared < float(grid[j])

    def test_per_instrument_fits_much_better(self, setup):
        _, surface, shared_curve = setup
        assert float(jnp.max(surface)) > float(jnp.max(shared_curve)) + 5.0


class TestJitterRejectionSampler:
    """End-to-end rejection sampling with offsets and per-instrument jitter."""

    @pytest.fixture(scope="class")
    def samples(self):
        source_data, _ = _simulate(seed=7, n_obs=20, rv_semiamp=5.0)
        stacked, indicator, offset_names = source_data.indicator_data_by_type(
            RVData, reference="keck"
        )
        jitter = MultiSurveyJitter.from_source_data(source_data, RVData, "km/s")
        prior = hm.StandardRV().default_prior(
            period_min=Q(40.0, "day"),
            period_max=Q(160.0, "day"),
            sigma_K0=Q(30.0, "km/s"),
            sigma_v0=Q(30.0, "km/s"),
            harps=QD(dist.Normal(0.0, 5.0), "km/s"),
            **jitter.priors(QD(dist.HalfNormal(5.0), "km/s")),
        )
        model = RVModel(
            extensions=(MultiSurveyOffset(indicator, offset_names, "km/s"), jitter)
        )
        sampler = RejectionSampler(prior, model)
        return sampler.run(stacked, n_prior_samples=500_000, key=jax.random.key(10))

    def test_returns_jitter_columns(self, samples):
        assert samples.n_samples > 0
        for name in ("jitter_keck", "jitter_harps"):
            assert name in samples.keys()  # noqa: SIM118
            values = samples[name]
            assert values.unit == unit("km/s")
            assert jnp.all(values.value >= 0.0)

    def test_noisy_instrument_has_larger_jitter(self, samples):
        harps = float(jnp.median(samples["jitter_harps"].value))
        keck = float(jnp.median(samples["jitter_keck"].value))
        assert harps > keck
