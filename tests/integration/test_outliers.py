"""The outlier mixture end to end: simulated RV data with injected outliers.

Spec §OutlierMixture; ``docs/outlier-likelihood.md``. The rejection sampler uses the
flag estimator; NUTS uses the explicit per-measurement mixture (``marginalized=False``).
"""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest
from unxt import Q, ustrip

import harv.models as hm
from harv.data import RVData
from harv.models.extensions import OutlierMixture
from harv.models.rv import RVModel
from harv.samplers import NumpyroSampler, RejectionSampler
from harv.simulate.rv import simulate_rv_sb1_data

OUTLIERS = {5: 25.0, 17: -30.0, 26: 40.0}  # index -> offset in km/s


@pytest.fixture(scope="module")
def setup():
    clean, _ = simulate_rv_sb1_data(
        seed=3,
        n_obs=32,
        baseline=Q(400.0, "day"),
        period=Q(100.0, "day"),
        eccentricity=0.2,
        rv_semiamp=Q(10.0, "km/s"),
        v_sys=Q(0.0, "km/s"),
        rv_err=Q(1.0, "km/s"),
    )
    rv = np.array(ustrip("km/s", clean.rv))  # a writable copy
    for i, offset in OUTLIERS.items():
        rv[i] += offset
    data = RVData(time=clean.time, rv=Q(rv, "km/s"), rv_err=clean.rv_err)
    prior = hm.StandardRV().default_prior(
        period_min=Q(50.0, "day"),
        period_max=Q(200.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(30.0, "km/s"),
        outlier_fraction=dist.Beta(1.0, 10.0),
    )
    model = RVModel(extensions=(OutlierMixture(scale=Q(30.0, "km/s")),))
    rejection = RejectionSampler(prior, model).run(
        data, key=jax.random.key(0), n_prior_samples=2**21, top_k=32
    )
    return data, prior, model, rejection


def test_rejection_recovers_the_orbit_and_flags_the_outliers(setup):
    data, _, model, rej = setup
    best = rej[0]  # top_k rows come in order of decreasing weight
    assert abs(float(best.nonlinear["period"].value[0]) - 100.0) < 3.0
    assert abs(float(best.nonlinear["eccentricity"].value[0]) - 0.2) < 0.15
    p_out = np.average(
        np.asarray(rej.outlier_probability(data, model)),
        axis=0,
        weights=np.asarray(rej["weight"]),
    )
    flagged = list(OUTLIERS)
    assert p_out[flagged].min() > 0.9
    assert np.delete(p_out, flagged).max() < 0.5


def test_explicit_nuts_recovers_the_orbit_and_the_outliers(setup):
    data, prior, model, rej = setup
    nuts = NumpyroSampler(prior, model).run(
        data,
        key=jax.random.key(1),
        init_samples=rej[:1],
        marginalized=False,
        num_chains=1,
        num_warmup=500,
        num_samples=500,
        progress_bar=False,
    )
    period = np.asarray(nuts.nonlinear["period"].value)
    assert abs(period.mean() - 100.0) < 4 * period.std() + 0.05
    f = np.asarray(nuts.nonlinear["outlier_fraction"].value)
    assert 0.02 < f.mean() < 0.3  # 3 of 32 injected
    p_out = np.asarray(nuts.outlier_probability(data, model)).mean(axis=0)
    flagged = list(OUTLIERS)
    assert p_out[flagged].min() > 0.9
    assert np.delete(p_out, flagged).max() < 0.5
