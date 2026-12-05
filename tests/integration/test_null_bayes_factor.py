"""A companion vs. the null model: the Bayes factor picks the right one."""

import jax
import pytest
from unxt import Q

import harv.models as hm
from harv import RejectionSampler
from harv.simulate import simulate_rv_sb1_data


def _ln_z(prior, model, data) -> float:
    samples = RejectionSampler(prior, model).run(
        data,
        key=jax.random.key(0),
        n_prior_samples=200_000,
        max_posterior_samples=16,
        return_evidence_stats=True,
    )
    return samples.metadata["ln_Z_int"]


@pytest.mark.parametrize(
    ("rv_semiamp", "companion_wins"), [(Q(8.0, "km/s"), True), (Q(0.0, "km/s"), False)]
)
def test_bayes_factor(rv_semiamp, companion_wins):
    data, _ = simulate_rv_sb1_data(
        seed=5,
        n_obs=16,
        period=Q(37.0, "day"),
        eccentricity=0.2,
        rv_semiamp=rv_semiamp,
        v_sys=Q(3.0, "km/s"),
        rv_err=Q(0.5, "km/s"),
    )
    prior = hm.StandardRV().default_prior(
        period_min=Q(2.0, "day"),
        period_max=Q(1000.0, "day"),
        sigma_K0=Q(30.0, "km/s"),
        sigma_v0=Q(50.0, "km/s"),
    )
    model = hm.RVModel()
    null, null_prior = hm.null_model(model, prior)

    ln_bf = _ln_z(prior, model, data) - _ln_z(null_prior, null, data)
    assert (ln_bf > 10.0) if companion_wins else (ln_bf < 0.0)
