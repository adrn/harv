"""Tests for ``harv.stats.HalfNormalDisk`` and ``harv.stats.KippingDisk``."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pytest
from numpyro.distributions.transforms import biject_to
from numpyro.infer import MCMC, NUTS
from scipy import stats

from harv.stats import HalfNormalDisk, KippingDisk
from harv.stats.eccentricity import AbstractEccentricityDisk

# Each disk with an independent scipy reference for its e marginal.
DISKS = pytest.mark.parametrize(
    ("disk", "ref"),
    [
        (HalfNormalDisk(), stats.truncnorm(0.0, 2.0, loc=0.0, scale=0.5)),
        (KippingDisk(), stats.beta(0.867, 3.03)),
    ],
    ids=["half-normal", "kipping"],
)


@DISKS
class TestEccentricityDisk:
    def test_sample_ecc_marginal_matches_reference(self, disk, ref):
        x = disk.sample(jax.random.key(0), (20_000,))
        ecc = np.sum(np.asarray(x) ** 2, axis=-1)
        omega = np.arctan2(x[:, 1], x[:, 0])
        assert stats.kstest(ecc, ref.cdf).pvalue > 0.01
        assert stats.kstest(omega, stats.uniform(-np.pi, 2 * np.pi).cdf).pvalue > 0.01

    def test_log_prob_is_ecc_density_over_pi(self, disk, ref):
        value = jnp.array([[0.3, 0.4], [0.0, 0.1], [0.8, 0.8], [1.0, 0.0]])
        with pytest.warns(UserWarning, match="Out-of-support"):  # numpyro >= 0.22
            lp = disk.log_prob(value)
        expected = ref.logpdf([0.25, 0.01]) - np.log(np.pi)
        np.testing.assert_allclose(lp[:2], expected, rtol=1e-12)
        assert jnp.all(jnp.isneginf(lp[2:]))

    def test_origin_value_and_grad_are_finite(self, disk, ref):
        assert jnp.isfinite(disk.log_prob(jnp.zeros(2)))
        assert jnp.all(jnp.isfinite(jax.grad(disk.log_prob)(jnp.zeros(2))))

    def test_integer_input_is_promoted(self, disk, ref):
        lp = disk.log_prob(jnp.array([[0, 0], [1, 0]]))
        np.testing.assert_allclose(lp[0], disk.log_prob(jnp.zeros(2)))
        assert jnp.isneginf(lp[1])

    def test_log_prob_under_vmap(self, disk, ref):
        value = jnp.array([[0.3, 0.4], [-0.1, 0.2]])
        np.testing.assert_allclose(jax.vmap(disk.log_prob)(value), disk.log_prob(value))

    def test_survives_jit_flatten(self, disk, ref):
        """Pytree round trip keeps the distribution usable under jit."""
        lp = jax.jit(lambda d, v: d.log_prob(v))(disk, jnp.array([0.3, 0.4]))
        assert jnp.isfinite(lp)

    def test_bijector_maps_into_support_with_finite_grad(self, disk, ref):
        t = biject_to(disk.support)
        u = jax.random.normal(jax.random.key(1), (100, 2))

        def logp(u):
            x = t(u)
            return disk.log_prob(x) + t.log_abs_det_jacobian(u, x)

        assert jnp.all(disk.support(t(u)))
        assert jnp.all(jnp.isfinite(jax.vmap(jax.grad(logp))(u)))

    def test_nuts_recovers_low_e_tail(self, disk, ref):
        """NUTS reaches the low-e tail (it did not in (e cos w, e sin w))."""

        def model():
            numpyro.sample("x", disk)

        mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=4000, progress_bar=False)
        mcmc.run(jax.random.key(0))
        ecc = np.sum(np.asarray(mcmc.get_samples()["x"]) ** 2, axis=-1)
        q05 = np.quantile(ecc, 0.05)
        assert 0.5 * ref.ppf(0.05) < q05 < 1.6 * ref.ppf(0.05)


def test_abstract_disk_cannot_be_instantiated():
    with pytest.raises(TypeError, match="abstract"):
        AbstractEccentricityDisk()
