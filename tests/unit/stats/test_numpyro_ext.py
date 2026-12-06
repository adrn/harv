"""Tests for the vendored ``harv.stats.numpyro_ext`` distributions."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.distributions import constraints
from numpyro.distributions.transforms import biject_to
from numpyro.infer import MCMC, NUTS

from harv.stats import PeriodicUniform, UnitDisk
from harv.stats.numpyro_ext import unit_disk

TWO_PI = 2 * np.pi


class TestUnitDisk:
    def test_unit_disk_log_prob_is_batched_and_support_aware(self):
        with pytest.warns(UserWarning, match="Out-of-support"):  # numpyro >= 0.22
            lp = UnitDisk().log_prob(jnp.array([[0.0, 0.0], [0.6, 0.8], [2.0, 2.0]]))
        np.testing.assert_allclose(lp, [-jnp.log(jnp.pi)] * 2 + [-jnp.inf])

    def test_constraint_is_batched(self):
        inside = unit_disk(jnp.array([[0.0, 0.0], [0.6, 0.8], [1.0, 1.0]]))
        np.testing.assert_array_equal(inside, [True, True, False])


# An angle, a phase, and an interval that does not start at zero.
@pytest.mark.parametrize(("low", "high"), [(0.0, TWO_PI), (0.0, 1.0), (-1.0, 3.0)])
class TestPeriodicUniform:
    def test_sample_is_uniform_sample(self, low, high):
        key = jax.random.key(3)
        x = PeriodicUniform(low, high).sample(key, (1000,))
        np.testing.assert_array_equal(x, dist.Uniform(low, high).sample(key, (1000,)))
        assert jnp.all((x >= low) & (x < high))

    def test_log_prob_is_uniform_log_prob(self, low, high):
        value = jnp.linspace(low, high, 6).reshape(2, 3)
        lp = PeriodicUniform(low, high).log_prob(value)
        assert lp.shape == (2, 3)
        np.testing.assert_array_equal(lp, dist.Uniform(low, high).log_prob(value))
        np.testing.assert_array_equal(
            jax.vmap(PeriodicUniform(low, high).log_prob)(value), lp
        )

    def test_forward_inverts_inverse_through_the_wall(self, low, high):
        t = biject_to(PeriodicUniform(low, high).support)
        eps = 1e-9 * (high - low)
        y = jnp.array([low, low + eps, 0.5 * (low + high), high - eps])
        np.testing.assert_allclose(t(t.inv(y)), y, rtol=0, atol=1e-12)
        # ``high`` is the same point as ``low``; either is a correct answer.
        y_high = float(t(t.inv(jnp.asarray(high))))
        assert np.isclose(y_high, high) or np.isclose(y_high, low)
        # Just clockwise of the wall, mod rounds the angle up to 2 pi exactly;
        # the output still stays below ``high``.
        assert t(jnp.array([-1e-17, 1.0])) == low

    def test_inverse_lands_on_the_radial_mode(self, low, high):
        t = biject_to(PeriodicUniform(low, high, regularized=4.0).support)
        x = t.inv(jnp.linspace(low, high, 5))
        np.testing.assert_allclose(jnp.linalg.norm(x, axis=-1), np.sqrt(8.0))
        # The log-Jacobian is stationary in r there.
        d_dr = jax.vmap(jax.grad(lambda s, x: t.log_abs_det_jacobian(s * x, None)))
        np.testing.assert_allclose(d_dr(jnp.ones(5), x), 0.0, atol=1e-12)

    def test_log_abs_det_jacobian_matches_autodiff(self, low, high):
        """log|J| = log q(r) + log|det d(r, y)/dx|, q(r) = r^(2 reg + 1) e^(-r^2/2)."""
        reg = 3.0
        t = biject_to(PeriodicUniform(low, high, regularized=reg).support)
        x = 3.0 * jax.random.normal(jax.random.key(0), (50, 2))

        def polar(x):
            return jnp.stack([jnp.linalg.norm(x), t(x)])

        jac = jax.vmap(jax.jacfwd(polar))(x)
        r = jnp.linalg.norm(x, axis=-1)
        log_q = (2 * reg + 1) * jnp.log(r) - 0.5 * r**2
        expected = log_q + jnp.log(jnp.abs(jnp.linalg.det(jac)))
        np.testing.assert_allclose(
            t.log_abs_det_jacobian(x, t(x)), expected, rtol=1e-10
        )

    def test_survives_pytree_and_jit(self, low, high):
        d = PeriodicUniform(low, high, regularized=5.0)
        leaves, treedef = jax.tree.flatten(d)
        d2 = jax.tree.unflatten(treedef, leaves)
        assert d2.support == d.support
        assert eqx.filter_jit(lambda d: d)(d).support == d.support

        x = jax.random.normal(jax.random.key(1), (4, 2))
        y = jax.jit(lambda d, x: biject_to(d.support)(x))(d, x)
        np.testing.assert_allclose(y, biject_to(d.support)(x), rtol=1e-14)
        np.testing.assert_allclose(jax.vmap(biject_to(d.support))(x), y, rtol=1e-14)

        key = jax.random.key(2)
        s = eqx.filter_jit(lambda d: d.sample(key, (4,)))(d)
        np.testing.assert_allclose(s, d.sample(key, (4,)), rtol=1e-14)


def test_periodic_support_and_transform_compare_bounds_and_regularized():
    c = PeriodicUniform(0.0, 1.0).support
    assert c == PeriodicUniform(0.0, 1.0).support
    assert c != PeriodicUniform(0.0, 2.0).support
    assert c != PeriodicUniform(0.0, 1.0, regularized=5.0).support
    assert c != constraints.interval(0.0, 1.0)
    assert constraints.interval(0.0, 1.0) != c

    t = biject_to(c)
    assert t == biject_to(PeriodicUniform(0.0, 1.0).support)
    assert t != biject_to(PeriodicUniform(0.0, 2.0).support)
    assert t != biject_to(PeriodicUniform(0.0, 1.0, regularized=5.0).support)

    for obj in (c, t):
        leaves, treedef = jax.tree.flatten(obj)
        assert leaves == [0.0, 1.0]
        assert jax.tree.unflatten(treedef, leaves) == obj


@pytest.mark.parametrize("regularized", [0.0, -1.0, float("inf"), float("nan")])
def test_regularized_must_be_positive(regularized):
    with pytest.raises(ValueError, match="regularized"):
        PeriodicUniform(0.0, 1.0, regularized=regularized)


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (0.0, np.inf),
        (np.nan, 1.0),
        (jnp.zeros(2), jnp.array([1.0, 0.0])),
    ],
    ids=["equal", "reversed", "inf", "nan", "batched-one-bad"],
)
def test_interval_must_be_finite_and_increasing(low, high):
    with pytest.raises(ValueError, match="high > low"):
        PeriodicUniform(low, high)


def test_traced_bounds_skip_the_interval_check():
    draw = jax.jit(lambda lo, hi: PeriodicUniform(lo, hi).sample(jax.random.key(0)))
    assert 0.0 <= draw(0.0, 1.0) < 1.0


def test_nuts_on_prior_is_uniform():
    def model():
        numpyro.sample("w", PeriodicUniform(0.0, TWO_PI))

    mcmc = MCMC(NUTS(model), num_warmup=300, num_samples=2000, progress_bar=False)
    mcmc.run(jax.random.key(0))
    w = np.asarray(mcmc.get_samples()["w"])
    assert np.all((w >= 0.0) & (w <= TWO_PI))
    q = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    np.testing.assert_allclose(np.quantile(w, q) / TWO_PI, q, atol=0.05)
