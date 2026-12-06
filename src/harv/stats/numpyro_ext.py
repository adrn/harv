"""Vendored numpyro extensions, formerly from numpyro-ext."""

__all__ = (
    "UnitDisk",
    "PeriodicUniform",
    "MarginalizedLinear",
)

import math
from typing import final

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import numpyro.distributions as dist
from jax import lax
from jax.scipy.linalg import cho_factor, cho_solve
from jax.typing import ArrayLike
from numpyro.distributions import constraints, transforms
from numpyro.distributions.util import promote_shapes, validate_sample
from numpyro.util import is_prng_key, not_jax_tracer
from harv.stats.linear_op import to_linear_op

# ---------------
# - Constraints -
# ---------------


class _UnitDiskConstraint(constraints.Constraint):
    event_dim = 1

    def tree_flatten(self):
        return (), ((), dict())

    def __call__(self, x):
        assert jnp.shape(x)[-1] == 2
        return x[..., 0] ** 2 + x[..., 1] ** 2 <= 1.0

    def feasible_like(self, prototype):
        assert jnp.shape(prototype)[-1] == 2
        return jnp.zeros_like(prototype)


@final
class _PeriodicConstraint(constraints._Interval):
    """The interval ``[low, high]`` of a periodic parameter; see ``PeriodicUniform``."""

    def __init__(
        self, lower_bound: ArrayLike, upper_bound: ArrayLike, regularized: float
    ) -> None:
        super().__init__(lower_bound, upper_bound)
        self.regularized = regularized

    def tree_flatten(self):
        return (self.lower_bound, self.upper_bound), (
            ("lower_bound", "upper_bound"),
            {"regularized": self.regularized},
        )

    def eq(self, other: object, static: bool = False) -> ArrayLike:
        if not isinstance(other, _PeriodicConstraint):
            return False
        if self.regularized != other.regularized:
            return False
        return super().eq(other, static=static)


unit_disk = _UnitDiskConstraint()

# --------------
# - Transforms -
# --------------


class UnitDiskTransform(transforms.Transform):
    domain = constraints.independent(constraints.interval(-1.0, 1.0), 1)
    codomain = unit_disk

    def tree_flatten(self):
        return (), ((), dict())

    def __eq__(self, other):
        return isinstance(other, UnitDiskTransform)

    def __call__(self, x):
        assert jnp.ndim(x) >= 1 and jnp.shape(x)[-1] == 2
        return jnp.stack(
            (
                x[..., 0],
                x[..., 1] * jnp.sqrt(1 - jnp.clip(x[..., 0], -1, 1) ** 2),
            ),
            axis=-1,
        )

    def _inverse(self, y):
        assert jnp.ndim(y) >= 1 and jnp.shape(y)[-1] == 2
        return jnp.stack(
            (
                y[..., 0],
                y[..., 1] / jnp.sqrt(1 - jnp.clip(y[..., 0], -1.0, 1.0) ** 2),
            ),
            axis=-1,
        )

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        del y, intermediates
        return 0.5 * jnp.log(1 - jnp.clip(x[..., 0], -1.0, 1.0) ** 2)


@final
class PeriodicTransform(transforms.Transform):
    """Map a point in the plane to ``[low, high]`` through its polar angle.

    Not a bijection: the radius ``r = |x|`` is an extra dimension, given the
    density ``r**(2 * regularized + 1) * exp(-r**2 / 2)`` by the log-Jacobian.
    See ``docs/spec.md`` ("Statistical utilities" -> "PeriodicUniform").
    """

    domain = constraints.real_vector

    def __init__(self, low: ArrayLike, high: ArrayLike, regularized: float) -> None:
        self.low = low
        self.high = high
        self.regularized = regularized

    @property
    def codomain(self) -> constraints.Constraint:
        return _PeriodicConstraint(self.low, self.high, self.regularized)

    def tree_flatten(self):
        return (self.low, self.high), (
            ("low", "high"),
            {"regularized": self.regularized},
        )

    def eq(self, other: object, static: bool = False) -> ArrayLike:
        if not isinstance(other, PeriodicTransform):
            return False
        return self.codomain.eq(other.codomain, static=static)

    def __call__(self, x: ArrayLike) -> jax.Array:
        assert jnp.ndim(x) >= 1 and jnp.shape(x)[-1] == 2
        angle = jnp.mod(jnp.arctan2(x[..., 0], x[..., 1]), 2 * jnp.pi)
        y = self.low + (self.high - self.low) * angle / (2 * jnp.pi)
        # mod rounds a tiny negative angle up to exactly 2 pi; keep y < high.
        return jnp.where(y >= self.high, self.low, y)

    def _inverse(self, y: ArrayLike) -> jax.Array:
        # Radius sqrt(2 * regularized) is where the unconstrained density peaks.
        phi = 2 * jnp.pi * (y - self.low) / (self.high - self.low)
        r = jnp.sqrt(2.0 * self.regularized)
        return r * jnp.stack((jnp.sin(phi), jnp.cos(phi)), axis=-1)

    def log_abs_det_jacobian(
        self, x: ArrayLike, y: ArrayLike, intermediates: None = None
    ) -> jax.Array:
        del y, intermediates
        r2 = jnp.sum(jnp.square(x), axis=-1)
        scale = jnp.log((self.high - self.low) / (2 * jnp.pi))
        return self.regularized * jnp.log(r2) - 0.5 * r2 + scale

    def forward_shape(self, shape):
        return shape[:-1]

    def inverse_shape(self, shape):
        return shape + (2,)


@transforms.biject_to.register(unit_disk)
def _(constraint):
    del constraint
    return transforms.ComposeTransform(
        [
            transforms.SigmoidTransform(),
            transforms.AffineTransform(-1.0, 2.0, domain=constraints.unit_interval),
            UnitDiskTransform(),
        ]
    )


@transforms.biject_to.register(_PeriodicConstraint)
def _(constraint):
    return PeriodicTransform(
        constraint.lower_bound, constraint.upper_bound, constraint.regularized
    )


# -----------------
# - Distributions -
# -----------------


class UnitDisk(dist.Distribution):
    """Two dimensional parameters constrained to live within the unit disk"""

    support = unit_disk

    def __init__(self, *, validate_args=None):
        super().__init__(batch_shape=(), event_shape=(2,), validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        assert is_prng_key(key)
        key1, key2 = jax.random.split(key)
        theta = jax.random.uniform(
            key1, shape=sample_shape, minval=-jnp.pi, maxval=jnp.pi
        )
        r = jnp.sqrt(
            jax.random.uniform(key2, shape=sample_shape, minval=0.0, maxval=1.0)
        )
        return jnp.stack((r * jnp.cos(theta), r * jnp.sin(theta)), axis=-1)

    @validate_sample
    def log_prob(self, value):
        inside = value[..., 0] ** 2 + value[..., 1] ** 2 <= 1.0
        return jnp.where(inside, -jnp.log(jnp.pi), -jnp.inf)

    @property
    def mean(self):
        return jnp.array([0.0, 0.0])

    @property
    def variance(self):
        return jnp.array([0.25, 0.25])


@final
class PeriodicUniform(dist.Distribution):
    """Uniform on ``[low, high)`` for a periodic parameter, with the ends joined.

    ``sample`` and ``log_prob`` are those of ``dist.Uniform(low, high)``. Only the
    support differs: NUTS samples the value through a point in the plane, so a
    chain moves through ``low = high`` like through any other value. Larger
    ``regularized`` (positive and finite) keeps that point further from the origin.
    ``low`` and ``high`` must be finite, with ``high > low`` elementwise.
    See ``docs/spec.md`` ("Statistical utilities" -> "PeriodicUniform").

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import numpyro.distributions as dist
    >>> from numpyro.distributions.transforms import biject_to
    >>> from harv.stats import PeriodicUniform
    >>> d = PeriodicUniform(0.0, 2 * jnp.pi)
    >>> u = dist.Uniform(0.0, 2 * jnp.pi)
    >>> key = jax.random.key(0)
    >>> bool(jnp.all(d.sample(key, (5,)) == u.sample(key, (5,))))
    True
    >>> t = biject_to(d.support)
    >>> t.inv(jnp.array([0.1, 6.2])).shape
    (2, 2)
    >>> t(t.inv(jnp.array([0.1, 6.2])))
    Array([0.1, 6.2], dtype=float64)
    """

    pytree_data_fields = ("low", "high")
    pytree_aux_fields = ("regularized",)

    def __init__(
        self,
        low: ArrayLike,
        high: ArrayLike,
        *,
        regularized: float = 10.0,
        validate_args: bool | None = None,
    ) -> None:
        if not (math.isfinite(regularized) and regularized > 0):
            msg = f"regularized must be positive and finite, got {regularized!r}."
            raise ValueError(msg)
        # Checked whatever validate_args says (numpyro's validation is off by
        # default); skipped for traced bounds, e.g. when numpyro rebuilds the
        # distribution under jit. numpy, not jnp: inside a jit trace jnp would
        # stage even constant bounds.
        if not_jax_tracer(low) and not_jax_tracer(high):
            lo, hi = np.asarray(low), np.asarray(high)
            if not np.all(np.isfinite(lo) & np.isfinite(hi) & (hi > lo)):
                msg = (
                    "PeriodicUniform needs finite bounds with high > low, got "
                    f"low={low!r}, high={high!r}."
                )
                raise ValueError(msg)
        self.low, self.high = promote_shapes(low, high)
        self.regularized = float(regularized)
        batch_shape = lax.broadcast_shapes(jnp.shape(low), jnp.shape(high))
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    @constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self) -> constraints.Constraint:
        return _PeriodicConstraint(self.low, self.high, self.regularized)

    def sample(self, key: jax.Array, sample_shape: tuple[int, ...] = ()) -> jax.Array:
        assert is_prng_key(key)
        shape = sample_shape + self.batch_shape
        return jax.random.uniform(key, shape=shape, minval=self.low, maxval=self.high)

    @validate_sample
    def log_prob(self, value: ArrayLike) -> jax.Array:
        shape = lax.broadcast_shapes(jnp.shape(value), self.batch_shape)
        return -jnp.broadcast_to(jnp.log(self.high - self.low), shape)


class NoncentralChi2(dist.Distribution):
    arg_constraints = {
        "df": constraints.positive,
        "nc": constraints.positive,
    }
    support = constraints.positive
    reparametrized_params = ["df", "nc"]

    def __init__(self, df, nc, validate_args=None):
        self.df, self.nc = promote_shapes(df, nc)
        batch_shape = lax.broadcast_shapes(jnp.shape(df), jnp.shape(nc))
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        # Ref: https://github.com/numpy/numpy/blob/
        # 89c80ba606f4346f8df2a31cfcc0e967045a68ed/numpy/
        # random/src/distributions/distributions.c#L797-L813

        def _random_chi2(key, df, shape=(), dtype=jnp.float_):
            return 2.0 * jax.random.gamma(key, 0.5 * df, shape=shape, dtype=dtype)

        assert is_prng_key(key)
        shape = sample_shape + self.batch_shape + self.event_shape

        key1, key2, key3 = jax.random.split(key, 3)
        i = jax.random.poisson(key1, 0.5 * self.nc, shape=shape)
        n = jax.random.normal(key2, shape=shape) + jnp.sqrt(self.nc)
        cond = jnp.greater(self.df, 1.0)
        chi2 = _random_chi2(
            key3,
            jnp.where(cond, self.df - 1.0, self.df + 2.0 * i),
            shape=shape,
        )
        return jnp.where(cond, chi2 + n * n, chi2)

    @validate_sample
    def log_prob(self, value):
        try:
            import tensorflow_probability.substrates.jax as tfp
        except ImportError as e:
            raise ImportError(
                "tensorflow-probability is must be installed to use the "
                "NoncentralChi2 distribution."
            ) from e

        # Ref: https://github.com/scipy/scipy/blob/
        # 500878e88eacddc7edba93dda7d9ee5f784e50e6/scipy/
        # stats/_distn_infrastructure.py#L597-L610
        df2 = self.df / 2.0 - 1.0
        xs, ns = jnp.sqrt(value), jnp.sqrt(self.nc)
        res = jsp.special.xlogy(df2 / 2.0, value / self.nc) - 0.5 * (xs - ns) ** 2
        corr = tfp.math.bessel_ive(df2, xs * ns) / 2.0
        return jnp.where(
            jnp.greater(corr, 0.0),
            res + jnp.log(corr),
            -jnp.inf,
        )

    @property
    def mean(self):
        return self.df + self.nc

    @property
    def variance(self):
        return 2.0 * (self.df + 2.0 * self.nc)


class MarginalizedLinear(dist.Distribution):
    arg_constraints = {"design_matrix": constraints.real}
    support = constraints.real_vector
    reparametrized_params = ["design_matrix"]

    def __init__(
        self,
        design_matrix,
        prior_distribution,
        data_distribution,
        *,
        validate_args=None,
    ):
        # We treat the trailing dimensions of the design matrix as "ground
        # truth" for the dimensions of the problem.
        if jnp.ndim(design_matrix) < 2:
            raise ValueError("The design matrix must have at least 2 dimensions")
        data_size, latent_size = jnp.shape(design_matrix)[-2:]

        # We don't really care about the batch vs. event shapes of the input
        # distributions, so instead we just check that the trailing dimensions
        # are correct.
        prior_dist_shape = tuple(prior_distribution.batch_shape) + tuple(
            prior_distribution.event_shape
        )
        if len(prior_dist_shape) != 0 and prior_dist_shape[-1] != latent_size:
            raise ValueError(
                "The trailing dimensions of the prior distribution must match "
                "the latent dimension defined by the design matrix; expected "
                f"(..., {latent_size}), got {prior_dist_shape}"
            )

        data_dist_shape = tuple(data_distribution.batch_shape) + tuple(
            data_distribution.event_shape
        )
        if len(data_dist_shape) != 0 and data_dist_shape[-1] != data_size:
            raise ValueError(
                "The trailing dimensions of the data distribution must match "
                "the data dimension defined by the design matrix; expected "
                f"(..., {data_size}), got {data_dist_shape}"
            )

        # We broadcast the relevant batch shapes to find the batch shape of this
        # distribution, and expand or reshape all the members to match.
        batch_shape = lax.broadcast_shapes(
            design_matrix.shape[:-2],
            prior_dist_shape[:-1],
            data_dist_shape[:-1],
        )
        event_shape = (data_size,)
        self.design_matrix = jnp.broadcast_to(
            design_matrix, batch_shape + (data_size, latent_size)
        )

        if prior_distribution.event_shape == ():
            self.prior_distribution = prior_distribution.expand(
                batch_shape + (latent_size,)
            )
        else:
            self.prior_distribution = prior_distribution.expand(batch_shape)

        if data_distribution.event_shape == ():
            self.data_distribution = data_distribution.expand(
                batch_shape + (data_size,)
            )
        else:
            self.data_distribution = data_distribution.expand(batch_shape)

        super().__init__(
            batch_shape=batch_shape,
            event_shape=event_shape,
            validate_args=validate_args,
        )

        # Convert the distributions to linear ops
        self.prior_linear_op = to_linear_op(self.prior_distribution)
        self.data_linear_op = to_linear_op(self.data_distribution)

        # This inner matrix is used for both the matrix determinant and inverse
        self.projected_design_matrix = self.data_linear_op.solve_tril(
            self.design_matrix, False
        )
        self.conditional_precision_matrix = (
            self.prior_linear_op.inverse()
            + _inner_product(self.projected_design_matrix, self.projected_design_matrix)
        )
        self.conditional_inv_tril, _ = cho_factor(
            self.conditional_precision_matrix, lower=True
        )

    def sample_with_intermediates(self, key, sample_shape=()):
        assert is_prng_key(key)
        prior_key, data_key = jax.random.split(key)
        prior_sample = self.prior_distribution.sample(
            prior_key, sample_shape=sample_shape
        )
        data_sample = self.data_distribution.sample(data_key, sample_shape=sample_shape)
        delta = jnp.einsum("...ij,...j->...i", self.design_matrix, prior_sample)
        return data_sample + delta, [prior_sample]

    def sample(self, key, sample_shape=()):
        return self.sample_with_intermediates(key, sample_shape)[0]

    def _get_alpha(self, value):
        data_size = jnp.shape(self.design_matrix)[-2]
        assert jnp.shape(value)[-1] == data_size
        return self.data_linear_op.solve_tril((value - self.mean)[..., None], False)

    @validate_sample
    def log_prob(self, value):
        data_size = jnp.shape(self.design_matrix)[-2]

        # Use the matrix determinant lemma to compute the full determinant
        hld = jnp.sum(
            jnp.log(jnp.diagonal(self.conditional_inv_tril, axis1=-2, axis2=-1)), -1
        )
        norm = (
            hld
            + self.prior_linear_op.half_log_det()
            + self.data_linear_op.half_log_det()
        )

        # Use the Woodbury matrix identity to solve the linear system
        alpha = self._get_alpha(value)
        result = _inner_product(alpha, alpha)
        alpha = _inner_product(self.projected_design_matrix, alpha)
        result -= _inner_product(
            alpha, cho_solve((self.conditional_inv_tril, True), alpha)
        )
        log_prob = (
            -0.5 * result[..., 0, 0] - norm - 0.5 * data_size * jnp.log(2 * jnp.pi)
        )

        return log_prob

    def conditional(self, value=None):
        if value is None:
            return self.prior_distribution

        # TODO(dfm): The following two lines are also used in `log_prob`.
        # They're probably not the bottleneck, but it is interesting to think
        # about how we could avoid the duplication, since we typically want both
        # distributions for the same `value``.
        # alpha = self._get_alpha(value)
        alpha = self.data_linear_op.solve_tril(
            (value - self.data_distribution.mean)[..., None], False
        )
        alpha = _inner_product(self.projected_design_matrix, alpha)
        a = self.prior_linear_op.loc()[..., None]
        a = self.prior_linear_op.solve_tril(a, False)
        a = self.prior_linear_op.solve_tril(a, True)
        # Solve against the (..., k, 1) column and drop the axis after: jax >= 0.11
        # deprecates batched 1-D right-hand sides in cho_solve.
        a = cho_solve((self.conditional_inv_tril, True), a + alpha)[..., 0]

        return dist.MultivariateNormal(
            loc=a, precision_matrix=self.conditional_precision_matrix
        )

    def tree_flatten(self):
        prior_flat, prior_aux = self.prior_distribution.tree_flatten()
        data_flat, data_aux = self.data_distribution.tree_flatten()
        return (self.design_matrix, prior_flat, data_flat), (
            type(self.prior_distribution),
            prior_aux,
            type(self.data_distribution),
            data_aux,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, params):
        design_matrix, prior_flat, data_flat = params
        prior_dist = aux_data[0].tree_unflatten(aux_data[1], prior_flat)
        data_dist = aux_data[2].tree_unflatten(aux_data[3], data_flat)
        return cls(
            design_matrix=design_matrix,
            prior_distribution=prior_dist,
            data_distribution=data_dist,
        )

    @property
    def mean(self):
        mu = self.prior_distribution.mean[..., None]
        mu = jnp.broadcast_to(mu, self.batch_shape + mu.shape[-2:])
        return self.data_distribution.mean + (self.design_matrix @ mu)[..., 0]

    @property
    def covariance_matrix(self):
        prior = to_linear_op(self.prior_distribution)
        data = to_linear_op(self.data_distribution)
        return data.cov() + self.design_matrix @ prior.cov() @ jnp.swapaxes(
            self.design_matrix, -2, -1
        )


def _inner_product(a, b):
    aT = jnp.swapaxes(a, -2, -1)
    return aT @ b
