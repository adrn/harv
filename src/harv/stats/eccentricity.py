"""Eccentricity priors, on ``e`` and on ``(sqrt(e) cos w, sqrt(e) sin w)``.

See ``docs/spec.md`` ("Statistical utilities" -> "Eccentricity disks").
"""

__all__ = (
    "HALF_NORMAL_ECC",
    "KIPPING_2013_ECC",
    "AbstractEccentricityDisk",
    "HalfNormalDisk",
    "KippingDisk",
)

import abc
from typing import final

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.typing import ArrayLike
from numpyro.distributions.distribution import DistributionMeta
from numpyro.distributions.util import validate_sample

from harv.stats.numpyro_ext import unit_disk

# The default eccentricity prior of every ``default_prior``: a half-normal with
# scale 0.5, truncated at e = 1.
HALF_NORMAL_ECC = dist.TruncatedNormal(0.0, 0.5, low=0.0, high=1.0)

# The Kipping (2013) eccentricity prior, thejoker's default.
KIPPING_2013_ECC = dist.Beta(0.867, 3.03)


class _AbstractDistributionMeta(DistributionMeta, abc.ABCMeta):
    """numpyro's metaclass plus ``ABCMeta``, so a ``Distribution`` can be abstract."""


class AbstractEccentricityDisk(dist.Distribution, metaclass=_AbstractDistributionMeta):
    """An eccentricity prior with uniform ``omega``, on the unit disk.

    The coordinates are ``(sqrt(e) cos(omega), sqrt(e) sin(omega))``, with
    ``e ~ ecc_prior`` and ``omega ~ Uniform(-pi, pi)``. The area element there is
    ``de domega / 2``, so the density is ``ecc_prior(e) / pi`` with
    ``e = x**2 + y**2``. It shares ``UnitDisk``'s support, so NUTS reuses its
    bijector. Concrete subclasses set ``ecc_prior``.
    """

    support = unit_disk

    @property
    @abc.abstractmethod
    def ecc_prior(self) -> dist.Distribution:
        """The 1-D prior on ``e``; a subclass sets it as a class attribute."""

    def __init__(self, *, validate_args: bool | None = None) -> None:
        super().__init__(batch_shape=(), event_shape=(2,), validate_args=validate_args)

    def sample(  # ty: ignore[invalid-method-override]
        self, key: jax.Array, sample_shape: tuple[int, ...] = ()
    ) -> jax.Array:
        """Draw ``e`` from ``ecc_prior`` and ``omega`` uniformly, then project."""
        key_e, key_w = jax.random.split(key)
        sqrt_ecc = jnp.sqrt(self.ecc_prior.sample(key_e, sample_shape))
        omega = jax.random.uniform(key_w, sample_shape, minval=-jnp.pi, maxval=jnp.pi)
        return jnp.stack([sqrt_ecc * jnp.cos(omega), sqrt_ecc * jnp.sin(omega)], -1)

    @validate_sample
    def log_prob(self, value: ArrayLike) -> jax.Array:
        """``ecc_prior.log_prob(e) - log(pi)`` inside the disk, else ``-inf``."""
        # Promote integers: finfo below needs an inexact dtype.
        value = jnp.asarray(value, dtype=jnp.result_type(value, float))
        ecc = jnp.sum(value**2, axis=-1)
        # Clamp so the origin gives a finite value (and gradient) instead of +inf.
        eps = jnp.finfo(ecc.dtype)
        ecc_c = jnp.clip(ecc, eps.tiny, 1.0 - eps.eps)
        lp = self.ecc_prior.log_prob(ecc_c) - jnp.log(jnp.pi)
        return jnp.where(ecc < 1.0, lp, -jnp.inf)


@final
class HalfNormalDisk(AbstractEccentricityDisk):
    """The default eccentricity prior with uniform ``omega``, on the unit disk.

    ``e ~ TruncatedNormal(0, 0.5, low=0, high=1)``, so the density is largest at
    ``e = 0`` and smooth there: in these coordinates it is
    ``exp(-(x**2 + y**2)**2 / 0.5) / Z``, flat at the origin.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from harv.stats import HalfNormalDisk
    >>> x = HalfNormalDisk().sample(jax.random.key(0), (1000,))
    >>> x.shape
    (1000, 2)
    >>> bool(jnp.all(jnp.sum(x**2, axis=-1) < 1))
    True
    >>> bool(jnp.isneginf(jax.jit(HalfNormalDisk().log_prob)(jnp.array([0.8, 0.8]))))
    True
    """

    ecc_prior = HALF_NORMAL_ECC


@final
class KippingDisk(AbstractEccentricityDisk):
    """Kipping (2013) eccentricity prior with uniform ``omega``, on the unit disk.

    ``e ~ Beta(0.867, 3.03)``, thejoker's default. The density has a mild cusp
    at the origin (``e**-0.133``), which NUTS samples correctly.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from harv.stats import KippingDisk
    >>> x = KippingDisk().sample(jax.random.key(0), (1000,))
    >>> bool(jnp.all(jnp.sum(x**2, axis=-1) < 1))
    True
    """

    ecc_prior = KIPPING_2013_ECC
