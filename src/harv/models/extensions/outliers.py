"""Outlier mixture: each measurement is an outlier with some probability.

The math, including why the marginal likelihood over the linear parameters has no
closed form and how the rejection sampler estimates it, is in
``docs/outlier-likelihood.md``.

Examples
--------
>>> from unxt import Q
>>> from harv.models.extensions import OutlierMixture
>>> [p.name for p in OutlierMixture(scale=Q(20.0, "km/s")).extra_params()]
['outlier_fraction']
"""

__all__ = ("OutlierMixture",)

from typing import Any, final

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.typing import ArrayLike
from unxt import AbstractQuantity, ustrip

from harv.models.extensions.base import AbstractExtension, ParamInfo

# Values-dict key of the per-measurement outlier flags (not a parameter).
FLAG_KEY = "outlier_flag"


@final
class OutlierMixture(AbstractExtension):
    r"""Model each measurement as an inlier or an outlier.

    With probability :math:`1 - f_\mathrm{out}` a measurement is an inlier,
    :math:`y_n \sim \mathcal{N}(\mu_n, c_n)`, and with probability
    :math:`f_\mathrm{out}` it is an outlier,
    :math:`y_n \sim \mathcal{N}(\mu_n, c_n + s_\mathrm{out}^2)`. Here :math:`\mu_n` is
    the model prediction and :math:`c_n` the variance after the extensions listed
    before this one (e.g. jitter). The extension declares one nonlinear parameter,
    ``outlier_fraction`` (:math:`f_\mathrm{out}`), whose prior goes in
    ``extension_priors`` like ``jitter``'s; the outlier scale
    :math:`s_\mathrm{out}` is fixed.

    The marginal likelihood over the linear parameters has no closed form. The
    :class:`~harv.samplers.RejectionSampler` estimates it without bias by sampling
    per-measurement outlier flags, and
    :class:`~harv.samplers.NumpyroSampler` supports the model only with
    ``marginalized=False``, where the flags sum out per measurement.

    The flags travel in the values dict under ``"outlier_flag"`` (shape
    ``(n_obs,)``; component-qualified in a
    :class:`~harv.models.JointModel`). They are not a parameter. Given flags,
    :meth:`modify_covariance` adds :math:`b_n s_\mathrm{out}^2` to the variances, so
    ``log_prob`` returns the flag-conditional marginal likelihood; without them the
    covariance is unchanged (the inlier variances, as used for ``chi_squared`` and
    plots), and the marginalized ``log_prob`` raises. Requires a diagonal
    covariance, so it cannot be combined with :class:`~harv.models.extensions.GP`.

    Parameters
    ----------
    scale
        The outlier scale :math:`s_\mathrm{out}`, in units convertible to the
        observations' (e.g. ``Q(20, "km/s")`` for RV, ``Q(5, "mas")`` for
        astrometry).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from unxt import Q
    >>> import harv
    >>> from harv.models.extensions import OutlierMixture
    >>> data = harv.RVData(time=Q([0.0, 10.0], "day"), rv=Q([1.0, 2.0], "km/s"),
    ...                    rv_err=Q([0.1, 0.1], "km/s"))
    >>> ext = OutlierMixture(scale=Q(2000.0, "m/s"))
    >>> ext.modify_covariance(jnp.array([0.01, 0.01]), data,
    ...                       {"outlier_flag": jnp.array([0.0, 1.0])})
    Array([0.01, 4.01], dtype=float64)
    """

    scale: AbstractQuantity

    def extra_params(self) -> tuple[ParamInfo, ...]:
        """Parameters introduced by this extension."""
        return (ParamInfo("outlier_fraction", ""),)

    def scale_value(self, data: Any) -> jax.Array:
        r""":math:`s_\mathrm{out}` stripped to the observations' unit."""
        return jnp.asarray(ustrip(str(data._get_obs().unit), self.scale))

    def modify_covariance(
        self,
        cov: jax.Array,
        data: Any,
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        """Add ``outlier_flag * scale**2`` to the variances, if flags are given."""
        flags = nonlinear_values.get(FLAG_KEY)
        if flags is None:
            return cov
        if cov.ndim != 1:
            msg = "OutlierMixture needs a diagonal covariance; it cannot follow GP"
            raise NotImplementedError(msg)
        return cov + flags * self.scale_value(data) ** 2


def mixture_log_terms(
    resid: ArrayLike, var: ArrayLike, f: ArrayLike, s2: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    r"""Per-measurement log inlier and outlier terms of the mixture.

    :math:`\ln[(1-f)\,\mathcal{N}(r|0,v)]` and :math:`\ln[f\,\mathcal{N}(r|0,v+s^2)]`.
    Their ``logaddexp`` is the per-measurement likelihood
    (``docs/outlier-likelihood.md``, Eq. ``explicit``) and
    ``exp(outlier - logaddexp)`` the responsibility (Eq. ``responsibility``).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.models.extensions.outliers import mixture_log_terms
    >>> lin, lout = mixture_log_terms(jnp.array([0.0, 10.0]), 1.0, 0.1, 100.0)
    >>> jnp.exp(lout - jnp.logaddexp(lin, lout)).round(3)
    Array([0.011, 1.   ], dtype=float64)
    """
    lin = jnp.log1p(-jnp.asarray(f)) + norm.logpdf(resid, 0.0, jnp.sqrt(var))
    lout = jnp.log(f) + norm.logpdf(resid, 0.0, jnp.sqrt(var + s2))
    return lin, lout
