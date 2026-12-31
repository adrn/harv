"""Abstract base for model parameterizations.

A *parameterization* declares the names, units, and roles (linear / nonlinear)
of model parameters and knows how to build the design matrix from data and
nonlinear parameter values.  Concrete subclasses implement :meth:`params` and
:meth:`design_matrix`; the linear/nonlinear split is derived automatically.
"""

__all__ = ("AbstractParameterization", "LinearPosterior")

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from harv.models.extensions.base import ParamInfo
from harv.stats.marginalized import ResolvedLinearPrior, _ln_correction_bound

if TYPE_CHECKING:
    from harv.models.extensions.companion import KeplerianCompanion
    from harv.models.priors import HarvPrior


class LinearPosterior(NamedTuple):
    """Gaussian conditional posterior of the marginalized linear parameters.

    What the prior-correction hooks of :class:`AbstractParameterization` receive:
    the posterior of the linear parameters given the data and the nonlinear values,
    under the *reference* prior the analytic marginalization used (``docs/spec.md``
    §`AbstractParameterization`). Values are unit-stripped, in the model's
    linear-parameter units.

    ``cov``, ``prior_scale`` and ``prior_loc`` are ``None`` unless the reference
    prior is a single Gaussian. When that Gaussian is truncated, ``truncation`` holds
    the resolved reference prior (its box) and ``mean``, ``cov`` describe the
    *untruncated* Gaussian, the conditional being that Gaussian restricted to the box.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.models.parameterizations.base import LinearPosterior
    >>> post = LinearPosterior(("a", "b"), jnp.zeros(2), jnp.eye(2), jnp.ones(2))
    >>> post.names
    ('a', 'b')
    """

    names: tuple[str, ...]
    """Names of the marginalized linear parameters, in column order."""
    mean: jax.Array
    """``(k,)`` conditional mean (the mixture mean for a mixture prior, the
    untruncated Gaussian's when ``truncation`` is set)."""
    cov: jax.Array | None
    """``(k, k)`` conditional covariance (untruncated when ``truncation`` is set)."""
    prior_scale: jax.Array | None
    """``(k,)`` standard deviations of the reference Gaussian prior."""
    prior_loc: jax.Array | None = None
    """``(k,)`` means of the reference Gaussian prior."""
    truncation: ResolvedLinearPrior | None = None
    """The reference prior when it is a single truncated Gaussian, else ``None``."""


class AbstractParameterization(eqx.Module):
    """Abstract base for model parameterizations.

    Subclasses must implement :meth:`params` (returning all parameter descriptors).  The
    :meth:`nonlinear_params` and :meth:`linear_params` convenience methods are derived
    automatically.

    Concrete parameterizations are also expected to override :meth:`default_prior`
    with a type-narrow signature describing their required scale arguments.
    """

    @abstractmethod
    def params(self) -> tuple[ParamInfo, ...]:
        """All parameters declared by this parameterization (nonlinear first)."""
        ...

    def nonlinear_params(self) -> tuple[ParamInfo, ...]:
        """Return only the nonlinear parameters."""
        return tuple(p for p in self.params() if not p.linear)

    def linear_params(self) -> tuple[ParamInfo, ...]:
        """Return only the linear parameters."""
        return tuple(p for p in self.params() if p.linear)

    def default_prior(self, **kwargs: Any) -> "HarvPrior":
        """Build a :class:`~harv.models.priors.HarvPrior` with sensible defaults.

        Each concrete parameterization overrides this with its own type-narrow
        signature for the required scale arguments (e.g. ``sigma_K0`` for RV,
        ``sigma_a0`` for astrometry).  The base implementation raises
        :class:`NotImplementedError`; ``default_prior`` is *not* declared
        ``@abstractmethod`` because subclass signatures legitimately differ.

        Parameters
        ----------
        **kwargs
            Parameterization-specific keyword arguments (scale arguments and
            per-parameter prior overrides).

        Returns
        -------
        HarvPrior
            A prior whose ``nonlinear_priors`` and ``linear_priors`` entries
            match the names declared by ``self.params()``.
        """
        msg = (
            f"{type(self).__name__} does not implement default_prior(...). "
            "Concrete parameterizations should override this method."
        )
        raise NotImplementedError(msg)

    def derived_eccentricity(self, nonlinear_values: dict[str, Any]) -> Any | None:  # noqa: ARG002
        """Eccentricity implied by this parameterization, if it is not a parameter.

        ``LinearPriorCallable`` implementations such as
        :class:`~harv.models.priors.callables.PeriodDependentKPrior` are written
        against the standard parameter names, so a parameterization that encodes
        eccentricity indirectly must say how to recover it or those priors cannot be
        evaluated at all.

        Returns ``None`` by default, which covers both parameterizations that carry
        ``eccentricity`` directly as a nonlinear parameter (nothing to derive) and the
        Kepler-free Fourier bases (no eccentricity exists). Override when the value is
        derivable but absent -- see
        :class:`~harv.models.parameterizations.rv.SqrtEccRV`.

        Parameters
        ----------
        nonlinear_values
            Nonlinear parameter values keyed by bare parameter name.

        Returns
        -------
            The derived eccentricity, or ``None`` when this parameterization does not
            imply one.
        """
        return None

    def linear_log_prior_correction(
        self,
        posterior: LinearPosterior,  # noqa: ARG002
    ) -> jax.Array | None:
        """Optional log-prior correction added to the marginal log-likelihood.

        Called after Gaussian marginalization, with the conditional posterior of the
        marginalized linear parameters under the reference prior. Returns ``None``
        (no correction) by default; only called when
        :attr:`applies_linear_prior_correction` is ``True``.

        Non-trivial when the parameterization's linear parameters are not the
        natural physical ones and the physical prior is not the Gaussian reference:
        the Thiele-Innes constants of
        :class:`~harv.models.parameterizations.gaia.ThieleInnesAstrometry`, or the
        amplitudes of :class:`~harv.models.parameterizations.rv.ThieleInnesRV`.

        Parameters
        ----------
        posterior
            Conditional posterior of the marginalized linear parameters.

        Returns
        -------
        jax.Array or None
            Scalar log-correction to add to the marginal log-likelihood, or
            ``None`` if no correction is needed.
        """
        return None

    def linear_log_prior_correction_bound(
        self,
        posterior: LinearPosterior,  # noqa: ARG002
    ) -> jax.Array | None:
        """Cheap upper bound on :meth:`linear_log_prior_correction`.

        ``None`` when no correction applies. ``+inf`` (no bound known, the default of
        a parameterization with a correction) and NaN (it could not be computed) both
        mean that the correction itself must be evaluated.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> from harv.models.parameterizations import ThieleInnesRV
        >>> from harv.models.parameterizations.base import LinearPosterior
        >>> names = ("rv_kcosw", "rv_ksinw")
        >>> post = LinearPosterior(
        ...     names, jnp.ones(2), jnp.eye(2), jnp.full(2, 5.0), jnp.zeros(2)
        ... )
        >>> bound = ThieleInnesRV().linear_log_prior_correction_bound(post)
        >>> bool(bound > ThieleInnesRV().linear_log_prior_correction(post))
        True
        """
        return jnp.asarray(jnp.inf) if self.applies_linear_prior_correction else None

    def sample_linear_posterior(
        self,
        posterior: LinearPosterior,  # noqa: ARG002
        key: jax.Array,  # noqa: ARG002
        conditional_draw: jax.Array,  # noqa: ARG002
        *,
        use_mean: bool = False,  # noqa: ARG002
    ) -> jax.Array | None:
        """Optional draw of the linear parameters under the corrected prior.

        The sampling counterpart of :meth:`linear_log_prior_correction`. Returns
        ``None`` by default, and the caller keeps ``conditional_draw``, a draw (or
        with ``use_mean=True`` the mean) of the reference-prior conditional.

        Parameters
        ----------
        posterior
            Conditional posterior of the marginalized linear parameters.
        key
            PRNG key, independent of the one that drew ``conditional_draw``.
        conditional_draw
            ``(k,)`` draw from the reference-prior conditional (its mean when
            ``use_mean``), for implementations that transform it.
        use_mean
            Return the posterior mean instead of a draw.

        Returns
        -------
        jax.Array or None
            ``(k,)`` linear-parameter values in ``posterior.names`` order, or
            ``None`` to keep ``conditional_draw``.
        """
        return None

    def _required_marginalized(self) -> tuple[tuple[str, ...], str]:
        """Linear names the prior correction needs marginalized, and the error text.

        ``((), "")`` by default. See :func:`_require_amplitudes_marginalized`.
        """
        return (), ""

    @property
    def applies_linear_prior_correction(self) -> bool:
        """Whether :meth:`linear_log_prior_correction` can return a correction.

        Static, so callers can skip the conditional-mean solve, and refuse ties
        into a parameterization whose correction assumes independent linear
        parameters (spec §Tied linear parameters). ``False`` by default.
        """
        return False


def _require_amplitudes_marginalized(
    parameterization: "AbstractParameterization | KeplerianCompanion",
    marginalized_names: tuple[str, ...],
    delta_fixed: tuple[str, ...] = (),
) -> None:
    """Raise unless ``parameterization``'s prior correction can apply.

    A parameterization whose exact prior is a correction to the Gaussian
    marginalization (``ThieleInnesRV``, ``ThieleInnesAstrometry``) needs the
    corrected linear parameters marginalized; sampled or given ones would silently
    get the reference prior instead (spec §ThieleInnesRV,
    §ThieleInnesAstrometry). The one exception is all of them fixed by
    ``Delta`` priors (``delta_fixed``), which needs no prior on them. Called on the
    marginalized set actually built (``_build_marg_blocks``, which every
    marginalized path goes through), with ``()`` where nothing is marginalized, and
    on the requested names in auto mode, where that names the common cause sooner;
    a no-op for every other parameterization. Components call it for each
    ``KeplerianCompanion`` too.
    """
    names, msg = parameterization._required_marginalized()
    if not set(names) <= set(marginalized_names) and not set(names) <= set(delta_fixed):
        raise ValueError(msg)


def _block_correction_bound(
    parameterization: AbstractParameterization, posterior: LinearPosterior
) -> jax.Array | None:
    """``linear_log_prior_correction_bound`` for ``_required_marginalized``'s names.

    For a correction that swaps their Gaussian reference for a normalized prior.
    """
    names, _ = parameterization._required_marginalized()
    if not set(names) & set(posterior.names):
        return None
    _require_amplitudes_marginalized(parameterization, posterior.names)
    if (
        posterior.cov is None
        or posterior.prior_scale is None
        or posterior.prior_loc is None
    ):
        return jnp.asarray(jnp.inf)
    return _ln_correction_bound(
        posterior.mean,
        posterior.cov,
        posterior.prior_loc,
        posterior.prior_scale,
        tuple(posterior.names.index(n) for n in names),
        posterior.truncation,
    )


def _require_linear_priors(
    parameterization: "AbstractParameterization | KeplerianCompanion",
    linear_priors: dict | None,
) -> None:
    """Raise if ``parameterization``'s exact prior would go without ``linear_priors``.

    Its exact prior is a correction to marginalizing its linear parameters, which
    needs priors; without them the result would silently carry no prior on them.
    A no-op with priors, and for every other parameterization.
    """
    if linear_priors is None and parameterization.applies_linear_prior_correction:
        msg = (
            f"{type(parameterization).__name__}'s exact prior needs its linear "
            "parameters marginalized, which cannot be done without linear_priors: "
            "pass linear_priors, or use marginalized_names=() for the bare "
            "likelihood at the given linear values."
        )
        raise ValueError(msg)
