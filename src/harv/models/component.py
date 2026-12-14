"""Abstract base for component models.

A *component model* generates predictions for a single data type (RV or
astrometry) and evaluates the log-likelihood -- either by analytically
marginalizing over the linear parameters or by evaluating at explicit values.
"""

__all__ = ("AbstractComponentModel",)

from abc import abstractmethod
from collections.abc import Callable
from typing import Any, NamedTuple, cast

import equinox as eqx
import jax
import numpyro
import numpyro.distributions as dist
import quaxed.numpy as jnp
from unxt import Q
from unxt.quantity import ustrip

from harv.data.datasets import AbstractData
from harv.distributions import QuantityDistribution
from harv.models._helpers import (
    LinearPriorCallable,
    NonlinearPriorDist,
    PriorDist,
    _explicit_scalar_dist,
    _is_callable_prior,
    _joint_site_name,
    _needs_explicit_sampling,
    _nonlinear_groups,
    _nonlinear_unit,
    _resolve_linear_priors,
    _sample_explicit_linear_prior,
    _split_group,
    _unwrap_dist,
    _without_validation,
    pinned_linear_names,
)
from harv.models.extensions.base import AbstractExtension, ParamInfo
from harv.models.extensions.outliers import FLAG_KEY, OutlierMixture, mixture_log_terms
from harv.models.parameterizations.base import AbstractParameterization
from harv.models.ties import TiedPrior
from harv.stats import MarginalizedLinear
from harv.stats.linear_op import to_linear_op
from harv.stats.marginalized import (
    GeneralizedMarginalizedLinear,
    ResolvedLinearPrior,
    build_marginalized,
)


class _MargComponents(NamedTuple):
    """Internal return type of ``_build_marginalized_linear``."""

    dist: MarginalizedLinear | GeneralizedMarginalizedLinear
    obs: jax.Array
    marg_names: tuple[str, ...]
    explicit_names: tuple[str, ...]
    linear_params: dict[str, jax.Array]


class _MargBuildingBlocks(NamedTuple):
    """Intermediate building blocks before constructing ``MarginalizedLinear``.

    Returned by ``_build_marg_blocks``. The ``_build_marginalized_linear`` method
    assembles these into a full ``_MargComponents``. This exists so we can support
    shared linear parameters in joint models.
    """

    X: jax.Array  # (n, k_marg) — marginalized design matrix
    y: jax.Array  # (n,) — residualized observations
    cov: jax.Array  # (n,) diagonal or (n, n) full noise covariance
    marg_names: tuple[str, ...]  # length k_marg
    prior: ResolvedLinearPrior  # loc/scale/weights/bounds over the marg columns
    explicit_linear: dict[str, Any]  # explicit linear param values (unit-stripped)


def _reject_tied_priors(linear_priors: dict[str, Any] | None) -> None:
    """Ties fold a column into another's on the joint path; a component has none."""
    tied_names = [
        name for name, p in (linear_priors or {}).items() if isinstance(p, TiedPrior)
    ]
    if tied_names:
        msg = f"{tied_names} have tied() priors, which need a JointModel."
        raise NotImplementedError(msg)


def _data_dist(cov: jax.Array) -> dist.Distribution:
    """Zero-mean data distribution for a 1-d (diagonal) or 2-d noise covariance."""
    if cov.ndim == 1:
        return dist.Normal(0.0, jnp.sqrt(cov))
    return dist.MultivariateNormal(loc=jnp.zeros(cov.shape[0]), covariance_matrix=cov)


class AbstractComponentModel(eqx.Module):
    """Abstract base for single-data-type component models.

    Component models are *templates*: they carry only ``parameterization`` and
    ``extensions`` (config). ``data`` and ``linear_priors`` are passed at
    evaluation time to the methods that need them. This means the same model
    instance can be re-used across multiple datasets without rebuilding.

    Concrete subclasses must implement:

    - ``_param_infos``: all parameter descriptors.
    - ``_base_design_matrix(nonlinear_values, data)``: the base design matrix from
      runtime data + nonlinear values.
    - ``_strip_obs(data)``: return (obs, obs_err) as unit-stripped JAX arrays.
    - ``_obs_unit(data)``: the physical unit string of the observations.

    Concrete subclasses must also declare:

    - ``parameterization``: the AbstractParameterization describing the
      parameter set and design matrix.
    - ``extensions``: tuple of AbstractExtension (model modifiers).
    """

    # Concrete subclasses must declare:
    parameterization: eqx.AbstractVar[AbstractParameterization]
    extensions: eqx.AbstractVar[tuple[AbstractExtension, ...]]

    # Subclass hooks

    @abstractmethod
    def _param_infos(self) -> tuple[ParamInfo, ...]:
        """All parameter descriptors (base + extensions, nonlinear first)."""

    # NOTE: these abstract hooks take ``data: Any`` rather than ``AbstractData``
    # because concrete subclasses narrow it to their own dataset type (e.g.
    # ``RVModel._strip_obs(data: RVData)``) and access type-specific fields.
    # A narrowed override of an ``AbstractData`` param would be an LSP violation;
    # ``Any`` lets each model declare its concrete data contract.
    @abstractmethod
    def _base_design_matrix(
        self, nonlinear_values: dict[str, Any], data: Any
    ) -> jax.Array:
        """Build the base design matrix from data and nonlinear values.

        Columns correspond to the *base* linear parameters only (no
        extensions). Extensions append columns via ``modify_design_matrix``.
        """

    @abstractmethod
    def _strip_obs(self, data: Any) -> tuple[jax.Array, jax.Array]:
        """Return (observations, observation_errors) as unit-stripped arrays.

        Both arrays have shape ``(n_obs,)`` and share an implicit common unit
        (e.g. ``km/s`` for RV, ``mas`` for astrometry).
        """

    @abstractmethod
    def _obs_unit(self, data: Any) -> str:
        """The physical unit string of the observations (e.g. ``'km/s'``)."""

    def _linear_param_units(self, data: Any) -> dict[str, str]:
        """Map from linear parameter name to its concrete unit string.

        The default implementation returns ``obs_unit`` for every linear
        parameter.  Subclasses where different linear parameters have
        different units (e.g. astrometry: mas vs mas/yr) must override.
        """
        obs_unit = self._obs_unit(data)
        return dict.fromkeys(self._all_linear_names(), obs_unit)

    # Derived values:

    def _all_linear_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self._param_infos() if p.linear)

    def _all_nonlinear_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self._param_infos() if not p.linear)

    def _base_nonlinear_names(self) -> frozenset[str]:
        """Base (non-extension) nonlinear parameter names.

        Extension parameters (jitter, etc.) are excluded because they
        need different unit-wrapping logic.
        """
        parameterization = getattr(self, "parameterization", None)
        if parameterization is not None and hasattr(parameterization, "params"):
            return frozenset(p.name for p in parameterization.params() if not p.linear)
        return frozenset()

    def _extract_explicit_linear_values(
        self,
        nonlinear_values: dict[str, Any],
        marginalized_names: tuple[str, ...],
    ) -> tuple[dict[str, Any], dict[str, jax.Array]]:
        """Split explicit linear values out of a flat parameter dict."""
        explicit_name_set = set(self._all_linear_names()) - set(marginalized_names)
        explicit_linear = {
            key: nonlinear_values[key]
            for key in list(nonlinear_values)
            if key in explicit_name_set
        }
        stripped_nonlinear = {
            key: value
            for key, value in nonlinear_values.items()
            if key not in explicit_linear
        }
        return stripped_nonlinear, explicit_linear

    def _auto_marginalized_names(
        self, linear_priors: dict[str, Any] | None
    ) -> tuple[str, ...]:
        """Classify which linear priors are analytically marginalized by default.

        Returns the linear parameter names the likelihood integrates out without
        being told to: Normal, truncated Normal (including ``HalfNormal``),
        Gaussian mixtures, and callables returning any of those.

        Two kinds stay explicit and are excluded -- ``Delta`` priors, whose value
        is fixed rather than integrated, and any parameter *read* by another
        prior's callable (``requires``; see
        :func:`~harv.models._helpers.pinned_linear_names`), which is why
        ``parallax`` remains sampled under the Gaia defaults. Their values must
        be passed alongside the nonlinear parameters.
        """
        if linear_priors is None:
            return self._all_linear_names()
        pinned = pinned_linear_names(linear_priors)
        return tuple(
            n
            for n, d in linear_priors.items()
            if not _needs_explicit_sampling(d, name=n, pinned_names=pinned)
        )

    def explicit_params(self, linear_priors: dict[str, Any] | None) -> tuple[str, ...]:
        """Names of parameters that must be explicitly sampled.

        Given a (resolved) ``linear_priors`` dict, returns all nonlinear
        parameters (orbital + extension, e.g. jitter) plus any linear
        parameters that are not analytically marginalized: those whose prior
        cannot be, and those another prior reads (e.g. the Gaia default
        ``parallax``; see :meth:`_auto_marginalized_names`).

        These are the keys that must appear in the ``values`` dict passed to
        :meth:`log_prob`.
        """
        marg = set(self._auto_marginalized_names(linear_priors))
        explicit_linear = tuple(n for n in self._all_linear_names() if n not in marg)
        return self._all_nonlinear_names() + explicit_linear

    def marginalized_params(
        self, linear_priors: dict[str, Any] | None
    ) -> tuple[str, ...]:
        """Names of linear parameters analytically marginalized in log_prob.

        Given a (resolved) ``linear_priors`` dict, returns the linear
        parameter names whose priors are Gaussian (or callable-returning-Normal)
        and so are integrated out analytically via the Woodbury identity
        rather than sampled. Their values are NOT required in the ``values``
        dict; they are recovered afterward via :meth:`sample_conditional_linear`.
        """
        return self._auto_marginalized_names(linear_priors)

    def _full_design_matrix(
        self,
        nonlinear_values: dict[str, Any],
        data: AbstractData,
    ) -> jax.Array:
        """Base design matrix + extension columns."""
        X = self._base_design_matrix(nonlinear_values, data)
        for ext in self.extensions:
            X = ext.modify_design_matrix(X, data, nonlinear_values)
        return X

    def _full_obs_err(
        self,
        obs_err: jax.Array,
        nonlinear_values: dict[str, Any],
        data: AbstractData,
    ) -> jax.Array:
        """Observation errors modified by extensions (jitter, GP, ...).

        Returns a 1-d diagonal or a 2-d covariance matrix depending on
        whether any extension promotes the shape.
        """
        cov = obs_err**2  # start with variances (diagonal)
        for ext in self.extensions:
            cov = ext.modify_covariance(cov, data, nonlinear_values)
        if cov.ndim == 2 and self._outlier_mixture() is not None:
            msg = "OutlierMixture needs a diagonal covariance; it can't be used with GP"
            raise NotImplementedError(msg)
        return cov

    def _outlier_mixture(self) -> OutlierMixture | None:
        """The attached :class:`~harv.models.extensions.OutlierMixture`, if any."""
        found = [ext for ext in self.extensions if isinstance(ext, OutlierMixture)]
        if len(found) > 1:
            msg = "A model takes at most one OutlierMixture extension"
            raise ValueError(msg)
        return found[0] if found else None

    def _require_outlier_flags(self, nonlinear_values: dict[str, Any]) -> None:
        """Refuse a marginal likelihood that would treat every point as an inlier."""
        if self._outlier_mixture() is not None and FLAG_KEY not in nonlinear_values:
            msg = (
                "This model has an OutlierMixture, whose marginal likelihood over the "
                "linear parameters has no closed form. Pass per-measurement flags as "
                f"values[{FLAG_KEY!r}] for the flag-conditional marginal, evaluate the "
                "explicit likelihood (linear_values, no marginalization), or use "
                "RejectionSampler / NumpyroSampler(marginalized=False)."
            )
            raise ValueError(msg)

    # Marginalization internals

    def _classify_columns(
        self,
        marginalized_names: tuple[str, ...],
        explicit_param_values: dict[str, jax.Array],
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Split design-matrix columns into marginalized vs explicit.

        Returns (all_cols, explicit_names, marg_names).
        """
        all_cols = self._all_linear_names()
        explicit_names = tuple(
            n
            for n in all_cols
            if n not in marginalized_names or n in explicit_param_values
        )
        marg_names = tuple(n for n in all_cols if n not in explicit_names)
        return all_cols, explicit_names, marg_names

    def _assemble_prior(
        self,
        marg_names: tuple[str, ...],
        _: dict[str, Any],
        data: AbstractData,
        linear_priors: dict[str, Any] | None,
    ) -> tuple[dict[str, PriorDist | LinearPriorCallable], dict[str, str]]:
        """Gather priors and units for marginalized columns.

        Returns (prior_dict, unit_dict).
        """
        if linear_priors is None:
            msg = "Cannot marginalize without linear_priors"
            raise ValueError(msg)

        obs_unit = self._obs_unit(data)
        param_units = self._linear_param_units(data)

        prior_dict: dict[str, PriorDist | LinearPriorCallable] = {}
        unit_dict: dict[str, str] = {}
        for name in marg_names:
            if name in linear_priors:
                prior_dict[name] = linear_priors[name]
                unit_dict[name] = param_units.get(name, obs_unit)

        return prior_dict, unit_dict

    @staticmethod
    def _handle_delta_priors(
        prior_dict: dict[str, PriorDist | LinearPriorCallable],
        unit_dict: dict[str, str],
        obs_unit: str,
        explicit_names: tuple[str, ...],
        marg_names: tuple[str, ...],
        linear_params: dict[str, jax.Array],
    ) -> tuple[
        dict[str, PriorDist | LinearPriorCallable],
        dict[str, str],
        tuple[str, ...],
        tuple[str, ...],
        dict[str, jax.Array],
    ]:
        """Reclassify Delta priors as explicit parameters."""
        delta_fixed: dict[str, jax.Array] = {}
        for name in list(prior_dict.keys()):
            prior_dist = prior_dict[name]
            if isinstance(prior_dist, QuantityDistribution) and isinstance(
                prior_dist.distribution, dist.Delta
            ):
                unit = unit_dict.get(name, obs_unit)

                delta_fixed[name] = jnp.array(
                    ustrip(
                        unit,
                        Q(prior_dist.distribution.v, cast("str", prior_dist.unit)),
                    )
                )
                del prior_dict[name]
            elif isinstance(prior_dist, dist.Delta):
                delta_fixed[name] = jnp.array(prior_dist.v)
                del prior_dict[name]

        if delta_fixed:
            explicit_names = (*explicit_names, *delta_fixed)
            marg_names = tuple(n for n in marg_names if n not in delta_fixed)
            linear_params = {**linear_params, **delta_fixed}
            unit_dict = {n: v for n, v in unit_dict.items() if n not in delta_fixed}

        return prior_dict, unit_dict, explicit_names, marg_names, linear_params

    def _build_marg_blocks(
        self,
        nonlinear_values: dict[str, Any],
        marginalized_names: tuple[str, ...],
        explicit_linear: dict[str, jax.Array],
        data: AbstractData,
        linear_priors: dict[str, Any] | None,
    ) -> _MargBuildingBlocks:
        """Extract the building blocks needed to construct a MarginalizedLinear.

        This method performs all classification, prior resolution, and
        design-matrix slicing, but stops short of constructing the final
        ``MarginalizedLinear`` and ``_MargComponents``.  It is used by
        :meth:`_build_marginalized_linear` (single-component path) and by
        :meth:`~harv.models.joint.JointModel._build_joint_marginalized_linear`
        (joint-marginalization path).

        Parameters
        ----------
        nonlinear_values
            Nonlinear parameter values (unit-stripped scalars).
        marginalized_names
            Which linear params to marginalize.
        explicit_linear
            Values for any linear params evaluated explicitly (unit-stripped).
        data
            Raw data object (passed to extensions and to ``_strip_obs``).
        linear_priors
            Per-parameter priors for analytic marginalization.

        Returns
        -------
            Marginalization building blocks for this component.
        """
        X = self._full_design_matrix(nonlinear_values, data)
        arr_obs, arr_obs_err = self._strip_obs(data)
        obs_unit = self._obs_unit(data)

        # Apply extension covariance modifications
        cov = self._full_obs_err(arr_obs_err, nonlinear_values, data)

        all_cols, explicit_names, marg_names = self._classify_columns(
            marginalized_names, explicit_linear
        )

        prior_dict, unit_dict = self._assemble_prior(
            marg_names, nonlinear_values, data, linear_priors
        )

        # Handle Delta priors
        prior_dict, unit_dict, explicit_names, marg_names, linear_params = (
            self._handle_delta_priors(
                prior_dict,
                unit_dict,
                obs_unit,
                explicit_names,
                marg_names,
                dict(explicit_linear),
            )
        )

        if len(marg_names) == 0:
            msg = (
                "No marginalized parameters remain after classification -- "
                "cannot build MarginalizedLinear"
            )
            raise ValueError(msg)

        # Subtract explicit linear contributions from observations
        if linear_params:
            idx = jnp.array([all_cols.index(n) for n in linear_params])
            y = jnp.array([linear_params[n] for n in linear_params])
            arr_obs = arr_obs - X[:, idx] @ y

        # Slice to marginalized columns
        marg_idx = jnp.array([all_cols.index(n) for n in marg_names])
        X_marg = X[:, marg_idx]

        # Resolve to MVN prior.
        # Wrap explicit linear values in Quantity so that callable priors
        # (e.g. ParallaxDependentProperMotionPrior) can read their units.
        param_units = self._linear_param_units(data)
        extra_q: dict[str, Any] = {}
        for name, val in linear_params.items():
            u = param_units.get(name, "")
            extra_q[name] = Q(val, u) if u else val
        resolved_prior = _resolve_linear_priors(
            prior_dict,
            nonlinear_values,
            unit_dict,
            extra_values=extra_q,
            parameterization=self.parameterization,
        )

        return _MargBuildingBlocks(
            X=X_marg,
            y=arr_obs,
            cov=cov,
            marg_names=marg_names,
            prior=resolved_prior,
            explicit_linear=linear_params,
        )

    def _build_marginalized_linear(
        self,
        nonlinear_values: dict[str, Any],
        marginalized_names: tuple[str, ...],
        explicit_linear: dict[str, jax.Array],
        data: AbstractData,
        linear_priors: dict[str, Any] | None,
    ) -> _MargComponents:
        """Assemble the MarginalizedLinear distribution.

        Parameters
        ----------
        nonlinear_values
            Nonlinear parameter values (unit-stripped scalars).
        marginalized_names
            Which linear params to marginalize.
        explicit_linear
            Values for any linear params evaluated explicitly (unit-stripped).
        data
            Raw data object (passed to extensions).
        linear_priors
            Per-parameter priors for analytic marginalization.

        Returns
        -------
            Per-component marginalization components ready to be summed
            into a joint marginalization.
        """
        self._require_outlier_flags(nonlinear_values)
        blocks = self._build_marg_blocks(
            nonlinear_values, marginalized_names, explicit_linear, data, linear_priors
        )

        # Returns a bare MarginalizedLinear for the ordinary untruncated
        # single-Gaussian case, so that path is unchanged; a truncated or mixture
        # prior gets the wrapper, which exposes the same two methods.
        marg_dist = build_marginalized(blocks.X, blocks.prior, _data_dist(blocks.cov))
        explicit_names = tuple(blocks.explicit_linear.keys())
        return _MargComponents(
            marg_dist,
            blocks.y,
            blocks.marg_names,
            explicit_names,
            blocks.explicit_linear,
        )

    # Public API

    def log_prob(
        self,
        nonlinear_values: dict[str, Any],
        data: AbstractData,
        *,
        linear_priors: dict[str, Any] | None = None,
        linear_values: dict[str, jax.Array] | None = None,
        marginalized_names: tuple[str, ...] | None = None,
    ) -> jax.Array:
        """Compute the log-likelihood.

        Three calling conventions are supported:

        1. **Auto mode** (recommended): pass ``linear_priors`` and let the
           model classify which linear params to marginalize. Non-Gaussian
           linear priors are expected as entries in ``nonlinear_values``.
        2. **Manual marginalization**: pass ``marginalized_names`` (and
           optionally ``linear_values``) to control exactly which linear
           params are marginalized.
        3. **Explicit evaluation**: pass ``linear_values`` without
           ``marginalized_names`` (and ``linear_priors=None``) to evaluate
           the Gaussian log-likelihood at fixed linear parameter values.

        Parameters
        ----------
        nonlinear_values
            Parameter values.  In auto mode this may contain explicit
            linear parameter values alongside the nonlinear ones.
        data
            Runtime observation data (RVData / GaiaAstrometryData / SystemData).
        linear_priors
            Per-parameter priors for analytic marginalization. Required for
            auto and manual-marginalization modes.
        linear_values
            Explicit linear parameter values (unit-stripped).  When given
            without ``marginalized_names``, triggers explicit evaluation.
        marginalized_names
            Which linear params to marginalize (manual mode).

        Returns
        -------
            Scalar log-likelihood.
        """
        _reject_tied_priors(linear_priors)
        # Auto mode: classify from linear_priors, extract explicit from values
        if (
            linear_priors is not None
            and linear_values is None
            and marginalized_names is None
        ):
            marginalized_names = self._auto_marginalized_names(linear_priors)
            all_linear = set(self._all_linear_names())
            linear_values = {
                k: nonlinear_values[k]
                for k in list(nonlinear_values)
                if k in all_linear
            }
            nonlinear_values = {
                k: v for k, v in nonlinear_values.items() if k not in all_linear
            }
            return self._log_prob_marginalized(
                nonlinear_values, marginalized_names, linear_values, data, linear_priors
            )

        # Manual marginalization mode
        if marginalized_names is not None and linear_priors is not None:
            if linear_values is None:
                nonlinear_values, linear_values = self._extract_explicit_linear_values(
                    nonlinear_values,
                    marginalized_names,
                )
            if len(marginalized_names) == 0:
                return self._log_prob_explicit(
                    nonlinear_values, linear_values or {}, data
                )
            return self._log_prob_marginalized(
                nonlinear_values,
                marginalized_names,
                linear_values or {},
                data,
                linear_priors,
            )

        # Explicit evaluation
        return self._log_prob_explicit(nonlinear_values, linear_values or {}, data)

    def _log_prob_marginalized(
        self,
        nonlinear_values: dict[str, Any],
        marginalized_names: tuple[str, ...],
        explicit_linear: dict[str, jax.Array],
        data: AbstractData,
        linear_priors: dict[str, Any] | None,
    ) -> jax.Array:
        c = self._build_marginalized_linear(
            nonlinear_values, marginalized_names, explicit_linear, data, linear_priors
        )
        return self._corrected_log_prob(c.dist, c.obs, c.marg_names)

    def _corrected_log_prob(
        self,
        marg_dist: MarginalizedLinear | GeneralizedMarginalizedLinear,
        obs: jax.Array,
        marg_names: tuple[str, ...],
    ) -> jax.Array:
        """Marginal log-likelihood plus the parameterization's Jacobian correction.

        The correction is non-trivial for e.g. ThieleInnesGaiaAstrometry, where the
        TI linear params (A,B,F,G) are not the natural physical params
        (a0, ω, Ω, cos i) and a Jacobian correction is needed to recover
        the correct posterior.  The conditional mean is a zeroth-order
        approximation following Hsieh et al.
        """
        base_lp: jax.Array = marg_dist.log_prob(obs)
        parameterization = getattr(self, "parameterization", None)
        if parameterization is not None:
            cond_mean = marg_dist.conditional(obs).mean  # (n_marg_params,)
            linear_map = dict(zip(marg_names, cond_mean, strict=True))
            correction = parameterization.linear_log_prior_correction(linear_map)
            if correction is not None:
                return base_lp + correction
        return base_lp

    def predict(
        self,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        data: AbstractData,
    ) -> jax.Array:
        """Full predicted observable ``y_pred = X @ y`` at the data times.

        ``X`` is the extension-augmented design matrix
        (:meth:`_full_design_matrix`) and ``y`` is the ordered linear-parameter
        vector built from ``linear_values`` (missing entries default to ``0``).
        Used by :meth:`_log_prob_explicit`, :meth:`chi_squared`, and the plot
        functions so that every prediction path shares the same construction.
        """
        X = self._full_design_matrix(nonlinear_values, data)
        y = jnp.array(
            [linear_values.get(name, 0.0) for name in self._all_linear_names()]
        )
        return X @ y

    def _log_prob_explicit(
        self,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        data: AbstractData,
    ) -> jax.Array:
        """Explicit log-likelihood (no marginalization).

        Gaussian, or with an OutlierMixture the per-measurement mixture with the
        flags summed out (``docs/outlier-likelihood.md``, Eq. ``explicit``).
        """
        outliers = self._outlier_mixture()
        if outliers is not None:
            lin, lout = self._outlier_log_terms(
                outliers, nonlinear_values, linear_values, data
            )
            return jnp.logaddexp(lin, lout).sum()
        arr_obs, arr_obs_err = self._strip_obs(data)
        cov = self._full_obs_err(arr_obs_err, nonlinear_values, data)
        y_pred = self.predict(nonlinear_values, linear_values, data)
        if cov.ndim == 1:
            return dist.Normal(y_pred, jnp.sqrt(cov)).log_prob(arr_obs).sum()
        return dist.MultivariateNormal(loc=y_pred, covariance_matrix=cov).log_prob(
            arr_obs
        )

    def chi_squared(
        self,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        data: AbstractData,
    ) -> jax.Array:
        r"""Goodness-of-fit :math:`\chi^2` for one fully-specified parameter set.

        Unlike :meth:`log_prob` (which marginalizes the linear parameters and
        returns a *marginal* log-likelihood), this evaluates the model at the
        given linear-parameter values and returns the residual statistic

        .. math::

            \chi^2 = r^\top C^{-1} r, \qquad r = y_\mathrm{obs} - X\,y,

        where :math:`C` is the (extension-modified) observation covariance.  For
        a diagonal covariance this is :math:`\sum_i r_i^2 / \sigma_i^2`; a
        Gaussian-process extension promotes :math:`C` to a full matrix and the
        Mahalanobis form is used.  Jitter is included via the inflated :math:`C`.

        Parameters
        ----------
        nonlinear_values
            Nonlinear parameter values (orbital + any extension parameters), in
            the same form accepted by :meth:`log_prob`.
        linear_values
            Linear parameter values, unit-stripped to the model's linear
            parameter units (see :meth:`_linear_param_units`).
        data
            Runtime observation data.

        Returns
        -------
            Scalar :math:`\chi^2`.
        """
        arr_obs, arr_obs_err = self._strip_obs(data)
        cov = self._full_obs_err(arr_obs_err, nonlinear_values, data)
        resid = arr_obs - self.predict(nonlinear_values, linear_values, data)

        if cov.ndim == 1:
            return jnp.sum(resid**2 / cov)
        return resid @ jnp.linalg.solve(cov, resid)

    def outlier_probability(
        self,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        data: AbstractData,
    ) -> jax.Array:
        r"""Probability that each measurement is an outlier, given all parameters.

        The responsibility
        :math:`r_n = f\,\mathcal{N}(y_n|\mu_n, c_n + s^2) / [f\,\mathcal{N}(y_n|\mu_n,
        c_n + s^2) + (1-f)\,\mathcal{N}(y_n|\mu_n, c_n)]` of the
        :class:`~harv.models.extensions.OutlierMixture` (``docs/outlier-likelihood.md``,
        Eq. ``responsibility``). Averaged over posterior samples it estimates the
        posterior probability that measurement :math:`n` is an outlier.

        Parameters
        ----------
        nonlinear_values
            Nonlinear parameter values, including ``outlier_fraction``.
        linear_values
            Linear parameter values (unit-stripped, as for :meth:`chi_squared`).
        data
            Runtime observation data.

        Returns
        -------
            Shape ``(n_obs,)``.
        """
        outliers = self._outlier_mixture()
        if outliers is None:
            msg = "outlier_probability needs an OutlierMixture extension"
            raise ValueError(msg)
        lin, lout = self._outlier_log_terms(
            outliers, nonlinear_values, linear_values, data
        )
        return jnp.exp(lout - jnp.logaddexp(lin, lout))

    def _outlier_log_terms(
        self,
        outliers: OutlierMixture,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        data: AbstractData,
    ) -> tuple[jax.Array, jax.Array]:
        """Per-measurement inlier and outlier log terms at explicit linear values.

        The inlier variance is built without any ``outlier_flag`` in the values, so
        flags passed along (e.g. from the sampler) do not add the outlier scale twice.
        """
        arr_obs, arr_obs_err = self._strip_obs(data)
        inlier_values = {k: v for k, v in nonlinear_values.items() if k != FLAG_KEY}
        cov = self._full_obs_err(arr_obs_err, inlier_values, data)
        resid = arr_obs - self.predict(nonlinear_values, linear_values, data)
        return mixture_log_terms(
            resid,
            cov,
            nonlinear_values["outlier_fraction"],
            outliers.scale_value(data) ** 2,
        )

    def _log_prob_profile(
        self, nonlinear_values: dict[str, Any], data: AbstractData
    ) -> jax.Array:
        r"""Profile log-likelihood: *maximized* over every linear parameter.

        The counterpart to :meth:`_log_prob_marginalized`, which integrates the
        linear parameters out instead. This is the statistic classical
        periodograms report; harv reaches it via ``periodogram(..., prior=False)``.
        See ``docs/spec.md``, "Profile mode (``prior=False``)", for the
        definition and its consequences.

        There are no linear priors here -- not a wide-prior limit of the
        marginal likelihood, which diverges -- so *every* linear column is
        profiled and ``parameterization.linear_log_prior_correction`` is
        deliberately not applied: with no prior there is no measure to correct.

        Parameters
        ----------
        nonlinear_values
            Nonlinear parameter values (unit-stripped scalars).
        data
            Runtime observation data.

        Returns
        -------
            Scalar profile log-likelihood.
        """
        X = self._full_design_matrix(nonlinear_values, data)
        arr_obs, arr_obs_err = self._strip_obs(data)
        cov = self._full_obs_err(arr_obs_err, nonlinear_values, data)
        op = to_linear_op(_data_dist(cov))

        # Column form throughout: solve_tril on a 1-d vector broadcasts to
        # (n, n) instead of raising, and returns a plausible wrong answer.
        # (positional flag: LinearOp is a NamedTuple of bare callables)
        Xw = op.solve_tril(X, False)  # noqa: FBT003
        yw = op.solve_tril(arr_obs[:, None], False)  # noqa: FBT003

        # quaxed.numpy.linalg has no lstsq, and these are plain unit-stripped
        # arrays. SVD-based, so it stays finite where the model columns go
        # collinear with the base ones (trial periods past the baseline).
        chi2 = jax.numpy.linalg.lstsq(Xw, yw)[1].sum()

        n_obs = arr_obs.shape[0]
        return -0.5 * chi2 - op.half_log_det() - 0.5 * n_obs * jnp.log(2.0 * jnp.pi)

    def sample_conditional_linear(
        self,
        nonlinear_values: dict[str, Any],
        data: AbstractData,
        *,
        key: jax.Array,
        linear_priors: dict[str, Any] | None = None,
        marginalized_names: tuple[str, ...] | None = None,
        explicit_linear: dict[str, jax.Array] | None = None,
        use_mean: bool = False,
    ) -> dict[str, jax.Array]:
        """Sample linear parameters from the conditional posterior.

        In auto mode (both ``marginalized_names`` and ``explicit_linear``
        are ``None``), the method classifies from ``linear_priors`` and
        extracts explicit linear values from ``nonlinear_values``.

        Returns all linear parameter values (both sampled and explicit),
        unit-stripped.

        When ``use_mean=True``, the conditional posterior **mean** is returned
        for the marginalized linear parameters instead of a random draw. For
        a Gaussian conditional this is also the conditional MAP. This is the
        appropriate choice when completing a MAP estimate (see
        :meth:`~harv.samplers.NumpyroSampler.optimize`); MCMC paths should keep
        the default ``use_mean=False``.
        """
        _reject_tied_priors(linear_priors)
        # Auto-classify when no explicit arguments given
        if (
            marginalized_names is None
            and explicit_linear is None
            and linear_priors is not None
        ):
            marginalized_names = self._auto_marginalized_names(linear_priors)
            all_linear = set(self._all_linear_names())
            explicit_lin_names = all_linear - set(marginalized_names)
            explicit_linear = {
                k: nonlinear_values[k]
                for k in list(nonlinear_values)
                if k in explicit_lin_names
            }
        elif marginalized_names is not None and explicit_linear is None:
            nonlinear_values, explicit_linear = self._extract_explicit_linear_values(
                nonlinear_values,
                marginalized_names,
            )

        if marginalized_names is not None and len(marginalized_names) == 0:
            return explicit_linear or {}

        marg_names = marginalized_names or self._all_linear_names()
        c = self._build_marginalized_linear(
            nonlinear_values, marg_names, explicit_linear or {}, data, linear_priors
        )
        cond = c.dist.conditional(c.obs)
        sample = cond.mean if use_mean else cond.sample(key)

        result: dict[str, jax.Array] = {}
        for i, name in enumerate(c.marg_names):
            result[name] = sample[i]
        for name in c.explicit_names:
            result[name] = c.linear_params[name]
        return result

    def numpyro_model(
        self,
        nonlinear_priors: dict[str, NonlinearPriorDist],
        data: AbstractData,
        linear_priors: dict[str, Any] | None,
        *,
        marginalized: bool = True,
        marginalized_names: tuple[str, ...] | None = None,
    ) -> Callable[[], None]:
        """Build a numpyro model function for MCMC sampling.

        Parameters
        ----------
        nonlinear_priors
            Prior distributions for nonlinear parameters. Keys are parameter
            names (e.g. ``"period"``, ``"eccentricity"``). Values are
            :class:`~numpyro.distributions.distribution.Distribution` or
            :class:`~harv.distributions.QuantityDistribution`.
        data
            Runtime observation data (RVData / GaiaAstrometryData).
        linear_priors
            Per-parameter priors for the linear parameters. Required when
            any marginalization happens (``marginalized=True`` or full
            non-marginalized mode that still needs explicit linear priors).
        marginalized
            If ``True`` (default), linear parameters are analytically
            marginalized and only nonlinear parameters are sampled. If
            ``False``, all parameters are sampled explicitly.
        marginalized_names
            Optional subset of linear parameter names to analytically
            marginalize when ``marginalized=True``. ``None`` means use the
            model's automatic prior-based classification.

        Returns
        -------
            A no-argument callable suitable for ``numpyro.infer.MCMC``.
        """
        _reject_tied_priors(linear_priors)
        if not marginalized and marginalized_names is not None:
            msg = "marginalized_names cannot be set when marginalized=False"
            raise ValueError(msg)
        if marginalized:
            return _without_validation(
                _build_marginalized_component_model(
                    self,
                    nonlinear_priors,
                    data,
                    linear_priors,
                    marginalized_names=marginalized_names,
                )
            )
        return _without_validation(
            _build_full_component_model(self, nonlinear_priors, data, linear_priors)
        )


# Numpyro model builder helpers (module-level for pickling)


def _sample_nonlinear_params(
    nonlinear_priors: dict[str, NonlinearPriorDist],
) -> dict[str, Any]:
    """Sample nonlinear parameters inside a numpyro model context.

    Returns a dict of sampled values. QuantityDistribution values are
    sampled from the underlying distribution; the unit is stored in the
    prior for later conversion. A joint prior is one site (``"sqrte_cosw,sqrte_sinw"``)
    with a deterministic site per name, so posteriors are keyed by name.
    """
    values: dict[str, Any] = {}
    for names, d in _nonlinear_groups(nonlinear_priors).items():
        if len(names) == 1:
            values[names[0]] = numpyro.sample(names[0], d)
            continue
        draw = numpyro.sample(_joint_site_name(names), d)
        for name, v in _split_group(names, draw).items():
            values[name] = numpyro.deterministic(name, v)
    return values


def _apply_unit_conversions(
    values: dict[str, Any],
    nonlinear_priors: dict[str, NonlinearPriorDist],
    component: AbstractComponentModel,
) -> dict[str, Any]:
    """Convert sampled values from prior units to model units where needed.

    For QuantityDistribution priors on *base* (non-extension) nonlinear
    parameters, the sampled value is wrapped in a Quantity with the prior's
    unit. The model's Kepler solver handles stripping to internal units.

    Extension nonlinear parameters (e.g. jitter) are left as plain scalars
    because extension hooks operate on unit-stripped arrays.
    """
    base_params = component._base_nonlinear_names()
    result = dict(values)
    for name, d in nonlinear_priors.items():
        unit = _nonlinear_unit(d, name)
        if unit is not None and name in base_params:
            result[name] = Q(result[name], unit)
    return result


def _build_marginalized_component_model(
    component: AbstractComponentModel,
    nonlinear_priors: dict[str, NonlinearPriorDist],
    data: AbstractData,
    linear_priors: dict[str, Any] | None,
    *,
    marginalized_names: tuple[str, ...] | None = None,
) -> Callable[[], None]:
    """Build a marginalized numpyro model for a single component.

    Linear priors outside the marginalized subset are sampled explicitly via
    ``numpyro.sample`` and passed to
    ``component.log_prob(..., marginalized_names=...)``.
    """
    lp_dict = linear_priors or {}
    requested_marginalized_names = (
        component._auto_marginalized_names(linear_priors)
        if marginalized_names is None
        else marginalized_names
    )
    explicit_linear_prior = {
        name: prior_dist
        for name, prior_dist in lp_dict.items()
        if name not in set(requested_marginalized_names)
    }
    explicit_direct_prior = {
        name: prior_dist
        for name, prior_dist in explicit_linear_prior.items()
        if not callable(prior_dist)
        or isinstance(prior_dist, (dist.Distribution, QuantityDistribution))
    }
    explicit_callable_prior = {
        name: prior_dist
        for name, prior_dist in explicit_linear_prior.items()
        if callable(prior_dist)
        and not isinstance(prior_dist, (dist.Distribution, QuantityDistribution))
    }
    param_units = component._linear_param_units(data)

    def model_fn() -> None:
        values = _sample_nonlinear_params(nonlinear_priors)
        nonlinear_values = _apply_unit_conversions(values, nonlinear_priors, component)
        explicit_linear_values: dict[str, Any] = {}
        explicit_linear_q: dict[str, Any] = {}

        for name, prior_dist in explicit_direct_prior.items():
            raw = numpyro.sample(name, _unwrap_dist(prior_dist))
            target_unit = param_units.get(name, "")
            if isinstance(prior_dist, QuantityDistribution) and target_unit:
                raw = ustrip(target_unit, Q(raw, cast("str", prior_dist.unit)))
            explicit_linear_values[name] = raw
            explicit_linear_q[name] = Q(raw, target_unit) if target_unit else raw

        for name, prior_dist in explicit_callable_prior.items():
            target_unit = param_units.get(name, "")
            resolved_prior = _resolve_linear_priors(
                {name: prior_dist},
                nonlinear_values,
                {name: target_unit},
                extra_values=explicit_linear_q,
                parameterization=component.parameterization,
            )
            raw = numpyro.sample(name, _explicit_scalar_dist(resolved_prior))
            explicit_linear_values[name] = raw
            explicit_linear_q[name] = Q(raw, target_unit) if target_unit else raw

        numpyro.factor(
            "ln_lik",
            component.log_prob(
                nonlinear_values,
                data,
                linear_priors=linear_priors,
                linear_values=explicit_linear_values,
                marginalized_names=requested_marginalized_names,
            ),
        )

    return model_fn


def _build_full_component_model(
    component: AbstractComponentModel,
    nonlinear_priors: dict[str, NonlinearPriorDist],
    data: AbstractData,
    linear_priors: dict[str, Any] | None,
) -> Callable[[], None]:
    """Build an explicit (non-marginalized) numpyro model.

    Both nonlinear and linear parameters are sampled, each linear parameter as
    its own site. The priors are independent per parameter, so a single joint
    site would carry a diagonal covariance and be the same distribution; one
    site each is that distribution written without the machinery, and it accepts
    every prior family ``_sample_explicit_linear_prior`` handles rather than
    only the untruncated single Gaussians an ``MultivariateNormal`` can express.
    """
    if linear_priors is None:
        msg = "Cannot build full numpyro model without linear_priors"
        raise ValueError(msg)

    param_units = component._linear_param_units(data)
    # Plain priors before callables, so a callable sees the values it declares
    # in ``requires``. A plain distribution reads nothing, so one pass is
    # enough; ``sorted`` is stable, so False (plain) comes first.
    ordered_linear = sorted(
        linear_priors, key=lambda n: _is_callable_prior(linear_priors[n])
    )

    def model_fn() -> None:
        values = _sample_nonlinear_params(nonlinear_priors)
        nonlinear_values = _apply_unit_conversions(values, nonlinear_priors, component)

        # Two views of the same draws: unit-stripped for the likelihood, and
        # ``Q``-wrapped for any callable prior that reads them (the callables
        # are written against unit-aware values -- see the
        # ``LinearPriorCallable`` contract).
        linear_values: dict[str, Any] = {}
        linear_q: dict[str, Any] = {}
        for name in ordered_linear:
            unit = param_units.get(name, "")
            raw = _sample_explicit_linear_prior(
                name,
                linear_priors[name],
                unit,
                nonlinear_values,
                extra_values=linear_q,
                parameterization=component.parameterization,
            )
            linear_values[name] = raw
            linear_q[name] = Q(raw, unit) if unit else raw

        # Evaluate explicit log-likelihood
        numpyro.factor(
            "ln_lik",
            component._log_prob_explicit(nonlinear_values, linear_values, data),
        )

    return model_fn
