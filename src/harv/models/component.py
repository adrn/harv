"""Abstract base for component models.

A *component model* generates predictions for a single data type (RV or
astrometry) and evaluates the log-likelihood -- either by analytically
marginalizing over the linear parameters or by evaluating at explicit values.
"""

__all__ = ("BLOCK_CORRELATION_WARNING", "AbstractComponentModel")

from abc import abstractmethod
from collections.abc import Callable
from typing import Any, NamedTuple, cast

import equinox as eqx
import jax
import numpy as np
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
from harv.models.extensions.companion import KeplerianCompanion
from harv.models.parameterizations.base import (
    AbstractParameterization,
    LinearPosterior,
    _require_amplitudes_marginalized,
    _require_linear_priors,
)
from harv.models.ties import TiedPrior
from harv.stats import MarginalizedLinear
from harv.stats.linear_op import to_linear_op
from harv.stats.marginalized import (
    DiagonalMarginalizedLinear,
    MarginalizedDist,
    ResolvedLinearPrior,
    _trunc_normal_var,
    build_marginalized,
)


class _MargComponents(NamedTuple):
    """Internal return type of ``_build_marginalized_linear``."""

    dist: MarginalizedDist
    obs: jax.Array
    marg_names: tuple[str, ...]
    explicit_names: tuple[str, ...]
    linear_params: dict[str, jax.Array]


def _is_delta(prior: Any) -> bool:
    """A ``Delta`` prior, bare or Quantity-wrapped: a fixed linear parameter."""
    if isinstance(prior, QuantityDistribution):
        prior = prior.distribution
    return isinstance(prior, dist.Delta)


class _MargBuildingBlocks(NamedTuple):
    """Building blocks of the marginalized likelihood (see ``build_marginalized``).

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


def _linear_posterior(
    marg_dist: MarginalizedDist,
    cond: Any,
    names: tuple[str, ...],
) -> LinearPosterior:
    """The :class:`LinearPosterior` of ``marg_dist``, whose conditional is ``cond``.

    ``cov``, ``prior_scale`` and ``prior_loc`` are filled for a single Gaussian
    reference prior: a bare Gaussian integral (diagonal or vendored), or a
    one-component truncated one, for which ``mean`` and ``cov`` are the untruncated
    Gaussian's and ``truncation`` holds the box. A mixture prior has no single
    Gaussian posterior.
    """
    if isinstance(marg_dist, DiagonalMarginalizedLinear):
        return LinearPosterior(
            names,
            cond.mean,
            cond.covariance_matrix,
            marg_dist.prior_scale,
            marg_dist.prior_loc,
        )
    if isinstance(marg_dist, MarginalizedLinear):
        return LinearPosterior(
            names,
            cond.mean,
            cond.covariance_matrix,
            jnp.sqrt(marg_dist.prior_distribution.variance),
            marg_dist.prior_distribution.mean,
        )
    prior = marg_dist.prior
    if prior.n_components == 1:
        return LinearPosterior(
            names,
            cond.mean_untruncated[0],
            cond.cov[0],
            prior.scale[0],
            prior.loc[0],
            prior,
        )
    return LinearPosterior(names, cond.mean, None, None)


# Largest posterior correlation between two corrected linear blocks before the
# samplers warn that the factorized prior correction is approximate (spec
# §`KeplerianCompanion`): measured errors stay below ~0.06 nats under it.
BLOCK_CORRELATION_WARNING = 0.5


class _Corrector(NamedTuple):
    """A prior-correction hook owner and the posterior as it sees it."""

    hook: Any  # AbstractParameterization | KeplerianCompanion
    posterior: LinearPosterior


def _block_index(corrector: _Corrector) -> np.ndarray | None:
    """Positions of ``corrector``'s corrected names, ``None`` when none is present."""
    names, _ = corrector.hook._required_marginalized()
    idx = [
        corrector.posterior.names.index(n)
        for n in names
        if n in corrector.posterior.names
    ]
    return np.array(idx) if idx else None


def _log_prior_correction(correctors: list[_Corrector]) -> jax.Array | None:
    """Sum of every block's correction, each from its own marginal (factorized).

    Exact when the blocks are uncorrelated in the posterior; otherwise an
    approximation, monitored by :func:`_max_block_correlation`.
    """
    total = None
    for c in correctors:
        corr = c.hook.linear_log_prior_correction(c.posterior)
        if corr is not None:
            total = corr if total is None else total + corr
    return total


def _corrected_draw(
    correctors: list[_Corrector],
    key: jax.Array,
    draw: jax.Array,
    *,
    use_mean: bool,
) -> jax.Array:
    """Correct a draw (or the mean) of the reference conditional, block by block.

    One block: the hook's own exact draw. Several: each block from its own corrected
    marginal, then the remaining linear parameters from the Gaussian reference
    conditional given every drawn block (Matheron's rule on ``draw``). With a
    truncated reference (one constrained parameter, e.g. ``parallax`` under
    ``scale_parallax``) that conditional is truncated too: the constrained
    parameter is drawn from its truncated conditional first.
    """
    if len(correctors) == 1:
        c = correctors[0]
        out = c.hook.sample_linear_posterior(
            c.posterior, jax.random.fold_in(key, 1), draw, use_mean=use_mean
        )
        return draw if out is None else out
    idx, values = [], []
    for i, c in enumerate(correctors):
        out = c.hook.sample_linear_posterior(
            c.posterior, jax.random.fold_in(key, 1 + i), draw, use_mean=use_mean
        )
        block = _block_index(c)
        if out is None or block is None:
            continue
        idx.append(block)
        values.append(out[block])
    if not idx:
        return draw
    ii = np.concatenate(idx)
    v = jnp.concatenate(values)
    post = correctors[0].posterior
    S = cast("jax.Array", post.cov)  # set: the hooks raise without one
    gain = jnp.linalg.solve(S[np.ix_(ii, ii)], S[ii]).T  # S[:, ii] S[ii, ii]^-1
    trunc = post.truncation
    if trunc is None or not trunc.constrained:
        return draw + gain @ (v - draw[ii])
    if len(trunc.constrained) > 1 or set(trunc.constrained) & set(ii.tolist()):
        msg = (
            "Several corrected linear blocks support one truncated marginalized "
            "parameter outside the blocks (e.g. parallax under scale_parallax)."
        )
        raise NotImplementedError(msg)
    # ``post.mean``/``cov`` are the untruncated Gaussian's; condition it on the
    # blocks, then the constrained parameter on its box, then the rest on that.
    c = trunc.constrained[0]
    mu = post.mean + gain @ (v - post.mean[ii])
    col = S[:, c] - gain @ S[ii, c]  # Cov(x, x_c | blocks)
    box = dist.TruncatedNormal(
        mu[c], jnp.sqrt(col[c]), low=trunc.low[c], high=trunc.high[c]
    )
    if use_mean:
        return mu + col / col[c] * (box.mean - mu[c])
    key_ref, key_c = jax.random.split(jax.random.fold_in(key, 0))
    eta = jax.random.normal(key_ref, post.mean.shape, dtype=post.mean.dtype)
    ref = post.mean + jnp.linalg.cholesky(S) @ eta
    g = ref + gain @ (v - ref[ii])
    x_c = jnp.clip(box.sample(key_c), trunc.low[c], trunc.high[c])
    return g + col / col[c] * (x_c - g[c])


def _max_block_correlation(correctors: list[_Corrector]) -> jax.Array:
    """Largest absolute posterior correlation between two different corrected blocks.

    ``0`` for fewer than two blocks. The factorized correction is exact at ``0``.
    With a truncated reference (one constrained parameter) this is the truncated
    posterior's correlation: a narrow box can correlate blocks that the untruncated
    Gaussian does not.
    """
    blocks = [b for b in map(_block_index, correctors) if b is not None]
    if len(blocks) < 2:
        return jnp.zeros(())
    post = correctors[0].posterior
    cov = cast("jax.Array", post.cov)
    trunc = post.truncation
    if trunc is not None and len(trunc.constrained) == 1:
        # Truncating x_c changes only its variance, and every other parameter is
        # linear in x_c plus independent noise. (The hooks reject several.)
        c = trunc.constrained[0]
        sd_c = jnp.sqrt(cov[c, c])
        var = _trunc_normal_var(
            (trunc.low[c] - post.mean[c]) / sd_c, (trunc.high[c] - post.mean[c]) / sd_c
        )
        slope = cov[:, c] / sd_c
        cov = cov - (1 - var) * jnp.outer(slope, slope)
    sd = jnp.sqrt(jnp.diag(cov))
    corr = cov / sd[:, None] / sd[None, :]
    return jnp.max(
        jnp.stack(
            [
                jnp.max(jnp.abs(corr[np.ix_(a, b)]))
                for i, a in enumerate(blocks)
                for b in blocks[i + 1 :]
            ]
        )
    )


def _reject_tied_priors(linear_priors: dict[str, Any] | None) -> None:
    """Ties fold a column into another's on the joint path; a component has none."""
    tied_names = [
        name for name, p in (linear_priors or {}).items() if isinstance(p, TiedPrior)
    ]
    if tied_names:
        msg = f"{tied_names} have tied() priors, which need a JointModel."
        raise NotImplementedError(msg)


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
        names: set[str] = set()
        parameterization = getattr(self, "parameterization", None)
        if parameterization is not None and hasattr(parameterization, "params"):
            names.update(p.name for p in parameterization.params() if not p.linear)
        # A KeplerianCompanion's orbit parameters are unit-wrapped like the model's
        # own (spec §`KeplerianCompanion`).
        for ext in getattr(self, "extensions", ()):
            names.update(getattr(ext, "nonlinear_names", frozenset)())
        return frozenset(names)

    def _base_nonlinear_units(self) -> dict[str, str]:
        """Units (or dimension names) of :meth:`_base_nonlinear_names`."""
        names = self._base_nonlinear_names()
        return {p.name: p.unit for p in self._param_infos() if p.name in names}

    def _hook_owners(self) -> tuple[Any, ...]:
        """What has the prior-correction hooks: the parameterization and companions."""
        companions = (e for e in self.extensions if isinstance(e, KeplerianCompanion))
        return (self.parameterization, *companions)

    def _correction_hooks(self) -> tuple[Any, ...]:
        """The hook owners that apply a linear prior correction."""
        return tuple(
            h for h in self._hook_owners() if h.applies_linear_prior_correction
        )

    def _require_amplitudes_marginalized(
        self, marginalized_names: tuple[str, ...], delta_fixed: tuple[str, ...] = ()
    ) -> None:
        """Raise unless every prior correction (model and companions) can apply."""
        for hook in self._hook_owners():
            _require_amplitudes_marginalized(hook, marginalized_names, delta_fixed)

    def _require_linear_priors(self, linear_priors: dict | None) -> None:
        """Raise if any exact prior (model or companion) would go without priors."""
        for hook in self._hook_owners():
            _require_linear_priors(hook, linear_priors)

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
        Gaussian mixtures, and callables returning any of those. ``Delta``
        priors are included too: marginalization fixes them at their value
        (``_handle_delta_priors``), so they need no value passed.

        Excluded, and so sampled explicitly: non-Gaussian priors, and any
        parameter *read* by another prior's callable (``requires``; see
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
        return cov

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
            if not _is_delta(prior_dist):
                continue
            if isinstance(prior_dist, QuantityDistribution):
                unit = unit_dict.get(name, obs_unit)

                delta_fixed[name] = jnp.array(
                    ustrip(
                        unit,
                        Q(
                            cast("dist.Delta", prior_dist.distribution).v,
                            cast("str", prior_dist.unit),
                        ),
                    )
                )
            else:
                delta_fixed[name] = jnp.array(cast("dist.Delta", prior_dist).v)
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
        """Extract the building blocks needed to construct the marginalized likelihood.

        This method performs all classification, prior resolution, and
        design-matrix slicing, but stops short of constructing the marginalized
        likelihood (see ``build_marginalized``) and ``_MargComponents``.  It is used by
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

        # The set actually marginalized, after explicit values and Delta priors
        # took their names out: the only check every marginalized path shares.
        self._require_amplitudes_marginalized(
            marg_names,
            # Fixed by a Delta prior, whether _handle_delta_priors fixed it or a
            # value for it was given (e.g. a posterior row from a fixed run).
            tuple(n for n in linear_params if _is_delta((linear_priors or {}).get(n))),
        )
        if len(marg_names) == 0:
            msg = (
                "No marginalized parameters remain after classification -- "
                "cannot build the marginalized likelihood"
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
        """Assemble the marginalized likelihood (see ``build_marginalized``).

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
        blocks = self._build_marg_blocks(
            nonlinear_values, marginalized_names, explicit_linear, data, linear_priors
        )

        # Build data distribution from covariance
        if blocks.cov.ndim == 1:
            data_dist = dist.Normal(0.0, jnp.sqrt(blocks.cov))
        else:
            data_dist = dist.MultivariateNormal(
                loc=jnp.zeros(blocks.cov.shape[0]), covariance_matrix=blocks.cov
            )

        # Diagonal noise gets DiagonalMarginalizedLinear, a GP covariance the
        # vendored MarginalizedLinear; a truncated or mixture prior wraps either
        # in GeneralizedMarginalizedLinear. All expose the same two methods.
        marg_dist = build_marginalized(blocks.X, blocks.prior, data_dist)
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
           params are marginalized. Without ``linear_priors`` the names are
           ignored (explicit evaluation), except that a parameterization with a
           linear prior correction raises ``ValueError``.
        3. **Explicit evaluation**: pass ``linear_values`` without
           ``marginalized_names`` (and ``linear_priors=None``) to evaluate
           the Gaussian log-likelihood at fixed linear parameter values.

        Parameters
        ----------
        nonlinear_values
            Parameter values.  In auto mode this may contain explicit
            linear parameter values alongside the nonlinear ones.
        data
            Runtime observation data (RVData / AlongScanAstrometryData / SystemData).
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
            # Also checked on the set actually built (_build_marg_blocks); this
            # earlier check names the common cause, a non-Gaussian prior on a
            # corrected parameter, before its sampled value reaches the model.
            self._require_amplitudes_marginalized(marginalized_names)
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
                self._require_amplitudes_marginalized(())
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

        # Explicit evaluation: the bare likelihood at the given linear values, no
        # linear prior of any kind; marginalized_names=() is the same call as
        # None. Linear values may come in the values dict, as in auto mode (and as
        # JointModel routes them). Marginalized names without priors are ignored
        # here, as always, except for a parameterization whose exact prior is a
        # correction to the marginalization: it would silently go without it.
        if linear_priors is not None:
            self._require_amplitudes_marginalized(())
        elif marginalized_names:
            self._require_linear_priors(linear_priors)
        if linear_values is None:
            nonlinear_values, linear_values = self._extract_explicit_linear_values(
                nonlinear_values, ()
            )
        return self._log_prob_explicit(nonlinear_values, linear_values, data)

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
        base_lp: jax.Array = c.dist.log_prob(c.obs)

        # Optional prior corrections from the parameterization and extensions, for
        # linear parameters whose physical prior is not the Gaussian reference used
        # to marginalize: ThieleInnesGaiaAstrometry's or ThieleInnesRV's exact
        # prior, also for a KeplerianCompanion. Several blocks are factorized.
        hooks = self._correction_hooks()
        if hooks:
            posterior = _linear_posterior(
                c.dist, c.dist.conditional(c.obs), c.marg_names
            )
            correction = _log_prior_correction(
                [_Corrector(h, posterior) for h in hooks]
            )
            if correction is not None:
                return base_lp + correction
        return base_lp

    def corrected_block_correlation(
        self,
        nonlinear_values: dict[str, Any],
        data: AbstractData,
        *,
        linear_priors: dict[str, Any],
        marginalized_names: tuple[str, ...] | None = None,
    ) -> jax.Array:
        """Largest posterior correlation between two corrected linear blocks.

        With more than one block of exactly-corrected amplitudes (e.g. the model's
        Thiele-Innes constants and those of a
        :class:`~harv.models.extensions.KeplerianCompanion`), the prior correction
        is factorized: each block's from its own marginal posterior. That is exact
        when the blocks are uncorrelated and approximate otherwise. This is the
        largest absolute correlation between two different blocks in the conditional
        posterior at ``nonlinear_values`` (``0`` with fewer than two blocks). The
        samplers warn above ``BLOCK_CORRELATION_WARNING`` (spec
        §`KeplerianCompanion`).

        Takes the same values dict as :meth:`log_prob` in auto mode (explicit linear
        values included); ``jit``/``vmap`` safe.
        """
        hooks = self._correction_hooks()
        if len(hooks) < 2:
            return jnp.zeros(())
        if marginalized_names is None:
            marginalized_names = self._auto_marginalized_names(linear_priors)
        nonlinear_values, explicit = self._extract_explicit_linear_values(
            nonlinear_values, marginalized_names
        )
        c = self._build_marginalized_linear(
            nonlinear_values, marginalized_names, explicit, data, linear_priors
        )
        posterior = _linear_posterior(c.dist, c.dist.conditional(c.obs), c.marg_names)
        return _max_block_correlation([_Corrector(h, posterior) for h in hooks])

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
        """Explicit Gaussian log-likelihood (no marginalization)."""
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

        if cov.ndim == 1:
            data_dist = dist.Normal(0.0, jnp.sqrt(cov))
        else:
            data_dist = dist.MultivariateNormal(
                loc=jnp.zeros(cov.shape[0]), covariance_matrix=cov
            )
        op = to_linear_op(data_dist)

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

        if marginalized_names is not None:
            self._require_amplitudes_marginalized(marginalized_names)
        if marginalized_names is not None and len(marginalized_names) == 0:
            return explicit_linear or {}

        marg_names = marginalized_names or self._all_linear_names()
        c = self._build_marginalized_linear(
            nonlinear_values, marg_names, explicit_linear or {}, data, linear_priors
        )
        cond = c.dist.conditional(c.obs)
        sample = cond.mean if use_mean else cond.sample(key)
        hooks = self._correction_hooks()
        if hooks:
            posterior = _linear_posterior(c.dist, cond, c.marg_names)
            sample = _corrected_draw(
                [_Corrector(h, posterior) for h in hooks],
                key,
                sample,
                use_mean=use_mean,
            )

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
            Runtime observation data (RVData / AlongScanAstrometryData).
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
        if not marginalized:  # marginalized: log_prob checks the names
            self._require_amplitudes_marginalized(())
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
    with a deterministic site per name, so posteriors are keyed by name. A ``Delta``
    fixes its parameter, so it is a deterministic site too: as a sample site it would
    be a coordinate with zero density everywhere but one point.
    """
    values: dict[str, Any] = {}
    for names, d in _nonlinear_groups(nonlinear_priors).items():
        if len(names) == 1:
            values[names[0]] = (
                numpyro.deterministic(names[0], jnp.asarray(d.v))
                if _is_delta(d)
                else numpyro.sample(names[0], d)
            )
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
    component._require_linear_priors(linear_priors)
    lp_dict = linear_priors or {}
    requested_marginalized_names = (
        component._auto_marginalized_names(linear_priors)
        if marginalized_names is None
        else marginalized_names
    )
    # At build time, not only when the model is traced (log_prob checks again on
    # the set actually built).
    component._require_amplitudes_marginalized(
        requested_marginalized_names,
        tuple(n for n, d in lp_dict.items() if _is_delta(d)),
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
