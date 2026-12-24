"""Numpyro MCMC sampler for harv.

Provides the :class:`NumpyroSampler` class for warm-started MCMC using the
new component model API. The component models' ``numpyro_model()`` method
builds the numpyro model closure directly.
"""

import warnings
from collections.abc import Callable, Collection
from typing import Any, cast, final

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.flatten_util import ravel_pytree
from jax.scipy.optimize import minimize
from numpyro import infer as _numpyro_infer
from numpyro.distributions import biject_to, constraints
from numpyro.handlers import seed, trace
from numpyro.infer.util import constrain_fn, log_density, potential_energy
from unxt import AbstractQuantity, Q
from unxt.quantity import ustrip

from harv.data.containers import InputData
from harv.distributions import QuantityDistribution
from harv.models._helpers import (
    _DRAW_CHUNK,
    _LIKELIHOOD_CHUNK,
    NonlinearPriorDist,
    _evaluate_nonlinear_log_prior,
    _explicit_scalar_dist,
    _is_callable_prior,
    _joint_site_name,
    _nonlinear_groups,
    _nonlinear_unit,
    _split_group,
    _stack_group,
    _unwrap_dist,
    _vmap_corrected,
    _without_validation,
)
from harv.models.component import (
    AbstractComponentModel,
    _apply_unit_conversions,
    _is_delta,
    _resolve_linear_priors,
    _sample_nonlinear_params,
)
from harv.models.joint import JointModel
from harv.models.priors import HarvPrior
from harv.samplers._prior_resolution import explicit_linear_names
from harv.samplers.base import AbstractSampler, _validate_data
from harv.samplers.rejection import (
    _CALLER_FRAME_SKIP,
    _PreparedSamplerModel,
    _prepare_sampler_model,
    _unit_priors,
    _warn_block_correlation,
    _wrap_unit_values,
)
from harv.samplers.samples import Samples, _find_namespaced_keys
from harv.stats.numpyro_ext import _PeriodicConstraint

__all__ = ("NumpyroSampler",)


def _latent_sites(numpyro_model: Callable[[], None]) -> dict[str, dict[str, Any]]:
    """*numpyro_model*'s unobserved sample sites, from one concrete seeded trace.

    These are the coordinates numpyro samples or optimizes over (the ``ln_lik``
    factor is an observed site). Their names, shapes and supports do not depend
    on the seed. A concrete trace, not ``jax.eval_shape``: a user's
    ``extra_model`` may read concrete values, as it may under numpyro's own
    initialization.
    """
    sites = trace(seed(numpyro_model, jr.key(0))).get_trace()
    return {
        name: site
        for name, site in sites.items()
        if site["type"] == "sample" and not site["is_observed"]
    }


def _latent_shapes(sites: dict[str, dict[str, Any]]) -> dict[str, tuple[int, ...]]:
    """Unconstrained shape of each of the latent *sites* (see ``_latent_sites``)."""
    return {
        name: biject_to(site["fn"].support).inverse_shape(site["fn"].shape())
        for name, site in sites.items()
    }


def _periodic_sites(sites: dict[str, dict[str, Any]]) -> list[str]:
    """Names of the latent *sites* whose support is a ``PeriodicUniform`` interval.

    A ``PeriodicUniform(...).to_event(n)`` site counts too: its support wraps the
    interval in ``independent``.
    """
    names = []
    for name, site in sites.items():
        support = site["fn"].support
        while isinstance(support, constraints.independent):
            support = support.base_constraint
        if isinstance(support, _PeriodicConstraint):
            names.append(name)
    return names


def _site_inits(
    latent: Collection[str],
    init_params: dict[str, Any],
    extra_init_params: dict[str, Any] | None,
) -> dict[str, Any]:
    """Keep only the init values of the *latent* sample sites (``_latent_sites``).

    numpyro keeps every init key as a coordinate. A key the model has no sample
    site for (a linear parameter that is marginalized, or that ``extra_model``
    fixes) would be a flat dimension NUTS never U-turns on, so every tree would
    run to max depth. The keys harv built are dropped; a key the user passed in
    *extra_init_params* raises instead of being discarded.
    """
    unknown = sorted(set(extra_init_params or {}) - set(latent))
    if unknown:
        msg = (
            f"extra_init_params has values for {unknown}, which are not sample "
            f"sites of the model. Its sample sites are {sorted(latent)}."
        )
        raise ValueError(msg)
    return {k: v for k, v in init_params.items() if k in latent}


def _build_all_priors(
    prior: HarvPrior,
    nonlinear_extension_priors: dict[str, Any],
) -> dict[str, NonlinearPriorDist]:
    """Merge base nonlinear_priors and extension nonlinear priors.

    Extension nonlinear priors are already normalized to model-key convention.
    """
    all_priors: dict[str, NonlinearPriorDist] = dict(prior.nonlinear_priors)
    all_priors.update(nonlinear_extension_priors)
    return all_priors


def _require_latent_sites(
    all_priors: dict[str, NonlinearPriorDist],
    effective_linear_prior: dict[str, Any] | None,
    effective_marginalized_names: tuple[str, ...] | None,
    *,
    also: str = "",
) -> None:
    """Raise if the marginalized model would have no sample site for MCMC to move.

    This is the null model with every linear parameter marginalized and no jitter, or
    any model whose nonlinear parameters are all fixed by ``Delta`` priors: its
    likelihood is one number, which ``RejectionSampler`` evaluates exactly.
    ``also`` appends a caller-specific remedy to the message.
    """
    if not all(map(_is_delta, all_priors.values())) or explicit_linear_names(
        effective_linear_prior or {}, effective_marginalized_names
    ):
        return
    msg = (
        "This model has no parameters to sample: every linear parameter is "
        "analytically marginalized and there are no free nonlinear ones (e.g. the "
        "null model without jitter). Use RejectionSampler instead, whose ln_Z_int is "
        "then exact and whose linear draws come from the exact conditional "
        f"posterior{also}."
    )
    raise ValueError(msg)


def _warn_mixed_sign_inits(samples: Samples, indices: list[int]) -> None:
    """Warn when the chain init points straddle an amplitude-sign twin.

    Under a sign-free amplitude prior every orbit has an exact twin with the
    amplitude negated and the orbit turned by half a turn (``arg_peri + pi``
    flips ``K`` and ``a``; ``lon_asc_node + pi`` flips ``a`` alone). Chains
    started on both sides can sit in modes NUTS rarely crosses. The inits are
    left as given; ``init_samples=samples.wrap_angles()`` is the caller's call.
    """
    for name in (
        amplitude + suffix
        for suffix in ("", *(f"_{n}" for n in samples.companion_names))
        for amplitude in ("rv_semiamp", "semi_major_axis")
    ):
        keys = _find_namespaced_keys(samples.linear, name)
        if not keys:
            continue
        amp = samples.linear[keys[0]]
        chosen = np.asarray(ustrip(str(amp.unit), amp))[indices]
        if (chosen > 0).any() and (chosen < 0).any():
            warnings.warn(
                f"The MCMC chains start with both signs of {keys[0]!r}, i.e. in "
                "mirror modes of the orbit that NUTS may not cross, which shows "
                "up as poor r_hat and ESS on the angles. Pass "
                "init_samples=samples.wrap_angles() to start every chain with "
                "non-negative amplitudes.",
                UserWarning,
                skip_file_prefixes=_CALLER_FRAME_SKIP,
            )
            return


def _unconstrain_init_params(
    init_params: dict[str, Any],
    prior: HarvPrior,
    effective_linear_prior: dict[str, Any] | None = None,
    nonlinear_extension_priors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Transform init_params from constrained to unconstrained space.

    Numpyro's HMC/NUTS operates in unconstrained space and applies
    ``biject_to(constraint)`` as the forward transform. The init values
    we build from the rejection-sampler posterior are in *constrained*
    (natural) space, so we must apply the inverse transform before
    passing them to the MCMC kernel.
    """
    site_supports: dict[str, Any] = {}
    for names, d in _nonlinear_groups(prior.nonlinear_priors).items():
        site_supports[_joint_site_name(names)] = d.support
    if isinstance(effective_linear_prior, dict):
        for name, d in effective_linear_prior.items():
            if isinstance(d, dist.Distribution | QuantityDistribution):
                site_supports[name] = _unwrap_dist(d).support
            elif _is_callable_prior(d):
                # A callable sampled explicitly still needs a bijector, and its
                # support is the one it declares statically (it cannot be read
                # off the return value, which only exists at trace time).
                # Without this the init value would be read as if it were
                # already unconstrained, so a `support="positive"` site
                # starting at K = 28 would begin at exp(28).
                site_supports[name] = {
                    "positive": constraints.greater_than(0.0),
                    "negative": constraints.less_than(0.0),
                }.get(getattr(d, "support", "real"), constraints.real)
    if nonlinear_extension_priors:
        for model_key, d in nonlinear_extension_priors.items():
            site_supports[model_key] = _unwrap_dist(d).support

    return {
        name: val
        if (support := site_supports.get(name)) is None
        else _unconstrain_site(name, jnp.asarray(val), support)
        for name, val in init_params.items()
    }


def _unconstrain_site(name: str, x: jax.Array, support: Any) -> jax.Array:
    """Unconstrain one warm-start site, clamping finite rim points per chain.

    A finite point on the support's edge (e.g. a MAP on the UnitDisk rim)
    unconstrains to +-inf or NaN and is pulled to a finite value. A non-finite
    init is left alone so it still fails loudly (numpyro's init check in ``run``,
    the starting-loss check in ``optimize``), and a finite init outside the
    support raises rather than being moved silently.
    """
    u = biject_to(support).inv(x)
    # Per chain (per event): reduce over the support's event dims only.
    event_axes = tuple(range(x.ndim - support.event_dim, x.ndim))
    finite = jnp.all(jnp.isfinite(x), axis=event_axes)
    outside = np.asarray(finite & ~support(x))
    if outside.any():
        msg = (
            f"Warm start for {name!r} is outside its prior support in "
            f"{int(outside.sum())} of {outside.size} chain(s): "
            f"{np.asarray(x)[outside]!r}. Wrap angles or pick in-support "
            "init samples."
        )
        raise ValueError(msg)
    clamped = jnp.nan_to_num(u, nan=0.0, posinf=30.0, neginf=-30.0)
    keep = jnp.reshape(finite, finite.shape + (1,) * (u.ndim - finite.ndim))
    return jnp.where(keep, clamped, u)


def _ravel_inits(
    init: dict[str, Any],
    shapes: dict[str, tuple[int, ...]],
    n: int,
) -> tuple[jax.Array, jax.Array, Callable[[jax.Array], dict[str, jax.Array]]]:
    """Stack *n* unconstrained starting points into one ``(n, d)`` float array.

    *init* holds unconstrained values with a leading axis of length *n*, or
    scalars when ``n == 1``, in any float dtype. Returns the points, a ``(d,)``
    mask of the columns of sites in *shapes* that *init* lacks (NaN until
    :func:`_draw_missing` fills them), and ``unravel``, which maps one row back
    to the unconstrained site dict; ``constrain_fn(model, (), {}, unravel(u))``
    gives the constrained values.
    """
    # The default float dtype, which the loss returns: a float32 warm start
    # would otherwise break the BFGS while_loop's carry types.
    dtype = jnp.result_type(float)
    stacked = {
        name: jnp.reshape(init[name], (n, *shape)).astype(dtype)
        if name in init
        else jnp.full((n, *shape), jnp.nan, dtype)
        for name, shape in shapes.items()
    }
    missing, _ = ravel_pytree(
        {k: jnp.full(s, k not in init) for k, s in shapes.items()}
    )
    _, unravel = ravel_pytree({k: jnp.zeros(s, dtype) for k, s in shapes.items()})
    return jax.vmap(lambda d: ravel_pytree(d)[0])(stacked), missing, unravel


def _draw_missing(
    loss: Callable[[jax.Array], jax.Array],
    u0: jax.Array,
    missing: jax.Array,
    key: jax.Array,
    tries: int = 100,
) -> tuple[jax.Array, np.ndarray]:
    """Fill the *missing* columns of *u0* from Uniform(-2, 2) until the loss is finite.

    The draw is numpyro's ``init_to_uniform``. As its ``find_valid_initial_params``
    does, a row whose loss is not finite redraws its missing columns, up to
    *tries* times; a row with nothing missing is evaluated once. Returns the
    points and a mask of the rows whose loss is still not finite.
    """
    batch_loss = jax.jit(jax.vmap(loss))
    bad = np.ones(len(u0), dtype=bool)
    for i in range(tries if bool(missing.any()) else 1):
        draw = jr.uniform(jr.fold_in(key, i), u0.shape, u0.dtype, -2.0, 2.0)
        u0 = jnp.where(bad[:, None] & missing, draw, u0)
        bad = ~np.isfinite(np.asarray(batch_loss(u0)))
        if not bad.any():
            break
    return u0, bad


def _invalid_start_error(
    bad: np.ndarray, u0: jax.Array, lacking: list[str]
) -> ValueError:
    """Name the *bad* rows of *u0* and say whether the warm start or the draws failed.

    *lacking* names the sites the samples lack, which :func:`_draw_missing` drew.
    """
    nonfinite = bad & ~np.isfinite(np.asarray(u0)).all(axis=1)
    rest = np.flatnonzero(bad & ~nonfinite).tolist()
    parts = []
    if nonfinite.any():
        rows = np.flatnonzero(nonfinite).tolist()
        parts.append(f"sample(s) {rows}, whose values include NaN or inf")
    if rest and lacking:
        parts.append(
            f"sample(s) {rest}, for each of 100 draws of the sites the samples lack "
            f"({', '.join(lacking)}); add those sites to the samples"
        )
    elif rest:
        parts.append(f"sample(s) {rest}, where a prior or the likelihood is undefined")
    msg = "The log density is not finite at the warm start of " + "; and ".join(parts)
    return ValueError(msg + ".")


def _bfgs_restarts(
    loss: Callable[[jax.Array], jax.Array],
    u0: jax.Array,
    max_passes: int,
    tol: float,
) -> tuple[jax.Array, jax.Array]:
    """Restart BFGS from its last point until the loss changes by less than *tol*.

    jax's BFGS often stops early when its line search fails, and a restart
    recovers further progress. After a failed line search it can also return a
    point whose loss is not the one it reports (e.g. a jitter that overflows), so
    each pass is scored by evaluating *loss* at its point. If a pass is no better
    than the best point, that point first takes a short downhill step, because
    restarting from the same place would fail the same way. Returns the lowest-loss
    point seen, *u0* included, so never one worse than the start, and the last loss
    change, so the run converged if ``last_change < tol``. The first pass is
    compared against ``inf``, so ``max_passes=1`` never converges.
    """

    def keep_going(carry: tuple[Any, ...]) -> jax.Array:
        i, *_, last_change = carry
        return (i < max_passes) & ~(last_change < tol)

    def downhill(u: jax.Array) -> tuple[jax.Array, jax.Array]:
        """The best of 20 halving gradient steps, the longest at most 1."""
        g = jax.grad(loss)(u)
        g = g / jnp.maximum(jnp.linalg.norm(g), 1.0)
        steps = u - 0.5 ** jnp.arange(20)[:, None] * g
        losses = jax.lax.map(loss, steps)
        i = jnp.argmin(jnp.where(jnp.isnan(losses), jnp.inf, losses))
        return steps[i], losses[i]

    def one_pass(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        i, prev_loss, best_u, best_loss, _ = carry
        x = minimize(loss, best_u, method="BFGS").x
        fun = loss(x)
        improved = fun < best_loss
        step_u, step_loss = downhill(best_u)
        new_u = jnp.where(improved, x, step_u)
        new_loss = jnp.where(improved, fun, step_loss)
        better = new_loss < best_loss
        return (
            i + 1,
            fun,
            jnp.where(better, new_u, best_u),
            jnp.where(better, new_loss, best_loss),
            jnp.abs(prev_loss - fun),
        )

    inf = jnp.asarray(jnp.inf, u0.dtype)
    carry = (0, inf, u0, loss(u0), inf)
    _, _, best_u, _, last_change = jax.lax.while_loop(keep_going, one_pass, carry)
    return best_u, last_change


def _kernel_kwargs(
    kernel: type,
    periodic: list[str],
    kernel_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    """The user's kernel kwargs, plus a dense mass block per *periodic* site.

    A well-constrained periodic site is a narrow streak along the radius of its
    2-D unconstrained space, diagonal off the axes, which a diagonal mass matrix
    cannot adapt to. HMC/NUTS get one dense block per such site (all other sites
    stay diagonal), unless the user set ``dense_mass`` or an
    ``inverse_mass_matrix``, whose layout the blocks would contradict.
    """
    kwargs = dict(kernel_kwargs or {})
    if (
        isinstance(kernel, type)
        and issubclass(kernel, _numpyro_infer.HMC)
        and not {"dense_mass", "inverse_mass_matrix"} & set(kwargs)
        and periodic
    ):
        kwargs["dense_mass"] = [(name,) for name in periodic]
    return kwargs


def _build_extra_numpyro_model(
    model: AbstractComponentModel | JointModel,
    all_priors: dict[str, NonlinearPriorDist],
    extra_model_fn: Callable[[dict[str, Any]], dict[str, Any]],
    marginalized: bool,
    marginalized_names: tuple[str, ...] | None,
    data: Any,  # polymorphic over model; not statically narrowable
    effective_linear_prior: dict[str, Any] | None,
) -> Callable[[], None]:
    """Build a numpyro model with an ``extra_model`` reparameterization.

    Allows users to replace specific linear parameters (e.g. ``rv_semiamp``)
    with deterministic functions of additional physically-motivated parameters
    (e.g. stellar masses and inclination).
    """
    if isinstance(model, JointModel):
        msg = "extra_model is not yet supported with JointModel"
        raise NotImplementedError(msg)

    component = model
    all_linear_names = component._all_linear_names()
    linear_priors = effective_linear_prior or {}
    param_units = component._linear_param_units(data)

    def model_fn() -> None:
        values = _sample_nonlinear_params(all_priors)
        nonlinear_values = _apply_unit_conversions(values, all_priors, component)

        fixed_linear: dict[str, Any] = extra_model_fn(values)

        unknown = set(fixed_linear.keys()) - set(all_linear_names)
        if unknown:
            msg = (
                f"extra_model returned unknown linear parameter name(s): {unknown}. "
                f"Valid names: {all_linear_names}"
            )
            raise ValueError(msg)

        for name, val in fixed_linear.items():
            numpyro.deterministic(name, val)

        free_names = tuple(n for n in all_linear_names if n not in fixed_linear)
        if marginalized:
            requested_marginalized_names = (
                free_names
                if marginalized_names is None
                else tuple(name for name in marginalized_names if name in free_names)
            )
        else:
            requested_marginalized_names = ()
        # Corrected amplitudes neither marginalized nor all set by extra_model would
        # get no prior at all here when there is no linear-prior dict (the bare
        # likelihood); log_prob refuses the rest once priors are given.
        component._require_amplitudes_marginalized(
            requested_marginalized_names,
            delta_fixed=(
                *fixed_linear,
                *(n for n, d in linear_priors.items() if _is_delta(d)),
            ),
        )

        explicit_names = tuple(
            name for name in free_names if name not in set(requested_marginalized_names)
        )
        explicit_direct_prior = {
            name: linear_priors[name]
            for name in explicit_names
            if name in linear_priors
            and (
                not callable(linear_priors[name])
                or isinstance(
                    linear_priors[name],
                    (dist.Distribution, QuantityDistribution),
                )
            )
        }
        explicit_callable_prior = {
            name: linear_priors[name]
            for name in explicit_names
            if name in linear_priors
            and callable(linear_priors[name])
            and not isinstance(
                linear_priors[name],
                (dist.Distribution, QuantityDistribution),
            )
        }

        explicit_linear_values = dict(fixed_linear)
        explicit_linear_q = {
            name: Q(value, param_units.get(name, ""))
            if param_units.get(name, "")
            else value
            for name, value in fixed_linear.items()
        }

        for name, prior_dist in explicit_direct_prior.items():
            raw = numpyro.sample(name, _unwrap_dist(prior_dist))
            target_unit = param_units.get(name, "")
            if isinstance(prior_dist, QuantityDistribution) and target_unit:
                raw = ustrip(target_unit, Q(raw, str(prior_dist.unit)))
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

        if marginalized and requested_marginalized_names:
            numpyro.factor(
                "ln_lik",
                component.log_prob(
                    nonlinear_values,
                    data,
                    linear_priors=effective_linear_prior,
                    linear_values=explicit_linear_values,
                    marginalized_names=requested_marginalized_names,
                ),
            )
        else:
            numpyro.factor(
                "ln_lik",
                component.log_prob(
                    nonlinear_values,
                    data,
                    linear_priors=effective_linear_prior,
                    linear_values=explicit_linear_values,
                    marginalized_names=(),
                ),
            )

    return _without_validation(model_fn)


@final
class NumpyroSampler(AbstractSampler):
    """MCMC sampler for Keplerian orbital parameters using numpyro.

    Builds a numpyro model from a component model (or joint model) and runs warm-started
    MCMC from rejection-sampler output, returning a
    :class:`~harv.samplers.samples.Samples` container. Data is passed to :meth:`run`
    rather than at construction, so the same configured sampler can be applied to
    multiple datasets.

    Parameters
    ----------
    prior
        Prior distributions for nonlinear (and optionally linear) parameters.
    model
        The component model or :class:`~harv.models.joint.JointModel` template.
    marginalized_names
        Optional subset of linear parameters to analytically marginalize.
    verbose
        Emit harv's advisory warnings (a non-Gaussian linear prior that cannot be
        marginalized; BFGS non-convergence in :meth:`optimize` and
        :meth:`inverse_mass_matrix`). Default ``False``.

    Examples
    --------
    >>> from unxt import Q
    >>> from harv.models import StandardRV
    >>> from harv.samplers import NumpyroSampler
    >>> prior = StandardRV().default_prior(
    ...     period_min=Q(2.0, "day"),
    ...     period_max=Q(1000.0, "day"),
    ...     sigma_K0=Q(30.0, "km/s"),
    ...     sigma_v0=Q(50.0, "km/s"),
    ... )
    >>> mcmc = NumpyroSampler(prior)  # doctest: +SKIP
    >>> mcmc_samples = mcmc.run(
    ...     data, init_samples=rej_samples, num_warmup=500, num_samples=1000
    ... )  # doctest: +SKIP
    """

    def run(  # noqa: C901
        self,
        data: InputData,
        *,
        key: jax.Array,
        init_samples: "Samples | None" = None,
        marginalized: bool = True,
        extra_model: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        extra_init_params: dict[str, Any] | None = None,
        kernel: type | None = None,
        num_chains: int = 4,
        num_warmup: int = 500,
        num_samples: int = 1000,
        chain_method: str = "parallel",
        progress_bar: bool = True,
        kernel_kwargs: dict[str, Any] | None = None,
        mcmc_kwargs: dict[str, Any] | None = None,
        return_logprobs: bool = False,
    ) -> "Samples":
        """Run MCMC warm-started from rejection-sampler output.

        Parameters
        ----------
        data
            Observed data (:class:`~harv.data.RVData`,
            :class:`~harv.data.AlongScanAstrometryData`, or
            :class:`~harv.data.SystemData` for joint models).
        init_samples
            Posterior samples produced by rejection sampling, used to set the
            initial positions for each MCMC chain. A ``UserWarning`` is raised
            when the chains would start with both signs of ``rv_semiamp`` (or
            ``semi_major_axis``), i.e. in mirror modes; pass
            ``init_samples.wrap_angles()`` to start them in one.
        key
            PRNG key, e.g. ``jax.random.key(0)``.  Required: harv never draws
            entropy of its own, so a run is reproducible from its key alone.
        marginalized
            If ``True`` (default), linear parameters are analytically
            marginalized in the likelihood and conditionally sampled
            afterward. If ``False``, all parameters are sampled jointly.
        extra_model
            A function ``(pars: dict) -> dict`` that replaces specific linear
            parameters with deterministic functions of new physical parameters.
        extra_init_params
            Initial values for parameters introduced by ``extra_model``.
        kernel
            A numpyro MCMC kernel class. Defaults to ``numpyro.infer.NUTS``.
        num_chains
            Number of independent MCMC chains. Default: 4.
        num_warmup
            Number of warmup (burn-in) steps per chain. Default: 500.
        num_samples
            Number of posterior samples per chain. Default: 1000.
        chain_method
            How to run chains: ``"parallel"``, ``"sequential"``, or
            ``"vectorized"``. Default: ``"parallel"``.
        progress_bar
            Show numpyro's progress bar. Default: ``True``.
        kernel_kwargs
            Extra keyword arguments for the kernel constructor, called as
            ``kernel(numpyro_model, **kernel_kwargs)``, e.g.
            ``{"target_accept_prob": 0.9}``.
        mcmc_kwargs
            Extra keyword arguments for :class:`numpyro.infer.MCMC`, e.g.
            ``{"thinning": 2}``. A key that duplicates an argument of this
            method (``num_chains``, ``progress_bar``, ...) raises ``TypeError``.
        return_logprobs
            If ``True``, store per-sample log-probabilities on the returned
            :class:`~harv.samplers.samples.Samples`: ``ln_likelihood`` (the
            marginal log-likelihood, re-evaluated via ``model.log_prob``) and
            ``ln_prior`` (the summed nonlinear-prior log-density). Enables
            :meth:`Samples.map_sample` and :attr:`Samples.ln_posterior`.
            Requires ``marginalized=True`` and no ``extra_model``. Default
            ``False``.

        Returns
        -------
            Posterior samples container with nonlinear and linear parameters, on
            a single device even when chains ran in parallel across devices.
        """
        _validate_data(data, self.model)

        samples = init_samples
        if samples is None:
            msg = (
                "init_samples is required: provide rejection-sampler output to "
                "initialise MCMC chains. Got init_samples=None."
            )
            raise ValueError(msg)
        if samples.n_samples == 0:
            msg = "Cannot initialise MCMC: no posterior samples available."
            raise ValueError(msg)
        if extra_model is not None and extra_init_params is None:
            msg = "extra_init_params is required when extra_model is provided."
            raise ValueError(msg)
        if not marginalized and self.marginalized_names is not None:
            msg = "marginalized_names cannot be set when marginalized=False"
            raise ValueError(msg)
        if return_logprobs:
            if not marginalized:
                msg = "return_logprobs requires marginalized=True."
                raise NotImplementedError(msg)
            if extra_model is not None:
                msg = "return_logprobs is not supported together with extra_model."
                raise NotImplementedError(msg)

        if kernel is None:
            kernel = _numpyro_infer.NUTS

        prepared = _prepare_sampler_model(
            self.prior,
            self.model,
            self.marginalized_names if marginalized else None,
            verbose=self.verbose,
        )

        model = prepared.model
        nonlinear_extension_priors = prepared.nonlinear_extension_priors
        effective_linear_prior = prepared.effective_linear_prior
        effective_marginalized_names = prepared.effective_marginalized_names
        linear_extension_names = prepared.linear_extension_names

        prior = self.prior
        all_priors = _build_all_priors(prior, nonlinear_extension_priors)
        if marginalized and extra_model is None:
            _require_latent_sites(
                all_priors,
                effective_linear_prior,
                effective_marginalized_names,
                also=", or run with marginalized=False",
            )

        # Build numpyro model
        if extra_model is not None:
            numpyro_model = _build_extra_numpyro_model(
                model,
                all_priors,
                extra_model,
                marginalized,
                effective_marginalized_names if marginalized else None,
                data,
                effective_linear_prior,
            )
        else:
            numpyro_model = model.numpyro_model(
                all_priors,
                # data validated at entry; correlated with the polymorphic model.
                cast("Any", data),
                effective_linear_prior,
                marginalized=marginalized,
                marginalized_names=(
                    effective_marginalized_names if marginalized else None
                ),
            )

        # Build init_params from rejection-sampler posterior. Only run warns on
        # sign twins: optimize refines each sample on its own.
        _warn_mixed_sign_inits(
            samples, [i % samples.n_samples for i in range(num_chains)]
        )
        init_params = self._build_init_params(
            model,
            samples,
            all_priors=all_priors,
            effective_linear_prior=effective_linear_prior,
            effective_marginalized_names=effective_marginalized_names,
            marginalized=marginalized,
            num_chains=num_chains,
            extra_model=extra_model,
            extra_init_params=extra_init_params,
        )
        latent = _latent_sites(numpyro_model)
        init_params = _site_inits(latent, init_params, extra_init_params)
        init_params = _unconstrain_init_params(
            init_params,
            prior,
            effective_linear_prior=effective_linear_prior,
            nonlinear_extension_priors=nonlinear_extension_priors,
        )

        # Create and run MCMC
        rng_key = key

        kernel_instance = kernel(
            numpyro_model,
            **_kernel_kwargs(kernel, _periodic_sites(latent), kernel_kwargs),
        )
        mcmc = _numpyro_infer.MCMC(
            kernel_instance,
            num_chains=num_chains,
            num_warmup=num_warmup,
            num_samples=num_samples,
            chain_method=chain_method,
            progress_bar=progress_bar,
            **(mcmc_kwargs or {}),
        )
        mcmc.run(rng_key, init_params=init_params)
        # Parallel chains come back sharded across devices. Gather onto the default
        # device: every downstream use of Samples (indexing, plotting, conversions)
        # is a stream of small eager ops, and each op on a sharded array is a
        # multi-device dispatch -- ~5x slower, e.g. 27 s vs 5 s for plot_rv.
        # Round-trip through host so the arrays are uncommitted: jax.device_put
        # would commit them to that device, and a later parallel run initialized
        # from these samples would then fail with "incompatible devices".
        posterior = jax.tree.map(jnp.asarray, jax.device_get(mcmc.get_samples()))

        # Convert numpyro posterior dict -> Samples
        return self._posterior_to_samples(
            model,
            posterior,
            rng_key,
            data=data,
            effective_linear_prior=effective_linear_prior,
            marginalized=marginalized,
            nonlinear_extension_priors=nonlinear_extension_priors,
            effective_marginalized_names=effective_marginalized_names,
            linear_extension_names=linear_extension_names,
            num_chains=num_chains,
            return_logprobs=return_logprobs,
        )

    def optimize(
        self,
        samples: "Samples",
        data: InputData,
        *,
        key: jax.Array,
        max_passes: int = 10,
        tol: float = 1e-4,
    ) -> "Samples":
        """Refine each input sample to the local posterior MAP via BFGS.

        Runs BFGS (:func:`jax.scipy.optimize.minimize`) from every sample in
        *samples* at once, under ``jax.jit(jax.vmap(...))``, to find the local mode
        of ``ln_prior + marginal ln_likelihood`` at the constrained values (no
        Jacobian term). It compiles once per call whatever the number of samples.
        A site the samples lack starts from a uniform draw on (-2, 2) in
        unconstrained space, as numpyro's ``init_to_uniform`` does, redrawn up to
        100 times while the log density there is not finite. A warm start whose
        log density stays non-finite raises ``ValueError``. The returned
        :class:`~harv.samplers.samples.Samples` has the
        refined nonlinear values, linear values set to the conditional posterior
        **mean** (equal to the conditional MAP since the conditional is Gaussian)
        at the refined nonlinear point, and populated ``ln_likelihood`` /
        ``ln_prior``.

        Particularly useful when rejection sampling returns a single sample inside
        a posterior mode -- this moves it from a random acceptance point to the
        mode peak.

        Parameters
        ----------
        samples
            Posterior samples (e.g. from :meth:`RejectionSampler.run`) used as
            warm starts. Each sample seeds an independent BFGS run.
        data
            Observed data (same shape/type as :meth:`run`).
        key
            PRNG key, e.g. ``jax.random.key(0)``.  Required: harv never draws
            entropy of its own, so a run is reproducible from its key alone.
        max_passes
            Maximum number of BFGS restarts per sample. The wrapped
            ``jax.scipy.optimize.minimize`` BFGS often quits early when its line
            search fails; restarting from the previous result frequently
            recovers further progress. Each sample keeps its lowest-loss point,
            so it never ends worse than its warm start. Default 10.
        tol
            Loss-change tolerance for the BFGS-restart loop. If the loss
            changes by less than ``tol`` on a pass, optimization is
            considered converged. Default ``1e-4``.

        Returns
        -------
            Refined samples with ``ln_likelihood`` and ``ln_prior`` populated.

        Notes
        -----
        Only the marginalized path is supported (matches
        ``run(marginalized=True)``). ``extra_model`` is not supported.

        When ``verbose=True``, emits a :class:`UserWarning` for any sample that
        does not converge within ``max_passes`` BFGS restarts; the returned point
        for such a sample may not be the local MAP.
        """
        _validate_data(data, self.model)

        if samples.n_samples == 0:
            msg = "Cannot optimize: no samples provided."
            raise ValueError(msg)

        # One stacked set of unconstrained starting points, one row per sample.
        n = samples.n_samples
        key_init, key_post = jr.split(key)
        prepared, numpyro_model, init = self._marginalized_inits(samples, data)
        shapes = _latent_shapes(_latent_sites(numpyro_model))
        u0, missing, unravel = _ravel_inits(init, shapes, n)

        # jit: BFGS differentiates the loss at several call sites, and a jitted
        # loss is traced through the model once rather than at each of them.
        @jax.jit
        def loss(u: jax.Array) -> jax.Array:
            # The negative log joint at the constrained point. Not numpyro's
            # potential_energy: its log|J| term would move the optimum away from
            # the MAP in the prior's own coordinates.
            params = constrain_fn(numpyro_model, (), {}, unravel(u))
            return -log_density(numpyro_model, (), {}, params)[0]

        u0, bad = _draw_missing(loss, u0, missing, key_init)
        if bad.any():
            lacking = [name for name in shapes if name not in init]
            raise _invalid_start_error(bad, u0, lacking)

        def solve(u: jax.Array) -> tuple[dict[str, jax.Array], jax.Array]:
            u_best, last_change = _bfgs_restarts(loss, u, max_passes, tol)
            return constrain_fn(numpyro_model, (), {}, unravel(u_best)), last_change

        # ponytail: loss closes over the data, so this compiles once per optimize
        # call. Thread model and data through eqx.filter_jit, as rejection.py
        # does, if repeated calls ever need to hit the jit cache.
        posterior, last_change = jax.jit(jax.vmap(solve))(u0)

        if self.verbose:
            for i, change in enumerate(np.asarray(last_change)):
                if not change < tol:
                    warnings.warn(
                        f"BFGS did not converge for sample {i} after "
                        f"{max_passes} restarts (last loss change={float(change):.3e},"
                        f" tol={tol:.1e}). Returned point may not be the local MAP.",
                        UserWarning,
                        stacklevel=2,
                    )

        return self._posterior_to_samples(
            prepared.model,
            posterior,
            key_post,
            data=data,
            effective_linear_prior=prepared.effective_linear_prior,
            marginalized=True,
            nonlinear_extension_priors=prepared.nonlinear_extension_priors,
            effective_marginalized_names=prepared.effective_marginalized_names,
            linear_extension_names=prepared.linear_extension_names,
            num_chains=1,
            return_logprobs=True,
            use_mean=True,
        )

    def inverse_mass_matrix(
        self,
        sample: "Samples",
        data: InputData,
        *,
        max_passes: int = 10,
        tol: float = 1e-4,
    ) -> dict[tuple[str, ...], jax.Array]:
        """A dense inverse mass matrix for NUTS from the curvature at the mode.

        Starting from *sample*, BFGS minimizes numpyro's ``potential_energy`` (the
        negative log joint in unconstrained coordinates, log-Jacobian included,
        i.e. what NUTS samples), and the matrix is the inverse Hessian there: the
        Laplace approximation to NUTS's target. It is keyed and laid out as numpyro
        expects a dense block: one key, the tuple of all sampled sites sorted by
        name, and rows in that order with each site raveled. Pass it to :meth:`run`
        as ``kernel_kwargs={"dense_mass": True, "inverse_mass_matrix": m}``. With
        numpyro's default ``adapt_mass_matrix=True`` it is only warmup's starting
        value, replaced at the end of the first slow adaptation window; add
        ``"adapt_mass_matrix": False`` to keep it for the whole run.

        :meth:`optimize` maximizes the posterior without the log-Jacobian, so its
        point is not this mode, and a site whose best value is on the edge of its
        support (e.g. a jitter the errors already explain) sits deep in the
        unconstrained tail there. Its output is a good start, not a requirement.

        Parameters
        ----------
        sample
            Exactly one unbatched sample with a value for every sampled site, near
            the mode, e.g. ``optimize(...).map_sample()``.
        data
            Observed data (same shape/type as :meth:`run`).
        max_passes
            Maximum number of BFGS restarts, as in :meth:`optimize`. Default 10.
        tol
            Loss-change tolerance for the BFGS restarts, as in :meth:`optimize`.
            Default ``1e-4``.

        Returns
        -------
            ``{tuple(sorted(sites)): inv}``, with ``inv`` of shape ``(d, d)`` for
            ``d`` unconstrained coordinates, symmetric.

        Raises
        ------
        ValueError
            If *sample* is not exactly one unbatched sample or lacks a sampled
            site; if the Hessian is not finite (the model returned NaN or inf
            there); or if it is not positive definite, i.e. BFGS stopped at a
            saddle or on a flat direction. Eigenvalues are never clipped.

        Notes
        -----
        The matrix fits :meth:`run` with ``marginalized=True`` (the default) and no
        ``extra_model`` only, and needs ``dense_mass=True``. Other models have other
        sites, and numpyro then fails with an ``AssertionError`` about conflicting
        site names. When ``verbose=True``, emits a :class:`UserWarning` if BFGS does
        not converge within ``max_passes`` restarts. See ``docs/spec.md``,
        §``NumpyroSampler.inverse_mass_matrix``.

        Examples
        --------
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from unxt import Q
        >>> from harv import NumpyroSampler, RVData, RVModel, Samples, SqrtEccRV
        >>> t = jnp.linspace(0.0, 100.0, 24)
        >>> data = RVData(
        ...     time=Q(t, "day"),
        ...     rv=Q(5.0 * jnp.sin(2 * jnp.pi * t / 30.0), "km/s"),
        ...     rv_err=Q(jnp.full(24, 0.5), "km/s"),
        ... )
        >>> prior = SqrtEccRV().default_prior(  # a near-circular orbit: SqrtEccRV
        ...     period_min=Q(10.0, "day"),
        ...     period_max=Q(100.0, "day"),
        ...     sigma_K0=Q(20.0, "km/s"),
        ...     sigma_v0=Q(20.0, "km/s"),
        ... )
        >>> sampler = NumpyroSampler(prior, RVModel(parameterization=SqrtEccRV()))
        >>> warm = Samples(  # e.g. one rejection sample
        ...     nonlinear={
        ...         "period": Q(jnp.array([30.2]), "day"),
        ...         "sqrte_cosw": Q(jnp.array([0.1]), ""),
        ...         "sqrte_sinw": Q(jnp.array([0.1]), ""),
        ...         "mean_longitude": Q(jnp.array([1.0]), "rad"),
        ...     },
        ...     linear={
        ...         "rv_semiamp": Q(jnp.array([5.0]), "km/s"),
        ...         "v_sys": Q(jnp.array([0.0]), "km/s"),
        ...     },
        ...     model_type="RVModel",
        ...     metadata={"time_ref": 0.0},
        ... )
        >>> key_opt, key_run = jax.random.split(jax.random.key(0))
        >>> best = sampler.optimize(warm, data, key=key_opt).map_sample()
        >>> m = sampler.inverse_mass_matrix(best, data)
        >>> list(m)
        [('mean_longitude', 'period', 'sqrte_cosw,sqrte_sinw')]
        >>> m["mean_longitude", "period", "sqrte_cosw,sqrte_sinw"].shape
        (5, 5)
        >>> mcmc = sampler.run(  # doctest: +SKIP
        ...     data,
        ...     init_samples=best,
        ...     key=key_run,
        ...     kernel_kwargs={"dense_mass": True, "inverse_mass_matrix": m},
        ... )
        """
        _validate_data(data, self.model)

        if sample.n_samples != 1 or sample.batch_shape != ():
            msg = (
                "inverse_mass_matrix needs exactly one unbatched sample, got "
                f"n_samples={sample.n_samples}, batch_shape={sample.batch_shape}; "
                "pass e.g. optimize(...).map_sample()."
            )
            raise ValueError(msg)

        _, numpyro_model, init = self._marginalized_inits(sample, data)
        shapes = _latent_shapes(_latent_sites(numpyro_model))
        if lacking := sorted(set(shapes) - set(init)):
            msg = (
                f"The sample lacks the sampled site(s) {lacking}, so there is no "
                "point to take the curvature at; add them to the sample."
            )
            raise ValueError(msg)
        # ravel_pytree sorts the sites by name and ravels each in turn, which is
        # numpyro's dense-mass layout for the block tuple(sorted(sites)).
        u0, _, unravel = _ravel_inits(init, shapes, 1)

        @jax.jit
        def potential(u: jax.Array) -> jax.Array:
            return potential_energy(numpyro_model, (), {}, unravel(u))

        # The Laplace approximation is taken at the mode of what NUTS samples.
        # optimize's point (no log-Jacobian) can sit deep in an exp/logit tail,
        # where the curvature along that coordinate is near zero.
        u_mode, last_change = jax.jit(
            lambda u: _bfgs_restarts(potential, u, max_passes, tol)
        )(u0[0])
        if self.verbose and not last_change < tol:
            warnings.warn(
                f"BFGS did not converge on the potential energy after {max_passes} "
                f"restarts (last loss change={float(last_change):.3e}, "
                f"tol={tol:.1e}). The matrix may not be at the mode.",
                UserWarning,
                stacklevel=2,
            )

        hess = jax.jit(jax.hessian(potential))(u_mode)
        if not jnp.isfinite(hess).all():
            msg = (
                "The curvature of the potential energy could not be evaluated: its "
                "Hessian is not finite, because the model returns NaN or inf there "
                "(e.g. a NaN in the sample, or an eccentricity at 1)."
            )
            raise ValueError(msg)
        evals, evecs = jnp.linalg.eigh((hess + hess.T) / 2)
        floor = len(evals) * jnp.finfo(evals.dtype).eps * jnp.abs(evals).max()
        if not evals[0] > floor:
            msg = (
                "The Hessian of the potential energy where BFGS stopped is not "
                f"positive definite (smallest eigenvalue {float(evals[0]):.3g}): a "
                "saddle point, or a direction the posterior is flat along. Start "
                "from a sample nearer the mode, e.g. "
                "sampler.optimize(samples, data, key=key).map_sample()."
            )
            raise ValueError(msg)
        inv = (evecs / evals) @ evecs.T
        return {tuple(sorted(shapes)): (inv + inv.T) / 2}

    def _marginalized_inits(
        self, samples: "Samples", data: InputData
    ) -> tuple[_PreparedSamplerModel, Callable[[], None], dict[str, Any]]:
        """The marginalized numpyro model and *samples* as its unconstrained inits.

        Shared by :meth:`optimize` and :meth:`inverse_mass_matrix`. The init values
        have a leading axis of length ``samples.n_samples``, or none for one sample.
        """
        prepared = _prepare_sampler_model(
            self.prior, self.model, self.marginalized_names, verbose=self.verbose
        )
        all_priors = _build_all_priors(self.prior, prepared.nonlinear_extension_priors)
        _require_latent_sites(
            all_priors,
            prepared.effective_linear_prior,
            prepared.effective_marginalized_names,
        )
        numpyro_model = prepared.model.numpyro_model(
            all_priors,
            # data validated at entry; correlated with the polymorphic model.
            cast("Any", data),
            prepared.effective_linear_prior,
            marginalized=True,
            marginalized_names=prepared.effective_marginalized_names,
        )
        init = self._build_init_params(
            prepared.model,
            samples,
            all_priors=all_priors,
            effective_linear_prior=prepared.effective_linear_prior,
            effective_marginalized_names=prepared.effective_marginalized_names,
            marginalized=True,
            num_chains=samples.n_samples,
        )
        init = _unconstrain_init_params(
            init,
            self.prior,
            effective_linear_prior=prepared.effective_linear_prior,
            nonlinear_extension_priors=prepared.nonlinear_extension_priors,
        )
        return prepared, numpyro_model, init

    def _build_init_params(  # noqa: C901
        self,
        _model: AbstractComponentModel | JointModel,
        samples: "Samples",
        *,
        all_priors: dict[str, NonlinearPriorDist],
        effective_linear_prior: dict[str, Any] | None,
        effective_marginalized_names: tuple[str, ...] | None,
        marginalized: bool,
        num_chains: int,
        extra_model: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        extra_init_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build init_params dict from rejection-sampler posterior.

        ``all_priors`` holds the nonlinear sites' priors, extensions included
        (see ``_build_all_priors``); their units are the units the sites draw in.
        """
        _scalar_init = num_chains == 1
        sample_linear_keys = set(samples.linear)
        joint_linear_name_counts: dict[str, int] = {}
        if isinstance(_model, JointModel):
            for component in _model.components.values():
                for name in component._all_linear_names():
                    joint_linear_name_counts[name] = (
                        joint_linear_name_counts.get(name, 0) + 1
                    )

        def _resolve_sample_linear_name(name: str) -> str | None:
            if name in sample_linear_keys:
                return name
            if not isinstance(_model, JointModel) or "." not in name:
                return None

            _, base_name = name.split(".", 1)
            if base_name in _model.shared_linear_params:
                return base_name if base_name in sample_linear_keys else None
            if joint_linear_name_counts.get(base_name, 0) == 1:
                return base_name if base_name in sample_linear_keys else None
            return None

        # Cycle through available samples to fill num_chains slots.
        # When n_samples >= num_chains this picks the first num_chains distinct
        # samples; when n_samples < num_chains (e.g. only 1 rejection sample
        # accepted) the available samples are repeated so that every chain has
        # a valid starting point.
        indices = [i % samples.n_samples for i in range(num_chains)]
        pick = 0 if _scalar_init else np.asarray(indices)
        init_q = {name: qty[pick] for name, qty in samples.nonlinear.items()}

        # A fit of one component (e.g. the astrometry alone) warm-starts a joint
        # model: its own nonlinear names move onto whichever joint site exists,
        # bare or component-qualified ("jitter" -> "astrom.jitter", and
        # "cos_i" -> "astrom.cos_i" when the joint prior is keyed that way).
        if isinstance(_model, JointModel):
            sources = [
                name
                for name, comp in _model.components.items()
                if type(comp).__name__ == samples.model_type
            ]
            if len(sources) == 1:
                source = sources[0]
                sites = set(self.prior.nonlinear_priors) | {
                    f"{comp_name}.{p.name}"
                    for comp_name, comp in _model.components.items()
                    for ext in comp.extensions
                    for p in ext.extra_params()
                    if not p.linear
                }
                for name in _model._per_component_nonlinear_names()[source]:
                    qualified = f"{source}.{name}"
                    if name in init_q and name not in sites and qualified in sites:
                        init_q[qualified] = init_q.pop(name)

        # A site draws its value in its prior's unit, so a sample stored in
        # another (deg against a rad prior) is converted. A value with no unit on
        # either side is taken as it is.
        init_params: dict[str, Any] = {}
        for name, qty in init_q.items():
            own = str(qty.unit)
            unit = own and (_nonlinear_unit(all_priors.get(name), name) or own)
            init_params[name] = jnp.asarray(ustrip(unit, qty))

        # Include init values for explicit (non-marginalized) linear params.
        # For both the marginalized and non-marginalized cases, any linear param
        # not marginalized away must be included in init_params, because the
        # numpyro model draws it from its own site rather than integrating it
        # out. On the full model that is all of them.
        if isinstance(effective_linear_prior, dict):
            explicit_linear_name_set = (
                {
                    name
                    for name in effective_linear_prior
                    if name not in set(effective_marginalized_names or ())
                }
                if marginalized
                # The full model samples *every* linear parameter as its own
                # site, so every one of them needs an init value.
                else set(effective_linear_prior)
            )
            for name, d in effective_linear_prior.items():
                if name not in explicit_linear_name_set:
                    continue
                sample_name = _resolve_sample_linear_name(name)
                if sample_name is None:
                    continue
                qty = samples.linear[sample_name]
                if isinstance(d, QuantityDistribution):
                    prior_unit = str(d.unit)
                    vals = ustrip(prior_unit, qty)
                else:
                    vals = np.asarray(qty.value)
                if _scalar_init:
                    init_params[name] = jnp.asarray(vals[0])
                else:
                    init_params[name] = jnp.stack(
                        [jnp.asarray(vals[i]) for i in indices]
                    )

        # Remap nonlinear keys that use model-key convention.
        # Extension params in Samples.nonlinear may use model keys
        # (e.g. "rv.jitter") and are already correctly named for numpyro.

        if extra_model is not None:
            init_params.update(extra_init_params)  # ty: ignore[no-matching-overload]

        # A joint prior is one site; its per-name values are deterministic, so
        # they move onto the stacked site rather than being initialized directly.
        for names in _nonlinear_groups(self.prior.nonlinear_priors):
            present = [n for n in names if n in init_params]
            if len(names) == 1 or not present:
                continue
            if len(present) < len(names):
                missing = sorted(set(names) - set(present))
                msg = f"Warm start for joint prior over {names} is missing {missing}."
                raise ValueError(msg)
            init_params[_joint_site_name(names)] = _stack_group(names, init_params)
            for n in names:
                del init_params[n]

        return init_params

    def _posterior_to_samples(
        self,
        model: AbstractComponentModel | JointModel,
        posterior: dict[str, Any],
        rng_key: jax.Array,
        *,
        data: Any,  # polymorphic over model; not statically narrowable
        effective_linear_prior: dict[str, Any] | None,
        marginalized: bool,
        nonlinear_extension_priors: dict[str, Any],
        effective_marginalized_names: tuple[str, ...] | None,
        linear_extension_names: tuple[str, ...],
        num_chains: int = 1,
        return_logprobs: bool = False,
        use_mean: bool = False,
    ) -> Samples:
        """Convert a numpyro posterior dict into a :class:`Samples` container."""
        prior = self.prior

        # A MAP (``guide.median``) holds only latent sites, so a joint prior's
        # per-name values must be split out of its stacked site here.
        posterior = dict(posterior)
        for names in _nonlinear_groups(prior.nonlinear_priors):
            site = _joint_site_name(names)
            if len(names) > 1 and site in posterior:
                posterior.update(_split_group(names, posterior[site]))

        # Build nonlinear dict with units from the prior.
        _all_nl_priors: dict[str, Any] = dict(prior.nonlinear_priors)
        _all_nl_priors.update(nonlinear_extension_priors)

        # Likewise a Delta prior's fixed value, which is not a latent site.
        n_draws = len(next(iter(posterior.values())))
        for name, d in _all_nl_priors.items():
            if _is_delta(d) and name not in posterior:
                posterior[name] = jnp.full(n_draws, _unwrap_dist(d).v)

        nonlinear_q: dict[str, AbstractQuantity] = {}
        for key, d in _all_nl_priors.items():
            if key in posterior:
                nonlinear_q[key] = Q(posterior[key], _nonlinear_unit(d, key) or "")

        # Build linear dict.
        if marginalized:
            # Linear params were analytically marginalized -- sample them
            # conditionally from the posterior nonlinear values.
            linear_q = self._sample_conditional_linear(
                model,
                posterior,
                rng_key,
                nonlinear_extension_priors,
                effective_marginalized_names,
                data,
                effective_linear_prior,
                use_mean=use_mean,
            )
        else:
            # Non-marginalized: linear params are in the posterior as named
            # deterministic sites.
            linear_q = self._extract_linear_from_posterior(model, posterior, data)

        # Build metadata from the passed-in data.  time_ref is uniformly exposed by
        # both AbstractData and AbstractDatasetContainer.
        time_ref = data.time_ref

        metadata: dict[str, Any] = {"num_chains": num_chains}
        if time_ref is not None:
            # Strip to a plain Python float so a JAX-traced array never lands in a
            # static metadata dict (which would trigger an equinox UserWarning).
            _t_unit = str(time_ref.unit)
            metadata["time_ref"] = float(ustrip(_t_unit, time_ref))
            metadata["time_ref_unit"] = _t_unit

        # Optional per-sample log-probabilities.
        ln_likelihood_arr: jax.Array | None = None
        ln_prior_arr: jax.Array | None = None
        if return_logprobs:
            ln_prior_arr = _evaluate_nonlinear_log_prior(_all_nl_priors, posterior)
            ln_likelihood_arr = self._marginal_log_likelihood(
                model,
                posterior,
                data,
                effective_linear_prior,
                effective_marginalized_names,
                nonlinear_extension_priors,
            )

        return Samples(
            nonlinear=cast("dict[str, Q]", nonlinear_q),
            linear=cast("dict[str, Q]", linear_q),
            model_type=type(model).__name__,
            metadata=metadata,
            linear_extension_names=linear_extension_names,
            ln_likelihood=ln_likelihood_arr,
            ln_prior=ln_prior_arr,
        )

    def _marginal_log_likelihood(
        self,
        model: AbstractComponentModel | JointModel,
        posterior: dict[str, Any],
        data: Any,  # polymorphic over model; not statically narrowable
        effective_linear_prior: dict[str, Any] | None,
        effective_marginalized_names: tuple[str, ...] | None,
        nonlinear_extension_priors: dict[str, Any],
    ) -> jax.Array:
        """Per-sample marginal log-likelihood for the MCMC posterior.

        Re-evaluates ``model.log_prob`` over the posterior draws, yielding the
        same marginal log-likelihood that ``RejectionSampler`` stores. Supports
        both single-component models and :class:`~harv.models.joint.JointModel`.
        """
        prior = self.prior
        base_names = model._base_nonlinear_names()
        unit_priors = _unit_priors(prior, model)

        if isinstance(model, JointModel):
            # Build flat linear_units from all components.
            linear_units: dict[str, str] = {}
            for comp_name, comp in model.components.items():
                linear_units.update(comp._linear_param_units(data[comp_name]))

            # Resolve per-component marginalized names.
            per_comp_marg, _ = model._resolve_marginalization(
                effective_marginalized_names, effective_linear_prior
            )

            # Build explicit posterior keys: qualified for per-component params
            # (e.g. "rv.jitter"), bare for shared params (e.g. "v_sys").
            shared_lin = set(model.shared_linear_params)
            seen: set[str] = set()
            explicit_keys: list[str] = []
            for comp_name, comp in model.components.items():
                marg_set = set(per_comp_marg[comp_name])
                for name in comp._all_linear_names():
                    if name in marg_set:
                        continue
                    pkey = name if name in shared_lin else f"{comp_name}.{name}"
                    if pkey in posterior and pkey not in seen:
                        seen.add(pkey)
                        explicit_keys.append(pkey)
        else:
            linear_units = model._linear_param_units(data)
            marg_names = (
                model._auto_marginalized_names(effective_linear_prior)
                if effective_marginalized_names is None
                else effective_marginalized_names
            )
            explicit_keys = [
                name
                for name in set(model._all_linear_names()) - set(marg_names)
                if name in posterior
            ]

        nonlinear_keys = [k for k in prior.nonlinear_priors if k in posterior]
        nonlinear_keys += [
            k
            for k in nonlinear_extension_priors
            if k in posterior and k not in nonlinear_keys
        ]
        filtered = {k: posterior[k] for k in (*nonlinear_keys, *explicit_keys)}

        def _one(sample: dict[str, jax.Array]) -> jax.Array:
            wrapped = _wrap_unit_values(sample, unit_priors, base_names)
            for pkey in explicit_keys:
                if pkey not in wrapped:
                    bare = pkey.split(".", 1)[-1] if "." in pkey else pkey
                    unit = linear_units.get(bare, "")
                    wrapped[pkey] = Q(sample[pkey], unit) if unit else sample[pkey]
            return model.log_prob(
                wrapped,
                data,
                linear_priors=effective_linear_prior,
                marginalized_names=effective_marginalized_names,
            )

        return _vmap_corrected(model, _one, filtered, _LIKELIHOOD_CHUNK)

    def _sample_conditional_linear(  # noqa: C901
        self,
        model: AbstractComponentModel | JointModel,
        posterior: dict[str, Any],
        rng_key: jax.Array,
        nonlinear_extension_priors: dict[str, Any],
        effective_marginalized_names: tuple[str, ...] | None,
        data: Any,  # polymorphic over model; not statically narrowable
        effective_linear_prior: dict[str, Any] | None,
        *,
        use_mean: bool = False,
    ) -> dict[str, AbstractQuantity]:
        """Conditionally sample linear params given MCMC nonlinear posterior.

        When ``use_mean=True``, the conditional posterior mean is returned for
        each marginalized linear parameter instead of a random draw.
        """
        prior = self.prior
        base_names = model._base_nonlinear_names()
        if isinstance(model, JointModel):
            linear_units: dict[str, str] = {}
            per_comp_lp: dict[str, dict[str, Any] | None] = (
                model._per_component_linear_prior(effective_linear_prior)
                if effective_linear_prior is not None
                else dict.fromkeys(model.component_names)
            )
            if effective_marginalized_names is None:
                explicit_linear_names = {
                    name
                    for comp_name, comp in model.components.items()
                    for name in set(comp._all_linear_names())
                    - set(comp._auto_marginalized_names(per_comp_lp.get(comp_name)))
                }
            else:
                per_comp_marginalized_names = (
                    model._resolve_component_marginalized_names(
                        effective_marginalized_names
                    )
                )
                assert per_comp_marginalized_names is not None
                explicit_linear_names = {
                    name
                    for comp_name, comp in model.components.items()
                    for name in set(comp._all_linear_names())
                    - set(per_comp_marginalized_names[comp_name])
                }
            for comp_name, comp in model.components.items():
                linear_units.update(comp._linear_param_units(data[comp_name]))
            # Per-component non-shared explicit params have qualified site names
            # in the numpyro posterior (e.g. "primary.rv_semiamp").  Build a set
            # of the actual posterior keys so we can collect them correctly.
            shared_lin = set(model.shared_linear_params)
            explicit_posterior_keys: set[str] = {
                (name if name in shared_lin else f"{comp_name}.{name}")
                for comp_name, comp in model.components.items()
                for name in explicit_linear_names
                if name in comp._all_linear_names()
            }
        else:
            linear_units = model._linear_param_units(data)
            marginalized_name_set = set(
                model._auto_marginalized_names(effective_linear_prior)
                if effective_marginalized_names is None
                else effective_marginalized_names
            )
            explicit_linear_names = (
                set(model._all_linear_names()) - marginalized_name_set
            )
            # Non-JointModel: site names are bare, same as explicit_linear_names.
            explicit_posterior_keys = explicit_linear_names

        # Collect all keys the model needs: base nonlinear, extension nonlinear
        # (using model key convention), and explicitly-sampled linear params.
        nonlinear_keys = list(prior.nonlinear_priors.keys())

        for model_key in nonlinear_extension_priors:
            if model_key in posterior and model_key not in nonlinear_keys:
                nonlinear_keys.append(model_key)

        for pkey in explicit_posterior_keys:
            if pkey in posterior and pkey not in nonlinear_keys:
                nonlinear_keys.append(pkey)

        n_samples = len(posterior[nonlinear_keys[0]])
        keys = jr.split(jr.fold_in(rng_key, 3), n_samples)

        filtered = {k: posterior[k] for k in nonlinear_keys if k in posterior}

        unit_priors = _unit_priors(prior, model)

        def _wrap(sample: dict[str, jax.Array]) -> dict[str, Any]:
            wrapped = _wrap_unit_values(sample, unit_priors, base_names)
            for pkey in explicit_posterior_keys:
                if pkey in sample and pkey not in wrapped:
                    bare = pkey.split(".", 1)[-1] if "." in pkey else pkey
                    unit = linear_units.get(bare, "")
                    wrapped[pkey] = Q(sample[pkey], unit) if unit else sample[pkey]
            return wrapped

        if not use_mean:  # one warning per run, not per MAP refinement
            _warn_block_correlation(
                model,
                filtered,
                data,
                _wrap,
                effective_linear_prior,
                effective_marginalized_names,
            )

        def _sample_one(
            key: jax.Array,
            sample: dict[str, jax.Array],
        ) -> dict[str, Any]:
            return model.sample_conditional_linear(
                _wrap(sample),
                data,
                key=key,
                linear_priors=effective_linear_prior,
                marginalized_names=effective_marginalized_names,
                use_mean=use_mean,
            )

        result = _vmap_corrected(
            model, lambda a: _sample_one(*a), (keys, filtered), _DRAW_CHUNK
        )

        # Attach units
        if isinstance(model, JointModel):
            # Detect which per-component param names appear in more than one
            # component (for namespacing), and handle shared top-level params.
            name_counts: dict[str, int] = {}
            for comp in model.components.values():
                for name in comp._all_linear_names():
                    name_counts[name] = name_counts.get(name, 0) + 1

            shared_units = model._shared_linear_units(data)

            final: dict[str, AbstractQuantity] = {}
            for key, value in result.items():
                if isinstance(value, dict):
                    # Per-component sub-dict.
                    comp_name = key
                    comp = model.components[comp_name]
                    units = comp._linear_param_units(data[comp_name])
                    for nm, arr in value.items():
                        final_name = (
                            f"{comp_name}.{nm}" if name_counts.get(nm, 1) > 1 else nm
                        )
                        final[final_name] = Q(arr, units.get(nm, ""))
                else:
                    # Shared top-level param (joint path).
                    final[key] = Q(value, shared_units.get(key, ""))
            return final
        units = model._linear_param_units(data)
        return {name: Q(arr, units.get(name, "")) for name, arr in result.items()}

    def _extract_linear_from_posterior(
        self,
        model: AbstractComponentModel | JointModel,
        posterior: dict[str, Any],
        data: Any,  # polymorphic over model; not statically narrowable
    ) -> dict[str, AbstractQuantity]:
        """Extract linear params from a non-marginalized posterior.

        For a :class:`~harv.models.joint.JointModel` the full numpyro model
        names per-component non-shared linear sites with qualified keys
        (``"{comp}.{base}"``) and shared linear sites with bare keys.  The
        returned dict mirrors that convention so the keys line up with the
        rejection-sampler / marginalized-path output (e.g.
        ``primary.rv_semiamp``, ``v_sys``).
        """
        if isinstance(model, JointModel):
            linear_q: dict[str, AbstractQuantity] = {}
            shared_lin = set(model.shared_linear_params)
            for comp_name, comp in model.components.items():
                units = comp._linear_param_units(data[comp_name])
                for name in comp._all_linear_names():
                    if name in shared_lin:
                        if name in posterior and name not in linear_q:
                            linear_q[name] = Q(posterior[name], units.get(name, ""))
                    else:
                        qkey = f"{comp_name}.{name}"
                        if qkey in posterior:
                            linear_q[qkey] = Q(posterior[qkey], units.get(name, ""))
            return linear_q
        units = model._linear_param_units(data)
        linear_q = {}
        for name in model._all_linear_names():
            if name in posterior:
                linear_q[name] = Q(posterior[name], units.get(name, ""))
        return linear_q
