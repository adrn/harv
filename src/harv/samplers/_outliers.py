"""Unbiased estimate of the outlier-mixture marginal likelihood, for rejection sampling.

With an :class:`~harv.models.extensions.OutlierMixture` attached, the marginal
likelihood over the linear parameters is a sum over all 2^N outlier-flag vectors.
For each prior sample we instead draw one flag vector ``b`` from a proposal ``pi``
and return ``ln Ghat = ln G(theta, b) + ln p(b | f) - ln pi(b)``, which is unbiased
in ``Ghat``; rejection sampling on unbiased estimates is exact. The proposal is the
one in ``docs/outlier-likelihood.md`` §5: a Cauchy-reweighted fit, one EM step, and
leave-one-out responsibilities, mixed with the prior pmf of the flags.

The marginalization pieces (design matrix, residualized observations, prior) are
built once per sample by the model; every covariance the proposal needs reuses them.
"""

__all__ = ("estimate_log_likelihood", "has_outlier_mixture", "with_flags")

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as dist

from harv.models.component import AbstractComponentModel, _reject_tied_priors
from harv.models.extensions.outliers import FLAG_KEY, OutlierMixture, mixture_log_terms
from harv.models.joint import JointModel
from harv.samplers._prior_resolution import iter_component_extensions
from harv.stats.marginalized import (
    ResolvedLinearPrior,
    _GeneralizedConditional,
    build_marginalized,
)

ALPHA = 0.05  # weight of the prior pmf p(b | f) in the proposal mixture
EPS = 1e-6  # clip on the per-measurement proposal probabilities
N_IRLS = 3  # Cauchy-reweighted refits before the EM step


def has_outlier_mixture(model: AbstractComponentModel | JointModel) -> bool:
    """Whether any component of ``model`` carries an OutlierMixture."""
    return any(
        isinstance(ext, OutlierMixture) for _, ext in iter_component_extensions(model)
    )


def _flag_estimate(
    X: jax.Array,
    y: jax.Array,
    c: jax.Array,
    prior: ResolvedLinearPrior,
    f: jax.Array,
    s2: jax.Array,
    active: jax.Array,
    corrected_log_prob: Callable[[Any], jax.Array],
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """``(ln Ghat, b)`` for one sample; note §3 (estimator) and §5 (proposal).

    Rows with ``active`` false (components without an OutlierMixture) have
    ``f = 0``: they are never flagged and take no part in ``p(b | f)`` or ``pi``.
    """

    def marg(v: jax.Array) -> Any:
        return build_marginalized(X, prior, dist.Normal(0.0, jnp.sqrt(v)))

    def moments(v: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Conditional mean and covariance of beta; approximate for mixture priors."""
        cond = marg(v).conditional(y)
        if isinstance(cond, _GeneralizedConditional):
            w = jnp.exp(cond.ln_component_weights)
            return w @ cond.mean_untruncated, jnp.einsum("c,cij->ij", w, cond.cov)
        return cond.mean, cond.covariance_matrix

    def resp(d: jax.Array, var: jax.Array) -> jax.Array:
        lin, lout = mixture_log_terms(d, var, f, s2)
        return jnp.exp(lout - jnp.logaddexp(lin, lout))

    # 1. A fit the outliers do not dominate: Cauchy-reweighted refits from a_0.
    beta = moments(c)[0]
    for _ in range(N_IRLS):
        e = y - X @ beta
        beta = moments(c + jnp.where(active, e**2, 0.0))[0]
    # 2. Responsibilities at that fit, then one EM refit (note Eq. em-weights).
    r = resp(y - X @ beta, c)
    v = 1.0 / ((1 - r) / c + r / (c + s2))
    a, A = moments(v)
    # 3. Leave-one-out responsibilities (note Eqs. loo, loo-responsibility).
    e = y - X @ a
    h = jnp.einsum("ni,ij,nj->n", X, A, X)
    # A measurement that alone pins a column has h -> v; the floor keeps v - h
    # positive, which leaves it a broad (uninformative) leave-one-out predictive.
    v_minus_h = jnp.maximum(v - h, 1e-12 * v)
    q = h * v / v_minus_h
    rho = jnp.where(active, jnp.clip(resp(e * v / v_minus_h, c + q), EPS, 1 - EPS), 0.0)
    # 4. Draw b from the mixture of Bernoulli(rho) and the prior p(b | f).
    k_mix, k_b = jr.split(key)
    p = jnp.where(jr.uniform(k_mix) < ALPHA, f, rho)
    b = jr.bernoulli(k_b, p).astype(c.dtype)

    def ln_bernoulli(prob: jax.Array) -> jax.Array:
        terms = jnp.where(b > 0, jnp.log(prob), jnp.log1p(-prob))
        return jnp.sum(jnp.where(active, terms, 0.0))

    ln_p_b = ln_bernoulli(f)
    ln_pi = jnp.logaddexp(
        jnp.log1p(-ALPHA) + ln_bernoulli(rho), jnp.log(ALPHA) + ln_p_b
    )
    # 5. The exact flag-conditional marginal (with any Jacobian correction).
    return corrected_log_prob(marg(c + b * s2)) + ln_p_b - ln_pi, b


def _diagonal(cov: jax.Array) -> jax.Array:
    if cov.ndim != 1:
        msg = (
            "OutlierMixture needs a diagonal covariance; a GP on another component "
            "sharing the joint marginalization is not supported."
        )
        raise NotImplementedError(msg)
    return cov


def _component_estimate(
    model: AbstractComponentModel,
    values: dict[str, Any],
    data: Any,
    linear_priors: dict[str, Any] | None,
    marginalized_names: tuple[str, ...] | None,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """``(ln Ghat, b)`` for one component, mirroring ``log_prob``'s classification."""
    _reject_tied_priors(linear_priors)
    if marginalized_names is None:
        marginalized_names = model._auto_marginalized_names(linear_priors)
    nl, explicit = model._extract_explicit_linear_values(values, marginalized_names)
    if not marginalized_names:  # nothing marginalized: the explicit mixture is exact
        n_obs = model._strip_obs(data)[0].shape[0]
        return model._log_prob_explicit(nl, explicit, data), jnp.zeros(n_obs)
    blocks = model._build_marg_blocks(
        nl, marginalized_names, explicit, data, linear_priors
    )
    outliers = model._outlier_mixture()
    assert outliers is not None  # only called for components that carry one
    c = _diagonal(blocks.cov)
    return _flag_estimate(
        blocks.X,
        blocks.y,
        c,
        blocks.prior,
        jnp.broadcast_to(jnp.asarray(nl["outlier_fraction"], c.dtype), c.shape),
        jnp.broadcast_to(outliers.scale_value(data) ** 2, c.shape),
        jnp.ones(c.shape, bool),
        lambda m: model._corrected_log_prob(m, blocks.y, blocks.marg_names),
        key,
    )


def _joint_estimate(
    model: JointModel,
    values: dict[str, Any],
    data: Any,
    linear_priors: dict[str, Any] | None,
    marginalized_names: tuple[str, ...] | None,
    key: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """``(ln Ghat, {component: b})`` over all components of a JointModel."""
    linear_priors, per_comp_lp, per_comp_marg, any_shared_marg, comp_nl = (
        model._split_for_eval(values, linear_priors, marginalized_names)
    )
    with_outliers = {
        name: ext
        for name, comp in model.components.items()
        if (ext := comp._outlier_mixture()) is not None
    }
    if not any_shared_marg:
        # Independent components: the sum of per-component log-estimates is the
        # log of a product of independent unbiased estimates, itself unbiased.
        total, flags = jnp.zeros(()), {}
        for i, (name, comp) in enumerate(model.components.items()):
            if name in with_outliers:
                ln_hat, flags[name] = _component_estimate(
                    comp,
                    comp_nl[name],
                    data[name],
                    per_comp_lp[name],
                    per_comp_marg[name],
                    jr.fold_in(key, i),
                )
            else:
                ln_hat = comp.log_prob(
                    comp_nl[name],
                    data[name],
                    linear_priors=per_comp_lp[name],
                    marginalized_names=per_comp_marg[name],
                )
            total = total + ln_hat
        return total, flags

    blocks = model._build_joint_marg_blocks(comp_nl, per_comp_marg, data, linear_priors)
    c = _diagonal(blocks.cov)
    f, s2, active = jnp.zeros_like(c), jnp.zeros_like(c), jnp.zeros(c.shape, bool)
    for name, outliers in with_outliers.items():
        rows = blocks.rows[name]
        f = f.at[rows].set(comp_nl[name]["outlier_fraction"])
        s2 = s2.at[rows].set(outliers.scale_value(data[name]) ** 2)
        active = active.at[rows].set(True)
    ln_hat, b = _flag_estimate(
        blocks.X,
        blocks.y,
        c,
        blocks.prior,
        f,
        s2,
        active,
        lambda m: model._joint_log_prob(m, blocks.y, blocks.global_cols),
        key,
    )
    return ln_hat, {name: b[blocks.rows[name]] for name in with_outliers}


def estimate_log_likelihood(
    model: AbstractComponentModel | JointModel,
    values: dict[str, Any],
    data: Any,
    linear_priors: dict[str, Any] | None,
    marginalized_names: tuple[str, ...] | None,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array | dict[str, jax.Array]]:
    """One-draw unbiased estimate of the marginal likelihood, and the drawn flags.

    Takes the same arguments as ``model.log_prob`` (plus a PRNG key) for one prior
    sample, and is deterministic given the key. The flags are an ``(n_obs,)`` array
    for a component model, or ``{component: (n_obs,)}`` for a JointModel; pass them
    back as ``values["outlier_flag"]`` (``"comp.outlier_flag"``) to
    ``sample_conditional_linear`` to draw the linear parameters.
    """
    if isinstance(model, JointModel):
        return _joint_estimate(
            model, values, data, linear_priors, marginalized_names, key
        )
    return _component_estimate(
        model, values, data, linear_priors, marginalized_names, key
    )


def with_flags(
    model: AbstractComponentModel | JointModel,
    values: dict[str, Any],
    flags: jax.Array | dict[str, jax.Array],
) -> dict[str, Any]:
    """``values`` with the estimator's flags added under the model's flag keys."""
    if isinstance(flags, dict):  # a JointModel: component-qualified keys
        return {**values, **{f"{name}.{FLAG_KEY}": b for name, b in flags.items()}}
    return {**values, FLAG_KEY: flags}
