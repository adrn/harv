"""Prior/model resolution helpers shared by the prior sampler and rejection sampler.

These functions walk a model's extensions to resolve which extension and linear
parameters need priors, and to classify which linear priors can be analytically
marginalized.  They are kept in their own module so both
:class:`~harv.models.priors.HarvPrior` (in :meth:`HarvPrior.sample`) and
:class:`~harv.samplers.RejectionSampler` can call them without forming an import
cycle.
"""

import warnings
from collections.abc import Mapping
from typing import Any

import unxt as u

from harv.models._helpers import (
    LinearRole,
    _needs_explicit_sampling,
    classify_linear_prior,
    pinned_linear_names,
)
from harv.models.component import AbstractComponentModel
from harv.models.joint import JointModel
from harv.models.priors import HarvPrior
from harv.models.ties import TiedPrior

__all__ = (
    "effective_linear_prior_from_prior",
    "explicit_linear_names",
    "extension_model_key",
    "iter_component_extensions",
    "lookup_extension_prior",
    "nonlinear_extension_priors_from_model",
    "resolve_effective_marginalized_names",
    "validate_extension_priors",
)


def explicit_linear_names(
    effective_linear_prior: Mapping[str, Any],
    effective_marginalized_names: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """Linear params the sampler draws explicitly (not analytically marginalized).

    When ``effective_marginalized_names`` is ``None`` the auto-classification
    decides (see :func:`~harv.models._helpers._needs_explicit_sampling`): a prior
    is explicit if it is a ``Delta``, if the marginalization cannot handle it, or
    if another prior's callable reads its value. When it is set, every linear
    param not in that set is explicit (even ones that could have been
    marginalized).

    Both :meth:`RejectionSampler._expected_prior_keys` and :meth:`HarvPrior.sample`
    call this so the explicit-linear key set stays consistent between the cache
    producer and consumer.
    """
    if effective_marginalized_names is None:
        pinned = pinned_linear_names(dict(effective_linear_prior))
        return tuple(
            name
            for name, d in effective_linear_prior.items()
            if _needs_explicit_sampling(d, name=name, pinned_names=pinned)
        )
    marg = set(effective_marginalized_names)
    return tuple(
        name
        for name, d in effective_linear_prior.items()
        if name not in marg and not isinstance(d, TiedPrior)
    )


def lookup_extension_prior(
    extension_priors: Mapping[str, Any],
    param_name: str,
    *,
    component_name: str = "",
) -> Any | None:
    """Get an extension prior by component-qualified or bare parameter name."""
    if component_name:
        qualified_name = f"{component_name}.{param_name}"
        if qualified_name in extension_priors:
            return extension_priors[qualified_name]
    return extension_priors.get(param_name)


def iter_component_extensions(
    model: AbstractComponentModel | JointModel,
) -> list[tuple[str, Any]]:
    """Return ``(component_name, extension)`` pairs for a sampler model."""
    if isinstance(model, JointModel):
        return [
            (comp_name, ext)
            for comp_name, comp in model.components.items()
            for ext in comp.extensions
        ]
    return [("", ext) for ext in model.extensions]


def extension_model_key(
    component_name: str, param_name: str, shared: frozenset[str] = frozenset()
) -> str:
    """Return the flattened sampler/model key for an extension parameter.

    A parameter a ``JointModel`` shares across components (``shared``) has one bare
    key, so it is drawn once and copied to every component.
    """
    if component_name and param_name not in shared:
        return f"{component_name}.{param_name}"
    return param_name


def _shared_names(
    model: AbstractComponentModel | JointModel, *, linear: bool
) -> frozenset[str]:
    """The names ``model`` shares across components (none for a component model)."""
    if not isinstance(model, JointModel):
        return frozenset()
    return frozenset(model.shared_linear_params if linear else model.shared_params)


def resolve_effective_marginalized_names(
    effective_linear_prior: dict[str, Any] | None,
    marginalized_names: tuple[str, ...] | None,
    *,
    verbose: bool = False,
) -> tuple[str, ...] | None:
    """Resolve and validate the effective marginalized linear parameter subset.

    A name the user asked to marginalize is honoured whenever the math allows it,
    except a name another prior reads (pinned, see ``pinned_linear_names``) whose
    own prior would be integrated out: that raises ``ValueError`` here rather than
    a ``KeyError`` from inside the reading callable mid-trace. A pinned ``Delta``
    is still fixed and a pinned unmarginalizable prior still sampled.

    Dropping genuinely non-marginalizable priors from the set is silent unless
    ``verbose=True``: it is expected behaviour, not a defect, and
    :meth:`~harv.samplers.RejectionSampler.summary` already reports the resulting
    per-parameter classification.
    """
    if effective_linear_prior is None:
        return marginalized_names

    if marginalized_names is not None:
        # A tied parameter is never sampled: it always rides on its source's
        # column, whether or not the user listed it (spec §Tied linear parameters).
        marginalized_names = (
            *marginalized_names,
            *(
                name
                for name, d in effective_linear_prior.items()
                if isinstance(d, TiedPrior) and name not in marginalized_names
            ),
        )
        unknown = set(marginalized_names) - set(effective_linear_prior)
        if unknown:
            msg = (
                "marginalized_names contains unknown linear parameter(s): "
                f"{unknown}. Valid names: {tuple(effective_linear_prior.keys())}"
            )
            raise ValueError(msg)

    # Only check names the user actually wants to marginalize.
    names_to_check = (
        set(effective_linear_prior)
        if marginalized_names is None
        else set(marginalized_names)
    )

    pinned = pinned_linear_names(dict(effective_linear_prior))
    # Only a name that would really be integrated out loses its value; a Delta is
    # still fixed and an unmarginalizable prior still sampled, as before.
    read_but_marginalized = sorted(
        n
        for n in set(marginalized_names or ()) & pinned
        if classify_linear_prior(effective_linear_prior[n]) is LinearRole.MARGINALIZED
    )
    if read_but_marginalized:
        msg = (
            f"marginalized_names includes {read_but_marginalized}, but another "
            "prior reads its sampled value (see that prior's `requires`), so it "
            "must be sampled explicitly; remove it from marginalized_names. If the "
            "readers are the Gaia proper-motion and semi-major-axis widths, "
            "scale_parallax= in default_prior removes the dependency (the "
            "RV/astrometry tie always reads the sampled parallax)."
        )
        raise ValueError(msg)
    explicit = {
        name
        for name in names_to_check
        if (
            # An explicit request only needs the math to support it...
            classify_linear_prior(effective_linear_prior[name]) is LinearRole.EXPLICIT
            if marginalized_names is not None
            # ...whereas auto mode also respects Delta and `requires` pinning.
            else _needs_explicit_sampling(
                effective_linear_prior[name], name=name, pinned_names=pinned
            )
        )
    }
    if not explicit:
        return marginalized_names

    if marginalized_names is None:
        resolved_names = tuple(
            name for name in effective_linear_prior if name not in explicit
        )
    else:
        resolved_names = tuple(
            name for name in marginalized_names if name not in explicit
        )

    if verbose:
        # The explicit set has two populations and they want different fixes.
        # Saying "cannot be analytically marginalized" about a pinned name is
        # simply false -- `parallax` under the Gaia defaults is a HalfNormal,
        # which this package marginalizes fine; it stays explicit only because
        # another prior's callable reads its sampled value. Both surfaces render
        # the role rather than re-deriving the precedence, so this warning and
        # `RejectionSampler.summary()` cannot disagree.
        roles = {
            n: classify_linear_prior(
                effective_linear_prior[n], name=n, pinned_names=pinned
            )
            for n in explicit
        }
        read_by_prior = sorted(n for n, r in roles.items() if r is LinearRole.PINNED)
        unmarginalizable = sorted(
            n for n, r in roles.items() if r is LinearRole.EXPLICIT
        )
        clauses = []
        if unmarginalizable:
            clauses.append(f"{unmarginalizable} cannot be analytically marginalized")
        if read_by_prior:
            clauses.append(
                f"{read_by_prior} is read by another prior's callable "
                "(see its `requires`), so it has no marginalized value to read"
            )
        warnings.warn(
            f"Linear prior(s) will be sampled explicitly: {' and '.join(clauses)}. "
            f"Marginalized parameters: {resolved_names}",
            stacklevel=3,
        )
    return resolved_names


def effective_linear_prior_from_prior(
    prior: HarvPrior,
    model: AbstractComponentModel | JointModel,
) -> dict[str, Any] | None:
    """Build the effective linear prior from prior.linear_priors + extensions.

    Models are templates and carry no ``linear_priors`` themselves.  The sampler
    computes it at run-time by merging ``prior.linear_priors`` with any
    linear-extension parameters declared on the model's extensions.
    """
    effective: dict[str, Any] | None = (
        dict(prior.linear_priors)
        if isinstance(prior.linear_priors, dict)
        else prior.linear_priors
    )
    if effective is None:
        return None
    if isinstance(model, JointModel):
        # Model-supplied defaults (e.g. the RV <-> astrometry tie); the user's
        # entries win.
        effective = {**model.default_linear_priors, **effective}
    # Merge linear extension params from the model.
    for comp_name, ext in iter_component_extensions(model):
        for p in ext.extra_params():
            if not p.linear:
                continue
            extension_prior = lookup_extension_prior(
                prior.extension_priors,
                p.name,
                component_name=comp_name,
            )
            if extension_prior is not None:
                effective[
                    extension_model_key(
                        comp_name, p.name, _shared_names(model, linear=True)
                    )
                ] = extension_prior
    return effective


def validate_extension_priors(
    prior: HarvPrior,
    model: AbstractComponentModel | JointModel,
    effective_linear_prior: dict[str, Any] | None,
) -> None:
    """Ensure every extension-declared parameter has a prior before sampling."""
    linear_names = (
        set(effective_linear_prior)
        if isinstance(effective_linear_prior, dict)
        else set()
    )
    missing: list[str] = []
    consumed: set[str] = set()

    for comp_name, ext in iter_component_extensions(model):
        for p in ext.extra_params():
            model_key = extension_model_key(
                comp_name, p.name, _shared_names(model, linear=p.linear)
            )
            consumed.update({model_key, p.name})
            if p.linear:
                if model_key not in linear_names:
                    missing.append(model_key)
                continue

            extension_prior = lookup_extension_prior(
                prior.extension_priors,
                p.name,
                component_name=comp_name,
            )
            if extension_prior is None:
                missing.append(model_key)

    if missing:
        msg = (
            "Missing required prior(s) for extension parameter(s): "
            f"{tuple(missing)}. Add priors for every parameter declared by "
            "model.extensions."
        )
        raise ValueError(msg)

    unused = sorted(set(prior.extension_priors) - consumed)
    if unused:
        # Nothing reads these, so a typo or a stale name (e.g. phase_peri for
        # SqrtEccRV) would otherwise be silently ignored.
        msg = (
            f"Prior(s) given for {tuple(unused)}, which neither the "
            "parameterization nor any model extension declares, so they would "
            "be ignored. Check the names, or add the extension that declares them."
        )
        raise ValueError(msg)


def nonlinear_extension_priors_from_model(
    prior: HarvPrior,
    model: AbstractComponentModel | JointModel,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Derive nonlinear extension priors and linear extension names from a model.

    Walks the model's extensions, looks up matching priors in
    ``prior.extension_priors``, and routes them by the ``linear`` flag on
    each param. Component-qualified names (for example ``"rv.jitter"``)
    are preferred when the model is a :class:`JointModel`, but bare names are
    accepted as a fallback for backward compatibility.

    Returns
    -------
    nonlinear_extension_priors : dict[str, PriorDist]
        Extension nonlinear params, keyed by model-key convention.
    linear_extension_names : tuple[str, ...]
        Names of extension linear (offset) params.
    """
    nonlinear_extension_priors: dict[str, Any] = {}
    linear_extension_names: list[str] = []
    units: dict[str, str] = {}

    for comp_name, ext in iter_component_extensions(model):
        for p in ext.extra_params():
            extension_prior = lookup_extension_prior(
                prior.extension_priors,
                p.name,
                component_name=comp_name,
            )
            if extension_prior is None:
                continue
            model_key = extension_model_key(
                comp_name, p.name, _shared_names(model, linear=p.linear)
            )
            if p.linear:
                if model_key not in linear_extension_names:
                    linear_extension_names.append(model_key)
                continue
            nonlinear_extension_priors[model_key] = extension_prior
            # A KeplerianCompanion's orbit parameters are unit-wrapped from their
            # prior, like the model's own; their units are dimension names.
            if p.name in getattr(ext, "nonlinear_names", frozenset)():
                continue
            # The raw draw is read in the extension's declared unit: a shared key
            # must have one unit, and a QD prior must be in it.
            if u.unit(units.setdefault(model_key, p.unit)) != u.unit(p.unit):
                msg = (
                    f"Shared extension parameter {model_key!r} has different units "
                    f"in different components ({units[model_key]!r}, {p.unit!r})."
                )
                raise ValueError(msg)
            prior_unit = getattr(extension_prior, "unit", None)
            if p.unit and prior_unit and u.unit(str(prior_unit)) != u.unit(p.unit):
                msg = (
                    f"The prior on extension parameter {model_key!r} is in "
                    f"{prior_unit!r}, but the extension reads it in {p.unit!r}."
                )
                raise ValueError(msg)

    return nonlinear_extension_priors, tuple(linear_extension_names)
