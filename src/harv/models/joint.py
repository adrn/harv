"""JointModel: composition of component models with shared parameters.

A :class:`JointModel` holds multiple
:class:`~harv.models.component.AbstractComponentModel` instances and sums their
log-likelihoods. Shared orbital parameters (period, eccentricity, phase_peri, arg_peri)
are passed once and forwarded to every component. Component-specific nonlinear
parameters (e.g. per-component jitter) are prefixed with the component name
(``"{component_name}.{param_name}"`` becomes ``{param_name}`` when forwarded to the
component).
"""

__all__ = ("JointModel",)

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from unxt import Q, unit
from unxt.quantity import AllowValue, ustrip

from harv.data.containers import AbstractDatasetContainer
from harv.models._helpers import (
    LinearRole,
    NonlinearPriorDist,
    _is_callable_prior,
    _needs_explicit_sampling,
    _nonlinear_unit,
    _sample_explicit_linear_prior,
    _with_derived_eccentricity,
    _without_validation,
    classify_linear_prior,
    pinned_linear_names,
)
from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.component import (
    AbstractComponentModel,
    _Corrector,
    _MargBuildingBlocks,
    _corrected_draw,
    _linear_posterior,
    _log_prior_correction,
    _max_block_correlation,
    _sample_nonlinear_params,
)
from harv.models.extensions.base import ParamInfo
from harv.models.extensions.companion import KeplerianCompanion
from harv.models.parameterizations import (
    AugmentedThieleInnesAstrometry,
    StandardAstrometry,
    StandardRV,
    ThieleInnesAstrometry,
    ThieleInnesRV,
)
from harv.models.parameterizations.base import LinearPosterior
from harv.models.rv import RVModel
from harv.models.ties import TiedPrior, rv_semiamp_per_semi_major_axis, tied
from harv.stats.marginalized import (
    MarginalizedDist,
    ResolvedLinearPrior,
    build_marginalized,
)


def _common_companions(
    components: dict[str, AbstractComponentModel],
    rv_names: list[str],
    astrom_names: list[str],
) -> list[str]:
    """Suffixes of the companions that both RV and astrometry components have.

    Raises unless they are Campbell, so that their orbits can be shared and tied.
    """

    def companions(names: list[str]) -> dict[str, list[KeplerianCompanion]]:
        found: dict[str, list[KeplerianCompanion]] = {}
        for name in names:
            for ext in components[name].extensions:
                if isinstance(ext, KeplerianCompanion):
                    found.setdefault(ext.suffix, []).append(ext)
        return found

    rv, astrom = companions(rv_names), companions(astrom_names)
    common = [s for s in rv if s in astrom]
    for s in common:
        for ext in rv[s] + astrom[s]:
            if not isinstance(ext.parameterization, StandardRV | StandardAstrometry):
                msg = (
                    f"for_rv_and_astrometry ties companion {ext.name!r} across RVs and "
                    "astrometry, so it must wrap StandardRV and StandardAstrometry;"
                    f" got {type(ext.parameterization).__name__}. To fit its "
                    "amplitudes untied, pass shared_params."
                )
                raise TypeError(msg)
    return common


def _split_nl_values(
    nonlinear_values: dict[str, Any],
    shared_names: frozenset[str],
    component_names: tuple[str, ...],
    per_component_nl_names: dict[str, tuple[str, ...]],
) -> dict[str, dict[str, Any]]:
    """Split a flat nonlinear-values dict into per-component dicts.

    Shared parameters are copied to every component. Component-specific
    parameters use the convention ``"component_name.param_name"`` in the
    flat dict and are forwarded as ``"param_name"`` to the component.
    """
    result: dict[str, dict[str, Any]] = {}
    for comp_name in component_names:
        comp_vals: dict[str, Any] = {}
        # Shared params
        for name in shared_names:
            if name in nonlinear_values:
                comp_vals[name] = nonlinear_values[name]
        # Component-specific params
        for param_name in per_component_nl_names.get(comp_name, ()):
            flat_key = f"{comp_name}.{param_name}"
            if flat_key in nonlinear_values:
                comp_vals[param_name] = nonlinear_values[flat_key]
            elif param_name in nonlinear_values:
                # Also accept unqualified name if there's no ambiguity
                comp_vals[param_name] = nonlinear_values[param_name]
        result[comp_name] = comp_vals
    return result


@final
class JointModel(eqx.Module):
    """Composition of component models that share orbital parameters.

    We recommend using the :class:`~harv.models.joint.JointModel` factory methods like
    :func:`~harv.models.joint.JointModel.for_rv_and_astrometry` or
    :func:`~harv.models.joint.JointModel.for_sb2`.

    Parameters
    ----------
    components
        Named component models. Keys are used to namespace component-specific
        parameters (e.g. ``"rv.jitter"``).
    shared_params
        Names of orbital parameters shared across all components (e.g.
        ``("period", "eccentricity", "phase_peri", "arg_peri")``).
    shared_linear_params
        Linear parameter names shared (with one prior) across all components.
    default_linear_priors
        Model-supplied linear priors, merged under the user's ``linear_priors``
        (the user's entries win).  :meth:`for_rv_and_astrometry` uses it to tie the RV
        semi-amplitude to the astrometric orbit by default.

    """

    components: dict[str, AbstractComponentModel]
    shared_params: tuple[str, ...]
    shared_linear_params: tuple[str, ...] = ()
    default_linear_priors: dict[str, Any] = eqx.field(default_factory=dict)

    @classmethod
    def for_rv_and_astrometry(
        cls,
        components: dict[str, AbstractComponentModel],
        *,
        shared_params: tuple[str, ...] | None = None,
        shared_linear_params: tuple[str, ...] | None = None,
    ) -> "JointModel":
        """Build a JointModel for combined RV + along-scan astrometry.

        Both components must use the standard parameterizations (``StandardRV``,
        ``StandardAstrometry``) so that they share one orbit.  With one RV and
        one astrometry component, the RV semi-amplitude is tied to the
        astrometric orbit by default, assuming an unseen companion:
        ``"<rv>.rv_semiamp": tied("<astrom>.semi_major_axis",
        scale=rv_semiamp_per_semi_major_axis)``.  Giving ``"<rv>.rv_semiamp"`` a
        prior of its own fits ``K`` freely instead (spec §Tied linear parameters).
        Every :class:`~harv.models.extensions.KeplerianCompanion` found in both an RV
        and an astrometry component is shared and tied in the same way.

        Parameters
        ----------
        components
            RV and astrometry component models
            (e.g. ``{"rv": ..., "astro": ...}``).
        shared_params
            Override the default shared orbital parameters. Defaults to
            ``("period", "eccentricity", "phase_peri", "arg_peri")``, and the same
            with its suffix for each companion in both kinds of component.
        shared_linear_params
            Linear parameter names shared across components. Defaults to
            ``()`` (no shared linear params for heterogeneous joint models).

        Returns
        -------
            The constructed JointModel.

        Raises
        ------
        TypeError
            If a component is not an ``RVModel`` with ``StandardRV`` or a
            ``AlongScanAstrometryModel`` with ``StandardAstrometry``, or, without
            ``shared_params``, if a companion in both does not use those.
        """
        rv_names, astrom_names = [], []
        for name, comp in components.items():
            if isinstance(comp, RVModel) and isinstance(
                comp.parameterization, StandardRV
            ):
                rv_names.append(name)
            elif isinstance(comp, AlongScanAstrometryModel) and isinstance(
                comp.parameterization, StandardAstrometry
            ):
                astrom_names.append(name)
            else:
                msg = (
                    "for_rv_and_astrometry needs RVModel(StandardRV) and "
                    "AlongScanAstrometryModel(StandardAstrometry) components "
                    "so that "
                    f"they share one orbit; {name!r} is "
                    f"{type(comp).__name__}({type(comp.parameterization).__name__})."
                )
                if isinstance(
                    comp.parameterization,
                    (ThieleInnesAstrometry, AugmentedThieleInnesAstrometry),
                ):
                    msg += (
                        " To start from a Thiele-Innes fit, convert its samples "
                        "with Samples.thiele_innes_to_campbell() first."
                    )
                raise TypeError(msg)

        orbit = ("period", "eccentricity", "phase_peri", "arg_peri")
        # The model's own orbit, then every companion's that both kinds of data see.
        if shared_params is None:
            suffixes = ["", *_common_companions(components, rv_names, astrom_names)]
            shared_params = tuple(n + s for s in suffixes for n in orbit)
        else:  # only a Campbell orbit has the arg_peri that a tie needs shared
            suffixes = [
                n.removeprefix("arg_peri")
                for n in shared_params
                if n.startswith("arg_peri")
            ]

        # The unseen-companion tie needs one shared orbit (spec §Tied linear
        # parameters), so it is only a default when the orbit is shared.
        default_linear_priors: dict[str, Any] = {}
        if len(rv_names) == 1 and len(astrom_names) == 1:
            for s in suffixes:
                both = (
                    f"rv_semiamp{s}" in components[rv_names[0]]._all_linear_names()
                    and f"semi_major_axis{s}"
                    in components[astrom_names[0]]._all_linear_names()
                )
                if both and {n + s for n in orbit} <= set(shared_params):
                    default_linear_priors[f"{rv_names[0]}.rv_semiamp{s}"] = tied(
                        f"{astrom_names[0]}.semi_major_axis{s}",
                        scale=rv_semiamp_per_semi_major_axis,
                        suffix=s,
                    )

        if shared_linear_params is None:
            shared_linear_params = ()
        return cls(
            components=components,
            shared_params=shared_params,
            shared_linear_params=shared_linear_params,
            default_linear_priors=default_linear_priors,
        )

    # Back-compat (2026-12 rename): former name, to be deprecated in the future. Drop
    # together with the GaiaAstrometry* aliases.
    for_rv_and_gaia = for_rv_and_astrometry

    @classmethod
    def for_sb2(  # noqa: C901
        cls,
        prior: "Any",  # TODO: fix type
        *,
        component_names: tuple[str, ...] = ("primary", "secondary"),
        extensions: "tuple[Any, ...] | dict[str, tuple[Any, ...]]" = (),
        shared_params: tuple[str, ...] | None = None,
        shared_linear_params: tuple[str, ...] | None = None,
    ) -> "JointModel":
        """Build an SB2 JointModel from a prior.

        The ``prior`` is expected to follow the convention of
        :func:`~harv.models.priors.default_sb2_prior`: linear-prior keys
        ``name1.rv_semiamp`` and ``name2.rv_semiamp`` map to the per-component
        ``rv_semiamp`` of the components, named "name1" and "name2" in this example, but
        they can be customized. Other linear-prior keys (e.g. ``v_sys``) are
        automatically declared shared across components.

        Data is not bound to the model; pass it at ``sampler.run(data, ...)`` time.

        Parameters
        ----------
        prior
            SB2-style prior.  Keys for named component-specific parameters (e.g.,
            ``rv_semiamp``) must correspond to the component names in
            *component_names*. For example, with the default names "primary" and
            "secondary", the prior must have keys "primary.rv_semiamp" and
            "secondary.rv_semiamp". Other linear parameters (e.g. "v_sys") are
            automatically treated as shared across components.
        component_names
            Names of the two SB2 components. Defaults to ``("primary", "secondary")``.
        extensions
            Extensions to attach to each component.

            - A bare ``tuple`` is applied to **all** components.
            - A ``dict`` is keyed by component name; missing keys yield no extensions
              for that component.
        shared_params
            Defaults to the standard nonlinear shared orbital params. For example,
            "period", "eccentricity", "phase_peri", and "arg_peri".
        shared_linear_params
            Defaults to every key in ``prior.linear_priors`` except the ``rv_semiamp``
            keys.

        Returns
        -------
            The constructed JointModel.

        Examples
        --------
        >>> from unxt import Q
        >>> from harv.models.joint import JointModel
        >>> from harv.models.priors import default_sb2_prior
        >>> prior = default_sb2_prior(
        ...     period_min=Q(10., "day"), period_max=Q(1000., "day"),
        ...     sigma_K0=Q(30., "km/s"), sigma_v0=Q(50., "km/s"),
        ... )
        >>> joint = JointModel.for_sb2(prior=prior)
        >>> joint.shared_linear_params
        ('v_sys',)
        """
        if len(component_names) != 2:
            raise ValueError(
                f"SB2 expects exactly 2 component names, got {len(component_names)}."
            )

        # Resolve extensions to dict[str, tuple].
        if isinstance(extensions, tuple):
            ext_map: dict[str, tuple[Any, ...]] = dict.fromkeys(
                component_names, extensions
            )
        elif isinstance(extensions, dict):
            ext_map = {n: tuple(extensions.get(n, ())) for n in component_names}
        else:
            raise TypeError("extensions must be a tuple or dict[str, tuple].")

        # Validate that the prior has per-component rv_semiamp keys.
        expected_names = {f"{name}.rv_semiamp" for name in component_names}
        if not all(k in prior.linear_priors for k in expected_names):
            raise ValueError(
                "prior.linear_priors is missing SB2 keys: should contain "
                f"{expected_names}. Use default_sb2_prior(...) or supply a "
                "compatible prior."
            )

        # By default, all keys except the per-component semi-amplitude keys are shared
        # params.  ``None`` means "use defaults"; an explicit empty tuple means "no
        # shared params of this type".
        default_shared_params = tuple(k for k in prior.nonlinear_priors)
        default_linear_shared_params = tuple(
            k for k in prior.linear_priors if k not in expected_names
        )
        if shared_params is None:
            shared_params = default_shared_params
        if shared_linear_params is None:
            shared_linear_params = default_linear_shared_params

        # Validate prior key conventions.  Run the "not shared, must be qualified"
        # checks first so those errors take priority when the prior has multiple issues.

        # Non-shared bare nonlinear keys are ambiguous (must be in shared_params or
        # component-qualified).
        for key in prior.nonlinear_priors:
            if key in shared_params or "." in key:
                continue
            raise ValueError(
                f"Nonlinear param {key!r} is not shared and must be qualified with a "
                f"component name. Add it to shared_params or use a qualified key."
            )
        # Non-shared, non-SB2-component bare linear keys are similarly ambiguous.
        for key in prior.linear_priors:
            if key in shared_linear_params or key in expected_names or "." in key:
                continue
            raise ValueError(
                f"Linear param {key!r} is not shared and must be qualified with a "
                f"component name (e.g. 'primary.{key}'). Add it to "
                f"shared_linear_params or use a qualified key."
            )

        # Shared nonlinear params must be bare and must exist in the prior.
        for name in shared_params:
            if "." in name:
                raise ValueError(
                    f"Shared nonlinear param {name!r} is shared and must not be "
                    f"prefixed with a component name."
                )
            for comp_name in component_names:
                if f"{comp_name}.{name}" in prior.nonlinear_priors:
                    raise ValueError(
                        f"Shared nonlinear param {name!r} is shared and must not be "
                        f"prefixed: found '{comp_name}.{name}' in nonlinear_priors."
                    )
            if name not in prior.nonlinear_priors:
                raise ValueError(
                    f"Shared nonlinear param {name!r} not found in "
                    "prior.nonlinear_priors."
                )
        # Shared linear params must be bare and must exist in the prior.
        for name in shared_linear_params:
            if "." in name:
                raise ValueError(
                    f"Shared linear param {name!r} is shared and must not be "
                    f"prefixed with a component name."
                )
            for comp_name in component_names:
                if f"{comp_name}.{name}" in prior.linear_priors:
                    raise ValueError(
                        f"Shared linear param {name!r} is shared and must not be "
                        f"prefixed: found '{comp_name}.{name}' in linear_priors."
                    )
            if name not in prior.linear_priors:
                raise ValueError(
                    f"Shared linear param {name!r} not found in prior.linear_priors."
                )

        # Now we can build data-less template models (data supplied at run time).
        components = {}
        for name in component_names:
            components[name] = RVModel(extensions=ext_map[name])

        return cls(
            components=components,
            shared_params=shared_params,
            shared_linear_params=shared_linear_params,
        )

    @property
    def component_names(self) -> tuple[str, ...]:
        """Names of the components in this joint model."""
        return tuple(self.components.keys())

    def _shared_param_names(self) -> frozenset[str]:
        """Names of parameters shared across all components."""
        return frozenset(self.shared_params)

    def _merged_linear_priors(
        self, linear_priors: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """The user's linear priors on top of :attr:`default_linear_priors`."""
        if linear_priors is None or not self.default_linear_priors:
            return linear_priors
        return {**self.default_linear_priors, **linear_priors}

    def _auto_marginalized_by_component(
        self, linear_priors: dict[str, Any] | None
    ) -> dict[str, tuple[str, ...]]:
        """Each component's auto-marginalized linear names, with joint-level pinning.

        A tie's scale may read another component's linear parameter (e.g. the RV
        tie reads ``astro.parallax``), which per-component classification cannot
        see, so the pin is applied here from the flat prior dict.
        """
        if linear_priors is None:
            return {
                name: comp._auto_marginalized_names(None)
                for name, comp in self.components.items()
            }
        per_comp_lp = self._per_component_linear_prior(linear_priors)
        pinned = pinned_linear_names(linear_priors)
        return {
            comp_name: tuple(
                n
                for n in comp._auto_marginalized_names(per_comp_lp[comp_name])
                if (n if n in self.shared_linear_params else f"{comp_name}.{n}")
                not in pinned
            )
            for comp_name, comp in self.components.items()
        }

    def _correcting_hooks(self) -> list[tuple[str, Any]]:
        """``(component, hook)`` for every distinct corrected block on the joint path.

        A hook is a parameterization or extension that applies a linear prior
        correction (e.g. ``ThieleInnesAstrometry``'s exact prior, or a
        ``KeplerianCompanion``'s). A block whose names are all shared linear
        parameters is one block, however many components declare it. The blocks
        must all be declared by one component (``NotImplementedError`` otherwise),
        in any order; within it their corrections are factorized (spec
        §`KeplerianCompanion`).
        """
        shared = set(self.shared_linear_params)
        blocks: dict[tuple[str, ...], dict[str, Any]] = {}
        for name, comp in self.components.items():
            for hook in comp._correction_hooks():
                block = tuple(
                    n if n in shared else f"{name}.{n}"
                    for n in hook._required_marginalized()[0]
                )
                blocks.setdefault(block, {})[name] = hook
        if not blocks:
            return []
        for name in self.components:
            if all(name in hooks for hooks in blocks.values()):
                return [(name, hooks[name]) for hooks in blocks.values()]
        owners = sorted(set().union(*blocks.values()))
        msg = (
            f"Components {owners} each apply a linear prior correction (e.g. "
            "ThieleInnesAstrometry's exact prior or a KeplerianCompanion's). "
            "On the joint marginalization path (shared or tied linear parameters) "
            "at most one component may apply one there. Share the corrected "
            "constants between the components (shared_linear_params), or pass "
            'orientation_prior="gaussian" to all but one of them.'
        )
        raise NotImplementedError(msg)

    def _correctors(
        self,
        marg_dist: MarginalizedDist,
        cond: Any,
        global_cols: list[tuple[str, str | None]],
    ) -> list[_Corrector]:
        """Each corrected block's hook with its component's view of the posterior."""
        return [
            _Corrector(
                hook, self._correcting_posterior(name, marg_dist, cond, global_cols)
            )
            for name, hook in self._correcting_hooks()
        ]

    def _correcting_posterior(
        self,
        comp_name: str,
        marg_dist: MarginalizedDist,
        cond: Any,
        global_cols: list[tuple[str, str | None]],
    ) -> LinearPosterior:
        """``comp_name``'s view of the joint posterior, for its correction hooks.

        Spans every joint column, with the other components' columns renamed
        ``"comp.name"`` so the hooks see only this component's (and the shared)
        names.
        """
        names = tuple(
            nm if owner in (comp_name, None) else f"{owner}.{nm}"
            for nm, owner in global_cols
        )
        return _linear_posterior(marg_dist, cond, names)

    def _joint_log_prob(
        self,
        marg_dist: MarginalizedDist,
        y_joint: jax.Array,
        global_cols: list[tuple[str, str | None]],
        *,
        upper_bound: bool = False,
    ) -> jax.Array:
        """Joint marginal log-likelihood plus the prior correction, if any.

        Mirrors the per-component path, which adds
        ``parameterization.linear_log_prior_correction`` given the conditional
        posterior (e.g. ``ThieleInnesAstrometry``'s exact prior); here it gets
        the joint posterior (:meth:`_correcting_posterior`). The conditional is only
        solved for when a component applies a correction. ``upper_bound`` is
        :meth:`log_prob`'s.
        """
        ln_lik = marg_dist.log_prob(y_joint)
        if not self._correcting_hooks():
            return ln_lik
        correction = _log_prior_correction(
            self._correctors(marg_dist, marg_dist.conditional(y_joint), global_cols),
            bound=upper_bound,
        )
        return ln_lik if correction is None else ln_lik + correction

    def _qualified_linear(self, key: str, role: str) -> tuple[str, str]:
        """Split ``"comp.param"`` into a known (component, linear param) pair."""
        comp_name, _, param = key.partition(".")
        comp = self.components.get(comp_name)
        if not param or comp is None or param not in comp._all_linear_names():
            msg = (
                f"{role} {key!r} must be a component-qualified linear parameter "
                f"(components: {self.component_names})."
            )
            raise ValueError(msg)
        return comp_name, param

    def _ties(
        self, linear_priors: dict[str, Any] | None
    ) -> dict[tuple[str, str], tuple[TiedPrior, tuple[str, str]]]:
        """``{(comp, param): (tie, (source comp, source param))}`` for tied priors."""
        ties: dict[tuple[str, str], tuple[TiedPrior, tuple[str, str]]] = {}
        for key, prior in (linear_priors or {}).items():
            if not isinstance(prior, TiedPrior):
                continue
            if isinstance((linear_priors or {}).get(prior.source), TiedPrior):
                msg = (
                    f"{key!r} is tied to {prior.source!r}, which is itself tied "
                    "(possibly by the model's default_linear_priors); give "
                    f"{prior.source!r} a prior of its own to untie it."
                )
                raise ValueError(msg)  # noqa: TRY004 -- a bad value, not a bad type
            target = self._qualified_linear(key, "Tied parameter")
            if target[1] in self.shared_linear_params:
                msg = (
                    f"Cannot tie {key!r}: {target[1]!r} is a shared linear "
                    "parameter, and a tie would unshare it for one component."
                )
                raise ValueError(msg)
            if self.components[target[0]]._correction_hooks():
                msg = (
                    f"Cannot tie {key!r}: {target[0]} applies a "
                    "linear prior correction (e.g. ThieleInnesAstrometry's exact "
                    "prior), which needs independent reference priors on its linear "
                    "parameters. Use the standard parameterizations, also for its "
                    "KeplerianCompanion extensions, or untie it with a prior of its "
                    "own."
                )
                raise NotImplementedError(msg)
            ties[target] = (prior, self._qualified_linear(prior.source, "Tie source"))
        return ties

    def _tie_scale(
        self,
        tie: TiedPrior,
        target: tuple[str, str],
        source: tuple[str, str],
        comp_nl: dict[str, dict[str, Any]],
        data: AbstractDatasetContainer,
    ) -> jax.Array:
        """``scale`` of a tie, in the target's unit per the source's unit.

        ``scale`` sees the source component's values as its callable priors do:
        nonlinear values, explicit linear values with units, derived eccentricity.
        """
        source_comp = self.components[source[0]]
        units = source_comp._linear_param_units(data[source[0]])
        values = dict(comp_nl[source[0]])
        for name in source_comp._all_linear_names():
            if name in values and units.get(name):
                values[name] = Q(
                    ustrip(AllowValue, units[name], values[name]), units[name]
                )
        values = _with_derived_eccentricity(values, source_comp.parameterization)
        missing = [name for name in tie.requires if name not in values]
        if missing:
            msg = (
                f"The tie on {target[0]}.{target[1]} reads {missing}, which "
                f"{source[0]} does not provide; linear parameters it reads must be "
                "sampled explicitly, not marginalized."
            )
            raise ValueError(msg)
        target_unit = self.components[target[0]]._linear_param_units(data[target[0]])[
            target[1]
        ]
        return ustrip(unit(target_unit) / unit(units[source[1]]), tie.ratio(values))

    def _apply_default_ties(
        self, comp_nl: dict[str, dict[str, Any]], data: AbstractDatasetContainer
    ) -> None:
        """Explicit evaluation (no linear_priors): set each default tie's target.

        A tie in :attr:`default_linear_priors` (e.g. :meth:`for_rv_and_astrometry`'s
        ``K = c a``) is part of the model, so explicit evaluation derives the
        target from its source's given value, as the marginalized path folds it
        into the source's column (spec §Tied linear parameters).
        """
        ties = self._ties(self.default_linear_priors or None)
        for (t_comp, t_name), (tie, (s_comp, s_name)) in ties.items():
            if s_name not in comp_nl[s_comp]:
                msg = (
                    f"{t_comp}.{t_name} is tied to {s_comp}.{s_name}; explicit "
                    f"evaluation needs a value for {s_comp}.{s_name}."
                )
                raise ValueError(msg)
            scale = self._tie_scale(
                tie, (t_comp, t_name), (s_comp, s_name), comp_nl, data
            )
            comp_nl[t_comp][t_name] = scale * comp_nl[s_comp][s_name]

    def _shared_linear_units(self, data: Any) -> dict[str, str]:
        """Unit of each linear parameter, from the first component declaring it.

        Not simply the first component's: a ``KeplerianCompanion`` may be shared by
        some components only.
        """
        units: dict[str, str] = {}
        for name, comp in self.components.items():
            units = {**comp._linear_param_units(data[name]), **units}
        return units

    def _base_nonlinear_names(self) -> frozenset[str]:
        """Base (non-extension) nonlinear parameter names across all components."""
        names: set[str] = set()
        for comp_name, comp in self.components.items():
            own = comp._base_nonlinear_names()
            names.update(own)
            # Component-specific keys too, e.g. "astro.period_b" for a companion
            # only one component sees.
            names.update(f"{comp_name}.{n}" for n in own)
        return frozenset(names)

    def _per_component_nonlinear_names(self) -> dict[str, tuple[str, ...]]:
        """Non-shared nonlinear param names per component."""
        shared = self._shared_param_names()
        result: dict[str, tuple[str, ...]] = {}
        for name, comp in self.components.items():
            comp_nl = comp._all_nonlinear_names()
            result[name] = tuple(n for n in comp_nl if n not in shared)
        return result

    def _per_component_linear_prior(
        self, linear_priors: dict[str, Any]
    ) -> dict[str, dict[str, Any] | None]:
        """Split a flat linear_priors dict into per-component dicts.

        Bare keys that appear in ``shared_linear_params`` are replicated to every
        component.  Qualified keys of the form ``"comp.param"`` are routed to the
        named component as bare ``"param"`` entries.
        """
        shared = set(self.shared_linear_params)
        result: dict[str, dict[str, Any] | None] = {n: {} for n in self.component_names}
        for key, prior in linear_priors.items():
            if key in shared:
                for cname in self.component_names:
                    d = result[cname]
                    if d is not None:
                        d[key] = prior
            elif "." in key:
                cname, base = key.split(".", 1)
                if cname in result:
                    d = result[cname]
                    if d is not None:
                        d[base] = prior
            # Bare non-shared non-qualified keys are not routed to any component
        return result

    def explicit_params(self, linear_priors: dict[str, Any] | None) -> tuple[str, ...]:
        """Names of parameters that must be explicitly sampled.

        Shared nonlinear params use bare names (e.g. ``"period"``).
        Component-specific nonlinear params use ``"comp.param"`` notation
        (e.g. ``"rv.jitter"``).  Explicit-linear params (non-Gaussian priors,
        e.g. ``"parallax"``) are listed flat without namespace prefix,
        matching how they appear in the ``log_prob`` values dict.

        Parameters
        ----------
        linear_priors
            The merged linear-prior dict (with ``"comp.param"`` qualified keys for
            non-shared params).  ``None`` means treat all linear params as
            marginalizable.
        """
        linear_priors = self._merged_linear_priors(linear_priors)
        auto_marg = self._auto_marginalized_by_component(linear_priors)
        shared = self._shared_param_names()
        per_comp = self._per_component_nonlinear_names()

        # Shared nonlinear in a stable order (first component declaring each)
        shared_names = tuple(
            dict.fromkeys(
                n
                for comp in self.components.values()
                for n in comp._all_nonlinear_names()
                if n in shared
            )
        )

        # Component-specific nonlinear, namespaced
        comp_specific: list[str] = []
        for comp_name, names in per_comp.items():
            comp_specific.extend(f"{comp_name}.{n}" for n in names)

        # Explicit-linear (non-Gaussian) — flat, de-duplicated, stable order
        seen: set[str] = set()
        explicit_lin: list[str] = []
        for comp_name, comp in self.components.items():
            marg = set(auto_marg[comp_name])
            for name in comp._all_linear_names():
                if name not in marg and name not in seen:
                    explicit_lin.append(name)
                    seen.add(name)

        return shared_names + tuple(comp_specific) + tuple(explicit_lin)

    def marginalized_params(
        self, linear_priors: dict[str, Any] | None
    ) -> tuple[str, ...]:
        """Names of linear parameters analytically marginalized across all components.

        De-duplicated; order follows component iteration order.

        Parameters
        ----------
        linear_priors
            The merged linear-prior dict.  ``None`` means treat all linear params
            as marginalizable.
        """
        linear_priors = self._merged_linear_priors(linear_priors)
        seen: set[str] = set()
        names: list[str] = []
        for comp_names in self._auto_marginalized_by_component(linear_priors).values():
            for name in comp_names:
                if name not in seen:
                    names.append(name)
                    seen.add(name)
        return tuple(names)

    def _all_param_infos(self) -> tuple[ParamInfo, ...]:
        """All parameter descriptors (shared + per-component).

        Shared params appear once. Component-specific params are prefixed
        with the component name.
        """
        shared = self._shared_param_names()
        infos: list[ParamInfo] = []
        seen_shared: set[str] = set()

        for comp_name, comp in self.components.items():
            for p in comp._param_infos():
                if p.name in shared:
                    if p.name not in seen_shared:
                        infos.append(p)
                        seen_shared.add(p.name)
                elif not p.linear:
                    # Component-specific nonlinear: prefix with component name
                    infos.append(
                        ParamInfo(f"{comp_name}_{p.name}", p.unit, linear=p.linear)
                    )
                # Linear params stay per-component (handled internally)

        return tuple(infos)

    def _route_explicit_linear(
        self,
        nonlinear_values: dict[str, Any],
        comp_nl: dict[str, dict[str, Any]],
        marginalized_names: dict[str, tuple[str, ...]],
    ) -> None:
        """Copy explicit-linear values from *nonlinear_values* to per-component dicts.

        Explicit linear priors are sampled alongside nonlinear params and
        appear as bare names in *nonlinear_values*. This method routes them to the
        correct component.
        """
        # Every component, priors or not: without linear_priors this is explicit
        # evaluation, which needs the given values (else predict uses 0).
        for comp_name, comp in self.components.items():
            explicit_name_set = set(comp._all_linear_names()) - set(
                marginalized_names.get(comp_name, ())
            )
            for name in comp._all_linear_names():
                if name in explicit_name_set:
                    qualified = f"{comp_name}.{name}"
                    if qualified in nonlinear_values:
                        comp_nl[comp_name][name] = nonlinear_values[qualified]
                    elif name in nonlinear_values:
                        comp_nl[comp_name][name] = nonlinear_values[name]

    def _resolve_component_marginalized_names(
        self,
        marginalized_names: tuple[str, ...] | None,
    ) -> dict[str, tuple[str, ...]] | None:
        """Resolve a flat marginalized-name tuple into per-component subsets."""
        if marginalized_names is None:
            return None

        resolved: dict[str, list[str]] = {name: [] for name in self.component_names}
        for requested_name in marginalized_names:
            if "." in requested_name:
                component_name, linear_name = requested_name.split(".", 1)
                if component_name not in self.components:
                    msg = (
                        "Unknown component in marginalized_names: "
                        f"{component_name!r}. Valid components: {self.component_names}"
                    )
                    raise ValueError(msg)
                resolved[component_name].append(linear_name)
                continue

            matched = False
            for component_name, component in self.components.items():
                if requested_name in component._all_linear_names():
                    resolved[component_name].append(requested_name)
                    matched = True
            if not matched:
                msg = (
                    "Unknown linear parameter in marginalized_names: "
                    f"{requested_name!r}"
                )
                raise ValueError(msg)

        return {
            component_name: tuple(dict.fromkeys(names))
            for component_name, names in resolved.items()
        }

    def _resolve_marginalization(
        self,
        marginalized_names: tuple[str, ...] | None,
        linear_priors: dict[str, Any] | None,
    ) -> tuple[dict[str, tuple[str, ...]], bool]:
        """Resolve per-component marginalized names + decide which path to take.

        Centralizes the dispatch logic shared by ``log_prob``,
        ``sample_conditional_linear``, and the marginalized numpyro model
        builder.

        Parameters
        ----------
        marginalized_names
            User-supplied flat tuple of linear parameter names to marginalize,
            or ``None`` to use each component's auto-marginalized set.
        linear_priors
            The merged linear-prior dict (with ``"comp.param"`` qualified keys for
            non-shared params), or ``None`` to treat all linear params as
            marginalizable.  Used to resolve the auto-marginalized set if
            *marginalized_names* is ``None``.

        Returns
        -------
            ``(per_comp_marg, any_shared_marg)``.

            ``per_comp_marg`` is the per-component marginalized parameter names.
            Always populated (no ``None`` sentinel): callers do not need to
            special-case ``marginalized_names is None``.

            ``any_shared_marg`` is ``True`` iff at least one name in
            ``shared_linear_params`` is being marginalized in any component, in
            which case the joint marginalization path must be used.  ``False``
            means the existing per-component summation gives the correct answer.
        """
        per_comp_marg = self._resolve_component_marginalized_names(marginalized_names)
        if per_comp_marg is None:
            # Default: each component marginalizes its auto-classified set.
            # Pre-populating here keeps callers branch-free.
            per_comp_marg = self._auto_marginalized_by_component(linear_priors)
        shared_lin = set(self.shared_linear_params)
        any_shared_marg = bool(
            shared_lin
            and any(shared_lin & set(names) for names in per_comp_marg.values())
        )
        ties = self._ties(linear_priors)
        for (target_comp, target), (_, (source_comp, source)) in ties.items():
            # A tied column folds into its source's column of the joint
            # marginalized Gaussian, so the source must be marginalized and the
            # joint path is always needed (spec §Tied linear parameters).
            source_key = source if source in shared_lin else f"{source_comp}.{source}"
            source_prior = (linear_priors or {}).get(source_key)
            if source not in per_comp_marg[source_comp] or (
                source_prior is not None
                and classify_linear_prior(source_prior) is not LinearRole.MARGINALIZED
            ):
                msg = (
                    f"Tie source {source_comp}.{source} must be analytically "
                    "marginalized (a Gaussian-family prior), not sampled explicitly "
                    "or fixed."
                )
                raise ValueError(msg)
            if target not in per_comp_marg[target_comp]:
                per_comp_marg = {
                    **per_comp_marg,
                    target_comp: (*per_comp_marg[target_comp], target),
                }
        any_shared_marg = any_shared_marg or bool(ties)
        return per_comp_marg, any_shared_marg

    def _build_joint_marginalized_linear(  # noqa: C901
        self,
        comp_nl: dict[str, dict[str, Any]],
        per_comp_marg: dict[str, tuple[str, ...]],
        data: AbstractDatasetContainer,
        linear_priors: dict[str, Any] | None,
    ) -> tuple[
        MarginalizedDist,
        jax.Array,
        list[tuple[str, str | None]],
        dict[str, dict[str, Any]],
    ]:
        """Build one marginalized likelihood spanning all components.

        The likelihood is whatever ``build_marginalized`` returns for the joint
        design matrix, prior and noise.

        Shared linear columns (from ``shared_linear_params``) appear once in
        the joint design matrix spanning all rows.  Per-component unique
        columns appear in a block-diagonal pattern.

        Parameters
        ----------
        comp_nl
            Per-component nonlinear values, with any explicit linear values
            already routed in by ``_route_explicit_linear``.
        per_comp_marg
            Per-component marginalized parameter names.
        data
            Per-component data, indexed by component name.
        linear_priors
            Flat merged linear-prior dict (``"comp.param"`` qualified for
            non-shared params).

        Returns
        -------
            ``(marg_dist, y_joint, global_cols, explicit_by_comp)``.

            ``marg_dist`` is the single joint marginalized-Gaussian likelihood.

            ``y_joint`` is the concatenated residual-subtracted observations.

            ``global_cols`` is the column ordering used for decomposing joint
            samples back into per-component and shared values.  ``owner`` is
            ``None`` for shared columns, else the component name.

            ``explicit_by_comp`` is the explicit (non-marginalized) linear values
            per component, extracted from each component's building blocks.
        """
        # ponytail: the joint conditional draw does not apply ThieleInnesRV's
        # prior (a sampling hook per component would); its per-component path does.
        for comp_name, comp in self.components.items():
            if any(
                isinstance(getattr(h, "parameterization", h), ThieleInnesRV)
                for h in (comp.parameterization, *comp.extensions)
            ):
                msg = (
                    f"Component {comp_name!r} uses ThieleInnesRV, which the joint "
                    "marginalization path (shared or tied linear parameters) does not "
                    "support yet; use StandardRV there."
                )
                raise NotImplementedError(msg)
        shared_set = set(self.shared_linear_params)
        per_comp_lp: dict[str, dict[str, Any] | None] = (
            self._per_component_linear_prior(linear_priors)
            if linear_priors is not None
            else dict.fromkeys(self.component_names)
        )

        # Tied parameters: each column joins its source's column, scaled.  It is
        # built with a placeholder prior (only the column is used) and gets no
        # global slot of its own.
        ties = self._ties(linear_priors)
        tie_columns: dict[
            tuple[str, str], tuple[tuple[str, str | None], jax.Array]
        ] = {}
        for target, (tie, source) in ties.items():
            per_comp_lp[target[0]] = {
                **(per_comp_lp[target[0]] or {}),
                target[1]: dist.Normal(0.0, 1.0),
            }
            owner = None if source[1] in shared_set else source[0]
            tie_columns[target] = (
                (source[1], owner),
                self._tie_scale(tie, target, source, comp_nl, data),
            )

        # --- Step (a): build blocks per component ---
        blocks_by_comp: dict[str, _MargBuildingBlocks] = {}
        for comp_name, comp in self.components.items():
            marg_names = per_comp_marg[comp_name]
            pure_nl, explicit_lin = comp._extract_explicit_linear_values(
                comp_nl[comp_name], marg_names
            )
            blocks_by_comp[comp_name] = comp._build_marg_blocks(
                pure_nl,
                marg_names,
                explicit_lin,
                data[comp_name],
                per_comp_lp[comp_name],
            )

        names_by_comp = {
            comp_name: blocks_by_comp[comp_name].marg_names
            for comp_name in self.components
        }

        # --- Step (b): global column ordering ---
        global_cols: list[tuple[str, str | None]] = []
        seen_shared: set[str] = set()
        for comp_name in self.components:
            for nm in names_by_comp[comp_name]:
                if (comp_name, nm) in tie_columns:
                    continue
                if nm in shared_set:
                    if nm not in seen_shared:
                        global_cols.append((nm, None))
                        seen_shared.add(nm)
                else:
                    global_cols.append((nm, comp_name))

        n_global = len(global_cols)
        col_idx = {(nm, owner): i for i, (nm, owner) in enumerate(global_cols)}

        # --- Step (c): build joint design matrix ---
        total_rows = sum(blocks_by_comp[c].X.shape[0] for c in self.components)
        X_joint = jnp.zeros((total_rows, n_global))
        y_parts: list[jax.Array] = []
        cov_blocks: list[jax.Array] = []
        row_offset = 0
        for comp_name in self.components:
            X_c = blocks_by_comp[comp_name].X
            n_c = X_c.shape[0]
            rows = slice(row_offset, row_offset + n_c)
            tied_here = []
            for local_j, nm in enumerate(names_by_comp[comp_name]):
                if (comp_name, nm) in tie_columns:
                    tied_here.append((local_j, nm))
                    continue
                owner = None if nm in shared_set else comp_name
                X_joint = X_joint.at[rows, col_idx[(nm, owner)]].set(X_c[:, local_j])
            # Added after this component's own columns are set, so a tie to a
            # source in the same component is not overwritten.
            for local_j, nm in tied_here:
                source_col, scale = tie_columns[(comp_name, nm)]
                X_joint = X_joint.at[rows, col_idx[source_col]].add(
                    scale * X_c[:, local_j]
                )
            y_parts.append(blocks_by_comp[comp_name].y)
            cov_blocks.append(blocks_by_comp[comp_name].cov)
            row_offset += n_c
        y_joint = jnp.concatenate(y_parts)

        # --- Step (d): build joint prior ---
        # IMPORTANT: this implementation assumes each component's marginalized
        # linear priors are INDEPENDENT, i.e. every component's resolved prior
        # is diagonal.  Under that assumption the joint prior on the combined
        # linear vector is itself diagonal, and we can read off the joint
        # mean/scale entry-by-entry without ever forming a full covariance
        # matrix or calling ``jnp.linalg.cholesky``.  All current harv
        # parameterizations satisfy this.  If a future component introduces
        # correlated priors, this loop must be rewritten to assemble the full
        # block-structured covariance and Cholesky-factorize it (with a small
        # ridge for PSD safety); see git history before this commit for the
        # previous full-Cholesky construction.
        #
        # Truncation bounds ride along in the same per-slot layout, so a
        # support-constrained prior (e.g. signed SB2 semi-amplitudes) works here
        # unchanged.  Mixtures do not: their components would have to be expanded
        # across the joint slot layout, multiplying between components.
        mu_joint = jnp.zeros(n_global)
        scale_diag_joint = jnp.zeros(n_global)
        low_joint: list[Any] = [-jnp.inf] * n_global
        high_joint: list[Any] = [jnp.inf] * n_global
        low_fin_joint = [False] * n_global
        high_fin_joint = [False] * n_global
        filled: set[int] = set()  # global indices already assigned (for shared cols)
        for comp_name in self.components:
            nms = names_by_comp[comp_name]
            prior_c = blocks_by_comp[comp_name].prior
            if prior_c.n_components > 1:
                msg = (
                    f"Component {comp_name!r} has a Gaussian-mixture linear prior. "
                    "Mixture linear priors are not supported on the joint "
                    "marginalization path, which shared linear parameters and tied "
                    "parameters (including for_rv_and_astrometry's default RV tie) "
                    "require; use non-mixture priors there, or untie by giving the "
                    "tied parameter a prior of its own."
                )
                raise NotImplementedError(msg)
            for local_j, nm in enumerate(nms):
                if (comp_name, nm) in tie_columns:
                    continue
                owner = None if nm in shared_set else comp_name
                gj = col_idx[(nm, owner)]
                # Shared global slots are populated by the FIRST component
                # that owns them; validation guarantees later components have
                # an identical prior, so subsequent visits are no-ops.
                if gj in filled:
                    continue
                mu_joint = mu_joint.at[gj].set(prior_c.loc[0, local_j])
                scale_diag_joint = scale_diag_joint.at[gj].set(
                    prior_c.scale[0, local_j]
                )
                low_joint[gj] = prior_c.low[local_j]
                high_joint[gj] = prior_c.high[local_j]
                low_fin_joint[gj] = prior_c.low_finite[local_j]
                high_fin_joint[gj] = prior_c.high_finite[local_j]
                filled.add(gj)

        prior_joint = ResolvedLinearPrior(
            loc=mu_joint[None],
            scale=scale_diag_joint[None],
            ln_weights=jnp.zeros(1),
            low=jnp.stack([jnp.asarray(v) for v in low_joint]),
            high=jnp.stack([jnp.asarray(v) for v in high_joint]),
            low_finite=tuple(low_fin_joint),
            high_finite=tuple(high_fin_joint),
            names=tuple(nm for nm, _ in global_cols),
        )

        # --- Step (e): build joint data distribution ---
        if all(c.ndim == 1 for c in cov_blocks):
            diag_joint = jnp.concatenate(cov_blocks)
            data_dist_joint: dist.Distribution = dist.Normal(
                jnp.zeros(total_rows), jnp.sqrt(diag_joint)
            )
        else:
            full_blocks = [c if c.ndim == 2 else jnp.diag(c) for c in cov_blocks]
            cov_joint = jax.scipy.linalg.block_diag(*full_blocks)
            data_dist_joint = dist.MultivariateNormal(
                loc=jnp.zeros(total_rows), covariance_matrix=cov_joint
            )

        marg_dist = build_marginalized(X_joint, prior_joint, data_dist_joint)

        explicit_by_comp = {
            comp_name: dict(blocks_by_comp[comp_name].explicit_linear)
            for comp_name in self.components
        }
        return marg_dist, y_joint, global_cols, explicit_by_comp

    def log_prob(
        self,
        nonlinear_values: dict[str, Any],
        data: AbstractDatasetContainer,
        *,
        linear_priors: dict[str, Any] | None = None,
        marginalized_names: tuple[str, ...] | None = None,
        upper_bound: bool = False,
    ) -> jax.Array:
        """Compute the joint log-likelihood.

        When ``shared_linear_params`` contains names that are being analytically
        marginalized, a single joint marginalized likelihood is built spanning all
        components (the *joint path*).  Otherwise the per-component log-likelihoods are
        summed as before.

        Parameters
        ----------
        nonlinear_values
            Flat dict of parameter values. Shared orbital params use bare names
            (``"period"``, ``"eccentricity"``, etc.). Component-specific nonlinear
            params use ``"component.param"`` convention (e.g. ``"rv.jitter"``).
        data
            Per-component data, indexed by component name.
        linear_priors
            Flat merged linear-prior dict. ``None`` is explicit evaluation at the
            linear values in ``nonlinear_values``, with default ties applied
            (spec §Three ``log_prob`` calling conventions).
        marginalized_names
            Optional linear parameter names to marginalize. Component-qualified names
            are accepted (e.g. ``"rv.parallax"`` or just ``"parallax"`` if unambiguous).
        upper_bound
            Return a cheap upper bound on the log-likelihood instead, as
            :meth:`AbstractComponentModel.log_prob` does.

        Returns
        -------
            Scalar log-likelihood.
        """
        linear_priors = self._merged_linear_priors(linear_priors)
        shared_nl = self._shared_param_names()
        per_comp_nl = self._per_component_nonlinear_names()
        comp_nl = _split_nl_values(
            nonlinear_values, shared_nl, self.component_names, per_comp_nl
        )
        if linear_priors is None:
            # Explicit evaluation: nothing is marginalized, every given value is
            # routed (shared ones to each component), default ties applied. Names
            # the caller asked to marginalize reach each component, which ignores
            # them unless its exact prior needs priors (spec §Three log_prob
            # calling conventions).
            self._route_explicit_linear(nonlinear_values, comp_nl, {})
            self._apply_default_ties(comp_nl, data)
            asked = self._resolve_component_marginalized_names(marginalized_names)
            return jnp.sum(
                jnp.stack(
                    [
                        comp.log_prob(
                            comp_nl[name],
                            data[name],
                            marginalized_names=(asked or {}).get(name, ()),
                        )
                        for name, comp in self.components.items()
                    ]
                )
            )
        per_comp_lp = self._per_component_linear_prior(linear_priors)
        per_comp_marg, any_shared_marg = self._resolve_marginalization(
            marginalized_names, linear_priors
        )
        self._route_explicit_linear(nonlinear_values, comp_nl, per_comp_marg)

        if any_shared_marg:
            # Joint path: a single marginalized likelihood spanning all components,
            # with shared linear columns merged.  Required when at least one
            # ``shared_linear_params`` entry is being analytically marginalized
            # so its prior is integrated *once* (not once per component).
            marg_dist, y_joint, global_cols, _ = self._build_joint_marginalized_linear(
                comp_nl, per_comp_marg, data, linear_priors
            )
            return self._joint_log_prob(
                marg_dist, y_joint, global_cols, upper_bound=upper_bound
            )

        # Per-component sum path: each component marginalizes its own linear
        # params independently and we sum the resulting log-likelihoods.  This
        # is the correct behaviour whenever no shared linear param is being
        # marginalized (including the common case of an unshared joint model).
        ln_probs = [
            comp.log_prob(
                comp_nl[name],
                data[name],
                linear_priors=per_comp_lp[name],
                marginalized_names=per_comp_marg[name],
                upper_bound=upper_bound,
            )
            for name, comp in self.components.items()
        ]
        return jnp.sum(jnp.stack(ln_probs))

    def corrected_block_correlation(
        self,
        nonlinear_values: dict[str, Any],
        data: AbstractDatasetContainer,
        *,
        linear_priors: dict[str, Any],
        marginalized_names: tuple[str, ...] | None = None,
    ) -> jax.Array:
        """Largest posterior correlation between two corrected linear blocks.

        As :meth:`AbstractComponentModel.corrected_block_correlation`: from the joint
        posterior when shared or tied linear parameters are marginalized, else the
        largest of the components'.
        """
        priors = self._merged_linear_priors(linear_priors) or {}
        comp_nl = _split_nl_values(
            nonlinear_values,
            self._shared_param_names(),
            self.component_names,
            self._per_component_nonlinear_names(),
        )
        per_comp_marg, joint_path = self._resolve_marginalization(
            marginalized_names, priors
        )
        self._route_explicit_linear(nonlinear_values, comp_nl, per_comp_marg)
        if joint_path:
            marg_dist, y_joint, global_cols, _ = self._build_joint_marginalized_linear(
                comp_nl, per_comp_marg, data, priors
            )
            return _max_block_correlation(
                self._correctors(marg_dist, marg_dist.conditional(y_joint), global_cols)
            )
        per_comp_lp = self._per_component_linear_prior(priors)
        rho = [
            comp.corrected_block_correlation(
                comp_nl[name],
                data[name],
                linear_priors=per_comp_lp[name] or {},
                marginalized_names=per_comp_marg[name],
            )
            for name, comp in self.components.items()
        ]
        return jnp.max(jnp.stack(rho))

    def sample_conditional_linear(
        self,
        nonlinear_values: dict[str, Any],
        data: AbstractDatasetContainer,
        *,
        key: jax.Array,
        linear_priors: dict[str, Any] | None = None,
        marginalized_names: tuple[str, ...] | None = None,
        use_mean: bool = False,
    ) -> "dict[str, Any]":
        """Sample conditional linear params for each component.

        When ``shared_linear_params`` are jointly marginalized, shared
        parameters appear at the top level of the returned dict (with bare
        names) rather than inside per-component sub-dicts.

        Parameters
        ----------
        nonlinear_values
            Flat parameter values dict.
        key
            JAX PRNG key.
        data
            Per-component data, indexed by component name.
        linear_priors
            Flat merged linear-prior dict.
        marginalized_names
            Optional linear parameter names to marginalize.
        use_mean
            When ``True``, return the conditional posterior mean for the
            marginalized linear parameters instead of a random draw. For a
            Gaussian conditional this is also the conditional MAP. Default
            ``False``.

        Returns
        -------
            Sampled parameter values. The structure depends on the path:

            - *Default path* (no shared marginalization): ``dict[comp_name,
              dict[param_name, array]]``.
            - *Joint path* (shared marginalization): mixed dict where shared
              params are top-level and per-component params are in sub-dicts
              keyed by component name.
        """
        linear_priors = self._merged_linear_priors(linear_priors)
        per_comp_lp: dict[str, dict[str, Any] | None] = (
            self._per_component_linear_prior(linear_priors)
            if linear_priors is not None
            else dict.fromkeys(self.component_names)
        )
        shared_nl = self._shared_param_names()
        per_comp_nl = self._per_component_nonlinear_names()
        per_comp_marg, any_shared_marg = self._resolve_marginalization(
            marginalized_names, linear_priors
        )

        comp_nl = _split_nl_values(
            nonlinear_values, shared_nl, self.component_names, per_comp_nl
        )
        self._route_explicit_linear(nonlinear_values, comp_nl, per_comp_marg)

        if any_shared_marg:
            # Joint path: sample from one big conditional posterior over all
            # marginalized linear params, then de-multiplex into a dict whose
            # shared entries sit at the top level (bare name) and whose
            # per-component entries sit in sub-dicts keyed by component name.
            marg_dist, y_joint, global_cols, explicit_by_comp = (
                self._build_joint_marginalized_linear(
                    comp_nl, per_comp_marg, data, linear_priors
                )
            )
            cond = marg_dist.conditional(y_joint)
            samples_flat = cond.mean if use_mean else cond.sample(key)
            if self._correcting_hooks():
                samples_flat = _corrected_draw(
                    self._correctors(marg_dist, cond, global_cols),
                    key,
                    samples_flat,
                    use_mean=use_mean,
                )

            out: dict[str, Any] = {}
            for (nm, owner), val in zip(global_cols, samples_flat, strict=True):
                if owner is None:
                    out[nm] = val
                else:
                    out.setdefault(owner, {})[nm] = val

            # Explicit (non-marginalized) linear values were already routed
            # into ``comp_nl`` above; surface them in the per-component
            # sub-dicts so consumers see the full per-component linear set.
            for comp_name, explicit_lin in explicit_by_comp.items():
                for nm, val in explicit_lin.items():
                    if nm in self.shared_linear_params:
                        out[nm] = val
                    else:
                        out.setdefault(comp_name, {})[nm] = val

            for target, (tie, source) in self._ties(linear_priors).items():
                source_value = (
                    out[source[1]]
                    if source[1] in self.shared_linear_params
                    else out[source[0]][source[1]]
                )
                out.setdefault(target[0], {})[target[1]] = (
                    self._tie_scale(tie, target, source, comp_nl, data) * source_value
                )

            return out

        # Per-component path: each component samples its own linear posterior
        # independently.  Result is the standard nested
        # ``dict[comp_name, dict[param_name, array]]``.
        results: dict[str, dict[str, jax.Array]] = {}
        for name, comp in self.components.items():
            key, subkey = jax.random.split(key)
            results[name] = comp.sample_conditional_linear(
                comp_nl[name],
                data[name],
                key=subkey,
                linear_priors=per_comp_lp[name],
                marginalized_names=per_comp_marg[name],
                use_mean=use_mean,
            )
        return results

    def numpyro_model(
        self,
        nonlinear_priors: dict[str, NonlinearPriorDist],
        data: AbstractDatasetContainer,
        linear_priors: dict[str, Any] | None,
        *,
        marginalized: bool = True,
        marginalized_names: tuple[str, ...] | None = None,
    ) -> Callable[[], None]:
        """Build a numpyro model for MCMC sampling of the joint model.

        Parameters
        ----------
        nonlinear_priors
            Prior distributions for all nonlinear parameters. Shared orbital
            params use bare names. Component-specific params use
            ``"component.param"`` convention.
        data
            Per-component data, indexed by component name.
        linear_priors
            Flat merged linear-prior dict.
        marginalized
            If ``True`` (default), linear parameters are marginalized
            per-component. If ``False``, all parameters are sampled
            explicitly.
        marginalized_names
            Optional linear parameter names to marginalize when
            ``marginalized=True``. Component-qualified names are accepted.

        Returns
        -------
            A numpyro model function suitable for use with a sampler.
        """
        linear_priors = self._merged_linear_priors(linear_priors)
        if not marginalized and marginalized_names is not None:
            msg = "marginalized_names cannot be set when marginalized=False"
            raise ValueError(msg)
        if not marginalized and self._ties(linear_priors):
            msg = (
                "Tied linear parameters need marginalized=True: a tie folds into "
                "its source's column of the marginalized Gaussian."
            )
            raise NotImplementedError(msg)
        if marginalized:
            return _without_validation(
                self._build_marginalized_numpyro(
                    nonlinear_priors,
                    data,
                    linear_priors,
                    marginalized_names=marginalized_names,
                )
            )
        for comp in self.components.values():
            comp._require_amplitudes_marginalized(())
        return _without_validation(
            self._build_full_numpyro(nonlinear_priors, data, linear_priors)
        )

    def _build_marginalized_numpyro(  # noqa: C901
        self,
        nonlinear_priors: dict[str, NonlinearPriorDist],
        data: AbstractDatasetContainer,
        linear_priors: dict[str, Any] | None,
        *,
        marginalized_names: tuple[str, ...] | None = None,
    ) -> Callable[[], None]:
        """Build a marginalized numpyro model for the joint model."""
        for comp in self.components.values():
            comp._require_linear_priors(linear_priors)
        joint = self
        shared = self._shared_param_names()
        per_comp_nl = self._per_component_nonlinear_names()
        per_comp_lp: dict[str, dict[str, Any] | None] = (
            self._per_component_linear_prior(linear_priors)
            if linear_priors is not None
            else dict.fromkeys(self.component_names)
        )
        per_comp_marginalized_names, any_shared_marg = self._resolve_marginalization(
            marginalized_names, linear_priors
        )
        # At build time, not only when the model is traced (log_prob checks again
        # on the set actually built).
        for comp_name, comp in self.components.items():
            comp._require_amplitudes_marginalized(
                per_comp_marginalized_names[comp_name]
            )

        # Identify shared linear params that are explicitly sampled (non-Gaussian
        # prior).  These must be sampled exactly *once* at the top of the model
        # and copied to every component, rather than re-sampled per component.
        shared_lin_set = set(self.shared_linear_params)
        shared_explicit_lin: set[str] = set()
        if shared_lin_set and linear_priors is not None:
            pinned_shared = pinned_linear_names(linear_priors)
            for nm in shared_lin_set:
                if nm in linear_priors and _needs_explicit_sampling(
                    linear_priors[nm], name=nm, pinned_names=pinned_shared
                ):
                    shared_explicit_lin.add(nm)

        # Pre-classify each component's *non-shared* explicit-linear priors into
        # "direct" (plain Distribution / QuantityDistribution) and "callable"
        # (e.g. PeriodDependentKPrior).  Direct priors are sampled first so
        # callable priors can reference their values via ``extra_values``.
        _comp_explicit_direct_lp: dict[str, dict[str, Any]] = {}
        _comp_explicit_callable_lp: dict[str, dict[str, Any]] = {}
        _comp_param_units: dict[str, dict[str, str]] = {}
        for comp_name, comp in self.components.items():
            lp = per_comp_lp[comp_name] or {}
            requested_marg = set(per_comp_marginalized_names[comp_name])
            explicit_lp = {
                name: prior_dist
                for name, prior_dist in lp.items()
                if name not in requested_marg and name not in shared_explicit_lin
            }
            _comp_explicit_direct_lp[comp_name] = {
                n: p for n, p in explicit_lp.items() if not _is_callable_prior(p)
            }
            _comp_explicit_callable_lp[comp_name] = {
                n: p for n, p in explicit_lp.items() if _is_callable_prior(p)
            }
            _comp_param_units[comp_name] = comp._linear_param_units(data[comp_name])

        # Same direct/callable split for the shared explicit-linear priors.
        _shared_explicit_direct_lp: dict[str, Any] = {}
        _shared_explicit_callable_lp: dict[str, Any] = {}
        _shared_param_units: dict[str, str] = {}
        if shared_explicit_lin and linear_priors is not None:
            pu = self._shared_linear_units(data)
            for nm in shared_explicit_lin:
                p = linear_priors[nm]
                _shared_param_units[nm] = pu.get(nm, "")
                if not _is_callable_prior(p):
                    _shared_explicit_direct_lp[nm] = p
                else:
                    _shared_explicit_callable_lp[nm] = p

        base_names = joint._base_nonlinear_names()

        def model_fn() -> None:
            # 1. Sample nonlinear params.
            values = _sample_nonlinear_params(nonlinear_priors)

            # Re-attach units to shared QD priors so callable linear priors can
            # consume them (downstream resolvers expect Q-wrapped values).
            nonlinear_values = dict(values)
            for name, d in nonlinear_priors.items():
                unit = _nonlinear_unit(d, name)
                # Extensions (e.g. a shared mu_r) take raw values.
                if (
                    unit is not None
                    and name in base_names
                    and (name in shared or "." in name)
                ):
                    nonlinear_values[name] = Q(values[name], unit)

            # 2. Sample shared explicit-linear priors ONCE.  Direct priors first
            #    so callable shared priors that depend on them can read the
            #    sampled values out of ``nonlinear_values``.
            for name, p in _shared_explicit_direct_lp.items():
                nonlinear_values[name] = _sample_explicit_linear_prior(
                    name, p, _shared_param_units.get(name, ""), nonlinear_values
                )
            for name, p in _shared_explicit_callable_lp.items():
                nonlinear_values[name] = _sample_explicit_linear_prior(
                    name, p, _shared_param_units.get(name, ""), nonlinear_values
                )

            # 3. Sample per-component explicit-linear priors.  Direct first,
            #    then callable; the per-component ``explicit_linear_q``
            #    feeds Q-wrapped values to callable resolvers that need units.
            for comp_name in joint.component_names:
                pu = _comp_param_units[comp_name]
                explicit_linear_q: dict[str, Any] = {}
                for name, p in _comp_explicit_direct_lp[comp_name].items():
                    target_u = pu.get(name, "")
                    raw = _sample_explicit_linear_prior(
                        name,
                        p,
                        target_u,
                        nonlinear_values,
                        site_name=f"{comp_name}.{name}",
                        parameterization=joint.components[comp_name].parameterization,
                    )
                    nonlinear_values[f"{comp_name}.{name}"] = raw
                    explicit_linear_q[name] = Q(raw, target_u) if target_u else raw
                for name, p in _comp_explicit_callable_lp[comp_name].items():
                    target_u = pu.get(name, "")
                    raw = _sample_explicit_linear_prior(
                        name,
                        p,
                        target_u,
                        nonlinear_values,
                        extra_values=explicit_linear_q,
                        site_name=f"{comp_name}.{name}",
                        parameterization=joint.components[comp_name].parameterization,
                    )
                    nonlinear_values[f"{comp_name}.{name}"] = raw
                    explicit_linear_q[name] = Q(raw, target_u) if target_u else raw

            # 4. Split nonlinear_values per component and route explicit-linear values.
            comp_nl = _split_nl_values(
                nonlinear_values, shared, joint.component_names, per_comp_nl
            )
            joint._route_explicit_linear(
                nonlinear_values, comp_nl, per_comp_marginalized_names
            )

            # 5. Compute the marginalized log-likelihood.
            if any_shared_marg:
                # Joint path: a single marginalized likelihood spanning all
                # components — required so each shared linear prior is
                # integrated once, not once per component.
                marg_dist, y_joint, global_cols, _ = (
                    joint._build_joint_marginalized_linear(
                        comp_nl, per_comp_marginalized_names, data, linear_priors
                    )
                )
                ln_lik = joint._joint_log_prob(marg_dist, y_joint, global_cols)
            else:
                # Per-component sum: each component's marginalization is
                # independent, so the log-likelihoods simply add.
                ln_lik = jnp.zeros(())
                for comp_name, comp in joint.components.items():
                    ln_lik = ln_lik + comp.log_prob(
                        comp_nl[comp_name],
                        data[comp_name],
                        linear_priors=per_comp_lp[comp_name],
                        marginalized_names=per_comp_marginalized_names[comp_name],
                    )
            numpyro.factor("ln_lik", ln_lik)

        return model_fn

    def _build_full_numpyro(  # noqa: C901
        self,
        nonlinear_priors: dict[str, NonlinearPriorDist],
        data: AbstractDatasetContainer,
        linear_priors: dict[str, Any] | None,
    ) -> Callable[[], None]:
        """Build a full (non-marginalized) numpyro model for the joint model.

        Both nonlinear and linear parameters are sampled, each linear parameter
        as its own site. Per-component priors are independent, so a single joint
        site would carry a diagonal covariance and be the same distribution; one
        site each is that distribution without the machinery, and it accepts
        every prior family :func:`_sample_explicit_linear_prior` handles rather
        than only the untruncated single Gaussians one ``MultivariateNormal``
        can express.
        """
        joint = self
        shared = self._shared_param_names()
        per_comp_nl = self._per_component_nonlinear_names()
        per_comp_lp: dict[str, dict[str, Any] | None] = (
            self._per_component_linear_prior(linear_priors)
            if linear_priors is not None
            else dict.fromkeys(self.component_names)
        )

        _comp_lp: dict[str, dict[str, Any]] = {}
        _comp_param_units: dict[str, dict[str, str]] = {}
        for comp_name, comp in self.components.items():
            lp = per_comp_lp[comp_name]
            if lp is None:
                msg = (
                    f"Cannot build full numpyro model: component {comp_name!r} "
                    "has no linear_priors"
                )
                raise ValueError(msg)
            _comp_lp[comp_name] = lp
            _comp_param_units[comp_name] = comp._linear_param_units(data[comp_name])

        # Build the ordered slot list.  Each slot is
        # ``(site_name, comp_name, base_name)``:
        #
        # * Names in ``shared_linear_params`` appear ONCE with ``site_name ==
        #   base_name``, owned by the first component that declares them: only
        #   that one has the unit and the nonlinear values its prior reads.
        #   Validation in ``__check_init__`` guarantees identical priors
        #   across components, so picking the first owner is well-defined.
        # * Names that are NOT shared appear once per owning component with
        #   ``site_name == f"{comp_name}.{base_name}"``.  This is essential
        #   when the same bare linear name (e.g. ``rv_semiamp`` for SB2) is
        #   present in multiple components: without qualified site names
        #   numpyro raises a duplicate-site error and the per-component
        #   posteriors collapse onto whichever owner happened to be visited
        #   last.
        shared_lin_set = set(self.shared_linear_params)

        def _build_slots(
            per_comp_lp_: dict[str, dict[str, Any]],
        ) -> list[tuple[str, str, str]]:
            slots: list[tuple[str, str, str]] = []
            seen_shared: set[str] = set()
            for comp_name in joint.component_names:
                for base in per_comp_lp_[comp_name]:
                    if base in shared_lin_set:
                        declared = base in _comp_param_units[comp_name]
                        if base in seen_shared or not declared:
                            continue
                        seen_shared.add(base)
                        slots.append((base, comp_name, base))
                    else:
                        slots.append((f"{comp_name}.{base}", comp_name, base))
            return slots

        # Plain priors before callables, so a callable sees the values it
        # declares in ``requires``. ``sorted`` is stable, so plain comes first.
        _slots = sorted(
            _build_slots(_comp_lp),
            key=lambda slot: _is_callable_prior(_comp_lp[slot[1]][slot[2]]),
        )

        base_names = joint._base_nonlinear_names()

        def model_fn() -> None:
            # Sample all nonlinear params
            values = _sample_nonlinear_params(nonlinear_priors)

            # Wrap shared QD priors in Quantity
            nonlinear_values: dict[str, Any] = dict(values)
            for name, d in nonlinear_priors.items():
                unit = _nonlinear_unit(d, name)
                # Extensions (e.g. a shared mu_r) take raw values.
                if (
                    unit is not None
                    and name in base_names
                    and (name in shared or "." in name)
                ):
                    nonlinear_values[name] = Q(values[name], unit)

            # Split per component
            comp_nl = _split_nl_values(
                nonlinear_values, shared, joint.component_names, per_comp_nl
            )

            # Per-component view of linear values, used both to feed callable
            # Gaussian priors and to assemble each component's log-prob input.
            # Shared linear values are mirrored into every component's entry so
            # callable priors can read them under their bare parameter name.
            linear_by_comp: dict[str, dict[str, jax.Array]] = {
                c: {} for c in joint.component_names
            }
            # The same draws, ``Q``-wrapped, for callable priors to read: they
            # are written against unit-aware values (see the
            # ``LinearPriorCallable`` contract).
            linear_q_by_comp: dict[str, dict[str, Any]] = {
                c: {} for c in joint.component_names
            }

            def _record(
                cname: str, base: str, value: jax.Array, *, is_shared: bool
            ) -> None:
                unit = _comp_param_units[cname].get(base, "")
                as_q = Q(value, unit) if unit else value
                targets = joint.component_names if is_shared else (cname,)
                for c in targets:
                    linear_by_comp[c][base] = value
                    linear_q_by_comp[c][base] = as_q

            for site_name, cname, base in _slots:
                if base in shared_lin_set and base in linear_by_comp[cname]:
                    continue  # a shared parameter is drawn once, by its owner
                raw = _sample_explicit_linear_prior(
                    base,
                    _comp_lp[cname][base],
                    _comp_param_units[cname].get(base, ""),
                    comp_nl[cname],
                    extra_values=linear_q_by_comp[cname],
                    site_name=site_name,
                    parameterization=joint.components[cname].parameterization,
                )
                _record(cname, base, jnp.asarray(raw), is_shared=base in shared_lin_set)

            # Evaluate explicit log-likelihood per component
            ln_lik = jnp.zeros(())
            for comp_name, comp in joint.components.items():
                comp_linear = {
                    n: linear_by_comp[comp_name][n]
                    for n in comp._all_linear_names()
                    if n in linear_by_comp[comp_name]
                }
                ln_lik = ln_lik + comp._log_prob_explicit(
                    comp_nl[comp_name], comp_linear, data[comp_name]
                )

            numpyro.factor("ln_lik", ln_lik)

        return model_fn
