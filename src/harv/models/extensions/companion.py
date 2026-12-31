"""One more Keplerian companion in a model, as an extension."""

__all__ = ("KeplerianCompanion",)

import dataclasses
from typing import TYPE_CHECKING, Any, cast, final

import equinox as eqx
import jax
import numpyro.distributions as dist
import quaxed.numpy as jnp
from unxt.quantity import AllowValue, ustrip

from harv.models._helpers import _is_callable_prior, _true_anomaly_at_data
from harv.models.extensions.base import AbstractExtension, ParamInfo
from harv.models.parameterizations.base import AbstractParameterization
from harv.models.parameterizations.gaia import (
    AugmentedThieleInnesAstrometry,
    StandardAstrometry,
    ThieleInnesAstrometry,
)
from harv.models.parameterizations.rv import StandardRV, ThieleInnesRV
from harv.models.priors.callables import (
    MixtureScaledSemiMajorAxisPrior,
    PeriodDependentKPrior,
    PeriodDependentSemiMajorAxisPrior,
)
from harv.models.ties import _BACKGROUND

if TYPE_CHECKING:
    from harv.models.parameterizations.base import LinearPosterior

_RV_COMPANIONS = (ThieleInnesRV, StandardRV)
_ALONG_SCAN_COMPANIONS = (
    ThieleInnesAstrometry,
    AugmentedThieleInnesAstrometry,
    StandardAstrometry,
)


def _check_companions(
    extensions: tuple[AbstractExtension, ...],
    allowed: tuple[type[AbstractParameterization], ...],
    model: str,
) -> None:
    """Raise on a companion the model cannot take, or two with one name.

    Two companions of one name would silently merge: one set of priors, twice the
    columns.
    """
    companions = [e for e in extensions if isinstance(e, KeplerianCompanion)]
    if not all(isinstance(e.parameterization, allowed) for e in companions):
        needs = " or ".join(cls.__name__ for cls in allowed)
        msg = f"A KeplerianCompanion on {model} needs {needs}."
        raise TypeError(msg)
    names = [e.name for e in companions]
    if len(set(names)) < len(names):
        msg = f"KeplerianCompanion extensions need unique names, got {names}."
        raise ValueError(msg)


def _suffixed(prior: Any, suffix: str) -> Any:
    """``prior`` reading the companion's orbit; ``None`` if it cannot be redirected."""
    if isinstance(prior, PeriodDependentKPrior | PeriodDependentSemiMajorAxisPrior):
        return dataclasses.replace(prior, suffix=suffix)
    if isinstance(prior, MixtureScaledSemiMajorAxisPrior):
        return dataclasses.replace(prior, base=_suffixed(prior.base, suffix))
    return None


@final
class KeplerianCompanion(AbstractExtension):
    """One more Keplerian companion (spec §`KeplerianCompanion`).

    Adds the wrapped parameterization's parameters with the suffix ``_<name>``,
    except its background linear parameters (``v_sys``; ``ra0``, ``dec0``, ``pmra``,
    ``pmdec``, ``parallax``), which the model already has. The design-matrix columns
    are the wrapped parameterization's orbit columns, from the same Kepler solve the
    model uses, so the model predicts the sum of its own orbit and this one. The
    exact amplitude prior of the wrapped parameterization applies to the companion
    too, through the prior-correction hooks. Those corrections are factorized across
    orbits, an approximation when the orbits are correlated;
    :class:`AugmentedThieleInnesAstrometry` needs none, so it is exact.

    Parameters
    ----------
    parameterization
        The companion's own parameterization: :class:`ThieleInnesAstrometry`,
        :class:`AugmentedThieleInnesAstrometry` or
        :class:`StandardAstrometry` for along-scan data, :class:`ThieleInnesRV` or
        :class:`StandardRV` for RVs. The standard ones can be tied across RVs and
        astrometry (:meth:`~harv.models.JointModel.for_rv_and_astrometry`).
    name
        Short identifier, letters and digits only (e.g. ``"b"``).

    Examples
    --------
    >>> from harv.models.extensions import KeplerianCompanion
    >>> from harv.models.parameterizations import ThieleInnesAstrometry
    >>> ext = KeplerianCompanion(ThieleInnesAstrometry(), name="b")
    >>> [p.name for p in ext.extra_params() if not p.linear]
    ['period_b', 'eccentricity_b', 'phase_peri_b']
    >>> [p.name for p in ext.extra_params() if p.linear]
    ['ti_A_b', 'ti_B_b', 'ti_F_b', 'ti_G_b']
    """

    # Annotated with the base class so that __check_init__ gives the error.
    parameterization: AbstractParameterization
    name: str = eqx.field(static=True)

    def __check_init__(self) -> None:
        if not isinstance(
            self.parameterization, _ALONG_SCAN_COMPANIONS + _RV_COMPANIONS
        ):
            msg = (
                "KeplerianCompanion supports ThieleInnesAstrometry, "
                "AugmentedThieleInnesAstrometry, StandardAstrometry, "
                "ThieleInnesRV and StandardRV; got "
                f"{type(self.parameterization).__name__}."
            )
            raise TypeError(msg)
        if not (self.name.isascii() and self.name.isalnum()):
            msg = (
                f"KeplerianCompanion name must be letters and digits only, got "
                f"{self.name!r}."
            )
            raise ValueError(msg)

    @property
    def suffix(self) -> str:
        """``"_<name>"``, appended to every parameter name of the companion."""
        return f"_{self.name}"

    def _own_params(self) -> tuple[ParamInfo, ...]:
        """The wrapped parameters, background linear ones dropped (unsuffixed)."""
        return tuple(
            p for p in self.parameterization.params() if p.name not in _BACKGROUND
        )

    def extra_params(self) -> tuple[ParamInfo, ...]:
        """The companion's parameters, suffixed; units as the wrapped ones'."""
        return tuple(
            ParamInfo(p.name + self.suffix, p.unit, p.linear)
            for p in self._own_params()
        )

    def nonlinear_names(self) -> frozenset[str]:
        """Suffixed nonlinear names: orbit parameters, unit-wrapped like the model's."""
        return frozenset(p.name for p in self.extra_params() if not p.linear)

    def modify_design_matrix(
        self, X: jax.Array, data: Any, nonlinear_values: dict[str, Any]
    ) -> jax.Array:
        """Append the companion's orbit columns."""
        nl = {
            p.name: nonlinear_values[p.name + self.suffix]
            for p in self.parameterization.nonlinear_params()
        }
        sin_f, cos_f = _true_anomaly_at_data(
            nl["period"], nl["phase_peri"], nl["eccentricity"], data
        )
        # The design matrix reads angles and dimensionless values (never the period).
        stripped = {
            p.name: ustrip(AllowValue, "rad" if p.unit == "angle" else "", nl[p.name])
            for p in self.parameterization.nonlinear_params()
            if p.unit != "time"
        }
        if isinstance(self.parameterization, _RV_COMPANIONS):
            cols = self.parameterization.design_matrix(sin_f, cos_f, stripped)
        else:
            psi = jnp.asarray(ustrip("rad", data.scan_angle))
            # The background columns (dt, parallax factor) are dropped below.
            zeros = jnp.zeros_like(psi)
            # Any: the along-scan classes share this signature, not a base class.
            cols = cast("Any", self.parameterization).design_matrix(
                sin_f, cos_f, zeros, jnp.sin(psi), jnp.cos(psi), zeros, stripped
            )
        keep = [
            i
            for i, p in enumerate(self.parameterization.linear_params())
            if p.name not in _BACKGROUND
        ]
        cols = jnp.asarray(ustrip(AllowValue, "", cols))
        return jnp.concatenate([X, cols[:, jnp.array(keep)]], axis=-1)

    # Prior correction: delegate to the wrapped parameterization, unsuffixed.

    def _local(self, posterior: "LinearPosterior") -> "LinearPosterior":
        """``posterior`` as the wrapped parameterization sees it.

        Own names lose the suffix; every other name gets a ``"~"`` so that the
        model's own constants (also ``ti_A``, ...) are not mistaken for ours.
        """
        own = {p.name + self.suffix: p.name for p in self._own_params() if p.linear}
        return posterior._replace(
            names=tuple(own.get(n, f"{n}~") for n in posterior.names)
        )

    @property
    def applies_linear_prior_correction(self) -> bool:
        """As the wrapped parameterization's."""
        return self.parameterization.applies_linear_prior_correction

    def linear_log_prior_correction(
        self, posterior: "LinearPosterior"
    ) -> jax.Array | None:
        """The wrapped parameterization's correction for this companion's block."""
        return self.parameterization.linear_log_prior_correction(self._local(posterior))

    def linear_log_prior_correction_bound(
        self, posterior: "LinearPosterior"
    ) -> jax.Array | None:
        """The wrapped parameterization's bound for this companion's block."""
        return self.parameterization.linear_log_prior_correction_bound(
            self._local(posterior)
        )

    def sample_linear_posterior(
        self,
        posterior: "LinearPosterior",
        key: jax.Array,
        conditional_draw: jax.Array,
        *,
        use_mean: bool = False,
    ) -> jax.Array | None:
        """The wrapped parameterization's draw for this companion's block."""
        return self.parameterization.sample_linear_posterior(
            self._local(posterior), key, conditional_draw, use_mean=use_mean
        )

    def _required_marginalized(self) -> tuple[tuple[str, ...], str]:
        names, msg = self.parameterization._required_marginalized()
        if not names:
            return (), ""
        suffixed = tuple(n + self.suffix for n in names)
        return suffixed, f"KeplerianCompanion {self.name!r} ({suffixed}): {msg}"

    def default_prior(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """``(extension_priors, linear_priors)`` for the companion, suffixed.

        Calls the wrapped parameterization's ``default_prior(**kwargs)`` (unsuffixed
        names and its scale arguments) and keeps the nonlinear priors and the
        non-background linear ones. The period-dependent callables read
        ``period_<name>`` and ``eccentricity_<name>``; ``parallax`` stays bare.
        Background scale arguments are not needed. Any other callable prior that
        reads the companion's orbit, or does not declare what it reads (``requires``),
        raises ``TypeError``: it would read the model's orbit.

        Examples
        --------
        >>> from unxt import Q
        >>> from harv.models.extensions import KeplerianCompanion
        >>> from harv.models.parameterizations import ThieleInnesRV
        >>> ext = KeplerianCompanion(ThieleInnesRV(), name="c")
        >>> ext_priors, lin_priors = ext.default_prior(
        ...     period_min=Q(10.0, "day"), period_max=Q(1e4, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ... )
        >>> sorted(ext_priors), sorted(lin_priors)
        (['eccentricity_c', 'period_c', 'phase_peri_c'], ['rv_kcosw_c', 'rv_ksinw_c'])
        >>> lin_priors["rv_kcosw_c"].requires
        ('period_c', 'eccentricity_c')
        """
        background = [
            p.name for p in self.parameterization.params() if p.name in _BACKGROUND
        ]
        placeholders = {
            n: dist.Delta(0.0)
            for n in background
            if n not in kwargs and _BACKGROUND[n] not in kwargs
        }
        prior = self.parameterization.default_prior(**placeholders, **kwargs)
        if prior.extension_priors:
            msg = (
                "KeplerianCompanion.default_prior takes the companion's own "
                f"parameters only; got {sorted(prior.extension_priors)}."
            )
            raise TypeError(msg)
        own = {p.name for p in self._own_params()}
        linear = {}
        for n, d in prior.linear_priors.items():
            redirected = _suffixed(d, self.suffix)
            if (
                n in own
                and _is_callable_prior(d)
                and redirected is None
                and not hasattr(d, "requires")
            ):
                msg = (
                    f"The callable prior on {n!r} does not declare what it reads "
                    "(``requires``), so it could read the model's own orbit instead of "
                    f"this companion's. Set it on {n + self.suffix!r} in the returned "
                    "linear priors instead."
                )
                raise TypeError(msg)
            reads = own & set(getattr(d, "requires", ()))
            if reads and redirected is None:
                msg = (
                    f"The callable prior on {n!r} reads {sorted(reads)}, which are the "
                    "model's own orbit, not this companion's. Set it on "
                    f"{n + self.suffix!r} in the returned linear priors instead, "
                    f"reading {sorted(r + self.suffix for r in reads)}."
                )
                raise TypeError(msg)
            if n not in _BACKGROUND:
                linear[n + self.suffix] = d if redirected is None else redirected
        extension = {n + self.suffix: d for n, d in prior.nonlinear_priors.items()}
        return extension, linear
