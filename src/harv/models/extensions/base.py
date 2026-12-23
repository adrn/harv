"""Parameter metadata and the abstract Extension base class.

This module defines:

- :class:`ParamInfo`: a frozen description of a single model parameter (name,
  unit / dimension (e.g., "km/s"), and role in a model (i.e., nonlinear vs linear)).
- :class:`AbstractExtension`: the abstract base that all model extensions must
  subclass.  Extensions can add parameters, modify the design matrix (e.g., polynomial
  trends, or instrumental offsets), and/or modify the data covariance (e.g., to add a
  Gaussian Process noise model).
"""

__all__ = ("AbstractExtension", "ParamInfo")

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax

from harv.data import AbstractData

if TYPE_CHECKING:
    from harv.models.parameterizations.base import LinearPosterior


class ParamInfo(eqx.Module):
    """Immutable descriptor for a single model parameter.

    Parameters
    ----------
    name
        Parameter name.  Must not contain ``"."`` (reserved for
        :class:`~harv.models.joint.JointModel` tied-parameter paths).
    unit
        Unit string (e.g. ``"day"``, ``"km/s"``, ``""`` for dimensionless).
    linear
        Whether the parameter enters the model linearly (default ``False``).

    Examples
    --------
    >>> from harv.models.extensions.base import ParamInfo
    >>> p = ParamInfo("period", "time")
    >>> p.name
    'period'
    >>> p.linear
    False
    """

    name: str
    unit: str
    linear: bool = False

    def __post_init__(self) -> None:
        if "." in self.name:
            msg = (
                f"Parameter name {self.name!r} must not contain '.'; "
                "dots are reserved for JointModel tied-parameter paths."
            )
            raise ValueError(msg)


class AbstractExtension(eqx.Module):
    """Abstract base class for model extensions (jitter, trends, offsets, GP, ...).

    An extension can declare extra parameters (nonlinear and/or linear), modify the
    design matrix (e.g., append trend or offset columns), and/or modify the data
    covariance matrix (e.g., add jitter or a GP kernel).

    Extensions are composed onto a
    :class:`~harv.models.component.AbstractComponentModel` at construction time via the
    ``extensions`` field.  The model calls each hook in the order the extensions are
    listed.

    All extensions receive the raw (unit-stripped) JAX arrays.  Unit handling is the
    model's responsibility.

    Subclasses must implement :meth:`extra_params`. The design-matrix and
    covariance hooks have default no-op implementations that return their input
    unchanged.

    The prior-correction hooks (:attr:`applies_linear_prior_correction`,
    :meth:`linear_log_prior_correction`, :meth:`sample_linear_posterior`) mirror
    :class:`~harv.models.parameterizations.base.AbstractParameterization`'s, for
    extensions whose linear parameters carry an exact prior of their own
    (:class:`~harv.models.extensions.KeplerianCompanion`). They are no-ops by
    default.

    Plot-specific behavior is handled privately by plotting helpers rather than
    through this base extension API.
    """

    @abstractmethod
    def extra_params(self) -> tuple[ParamInfo, ...]:
        """Parameters introduced by this extension.

        Returns
        -------
        tuple of ParamInfo
            May include both nonlinear and linear parameters.
        """
        ...

    def modify_design_matrix(
        self,
        X: jax.Array,
        data: AbstractData | None,  # noqa: ARG002
        nonlinear_values: dict[str, Any],  # noqa: ARG002
    ) -> jax.Array:
        """Optionally append columns to the design matrix.

        Parameters
        ----------
        X
            Current design matrix (base + earlier extensions).
        data
            Observation data (unit-stripped times, etc. accessed via helpers).
        nonlinear_values
            Current nonlinear parameter values (unit-stripped scalars).

        Returns
        -------
            Updated design matrix, shape ``(n_obs, n_cols + n_extra)``.
            Return ``X`` unchanged if not applicable.
        """
        return X

    def modify_covariance(
        self,
        cov: jax.Array,
        data: AbstractData | None,  # noqa: ARG002
        nonlinear_values: dict[str, Any],  # noqa: ARG002
    ) -> jax.Array:
        """Optionally modify the data covariance matrix.

        Parameters
        ----------
        cov
            Current covariance.  Diagonal (1-d) when only measurement errors
            are present; full (2-d) after a GP extension adds off-diagonal
            structure. shape (n_obs,) or (n_obs, n_obs)
        data
            Observation data.
        nonlinear_values
            Current nonlinear parameter values (unit-stripped scalars).

        Returns
        -------
            Updated covariance (same or promoted shape).  Return ``cov``
            unchanged if not applicable.
        """
        return cov

    @property
    def applies_linear_prior_correction(self) -> bool:
        """Whether this extension's linear parameters carry a prior correction.

        ``False`` by default. See
        :attr:`~harv.models.parameterizations.base.AbstractParameterization.applies_linear_prior_correction`.
        """
        return False

    def linear_log_prior_correction(
        self,
        posterior: "LinearPosterior",  # noqa: ARG002
    ) -> jax.Array | None:
        """Log-prior correction for this extension's linear parameters.

        ``None`` (no correction) by default. See
        :meth:`~harv.models.parameterizations.base.AbstractParameterization.linear_log_prior_correction`.
        """
        return None

    def sample_linear_posterior(
        self,
        posterior: "LinearPosterior",  # noqa: ARG002
        key: jax.Array,  # noqa: ARG002
        conditional_draw: jax.Array,  # noqa: ARG002
        *,
        use_mean: bool = False,  # noqa: ARG002
    ) -> jax.Array | None:
        """Draw of the linear parameters under this extension's corrected prior.

        ``None`` (keep ``conditional_draw``) by default. See
        :meth:`~harv.models.parameterizations.base.AbstractParameterization.sample_linear_posterior`.
        """
        return None

    def _required_marginalized(self) -> tuple[tuple[str, ...], str]:
        """Linear names the prior correction needs marginalized, and the error text."""
        return (), ""
