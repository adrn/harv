"""Perspective acceleration with a fitted radial proper motion."""

__all__ = ("PerspectiveAcceleration",)

from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
from unxt.quantity import ustrip

from harv.models.extensions.base import AbstractExtension, ParamInfo


@final
class PerspectiveAcceleration(AbstractExtension):
    """Fit the radial proper motion ``mu_r`` (spec §`PerspectiveAcceleration`).

    In the tangent plane, uniform 3-D motion follows ``L(t) / (1 + mu_r dt)`` with
    ``L`` the linear model and ``dt = time - time_ref``, so this extension divides
    every design-matrix row by ``1 + mu_r dt``. That is exact, and still linear in
    the linear parameters. It must be the model's last extension, so that it scales
    every column. The radial velocity follows as ``mu_r * 1 au / parallax``.

    Parameters
    ----------
    time_unit
        Unit of ``dt``; ``mu_r`` is in ``1 / time_unit``.

    Examples
    --------
    >>> from harv.models.extensions import PerspectiveAcceleration
    >>> [(p.name, p.unit, p.linear) for p in PerspectiveAcceleration().extra_params()]
    [('mu_r', '1/yr', False)]
    """

    time_unit: str = eqx.field(static=True, default="yr")

    def extra_params(self) -> tuple[ParamInfo, ...]:
        """The one nonlinear parameter, ``mu_r``."""
        return (ParamInfo("mu_r", f"1/{self.time_unit}"),)

    def modify_design_matrix(
        self,
        X: jax.Array,
        data: Any,
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        """Divide every row by ``1 + mu_r (time - time_ref)``."""
        if getattr(data, "perspective_epoch", None) is not None:
            msg = (
                "The data were already corrected with with_perspective_correction; "
                "fit mu_r with PerspectiveAcceleration or correct the data, not both."
            )
            raise ValueError(msg)
        dt = jnp.asarray(ustrip(self.time_unit, data.time - data.time_ref))
        return X / (1.0 + nonlinear_values["mu_r"] * dt)[:, None]
