"""Local reference-frame offset for one astrometric dataset."""

__all__ = ("FrameOffset",)

from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
from unxt.quantity import ustrip

from harv.custom_types import ScalarQTime
from harv.models.extensions.base import AbstractExtension, ParamInfo


@final
class FrameOffset(AbstractExtension):
    """Offset of one dataset's reference frame from the others' (spec §`FrameOffset`).

    Adds the linear parameters ``frame_ra``, ``frame_dec`` (position offsets at
    ``epoch``) and ``frame_pmra``, ``frame_pmdec`` (proper-motion offsets), as the
    along-scan columns ``sin θ``, ``cos θ``, ``sin θ · Δt``, ``cos θ · Δt`` with
    ``Δt = time - epoch``. It has no default prior. The parameters take the data's
    unit (and that unit per ``time_unit``).

    Parameters
    ----------
    epoch
        Epoch of the position offsets, on the data's time axis (e.g. J1991.25 for
        Hipparcos, where its frame tie is defined).
    time_unit
        Unit of ``Δt`` in the proper-motion columns; must match the model's
        ``pm_time_unit`` (``AlongScanAstrometryModel`` raises ``ValueError``
        otherwise).

    Examples
    --------
    >>> from astropy.time import Time
    >>> from unxt import Q
    >>> from harv.models.extensions import FrameOffset
    >>> ext = FrameOffset(epoch=Q(Time("J1991.25").jd, "day"))
    >>> [p.name for p in ext.extra_params()]
    ['frame_ra', 'frame_dec', 'frame_pmra', 'frame_pmdec']
    """

    epoch: ScalarQTime
    time_unit: str = eqx.field(static=True, default="yr")

    def extra_params(self) -> tuple[ParamInfo, ...]:
        """Parameters introduced by this extension (units as dimension names)."""
        return (
            ParamInfo("frame_ra", "angle", linear=True),
            ParamInfo("frame_dec", "angle", linear=True),
            ParamInfo("frame_pmra", "angular_speed", linear=True),
            ParamInfo("frame_pmdec", "angular_speed", linear=True),
        )

    def modify_design_matrix(
        self,
        X: jax.Array,
        data: Any,
        nonlinear_values: dict[str, Any],  # noqa: ARG002
    ) -> jax.Array:
        """Append the four frame-offset columns."""
        dt = jnp.asarray(ustrip(self.time_unit, data.time - self.epoch))
        theta = jnp.asarray(ustrip("rad", data.scan_angle))
        s, c = jnp.sin(theta), jnp.cos(theta)
        return jnp.concatenate([X, jnp.stack([s, c, s * dt, c * dt], axis=-1)], axis=-1)
