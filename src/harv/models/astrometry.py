"""Concrete Gaia epoch-astrometry component model.

:class:`AlongScanAstrometryModel` is a *template* carrying a parameterization
(default :class:`~harv.models.parameterizations.gaia.StandardGaiaAstrometry`)
and extensions. Data and linear priors are passed at evaluation time.
"""

__all__ = ("AlongScanAstrometryModel", "GaiaAstrometryModel")

from dataclasses import KW_ONLY
from typing import Any, final

import jax
import quaxed.numpy as jnp
from unxt import unit
from unxt.quantity import AllowValue, ustrip

from harv.data import AlongScanAstrometryData
from harv.kepler.orbits import mean_anomaly
from harv.models._helpers import _true_anomaly_at_data
from harv.models.component import AbstractComponentModel
from harv.models.extensions.base import AbstractExtension, ParamInfo
from harv.models.extensions.companion import _ALONG_SCAN_COMPANIONS, _check_companions
from harv.models.extensions.frame_offset import FrameOffset
from harv.models.extensions.perspective import PerspectiveAcceleration
from harv.models.parameterizations.fourier import FourierGaiaAstrometry
from harv.models.parameterizations.gaia import (
    AugmentedThieleInnesGaiaAstrometry,
    StandardGaiaAstrometry,
    ThieleInnesGaiaAstrometry,
)


@final
class AlongScanAstrometryModel(AbstractComponentModel):
    """Along-scan epoch astrometry component model (template).

    Also available as ``GaiaAstrometryModel``, its former name.

    Carries a parameterization and extensions. Data and the linear prior are
    passed at evaluation time so the same model instance can be reused across
    multiple datasets.

    Parameters
    ----------
    parameterization
        Declares parameter names/roles and builds the base design matrix.
    extensions
        Model extensions (jitter, trends, ...).
    pm_time_unit
        If not None, override the proper motion units in the design matrix to
        use this unit instead of the default (obs_unit / yr).

    Examples
    --------
    >>> from harv.models.astrometry import AlongScanAstrometryModel
    >>> model = AlongScanAstrometryModel()
    >>> sorted(model._all_nonlinear_names())
    ['arg_peri', 'cos_i', 'eccentricity', 'lon_asc_node', 'period', 'phase_peri']
    """

    parameterization: (
        StandardGaiaAstrometry
        | ThieleInnesGaiaAstrometry
        | AugmentedThieleInnesGaiaAstrometry
        | FourierGaiaAstrometry
    ) = StandardGaiaAstrometry()
    extensions: tuple[AbstractExtension, ...] = ()
    _: KW_ONLY
    pm_time_unit: str = "yr"

    def __check_init__(self) -> None:
        # PerspectiveAcceleration rescales whole rows, so it must see every column.
        kinds = [isinstance(e, PerspectiveAcceleration) for e in self.extensions]
        if any(kinds[:-1]):
            msg = (
                "PerspectiveAcceleration must be the last extension (after any "
                "KeplerianCompanion), so that it scales every column."
            )
            raise ValueError(msg)
        for ext in self.extensions:
            if isinstance(ext, FrameOffset) and unit(ext.time_unit) != unit(
                self.pm_time_unit
            ):
                msg = (
                    f"FrameOffset has time_unit={ext.time_unit!r} but the model has "
                    f"pm_time_unit={self.pm_time_unit!r}. They must match: the model "
                    "reads the frame_pmra and frame_pmdec priors, and labels their "
                    "samples, in its own unit."
                )
                raise ValueError(msg)
        _check_companions(
            self.extensions,
            _ALONG_SCAN_COMPANIONS,
            "along-scan astrometry",
        )

    def _param_infos(self) -> tuple[ParamInfo, ...]:
        base = self.parameterization.params()
        ext_params: tuple[ParamInfo, ...] = ()
        for ext in self.extensions:
            ext_params = (*ext_params, *ext.extra_params())
        return (*base, *ext_params)

    def _obs_unit(self, data: AlongScanAstrometryData) -> str:
        return str(data.al_position.unit)

    def _linear_param_units(self, data: AlongScanAstrometryData) -> dict[str, str]:
        """Astrometric linear params have different units (mas vs mas/yr)."""
        u = self._obs_unit(data)
        pm_unit = f"{u}/{self.pm_time_unit}"
        unit_kind_map: dict[str, str] = {
            "angle": u,
            "angular_speed": pm_unit,
            "": "",
        }
        units: dict[str, str] = {}
        for pi in self.parameterization.linear_params():
            units[pi.name] = unit_kind_map.get(pi.unit, u)
        # Extension-added linear params: the dimension names "angle" and
        # "angular_speed" map like the base ones (FrameOffset's -> mas, mas/yr);
        # anything else, including the default "", takes obs_unit.
        ext_map = {"angle": u, "angular_speed": pm_unit}
        for pi in self._param_infos():
            if pi.linear and pi.name not in units:
                units[pi.name] = ext_map.get(pi.unit, u)
        return units

    def _strip_obs(self, data: AlongScanAstrometryData) -> tuple[jax.Array, jax.Array]:
        obs_unit = self._obs_unit(data)
        arr_obs = jnp.array(ustrip(obs_unit, data.al_position))
        arr_obs_err = jnp.array(ustrip(obs_unit, data.al_position_err))
        return arr_obs, arr_obs_err

    def _solve_kepler(
        self, nonlinear_values: dict[str, Any], data: AlongScanAstrometryData
    ) -> tuple[jax.Array, jax.Array]:
        """Solve Kepler's equation from nonlinear parameter values."""
        return _true_anomaly_at_data(
            nonlinear_values["period"],
            nonlinear_values["phase_peri"],
            nonlinear_values["eccentricity"],
            data,
        )

    def _mean_longitude(
        self, nonlinear_values: dict[str, Any], data: AlongScanAstrometryData
    ) -> tuple[jax.Array, jax.Array]:
        """(sin M, cos M) of the mean longitude ``M = 2*pi*(t - time_ref)/P``.

        Kepler-free path used by Fourier parameterizations: no periastron
        phase (absorbed into the linear amplitude pairs) and no Kepler solve.
        The null model (``n_terms = 0``) has no harmonic columns and no period.
        """
        # Only FourierGaiaAstrometry reaches here (dispatched in _base_design_matrix).
        if self.parameterization.n_terms == 0:  # ty: ignore[unresolved-attribute]
            m_rad = jnp.zeros(data.time.shape)
        else:
            M = mean_anomaly(data.time - data.time_ref, nonlinear_values["period"])
            m_rad = ustrip(AllowValue, "rad", M)
        return jnp.sin(m_rad), jnp.cos(m_rad)

    def _base_design_matrix(
        self, nonlinear_values: dict[str, Any], data: AlongScanAstrometryData
    ) -> jax.Array:
        # Fourier parameterizations are Kepler-free: their basis is the mean
        # longitude, not the true anomaly (trace-time dispatch, no runtime cost).
        if isinstance(self.parameterization, FourierGaiaAstrometry):
            sin_f, cos_f = self._mean_longitude(nonlinear_values, data)
        else:
            sin_f, cos_f = self._solve_kepler(nonlinear_values, data)

        # Prepare auxiliary data arrays
        dt = jnp.array(ustrip(self.pm_time_unit, data.time - data.time_ref))
        scan_angle_rad = ustrip("rad", data.scan_angle)
        sin_psi = jnp.sin(scan_angle_rad)
        cos_psi = jnp.cos(scan_angle_rad)
        parallax_factor = ustrip(AllowValue, "", data.parallax_factor)

        # Strip nonlinear values for parameterization.
        # Derive strip targets from the parameterization's declared parameter units:
        #   "angle" → radians, "time" → pm_time_unit, "" → dimensionless.
        # period and phase_peri are consumed by _solve_kepler above; they are passed
        # through if the parameterization also requests them (no-op for the design
        # matrix, but harmless).
        _strip_target: dict[str, str] = {"angle": "rad", "time": self.pm_time_unit}
        nonlinear_stripped: dict[str, Any] = {}
        for pi in self.parameterization.nonlinear_params():
            name = pi.name
            if name not in nonlinear_values:
                continue
            target = _strip_target.get(pi.unit, "")
            if target:
                nonlinear_stripped[name] = ustrip(
                    AllowValue, target, nonlinear_values[name]
                )
            else:
                nonlinear_stripped[name] = ustrip(
                    AllowValue, "", nonlinear_values[name]
                )

        X = self.parameterization.design_matrix(
            sin_f, cos_f, dt, sin_psi, cos_psi, parallax_factor, nonlinear_stripped
        )
        # Ensure plain JAX array (quax dispatch may return Quantity)
        return jnp.asarray(ustrip(AllowValue, "", X))

    def predict_orbit_sky(
        self,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        times: Any,
    ) -> tuple[jax.Array, jax.Array]:
        """Predicted sky-plane orbital offsets ``(dRA, dDec)`` at *times*.

        Delegates to ``self.parameterization.sky_orbit(...)``.  Returns the
        orbital contribution only — proper motion, parallax, and zero-point are
        *not* included.  This is what the on-sky orbit ellipse panel of
        :func:`~harv.plot.plot_gaia_sky_orbit` plots.

        The returned arrays are in the same unit as the scalar semi-major-axis
        linear param (``"semi_major_axis"`` for
        :class:`StandardGaiaAstrometry`, or the TI constants for
        :class:`ThieleInnesGaiaAstrometry`).
        """
        # Not defined by FourierGaiaAstrometry: a Fourier fit has no Campbell
        # elements, so there is no sky orbit ellipse to draw.
        return self.parameterization.sky_orbit(  # ty: ignore[unresolved-attribute]
            nonlinear_values, linear_values, times
        )


# Back-compat (2026-12 rename): former name, kept so existing code keeps working.
# Drop it, and its exports in harv/__init__.py and harv/models/__init__.py, after a
# deprecation period. Remove together with GaiaAstrometryData and
# _LEGACY_MODEL_TYPES in harv/samplers/samples.py.
GaiaAstrometryModel = AlongScanAstrometryModel
