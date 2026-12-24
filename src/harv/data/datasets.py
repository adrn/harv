"""Observation data classes for time series data."""

__all__ = (
    "AbstractAstrometryData",
    "AbstractData",
    "DatasetType",
    "AlongScanAstrometryData",
    "GaiaAstrometryData",
    # "AbsoluteAstrometryData",
    "RVData",
)

import dataclasses
from dataclasses import KW_ONLY
from typing import Any, ClassVar

import equinox as eqx
import numpy as np
import quaxed.numpy as jnp
from unxt import AbstractQuantity, Q
from unxt.quantity import ustrip

from harv.custom_types import (
    NAngle,
    NFloatArray,
    NSpeed,
    NTime,
    ScalarQAngle,
    ScalarQAngularSpeed,
    ScalarQSpeed,
    ScalarQTime,
)


class AbstractData(eqx.Module):
    """Abstract base class for observational data time series."""

    _obs_name: eqx.AbstractClassVar[str]
    _err_name: eqx.AbstractClassVar[str]

    # Note: time is defined in subclasses as a field, not as an abstract property
    # to avoid dataclass field ordering issues with equinox

    time: NTime
    """Barycentric TCB times."""

    _: KW_ONLY

    time_ref: ScalarQTime | None = None
    """Reference epoch. If None, uses mean observation time."""

    def __check_init__(self) -> None:
        """Compute time_ref from mean time if not provided."""
        if self.time_ref is None:
            # We use np.mean so time_ref is a plain Python float wrapped in Q.
            # This avoids placing a JAX-traced array in a static metadata field
            # downstream.
            time_unit = str(self.time.unit)
            time_mean = float(np.mean(np.asarray(ustrip(time_unit, self.time))))
            object.__setattr__(self, "time_ref", Q(time_mean, time_unit))

    @property
    def n_obs(self) -> int:
        """Number of times / epochs / observations."""
        return len(self.time)

    @property
    def time_span(self) -> ScalarQTime:
        """Time baseline, ``max(time) - min(time)``, in the unit of ``time``.

        Safe under ``jax.jit`` and ``jax.vmap`` (see spec §Data layer).

        Examples
        --------
        >>> from unxt import Q
        >>> from harv import RVData
        >>> data = RVData(
        ...     time=Q([20.0, 0.0, 50.0], "day"),
        ...     rv=Q([1.0, -2.0, 0.5], "km/s"),
        ...     rv_err=Q([0.5, 0.5, 0.5], "km/s"),
        ... )
        >>> data.time_span
        Quantity(Array(50., dtype=float64), unit='d')
        """
        return jnp.max(self.time) - jnp.min(self.time)

    def __getitem__(self, key: Any) -> "AbstractData":
        """Return a new dataset with observations sliced along the time axis.

        Fields whose shape matches ``self.time.shape`` are sliced; scalar fields
        (e.g. ``time_ref``) are passed through unchanged.  Integer keys are converted
        to length-1 slices so that all arrays remain 1-d.

        Parameters
        ----------
        key
            Index or slice to apply to the observation axis.

        Returns
        -------
            New instance of the same concrete class with sliced arrays.

        Examples
        --------
        >>> from unxt import Q
        >>> from harv import RVData
        >>> data = RVData(
        ...     time=Q([0.0, 50.0, 100.0], "day"),
        ...     rv=Q([1.0, -2.0, 0.5], "km/s"),
        ...     rv_err=Q([0.5, 0.5, 0.5], "km/s"),
        ... )
        >>> data[:2].n_obs
        2
        >>> data[0].n_obs
        1
        """
        idx = slice(key, key + 1) if isinstance(key, int) else key
        obs_shape = self.time.shape
        fields_dict: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if hasattr(val, "shape") and val.shape == obs_shape:
                fields_dict[f.name] = val[idx]
            else:
                fields_dict[f.name] = val
        return type(self)(**fields_dict)

    def _get_obs(self) -> AbstractQuantity:
        """Get the observed values (e.g., positions, RVs)."""
        return getattr(self, self._obs_name)

    def _get_obs_err(self) -> AbstractQuantity:
        """Get the observed uncertainties."""
        return getattr(self, self._err_name)


class AbstractAstrometryData(AbstractData):
    """Abstract base class for astrometric data."""


def _angle_pair_in_degrees(
    value: tuple[ScalarQAngle | float, ScalarQAngle | float] | None,
) -> tuple[float, float] | None:
    """Normalize a reference point to ``(ra, dec)`` floats in degrees.

    Examples
    --------
    >>> from unxt import Q
    >>> _angle_pair_in_degrees((Q(0.0, "rad"), 45.0))
    (0.0, 45.0)
    >>> _angle_pair_in_degrees(None) is None
    True
    """
    if value is None:
        return None
    ra, dec = value
    return tuple(  # ty: ignore[invalid-return-type]
        float(ustrip("deg", v)) if isinstance(v, AbstractQuantity) else float(v)
        for v in (ra, dec)
    )


def _gnomonic_mas(
    ra: float, dec: float, ra0: float, dec0: float
) -> tuple[float, float]:
    """Gnomonic ``(xi, eta)`` in mas of ``(ra, dec)`` about ``(ra0, dec0)`` (radians).

    Examples
    --------
    >>> one_arcsec = ustrip("rad", Q(1.0, "arcsec"))
    >>> xi, eta = _gnomonic_mas(0.0, one_arcsec, 0.0, 0.0)
    >>> round(xi, 6), round(eta, 6)
    (0.0, 1000.0)
    """
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cos_c
    eta = (
        np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)
    ) / cos_c
    return float(ustrip("mas", Q(xi, "rad"))), float(ustrip("mas", Q(eta, "rad")))


def _position_angle(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Position angle (east of north, radians) of point 2 seen from point 1.

    Examples
    --------
    >>> round(_position_angle(0.0, 0.0, 0.0, 0.1), 12)  # due north
    0.0
    >>> round(_position_angle(0.0, 0.0, 0.1, 0.0), 12)  # due east
    1.570796326795
    """
    dra = ra2 - ra1
    return float(
        np.arctan2(
            np.sin(dra) * np.cos(dec2),
            np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(dra),
        )
    )


class AlongScanAstrometryData(AbstractAstrometryData):
    """Along-scan epoch astrometry, with ``scan_angle`` in the Gaia convention.

    Data from other missions must be converted to that convention first (for
    Hipparcos intermediate data, ``scan_angle = pi/2 - psi_Hip``).

    Also available as ``GaiaAstrometryData``, its former name.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from unxt import Q
    >>> from harv import AlongScanAstrometryData
    >>> data = AlongScanAstrometryData(
    ...     time=Q([0.0, 100.0, 200.0], "day"),
    ...     al_position=Q([0.1, -0.2, 0.05], "mas"),
    ...     al_position_err=Q([0.01, 0.01, 0.01], "mas"),
    ...     scan_angle=Q([0.5, 1.2, 2.8], "rad"),
    ...     parallax_factor=jnp.array([0.3, -0.1, 0.4]),
    ... )
    >>> data.n_obs
    3
    """

    _obs_name: ClassVar[str] = "al_position"
    _err_name: ClassVar[str] = "al_position_err"

    al_position: NAngle
    """Along-scan position."""

    al_position_err: NAngle
    """Along-scan uncertainty."""

    scan_angle: NAngle
    """Per-CCD scan angle."""

    parallax_factor: NFloatArray
    """AL parallax factors."""

    _: KW_ONLY

    reference: tuple[float, float] | None = eqx.field(
        static=True, default=None, converter=_angle_pair_in_degrees
    )
    """ICRS ``(ra, dec)`` in degrees of the sky point ``al_position`` is measured
    from, or ``None`` if not recorded (spec §Reference point). Angle Quantities are
    converted; plain floats are taken as degrees."""

    perspective_epoch: float | None = eqx.field(static=True, default=None)
    """``time_ref`` (JD, days) about which ``with_perspective_correction`` was
    applied, or ``None`` if it was not. Datasets fit jointly must agree on it."""

    def with_reference(
        self, ra: ScalarQAngle | float, dec: ScalarQAngle | float
    ) -> "AlongScanAstrometryData":
        """Return the same observations measured from a new reference point.

        Moving the tangent point shifts the plane and rotates local north by the
        meridian convergence ``phi``, so ``scan_angle`` gains ``phi`` and
        ``al_position`` gains the old point's offset projected on the rotated
        scan direction (spec §Reference point). Accurate to about 1e-3 mas for
        points 30 arcsec apart.

        Parameters
        ----------
        ra, dec
            The new reference point (ICRS): angle Quantities, or floats in degrees.

        Returns
        -------
            A copy with ``al_position``, ``scan_angle`` and ``reference`` updated.

        Raises
        ------
        ValueError
            If this dataset's ``reference`` is ``None``, or if the data were already
            corrected with :meth:`with_perspective_correction` and the point moves:
            the correction rescaled the positions, so the shift would be wrong.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> from unxt import Q
        >>> from harv import AlongScanAstrometryData
        >>> data = AlongScanAstrometryData(
        ...     time=Q([0.0, 100.0], "day"),
        ...     al_position=Q([0.0, 0.0], "mas"),
        ...     al_position_err=Q([0.1, 0.1], "mas"),
        ...     scan_angle=Q([0.0, jnp.pi / 2], "rad"),
        ...     parallax_factor=jnp.array([0.0, 0.0]),
        ...     reference=(10.0, 0.0),
        ... )
        >>> moved = data.with_reference(10.0, 1.0 / 3600)  # 1 arcsec north
        >>> moved.reference
        (10.0, 0.0002777777777777778)

        The old point is 1000 mas south of the new one. A north-south scan
        (``theta = 0``) sees all of it, an east-west scan none:

        >>> [round(float(v), 6) + 0.0 for v in moved.al_position.value]
        [-1000.0, 0.0]
        """
        if self.reference is None:
            msg = (
                "with_reference needs the dataset's current reference point, but "
                "reference is None. Construct the data with reference=(ra, dec)."
            )
            raise ValueError(msg)
        new = _angle_pair_in_degrees((ra, dec))
        assert new is not None  # noqa: S101 -- (ra, dec) is never None
        a1, d1 = np.radians(self.reference)
        a2, d2 = np.radians(new)
        if a1 == a2 and d1 == d2:
            # Same point (compared in radians, as used below): nothing moves, and
            # both position angles would be atan2(0, 0), a spurious 180-degree
            # rotation.
            return dataclasses.replace(self, reference=new)
        if self.perspective_epoch is not None:
            msg = (
                "with_reference cannot move data that were already corrected for "
                "perspective acceleration, because the correction rescaled the "
                "positions. Call with_reference before with_perspective_correction."
            )
            raise ValueError(msg)
        xi, eta = _gnomonic_mas(a1, d1, a2, d2)
        phi = _position_angle(a2, d2, a1, d1) + np.pi - _position_angle(a1, d1, a2, d2)
        phi = float(np.arctan2(np.sin(phi), np.cos(phi)))  # small, not ~2*pi

        al_unit, angle_unit = str(self.al_position.unit), str(self.scan_angle.unit)
        theta = ustrip("rad", self.scan_angle) + phi
        shift = ustrip(al_unit, Q(xi * jnp.sin(theta) + eta * jnp.cos(theta), "mas"))
        return dataclasses.replace(
            self,
            al_position=self.al_position + Q(shift, al_unit),
            scan_angle=Q(ustrip(angle_unit, Q(theta, "rad")), angle_unit),
            reference=new,
        )

    def with_perspective_correction(
        self,
        radial_velocity: ScalarQSpeed,
        parallax: ScalarQAngle,
        *,
        offset: tuple[ScalarQAngle, ScalarQAngle] | None = None,
        proper_motion: tuple[ScalarQAngularSpeed, ScalarQAngularSpeed] | None = None,
    ) -> "AlongScanAstrometryData":
        """Return the data with perspective acceleration removed exactly.

        In the tangent plane, uniform 3-D motion follows
        ``(xi0 + mu t) / (1 + c t)``, so multiplying ``al_position`` and
        ``al_position_err`` by ``1 + c (time - time_ref)`` gives back the linear model
        (spec §Tangent-plane coordinates and perspective acceleration). For a source
        at the reference point ``c = mu_r = parallax * radial_velocity / 1 au``; a
        source offset from it by ``(xi0, eta0)`` with proper motion
        ``(mu_xi, mu_eta)`` has ``c = mu_r (1 + xi0^2 + eta0^2) - (xi0 mu_xi +
        eta0 mu_eta)`` (angles in radians). Apply it after ``with_reference``. The
        epoch is recorded in ``perspective_epoch``; datasets fit jointly must be
        corrected about the same one, which the containers check.

        Parameters
        ----------
        radial_velocity
            Reference radial velocity of the source (positive receding).
        parallax
            Reference parallax of the source.
        offset
            The source's ``(ra0, dec0)`` offset from the reference point at
            ``time_ref``. Omit it when the reference point is the source's position
            at ``time_ref``.
        proper_motion
            The source's ``(pmra, pmdec)``; required with ``offset``.

        Returns
        -------
            A copy with ``al_position`` and ``al_position_err`` rescaled and
            ``perspective_epoch`` set.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> from unxt import Q
        >>> from harv import AlongScanAstrometryData
        >>> data = AlongScanAstrometryData(
        ...     time=Q([0.0, 3652.5], "day"),
        ...     al_position=Q([0.0, 1000.0], "mas"),
        ...     al_position_err=Q([0.1, 0.1], "mas"),
        ...     scan_angle=Q([0.0, 0.0], "rad"),
        ...     parallax_factor=jnp.array([0.0, 0.0]),
        ...     time_ref=Q(0.0, "day"),
        ... )
        >>> fixed = data.with_perspective_correction(Q(100.0, "km/s"), Q(500.0, "mas"))
        >>> [round(float(v), 4) for v in fixed.al_position.value]
        [0.0, 1000.5114]
        """
        if self.perspective_epoch is not None:
            msg = "with_perspective_correction: the data are already corrected."
            raise ValueError(msg)
        t_ref = self.time_ref
        assert t_ref is not None  # noqa: S101 -- set in __post_init__
        mu_r = radial_velocity * ustrip("rad", parallax) / Q(1.0, "AU")
        rate = ustrip("1/yr", mu_r)
        if offset is not None:
            if proper_motion is None:
                msg = "with_perspective_correction: offset needs proper_motion."
                raise ValueError(msg)
            xi, eta = (ustrip("rad", x) for x in offset)
            mu_xi, mu_eta = (ustrip("rad/yr", m) for m in proper_motion)
            rate = rate * (1.0 + xi**2 + eta**2) - (xi * mu_xi + eta * mu_eta)
        scale = 1.0 + rate * ustrip("yr", self.time - t_ref)
        return dataclasses.replace(
            self,
            al_position=self.al_position * scale,
            al_position_err=self.al_position_err * scale,
            perspective_epoch=float(ustrip("day", t_ref)),
        )

    def plot(
        self,
        ax: Any = None,
        *,
        al_unit: str | None = None,
        add_labels: bool = True,
        relative_to_time_ref: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot along-scan residuals vs time.

        Parameters
        ----------
        ax
            :class:`matplotlib.axes.Axes` instance to draw on.  If ``None``, uses
            ``plt.gca()``.
        al_unit
            Display unit for the along-scan position.  Defaults to the data's own unit.
        add_labels
            Add axis labels.
        relative_to_time_ref
            Plot time relative to ``time_ref``.
        **kwargs
            Passed to ``ax.errorbar()``.  Defaults can be overridden.

        Returns
        -------
        matplotlib.axes.Axes
            The :class:`matplotlib.axes.Axes` instance.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import matplotlib.pyplot as plt
        >>> from unxt import Q
        >>> from harv import AlongScanAstrometryData
        >>> data = AlongScanAstrometryData(
        ...     time=Q([0.0, 100.0, 200.0], "day"),
        ...     al_position=Q([0.1, -0.2, 0.05], "mas"),
        ...     al_position_err=Q([0.01, 0.01, 0.01], "mas"),
        ...     scan_angle=Q([0.5, 1.2, 2.8], "rad"),
        ...     parallax_factor=jnp.array([0.3, -0.1, 0.4]),
        ... )
        >>> ax = data.plot()
        >>> plt.close("all")
        """
        from harv.plot import plot_timeseries_errorbar  # noqa: PLC0415 - circular imp.

        al_unit = al_unit or str(self.al_position.unit)
        return plot_timeseries_errorbar(
            self.time,
            self.al_position,
            self.al_position_err,
            ax=ax,
            time_unit=str(self.time.unit),
            # obs_unit=al_unit,
            time_ref=self.time_ref,
            relative_to_time_ref=relative_to_time_ref,
            ylabel=f"AL position [{al_unit}]",
            add_labels=add_labels,
            **kwargs,
        )


# TODO: currently not supported, so commenting out
# class AbsoluteAstrometryData(AbstractAstrometryData):
#     """Traditional absolute astrometry (RA/Dec measurements)."""

#     time: NTime
#     """Observation times."""

#     ra: NAngle
#     """Right ascension."""

#     dec: NAngle
#     """Declination."""

#     ra_err: NAngle
#     """RA uncertainty."""

#     dec_err: NAngle
#     """Dec uncertainty."""


# Back-compat (2026-12 rename): former name, kept so existing code keeps working.
# Drop it, and its exports in harv/__init__.py and harv/data/__init__.py, after a
# deprecation period. Remove together with GaiaAstrometryModel and
# _LEGACY_MODEL_TYPES in harv/samplers/samples.py.
GaiaAstrometryData = AlongScanAstrometryData


class RVData(AbstractData):
    """Radial velocity measurements.

    Examples
    --------
    >>> from unxt import Q
    >>> from harv import RVData
    >>> data = RVData(
    ...     time=Q([0.0, 50.0, 100.0], "day"),
    ...     rv=Q([1.0, -2.0, 0.5], "km/s"),
    ...     rv_err=Q([0.5, 0.5, 0.5], "km/s"),
    ... )
    >>> data.n_obs
    3
    """

    _obs_name: ClassVar[str] = "rv"
    _err_name: ClassVar[str] = "rv_err"

    rv: NSpeed
    """Radial velocities."""

    rv_err: NSpeed
    """Radial velocity uncertainties."""

    def plot(
        self,
        ax: Any = None,
        *,
        rv_unit: str | None = None,
        add_labels: bool = True,
        relative_to_time_ref: bool = False,
        phase_fold: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot RV data as error bars.

        Parameters
        ----------
        ax
            The :class:`matplotlib.axes.Axes` instance to draw on.  If ``None``, uses
            ``plt.gca()``.
        rv_unit
            Display unit for the RV axis.  Defaults to the data's own unit.
        add_labels
            Add axis labels.
        relative_to_time_ref
            Plot time relative to ``time_ref``.  Mutually exclusive with
            ``phase_fold``.
        phase_fold
            If given, fold observations to orbital phase using this period:
            x = (time - time_ref) / phase_fold mod 1.  Mutually exclusive with
            ``relative_to_time_ref``.
        **kwargs
            Passed to ``ax.errorbar()``.  Defaults can be overridden.

        Returns
        -------
        matplotlib.axes.Axes
            The :class:`matplotlib.axes.Axes` instance.

        Examples
        --------
        >>> import matplotlib.pyplot as plt
        >>> from unxt import Q
        >>> data = RVData(
        ...     time=Q([0.0, 50.0, 100.0], "day"),
        ...     rv=Q([1.0, -2.0, 0.5], "km/s"),
        ...     rv_err=Q([0.5, 0.5, 0.5], "km/s"),
        ... )
        >>> ax = data.plot()  # uses errorbar() with sensible defaults
        >>> ax = data.plot(color="C1", markersize=6)  # override style
        >>> ax = data.plot(phase_fold=Q(50.0, "day"))  # phase-folded
        >>> plt.close("all")
        """
        from harv.plot import plot_timeseries_errorbar  # noqa: PLC0415 - circular imp.

        if phase_fold is not None and relative_to_time_ref:
            msg = "phase_fold and relative_to_time_ref are mutually exclusive"
            raise ValueError(msg)

        rv_unit = rv_unit or str(self.rv.unit)
        return plot_timeseries_errorbar(
            self.time,
            self.rv,
            self.rv_err,
            ax=ax,
            time_unit=str(self.time.unit),
            obs_unit=rv_unit,
            time_ref=self.time_ref,
            relative_to_time_ref=relative_to_time_ref,
            phase_fold=phase_fold,
            ylabel=f"RV [{rv_unit}]",
            add_labels=add_labels,
            **kwargs,
        )


# Type alias for all supported data types
DatasetType = AbstractAstrometryData | RVData
