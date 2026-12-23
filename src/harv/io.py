"""Reading and writing harv objects and external data files.

Provides :func:`save_sampler` and :func:`load_sampler` for persisting a
configured sampler (prior + extensions) to disk so that the same setup can be
reloaded without re-specifying all prior parameters, and readers for external data:
:func:`read_bhumi_astrometry` and :func:`read_bhumi_rv` for Gaia DR4 epoch data
downloaded from Bhumi, and :func:`read_hipparcos_iad` for Hipparcos intermediate
astrometric data.

The sampler format is a standard Python pickle file.  Equinox modules (``eqx.Module``
subclasses) are picklable, so all prior distributions, extension objects, and
static fields round-trip exactly.

Examples
--------
Save and reload a :class:`~harv.samplers.RejectionSampler`:

>>> import harv
>>> sampler = harv.RejectionSampler(prior)  # doctest: +SKIP
>>> harv.save_sampler("sampler.pkl", sampler)  # doctest: +SKIP
>>> sampler2 = harv.load_sampler("sampler.pkl")  # doctest: +SKIP
"""

__all__ = (
    "load_sampler",
    "read_bhumi_astrometry",
    "read_bhumi_rv",
    "read_hipparcos_iad",
    "save_sampler",
)

import pickle
import warnings
from pathlib import Path
from typing import Any

import h5py
import jax.numpy as jnp
import numpy as np
from astropy.time import Time
from unxt import Q, ustrip

from harv.custom_types import ScalarQTime
from harv.data import AlongScanAstrometryData, RVData

# Hipparcos catalog epoch J1991.25 (TT) as a Julian date.
_J1991_25_JD = float(Time(1991.25, format="jyear", scale="tt").jd)
# Gaia epoch times count from J2010.0, and the DR4 reference epoch is J2017.5 (TCB).
_J2010_JD = float(Time(2010.0, format="jyear", scale="tcb").jd)
_J2017_5_JD = float(Time(2017.5, format="jyear", scale="tcb").jd)


def save_sampler(path: str | Path, sampler: Any) -> None:
    """Save a configured sampler to a pickle file.

    All prior distributions, extensions, and static configuration are
    preserved.  The file can be reloaded with :func:`load_sampler` without
    needing to re-specify any prior parameters.

    Parameters
    ----------
    path
        Output file path.  By convention use a ``.pkl`` extension.
    sampler
        The sampler to save.  Any picklable object is accepted.

    Examples
    --------
    >>> import harv
    >>> save_sampler("sampler.pkl", sampler)  # doctest: +SKIP
    """
    with Path(path).open("wb") as f:
        pickle.dump(sampler, f)


def load_sampler(path: str | Path) -> Any:
    """Load a sampler from a pickle file written by :func:`save_sampler`.

    Parameters
    ----------
    path
        Path to the ``.pkl`` checkpoint file.

    Returns
    -------
    harv.samplers.RejectionSampler
        Restored sampler with all prior distributions and extensions intact.

    Examples
    --------
    >>> import harv
    >>> sampler = load_sampler("sampler.pkl")  # doctest: +SKIP
    """
    with Path(path).open("rb") as f:
        return pickle.load(f)  # noqa: S301


def _iad_header_values(lines: list[str], column: str, path: Path) -> dict[str, float]:
    """Values of the ``#`` header line that names ``column``, keyed by column name."""
    for i, line in enumerate(lines[:-1]):
        names = line.lstrip("#").split()
        if line.startswith("#") and column in names:
            values = lines[i + 1].lstrip("#").split()
            # Fields that a solution type doesn't use are written as "---".
            floats = [np.nan if v == "---" else float(v) for v in values]
            return dict(zip(names, floats, strict=False))
    msg = f"{path}: no header line naming {column!r}; is this a Hip2 IAD file?"
    raise ValueError(msg)


def read_hipparcos_iad(
    path: str | Path, *, time_ref: ScalarQTime | None = None
) -> AlongScanAstrometryData:
    """Read a Hipparcos 2007 ("Hip2") intermediate astrometric data file.

    Adds the catalog solution back to the abscissa residuals, so ``al_position``
    is measured from the catalog position (returned as ``reference``), and
    converts the Hipparcos scan angle to harv's convention,
    ``scan_angle = pi/2 - psi``. Rejected records (``SRES <= 0``) are dropped, and
    the errors are scaled by the header's goodness of fit ``F2`` as the catalog's
    are. See spec §`read_hipparcos_iad`.

    Parameters
    ----------
    path
        The IAD file (van Leeuwen 2007 format, e.g. ``H012345.d``).
    time_ref
        Reference epoch for the returned data; defaults to the mean time.

    Returns
    -------
        Along-scan data with times as JD (TT, in days) and positions in mas.

    Raises
    ------
    ValueError
        If a header line is missing, the solution type is not 5, 7 or 9, or there
        are no more accepted records than solution parameters.

    Warns
    -----
    UserWarning
        If the number of accepted records differs from the header's ``NOB``.

    Examples
    --------
    >>> from harv.io import read_hipparcos_iad
    >>> data = read_hipparcos_iad("H003850.d")  # doctest: +SKIP
    >>> data.reference  # catalog (ra, dec) at J1991.25, degrees  # doctest: +SKIP
    (12.3601553, -23.21277398)
    """
    path = Path(path)
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    counts = _iad_header_values(lines, "isol_n", path)
    solution_type = int(counts["isol_n"]) % 10
    if solution_type not in (5, 7, 9):
        msg = (
            f"{path}: Hipparcos solution type {solution_type} is not supported; "
            "read_hipparcos_iad handles 5-, 7- and 9-parameter solutions only."
        )
        raise ValueError(msg)
    sol = _iad_header_values(lines, "RAdeg", path)
    n_used = _iad_header_values(lines, "NOB", path)["NOB"]

    records = np.array(
        [[float(v) for v in line.split()] for line in lines if not line.startswith("#")]
    ).reshape(-1, 7)
    records = records[records[:, 6] > 0]  # SRES <= 0 marks a rejected record
    _, epoch, parf, cos_psi, sin_psi, res, sres = records.T
    # CPSI/SPSI are rounded to 4 decimals; normalize them so the motion added back
    # uses the same direction as the model's sin/cos of the scan angle.
    norm = np.hypot(cos_psi, sin_psi)
    cos_psi, sin_psi = cos_psi / norm, sin_psi / norm
    dof = sres.size - solution_type
    if dof <= 0:
        msg = (
            f"{path}: {sres.size} accepted records for a {solution_type}-parameter "
            "solution; need more records than parameters."
        )
        raise ValueError(msg)
    if sres.size != n_used:
        warnings.warn(
            f"{path}: {sres.size} accepted records but the header says the catalog "
            f"solution used NOB = {n_used:.0f}. The file may hold rejected records "
            "that are not marked with SRES <= 0 (see G. M. Brandt et al. 2021, "
            "App. A); check the records before fitting.",
            UserWarning,
            stacklevel=2,
        )
    # Hip2 errors are scaled by the solution's goodness of fit F2 (Michalik et al.
    # 2014, eq. B.4), as the catalog uncertainties are.
    f2 = counts["F2"]
    sres = sres * (f2 * np.sqrt(2 / (9 * dof)) + 1 - 2 / (9 * dof)) ** 1.5

    # Catalog motion relative to its own position at J1991.25 (mas); the
    # acceleration (7, 9) and jerk (9) terms only for those solution types.
    def motion(pm: str, dpm: str, ddpm: str) -> np.ndarray:
        offset = sol[pm] * epoch
        if solution_type >= 7:
            offset = offset + sol[dpm] * epoch**2 / 2
        if solution_type == 9:
            offset = offset + sol[ddpm] * epoch**3 / 6
        return offset

    al = (
        res
        + cos_psi * motion("pm_RA", "dpmRA", "ddpmRA")
        + sin_psi * motion("pm_DE", "dpmDE", "ddpmDE")
        + sol["Plx"] * parf
    )
    return AlongScanAstrometryData(
        time=Q(_J1991_25_JD + ustrip("day", Q(epoch, "yr")), "day"),
        al_position=Q(al, "mas"),
        al_position_err=Q(sres, "mas"),
        scan_angle=Q(np.arctan2(cos_psi, sin_psi), "rad"),
        parallax_factor=jnp.asarray(parf),
        time_ref=time_ref,
        reference=(sol["RAdeg"], sol["DEdeg"]),
    )


def _bhumi_columns(path: Path, group: str, names: tuple[str, ...]) -> list[np.ndarray]:
    """Columns of one table in a Bhumi file, as float arrays."""
    with h5py.File(path, "r") as f:
        if group not in f:
            msg = f"{path}: no {group!r} table; Gaia may not have it for this source."
            raise ValueError(msg)
        table = f[group]
        columns = []
        for name in names:
            column = table[name][:]
            if column.dtype == object:
                # Bhumi writes a per-CCD column with any null row as ragged rows.
                column = np.stack(
                    [row if len(row) else np.full(10, np.nan) for row in column]
                )
            columns.append(column.astype(float))
        return columns


def read_bhumi_astrometry(
    path: str | Path, *, time_ref: ScalarQTime | None = None
) -> AlongScanAstrometryData:
    """Read Gaia DR4 epoch astrometry from a Bhumi HDF5 file.

    Combines the CCD measurements that Gaia's astrometric solution used
    (``used_by_agis_al``) into one along-scan position per field-of-view transit, with
    inverse-variance weights. Transits with no such CCD, or without a parallax factor or
    barycentric time correction, are dropped. See spec §`read_bhumi_astrometry`.

    The uncertainties are the formal ones and can be underestimated; add a
    :class:`~harv.Jitter` extension to the model to fit for extra noise.

    Parameters
    ----------
    path
        The HDF5 file downloaded from a source page on
        https://bhumi.flatironinstitute.org.
    time_ref
        Reference epoch for the returned data; defaults to the Gaia DR4 reference
        epoch, J2017.5.

    Returns
    -------
        Along-scan data with barycentric times as JD (TCB, in days), positions in mas,
        and ``reference`` set to Gaia's reference point for the source.

    Raises
    ------
    ValueError
        If the file has no epoch astrometry, no transit is usable, or the reference
        point is not the same for every transit.

    Examples
    --------
    >>> from harv.io import read_bhumi_astrometry
    >>> data = read_bhumi_astrometry("gaia_dr4_558200754682475136.h5")  # doctest: +SKIP
    >>> data.n_obs  # doctest: +SKIP
    47
    """
    path = Path(path)
    pos, err, theta, t_ns, used, bary_ns, parf, ra0, dec0 = _bhumi_columns(
        path,
        "timeseries/epoch_astrometry",
        (
            "centroid_pos_al",
            "centroid_pos_error_al",
            "scan_pos_angle",
            "obs_time_tcb",
            "used_by_agis_al",
            "obs_time_bary_corr",
            "parallax_factor_al",
            "ra0",
            "dec0",
        ),
    )
    good = (used == 1) & np.isfinite(pos + err + theta + t_ns)
    good[:, 0] = False  # the SM CCD, whose uncertainties are underestimated
    keep = good.any(axis=1) & np.isfinite(bary_ns + parf)
    if not keep.any():
        msg = (
            f"{path}: none of the {len(keep)} transits is usable. Each needs a CCD "
            "with used_by_agis_al set, a parallax factor and a barycentric correction."
        )
        raise ValueError(msg)
    if np.ptp(ra0[keep]) != 0 or np.ptp(dec0[keep]) != 0:
        msg = f"{path}: the reference point (ra0, dec0) differs between transits."
        raise ValueError(msg)

    good = good[keep]
    ivar = np.where(good, 1 / err[keep] ** 2, 0.0)
    total = ivar.sum(axis=1)

    def mean(x: np.ndarray) -> np.ndarray:
        return np.sum(ivar * np.where(good, x, 0.0), axis=1) / total

    # Average sin and cos, since the angles in a transit can straddle +/-180 deg.
    theta = np.radians(theta[keep])
    return AlongScanAstrometryData(
        time=Q(_J2010_JD + (mean(t_ns[keep]) + bary_ns[keep]) / 86400e9, "day"),
        al_position=Q(mean(pos[keep]), "mas"),
        al_position_err=Q(1 / np.sqrt(total), "mas"),
        scan_angle=Q(np.arctan2(mean(np.sin(theta)), mean(np.cos(theta))), "rad"),
        parallax_factor=jnp.asarray(parf[keep]),
        time_ref=Q(_J2017_5_JD, "day") if time_ref is None else time_ref,
        reference=(float(ra0[keep][0]), float(dec0[keep][0])),
    )


def read_bhumi_rv(
    path: str | Path, *, time_ref: ScalarQTime | None = None, valid_only: bool = True
) -> RVData:
    """Read Gaia DR4 epoch radial velocities from a Bhumi HDF5 file.

    See spec §`read_bhumi_rv`.

    Parameters
    ----------
    path
        The HDF5 file downloaded from a source page on
        https://bhumi.flatironinstitute.org.
    time_ref
        Reference epoch for the returned data; defaults to the Gaia DR4 reference
        epoch, J2017.5, as in :func:`read_bhumi_astrometry`.
    valid_only
        Keep only the transits that Gaia marks as valid (``rv_validity_flag``). For
        faint stars there may be none. ``False`` keeps every measured velocity, which
        can include outliers of hundreds of km/s.

    Returns
    -------
        RV data with barycentric times as JD (TCB, in days) and velocities in km/s.

    Raises
    ------
    ValueError
        If the file has no epoch radial velocities, or none are left to return.

    Examples
    --------
    >>> from harv.io import read_bhumi_rv
    >>> data = read_bhumi_rv("gaia_dr4_1864590305599984768.h5")  # doctest: +SKIP
    """
    path = Path(path)
    # Unlike the astrometry's obs_time_tcb, obs_time_rv is already barycentric.
    time, rv, rv_err, valid = _bhumi_columns(
        path,
        "timeseries/epoch_rv_single",
        ("obs_time_rv", "radial_velocity", "radial_velocity_error", "rv_validity_flag"),
    )
    measured = np.isfinite(time + rv + rv_err)
    keep = measured & (valid == 1) if valid_only else measured
    if not keep.any():
        msg = f"{path}: no radial velocities to return from {len(time)} transits."
        if measured.any():
            msg += (
                f" {measured.sum()} have a measured velocity, but Gaia marks none of "
                "them as valid. Pass valid_only=False to read them anyway, and check "
                "for outliers."
            )
        raise ValueError(msg)
    return RVData(
        time=Q(_J2010_JD + time[keep], "day"),
        rv=Q(rv[keep], "km/s"),
        rv_err=Q(rv_err[keep], "km/s"),
        time_ref=Q(_J2017_5_JD, "day") if time_ref is None else time_ref,
    )
