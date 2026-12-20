"""Parameterizations for Gaia epoch-astrometry models.

A *parameterization* is an ``eqx.Module`` subclass that declares the
names, units, and roles (linear / nonlinear) of parameters and knows how to
build the corresponding design matrix.
"""

__all__ = ("StandardGaiaAstrometry", "ThieleInnesGaiaAstrometry")

from typing import TYPE_CHECKING, Any, final

import equinox as eqx
import jax
import numpyro.distributions as dist
import quaxed.numpy as jnp
from unxt import Q
from unxt.quantity import AllowValue, ustrip

from harv.custom_types import (
    ScalarQAngle,
    ScalarQLength,
    ScalarQSpeed,
    ScalarQTime,
)
from harv.distributions import QuantityDistribution
from harv.kepler.orbits import (
    mean_anomaly,
    thiele_innes_unit,
    true_anomaly_from_mean,
)
from harv.models._helpers import LinearPriorDist, NonlinearPriorDist, PriorDist
from harv.models.extensions.base import ParamInfo
from harv.models.parameterizations.base import (
    AbstractParameterization,
    LinearPosterior,
)
from harv.models.priors import HarvPrior
from harv.models.priors._helpers import (
    _apply_overrides,
    _make_parallax_prior,
    _make_period_prior,
    _make_pm_prior,
    _make_pos_prior,
    _make_semi_major_axis_prior,
)
from harv.stats import PeriodicUniform
from harv.stats.eccentricity import HALF_NORMAL_ECC

if TYPE_CHECKING:
    from harv.data.datasets import AlongScanAstrometryData


@final
class StandardGaiaAstrometry(AbstractParameterization):
    """Standard Gaia astrometry parameterization.

    The default harv parameterization for Gaia epoch astrometry modeling uses the
    following parameters:

        - Nonlinear:
            - ``period`` - orbital period
            - ``eccentricity`` - orbital eccentricity
            - ``phase_peri`` - phase at which the mean anomaly is zero (i.e.
              periastron passage), using a time system relative to the data's reference
              time
            - ``arg_peri`` - argument of periastron
            - ``lon_asc_node`` - longitude of the ascending node
            - ``cos_i`` - cosine of the inclination
        - Linear:
            - ``ra0`` - right ascension at the reference epoch
            - ``dec0`` - declination at the reference epoch
            - ``pmra`` - proper motion in right ascension
            - ``pmdec`` - proper motion in declination
            - ``parallax`` - parallax
            - ``semi_major_axis`` - semi-major axis

    The design matrix has shape ``(n_obs, 6)`` with columns
    ``[ra0, dec0, pmra, pmdec, parallax, a_orbit]``.

    Parameters are defined in the Gaia local-plane coordinate (LPC) convention
    from Lindegren & Bastian (GAIA-C3-TN-LU-LL-061-08).

    Examples
    --------
    >>> from harv.models.parameterizations.gaia import StandardGaiaAstrometry
    >>> p = StandardGaiaAstrometry()
    >>> [pp.name for pp in p.nonlinear_params()]
    ['period', 'eccentricity', 'phase_peri', 'arg_peri', 'lon_asc_node', 'cos_i']
    """

    def params(self) -> tuple[ParamInfo, ...]:
        """All parameters declared by this parameterization (nonlinear first)."""
        return (
            ParamInfo("period", "time"),
            ParamInfo("eccentricity", ""),
            ParamInfo("phase_peri", ""),
            ParamInfo("arg_peri", "angle"),
            ParamInfo("lon_asc_node", "angle"),
            ParamInfo("cos_i", ""),
            ParamInfo("ra0", "angle", linear=True),
            ParamInfo("dec0", "angle", linear=True),
            ParamInfo("pmra", "angular_speed", linear=True),
            ParamInfo("pmdec", "angular_speed", linear=True),
            ParamInfo("parallax", "angle", linear=True),
            ParamInfo("semi_major_axis", "angle", linear=True),
        )

    def design_matrix(
        self,
        sin_f: jax.Array,
        cos_f: jax.Array,
        dt: jax.Array,
        sin_psi: jax.Array,
        cos_psi: jax.Array,
        parallax_factor: jax.Array,
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        """Build (n_obs, 6) along-scan design matrix.

        Columns: [ra0, dec0, pmra, pmdec, parallax, semi_major_axis].

        Parameters
        ----------
        sin_f
            Sine of true anomaly (unit-stripped).
        cos_f
            Cosine of true anomaly (unit-stripped).
        dt
            Time elapsed since reference epoch (unit-stripped, in internal
            time unit, typically years).
        sin_psi
            Sine of scan angle.
        cos_psi
            Cosine of scan angle.
        parallax_factor
            Parallax factor (unit-stripped).
        nonlinear_values
            Must contain ``"eccentricity"``, ``"arg_peri"``,
            ``"lon_asc_node"``, ``"cos_i"`` (unit-stripped scalars).

        Returns
        -------
            Design matrix block, shape ``(n_obs, 6)``.
        """
        ecc = nonlinear_values["eccentricity"]
        arg_peri = nonlinear_values["arg_peri"]
        lon_asc_node = nonlinear_values["lon_asc_node"]
        cos_i = nonlinear_values["cos_i"]

        A, B, F, G = thiele_innes_unit(
            jnp.cos(arg_peri),
            jnp.sin(arg_peri),
            jnp.cos(lon_asc_node),
            jnp.sin(lon_asc_node),
            cos_i,
        )

        # Thiele-Innes orbital coordinates
        r_over_a = (1 - ecc**2) / (1 + ecc * cos_f)
        X = r_over_a * cos_f
        Y = r_over_a * sin_f

        # Along-scan orbital element
        semimaj_term = (B * X + G * Y) * sin_psi + (A * X + F * Y) * cos_psi

        return jnp.stack(
            [
                sin_psi,  # ra0
                cos_psi,  # dec0
                sin_psi * dt,  # pmra
                cos_psi * dt,  # pmdec
                parallax_factor,  # parallax
                semimaj_term,  # semi_major_axis
            ],
            axis=-1,
        )

    def sky_orbit(
        self,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        times: Any,
    ) -> tuple[jax.Array, jax.Array]:
        """Sky-plane orbital offsets ``(dRA, dDec)`` from the photocentre orbit.

        Computes ``(dRA, dDec) = a_0 * (B*X + G*Y, A*X + F*Y)`` using the same
        kepler primitives (:func:`~harv.kepler.orbits.thiele_innes_unit`,
        :func:`~harv.kepler.orbits.mean_anomaly`,
        :func:`~harv.kepler.orbits.true_anomaly_from_mean`) that the design
        matrix uses.  Returns bare JAX arrays in the same unit as the scalar
        ``linear_values["semi_major_axis"]`` (unit-agnostic by construction).
        """
        period = nonlinear_values["period"]
        eccentricity = ustrip(AllowValue, "", nonlinear_values["eccentricity"])
        phase_peri = ustrip(AllowValue, "", nonlinear_values["phase_peri"])
        arg_peri = ustrip("rad", nonlinear_values["arg_peri"])
        lon_asc_node = ustrip("rad", nonlinear_values["lon_asc_node"])
        cos_i = ustrip(AllowValue, "", nonlinear_values["cos_i"])
        a0 = linear_values["semi_major_axis"]

        time_peri = phase_peri * period
        dt = times - time_peri
        M = mean_anomaly(dt, period)
        sin_f_q, cos_f_q = true_anomaly_from_mean(M, eccentricity)
        sin_f = ustrip(AllowValue, "", sin_f_q)
        cos_f = ustrip(AllowValue, "", cos_f_q)

        A, B, F, G = thiele_innes_unit(
            jnp.cos(arg_peri),
            jnp.sin(arg_peri),
            jnp.cos(lon_asc_node),
            jnp.sin(lon_asc_node),
            cos_i,
        )
        r_over_a = (1 - eccentricity**2) / (1 + eccentricity * cos_f)
        X = r_over_a * cos_f
        Y = r_over_a * sin_f
        dra = (B * X + G * Y) * a0
        ddec = (A * X + F * Y) * a0
        return jnp.asarray(dra), jnp.asarray(ddec)

    def default_prior(
        self,
        *,
        period_min: ScalarQTime | None = None,
        period_max: ScalarQTime | None = None,
        sigma_a0: ScalarQLength | None = None,
        sigma_parallax: ScalarQAngle | None = None,
        sigma_pos: ScalarQAngle | None = None,
        sigma_vtan: ScalarQSpeed | None = None,
        period_ref: ScalarQTime = Q(1.0, "yr"),
        scale_parallax: ScalarQAngle | None = None,
        **kwargs: PriorDist | LinearPriorDist,
    ) -> "HarvPrior":
        """Build a :class:`~harv.models.priors.HarvPrior` with sensible defaults.

        Nonlinear priors:

        - ``period``: log-uniform on ``[period_min, period_max]``.
        - ``eccentricity``: ``TruncatedNormal(0, 0.5, low=0, high=1)``.
        - ``phase_peri``: ``PeriodicUniform(0, 1)``.
        - ``arg_peri``, ``lon_asc_node``: ``PeriodicUniform(0, 2*pi)`` in ``rad``.
        - ``cos_i``: ``Uniform(-1, 1)`` -- isotropic orbit orientations.

        Linear priors:

        - ``ra0``, ``dec0``: ``Normal(0, sigma_pos)`` in mas.
        - ``pmra``, ``pmdec``:
          :class:`~harv.models.priors.callables.ParallaxDependentProperMotionPrior`,
          which holds the prior fixed in velocity space.
        - ``parallax``: ``HalfNormal(sigma_parallax)`` in mas.  Marginalizable, but
          *sampled explicitly* by default because the proper-motion and
          semi-major-axis widths read its sampled value (their ``requires``); with
          ``scale_parallax`` set nothing reads it and it is marginalized.
        - ``semi_major_axis``:
          :class:`~harv.models.priors.callables.PeriodDependentSemiMajorAxisPrior`.

        Parameters
        ----------
        period_min, period_max
            Log-uniform period bounds.
        sigma_a0
            Angular semi-major axis scale at reference period ``period_ref``,
            given as a physical length (e.g. ``Q(5.0, "AU")``).
        sigma_parallax
            Parallax prior scale (an angle).
        sigma_pos
            Reference-position (``ra0``/``dec0``) prior scale (an angle).
        sigma_vtan
            Tangential-velocity scale for the proper-motion prior (a speed, e.g.
            ``Q(50.0, "km/s")``) -- *not* an angular speed; see
            ``ParallaxDependentProperMotionPrior``.
        period_ref
            Reference period for the period-dependent ``semi_major_axis`` prior.
        scale_parallax
            A fixed parallax (e.g. the catalog value) for the proper-motion and
            semi-major-axis widths, instead of the sampled ``parallax``.  ``parallax``
            keeps its own ``HalfNormal(sigma_parallax)`` prior and is then
            analytically marginalized, which removes a sampled dimension.  Use it
            when the parallax is measured to about 10% or better, and afterwards
            compare the posterior parallax with this value; the widths are off by
            its fractional error.  ``None`` (the default) samples the parallax.
            It applies to the default callables only; a prior passed by name is
            used as given.  The marginalized ``HalfNormal`` parallax takes the
            truncated-prior path, which is about 30% slower per evaluation and
            uses one of its two exact support-constrained slots.
        **kwargs
            Per-parameter prior overrides or extension priors.  Supplying a
            linear prior by name (e.g. ``parallax=QD(...)``) means its scale
            argument must be omitted.

        Examples
        --------
        >>> from unxt import Q
        >>> import harv.models as hm
        >>> from harv.models._helpers import pinned_linear_names
        >>> scales = dict(
        ...     period_min=Q(10, "day"), period_max=Q(1000, "day"),
        ...     sigma_a0=Q(1.0, "AU"), sigma_parallax=Q(10.0, "mas"),
        ...     sigma_pos=Q(100.0, "mas"), sigma_vtan=Q(50.0, "km/s"),
        ... )
        >>> prior = hm.StandardGaiaAstrometry().default_prior(**scales)
        >>> sorted(pinned_linear_names(prior.linear_priors))
        ['parallax']
        >>> prior = hm.StandardGaiaAstrometry().default_prior(
        ...     **scales, scale_parallax=Q(2.16, "mas")
        ... )
        >>> sorted(pinned_linear_names(prior.linear_priors))
        []
        """
        nonlinear: dict[str, NonlinearPriorDist] = {
            "period": _make_period_prior(
                period_min=period_min,
                period_max=period_max,
                period=kwargs.pop("period", None),
            ),
            "eccentricity": HALF_NORMAL_ECC,
            "phase_peri": PeriodicUniform(0.0, 1.0),
            "cos_i": dist.Uniform(-1.0, 1.0),
            "arg_peri": QuantityDistribution(PeriodicUniform(0.0, 2.0 * jnp.pi), "rad"),
            "lon_asc_node": QuantityDistribution(
                PeriodicUniform(0.0, 2.0 * jnp.pi), "rad"
            ),
        }
        linear_priors: dict[str, LinearPriorDist] = {
            "ra0": _make_pos_prior(
                pos=kwargs.pop("ra0", None), sigma_pos=sigma_pos, name="ra0"
            ),
            "dec0": _make_pos_prior(
                pos=kwargs.pop("dec0", None), sigma_pos=sigma_pos, name="dec0"
            ),
            "pmra": _make_pm_prior(
                pm=kwargs.pop("pmra", None),
                sigma_vtan=sigma_vtan,
                name="pmra",
                scale_parallax=scale_parallax,
            ),
            "pmdec": _make_pm_prior(
                pm=kwargs.pop("pmdec", None),
                sigma_vtan=sigma_vtan,
                name="pmdec",
                scale_parallax=scale_parallax,
            ),
            "parallax": _make_parallax_prior(
                parallax=kwargs.pop("parallax", None),
                sigma_parallax=sigma_parallax,
            ),
            "semi_major_axis": _make_semi_major_axis_prior(
                semi_major_axis=kwargs.pop("semi_major_axis", None),
                sigma_a0=sigma_a0,
                period_ref=period_ref,
                scale_parallax=scale_parallax,
            ),
        }
        extension_priors: dict[str, PriorDist] = {}
        _apply_overrides(kwargs, nonlinear, linear_priors, extension_priors)
        return HarvPrior(
            nonlinear_priors=nonlinear,
            linear_priors=linear_priors,
            extension_priors=extension_priors,
        )


@final
class ThieleInnesGaiaAstrometry(AbstractParameterization):
    r"""Thiele-Innes parameterization for Gaia epoch astrometry.

    Replaces the four Campbell orientation parameters ``(arg_peri, lon_asc_node, cos_i,
    semi_major_axis)`` with the four Thiele-Innes constants ``(ti_A, ti_B, ti_F,
    ti_G)``, which enter the along-scan model *linearly*.  This reduces the nonlinear
    parameter space from 6-D to 3-D.

    The along-scan measurement model is:

    .. math::

        w = (\alpha_{*,0} + \mu_\alpha \Delta t)\sin\psi
            + (\delta_0 + \mu_\delta \Delta t)\cos\psi
            + \varpi \cdot pf
            + (B X + G Y)\sin\psi
            + (A X + F Y)\cos\psi

    - Nonlinear: ``period``, ``eccentricity``, ``phase_peri`` (3 params)
    - Linear: ``ra0``, ``dec0``, ``pmra``, ``pmdec``, ``parallax``,
      ``ti_A``, ``ti_B``, ``ti_F``, ``ti_G`` (9 params)

    A flat prior on the Thiele-Innes constants is not the same as a flat prior on
    the physical Campbell elements :math:`(a_0, \omega, \Omega, \cos i)`, so a
    Jacobian correction is needed to recover the correct posterior. The
    zeroth-order correction (evaluated at the conditional-mean TI constants)
    multiplies the marginal likelihood by :math:`(a_0 + \delta_a)^{-m}(\sin^2 i +
    \delta_{s})^{-1}`, where :math:`m = 3` (uniform prior in :math:`a_0`) or
    :math:`m = 4` (log-uniform), and :math:`\delta_a`, :math:`\delta_s` are
    numerical floors that prevent singularities near face-on orbits or zero
    semi-major axis.

    **The default is ``apply_jacobian_correction=False``** because the floors
    require sensible data-driven values that the bare constructor cannot infer.
    The recommended way to construct this class with the correction enabled is via
    :meth:`from_data`, which sets ``a_floor = med(sigma_AL) / sqrt(N)``
    automatically. Without the correction, the marginal likelihood can be
    dominated by spurious long-period configurations where the orbital signal is
    absorbed into proper motion -- this is especially severe when the data
    baseline is shorter than the orbital period. **For sub-orbit data baselines,
    prefer ``ThieleInnesGaiaAstrometry.from_data(data)`` (or the Standard
    parameterization).**

    Parameters
    ----------
    a_floor : float or None, optional
        Floor on :math:`a_0` (in the same angular units as the astrometric data, e.g.
        mas) used to regularize the Jacobian correction near zero semi-major axis.
        Required (non-``None``) when ``apply_jacobian_correction=True``; must be
        ``None`` when it is ``False``.
    sin2i_floor : float or None, optional
        Floor on :math:`\sin^2 i` for the Jacobian denominator.  Falls back to
        ``0.01`` when ``None``.  Must be ``None`` when
        ``apply_jacobian_correction=False``.
    log_uniform_in_a : bool or None, optional
        If ``True``, assume a log-uniform (Jeffreys) prior on :math:`a_0` (uses
        :math:`m = 4`).  Falls back to ``False`` (uniform in :math:`a_0`,
        :math:`m = 3`) when ``None``.  Must be ``None`` when
        ``apply_jacobian_correction=False``.
    apply_jacobian_correction : bool, optional
        Whether to apply the Jacobian correction.  Default ``False``. To enable
        with sensible floors, use :meth:`from_data`.

    Raises
    ------
    ValueError
        If ``apply_jacobian_correction=True`` but ``a_floor`` is ``None``, or if
        ``apply_jacobian_correction=False`` but any of ``a_floor``, ``sin2i_floor``,
        or ``log_uniform_in_a`` is supplied.

    Examples
    --------
    >>> from harv.models.parameterizations.gaia import ThieleInnesGaiaAstrometry
    >>> p = ThieleInnesGaiaAstrometry(apply_jacobian_correction=True, a_floor=0.01)
    >>> [pp.name for pp in p.nonlinear_params()]
    ['period', 'eccentricity', 'phase_peri']
    >>> [pp.name for pp in p.linear_params()]
    ['ra0', 'dec0', 'pmra', 'pmdec', 'parallax', 'ti_A', 'ti_B', 'ti_F', 'ti_G']

    Disable the Jacobian correction (no floor parameters needed):

    >>> p = ThieleInnesGaiaAstrometry(apply_jacobian_correction=False)
    >>> p.applies_linear_prior_correction
    False
    """

    a_floor: float | None = None
    # sin2i_floor, not sin_2_i_floor: this floors sin^2(i), not sin(i).  The
    # `sin_i` / `cos_i` separator convention (docs/spec.md) applies to the
    # trig function of an angle, which this is not.
    sin2i_floor: float | None = None
    log_uniform_in_a: bool | None = eqx.field(static=True, default=None)
    apply_jacobian_correction: bool = eqx.field(static=True, default=False)

    def __check_init__(self) -> None:
        """Validate that floor parameters match ``apply_jacobian_correction``."""
        if self.apply_jacobian_correction:
            if self.a_floor is None:
                msg = (
                    "a_floor is required when apply_jacobian_correction=True (it "
                    "floors a_0 in the Jacobian correction). Pass a_floor=..., use "
                    "ThieleInnesGaiaAstrometry.from_data(data), or set "
                    "apply_jacobian_correction=False to disable the correction."
                )
                raise ValueError(msg)
        else:
            supplied = sorted(
                name
                for name, value in (
                    ("a_floor", self.a_floor),
                    ("sin2i_floor", self.sin2i_floor),
                    ("log_uniform_in_a", self.log_uniform_in_a),
                )
                if value is not None
            )
            if supplied:
                msg = (
                    "Jacobian-correction parameters must be left unset (None) when "
                    f"apply_jacobian_correction=False, but got: {supplied}."
                )
                raise ValueError(msg)

    @classmethod
    def from_data(
        cls,
        data: "AlongScanAstrometryData",
        *,
        sin2i_floor: float | None = None,
        log_uniform_in_a: bool | None = None,
        apply_jacobian_correction: bool = True,
    ) -> "ThieleInnesGaiaAstrometry":
        r"""Construct with ``a_floor = med(sigma_AL) / sqrt(N)`` from the data.

        Parameters
        ----------
        data : AlongScanAstrometryData
            Along-scan epoch astrometry data.
        sin2i_floor : float or None, optional
            Floor on :math:`\sin^2 i`.  Falls back to ``0.01`` when ``None``.
        log_uniform_in_a : bool or None, optional
            Use log-uniform prior on :math:`a_0`.  Falls back to ``False`` when
            ``None``.
        apply_jacobian_correction : bool, optional
            Whether to apply the Jacobian correction.  Default ``True``.  When
            ``False``, ``a_floor`` is not derived and ``sin2i_floor`` /
            ``log_uniform_in_a`` must be left as ``None``.

        Returns
        -------
        ThieleInnesGaiaAstrometry

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> from unxt import Q
        >>> from harv.data import AlongScanAstrometryData
        >>> from harv.models.parameterizations.gaia import ThieleInnesGaiaAstrometry
        >>> data = AlongScanAstrometryData(
        ...     time=Q([0.0, 100.0, 200.0], "day"),
        ...     al_position=Q([0.1, -0.2, 0.05], "mas"),
        ...     al_position_err=Q([0.05, 0.06, 0.04], "mas"),
        ...     scan_angle=Q([0.5, 1.2, 2.8], "rad"),
        ...     parallax_factor=jnp.array([0.3, -0.1, 0.4]),
        ... )
        >>> p = ThieleInnesGaiaAstrometry.from_data(data)
        >>> p.a_floor > 0
        True
        """
        if not apply_jacobian_correction:
            return cls(apply_jacobian_correction=False)
        errs = ustrip(str(data.al_position_err.unit), data.al_position_err)
        a_floor = float(jnp.median(errs) / jnp.sqrt(jnp.asarray(errs).size))
        return cls(
            a_floor=a_floor,
            sin2i_floor=sin2i_floor,
            log_uniform_in_a=log_uniform_in_a,
            apply_jacobian_correction=True,
        )

    def params(self) -> tuple[ParamInfo, ...]:
        """All parameters declared by this parameterization (nonlinear first)."""
        return (
            ParamInfo("period", "time"),
            ParamInfo("eccentricity", ""),
            ParamInfo("phase_peri", ""),
            ParamInfo("ra0", "angle", linear=True),
            ParamInfo("dec0", "angle", linear=True),
            ParamInfo("pmra", "angular_speed", linear=True),
            ParamInfo("pmdec", "angular_speed", linear=True),
            ParamInfo("parallax", "angle", linear=True),
            ParamInfo("ti_A", "angle", linear=True),
            ParamInfo("ti_B", "angle", linear=True),
            ParamInfo("ti_F", "angle", linear=True),
            ParamInfo("ti_G", "angle", linear=True),
        )

    def design_matrix(
        self,
        sin_f: jax.Array,
        cos_f: jax.Array,
        dt: jax.Array,
        sin_psi: jax.Array,
        cos_psi: jax.Array,
        parallax_factor: jax.Array,
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        """Build (n_obs, 9) along-scan design matrix.

        Columns: [ra0, dec0, pmra, pmdec, parallax, ti_A, ti_B, ti_F, ti_G].

        Parameters
        ----------
        sin_f : jax.Array, shape (n_obs,)
            Sine of true anomaly (unit-stripped).
        cos_f : jax.Array, shape (n_obs,)
            Cosine of true anomaly (unit-stripped).
        dt : jax.Array, shape (n_obs,)
            Time elapsed since reference epoch (unit-stripped).
        sin_psi : jax.Array, shape (n_obs,)
            Sine of scan angle.
        cos_psi : jax.Array, shape (n_obs,)
            Cosine of scan angle.
        parallax_factor : jax.Array, shape (n_obs,)
            Parallax factor (unit-stripped).
        nonlinear_values : dict
            Must contain ``"eccentricity"`` (unit-stripped scalar).

        Returns
        -------
        jax.Array, shape (n_obs, 9)
        """
        ecc = nonlinear_values["eccentricity"]

        # Orbital coordinates (dimensionless, in units of semi-major axis)
        r_over_a = (1 - ecc**2) / (1 + ecc * cos_f)
        X = r_over_a * cos_f  # (n_obs,)
        Y = r_over_a * sin_f  # (n_obs,)

        # Each TI constant multiplies a specific combination of (X,Y) and scan:
        #   dra = (B*X + G*Y) * sin_psi  -> columns for ti_B and ti_G
        #   ddec = (A*X + F*Y) * cos_psi  -> columns for ti_A and ti_F
        return jnp.stack(
            [
                sin_psi,  # ra0
                cos_psi,  # dec0
                sin_psi * dt,  # pmra
                cos_psi * dt,  # pmdec
                parallax_factor,  # parallax
                X * cos_psi,  # ti_A  (coefficient of A in ddec projection)
                X * sin_psi,  # ti_B  (coefficient of B in dra projection)
                Y * cos_psi,  # ti_F  (coefficient of F in ddec projection)
                Y * sin_psi,  # ti_G  (coefficient of G in dra projection)
            ],
            axis=-1,
        )

    def sky_orbit(
        self,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        times: Any,
    ) -> tuple[jax.Array, jax.Array]:
        r"""Sky-plane orbital offsets ``(dRA, dDec)`` from the TI constants.

        Mirrors the design-matrix construction
        (``dRA = ti_B * X + ti_G * Y``, ``dDec = ti_A * X + ti_F * Y``) at
        arbitrary times.  Returns bare JAX arrays in the same unit as the
        scalar TI constants in ``linear_values``.
        """
        period = nonlinear_values["period"]
        eccentricity = ustrip(AllowValue, "", nonlinear_values["eccentricity"])
        phase_peri = ustrip(AllowValue, "", nonlinear_values["phase_peri"])

        time_peri = phase_peri * period
        dt = times - time_peri
        M = mean_anomaly(dt, period)
        sin_f_q, cos_f_q = true_anomaly_from_mean(M, eccentricity)
        sin_f = ustrip(AllowValue, "", sin_f_q)
        cos_f = ustrip(AllowValue, "", cos_f_q)

        r_over_a = (1 - eccentricity**2) / (1 + eccentricity * cos_f)
        X = r_over_a * cos_f
        Y = r_over_a * sin_f

        ti_A = linear_values["ti_A"]
        ti_B = linear_values["ti_B"]
        ti_F = linear_values["ti_F"]
        ti_G = linear_values["ti_G"]
        dra = ti_B * X + ti_G * Y
        ddec = ti_A * X + ti_F * Y
        return jnp.asarray(dra), jnp.asarray(ddec)

    def default_prior(
        self,
        *,
        period_min: ScalarQTime | None = None,
        period_max: ScalarQTime | None = None,
        sigma_a0: ScalarQLength | None = None,
        sigma_parallax: ScalarQAngle | None = None,
        sigma_pos: ScalarQAngle | None = None,
        sigma_vtan: ScalarQSpeed | None = None,
        period_ref: ScalarQTime = Q(1.0, "yr"),
        scale_parallax: ScalarQAngle | None = None,
        **kwargs: PriorDist | LinearPriorDist,
    ) -> "HarvPrior":
        """Build a :class:`~harv.models.priors.HarvPrior` with sensible defaults.

        Nonlinear priors:

        - ``period``: log-uniform on ``[period_min, period_max]``.
        - ``eccentricity``: ``TruncatedNormal(0, 0.5, low=0, high=1)``.
        - ``phase_peri``: ``PeriodicUniform(0, 1)``.

        Linear priors:

        - ``ra0``, ``dec0``, ``pmra``, ``pmdec``, ``parallax``: same defaults as
          :meth:`StandardGaiaAstrometry.default_prior`.
        - ``ti_A``, ``ti_B``, ``ti_F``, ``ti_G``: each uses
          :class:`~harv.models.priors.callables.PeriodDependentSemiMajorAxisPrior`,
          the same scaling as ``semi_major_axis`` in
          :class:`StandardGaiaAstrometry`.

        The Jacobian correction
        (:meth:`linear_log_prior_correction`, active when
        ``apply_jacobian_correction=True``) restores the correct posterior
        under a flat-Campbell-elements prior.

        ``scale_parallax`` works as in :meth:`StandardGaiaAstrometry.default_prior`:
        it sets the proper-motion and Thiele-Innes widths from a fixed parallax, so
        ``parallax`` is marginalized.  With the Jacobian correction on, the
        correction is then evaluated at the parallax-marginalized conditional mean
        rather than at each sampled parallax; both are zeroth-order approximations.
        """
        nonlinear: dict[str, NonlinearPriorDist] = {
            "period": _make_period_prior(
                period_min=period_min,
                period_max=period_max,
                period=kwargs.pop("period", None),
            ),
            "eccentricity": HALF_NORMAL_ECC,
            "phase_peri": PeriodicUniform(0.0, 1.0),
        }
        linear_priors: dict[str, LinearPriorDist] = {
            "ra0": _make_pos_prior(
                pos=kwargs.pop("ra0", None), sigma_pos=sigma_pos, name="ra0"
            ),
            "dec0": _make_pos_prior(
                pos=kwargs.pop("dec0", None), sigma_pos=sigma_pos, name="dec0"
            ),
            "pmra": _make_pm_prior(
                pm=kwargs.pop("pmra", None),
                sigma_vtan=sigma_vtan,
                name="pmra",
                scale_parallax=scale_parallax,
            ),
            "pmdec": _make_pm_prior(
                pm=kwargs.pop("pmdec", None),
                sigma_vtan=sigma_vtan,
                name="pmdec",
                scale_parallax=scale_parallax,
            ),
            "parallax": _make_parallax_prior(
                parallax=kwargs.pop("parallax", None),
                sigma_parallax=sigma_parallax,
            ),
        }
        # All four TI constants share the same period/parallax-dependent scale.
        # Per-constant overrides flow through kwargs ("ti_A", ...).
        for name in ("ti_A", "ti_B", "ti_F", "ti_G"):
            override = kwargs.pop(name, None)
            linear_priors[name] = _make_semi_major_axis_prior(
                semi_major_axis=override,
                sigma_a0=None if override is not None else sigma_a0,
                period_ref=period_ref,
                scale_parallax=scale_parallax,
            )
        extension_priors: dict[str, PriorDist] = {}
        _apply_overrides(kwargs, nonlinear, linear_priors, extension_priors)
        return HarvPrior(
            nonlinear_priors=nonlinear,
            linear_priors=linear_priors,
            extension_priors=extension_priors,
        )

    @property
    def applies_linear_prior_correction(self) -> bool:
        """``True`` when ``apply_jacobian_correction`` is set."""
        return self.apply_jacobian_correction

    def linear_log_prior_correction(
        self, posterior: LinearPosterior
    ) -> jax.Array | None:
        r"""Zeroth-order Jacobian correction for the Thiele-Innes change of variables.

        Returns ``None`` (no correction) when ``apply_jacobian_correction=False``.
        Otherwise evaluates :math:`-m \ln(a_0 + \delta_a) - \ln(\sin^2 i + \delta_s)`
        at the conditional-mean Thiele-Innes constants, where :math:`a_0` and
        :math:`\sin^2 i` are derived from the standard identities:

        .. math::

            u &= \tfrac{1}{2}(A^2 + B^2 + F^2 + G^2) \\
            v &= AG - BF \\
            a_0 &= \sqrt{u + \sqrt{\max(u^2 - v^2, 0)}} \\
            \sin^2 i &= 1 - v^2 / a_0^4

        Parameters
        ----------
        posterior
            Conditional posterior of the marginalized linear parameters; only its
            mean is used. Must include ``"ti_A"``, ``"ti_B"``, ``"ti_F"``,
            ``"ti_G"`` when the correction is enabled (ignored when it is disabled).

        Returns
        -------
        jax.Array or None
            Scalar log-correction, or ``None`` when the correction is disabled.
        """
        if not self.apply_jacobian_correction:
            return None

        # __check_init__ guarantees a_floor is not None here; re-narrow for
        # type-checkers and fall back to the documented defaults otherwise.
        a_floor = self.a_floor
        if a_floor is None:  # pragma: no cover - guarded by __check_init__
            msg = "a_floor must be set when apply_jacobian_correction=True"
            raise ValueError(msg)
        sin2i_floor = 0.01 if self.sin2i_floor is None else self.sin2i_floor

        linear_map = dict(zip(posterior.names, posterior.mean, strict=True))
        A = linear_map["ti_A"]
        B = linear_map["ti_B"]
        F = linear_map["ti_F"]
        G = linear_map["ti_G"]

        u = 0.5 * (A**2 + B**2 + F**2 + G**2)
        v = A * G - B * F
        # a0 = sqrt(u + sqrt(max(u² - v², 0)))  [Halbwachs & Pourbaix identity]
        a0 = jnp.sqrt(u + jnp.sqrt(jnp.maximum(u * u - v * v, 0.0)))
        # sin²i = 1 - cos²i = 1 - (v/a0²)²  = 1 - v²/a0⁴
        sin2i = jnp.clip(1.0 - v**2 / jnp.maximum(a0**4, 1e-30), 0.0, None)

        m = 4 if self.log_uniform_in_a else 3
        return -m * jnp.log(a0 + a_floor) - jnp.log(sin2i + sin2i_floor)
