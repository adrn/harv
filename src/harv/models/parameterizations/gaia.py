"""Parameterizations for Gaia epoch-astrometry models.

A *parameterization* is an ``eqx.Module`` subclass that declares the
names, units, and roles (linear / nonlinear) of parameters and knows how to
build the corresponding design matrix.
"""

__all__ = ("StandardGaiaAstrometry", "ThieleInnesGaiaAstrometry")

import itertools
from typing import Any, NamedTuple, final

import equinox as eqx
import jax
import numpy as np
import numpyro.distributions as dist
import quaxed.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp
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
from harv.stats.marginalized import (
    ResolvedLinearPrior,
    _ln_ndtr_interval,
    _trunc_normal_draw,
)

_TI_NAMES = ("ti_A", "ti_B", "ti_F", "ti_G")
# z = R (A, B, F, G) = (Re z+, Im z+, Re z-, Im z-), z+- = (A +- G + i(B -+ F)) / 2.
_TI_TO_Z = 0.5 * np.array(
    [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 1.0, 0.0],
    ]
)
# Quadrature for ThieleInnesGaiaAstrometry's exact prior (docs/spec.md
# §ThieleInnesGaiaAstrometry), see _ti_outer and _ti_inner. Gauss-Legendre orders of
# the outer (U) linear and 1/U panels, and of the inner linear, 1/s and ln s panels:
# ~10^3 nodes, within 1e-4 nats of adaptive quadrature
# (tests/unit/models/test_thiele_innes_exact.py). numpy, so only the node values are
# fixed at import.
# ponytail: fixed orders (~1.2e3 nodes): ~1e-5 in ln Z for realistic cases, degrading
# at a0 >~ 4 sigma_a; lower orders save only ~25% of total cost. Add one static field
# (e.g. prior_quadrature) if at-scale runs need it; apply_jacobian_correction=False is
# the fast path today.
_TI_ORDERS = {"u_lin": 3, "u_inv": 5, "s_lin": 3, "s_inv": 6, "s_ln": 6}
_TI_GL = {
    n: (0.5 * (1.0 + x), 0.5 * w)
    for n in set(_TI_ORDERS.values())
    for x, w in [np.polynomial.legendre.leggauss(n)]
}
# Data cut-off exponents (in units of |m|^2 / 2 s^2) at which panel edges sit, and
# the fraction of the inner range past which it switches from 1/s to ln s.
_TI_Y_CUT, _TI_Y_MID, _TI_SPLIT = 20.0, 4.0, 0.25
# Principal minors of the 4x4 z-block: for each size, the kept indices of every
# subset and the flat (j, k) slot (j, k = how many of the dropped indices are z+,
# z-) of the 3x3 coefficient matrix it adds to; see _ti_coeffs.
_TI_MINORS = {
    n: (
        np.array([keep for keep, _ in group], dtype=int).reshape(len(group), n),
        np.array([jk for _, jk in group]),
    )
    for n in (1, 2, 3, 4)
    for group in [
        [
            (keep, 3 * sum(i < 2 for i in drop) + sum(i >= 2 for i in drop))
            for drop in itertools.combinations(range(4), 4 - n)
            for keep in [tuple(i for i in range(4) if i not in drop)]
        ]
    ]
}
_TI_NOT_MARGINALIZED = (
    "ThieleInnesGaiaAstrometry's exact prior needs ti_A, ti_B, ti_F and ti_G all "
    "marginalized analytically under Gaussian priors: it is a correction to that "
    "marginalization, and sampled constants would get the Gaussian prior instead. "
    "Marginalize all four (the default with ThieleInnesGaiaAstrometry.default_prior), "
    "use StandardGaiaAstrometry, or pass apply_jacobian_correction=False to keep "
    "the Gaussian prior on purpose."
)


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

    With ``apply_jacobian_correction=True`` (the default) the prior is exactly
    :class:`StandardGaiaAstrometry`'s: uniform :math:`\omega`, :math:`\Omega` and
    :math:`\cos i`, and a half-normal :math:`a_0` of scale
    :math:`\sigma_a(P, \varpi)`. The constants are marginalized under the Gaussian
    reference :math:`N(0, 2\sigma_a^2)` each, and :meth:`linear_log_prior_correction`
    and :meth:`sample_linear_posterior` turn that into the physical prior exactly, by
    integrating its Gaussian scale mixture over two variables :math:`(U, V)`
    numerically (``docs/spec.md`` §ThieleInnesGaiaAstrometry). With
    ``apply_jacobian_correction=False`` the Gaussians on the constants *are* the
    prior.

    Parameters
    ----------
    apply_jacobian_correction : bool, optional
        Apply the exact physical prior (default ``True``). The name is kept from the
        zeroth-order Jacobian correction this replaces.

    Examples
    --------
    >>> from harv.models.parameterizations.gaia import ThieleInnesGaiaAstrometry
    >>> p = ThieleInnesGaiaAstrometry()
    >>> [pp.name for pp in p.nonlinear_params()]
    ['period', 'eccentricity', 'phase_peri']
    >>> [pp.name for pp in p.linear_params()]
    ['ra0', 'dec0', 'pmra', 'pmdec', 'parallax', 'ti_A', 'ti_B', 'ti_F', 'ti_G']
    >>> p.applies_linear_prior_correction
    True

    Gaussian priors on the constants instead of the physical prior:

    >>> ThieleInnesGaiaAstrometry(
    ...     apply_jacobian_correction=False
    ... ).applies_linear_prior_correction
    False
    """

    apply_jacobian_correction: bool = eqx.field(static=True, default=True)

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
        r"""Build a :class:`~harv.models.priors.HarvPrior` with sensible defaults.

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

        With the exact prior on (``apply_jacobian_correction=True``) these are its
        Gaussian *reference*, of scale :math:`\sqrt{2}\,\sigma_a` each, so that the
        physical prior has :math:`a_0` half-normal of scale :math:`\sigma_a`, as
        ``semi_major_axis`` in :class:`StandardGaiaAstrometry`. Override all four
        together, zero-mean with one scale (``TypeError`` for some only). With it off
        each has scale :math:`\sigma_a` and is the prior.

        ``scale_parallax`` works as in :meth:`StandardGaiaAstrometry.default_prior`:
        it sets the proper-motion and Thiele-Innes widths from a fixed parallax, so
        ``parallax`` is marginalized (under its truncated ``HalfNormal`` prior, which
        the exact prior handles; spec §ThieleInnesGaiaAstrometry).

        Examples
        --------
        >>> from unxt import Q
        >>> from harv.models.parameterizations.gaia import ThieleInnesGaiaAstrometry
        >>> prior = ThieleInnesGaiaAstrometry().default_prior(
        ...     period_min=Q(10.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_a0=Q(1.0, "AU"),
        ...     sigma_parallax=Q(5.0, "mas"),
        ...     sigma_pos=Q(10.0, "mas"),
        ...     sigma_vtan=Q(50.0, "km/s"),
        ... )
        >>> prior.linear_priors["ti_A"].sigma_a0
        Quantity(Array(1.41421356, dtype=float64), unit='AU')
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
        # All four TI constants share the same period/parallax-dependent scale,
        # the exact prior's reference (sqrt 2 sigma_a) when it is on.
        # Per-constant overrides flow through kwargs ("ti_A", ...).
        n_override = sum(name in kwargs for name in _TI_NAMES)
        if self.apply_jacobian_correction and 0 < n_override < len(_TI_NAMES):
            msg = (
                "Override ti_A, ti_B, ti_F and ti_G together, with one zero-mean "
                "prior: they are the reference for the exact Thiele-Innes prior."
            )
            raise TypeError(msg)
        if sigma_a0 is not None and self.apply_jacobian_correction:
            sigma_a0 = sigma_a0 * np.sqrt(2.0)
        for name in _TI_NAMES:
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
        """``True`` when the exact prior is on (``apply_jacobian_correction``)."""
        return self.apply_jacobian_correction

    def _required_marginalized(self) -> tuple[tuple[str, ...], str]:
        """All four constants, when the exact prior is on."""
        if not self.apply_jacobian_correction:
            return (), ""
        return _TI_NAMES, _TI_NOT_MARGINALIZED

    def linear_log_prior_correction(
        self, posterior: LinearPosterior
    ) -> jax.Array | None:
        r"""Exact log-evidence correction from the Gaussian reference to the prior.

        .. math::

            \ln E_{U,V}\left[\det(M)^{-1/2}
            e^{-m^T C M^{-1} C m / 2}\right],
            \qquad M = D + C S C,\quad C = (I - D)^{1/2}

        with ``(m, S)`` the conditional posterior of ``z = (z_+, z_-) / sigma_a``,
        ``D = diag(d_+, d_+, d_-, d_-)``, ``d_+ = U^2 V``, ``d_- = U^2 (1 - V)``,
        and the expectation over ``U ~ Uniform(0, 1)``, ``V ~ Beta(1/2, 1/2)``, by
        fixed quadrature (``docs/spec.md`` §ThieleInnesGaiaAstrometry). ``None`` when
        the exact prior is off or no constant is marginalized (all fixed); raises when
        only some are.

        Examples
        --------
        With no information in the data the correction vanishes:

        >>> import jax.numpy as jnp
        >>> from harv.models.parameterizations.base import LinearPosterior
        >>> from harv.models.parameterizations.gaia import ThieleInnesGaiaAstrometry
        >>> names = ("ti_A", "ti_B", "ti_F", "ti_G")
        >>> post = LinearPosterior(
        ...     names, jnp.zeros(4), 2 * jnp.eye(4), jnp.full(4, 2**0.5), jnp.zeros(4)
        ... )
        >>> c = ThieleInnesGaiaAstrometry().linear_log_prior_correction(post)
        >>> bool(abs(c) < 1e-4)
        True
        """
        if not self.apply_jacobian_correction or not set(_TI_NAMES) & set(
            posterior.names
        ):
            return None
        return _ti_ln_correction(_ti_problem(posterior))

    def sample_linear_posterior(
        self,
        posterior: LinearPosterior,
        key: jax.Array,
        conditional_draw: jax.Array,
        *,
        use_mean: bool = False,
    ) -> jax.Array | None:
        """Exact draw (or mean) of the linear parameters under the physical prior.

        The posterior is a mixture over the quadrature nodes of the reference
        conditional with precision ``D^-1 - I`` added on ``z``, weighted by the
        integrand of :meth:`linear_log_prior_correction`. Picks a node by weight, then
        moves a reference draw onto that node's Gaussian (Matheron's rule), which
        conditions every linear parameter at once; with a truncated reference, the
        constrained parameter is drawn from its truncated marginal first. ``None``
        when the exact prior is off or no constant is marginalized.
        """
        if not self.apply_jacobian_correction or not set(_TI_NAMES) & set(
            posterior.names
        ):
            return None
        return _ti_sample(
            _ti_problem(posterior), key, conditional_draw, use_mean=use_mean
        )


# ---------------------------------------------------------------------------
# Exact Thiele-Innes prior (docs/spec.md §ThieleInnesGaiaAstrometry)
# ---------------------------------------------------------------------------


class _TIProblem(NamedTuple):
    """The exact prior's inputs, read off a :class:`LinearPosterior`."""

    idx: np.ndarray  # (4,) static positions of ti_A, ti_B, ti_F, ti_G
    mean: jax.Array  # (k,) conditional mean (untruncated)
    cov: jax.Array  # (k, k) conditional covariance (untruncated)
    to_z: jax.Array  # (4, 4) maps (A, B, F, G) to z / sigma_a
    m: jax.Array  # (4,) conditional mean of z / sigma_a
    S: jax.Array  # (4, 4) its covariance
    cross: jax.Array  # (k, 4) Cov(x, z / sigma_a)
    truncation: ResolvedLinearPrior | None
    c: int | None  # static index of the one constrained parameter, if any


def _ti_problem(posterior: LinearPosterior) -> _TIProblem:
    """Check the posterior is one the exact prior covers and rotate it to ``z``."""
    if not set(_TI_NAMES) <= set(posterior.names):
        raise ValueError(_TI_NOT_MARGINALIZED)
    if (
        posterior.cov is None
        or posterior.prior_scale is None
        or posterior.prior_loc is None
    ):
        msg = (
            "ThieleInnesGaiaAstrometry's exact prior needs a single Gaussian "
            "reference prior (at most truncated) on every marginalized linear "
            "parameter; a mixture prior has no single Gaussian conditional."
        )
        raise NotImplementedError(msg)
    idx = np.array([posterior.names.index(n) for n in _TI_NAMES])
    trunc, c = posterior.truncation, None
    if trunc is not None and trunc.constrained:
        if len(trunc.constrained) > 1 or set(trunc.constrained) & set(idx.tolist()):
            names = [posterior.names[i] for i in trunc.constrained]
            msg = (
                "ThieleInnesGaiaAstrometry's exact prior supports one truncated "
                f"marginalized parameter other than the ti_* constants, got {names}."
            )
            raise NotImplementedError(msg)
        c = trunc.constrained[0]
    scale, loc = posterior.prior_scale[idx], posterior.prior_loc[idx]
    # The reference is N(0, 2 sigma_a^2) on each constant, N(0, sigma_a^2 I) on z.
    sigma_a = eqx.error_if(
        scale[0] / np.sqrt(2.0),
        jnp.any(loc != 0) | jnp.any(jnp.abs(scale - scale[0]) > 1e-12 * scale[0]),
        "ThieleInnesGaiaAstrometry's exact prior needs zero-mean Gaussian priors of "
        "one scale on ti_A, ti_B, ti_F and ti_G (the reference for its isotropic "
        "orientation prior).",
    )
    to_z = jnp.asarray(_TI_TO_Z) / sigma_a
    cross = posterior.cov[:, idx] @ to_z.T
    return _TIProblem(
        idx,
        posterior.mean,
        posterior.cov,
        to_z,
        to_z @ posterior.mean[idx],
        to_z @ cross[idx],
        cross,
        trunc,
        c,
    )


def _ti_coeffs(
    S: jax.Array, pairs: tuple[tuple[jax.Array, jax.Array], ...]
) -> tuple[jax.Array, ...]:
    r"""Coefficients of the integrand's polynomials in ``(d_+, d_-)``.

    With ``E = diag(e_+, e_+, e_-, e_-)``, ``e = d / (1 - d)``, the determinant
    lemma expands ``det(E + S)`` and each ``a^T adj(E + S) b`` over the subsets ``T``
    of ``{0, 1, 2, 3}`` as :math:`\sum_T \prod_{i \in T} e_i\, c_T`, with ``c_T`` the
    principal minor of ``S`` on the complement (or ``a^T adj b`` restricted to it).
    Times :math:`\prod_i (1 - d_i)` this is a polynomial in the Bernstein-like basis
    ``((1 - d)^2, d (1 - d), d^2)`` of each of ``d_+``, ``d_-`` with nonnegative
    coefficients for ``a = b``. Returns the ``(3, 3)`` matrix for the determinant,
    then one per pair.
    """
    B = jnp.zeros(9, dtype=S.dtype).at[8].add(1.0)  # T = everything: det of nothing
    Cs = [jnp.zeros(9, dtype=S.dtype) for _ in pairs]
    for keep, jk in _TI_MINORS.values():
        L = jnp.linalg.cholesky(S[keep[:, :, None], keep[:, None, :]])
        det = jnp.prod(jnp.diagonal(L, axis1=-2, axis2=-1), axis=-1) ** 2
        B = B.at[jk].add(det)
        for i, (a, b) in enumerate(pairs):
            ya = solve_triangular(L, a[keep][..., None], lower=True)[..., 0]
            yb = solve_triangular(L, b[keep][..., None], lower=True)[..., 0]
            Cs[i] = Cs[i].at[jk].add(det * jnp.sum(ya * yb, axis=-1))
    return B.reshape(3, 3), *(C.reshape(3, 3) for C in Cs)


def _ti_poly(K: jax.Array, dp: jax.Array, dm: jax.Array) -> jax.Array:
    """Evaluate a :func:`_ti_coeffs` polynomial at ``(d_+, d_-)``, elementwise."""
    bp = ((1 - dp) ** 2, dp * (1 - dp), dp**2)
    bm = ((1 - dm) ** 2, dm * (1 - dm), dm**2)
    return jnp.asarray(sum(K[j, k] * bp[j] * bm[k] for j in range(3) for k in range(3)))


def _ti_box(prob: _TIProblem) -> tuple[ResolvedLinearPrior, int]:
    """The truncation and the constrained index; only called when there is one."""
    if prob.truncation is None or prob.c is None:  # pragma: no cover - guarded
        msg = "no truncated reference parameter"
        raise RuntimeError(msg)
    return prob.truncation, prob.c


def _ti_ln_box(prob: _TIProblem, mu: jax.Array, var: jax.Array) -> jax.Array:
    """Log mass inside the truncation box of ``N(mu, var)`` on the constrained one."""
    t, c = _ti_box(prob)
    sd = jnp.sqrt(var)
    lo = (t.low[c] - mu) / sd if t.low_finite[c] else jnp.full_like(mu, -jnp.inf)
    hi = (t.high[c] - mu) / sd if t.high_finite[c] else jnp.full_like(mu, jnp.inf)
    return _ln_ndtr_interval(lo, hi)


def _ti_ln_integrand(
    prob: _TIProblem, coeffs: tuple[jax.Array, ...], dp: jax.Array, dm: jax.Array
) -> jax.Array:
    """Log of the ``(U, V)`` integrand, ``Z(U, V) / Z_ref``, at ``(d_+, d_-)``."""
    P = _ti_poly(coeffs[0], dp, dm)
    out = -0.5 * jnp.log(P) - 0.5 * _ti_poly(coeffs[1], dp, dm) / P
    if prob.c is None:
        return out
    c = prob.c
    mu = prob.mean[c] - _ti_poly(coeffs[2], dp, dm) / P
    var = prob.cov[c, c] - _ti_poly(coeffs[3], dp, dm) / P
    ln_ref = _ti_ln_box(prob, prob.mean[c], prob.cov[c, c])
    # The reference box mass underflows to -inf when the conditional sits far
    # outside the box; the generalized marginalization gives such a draw
    # log_prob = -inf, and so does this (not -inf - -inf = NaN). Double where, so
    # the unselected branch adds no NaN gradient.
    ok = jnp.isfinite(ln_ref)
    ln_node = out + _ti_ln_box(prob, mu, jnp.maximum(var, 0.0))
    return jnp.where(ok, ln_node - jnp.where(ok, ln_ref, 0.0), -jnp.inf)


def _ti_all_coeffs(prob: _TIProblem) -> tuple[jax.Array, ...]:
    pairs = ((prob.m, prob.m),)
    if prob.c is not None:
        a = prob.cross[prob.c]
        pairs = (*pairs, (a, prob.m), (a, a))
    return _ti_coeffs(prob.S, pairs)


def _ti_panels(
    kind: str, a: jax.Array, b: jax.Array, n: int
) -> tuple[jax.Array, jax.Array]:
    """Gauss-Legendre nodes ``s`` and weights ``ds`` on the panels ``[a, b]``.

    ``kind`` is the variable the rule is uniform in: ``"lin"`` (``s``), ``"inv"``
    (``1/s``; ``a``, ``b`` then bound ``1/s``) or ``"ln"`` (``ln s``). A trailing
    node axis is appended to the broadcast shape of ``a``, ``b``.
    """
    t, w = _TI_GL[n]
    a, b = a[..., None], b[..., None]
    if kind == "lin":
        return a + (b - a) * t, (b - a) * w
    if kind == "inv":
        v = a + (b - a) * t
        return 1 / v, (b - a) * w / v**2
    la, lb = jnp.log(a), jnp.log(b)
    s = jnp.exp(la + (lb - la) * t)
    return s, (lb - la) * w * s


def _ti_cut(mm: jax.Array, top: jax.Array | float, y: float) -> jax.Array:
    """Scale ``s <= top`` below which ``exp(-|m|^2 / 2 s^2)`` is ``e^-y`` of its top."""
    return mm * top / jnp.sqrt(mm**2 + 2 * y * top**2)


def _ti_block_scales(
    m: jax.Array, S: jax.Array, i: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``|m|`` and the smallest and largest posterior std of the 2x2 block at ``i``."""
    a, b, c = S[i, i], S[i, i + 1], S[i + 1, i + 1]
    mid, h = 0.5 * (a + c), jnp.hypot(0.5 * (a - c), b)
    return (
        jnp.hypot(m[i], m[i + 1]),
        jnp.sqrt(jnp.maximum(mid - h, 1e-30 * mid)),
        jnp.sqrt(mid + h),
    )


def _ti_outer(
    m: jax.Array, S: jax.Array
) -> tuple[jax.Array, jax.Array, tuple[tuple[jax.Array, ...], ...]]:
    r"""Outer (``U``) nodes and weights of the ``(U, V)`` rule, and the pairs' scales.

    The rule is in polar coordinates ``V = sin^2 x`` (uniform ``x``, so no Beta
    endpoint singularity): this outer rule in ``U``, and per ``U`` node the inner
    rule of :func:`_ti_inner`. Each axis is Gauss-Legendre in ``s`` below its
    smallest scale (where the data cut-off ``exp(-|m|^2 / 2 s^2)`` reaches ``e^-20``,
    or half the posterior width), then in ``1/s``, where a Gaussian cut-off and
    power-law tails are smooth, with edges at the pairs' ``|m|`` and widths. Node
    placement carries no gradient.
    """
    m, S = jax.lax.stop_gradient(m), jax.lax.stop_gradient(S)
    pairs = (_ti_block_scales(m, S, 0), _ti_block_scales(m, S, 2))
    mt = jnp.linalg.norm(m)
    lo1 = [jnp.maximum(_ti_cut(mm, 1.0, _TI_Y_CUT), wl / 2) for mm, wl, _ in pairs]
    hi1 = [
        jnp.maximum(jnp.maximum(lo, mm), wh)
        for lo, (mm, _, wh) in zip(lo1, pairs, strict=True)
    ]
    lo_u = jnp.clip(
        jnp.maximum(jnp.minimum(*lo1), _ti_cut(mt, 1.0, _TI_Y_CUT)), 1e-12, 1.0
    )
    mids = jnp.stack([jnp.maximum(*lo1), hi1[0], hi1[1], _ti_cut(mt, 1.0, _TI_Y_MID)])
    edges = jnp.sort(
        jnp.concatenate([jnp.ones(1), 1 / jnp.clip(mids, lo_u, 1.0), 1 / lo_u[None]])
    )
    u_lin, w_lin = _ti_panels("lin", jnp.zeros(()), lo_u, _TI_ORDERS["u_lin"])
    u_inv, w_inv = _ti_panels("inv", edges[:-1], edges[1:], _TI_ORDERS["u_inv"])
    u = jnp.concatenate([u_lin, u_inv.reshape(-1)])
    wu = jnp.concatenate([w_lin, w_inv.reshape(-1)]) * (2 / np.pi)
    return u, wu, pairs


def _ti_inner(
    u: jax.Array, pairs: tuple[tuple[jax.Array, ...], ...]
) -> list[tuple[jax.Array, jax.Array, jax.Array]]:
    """Inner nodes at one ``U``: groups of ``(d_+, d_-, weight / weight_U)``.

    In the smaller scale ``s = U sin x`` (or ``U cos x``) on ``[0, U / sqrt 2]``,
    with ``dx = ds / sqrt(U^2 - s^2)``: linear below the pair's smallest scale, in
    ``1/s`` up to a quarter of the range, then in ``ln s``, where the other pair's
    scale changes.
    """
    top = u / np.sqrt(2.0)
    split = _TI_SPLIT * top
    groups = []
    for pair, (mm, wl, wh) in enumerate(pairs):
        lo = jnp.clip(
            jnp.maximum(_ti_cut(mm, top, _TI_Y_CUT), wl / 2), 1e-12 * top, split
        )
        hi = jnp.clip(jnp.maximum(jnp.maximum(lo, mm), wh), lo, split)
        s_inv, w_inv = _ti_panels(
            "inv",
            jnp.stack([1 / split, 1 / hi]),
            jnp.stack([1 / hi, 1 / lo]),
            _TI_ORDERS["s_inv"],
        )
        for s, ws in (
            _ti_panels("lin", jnp.zeros(()), lo, _TI_ORDERS["s_lin"]),
            (s_inv.reshape(-1), w_inv.reshape(-1)),
            _ti_panels("ln", split, top, _TI_ORDERS["s_ln"]),
        ):
            small, big = s**2, u**2 - s**2
            w = ws / jnp.sqrt(big)
            groups.append((small, big, w) if pair == 0 else (big, small, w))
    return groups


def _ti_ln_correction(prob: _TIProblem) -> jax.Array:
    r"""``ln E_{U,V}[Z(U, V)] - ln Z_ref`` by the fixed rule of :func:`_ti_outer`.

    A scan over the outer nodes, so a batch never holds every node at once, summing
    in linear space against a per-call offset: the largest log-integrand at a few
    fixed probe points. The integrand is a convex combination of minors over the
    Savage-Dickey-like ``det``, so no node exceeds the offset by more than a few tens
    of nats unless the data put the orbit tens of ``sigma_a`` out, where the clamp
    only loses what is already ``e^-700``.
    """
    coeffs = _ti_all_coeffs(prob)
    probe = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.25, 0.25]])
    offset = jax.lax.stop_gradient(
        jnp.max(_ti_ln_integrand(prob, coeffs, probe[:, 0], probe[:, 1]))
    )
    offset = jnp.where(jnp.isfinite(offset), offset, 0.0)  # all -inf: total is 0
    u, wu, pairs = _ti_outer(prob.m, prob.S)

    def body(total: jax.Array, uw: tuple[jax.Array, jax.Array]) -> tuple:
        u_i, w_i = uw
        inner = sum(
            jnp.sum(
                w
                * jnp.exp(
                    jnp.minimum(_ti_ln_integrand(prob, coeffs, dp, dm) - offset, 700.0)
                )
            )
            for dp, dm, w in _ti_inner(u_i, pairs)
        )
        return total + w_i * inner, None

    total, _ = jax.lax.scan(body, jnp.zeros((), dtype=prob.m.dtype), (u, wu))
    return jnp.log(total) + offset


def _ti_sample(
    prob: _TIProblem,
    key: jax.Array,
    conditional_draw: jax.Array,
    *,
    use_mean: bool,
) -> jax.Array:
    """Exact draw (or mean) of the linear parameters; see ``sample_linear_posterior``.

    Node ``i`` adds precision ``D_i^-1 - I`` on ``z``, i.e. a pseudo-observation
    ``z = 0`` with variance ``E_i = D_i (I - D_i)^-1``, so its Gaussian has mean
    ``mean - cross (S + E_i)^-1 m`` and covariance
    ``cov - cross (S + E_i)^-1 cross^T``.
    """
    coeffs = _ti_all_coeffs(prob)
    u, wu, pairs = _ti_outer(prob.m, prob.S)
    groups = jax.vmap(_ti_inner, (0, None))(u, pairs)
    dp = jnp.concatenate([g[0].reshape(-1) for g in groups])
    dm = jnp.concatenate([g[1].reshape(-1) for g in groups])
    w = jnp.concatenate([(wu[:, None] * g[2]).reshape(-1) for g in groups])
    ln_w = jnp.log(w) + _ti_ln_integrand(prob, coeffs, dp, dm)
    # Every node -inf (the reference box mass underflowed): log_prob is -inf, so
    # the draw is rejected; equal weights keep it finite, as for the generalized
    # conditional.
    ln_w = jnp.where(jnp.isfinite(logsumexp(ln_w)), ln_w, 0.0)
    e = jnp.stack([dp, dp, dm, dm], -1) / (1 - jnp.stack([dp, dp, dm, dm], -1))

    def solve(e_i: jax.Array, rhs: jax.Array) -> jax.Array:
        return jnp.linalg.solve(prob.S + jnp.diag(e_i), rhs)

    c = prob.c
    if use_mean:
        means = prob.mean - jax.vmap(solve, (0, None))(e, prob.m) @ prob.cross.T
        if c is not None:
            cols = (
                prob.cov[:, c]
                - jax.vmap(solve, (0, None))(e, prob.cross[c]) @ prob.cross.T
            )
            shift = jax.vmap(jax.grad(lambda mu, v: _ti_ln_box(prob, mu, v)))(
                means[:, c], cols[:, c]
            )
            # NaN where a node's box mass underflows (zero weight): drop it there.
            shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
            means = means + cols * shift[:, None]
        return jax.nn.softmax(ln_w) @ means

    key_node, key_eta, key_ref, key_c = jax.random.split(key, 4)
    e_i = e[jax.random.categorical(key_node, ln_w)]
    ref = conditional_draw
    if c is not None:  # conditional_draw is truncated; Matheron needs the Gaussian
        eta = jax.random.normal(key_ref, prob.mean.shape, dtype=prob.mean.dtype)
        ref = prob.mean + jnp.linalg.cholesky(prob.cov) @ eta
    eta = jax.random.normal(key_eta, (4,), dtype=prob.mean.dtype)
    draw = ref - prob.cross @ solve(
        e_i, prob.to_z @ ref[prob.idx] + jnp.sqrt(e_i) * eta
    )
    if c is None:
        return draw
    col = prob.cov[:, c] - prob.cross @ solve(e_i, prob.cross[c])
    mu_c = prob.mean[c] - prob.cross[c] @ solve(e_i, prob.m)
    t, _ = _ti_box(prob)
    x_c = _trunc_normal_draw(key_c, mu_c, jnp.sqrt(col[c]), t.low[c], t.high[c])
    return draw + col / col[c] * (x_c - draw[c])
