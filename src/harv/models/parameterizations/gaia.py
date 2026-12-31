"""Parameterizations for along-scan astrometry models (Gaia, Hipparcos).

A *parameterization* is an ``eqx.Module`` subclass that declares the
names, units, and roles (linear / nonlinear) of parameters and knows how to
build the corresponding design matrix.
"""

__all__ = (
    "AugmentedThieleInnesAstrometry",
    "StandardAstrometry",
    "StandardGaiaAstrometry",
    "ThieleInnesAstrometry",
    "ThieleInnesGaiaAstrometry",
)

import itertools
from typing import Any, NamedTuple, cast, final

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
    _block_correction_bound,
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
from harv.models.priors.callables import (
    MixtureScaledSemiMajorAxisPrior,
    PeriodDependentSemiMajorAxisPrior,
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
# AugmentedThieleInnesAstrometry's amplitudes z = (Re z+, Im z+, Re z-, Im z-):
# (A, B, F, G) = _Z_TO_TI z, the inverse of _TI_TO_Z (whose rows are orthogonal).
_Z_NAMES = ("ti_z_plus_real", "ti_z_plus_imag", "ti_z_minus_real", "ti_z_minus_imag")
_Z_TO_TI = 2.0 * _TI_TO_Z.T
# Quadrature for ThieleInnesAstrometry's exact prior (docs/spec.md
# §ThieleInnesAstrometry): Gauss-Legendre panels of _TI_N nodes whose edges follow
# the integrand. Outer (U, _ti_outer): _TI_K probes of the log-integrand, max over
# the x in _TI_PROBE_X and the large-amplitude peak, set _TI_G_U ln-U panels over
# where it is within _TI_Y_SIG nats of its top, edges where it crosses _TI_LEVELS_U
# below the top, and a linear panel below where it is _TI_Y_CUT down. Inner (x at
# each U, _ti_inner_panels): _TI_G_S ln-s panels per half above its pair's effective
# posterior width, edges at the data cut-off levels _TI_LEVELS_S, and edges _TI_PEAK
# widths either side of the large-amplitude peak. 40 x 110 nodes; numpy, so only the
# node values are fixed at import.
# ponytail: fixed sizes (4.4e3 nodes, ~2x the old rule's time in a large vmap, less
# under grad): <= 1e-4 nats from brute force for |m| <= 15, cond(S) <= 1e8 and
# z+/z- correlations up to 1 - 1e-8, ~1e-6 on realistic posteriors
# (tests/unit/models/test_thiele_innes_exact.py). Add a static accuracy field if
# at-scale runs need the speed; AugmentedThieleInnesAstrometry is the fast path.
_TI_N = 5
_x, _w = np.polynomial.legendre.leggauss(_TI_N)
_TI_GL = (0.5 * (1.0 + _x), 0.5 * _w)  # nodes, weights on [0, 1]
_TI_K, _TI_PROBE_X = 48, (0.03, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2 - 0.03)
_TI_G_U, _TI_LEVELS_U, _TI_Y_SIG, _TI_Y_CUT = 4, (3.0,), 15.0, 45.0
_TI_G_S, _TI_LEVELS_S, _TI_PEAK = 3, (2.0, 6.0, 15.0), (1.5, 3.5, 7.0)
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
    "ThieleInnesAstrometry's exact prior needs ti_A, ti_B, ti_F and ti_G all "
    "marginalized analytically under Gaussian priors: it is a correction to that "
    "marginalization, and sampled constants would get the Gaussian prior instead. "
    "Marginalize all four (the default with ThieleInnesAstrometry.default_prior), "
    'use StandardAstrometry, or pass orientation_prior="gaussian" to keep '
    "the Gaussian prior on purpose."
)


def _astrometric_linear_priors(
    kwargs: dict[str, Any],
    *,
    sigma_pos: ScalarQAngle | None,
    sigma_vtan: ScalarQSpeed | None,
    sigma_parallax: ScalarQAngle | None,
    scale_parallax: ScalarQAngle | None,
) -> dict[str, LinearPriorDist]:
    """Default ``ra0``, ``dec0``, ``pmra``, ``pmdec``, ``parallax`` priors.

    Shared by every astrometry ``default_prior``; pops any override of these names from
    ``kwargs``.
    """
    return {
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


@final
class StandardAstrometry(AbstractParameterization):
    """Standard along-scan astrometry parameterization.

    The default harv parameterization for along-scan epoch astrometry uses the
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
    >>> from harv.models.parameterizations.gaia import StandardAstrometry
    >>> p = StandardAstrometry()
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
            truncated-prior path and uses one of its two exact
            support-constrained slots.  One evaluation in the rejection sampler
            then costs about 1.3 times as much (measured on a CPU), but 2.3 times
            with the exact prior of ``ThieleInnesAstrometry`` (63 instead of
            28 µs).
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
        >>> prior = hm.StandardAstrometry().default_prior(**scales)
        >>> sorted(pinned_linear_names(prior.linear_priors))
        ['parallax']
        >>> prior = hm.StandardAstrometry().default_prior(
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
            **_astrometric_linear_priors(
                kwargs,
                sigma_pos=sigma_pos,
                sigma_vtan=sigma_vtan,
                sigma_parallax=sigma_parallax,
                scale_parallax=scale_parallax,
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
class ThieleInnesAstrometry(AbstractParameterization):
    r"""Thiele-Innes parameterization for along-scan astrometry.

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

    With ``orientation_prior="exact"`` (the default) the prior is exactly
    :class:`StandardAstrometry`'s: uniform :math:`\omega`, :math:`\Omega` and
    :math:`\cos i`, and a half-normal :math:`a_0` of scale
    :math:`\sigma_a(P, \varpi)`. The constants are marginalized under the Gaussian
    reference :math:`N(0, 2\sigma_a^2)` each, and :meth:`linear_log_prior_correction`
    and :meth:`sample_linear_posterior` turn that into the physical prior exactly, by
    integrating its Gaussian scale mixture over two variables :math:`(U, V)`
    numerically (``docs/spec.md`` §ThieleInnesAstrometry). With
    ``orientation_prior="gaussian"`` the Gaussians on the constants *are* the
    prior. :class:`AugmentedThieleInnesAstrometry` has the same exact prior
    with :math:`(U, V)` sampled instead.

    Parameters
    ----------
    orientation_prior : {"exact", "gaussian"}, optional
        ``"exact"`` (the default) applies the physical prior; ``"gaussian"`` keeps
        the Gaussian priors on the constants. Anything else raises ``ValueError``.

    Examples
    --------
    >>> from harv.models.parameterizations.gaia import ThieleInnesAstrometry
    >>> p = ThieleInnesAstrometry()
    >>> [pp.name for pp in p.nonlinear_params()]
    ['period', 'eccentricity', 'phase_peri']
    >>> [pp.name for pp in p.linear_params()]
    ['ra0', 'dec0', 'pmra', 'pmdec', 'parallax', 'ti_A', 'ti_B', 'ti_F', 'ti_G']
    >>> p.applies_linear_prior_correction
    True

    Gaussian priors on the constants instead of the physical prior:

    >>> ThieleInnesAstrometry(
    ...     orientation_prior="gaussian"
    ... ).applies_linear_prior_correction
    False
    """

    orientation_prior: str = eqx.field(static=True, default="exact")

    def __check_init__(self) -> None:
        if self.orientation_prior not in ("exact", "gaussian"):
            msg = (
                'orientation_prior must be "exact" or "gaussian", got '
                f"{self.orientation_prior!r}."
            )
            raise ValueError(msg)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Unpickle, mapping a v0.2.0 state to the prior it stood for.

        v0.2.0 had no ``orientation_prior``, so its pickles would otherwise pick up
        the class default ``"exact"`` and silently change prior.
        """
        if "orientation_prior" not in state:
            if state.get("apply_jacobian_correction"):
                msg = (
                    "This ThieleInnesAstrometry was pickled by harv v0.2.0 with "
                    "apply_jacobian_correction=True, an approximate correction that "
                    "no longer exists. Build the prior and sampler again with "
                    "ThieleInnesAstrometry(), which applies the exact prior."
                )
                raise ValueError(msg)
            state = {"orientation_prior": "gaussian"}
        self.__dict__.update(state)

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
          :meth:`StandardAstrometry.default_prior`.
        - ``ti_A``, ``ti_B``, ``ti_F``, ``ti_G``: each uses
          :class:`~harv.models.priors.callables.PeriodDependentSemiMajorAxisPrior`,
          the same scaling as ``semi_major_axis`` in
          :class:`StandardAstrometry`.

        With the exact prior on (``orientation_prior="exact"``) these are its
        Gaussian *reference*, of scale :math:`\sqrt{2}\,\sigma_a` each, so that the
        physical prior has :math:`a_0` half-normal of scale :math:`\sigma_a`, as
        ``semi_major_axis`` in :class:`StandardAstrometry`. Override all four
        together, zero-mean with one scale (``TypeError`` for some only). With it off
        each has scale :math:`\sigma_a` and is the prior.

        ``scale_parallax`` works as in :meth:`StandardAstrometry.default_prior`:
        it sets the proper-motion and Thiele-Innes widths from a fixed parallax, so
        ``parallax`` is marginalized (under its truncated ``HalfNormal`` prior, which
        the exact prior handles; spec §ThieleInnesAstrometry).

        Examples
        --------
        >>> from unxt import Q
        >>> from harv.models.parameterizations.gaia import ThieleInnesAstrometry
        >>> prior = ThieleInnesAstrometry().default_prior(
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
            **_astrometric_linear_priors(
                kwargs,
                sigma_pos=sigma_pos,
                sigma_vtan=sigma_vtan,
                sigma_parallax=sigma_parallax,
                scale_parallax=scale_parallax,
            ),
        }
        # All four TI constants share the same period/parallax-dependent scale,
        # the exact prior's reference (sqrt 2 sigma_a) when it is on.
        # Per-constant overrides flow through kwargs ("ti_A", ...).
        n_override = sum(name in kwargs for name in _TI_NAMES)
        if self.applies_linear_prior_correction and 0 < n_override < len(_TI_NAMES):
            msg = (
                "Override ti_A, ti_B, ti_F and ti_G together, with one zero-mean "
                "prior: they are the reference for the exact Thiele-Innes prior."
            )
            raise TypeError(msg)
        if sigma_a0 is not None and self.applies_linear_prior_correction:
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
        """``True`` when the exact prior is on (``orientation_prior="exact"``)."""
        return self.orientation_prior == "exact"

    def _required_marginalized(self) -> tuple[tuple[str, ...], str]:
        """All four constants, when the exact prior is on."""
        if not self.applies_linear_prior_correction:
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
        fixed quadrature (``docs/spec.md`` §ThieleInnesAstrometry). ``None`` when
        the exact prior is off or no constant is marginalized (all fixed by ``Delta``
        priors, the only such case the models let through); raises when only some
        are.

        Examples
        --------
        With no information in the data the correction vanishes:

        >>> import jax.numpy as jnp
        >>> from harv.models.parameterizations.base import LinearPosterior
        >>> from harv.models.parameterizations.gaia import ThieleInnesAstrometry
        >>> names = ("ti_A", "ti_B", "ti_F", "ti_G")
        >>> post = LinearPosterior(
        ...     names, jnp.zeros(4), 2 * jnp.eye(4), jnp.full(4, 2**0.5), jnp.zeros(4)
        ... )
        >>> c = ThieleInnesAstrometry().linear_log_prior_correction(post)
        >>> bool(abs(c) < 1e-4)
        True
        """
        if not self.applies_linear_prior_correction or not set(_TI_NAMES) & set(
            posterior.names
        ):
            return None
        return _ti_ln_correction(_ti_problem(posterior))

    def linear_log_prior_correction_bound(
        self, posterior: LinearPosterior
    ) -> jax.Array | None:
        """Upper bound on :meth:`linear_log_prior_correction`, in closed form."""
        return _block_correction_bound(self, posterior)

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
        if not self.applies_linear_prior_correction or not set(_TI_NAMES) & set(
            posterior.names
        ):
            return None
        return _ti_sample(
            _ti_problem(posterior), key, conditional_draw, use_mean=use_mean
        )


def _ti_from_z(linear: dict[str, Any]) -> dict[str, Any]:
    """``ti_A, ti_B, ti_F, ti_G`` from the ``ti_z_*`` values (arrays or quantities)."""
    zpr, zpi, zmr, zmi = (linear[n] for n in _Z_NAMES)
    return {"ti_A": zpr + zmr, "ti_B": zpi + zmi, "ti_F": zmi - zpi, "ti_G": zpr - zmr}


@final
class AugmentedThieleInnesAstrometry(AbstractParameterization):
    r"""Thiele-Innes astrometry with the exact prior's mixture variables sampled.

    :class:`ThieleInnesAstrometry`'s exact physical prior (uniform
    :math:`\omega`, :math:`\Omega`, :math:`\cos i`, half-normal :math:`a_0` of scale
    :math:`\sigma_a`) is a Gaussian scale mixture over two variables :math:`(U, V)`.
    This parameterization samples them as nonlinear parameters instead of
    integrating them, so the four orbit amplitudes have an exactly Gaussian prior
    and each likelihood call is a plain Gaussian marginalization. The amplitudes are
    the circular components :math:`z_\pm` of the Thiele-Innes constants,
    :math:`z_+ = a_0 (1 + \cos i) e^{i(\Omega+\omega)}/2`,
    :math:`z_- = a_0 (1 - \cos i) e^{i(\Omega-\omega)}/2`
    (``docs/spec.md`` §AugmentedThieleInnesAstrometry).

    - Nonlinear: ``period``, ``eccentricity``, ``phase_peri``, ``ti_u_mixture``,
      ``ti_w_mixture`` (5 params)
    - Linear: ``ra0``, ``dec0``, ``pmra``, ``pmdec``, ``parallax``,
      ``ti_z_plus_real``, ``ti_z_plus_imag``, ``ti_z_minus_real``,
      ``ti_z_minus_imag`` (9 params)

    Examples
    --------
    >>> from harv.models.parameterizations import AugmentedThieleInnesAstrometry
    >>> p = AugmentedThieleInnesAstrometry()
    >>> [pp.name for pp in p.nonlinear_params()]
    ['period', 'eccentricity', 'phase_peri', 'ti_u_mixture', 'ti_w_mixture']
    >>> p.applies_linear_prior_correction
    False
    """

    def params(self) -> tuple[ParamInfo, ...]:
        """All parameters declared by this parameterization (nonlinear first)."""
        return (
            ParamInfo("period", "time"),
            ParamInfo("eccentricity", ""),
            ParamInfo("phase_peri", ""),
            ParamInfo("ti_u_mixture", ""),
            ParamInfo("ti_w_mixture", ""),
            ParamInfo("ra0", "angle", linear=True),
            ParamInfo("dec0", "angle", linear=True),
            ParamInfo("pmra", "angular_speed", linear=True),
            ParamInfo("pmdec", "angular_speed", linear=True),
            ParamInfo("parallax", "angle", linear=True),
            *(ParamInfo(n, "angle", linear=True) for n in _Z_NAMES),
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
        """Build the (n_obs, 9) along-scan design matrix.

        :meth:`ThieleInnesAstrometry.design_matrix`'s columns, the last four
        mapped to the ``ti_z_*`` amplitudes (``A = Re z+ + Re z-``,
        ``G = Re z+ - Re z-``, ``B = Im z+ + Im z-``, ``F = Im z- - Im z+``).
        """
        X = ThieleInnesAstrometry().design_matrix(
            sin_f, cos_f, dt, sin_psi, cos_psi, parallax_factor, nonlinear_values
        )
        return jnp.concatenate([X[:, :5], X[:, 5:] @ jnp.asarray(_Z_TO_TI)], axis=-1)

    def sky_orbit(
        self,
        nonlinear_values: dict[str, Any],
        linear_values: dict[str, jax.Array],
        times: Any,
    ) -> tuple[jax.Array, jax.Array]:
        """Sky-plane orbital offsets ``(dRA, dDec)``, through the Thiele-Innes map."""
        return ThieleInnesAstrometry().sky_orbit(
            nonlinear_values, _ti_from_z(linear_values), times
        )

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
        r"""Build a :class:`~harv.models.priors.HarvPrior` with the exact prior.

        Nonlinear priors: ``period``, ``eccentricity``, ``phase_peri`` as
        :meth:`ThieleInnesAstrometry.default_prior`; ``ti_u_mixture`` and
        ``ti_w_mixture`` ``Uniform(0, 1)``.

        Linear priors: ``ra0``, ``dec0``, ``pmra``, ``pmdec``, ``parallax`` as
        :meth:`StandardAstrometry.default_prior` (including ``scale_parallax``);
        ``ti_z_plus_*`` and ``ti_z_minus_*`` get
        :class:`~harv.models.priors.callables.MixtureScaledSemiMajorAxisPrior`, of
        scale :math:`\sigma_a U \sqrt{V}` and :math:`\sigma_a U \sqrt{1 - V}`, with
        :math:`\sigma_a` the ``semi_major_axis`` width of
        :class:`StandardAstrometry`. Overriding an amplitude prior replaces the
        physical prior with whatever is given; nothing checks it.

        Examples
        --------
        >>> from unxt import Q
        >>> from harv.models.parameterizations import AugmentedThieleInnesAstrometry
        >>> prior = AugmentedThieleInnesAstrometry().default_prior(
        ...     period_min=Q(10.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_a0=Q(1.0, "AU"),
        ...     sigma_parallax=Q(5.0, "mas"),
        ...     sigma_pos=Q(10.0, "mas"),
        ...     sigma_vtan=Q(50.0, "km/s"),
        ... )
        >>> prior.linear_priors["ti_z_minus_imag"].pair
        'minus'
        """
        nonlinear: dict[str, NonlinearPriorDist] = {
            "period": _make_period_prior(
                period_min=period_min,
                period_max=period_max,
                period=kwargs.pop("period", None),
            ),
            "eccentricity": HALF_NORMAL_ECC,
            "phase_peri": PeriodicUniform(0.0, 1.0),
            "ti_u_mixture": dist.Uniform(0.0, 1.0),
            "ti_w_mixture": dist.Uniform(0.0, 1.0),
        }
        linear_priors: dict[str, LinearPriorDist] = {
            **_astrometric_linear_priors(
                kwargs,
                sigma_pos=sigma_pos,
                sigma_vtan=sigma_vtan,
                sigma_parallax=sigma_parallax,
                scale_parallax=scale_parallax,
            ),
        }
        overrides = {n: kwargs.pop(n) for n in _Z_NAMES if n in kwargs}
        for name in _Z_NAMES:
            if name in overrides:
                linear_priors[name] = overrides[name]
                continue
            if sigma_a0 is None:
                msg = f"Must specify either an explicit {name} prior or sigma_a0"
                raise TypeError(msg)
            base = PeriodDependentSemiMajorAxisPrior(
                sigma_a0=sigma_a0, period_ref=period_ref, scale_parallax=scale_parallax
            )
            pair = "plus" if "plus" in name else "minus"
            linear_priors[name] = MixtureScaledSemiMajorAxisPrior(base, pair=pair)
        extension_priors: dict[str, PriorDist] = {}
        _apply_overrides(kwargs, nonlinear, linear_priors, extension_priors)
        return HarvPrior(
            nonlinear_priors=nonlinear,
            linear_priors=linear_priors,
            extension_priors=extension_priors,
        )


# ---------------------------------------------------------------------------
# Exact Thiele-Innes prior (docs/spec.md §ThieleInnesAstrometry)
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
            "ThieleInnesAstrometry's exact prior needs a single Gaussian "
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
                "ThieleInnesAstrometry's exact prior supports one truncated "
                f"marginalized parameter other than the ti_* constants, got {names}."
            )
            raise NotImplementedError(msg)
        c = trunc.constrained[0]
    scale, loc = posterior.prior_scale[idx], posterior.prior_loc[idx]
    # The reference is N(0, 2 sigma_a^2) on each constant, N(0, sigma_a^2 I) on z.
    sigma_a = eqx.error_if(
        scale[0] / np.sqrt(2.0),
        jnp.any(loc != 0) | jnp.any(jnp.abs(scale - scale[0]) > 1e-12 * scale[0]),
        "ThieleInnesAstrometry's exact prior needs zero-mean Gaussian priors of "
        "one scale on ti_A, ti_B, ti_F and ti_G (the reference for its isotropic "
        "orientation prior).",
    )
    to_z = jnp.asarray(_TI_TO_Z) / sigma_a
    cross = posterior.cov[:, idx] @ to_z.T
    S = to_z @ cross[idx]
    # A posterior pinning a combination of z+ and z- to rounding (correlation within
    # ~1e-15 of 1, or exactly singular) leaves minors and Schur complements that
    # round to <= 0. A floor of 1e-14 of the largest variance keeps them positive,
    # far above rounding and far below any width the data can resolve.
    floor = jax.lax.stop_gradient(1e-14 * jnp.max(jnp.abs(jnp.diagonal(S))) + 1e-300)
    return _TIProblem(
        idx,
        posterior.mean,
        posterior.cov,
        to_z,
        to_z @ posterior.mean[idx],
        S + floor * jnp.eye(4),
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


def _ti_ln_box(prob: _TIProblem, mu: jax.Array, var: jax.Array) -> jax.Array:
    """Log mass inside the truncation box of ``N(mu, var)`` on the constrained one."""
    t, c = cast("ResolvedLinearPrior", prob.truncation), cast("int", prob.c)
    # A node whose variance rounds to 0 is a point mass: 0 inside the box, -inf
    # outside. Its sd is replaced by 1 so the division adds no NaN gradient.
    pos = var > 0
    sd = jnp.sqrt(jnp.where(pos, var, 1.0))
    inside = jnp.ones_like(mu, dtype=bool)
    if t.low_finite[c]:
        inside = inside & (mu >= t.low[c])
    if t.high_finite[c]:
        inside = inside & (mu <= t.high[c])
    lo = (t.low[c] - mu) / sd if t.low_finite[c] else jnp.full_like(mu, -jnp.inf)
    hi = (t.high[c] - mu) / sd if t.high_finite[c] else jnp.full_like(mu, jnp.inf)
    point = jnp.where(inside, 0.0, -jnp.inf)
    return jnp.where(pos, _ln_ndtr_interval(lo, hi), point)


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
    # The reference box mass underflows to -inf only absurdly far outside the
    # box (_ln_ndtr_interval); the generalized marginalization gives such a draw
    # log_prob = -inf, and so does this (not -inf - -inf = NaN). Double where, so
    # the unselected branch adds no NaN gradient.
    ok = jnp.isfinite(ln_ref)
    ln_node = out + _ti_ln_box(prob, mu, jnp.maximum(var, 0.0))
    val = ln_node - jnp.where(ok, ln_ref, 0.0)
    # A node term that is not a number (or +inf) gets no weight, not NaN.
    return jnp.where(ok & (val < jnp.inf), val, -jnp.inf)  # NaN < inf is False


def _ti_all_coeffs(prob: _TIProblem) -> tuple[jax.Array, ...]:
    pairs = ((prob.m, prob.m),)
    if prob.c is not None:
        a = prob.cross[prob.c]
        pairs = (*pairs, (a, prob.m), (a, a))
    return _ti_coeffs(prob.S, pairs)


class _TIRule(NamedTuple):
    """Per-evaluation node-placement data of the ``(U, V)`` rule (no gradient).

    For each pair ``p`` (leading axis; 0: ``z+``, 1: ``z-``) the effective 2x2
    posterior of :func:`_ti_pair` is ``mean = m_p - v (c / (lam + B))`` and ``cov =
    S_pp - v diag(1 / (lam + B)) v^T``, with ``lam``, ``q`` the eigenpairs of the
    other pair's block, ``v = S_pq q`` and ``c = q^T m_q``: elementwise in ``B``.
    """

    m_p: jax.Array  # (2, 2)
    S_pp: jax.Array  # (2, 2, 2)
    v: jax.Array  # (2, 2, 2): [pair, component, eigenvector]
    lam: jax.Array  # (2, 2)
    c: jax.Array  # (2, 2)
    k_peak: jax.Array  # (2 * len(_TI_PEAK),) the peak's edges as _ti_inner_panels keys
    offset: jax.Array  # the largest probed log-integrand


def _ti_panels(
    a: jax.Array, b: jax.Array, lin: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Gauss-Legendre nodes ``s`` and weights ``ds`` on the panels ``[a, b]``.

    Uniform in ``s`` where ``lin``, else in ``ln s`` (``0 < a``). Flat ``(k * n,)``
    outputs for ``k`` panels.
    """
    t, w = _TI_GL
    lin = lin | (a <= 0)  # a panel from 0 is linear, whatever rounding said
    a, b, lin = a[:, None], b[:, None], lin[:, None]
    la, lb = jnp.log(jnp.where(lin, b, a)), jnp.log(b)  # log finite where a = 0
    s_ln = jnp.exp(la + (lb - la) * t)
    s = jnp.where(lin, a + (b - a) * t, s_ln)
    ws = jnp.where(lin, (b - a) * w, (lb - la) * w * s_ln)
    # Rounding can leave a degenerate panel a hair negative: weight it zero.
    return s.reshape(-1), jnp.maximum(ws, 0.0).reshape(-1)


def _ti_crossings(
    t: jax.Array, psi: jax.Array, levels: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """First rising and last falling ``t`` where ``psi`` crosses each of ``levels``.

    ``psi`` is sampled on the grid ``t``; interpolated linearly, and the grid ends
    where it never does.
    """
    k = t.size
    above = psi[None, :] >= levels[:, None]
    first = jnp.argmax(above, axis=1)
    last = k - 1 - jnp.argmax(above[:, ::-1], axis=1)

    def at(i: jax.Array, j: jax.Array) -> jax.Array:
        pa, pb = psi[i], psi[j]
        f = jnp.clip((levels - pa) / jnp.where(pb != pa, pb - pa, 1.0), 0.0, 1.0)
        return t[i] + f * (t[j] - t[i])

    return at(jnp.maximum(first - 1, 0), first), at(last, jnp.minimum(last + 1, k - 1))


def _ti_std2(A: jax.Array) -> jax.Array:
    """The two standard deviations (ascending, last axis) of 2x2 covariances."""
    a, b, c = A[..., 0, 0], A[..., 0, 1], A[..., 1, 1]
    mid, h = 0.5 * (a + c), jnp.hypot(0.5 * (a - c), b)
    # Absolute floor: mid itself can round to <= 0 for a pinned direction.
    floor = 1e-30 * jnp.abs(mid[..., None]) + 1e-300
    return jnp.sqrt(jnp.maximum(jnp.stack([mid - h, mid + h], -1), floor))


def _ti_pair(
    m: jax.Array, S: jax.Array, p: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pair ``p``'s (0: ``z+``, 1: ``z-``) posterior given the other's extra prior.

    When the other pair ``q`` has prior variance ``B`` on top of the reference, pair
    ``p`` has mean ``m_p - v (c / (lam + B))`` and covariance ``S_pp - v diag(1 /
    (lam + B)) v^T``: the effective 2x2 problem of the inner rule. Returns ``(m_p,
    S_pp, v, lam, c)``; ``B = inf`` is the marginal, ``B = 0`` the conditional.
    """
    i, j = (0, 2) if p == 0 else (2, 0)
    lam, q = jnp.linalg.eigh(S[j : j + 2, j : j + 2])
    lam = jnp.maximum(lam, 1e-30 * jnp.abs(lam[-1]) + 1e-300)  # 1 / (lam + 0) used
    return (
        m[i : i + 2],
        S[i : i + 2, i : i + 2],
        S[i : i + 2, j : j + 2] @ q,
        lam,
        q.T @ m[j : j + 2],
    )


def _ti_pair_at(rule: _TIRule, B: jax.Array | float) -> tuple[jax.Array, jax.Array]:
    """Both pairs' effective means ``(2, 2)`` and covariances ``(2, 2, 2)`` at ``B``."""
    w = 1 / (rule.lam + B)  # (pair, eigenvector)
    mean = rule.m_p - jnp.sum(rule.v * (rule.c * w)[:, None, :], axis=-1)
    vw = rule.v * w[:, None, :]
    cov = rule.S_pp - jnp.sum(vw[:, :, None, :] * rule.v[:, None, :, :], axis=-1)
    return mean, cov


def _ti_outer(
    prob: _TIProblem, coeffs: tuple[jax.Array, ...]
) -> tuple[jax.Array, jax.Array, _TIRule]:
    r"""Outer (``U``) nodes and weights of the ``(U, V)`` rule, and the inner data.

    The rule is in polar coordinates ``V = sin^2 x`` (uniform ``x``, so no Beta
    endpoint singularity): this outer rule in ``U``, and per ``U`` node the inner
    rule of :func:`_ti_inner_panels`. The integrand changes at the posterior's
    scales (every eigen-, pair and conditional width, so correlations between the
    pairs count), at the data cut-offs ``exp(-|m|^2 / 2 U^2)``, and far from the
    origin it peaks sharply at ``U -> 1``. So ``_TI_K`` probes of the log-integrand
    (max over a few ``x``), spaced in ``ln(U / (1 - U))`` from below the smallest
    scale to ``1 - U = 1 / 20 (|m_+| + |m_-|)^2``, place ln-``U`` panels: evenly
    over where it is within ``_TI_Y_SIG`` of its top, plus edges where it crosses
    ``_TI_LEVELS_U`` below the top, and one linear panel below where it is
    ``_TI_Y_CUT`` down (or below the smallest scale, where it is flat). Node
    placement carries no gradient.

    With a truncated reference whose mean lies outside its box, the box acts as
    data at its edge, pulling ``z`` along its cross-covariance (spec
    §ThieleInnesAstrometry, Truncated references), so the rule is placed for
    ``z``'s mean and covariance given the constrained parameter at the box's
    nearest edge.
    """
    m, S = prob.m, prob.S
    if prob.c is not None:
        t, c = cast("ResolvedLinearPrior", prob.truncation), prob.c
        a, var = prob.cross[c], prob.cov[c, c]
        edge = jnp.clip(prob.mean[c], t.low[c], t.high[c])
        m = m + a * (edge - prob.mean[c]) / var
        S = jnp.where(edge != prob.mean[c], S - jnp.outer(a, a) / var, S)
    m, S = jax.lax.stop_gradient(m), jax.lax.stop_gradient(S)
    lam = jnp.linalg.eigvalsh(S)
    m_p, S_pp, v, lam_q, c = (
        jnp.stack(a) for a in zip(*(_ti_pair(m, S, p) for p in (0, 1)), strict=True)
    )
    rule = _TIRule(m_p, S_pp, v, lam_q, c, jnp.zeros(2 * len(_TI_PEAK)), jnp.zeros(()))
    scales = jnp.concatenate(
        [
            jnp.sqrt(jnp.maximum(lam, 1e-30 * jnp.abs(lam[-1]) + 1e-300)),
            _ti_std2(rule.S_pp).reshape(-1),  # marginal pair widths
            _ti_std2(_ti_pair_at(rule, 0.0)[1]).reshape(-1),  # and conditional
        ]
    )
    s_min = jnp.min(scales)
    rp, rm = jnp.hypot(m[0], m[1]), jnp.hypot(m[2], m[3])
    # Far from the origin the integrand peaks at U = 1, V = r+ / (r+ + r-), with
    # width ~1 / sqrt(h'') in x for h = (r+^2 / sin^2 x + r-^2 / cos^2 x) / 2.
    x_peak = jnp.arctan2(jnp.sqrt(rp), jnp.sqrt(rm))
    sn, cs = jnp.maximum(jnp.sin(x_peak), 1e-3), jnp.maximum(jnp.cos(x_peak), 1e-3)
    h2 = rp**2 * (3 * cs**2 / sn**4 + 1 / sn**2) + rm**2 * (
        3 * sn**2 / cs**4 + 1 / cs**2
    )
    # Probes, in ln(U / (1 - U)) up to 1 - U = 1 / (20 R^2).
    tau = jnp.linspace(
        jnp.log(s_min / 4), jnp.log(jnp.maximum((rp + rm) ** 2, 1.0) * 20.0), _TI_K
    )
    U = jax.nn.sigmoid(tau)
    x = jnp.concatenate([jnp.asarray(_TI_PROBE_X), x_peak[None]])
    lf = jax.lax.stop_gradient(
        _ti_ln_integrand(
            prob, coeffs, (U[:, None] * jnp.sin(x)) ** 2, (U[:, None] * jnp.cos(x)) ** 2
        )
    )
    lf = jnp.where(jnp.isfinite(lf), lf, -1e30)  # -inf: the box mass underflowed
    psi = logsumexp(lf, axis=1) + jnp.log(U) + jnp.log1p(-U)  # per unit tau
    top = jnp.max(psi)
    i_cut = jnp.argmax(psi >= top - _TI_Y_CUT)
    lo = jnp.clip(jnp.maximum(s_min / 2, U[jnp.maximum(i_cut - 1, 0)]), 1e-12, 0.999)
    sig_lo, sig_hi = _ti_crossings(tau, psi, top - jnp.asarray([_TI_Y_SIG]))
    ends = jnp.clip(jax.nn.sigmoid(jnp.concatenate([sig_lo, sig_hi])), lo, 1.0)
    grid = jnp.exp(
        jnp.log(ends[0])
        + (jnp.log(ends[1]) - jnp.log(ends[0])) * jnp.linspace(0, 1, _TI_G_U + 1)
    )
    up, down = _ti_crossings(tau, psi, top - jnp.asarray(_TI_LEVELS_U))
    edges = jnp.sort(
        jnp.concatenate(
            [
                jnp.zeros(1),
                jnp.ones(1),
                grid,
                jnp.clip(jax.nn.sigmoid(jnp.concatenate([up, down])), lo, 1.0),
            ]
        )
    )
    u, wu = _ti_panels(edges[:-1], edges[1:], jnp.arange(edges.size - 1) == 0)
    k = jnp.asarray(_TI_PEAK) / jnp.sqrt(h2 + 1.0)
    x_edges = jnp.clip(jnp.concatenate([x_peak - k, x_peak + k]), 0.0, np.pi / 2)
    offset = jnp.max(lf)
    rule = rule._replace(
        k_peak=jnp.where(
            x_edges <= np.pi / 4,
            2 - 1 / jnp.sin(x_edges) ** 2,
            1 / jnp.cos(x_edges) ** 2 - 2,
        ),
        offset=jnp.where(offset > -1e29, offset, 0.0),
    )
    return u, wu * (2 / np.pi), rule


def _ti_inner_panels(u: jax.Array, rule: _TIRule) -> tuple[jax.Array, ...]:
    """Inner panels at one ``U``: ``(s_a, s_b, linear, first_half)`` per panel.

    Panels in ``V = sin^2 x`` on ``[0, 1]``, each Gauss-Legendre in the smaller scale
    ``s = U sin x`` (or ``U cos x``, past ``V = 1/2``), with ``dx = ds / sqrt(U^2 -
    s^2)``. In the half where ``z+`` (``z-``) has the smaller prior variance ``s^2``,
    the other's is at least ``U^2 / 2``, so that pair sees an effective 2x2 posterior
    (:func:`_ti_pair`) whose widths and mean set the panels: linear below half its
    smallest width (where the integrand is flat), ``_TI_G_S`` ln-``s`` panels above,
    and edges where its data cut-off is ``_TI_LEVELS_S`` below the top. Plus edges
    at ``_TI_PEAK`` widths around the large-amplitude peak. Elementwise but for one
    small sort, as it runs once per outer node.
    """
    top = u / np.sqrt(2.0)
    mean, cov = _ti_pair_at(rule, 0.5 * u**2 / (1 - 0.5 * u**2))
    sd = _ti_std2(cov)  # (pair, 2)
    lo = jnp.clip(sd[:, 0] / 2, 1e-12 * top, top)  # (pair,)
    # where |mean|^2 / 2 (sd^2 + s^2) is a level above its value at the top
    lv, r2, v = jnp.asarray(_TI_LEVELS_S), jnp.sum(mean**2, -1), sd[:, 1] ** 2
    cut2 = 1 / (2 * lv / jnp.maximum(r2, 1e-300)[:, None] + 1 / (v + top**2)[:, None])
    cut = jnp.clip(jnp.sqrt(jnp.maximum(cut2 - v[:, None], 0.0)), lo[:, None], top)
    t = jnp.linspace(0.0, 1.0, _TI_G_S + 1)
    grid = jnp.exp(jnp.log(lo)[:, None] * (1 - t) + jnp.log(top) * t)
    # Sort key, increasing in x and exact near both ends: 2 - U^2 / s^2 in the first
    # half (-inf at x = 0, 0 at pi/4), U^2 / s^2 - 2 in the second (inf at pi/2).
    q = (u / jnp.concatenate([grid, cut], -1)) ** 2
    key = jnp.sort(
        jnp.concatenate(
            [jnp.asarray([-jnp.inf, 0.0, jnp.inf]), 2 - q[0], q[1] - 2, rule.k_peak]
        )
    )
    ka, kb = key[:-1], key[1:]
    first = kb <= 0  # the half where z+ is the small pair
    sa = u / jnp.sqrt(jnp.where(first, 2 - ka, kb + 2))
    sb = u / jnp.sqrt(jnp.where(first, 2 - kb, ka + 2))
    return sa, sb, sb <= jnp.where(first, lo[0], lo[1]) * (1 + 1e-9), first


def _ti_inner_nodes(
    u: jax.Array, sa: jax.Array, sb: jax.Array, lin: jax.Array, first: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Inner nodes ``(d_+, d_-, weight / weight_U)`` on :func:`_ti_inner_panels`."""
    s, ws = _ti_panels(sa, sb, lin)
    small, big = s**2, u**2 - s**2
    first = jnp.repeat(first, _TI_N)
    return (
        jnp.where(first, small, big),
        jnp.where(first, big, small),
        ws / jnp.sqrt(big),
    )


def _ti_ln_correction(prob: _TIProblem) -> jax.Array:
    r"""``ln E_{U,V}[Z(U, V)] - ln Z_ref`` by the fixed rule of :func:`_ti_outer`.

    A scan over the outer panels (``_TI_N`` nodes a step), so a batch never holds
    every node at once, summing in linear space against the largest probed
    log-integrand. Nodes resolve the peak the probes bracket, so none exceeds it by
    more than a few nats; the clamp only guards overflow.
    """
    coeffs = _ti_all_coeffs(prob)
    u, wu, rule = _ti_outer(prob, coeffs)

    def body(total: jax.Array, uw: tuple[jax.Array, jax.Array]) -> tuple:
        u_p, w_p = uw
        panels = jax.vmap(_ti_inner_panels, (0, None))(u_p, rule)
        dp, dm, w = jax.vmap(_ti_inner_nodes)(u_p, *panels)
        ln_f = _ti_ln_integrand(prob, coeffs, dp, dm) - rule.offset
        inner = jnp.sum(w * jnp.exp(jnp.minimum(ln_f, 700.0)), axis=-1)
        return total + jnp.sum(w_p * inner), None

    uw = (u.reshape(-1, _TI_N), wu.reshape(-1, _TI_N))
    total, _ = jax.lax.scan(body, jnp.zeros((), dtype=prob.m.dtype), uw)
    return jnp.log(total) + rule.offset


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
    u, wu, rule = _ti_outer(prob, coeffs)
    panels = jax.vmap(_ti_inner_panels, (0, None))(u, rule)
    dp, dm, w = jax.vmap(_ti_inner_nodes)(u, *panels)
    dp, dm, w = dp.reshape(-1), dm.reshape(-1), (wu[:, None] * w).reshape(-1)
    ln_w = jnp.log(w) + _ti_ln_integrand(prob, coeffs, dp, dm)
    # A non-finite node gets no weight, without changing the others. Every node
    # -inf (the reference box mass underflowed): log_prob is -inf, so the draw is
    # rejected; equal weights keep it finite, as for the generalized conditional.
    ln_w = jnp.where(jnp.isfinite(ln_w), ln_w, -jnp.inf)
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
    t = cast("ResolvedLinearPrior", prob.truncation)
    x_c = _trunc_normal_draw(key_c, mu_c, jnp.sqrt(col[c]), t.low[c], t.high[c])
    return draw + col / col[c] * (x_c - draw[c])


# Back-compat (2026-12 rename): former names, to be deprecated in the future. Kept
# in this module because samplers saved by v0.2.0 name the class by module and name.
# Drop together with the other GaiaAstrometry* aliases.
StandardGaiaAstrometry = StandardAstrometry
ThieleInnesGaiaAstrometry = ThieleInnesAstrometry
