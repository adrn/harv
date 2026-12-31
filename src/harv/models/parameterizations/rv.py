"""Parameterizations for radial-velocity (RV) models.

A *parameterization* is an ``eqx.Module`` subclass that declares:

- The names, units, and roles (linear/nonlinear) of parameters.
- How to build the design matrix from data and nonlinear parameter values.

Multiple parameterizations exist for the same physical observable when users
want alternative coordinate choices (e.g. ``(K, omega)`` vs
``(sqrt(e)*cos(omega), sqrt(e)*sin(omega))``).
"""

__all__ = ("SqrtEccRV", "StandardRV", "ThieleInnesRV")

from typing import Any, final

import equinox as eqx
import jax
import numpy as np
import quaxed.numpy as jnp
from jax.scipy.special import logsumexp
from unxt import Q
from unxt.quantity import AllowValue, ustrip

from harv.custom_types import ScalarQSpeed, ScalarQTime
from harv.distributions import QuantityDistribution, joint
from harv.kepler.orbits import ecc_omega_from_sqrte_cosw_sinw, rv_shape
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
    _make_period_prior,
    _make_rv_semiamp_prior,
    _make_vsys_prior,
)
from harv.stats import HalfNormalDisk, PeriodicUniform
from harv.stats.eccentricity import HALF_NORMAL_ECC

# Quadrature for ThieleInnesRV's E_post[1/K] (docs/spec.md §ThieleInnesRV), see
# _inv_k_terms. numpy, not jax, so only the node values are fixed at import (as in
# harv.stats.marginalized). 16 nodes a panel keep the log integral within 1e-8 of
# adaptive quadrature for posterior std ratios up to 1e8 when m != 0. With m ~ 0 the
# cancellation in det(S) dominates: within 1e-9 up to cond(S) = 1e8 (std ratio 1e4),
# ~2e-8 at 1e12, ~1e-6 at 1e13, and capped by the 1e-14 eigenvalue floor beyond
# (measured; tests/unit/models/test_thiele_innes_rv.py).
_INV_K_GL_NODES, _INV_K_GL_WEIGHTS = np.polynomial.legendre.leggauss(16)
_LN_INV_K_GL_WEIGHTS = np.log(_INV_K_GL_WEIGHTS)
# Past the u where the exponent of the integrand exceeds this, it is < e^-40.
_INV_K_CUT = 40.0
_KCOSW_KSINW = ("rv_kcosw", "rv_ksinw")


@final
class StandardRV(AbstractParameterization):
    """Standard RV parameterization.

    The default harv parameterization for radial velocity modeling uses the following
    Keplerian parameters:

        - Nonlinear:
            - ``period`` - orbital period
            - ``eccentricity`` - orbital eccentricity
            - ``phase_peri`` - phase at which the mean anomaly is zero (i.e.
              periastron passage), using a time system relative to the data's reference
              time
            - ``arg_peri`` - argument of periastron
        - Linear:
            - ``rv_semiamp`` - sometimes called "K", the RV semi-amplitude
            - ``v_sys`` - systemic velocity

    The design matrix has shape ``(n_obs, 2)`` with columns ``[zd(t), 1]`` where
    ``zd(t) = cos(omega + f(t)) + e * cos(omega)`` is the RV shape function.

    Examples
    --------
    >>> from harv.models.parameterizations.rv import StandardRV
    >>> p = StandardRV()
    >>> [pp.name for pp in p.params()]
    ['period', 'eccentricity', 'phase_peri', 'arg_peri', 'rv_semiamp', 'v_sys']
    """

    def params(self) -> tuple[ParamInfo, ...]:
        """All parameters declared by this parameterization (nonlinear first)."""
        return (
            ParamInfo("period", "time"),
            ParamInfo("eccentricity", ""),
            ParamInfo("phase_peri", ""),
            ParamInfo("arg_peri", "angle"),
            ParamInfo("rv_semiamp", "speed", linear=True),
            ParamInfo("v_sys", "speed", linear=True),
        )

    def eccentricity(self, nonlinear_values: dict[str, Any]) -> Any:
        """Return the orbital eccentricity from nonlinear values."""
        return nonlinear_values["eccentricity"]

    def phase_peri(self, nonlinear_values: dict[str, Any]) -> Any:
        """Return the periastron phase from nonlinear values."""
        return nonlinear_values["phase_peri"]

    def strip_nonlinear_for_design(
        self, nonlinear_values: dict[str, Any]
    ) -> dict[str, Any]:
        """Return nonlinear_values with units stripped for ``design_matrix``."""
        d = dict(nonlinear_values)
        d["eccentricity"] = ustrip(AllowValue, "", nonlinear_values["eccentricity"])
        d["arg_peri"] = ustrip(AllowValue, "rad", nonlinear_values["arg_peri"])
        return d

    def design_matrix(
        self,
        sin_f: jax.Array,
        cos_f: jax.Array,
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        """Build (n_obs, 2) design matrix: columns [rv_shape, 1].

        Parameters
        ----------
        sin_f
            Sine of true anomaly (unit-stripped).
        cos_f
            Cosine of true anomaly (unit-stripped).
        nonlinear_values
            Must contain ``"eccentricity"`` and ``"arg_peri"`` (both unit-stripped
            scalars).

        Returns
        -------
            Design matrix block, shape ``(n_obs, 2)``.
        """
        rv_col = rv_shape(
            sin_f, cos_f, nonlinear_values["eccentricity"], nonlinear_values["arg_peri"]
        )
        return jnp.column_stack([rv_col, jnp.ones_like(rv_col)])

    def default_prior(
        self,
        *,
        period_min: ScalarQTime | None = None,
        period_max: ScalarQTime | None = None,
        sigma_K0: ScalarQSpeed | None = None,
        sigma_v0: ScalarQSpeed | None = None,
        period_ref: ScalarQTime = Q(1.0, "yr"),
        **kwargs: NonlinearPriorDist | LinearPriorDist,
    ) -> "HarvPrior":
        """Build a :class:`~harv.models.priors.HarvPrior` with sensible defaults.

        Parameters
        ----------
        period_min, period_max
            Log-uniform period bounds.
        sigma_K0
            RV semi-amplitude scale at reference period ``period_ref``.
        sigma_v0
            Systemic-velocity prior scale.
        period_ref
            Reference period for the period-dependent ``rv_semiamp`` prior.
        **kwargs
            Per-parameter prior overrides or extension priors.
        """
        nonlinear: dict[str, NonlinearPriorDist] = {
            "period": _make_period_prior(
                period_min=period_min,
                period_max=period_max,
                period=kwargs.pop("period", None),
            ),
            "eccentricity": HALF_NORMAL_ECC,
            "phase_peri": PeriodicUniform(0.0, 1.0),
            "arg_peri": QuantityDistribution(PeriodicUniform(0.0, 2.0 * jnp.pi), "rad"),
        }
        linear_priors: dict[str, LinearPriorDist] = {
            "rv_semiamp": _make_rv_semiamp_prior(
                rv_semiamp=kwargs.pop("rv_semiamp", None),
                sigma_K0=sigma_K0,
                period_ref=period_ref,
            ),
            "v_sys": _make_vsys_prior(
                v_sys=kwargs.pop("v_sys", None),
                sigma_v0=sigma_v0,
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
class SqrtEccRV(AbstractParameterization):
    """Alternative RV parameterization using ``sqrt(e)*cos(w)`` and ``sqrt(e)*sin(w)``.

    Replaces ``(eccentricity, arg_peri)`` with ``(sqrte_cosw, sqrte_sinw)`` =
    ``(sqrt(e)*cos(omega), sqrt(e)*sin(omega))`` and ``phase_peri`` with the mean
    longitude at the reference time, ``lambda = omega - 2*pi*phase_peri``. Near
    ``e = 0`` the data pin ``lambda`` but not ``omega`` or ``phase_peri`` separately,
    so this has much better sampling geometry for low eccentricities. The ``sqrt(e)``
    makes common eccentricity priors nearly flat on the disk (``docs/spec.md``
    §SqrtEccRV):

        - Nonlinear:
            - ``period`` - the orbital period
            - ``sqrte_cosw`` - ``sqrt(e)`` times cosine of argument of periastron
            - ``sqrte_sinw`` - ``sqrt(e)`` times sine of argument of periastron
            - ``mean_longitude`` - the mean longitude ``omega + M`` at the data's
              reference time (an angle)
        - Linear:
            - ``rv_semiamp`` - sometimes called "K", the RV semi-amplitude
            - ``v_sys`` - the systemic velocity

    Examples
    --------
    >>> from harv.models.parameterizations.rv import SqrtEccRV
    >>> p = SqrtEccRV()
    >>> [pi.name for pi in p.params()]
    ['period', 'sqrte_cosw', 'sqrte_sinw', 'mean_longitude', 'rv_semiamp', 'v_sys']
    """

    def params(self) -> tuple[ParamInfo, ...]:
        """All parameters declared by this parameterization (nonlinear first)."""
        return (
            ParamInfo("period", "time"),
            ParamInfo("sqrte_cosw", ""),
            ParamInfo("sqrte_sinw", ""),
            ParamInfo("mean_longitude", "angle"),
            ParamInfo("rv_semiamp", "speed", linear=True),
            ParamInfo("v_sys", "speed", linear=True),
        )

    def _ecc_omega(self, nonlinear_values: dict[str, Any]) -> tuple[Any, Any]:
        """Return unit-stripped ``(e, omega)`` from ``(sqrte_cosw, sqrte_sinw)``."""
        ecc, arg_peri = ecc_omega_from_sqrte_cosw_sinw(
            Q(ustrip(AllowValue, "", nonlinear_values["sqrte_cosw"]), ""),
            Q(ustrip(AllowValue, "", nonlinear_values["sqrte_sinw"]), ""),
        )
        return ustrip("", ecc), ustrip("rad", arg_peri)

    def eccentricity(self, nonlinear_values: dict[str, Any]) -> Any:
        """Return the orbital eccentricity, ``sqrte_cosw**2 + sqrte_sinw**2``."""
        return self._ecc_omega(nonlinear_values)[0]

    def phase_peri(self, nonlinear_values: dict[str, Any]) -> Any:
        """Return the periastron phase, ``(omega - mean_longitude) / (2*pi)``."""
        arg_peri = self._ecc_omega(nonlinear_values)[1]
        mean_longitude = ustrip(AllowValue, "rad", nonlinear_values["mean_longitude"])
        return (arg_peri - mean_longitude) / (2 * jnp.pi)

    def derived_eccentricity(self, nonlinear_values: dict[str, Any]) -> Any:
        """Recover ``eccentricity`` for priors that expect the standard names.

        This parameterization carries ``(sqrte_cosw, sqrte_sinw)`` rather than
        ``(eccentricity, arg_peri)``, so callable linear priors that depend on
        eccentricity -- the default ``rv_semiamp`` prior among them -- have no
        ``eccentricity`` key to read. See
        :meth:`~harv.models.parameterizations.base.AbstractParameterization.derived_eccentricity`.
        """
        return self.eccentricity(nonlinear_values)

    def strip_nonlinear_for_design(
        self, nonlinear_values: dict[str, Any]
    ) -> dict[str, Any]:
        """Return nonlinear_values with units stripped for ``design_matrix``."""
        d = dict(nonlinear_values)
        d["sqrte_cosw"] = ustrip(AllowValue, "", nonlinear_values["sqrte_cosw"])
        d["sqrte_sinw"] = ustrip(AllowValue, "", nonlinear_values["sqrte_sinw"])
        return d

    def design_matrix(
        self,
        sin_f: jax.Array,
        cos_f: jax.Array,
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        """Build (n_obs, 2) design matrix from ``sqrte_cosw`` / ``sqrte_sinw``.

        Parameters
        ----------
        sin_f
            Sine of true anomaly (unit-stripped).
        cos_f
            Cosine of true anomaly (unit-stripped).
        nonlinear_values
            Must contain ``"sqrte_cosw"`` and ``"sqrte_sinw"`` (dimensionless
            scalars). The eccentricity and arg_peri are derived internally.

        Returns
        -------
            Design matrix block, shape ``(n_obs, 2)``.
        """
        ecc, arg_peri = self._ecc_omega(nonlinear_values)
        rv_col = rv_shape(sin_f, cos_f, ecc, arg_peri)
        return jnp.column_stack([rv_col, jnp.ones_like(rv_col)])

    def default_prior(
        self,
        *,
        period_min: ScalarQTime | None = None,
        period_max: ScalarQTime | None = None,
        sigma_K0: ScalarQSpeed | None = None,
        sigma_v0: ScalarQSpeed | None = None,
        period_ref: ScalarQTime = Q(1.0, "yr"),
        **kwargs: NonlinearPriorDist | LinearPriorDist,
    ) -> "HarvPrior":
        """Build a :class:`~harv.models.priors.HarvPrior` with sensible defaults.

        Nonlinear priors:

        - ``period``: log-uniform on ``[period_min, period_max]``.
        - ``sqrte_cosw``, ``sqrte_sinw``:
          ``joint(("sqrte_cosw", "sqrte_sinw"), HalfNormalDisk())``,
          ``e ~ TruncatedNormal(0, 0.5, low=0, high=1)`` with uniform ``omega``, so
          every draw is a bound orbit (``e < 1``).
        - ``mean_longitude``: ``PeriodicUniform(0, 2*pi)`` in ``rad``.

        Linear priors are the same as :meth:`StandardRV.default_prior`.

        This matches :meth:`StandardRV.default_prior`, so both parameterizations
        target the same posterior.  Override ``sqrte_cosw`` and ``sqrte_sinw``
        together (e.g. ``**joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk())`` for a
        uniform ``e``): replacing only one raises ``ValueError``.

        Examples
        --------
        >>> import jax
        >>> import quaxed.numpy as jnp
        >>> from unxt import Q
        >>> from harv import SqrtEccRV
        >>> prior = SqrtEccRV().default_prior(
        ...     period_min=Q(2.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ...     sigma_v0=Q(50.0, "km/s"),
        ... )
        >>> s = prior.sample_nonlinear(1000, key=jax.random.key(0))
        >>> bool(jnp.all(s["sqrte_cosw"] ** 2 + s["sqrte_sinw"] ** 2 < 1))
        True
        """
        if "phase_peri" in kwargs:
            # Would otherwise land in extension_priors and be silently ignored.
            msg = (
                "SqrtEccRV has no phase_peri: it samples mean_longitude "
                "(omega - 2*pi*phase_peri). Override mean_longitude instead."
            )
            raise TypeError(msg)
        nonlinear: dict[str, NonlinearPriorDist] = {
            "period": _make_period_prior(
                period_min=period_min,
                period_max=period_max,
                period=kwargs.pop("period", None),
            ),
            **joint(("sqrte_cosw", "sqrte_sinw"), HalfNormalDisk()),
            "mean_longitude": QuantityDistribution(
                PeriodicUniform(0.0, 2.0 * jnp.pi), "rad"
            ),
        }
        linear_priors: dict[str, LinearPriorDist] = {
            "rv_semiamp": _make_rv_semiamp_prior(
                rv_semiamp=kwargs.pop("rv_semiamp", None),
                sigma_K0=sigma_K0,
                period_ref=period_ref,
            ),
            "v_sys": _make_vsys_prior(
                v_sys=kwargs.pop("v_sys", None),
                sigma_v0=sigma_v0,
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
class ThieleInnesRV(AbstractParameterization):
    r"""RV parameterization with linear orbit amplitudes, the RV Thiele-Innes analogue.

    Writes ``K [cos(omega + f) + e cos(omega)]`` as
    ``rv_kcosw (cos f + e) - rv_ksinw sin f``, so ``arg_peri`` leaves the sampled
    set (``docs/spec.md`` §ThieleInnesRV):

        - Nonlinear: ``period``, ``eccentricity``, ``phase_peri`` (as in
          :class:`StandardRV`)
        - Linear:
            - ``rv_kcosw``, ``rv_ksinw`` - ``K cos(omega)`` and ``K sin(omega)``
            - ``v_sys`` - systemic velocity

    The prior is exactly :class:`StandardRV`'s (Gaussian ``K`` of scale
    ``sigma_K(P, e)``, uniform ``omega``). The amplitudes are marginalized under the
    Gaussian reference ``N(0, sigma_K^2)`` each, and
    :meth:`linear_log_prior_correction` and :meth:`sample_linear_posterior` turn
    that into the physical prior exactly. Convert samples to ``(K, omega)`` with
    ``Samples.convert_parameterization(source=ThieleInnesRV(), target=StandardRV())``.

    Examples
    --------
    >>> from harv.models.parameterizations.rv import ThieleInnesRV
    >>> [p.name for p in ThieleInnesRV().params()]
    ['period', 'eccentricity', 'phase_peri', 'rv_kcosw', 'rv_ksinw', 'v_sys']
    """

    def params(self) -> tuple[ParamInfo, ...]:
        """All parameters declared by this parameterization (nonlinear first)."""
        return (
            ParamInfo("period", "time"),
            ParamInfo("eccentricity", ""),
            ParamInfo("phase_peri", ""),
            ParamInfo("rv_kcosw", "speed", linear=True),
            ParamInfo("rv_ksinw", "speed", linear=True),
            ParamInfo("v_sys", "speed", linear=True),
        )

    def eccentricity(self, nonlinear_values: dict[str, Any]) -> Any:
        """Return the orbital eccentricity from nonlinear values."""
        return nonlinear_values["eccentricity"]

    def phase_peri(self, nonlinear_values: dict[str, Any]) -> Any:
        """Return the periastron phase from nonlinear values."""
        return nonlinear_values["phase_peri"]

    def strip_nonlinear_for_design(
        self, nonlinear_values: dict[str, Any]
    ) -> dict[str, Any]:
        """Return nonlinear_values with units stripped for ``design_matrix``."""
        d = dict(nonlinear_values)
        d["eccentricity"] = ustrip(AllowValue, "", nonlinear_values["eccentricity"])
        return d

    def design_matrix(
        self,
        sin_f: jax.Array,
        cos_f: jax.Array,
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        """Build the (n_obs, 3) design matrix: columns ``[cos f + e, -sin f, 1]``.

        Parameters
        ----------
        sin_f
            Sine of true anomaly (unit-stripped).
        cos_f
            Cosine of true anomaly (unit-stripped).
        nonlinear_values
            Must contain ``"eccentricity"`` (a unit-stripped scalar).

        Returns
        -------
            Design matrix block, shape ``(n_obs, 3)``.
        """
        ecc = nonlinear_values["eccentricity"]
        return jnp.column_stack([cos_f + ecc, -sin_f, jnp.ones_like(cos_f)])

    def default_prior(
        self,
        *,
        period_min: ScalarQTime | None = None,
        period_max: ScalarQTime | None = None,
        sigma_K0: ScalarQSpeed | None = None,
        sigma_v0: ScalarQSpeed | None = None,
        period_ref: ScalarQTime = Q(1.0, "yr"),
        **kwargs: NonlinearPriorDist | LinearPriorDist,
    ) -> "HarvPrior":
        """Build a :class:`~harv.models.priors.HarvPrior` with sensible defaults.

        As :meth:`StandardRV.default_prior` without ``arg_peri``, and with
        ``rv_kcosw`` and ``rv_ksinw`` each getting the ``PeriodDependentKPrior``
        that ``StandardRV`` puts on ``rv_semiamp``. Keep that pair zero-mean and of
        equal scale: the prior correction reads ``rv_kcosw``'s scale as ``sigma_K``.

        Examples
        --------
        >>> from unxt import Q
        >>> from harv.models.parameterizations.rv import ThieleInnesRV
        >>> prior = ThieleInnesRV().default_prior(
        ...     period_min=Q(2.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ...     sigma_v0=Q(50.0, "km/s"),
        ... )
        >>> sorted(prior.linear_priors)
        ['rv_kcosw', 'rv_ksinw', 'v_sys']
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
        if (_KCOSW_KSINW[0] in kwargs) != (_KCOSW_KSINW[1] in kwargs):
            msg = (
                "Override rv_kcosw and rv_ksinw together, with the same zero-mean "
                "prior: ThieleInnesRV's K prior is isotropic in the amplitude plane."
            )
            raise TypeError(msg)
        linear_priors: dict[str, LinearPriorDist] = {}
        for name in _KCOSW_KSINW:
            override = kwargs.pop(name, None)
            linear_priors[name] = _make_rv_semiamp_prior(
                rv_semiamp=override,
                sigma_K0=None if override is not None else sigma_K0,
                period_ref=period_ref,
            )
        linear_priors["v_sys"] = _make_vsys_prior(
            v_sys=kwargs.pop("v_sys", None), sigma_v0=sigma_v0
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
        """Always ``True``: the amplitudes' physical prior is not the reference."""
        return True

    def _required_marginalized(self) -> tuple[tuple[str, ...], str]:
        """Both amplitudes: never the Rayleigh K prior (spec §ThieleInnesRV)."""
        return _KCOSW_KSINW, _NOT_MARGINALIZED

    def linear_log_prior_correction(
        self, posterior: LinearPosterior
    ) -> jax.Array | None:
        r"""Exact log-evidence correction from the Gaussian reference to the K prior.

        .. math::

            \ln\left(\sqrt{2/\pi}\,\sigma_K\right) + \ln E_\mathrm{post}[1/K],
            \qquad E_\mathrm{post}[1/K] = \sqrt{2/\pi} \int_0^\infty
            \det(I + u^2 S)^{-1/2} e^{-u^2 m^T (I + u^2 S)^{-1} m / 2}\,du

        with ``(m, S)`` the amplitudes' block of the conditional posterior and
        ``sigma_K`` the reference scale of ``rv_kcosw`` (``docs/spec.md``
        §ThieleInnesRV). ``None`` when neither amplitude is marginalized (both
        fixed by ``Delta`` priors, the only such case the models let through);
        raises when only one is.

        Examples
        --------
        With no information in the data the correction vanishes:

        >>> import jax.numpy as jnp
        >>> from harv.models.parameterizations.base import LinearPosterior
        >>> from harv.models.parameterizations.rv import ThieleInnesRV
        >>> names = ("rv_kcosw", "rv_ksinw")
        >>> post = LinearPosterior(
        ...     names, jnp.zeros(2), 4 * jnp.eye(2), jnp.full(2, 2), jnp.zeros(2)
        ... )
        >>> bool(abs(ThieleInnesRV().linear_log_prior_correction(post)) < 1e-12)
        True
        """
        if not set(_KCOSW_KSINW) & set(posterior.names):
            return None
        _, m, S, _, sigma_K = _amplitude_block(posterior)
        _, terms = _inv_k_terms(m, S)
        return jnp.log(2 / jnp.pi) + jnp.log(sigma_K) + logsumexp(terms)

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
        """Exact draw (or mean) of the linear parameters under the K prior.

        The posterior is a mixture over ``u`` of the reference conditional with
        precision ``u^2`` added on the amplitudes, weighted by the integrand of
        :meth:`linear_log_prior_correction`. Picks a quadrature node by weight, then
        moves ``conditional_draw`` onto that component (Matheron's rule), which
        conditions every linear parameter at once. ``None`` when neither amplitude
        is marginalized.
        """
        if not set(_KCOSW_KSINW) & set(posterior.names):
            return None
        idx, m, S, B, _ = _amplitude_block(posterior)
        u, terms = _inv_k_terms(m, S)

        def shift(u_j: jax.Array, amp: jax.Array, eta: jax.Array) -> jax.Array:
            # B (I + u^2 S)^-1 (u^2 amp + u eta)
            return B @ jnp.linalg.solve(
                jnp.eye(2) + u_j**2 * S, u_j**2 * amp + u_j * eta
            )

        if use_mean:
            shifts = jax.vmap(shift, in_axes=(0, None, None))(u, m, jnp.zeros(2))
            return conditional_draw - jax.nn.softmax(terms) @ shifts
        key_node, key_eta = jax.random.split(key)
        u_j = u[jax.random.categorical(key_node, terms)]
        eta = jax.random.normal(key_eta, (2,), dtype=conditional_draw.dtype)
        return conditional_draw - shift(u_j, conditional_draw[idx], eta)


def _inv_k_terms(m: jax.Array, S: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""Quadrature for :math:`\int_0^\infty g(u)\,du` in ThieleInnesRV's prior.

    :math:`g(u) = \det(I + u^2 S)^{-1/2}
    \exp(-\tfrac12 u^2 m^T (I + u^2 S)^{-1} m)`, with ``(m, S)`` the conditional
    posterior of ``(rv_kcosw, rv_ksinw)``. ``g`` changes only near the scales
    ``1/sqrt(eig S)`` and ``1/|m|`` (along each eigenvector), so Gauss-Legendre
    panels go: in ``u`` below the smallest scale, where ``g`` is smooth from
    ``g(0) = 1``; in ``ln u`` between consecutive scales; and in ``1/u`` above the
    largest, where ``g u^2`` is smooth to ``u = inf``. The panel edges only place
    nodes, so they carry no gradient. ``det S`` cancels for a highly correlated
    ``S``, to ~``eps cond(S) / 4`` relative (no better in ``S``'s eigenbasis,
    measured), so the smaller eigenvalue is floored at ``1e-14`` of the largest
    variance (spec §ThieleInnesRV): a near-singular ``S`` gives a finite value and
    gradient, capped rather than exact, and better-conditioned ``S`` are unbiased.

    Returns the nodes ``u`` and the log of each node's term; the integral is
    ``exp(logsumexp(terms))``.
    """
    # The eigenvalue floor (docstring), as a clamp on det below, not added to S.
    floor = jax.lax.stop_gradient(1e-14 * jnp.max(jnp.abs(jnp.diagonal(S))) + 1e-300)
    lam, vec = jnp.linalg.eigh(jax.lax.stop_gradient(S))
    lam = jnp.maximum(lam, floor)
    mu2 = (vec.T @ jax.lax.stop_gradient(m)) ** 2
    x_lo = -0.5 * jnp.log(jnp.maximum(lam[-1], jnp.sum(mu2)))
    # u^2 m^T (I + u^2 S)^-1 m >= mu_i^2 / (u^-2 + lam_i): past this it is > CUT.
    excess = mu2 / (2 * _INV_K_CUT) - lam
    x_cut = jnp.where(
        excess > 0, -0.5 * jnp.log(jnp.where(excess > 0, excess, 1.0)), jnp.inf
    )
    x_hi = jnp.maximum(jnp.minimum(-0.5 * jnp.log(lam[0]), jnp.min(x_cut)), x_lo)
    scales = jnp.concatenate([-0.5 * jnp.log(lam), -0.5 * jnp.log(mu2)])
    edges = jnp.concatenate(
        [x_lo[None], jnp.clip(jnp.sort(scales), x_lo, x_hi), x_hi[None]]
    )

    t = 0.5 * (1.0 + _INV_K_GL_NODES)  # the rule on [0, 1]
    half = 0.5 * (edges[1:] - edges[:-1])
    x = edges[:-1, None] + 2 * half[:, None] * t
    u_lo = jnp.exp(x_lo) * t  # u in [0, u_lo]
    u_hi = jnp.exp(x_hi) / t  # 1/u in [0, 1/u_hi]
    u = jnp.concatenate([u_lo, jnp.exp(x).ravel(), u_hi])
    # ln(weight * du/dvariable) per node
    ln_jac = jnp.concatenate(
        [
            jnp.full_like(t, x_lo - jnp.log(2.0)),
            (jnp.log(half)[:, None] + x).ravel(),
            -x_hi - jnp.log(2.0) + 2 * jnp.log(u_hi),
        ]
    )
    ln_w = jnp.tile(_LN_INV_K_GL_WEIGHTS, half.shape[0] + 2) + ln_jac

    u2 = u**2
    tr = S[0, 0] + S[1, 1]
    det = jnp.maximum(S[0, 0] * S[1, 1] - S[0, 1] ** 2, floor * tr)
    D = 1.0 + u2 * tr + u2**2 * det  # det(I + u^2 S)
    # m^T adj(I + u^2 S) m, with adj(S) = tr(S) I - S for a 2x2
    m_adj_m = S[1, 1] * m[0] ** 2 + S[0, 0] * m[1] ** 2 - 2 * S[0, 1] * m[0] * m[1]
    quad = (m @ m + u2 * m_adj_m) / D
    return jax.lax.stop_gradient(u), ln_w - 0.5 * u2 * quad - 0.5 * jnp.log(D)


_NOT_MARGINALIZED = (
    "ThieleInnesRV needs both rv_kcosw and rv_ksinw marginalized analytically under "
    "Gaussian priors: its exact K prior is a correction to that marginalization, and "
    "sampled amplitudes would get a Rayleigh K prior instead. Marginalize both (the "
    "default with ThieleInnesRV.default_prior), or use StandardRV."
)


def _amplitude_block(
    posterior: LinearPosterior,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """``(idx, m, S, B, sigma_K)``: amplitude indices, mean, cov, ``cov[:, idx]``.

    Checks that both amplitudes are marginalized under one zero-mean Gaussian
    reference prior of scale ``sigma_K``, the case the exact correction covers.
    """
    if not set(_KCOSW_KSINW) <= set(posterior.names):
        raise ValueError(_NOT_MARGINALIZED)
    if (
        posterior.cov is None
        or posterior.prior_scale is None
        or posterior.prior_loc is None
        or posterior.truncation is not None
    ):
        msg = (
            "ThieleInnesRV's prior correction needs single, untruncated Gaussian "
            "reference priors on every marginalized linear parameter."
        )
        raise NotImplementedError(msg)
    idx = jnp.array([posterior.names.index(n) for n in _KCOSW_KSINW])
    scale, loc = posterior.prior_scale[idx], posterior.prior_loc[idx]
    B = posterior.cov[:, idx]
    m = eqx.error_if(
        posterior.mean[idx],
        jnp.any(loc != 0) | (jnp.abs(scale[0] - scale[1]) > 1e-12 * scale[0]),
        "ThieleInnesRV needs zero-mean Gaussian priors of equal scale on rv_kcosw "
        "and rv_ksinw (the reference for its isotropic K prior).",
    )
    return idx, m, B[idx], B, scale[0]
