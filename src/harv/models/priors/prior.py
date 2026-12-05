"""Prior distributions for rejection sampling of Keplerian orbits.

This module implements the HarvPrior class which manages prior distributions
for both nonlinear and linear parameters in the rejection sampling algorithm.

The prior is agnostic to data type - it simply holds distributions for any/all
parameters. The sampler validates which parameters are needed based on the data.
"""

from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.random as jr
from unxt import Q

from harv.distributions import JointPrior, QuantityDistribution
from harv.models._helpers import (
    LinearPriorDict,
    LinearPriorDist,
    NonlinearPriorDist,
    PriorDist,
    _evaluate_nonlinear_log_prior,
    _nonlinear_unit,
    _priors_equal,
    _sample_nonlinear,
    _unwrap_dist,
)

if TYPE_CHECKING:
    from harv.models.component import AbstractComponentModel
    from harv.models.joint import JointModel
    from harv.models.parameterizations.base import AbstractParameterization
    from harv.samplers.samples import Samples

__all__ = ("HarvPrior",)


class HarvPrior(eqx.Module):
    """Prior distribution for rejection sampling of Keplerian orbits.

    This class encapsulates the prior distributions for both nonlinear and linear
    parameters. It is agnostic to data type - the sampler determines which parameters
    are required based on the provided data.

    We recommend the parameterizations' ``default_prior()`` methods (e.g.
    ``StandardRV().default_prior(...)``), which set up sensible priors for common use
    cases.

    **Nonlinear parameterization:**

    Parameter names in ``nonlinear_priors`` must match the field names of the
    parameterization, for example, ``period``, ``eccentricity``, ``phase_peri``, etc.
    These parameters are sampled explicitly.

    See the options available in `harv.models.parameterizations`.

    **Default parameterizations:**

    Radial Velocity:
        - Nonlinear: ``period``, ``eccentricity``, ``phase_peri``, ``arg_peri``
        - Linear: ``rv_semiamp``, ``v_sys``

    Astrometry:
        - Nonlinear: ``period``, ``eccentricity``, ``phase_peri``, ``cos_i``,
          ``arg_peri``, ``lon_asc_node``
        - Linear params: ``ra0``, ``dec0``, ``pmra``, ``pmdec``, ``parallax``,
          ``semi_major_axis``

    Parameters
    ----------
    nonlinear_priors
        Mapping from parameter name to its prior distribution (a bare
        ``dist.Distribution`` for dimensionless parameters, or a
        :class:`harv.distributions.QuantityDistribution` wrapper for parameters with
        physical units). Several parameters can share one distribution through
        :func:`harv.joint`, e.g. ``**joint(("sqrte_cosw", "sqrte_sinw"), UnitDisk())``.
    linear_priors
        Per-parameter priors for linear parameters. Each entry is classified:

        - ``dist.Normal`` or ``QD(Normal)`` -- Gaussian, can be analytically
          marginalized.
        - ``LinearPriorCallable`` -- called with nonlinear params to produce a Normal,
          can be marginalized.
        - ``dist.HalfNormal``, ``dist.Delta``, etc. -- non-Gaussian, sampled
          explicitly alongside nonlinear params.

    extension_priors
        Priors for extension parameters declared via ``extra_params()``.

    """

    nonlinear_priors: dict[str, NonlinearPriorDist]
    linear_priors: LinearPriorDict

    # Priors for extension parameters (jitter, offsets, GP hyperparams, etc.).
    # Keys are the parameter names declared by the extension via extra_params().
    # Values are distributions (bare or QuantityDistribution).  These are not
    # validated here -- the sampler checks at run-time that every extension
    # parameter has a matching entry.
    extension_priors: dict[str, PriorDist] = eqx.field(default_factory=dict)

    def __check_init__(self) -> None:
        # A JointPrior must sit, as one shared object, under exactly its names; a
        # partial override (e.g. ``default_prior(..., sqrte_cosw=...)`` alone)
        # breaks it.
        for key, d in self.nonlinear_priors.items():
            if not isinstance(d, JointPrior):
                continue
            if key not in d.names:
                msg = f"Joint prior over {d.names} is stored under {key!r}."
                raise ValueError(msg)
            for name in d.names:
                other = self.nonlinear_priors.get(name)
                if not (
                    isinstance(other, JointPrior)
                    and other.names == d.names
                    and _priors_equal(other.distribution, d.distribution)
                ):
                    msg = (
                        f"Joint prior over {d.names} is missing, replaced or not "
                        f"shared for {name!r}. Build it with harv.joint and "
                        f"override all of {d.names} together."
                    )
                    raise ValueError(msg)
        for name, d in {**self.linear_priors, **self.extension_priors}.items():
            if isinstance(d, JointPrior):
                msg = (
                    f"Joint prior over {d.names} given for {name!r}, which is not a "
                    "nonlinear parameter of this parameterization."
                )
                raise TypeError(msg)

    def sample_nonlinear(self, n_samples: int, *, key: jax.Array) -> dict[str, Any]:
        """Sample nonlinear parameters from priors.

        Parameters
        ----------
        key
            Random key for sampling.
        n_samples
            Number of samples to draw.

        Returns
        -------
            Dictionary mapping each parameter name to an array of shape
            ``(n_samples,)``.  Values are bare JAX arrays regardless of
            whether the distribution is wrapped in ``QuantityDistribution``.

        Examples
        --------
        >>> import jax
        >>> from unxt import Q
        >>> from harv import StandardRV
        >>> prior = StandardRV().default_prior(
        ...     period_min=Q(2.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ...     sigma_v0=Q(50.0, "km/s"),
        ... )
        >>> s = prior.sample_nonlinear(10, key=jax.random.key(0))
        >>> sorted(s)
        ['arg_peri', 'eccentricity', 'period', 'phase_peri']
        >>> s["period"].shape
        (10,)
        """
        return _sample_nonlinear(self.nonlinear_priors, n_samples, key=key)

    def sample(
        self,
        n_samples: int,
        *,
        key: jax.Array,
        model: "AbstractComponentModel | JointModel",
        return_logprobs: bool = False,
        marginalized_names: tuple[str, ...] | None = None,
        verbose: bool = False,
    ) -> "Samples":
        """Draw a complete prior sample for a given model.

        Unlike :meth:`sample_nonlinear`, this draws every parameter the rejection
        sampler would consume for ``model``:

        - base nonlinear params from :attr:`nonlinear_priors`
        - extension nonlinear params (e.g. ``jitter``, GP hypers) discovered by
          walking ``model.extensions``
        - any linear params from :attr:`linear_priors` that are sampled
          explicitly rather than analytically marginalized.  With the default
          ``marginalized_names=None`` this is just the non-Gaussian linear priors
          (e.g. ``HalfNormal``-prior parallax); when ``marginalized_names`` is
          given it is every linear param not in that set (see below).

        The returned :class:`~harv.samplers.Samples` is the same container the
        rejection sampler produces for posteriors, with units restored from each
        :class:`~harv.distributions.QuantityDistribution`.  Its
        ``linear`` field is empty in the common Gaussian-linear case.
        ``ln_likelihood`` is always ``None`` (no data yet); ``ln_prior`` is
        populated when ``return_logprobs=True``, summing the nonlinear (base +
        extension) prior log-densities — matching the convention used by
        :meth:`RejectionSampler.run`.

        ``model`` is required because the set of extension and explicit-linear
        parameters depends on the extensions attached to the model.

        Parameters
        ----------
        key
            JAX random key.
        n_samples
            Number of prior draws.
        model
            Component or joint model template defining the extensions and
            linear-prior classification.
        return_logprobs
            If ``True``, populate ``Samples.ln_prior`` with the per-sample
            nonlinear-prior log-density.
        marginalized_names
            Which linear params are analytically marginalized (and therefore
            *not* drawn here), mirroring
            :attr:`RejectionSampler.marginalized_names`.  Must match the consuming
            sampler so the explicit-linear keys agree.  ``None`` (default)
            marginalizes every linear param that can be (the Gaussian ones),
            leaving only non-Gaussian priors explicit.
        verbose
            If ``True``, warn when a non-Gaussian linear prior cannot be
            analytically marginalized and is therefore drawn here.  Silent by
            default: it is expected behaviour, not a defect.

        Returns
        -------
        Samples
            A container holding the full prior draw, suitable for passing to
            :meth:`RejectionSampler.run_with_samples` or for caching via
            :func:`harv.samplers.make_prior_cache`.

        Raises
        ------
        ValueError
            If ``model`` has nothing to sample (e.g. a null model without
            jitter); use :meth:`RejectionSampler.run` there.

        Examples
        --------
        >>> import jax
        >>> from unxt import Q
        >>> from harv import HarvPrior, RVModel, StandardRV
        >>> prior = StandardRV().default_prior(
        ...     period_min=Q(2.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ...     sigma_v0=Q(50.0, "km/s"),
        ... )
        >>> samples = prior.sample(100, key=jax.random.key(0), model=RVModel())
        >>> samples.n_samples
        100
        >>> samples.model_type
        'RVModel'
        """
        # Local imports break the cycle: ``harv.samplers`` already imports
        # ``HarvPrior`` from this module.
        from harv.samplers._prior_resolution import (  # noqa: PLC0415
            effective_linear_prior_from_prior,
            explicit_linear_names,
            nonlinear_extension_priors_from_model,
            resolve_effective_marginalized_names,
            validate_extension_priors,
        )
        from harv.samplers.samples import Samples  # noqa: PLC0415

        nonlinear_extension_priors, linear_extension_names = (
            nonlinear_extension_priors_from_model(self, model)
        )
        effective_linear_prior = effective_linear_prior_from_prior(self, model) or {}
        validate_extension_priors(self, model, effective_linear_prior)
        effective_marginalized_names = resolve_effective_marginalized_names(
            effective_linear_prior, marginalized_names, verbose=verbose
        )
        explicit_names = explicit_linear_names(
            effective_linear_prior, effective_marginalized_names
        )
        if not (self.nonlinear_priors or nonlinear_extension_priors or explicit_names):
            msg = (
                "This model has nothing to sample (e.g. a null model without "
                "jitter), so a prior draw has no columns. Use RejectionSampler.run, "
                "which needs no prior library here and returns an exact ln_Z_int."
            )
            raise ValueError(msg)

        # 1. Base nonlinear orbital params (bare arrays).
        key, nonlinear_key = jr.split(key)
        base_nonlinear: dict[str, jax.Array] = self.sample_nonlinear(
            n_samples, key=nonlinear_key
        )

        # 2. Extension nonlinear params (jitter, GP hypers, ...).
        extension_nonlinear: dict[str, jax.Array] = {}
        for name, d in nonlinear_extension_priors.items():
            key, k = jr.split(key)
            extension_nonlinear[name] = _unwrap_dist(d).sample(k, (n_samples,))

        # 3. Explicit linear params -- those not analytically marginalized.
        # ``explicit_linear_names`` honors ``marginalized_names`` exactly as the
        # rejection sampler does, so the drawn set matches what
        # ``RejectionSampler.run_with_samples`` expects.  In the common
        # Gaussian-linear case (no override) this is empty.
        explicit_linear: dict[str, jax.Array] = {}
        for name in explicit_names:
            d = effective_linear_prior[name]
            key, k = jr.split(key)
            explicit_linear[name] = _unwrap_dist(d).sample(k, (n_samples,))

        # Restore units onto nonlinear (base + extension) entries.
        all_nonlinear_priors: dict[str, NonlinearPriorDist] = {
            **self.nonlinear_priors,
            **nonlinear_extension_priors,
        }
        nonlinear_q: dict[str, Q] = {}
        for name, value in {**base_nonlinear, **extension_nonlinear}.items():
            nonlinear_q[name] = Q(
                value, _nonlinear_unit(all_nonlinear_priors[name], name) or ""
            )

        # Restore units onto explicit linear entries.
        linear_q: dict[str, Q] = {}
        for name, value in explicit_linear.items():
            d = effective_linear_prior[name]
            unit = str(d.unit) if isinstance(d, QuantityDistribution) else ""
            linear_q[name] = Q(value, unit)

        ln_prior: jax.Array | None = None
        if return_logprobs:
            # Match the rejection sampler's convention: ln_prior sums only the
            # nonlinear (base + extension) contributions; explicit-linear and
            # marginalized-linear priors contribute via ln_likelihood in the
            # posterior path.
            ln_prior = _evaluate_nonlinear_log_prior(
                all_nonlinear_priors,
                {**base_nonlinear, **extension_nonlinear},
            )

        return Samples(
            nonlinear=nonlinear_q,
            linear=linear_q,
            model_type=type(model).__name__,
            linear_extension_names=linear_extension_names,
            ln_prior=ln_prior,
            ln_likelihood=None,
        )

    @classmethod
    def from_parameterization(
        cls,
        parameterization: "AbstractParameterization",
        **kwargs: PriorDist | LinearPriorDist | Any,
    ) -> "HarvPrior":
        """Build a default prior for any supported parameterization.

        Delegates to ``parameterization.default_prior(**kwargs)``.  Each concrete
        parameterization declares its own required scale arguments (e.g.
        ``sigma_K0`` for RV, ``sigma_a0`` for astrometry).

        Parameters
        ----------
        parameterization
            A concrete parameterization (e.g. :class:`StandardRV`,
            :class:`SqrtEccRV`, :class:`StandardGaiaAstrometry`,
            :class:`ThieleInnesGaiaAstrometry`).
        **kwargs
            Forwarded to the parameterization's ``default_prior`` method.

        Returns
        -------
        HarvPrior

        Examples
        --------
        >>> from unxt import Q
        >>> from harv.models.parameterizations.rv import SqrtEccRV
        >>> from harv.models.priors import HarvPrior
        >>> prior = HarvPrior.from_parameterization(
        ...     SqrtEccRV(),
        ...     period_min=Q(2.0, "day"),
        ...     period_max=Q(1000.0, "day"),
        ...     sigma_K0=Q(30.0, "km/s"),
        ...     sigma_v0=Q(50.0, "km/s"),
        ... )
        >>> sorted(prior.nonlinear_priors.keys())
        ['mean_longitude', 'period', 'sqrte_cosw', 'sqrte_sinw']
        """
        return parameterization.default_prior(**kwargs)
