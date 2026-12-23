"""The null (no-companion) model of a component model.

See ``docs/spec.md``, "Null models".
"""

__all__ = ("null_model",)

import dataclasses

from harv.models._helpers import _is_callable_prior
from harv.models.astrometry import AlongScanAstrometryModel
from harv.models.component import AbstractComponentModel
from harv.models.extensions.companion import KeplerianCompanion
from harv.models.joint import JointModel
from harv.models.parameterizations.fourier import FourierGaiaAstrometry, FourierRV
from harv.models.priors import HarvPrior
from harv.models.rv import RVModel


def null_model(
    model: AbstractComponentModel | JointModel, prior: HarvPrior
) -> tuple[RVModel | AlongScanAstrometryModel, HarvPrior]:
    """Return the null model of ``model`` and its prior, derived from ``prior``.

    The null model is the same model with no companion: an ``RVModel`` becomes
    ``FourierRV(n_terms=0)`` (a constant ``v_sys``) and a ``AlongScanAstrometryModel``
    becomes ``FourierGaiaAstrometry(n_terms=0)`` (the 5-parameter astrometric
    solution), with the same extensions. The null prior keeps exactly the linear
    and extension priors the null model declares, so the two models share the
    priors on everything they have in common and their evidences give a fair
    Bayes factor. It has no nonlinear priors.

    Parameters
    ----------
    model
        An ``RVModel`` or ``AlongScanAstrometryModel``.
    prior
        The prior used with ``model``.

    Returns
    -------
    tuple[RVModel | AlongScanAstrometryModel, HarvPrior]
        The null model and the null prior.

    Raises
    ------
    NotImplementedError
        If ``model`` is a ``JointModel`` or has a ``KeplerianCompanion``.
    TypeError
        If ``model`` is any other kind of model.
    ValueError
        If a kept prior is a callable whose ``requires`` names a parameter the
        null model does not have (e.g. a ``v_sys`` prior that reads ``period``).
        Only ``requires`` is checked: a callable that reads ``period`` without
        declaring it raises ``KeyError`` when the null model is evaluated.

    Examples
    --------
    Compare the evidence for a companion with that for no companion:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from unxt import Q
    >>> from harv import RejectionSampler, RVData, RVModel, StandardRV
    >>> from harv.models import null_model
    >>> time = jnp.linspace(0.0, 100.0, 12)
    >>> data = RVData(
    ...     time=Q(time, "day"),
    ...     rv=Q(8.0 * jnp.sin(2 * jnp.pi * time / 17.0), "km/s"),
    ...     rv_err=Q(jnp.full(12, 0.5), "km/s"),
    ... )
    >>> prior = StandardRV().default_prior(
    ...     period_min=Q(2.0, "day"),
    ...     period_max=Q(1000.0, "day"),
    ...     sigma_K0=Q(30.0, "km/s"),
    ...     sigma_v0=Q(50.0, "km/s"),
    ... )
    >>> null, null_prior = null_model(RVModel(), prior)
    >>> null.parameterization
    FourierRV(n_terms=0)
    >>> def ln_z(prior, model):
    ...     samples = RejectionSampler(prior, model).run(
    ...         data,
    ...         key=jax.random.key(0),
    ...         n_prior_samples=100_000,
    ...         max_posterior_samples=10,
    ...         return_evidence_stats=True,
    ...     )
    ...     return samples.metadata["ln_Z_int"]
    >>> bool(ln_z(prior, RVModel()) - ln_z(null_prior, null) > 10)
    True
    """
    if isinstance(model, JointModel):
        msg = "null_model does not support JointModel yet; see docs/spec.md."
        raise NotImplementedError(msg)
    if any(isinstance(e, KeplerianCompanion) for e in model.extensions):
        msg = (
            "null_model does not support KeplerianCompanion yet: its null model "
            "would keep the extra companion, so the Bayes factor would compare two "
            "companions with one, not one with none (docs/spec.md "
            "§`KeplerianCompanion`)."
        )
        raise NotImplementedError(msg)
    if isinstance(model, RVModel):
        null = dataclasses.replace(model, parameterization=FourierRV(n_terms=0))
    elif isinstance(model, AlongScanAstrometryModel):
        null = dataclasses.replace(
            model, parameterization=FourierGaiaAstrometry(n_terms=0)
        )
    else:
        msg = (
            "null_model takes an RVModel or an AlongScanAstrometryModel, "
            f"got {model!r}."
        )
        raise TypeError(msg)

    linear_names = set(null._all_linear_names())
    linear = {n: p for n, p in prior.linear_priors.items() if n in linear_names}
    available = linear_names | set(null._all_nonlinear_names())
    for name, p in {**linear, **prior.extension_priors}.items():
        if not _is_callable_prior(p):
            continue
        missing = sorted(set(getattr(p, "requires", ())) - available)
        if missing:
            msg = (
                f"The prior on {name!r} reads {missing} (its `requires`), which "
                f"the null model {type(null).__name__}({null.parameterization}) "
                f"does not have. Give {name!r} a prior that does not read them, "
                "so that the companion and null models can share it."
            )
            raise ValueError(msg)
    return null, HarvPrior(
        nonlinear_priors={},
        linear_priors=linear,
        extension_priors=dict(prior.extension_priors),
    )
