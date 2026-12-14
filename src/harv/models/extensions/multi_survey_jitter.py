"""Per-instrument jitter for multi-survey data."""

__all__ = ("MultiSurveyJitter",)

from typing import TYPE_CHECKING, Any, final

import equinox as eqx
import jax
import jax.numpy as jnp

from harv.models.extensions.base import AbstractExtension, ParamInfo

# we only need these classes for type checking, so avoid circular imports
# (particularly PriorDist) at runtime
if TYPE_CHECKING:
    from harv.data import AbstractData
    from harv.data.containers import AbstractDatasetContainer
    from harv.models._helpers import PriorDist


@final
class MultiSurveyJitter(AbstractExtension):
    """An extension for adding individual jitter parameters for each instrument in
    a multi-survey dataset.

    This is useful for modeling additional noise that is not captured by the formal
    uncertainties of the observations, which can vary between instruments. Using a
    single :class:`~harv.models.extensions.Jitter` for all instruments can allow one
    noisy instrument to dominate the jitter estimate, which inflates the errors of
    (and so down-weights) the other instruments. The cost is that this extension adds
    one nonlinear parameter per instrument, which can make sampling slower; with the
    rejection sampler in particular, acceptance drops as instruments are added.

    The extension declares one nonlinear parameter per instrument, named
    ``f"{prefix}{instrument}"`` (``jitter_keck``, ...), and adds the square of the
    matching jitter to the diagonal variance of each observation. Unlike
    :class:`~harv.models.extensions.MultiSurveyOffset`, there is no reference
    instrument: every instrument gets a jitter.

    Parameters
    ----------
    instrument_index
        Integer array of shape ``(n_obs,)`` that maps each observation of the
        stacked data to its instrument: ``instrument_index[i] == j`` when
        observation ``i`` belongs to ``instrument_names[j]``.  Build it, together
        with the matching stacked data, with
        :func:`~harv.data.helpers.build_instrument_index` or
        :meth:`SourceData.instrument_index_by_type
        <harv.SourceData.instrument_index_by_type>`, or use
        :meth:`from_source_data`.
    instrument_names
        Ordered names of the instruments (same order as the unique values in ``instrument_index``).
    obs_unit
        Physical unit string for the jitter parameters (must match the observation
        unit of the model, e.g. ``"km/s"``).
    prefix
        Prefix for the parameter names. The default ``"jitter_"`` keeps the names
        distinct from the bare instrument names that
        :class:`~harv.models.extensions.MultiSurveyOffset` uses for its offsets.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.models.extensions import MultiSurveyJitter
    >>> instrument_index = jnp.array([0, 1, 0, 2])
    >>> instrument_names = ("espresso", "keck", "harps")
    >>> ext = MultiSurveyJitter(instrument_index, instrument_names, "km/s")
    >>> [p.name for p in ext.extra_params()]
    ['jitter_espresso', 'jitter_keck', 'jitter_harps']
    >>> ext.modify_covariance(
    ...     jnp.zeros(4),
    ...     None,
    ...     {"jitter_espresso": 1.0, "jitter_keck": 2.0, "jitter_harps": 3.0},
    ... ).tolist()
    [1.0, 4.0, 1.0, 9.0]
    """

    instrument_index: jax.Array = eqx.field(converter=jnp.asarray)
    instrument_names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    obs_unit: str = eqx.field(static=True, default="")
    prefix: str = eqx.field(static=True, default="jitter_")

    def param_names(self): return tuple(f"{self.prefix}{n}" for n in self.instrument_names)

    def extra_params(self) -> tuple[ParamInfo, ...]:
        return tuple(ParamInfo(name, self.obs_unit) for name in self.param_names())

    def modify_covariance(
        self,
        cov: jax.Array,
        data: Any,  # noqa: ARG002
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        jitter = jnp.stack([nonlinear_values[n] for n in self.param_names()])
        jitter2 = (jitter**2)[self.instrument_index]
        if cov.ndim == 1:
            return cov + jitter2
        return cov.at[jnp.diag_indices(cov.shape[0])].add(jitter2)
