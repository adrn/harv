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
    from harv.data import DatasetType
    from harv.data.containers import AbstractDatasetContainer
    from harv.models._helpers import PriorDist


@final
class MultiSurveyJitter(AbstractExtension):
    """An extension for adding individual jitter for each instrument.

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
        Ordered names of the instruments (same order as the unique values
        in ``instrument_index``).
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
    """

    instrument_index: jax.Array = eqx.field(converter=jnp.asarray)
    instrument_names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    obs_unit: str = eqx.field(static=True, default="")
    prefix: str = eqx.field(static=True, default="jitter_")

    def param_names(self):
        """Names of the nonlinear parameters introduced by this extension."""
        return tuple(f"{self.prefix}{n}" for n in self.instrument_names)

    def extra_params(self) -> tuple[ParamInfo, ...]:
        """Parameters introduced by this extension."""
        return tuple(ParamInfo(name, self.obs_unit) for name in self.param_names())

    def __check_init__(self) -> None:
        if self.instrument_index.ndim != 1:
            msg = (
                f"instrument_index must be 1-d, got shape {self.instrument_index.shape}"
            )
            raise ValueError(msg)
        if not jnp.issubdtype(self.instrument_index.dtype, jnp.integer):
            msg = (
                "instrument_index must be an integer array, got dtype "
                f"{self.instrument_index.dtype}"
            )
            raise TypeError(msg)
        if not self.instrument_names:
            msg = "instrument_names must name at least one instrument."
            raise ValueError(msg)
        if len(set(self.instrument_names)) != len(self.instrument_names):
            msg = f"instrument_names must be unique, got {self.instrument_names}"
            raise ValueError(msg)

    @classmethod
    def from_source_data(
        cls,
        data: "AbstractDatasetContainer",
        data_type: "type[DatasetType]",
        obs_unit: str = "",
        *,
        prefix: str = "jitter_",
    ) -> "MultiSurveyJitter":
        """Build the extension from every dataset of one type in a container.

        Observations are indexed in the order of
        ``data.stacked_by_type(data_type)`` (the same order as
        :meth:`~harv.SourceData.indicator_data_by_type`), so pass that stacked
        data to the sampler.

        Parameters
        ----------
        data
            A :class:`~harv.SourceData` (or other dataset container).
        data_type
            Data class (e.g. :class:`~harv.RVData`) whose datasets are the
            instruments.
        obs_unit
            Physical unit string for the jitter parameters (e.g. ``"km/s"``).
        prefix
            Prefix for the parameter names (default ``"jitter_"``).

        Examples
        --------
        >>> from unxt import Q
        >>> from harv import RVData, SourceData
        >>> from harv.models.extensions import MultiSurveyJitter
        >>> def rv(time):
        ...     return RVData(time=Q(time, "day"), rv=Q([1.0] * len(time), "km/s"),
        ...                   rv_err=Q([0.1] * len(time), "km/s"))
        >>> data = SourceData(keck=rv([0.0, 10.0]), hires=rv([5.0, 20.0, 30.0]))
        >>> ext = MultiSurveyJitter.from_source_data(data, RVData, "km/s")
        >>> ext.instrument_names
        ('keck', 'hires')
        >>> ext.instrument_index.tolist()
        [0, 0, 1, 1, 1]
        """
        _, index, names = data.instrument_index_by_type(data_type)
        return cls(index, names, obs_unit, prefix)

    def priors(
        self,
        default: "PriorDist | None" = None,
        **per_instrument: "PriorDist",
    ) -> dict[str, "PriorDist"]:
        """Map every jitter parameter name to a prior.

        The result can be passed as ``**kwargs`` to a parameterization's
        ``default_prior`` (or merged into ``HarvPrior.extension_priors``).

        Parameters
        ----------
        default
            Prior used for every instrument not given in ``per_instrument``.
        **per_instrument
            Priors keyed by instrument name (not parameter name), overriding
            ``default`` for those instruments.

        Raises
        ------
        ValueError
            If ``per_instrument`` names an unknown instrument, or an instrument has
            no prior because ``default`` is ``None``.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import numpyro.distributions as dist
        >>> from harv import QD
        >>> from harv.models.extensions import MultiSurveyJitter
        >>> ext = MultiSurveyJitter(jnp.array([0, 1]), ("keck", "apf"), "km/s")
        >>> priors = ext.priors(
        ...     QD(dist.HalfNormal(1.0), "km/s"), apf=QD(dist.HalfNormal(5.0), "km/s")
        ... )
        >>> list(priors)
        ['jitter_keck', 'jitter_apf']
        """
        unknown = set(per_instrument) - set(self.instrument_names)
        if unknown:
            msg = (
                f"Unknown instrument(s) {sorted(unknown)}; expected names from "
                f"{self.instrument_names}."
            )
            raise ValueError(msg)
        missing = [n for n in self.instrument_names if n not in per_instrument]
        if missing:
            if default is None:
                msg = f"No prior given for instrument(s) {missing} and no default."
                raise ValueError(msg)
            per_instrument = dict.fromkeys(missing, default) | per_instrument
        return {
            param: per_instrument[name]
            for name, param in zip(
                self.instrument_names, self.param_names(), strict=True
            )
        }

    def modify_covariance(
        self,
        cov: jax.Array,
        data: Any,  # noqa: ARG002
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        """Add the matching jitter to the diagonal covariance."""
        jitter = jnp.stack([nonlinear_values[n] for n in self.param_names()])
        jitter2 = (jitter**2)[self.instrument_index]
        if cov.ndim == 1:
            return cov + jitter2
        return cov.at[jnp.diag_indices(cov.shape[0])].add(jitter2)
