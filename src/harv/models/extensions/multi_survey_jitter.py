"""Multi-survey jitters."""

__all__ = ("MultiSurveyJitter",)

from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp

from harv.models.extensions.base import AbstractExtension, ParamInfo


@final
class MultiSurveyJitter(AbstractExtension):
    """An extension for adding individual jitter parameters for each instrument in a multi-survey dataset.

    This is useful for modeling additional noise that is not captured by the formal uncertainties of the
    observations, which can vary between instruments. Using a single jitter parameter for all instruments
    can allow one noisy instrument to dominate the jitter estimate, which makes the other instruments less
    useful. The cost is that this extension adds another nonlinear parameter for each instrument,
    which can make sampling slower.

    Parameters
    ----------
    instrument_index
        Integer array of shape (n_obs,) that maps each observation to its corresponding instrument.
        The integers should be in the range [0, n_instruments - 1].
    instrument_names
        Ordered names of the instruments (same order as the unique values in ``instrument_index``).
    obs_unit
        Physical unit string for the jitter parameters (must match the observation unit of the
        model, e.g. ``"km/s"``).
    prefix
        Prefix for the parameter names of the jitter parameters. The default is ``"jitter_"``. This ensures
        that the jitter parameters are distinct from other parameters in the model.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from harv.models.extensions import MultiSurveyJitter
    >>> instrument_index = jnp.array([0, 1, 0, 2])
    >>> instrument_names = ("espresso", "keck", "harps")
    >>> ext = MultiSurveyJitter(instrument_index, instrument_names, "km/s")
    >>> [p.name for p in ext.extra_params()]
    ['jitter_espresso', 'jitter_keck', 'jitter_harps']
    """
    instrument_index: jax.Array
    instrument_names: tuple[str, ...] = eqx.field(static=True)
    obs_unit: str = eqx.field(static=True, default="")
    prefix: str = eqx.field(static=True, default="jitter_")

    def param_names(self): return tuple(f"{self.prefix}{n}" for n in self.instrument_names)

    def extra_params(self) -> tuple[ParamInfo, ...]:
        return tuple(ParamInfo(name, self.obs_unit) for name in self.param_names())

    def modify_covariance(
        self,
        cov: jax.Array,
        data: Any,                         # noqa: ARG002
        nonlinear_values: dict[str, Any],
    ) -> jax.Array:
        s = jnp.stack([nonlinear_values[n] for n in self.param_names()])
        s2 = (s ** 2)[self.instrument_index]
        if cov.ndim == 1:
            return cov + s2
        return cov.at[jnp.diag_indices(cov.shape[0])].add(s2)