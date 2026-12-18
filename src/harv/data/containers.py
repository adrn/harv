"""Dataset containers for multi-component and multi-instrument data."""

__all__ = (
    "AbstractDatasetContainer",
    "DatasetType",
    "InputData",
    "SourceData",
    "SystemData",
)

from collections.abc import Iterator
from typing import Any, TypeVar, cast

import equinox as eqx
import jax
import quaxed.numpy as jnp
from unxt import Q, ustrip

from harv.custom_types import ScalarQTime
from harv.data.datasets import (
    AbstractAstrometryData,
    AbstractData,
    DatasetType,
    RVData,
)
from harv.data.helpers import (
    _check_shared_static,
    _synchronize_time_refs,
    build_indicator_matrix,
    build_instrument_index,
    stack_datasets,
)

_DT = TypeVar("_DT", bound=DatasetType)


class AbstractDatasetContainer(eqx.Module):
    """Base class providing a dict-like interface over named datasets.

    Subclasses (SystemData, SourceData) share this common interface but carry different
    semantic meaning.
    """

    _datasets: dict[str, DatasetType]

    @property
    def time_ref(self) -> ScalarQTime | None:
        """Reference epoch shared by all contained datasets.

        Guaranteed to be consistent across components because every concrete
        subclass calls :func:`~harv.data.helpers._synchronize_time_refs` in its
        ``__init__`` (see spec §Shared reference epoch).
        """
        return next(iter(self._datasets.values())).time_ref

    @property
    def time_span(self) -> ScalarQTime:
        """Time baseline across all datasets, in the first dataset's time unit.

        The latest observation in any dataset minus the earliest. Safe under
        ``jax.jit`` and ``jax.vmap`` (see spec §``SourceData``).

        Examples
        --------
        >>> from unxt import Q
        >>> from harv import RVData
        >>> from harv.data.containers import SourceData
        >>> def rv(time):
        ...     return RVData(time=Q(time, "day"), rv=Q([1.0, 2.0], "km/s"),
        ...                   rv_err=Q([0.1, 0.1], "km/s"))
        >>> SourceData(keck=rv([0.0, 10.0]), hires=rv([5.0, 100.0])).time_span
        Quantity(Array(100., dtype=float64), unit='d')
        """
        unit = next(iter(self._datasets.values())).time.unit
        time = jnp.concatenate([jnp.ravel(ustrip(unit, d.time)) for d in self.values()])
        return Q(jnp.max(time) - jnp.min(time), unit)

    def __getitem__(self, name: str) -> DatasetType:
        return self._datasets[name]

    def __contains__(self, name: str) -> bool:
        return name in self._datasets

    def __len__(self) -> int:
        return len(self._datasets)

    def keys(self) -> Iterator[str]:
        """Dataset/component names."""
        return iter(self._datasets.keys())

    def values(self) -> Iterator[DatasetType]:
        """Dataset/component values."""
        return iter(self._datasets.values())

    def items(self) -> Iterator[tuple[str, DatasetType]]:
        """(name, dataset) pairs."""
        return iter(self._datasets.items())

    def get_datasets_by_type(self, data_type: type[_DT]) -> dict[str, _DT]:
        """Get all datasets/components of a specific data type.

        Parameters
        ----------
        data_type
            Concrete data class (e.g. RVData, AlongScanAstrometryData) to filter by.

        Examples
        --------
        >>> from harv.data.datasets import RVData, AlongScanAstrometryData
        >>> from harv.data.containers import SourceData
        >>> source_data = SourceData(  # doctest: +SKIP
        ...     keck_rv=RVData(...),
        ...     gaia=AlongScanAstrometryData(...),
        ... )
        >>> source_data.get_datasets_by_type(RVData)  # doctest: +SKIP
        {'keck_rv': RVData(...)}
        >>> source_data.get_datasets_by_type(AlongScanAstrometryData)  # doctest: +SKIP
        {'gaia': AlongScanAstrometryData(...)}
        """
        return {k: v for k, v in self._datasets.items() if isinstance(v, data_type)}

    def _require_datasets_by_type(self, data_type: type[_DT]) -> dict[str, _DT]:
        """Like get_datasets_by_type but raises if no datasets of the requested type."""
        datasets = self.get_datasets_by_type(data_type)
        if not datasets:
            msg = f"No datasets of type {data_type.__name__} found"
            raise ValueError(msg)
        return datasets

    def stacked_by_type(self, data_type: type[_DT]) -> _DT:
        """Stack all datasets of the requested type.

        Parameters
        ----------
        data_type
            Concrete data class (e.g. RVData, AlongScanAstrometryData) to filter by
            before stacking.

        Examples
        --------
        >>> from harv.data.datasets import RVData, AlongScanAstrometryData
        >>> from harv.data.containers import SourceData
        >>> source_data = SourceData(  # doctest: +SKIP
        ...     keck_rv=RVData(...),
        ...     wiyn_rv=RVData(...),
        ...     gaia=AlongScanAstrometryData(...),
        ... )
        >>> source_data.stacked_by_type(RVData)  # doctest: +SKIP
        RVData(...)
        """
        return stack_datasets(self._require_datasets_by_type(data_type))

    def indicator_data_by_type(
        self,
        data_type: type[_DT],
        reference: str,
    ) -> tuple[_DT, jax.Array | None, tuple[str, ...] | None]:
        """Return stacked data and indicator flags for one dataset type.

        This is a convenience wrapper around get_datasets_by_type +
        build_indicator_matrix for use in extensions that need to build a kernel matrix
        across multiple datasets of the same type (e.g. multiple RV instruments).

        Parameters
        ----------
        data_type
            Concrete data class (e.g. RVData, AlongScanAstrometryData) to filter by
            before stacking.
        reference
            Name of the reference dataset to use for time coordinates and metadata. Must
            be one of the keys in the returned dict from
            get_datasets_by_type(data_type).
        """
        datasets = self._require_datasets_by_type(data_type)
        stacked, indicator, names = build_indicator_matrix(datasets, reference)
        return stacked, indicator, names

    def instrument_index_by_type(
        self,
        data_type: type[_DT],
    ) -> tuple[_DT, jax.Array, tuple[str, ...]]:
        """Return stacked data and a per-observation instrument index for one type.

        This is a convenience wrapper around get_datasets_by_type +
        build_instrument_index for use in extensions that need to know which
        instrument each observation came from, with no reference instrument (e.g.
        :class:`~harv.models.extensions.MultiSurveyJitter`).

        Parameters
        ----------
        data_type
            Concrete data class (e.g. RVData, AlongScanAstrometryData) to filter by
            before stacking.

        Returns
        -------
        stacked : _DT
            Stacked dataset containing all observations of ``data_type``.
        instrument_index : jax.Array
            Integer array of shape ``(n_obs_total,)``; ``instrument_index[i] == j``
            when observation ``i`` belongs to ``instrument_names[j]``.
        instrument_names : tuple[str, ...]
            Names of all datasets of ``data_type``, in index order.

        Examples
        --------
        >>> from unxt import Q
        >>> from harv import RVData
        >>> from harv.data.containers import SourceData
        >>> source_data = SourceData(
        ...     keck=RVData(time=Q([0.0, 10.0], "day"),
        ...                 rv=Q([1.0, 2.0], "km/s"),
        ...                 rv_err=Q([0.1, 0.1], "km/s")),
        ...     hires=RVData(time=Q([5.0, 20.0, 30.0], "day"),
        ...                  rv=Q([1.0, 2.0, 3.0], "km/s"),
        ...                  rv_err=Q([0.1, 0.1, 0.1], "km/s")),
        ... )
        >>> stacked, index, names = source_data.instrument_index_by_type(RVData)
        >>> names
        ('keck', 'hires')
        >>> index.tolist()
        [0, 0, 1, 1, 1]
        """
        datasets = self._require_datasets_by_type(data_type)
        return build_instrument_index(datasets)

    def plot(
        self,
        ax: Any = None,
        *,
        add_legend: bool = True,
        color_cycler: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Plot all contained datasets on the same axes.

        Dispatches to each dataset's ``.plot()`` method, drawing all components onto a
        single axes panel with a legend showing the names.  Each dataset is assigned a
        distinct color from ``color_cycler`` (or the current ``axes.prop_cycle`` when
        not specified).

        This base implementation does not check that the contained datasets share a
        concrete type; concrete subclasses are responsible for any preconditions
        (:class:`SystemData` enforces homogeneity at construction; :class:`SourceData`
        validates at call time).

        Parameters
        ----------
        ax
            The :class:`matplotlib.axes.Axes` instance to draw on. If ``None``, a new
            figure is created.
        add_legend
            Whether to add a legend labelled by component name. Default: ``True``.
        color_cycler
            A ``cycler.Cycler`` whose ``"color"`` key supplies per-component colors.
            When ``None`` (default), colors are taken from the current
            ``axes.prop_cycle`` rcParam.
        **kwargs
            Forwarded to each component's ``.plot()`` method.  A ``color``
            keyword here overrides the cycler for all components.

        Returns
        -------
            The :class:`matplotlib.axes.Axes` instance.

        Examples
        --------
        >>> import matplotlib.pyplot as plt
        >>> from unxt import Q
        >>> from harv import RVData
        >>> from harv.data.containers import SystemData
        >>> sys_data = SystemData(
        ...     primary=RVData(
        ...         time=Q([0.0, 50.0], "day"),
        ...         rv=Q([10.0, -10.0], "km/s"),
        ...         rv_err=Q([0.5, 0.5], "km/s"),
        ...     ),
        ...     secondary=RVData(
        ...         time=Q([0.0, 50.0], "day"),
        ...         rv=Q([-10.0, 10.0], "km/s"),
        ...         rv_err=Q([0.5, 0.5], "km/s"),
        ...     ),
        ... )
        >>> ax = sys_data.plot()
        >>> plt.close("all")
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        if ax is None:
            _, ax = plt.subplots()

        if "color" not in kwargs:
            if color_cycler is not None:
                colors = list(color_cycler.by_key()["color"])
            else:
                colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        else:
            colors = None

        for i, (name, ds) in enumerate(self._datasets.items()):
            per_ds: dict[str, Any] = {}
            if colors is not None:
                per_ds["color"] = colors[i % len(colors)]
            ds.plot(  # ty: ignore[unresolved-attribute]
                ax=ax, add_labels=(i == 0), label=name, **per_ds, **kwargs
            )

        if add_legend:
            ax.legend()

        return ax


class SystemData(AbstractDatasetContainer):
    """Container for a multi-component system.

    Each named component holds the same concrete data class representing observations of
    a distinct physical body or photocenter in a gravitationally bound system.

    All components share one ``time_ref``: the keyword-only ``time_ref`` if given,
    else the components' own ``time_ref`` if they already agree, else the mean of all
    observation times. The ``time_ref`` keyword is reserved, so a component cannot be
    named ``time_ref``.

    Examples
    --------
    >>> from unxt import Q
    >>> from harv import RVData
    >>> from harv.data.containers import SystemData
    >>> def rv(time_ref=None):
    ...     return RVData(time=Q([0.0, 50.0], "day"), rv=Q([10.0, -10.0], "km/s"),
    ...                   rv_err=Q([0.5, 0.5], "km/s"), time_ref=time_ref)
    >>> SystemData(primary=rv(), secondary=rv()).time_ref.value.item()
    25.0
    >>> data = SystemData(primary=rv(), secondary=rv(), time_ref=Q(0.0, "day"))
    >>> data.time_ref.value.item()
    0.0
    """

    _dataset_type: type[AbstractData] = eqx.field(static=True)

    def __init__(
        self, *, time_ref: ScalarQTime | None = None, **datasets: DatasetType
    ) -> None:
        if not datasets:
            raise ValueError("At least one component must be provided")

        type_map: dict[str, str] = {}
        for name, ds in datasets.items():
            if not isinstance(ds, AbstractData):
                raise TypeError(
                    f"Component '{name}' must be an AbstractData subclass "
                    f"(RVData, AlongScanAstrometryData, ...), got {type(ds).__name__}"
                )
            type_map[name] = type(ds).__name__

        dataset_types = {type(ds) for ds in datasets.values()}
        if len(dataset_types) != 1:
            msg = (
                "SystemData requires all component datasets to have the same "
                f"concrete data class; got {type_map}"
            )
            raise TypeError(msg)

        datasets = cast(
            "dict[str, DatasetType]",
            _synchronize_time_refs(cast("dict[str, AbstractData]", datasets), time_ref),
        )
        self._datasets = datasets
        self._dataset_type = next(iter(dataset_types))

    @property
    def dataset_type(self) -> type[AbstractData]:
        """Concrete dataset class shared by all components."""
        return self._dataset_type

    def stacked(self) -> DatasetType:
        """Stack all component datasets."""
        return stack_datasets(self._datasets)

    def indicator_data(
        self,
        reference: str,
    ) -> tuple[DatasetType, jax.Array | None, tuple[str, ...] | None]:
        """Return stacked data and component-indicator flags."""
        return build_indicator_matrix(self._datasets, reference)


class SourceData(AbstractDatasetContainer):
    """Container for multiple named datasets for a single source.

    Accepts arbitrary named datasets via keyword arguments. Names are user-defined and
    can be anything (e.g., gaia, keck_rv, hst_imaging), except ``time_ref``, which is
    reserved for the keyword below.

    All datasets share one ``time_ref``: the keyword-only ``time_ref`` if given, else
    the datasets' own ``time_ref`` if they already agree, else the mean of all
    observation times (see spec §Shared reference epoch).

    Examples
    --------
    >>> from unxt import Q
    >>> from harv import RVData
    >>> from harv.data.containers import SourceData
    >>> def rv(start, time_ref=None):
    ...     return RVData(time=Q([start, start + 10.0], "day"),
    ...                   rv=Q([1.0, 2.0], "km/s"), rv_err=Q([0.1, 0.1], "km/s"),
    ...                   time_ref=time_ref)

    Datasets with different ``time_ref`` values get the mean of all times:

    >>> SourceData(keck=rv(0.0), hires=rv(100.0)).time_ref.value.item()
    55.0

    A ``time_ref`` the datasets already share is kept:

    >>> t0 = Q(-500.0, "day")
    >>> SourceData(keck=rv(0.0, t0), hires=rv(100.0, t0)).time_ref.value.item()
    -500.0

    An explicit ``time_ref`` overrides the datasets' own:

    >>> SourceData(keck=rv(0.0), hires=rv(100.0), time_ref=t0).time_ref.value.item()
    -500.0
    """

    def __init__(
        self, *, time_ref: ScalarQTime | None = None, **datasets: DatasetType
    ) -> None:
        if not datasets:
            raise ValueError("At least one dataset must be provided")
        for name, ds in datasets.items():
            if not isinstance(ds, AbstractData):
                raise TypeError(
                    f"Dataset '{name}' must be AbstractAstrometryData or "
                    f"RVData, got {type(ds).__name__}"
                )
        # One source: its along-scan datasets must share one reference point.
        _check_shared_static(cast("dict[str, AbstractData]", datasets), "reference")
        datasets = cast(
            "dict[str, DatasetType]",
            _synchronize_time_refs(cast("dict[str, AbstractData]", datasets), time_ref),
        )
        object.__setattr__(self, "_datasets", datasets)

    def _n_astrometry(self) -> int:
        """Number of astrometric datasets."""
        return len(self.get_datasets_by_type(AbstractAstrometryData))

    def _n_rv(self) -> int:
        """Number of radial velocity datasets."""
        return len(self.get_datasets_by_type(RVData))

    def plot(self, *args: Any, **kwargs: Any) -> Any:
        """Plot all datasets on a single axes.

        Only valid when every contained dataset shares the same concrete type;
        plotting heterogeneous types (e.g. RV in km/s and astrometry in mas) on a
        single axes would overlay incompatible y-axes. Use
        :meth:`get_datasets_by_type` to filter to a single type first when needed.

        Parameters mirror :meth:`.AbstractDatasetContainer.plot`.

        Raises
        ------
        TypeError
            If the contained datasets are not all of the same concrete type.
        """
        types = {type(ds) for ds in self._datasets.values()}
        if len(types) > 1:
            type_map = {n: type(d).__name__ for n, d in self._datasets.items()}
            raise TypeError(
                "SourceData.plot() requires all datasets to share the same concrete "
                f"type; got {type_map}. Use .get_datasets_by_type(<DataClass>) to "
                "select one type, then plot the resulting datasets individually."
            )
        return super().plot(*args, **kwargs)


# Type alias for any top-level input accepted by the sampler and likelihoods.
# Use this instead of AbstractData in signatures that also accept SourceData.
InputData = AbstractData | AbstractDatasetContainer
