import jax
import jax.numpy as jnp
import pytest
from unxt import Q

from harv.data import AlongScanAstrometryData, RVData


def _make_rv_data(time: list[float], unit: str = "day") -> RVData:
    n = len(time)
    return RVData(
        time=Q(jnp.array(time), unit),
        rv=Q(jnp.zeros(n), "km/s"),
        rv_err=Q(jnp.ones(n), "km/s"),
    )


def _make_astrometry_data(time: list[float]) -> AlongScanAstrometryData:
    n = len(time)
    return AlongScanAstrometryData(
        time=Q(jnp.array(time), "day"),
        al_position=Q(jnp.zeros(n), "mas"),
        al_position_err=Q(jnp.ones(n), "mas"),
        scan_angle=Q(jnp.zeros(n), "rad"),
        parallax_factor=jnp.zeros(n),
    )


class TestTimeSpan:
    """Spec §Data layer: ``time_span`` is ``max(time) - min(time)``."""

    def test_rv_unsorted_times(self):
        span = _make_rv_data([20.0, 0.0, 50.0]).time_span
        assert str(span.unit) == "d"
        assert float(span.value) == 50.0

    def test_keeps_time_unit(self):
        span = _make_rv_data([1.0, 3.5], unit="yr").time_span
        assert str(span.unit) == "yr"
        assert float(span.value) == pytest.approx(2.5)

    def test_gaia(self):
        span = _make_astrometry_data([100.0, 300.0, 250.0]).time_span
        assert float(span.to("day").value) == 200.0

    def test_under_jit(self):
        span = jax.jit(lambda d: d.time_span)(_make_rv_data([20.0, 0.0, 50.0]))
        assert float(span.to("day").value) == 50.0

    def test_under_vmap_over_stacked_datasets(self):
        datasets = [_make_rv_data([0.0, 10.0, 5.0]), _make_rv_data([3.0, 103.0, 50.0])]
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *datasets)
        spans = jax.vmap(lambda d: d.time_span)(stacked)
        assert jnp.allclose(spans.to("day").value, jnp.array([10.0, 100.0]))
