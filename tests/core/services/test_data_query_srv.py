import numpy as np
import pytest

from core.objects import Region, Spectrum
from core.services import DataQueryService, RegionService, SpectrumService


@pytest.fixture
def srv(simple_collection):
    return DataQueryService(simple_collection)


def test_get_norm_ctx_by_spectrum(srv, spectrum_id):
    ctx = srv.get_norm_ctx(spectrum_id=spectrum_id)

    assert ctx is not None


def test_get_norm_ctx_by_region(srv, region_id):
    ctx = srv.get_norm_ctx(region_id=region_id)

    assert ctx is not None


def test_get_norm_ctx_invalid_args(srv):
    with pytest.raises(ValueError, match="spectrum_id or region_id should be provided"):
        srv.get_norm_ctx()

    with pytest.raises(ValueError, match="Only one of spectrum_id or region_id"):
        srv.get_norm_ctx(spectrum_id="a", region_id="b")


def test_get_spectrum_data_raw(srv, spectrum_id):
    x, y = srv.get_spectrum_data(spectrum_id, normalized=False)

    assert isinstance(x, np.ndarray)
    assert isinstance(y, np.ndarray)


def test_get_spectrum_data_normalized(srv, spectrum_id):
    x_raw, y_raw = srv.get_spectrum_data(spectrum_id, normalized=False)
    x_norm, y_norm = srv.get_spectrum_data(spectrum_id, normalized=True)

    assert np.allclose(x_raw, x_norm)
    assert not np.allclose(y_raw, y_norm)


def test_get_region_data(srv, region_id):
    x, y = srv.get_region_data(region_id)

    assert isinstance(x, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert len(x) == len(y)


def test_get_region_data_normalized(srv, region_id):
    x_raw, y_raw = srv.get_region_data(region_id, normalized=False)
    x_norm, y_norm = srv.get_region_data(region_id, normalized=True)

    assert np.allclose(x_raw, x_norm)
    assert not np.allclose(y_raw, y_norm)


def test_corrected_axis_and_region_use_raw_indices(simple_collection, spectrum_id, region_id):
    spectrum = simple_collection.get_typed(spectrum_id, Spectrum)
    region = simple_collection.get_typed(region_id, Region)
    raw = spectrum.x.copy()
    SpectrumService(simple_collection).set_charge_correction(spectrum_id, -1.25)
    query = DataQueryService(simple_collection)
    x, _ = query.get_spectrum_data(spectrum_id)
    region_x, _ = query.get_region_data(region_id)
    np.testing.assert_array_equal(spectrum.x, raw)
    np.testing.assert_allclose(x, raw - 1.25)
    np.testing.assert_allclose(region_x, (raw - 1.25)[region.slice_])
    assert RegionService(simple_collection).get_slice(region_id, mode="value") == (
        region_x[0],
        region_x[-1],
    )


def test_correction_rejects_nonfinite_value(simple_collection, spectrum_id):
    with pytest.raises(ValueError, match="finite"):
        SpectrumService(simple_collection).set_charge_correction(spectrum_id, float("nan"))
