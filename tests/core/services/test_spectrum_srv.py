import numpy as np
import pytest

from core.math_models import NormalizationContext
from core.objects import Spectrum
from core.services import SpectrumService


@pytest.fixture
def srv(simple_collection):
    return SpectrumService(simple_collection)


def test_create_spectrum(srv):
    x = np.linspace(0, 10, 100)
    y = np.random.rand(100)

    sid = srv.create_spectrum(x, y)

    spectrum = srv.collection.get_typed(sid, Spectrum)

    assert spectrum.id_ == sid
    assert np.allclose(spectrum.x, x)
    assert np.allclose(spectrum.y, y)
    assert isinstance(spectrum.norm_ctx, NormalizationContext)


def test_create_spectrum_with_explicit_id(simple_gauss_spectrum, srv):
    x, y = simple_gauss_spectrum

    sid = srv.create_spectrum(x, y, spectrum_id="spec-1")

    assert sid == "spec-1"


def test_replace_data_updates_arrays_and_norm_ctx(simple_gauss_spectrum, srv):
    x, y = simple_gauss_spectrum

    sid = srv.create_spectrum(x, y)

    new_x = x + 1
    new_y = y + 1

    srv.replace_data(sid, new_x, new_y)

    spectrum = srv.collection.get_typed(sid, Spectrum)

    assert np.allclose(spectrum.x, new_x)
    assert np.allclose(spectrum.y, new_y)
    assert spectrum.norm_ctx.offset == pytest.approx(new_y.min())


def test_remove_spectrum_removes_object(srv, spectrum_id):
    removed_objects = srv.detach(spectrum_id)

    assert len(removed_objects) == 4  # spectrum, region, peak, background
    assert isinstance(removed_objects[0], Spectrum)
    assert removed_objects[0].id_ == spectrum_id
    assert spectrum_id not in srv.collection.objects_index


def test_replace_data_requires_reset_when_corrected_spectrum_has_regions(srv, spectrum_id):
    spectrum = srv.collection.get_typed(spectrum_id, Spectrum)
    srv.set_charge_correction(spectrum_id, -1)
    with pytest.raises(ValueError, match="Reset charge correction"):
        srv.replace_data(spectrum_id, spectrum.x + 2, spectrum.y)
    assert spectrum.charge_correction == -1
