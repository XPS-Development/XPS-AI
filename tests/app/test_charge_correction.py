"""Charge correction preparation and command behavior."""

import numpy as np
import pytest

from app.command.core import CommandExecutor, UndoRedoStack, create_default_registry
from app.usecases.charge_correction import ChargeCorrectionUseCases
from core.math_models import PseudoVoigtPeakModel
from core.objects import Peak, Region, Spectrum
from core.services import CoreContext


def _second_spectrum(collection):
    first = collection.get_typed("s1", Spectrum)
    collection.add(Spectrum(first.x.copy(), first.y.copy(), id_="s2"))
    collection.add(Region(slice(20, 180), parent_id="s2", id_="r2"))
    collection.add(Peak(model=PseudoVoigtPeakModel(), region_id="r2", component_id="p2", cen=2))


def test_apply_repeat_reset_and_undo(simple_collection):
    _second_spectrum(simple_collection)
    ctx = CoreContext.from_collection(simple_collection)
    service = ChargeCorrectionUseCases(ctx)
    executor = CommandExecutor(ctx, UndoRedoStack(), create_default_registry())
    peak = simple_collection.get_typed("p1", Peak)
    peak.set_param("cen", value=0, lower=-2, upper=3)
    raw = simple_collection.get_typed("s1", Spectrum).x.copy()
    preview = service.preview("p1", -1, ["s1", "s2"], confirm_unknown_scale=True)
    assert preview.delta == -1
    executor.execute(preview.change)
    assert peak.get_param("cen").value == -1
    assert (peak.get_param("cen").lower, peak.get_param("cen").upper) == (-3, 2)
    assert not peak.get_param("cen").vary
    np.testing.assert_allclose(ctx.data.get_spectrum_data("s1")[0], raw - 1)
    again = service.preview("p1", -1.1, ["s1", "s2"], confirm_unknown_scale=True)
    assert again.corrections[0][2] == pytest.approx(-1.1)
    executor.execute(again.change)
    executor.execute(service.reset(["s1"]))
    assert peak.get_param("cen").value == pytest.approx(0)
    np.testing.assert_array_equal(ctx.data.get_spectrum_data("s1")[0], raw)
    assert simple_collection.get_typed("s2", Spectrum).charge_correction == pytest.approx(-1.1)
    executor.undo()
    assert peak.get_param("cen").value == pytest.approx(-1.1)
    executor.undo()
    executor.undo()
    assert peak.get_param("cen").vary
    assert peak.get_param("cen").value == 0
    executor.redo()
    assert peak.get_param("cen").value == -1


def test_linked_transfer_is_checked_before_mutation(simple_collection):
    _second_spectrum(simple_collection)
    ctx = CoreContext.from_collection(simple_collection)
    service = ChargeCorrectionUseCases(ctx)
    second = simple_collection.get_typed("p2", Peak)
    second.set_param("cen", expr="p1 + 2")
    with pytest.raises(ValueError, match=r"Conflicting expression.*p2"):
        service.preview("p1", -1, ["s1"], confirm_unknown_scale=True)
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == 0
    preview = service.preview("p1", -1, ["s1", "s2"], confirm_unknown_scale=True)
    CommandExecutor(ctx, UndoRedoStack(), create_default_registry()).execute(preview.change)
    assert second.get_param("cen").value == 1
    assert second.get_param("cen").expr == "p1 + 2"
    with pytest.raises(ValueError, match="Conflicting expression"):
        service.reset(["s1"])


def test_scale_and_reference_validation(simple_collection):
    _second_spectrum(simple_collection)
    service = ChargeCorrectionUseCases(CoreContext.from_collection(simple_collection))
    with pytest.raises(ValueError, match="reference spectrum"):
        service.preview("p1", 1, ["s2"])
    with pytest.raises(ValueError, match="unknown scale"):
        service.preview("p1", 1, ["s1"])
    simple_collection.get_typed("s1", Spectrum).energy_scale = "BE"
    simple_collection.get_typed("s2", Spectrum).energy_scale = "KE"
    with pytest.raises(ValueError, match="cannot be mixed"):
        service.preview("p1", 1, ["s1", "s2"], confirm_unknown_scale=True)


def test_estimate_fixed_reference_is_transactional(simple_collection):
    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters

    peak = simple_collection.get_typed("p1", Peak)
    peak.set_param("cen", value=0.4, vary=False)
    app = AppOrchestrator(simple_collection, AppParameters())
    preview = app.estimate_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    assert abs(preview.current_position) < 0.1
    assert peak.get_param("cen").value == 0.4
    assert not app.can_undo
    app.apply_estimated_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    assert peak.get_param("cen").value == pytest.approx(-1)
    assert not peak.get_param("cen").vary
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == pytest.approx(
        preview.delta
    )
    app.undo()
    assert peak.get_param("cen").value == 0.4
    assert not peak.get_param("cen").vary


def test_reference_estimation_failure_does_not_modify_document(simple_collection, monkeypatch):
    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters

    app = AppOrchestrator(simple_collection, AppParameters())

    def fail(*args, **kwargs):
        raise RuntimeError("estimation failed")

    monkeypatch.setattr("app.orchestration.optimize", fail)
    with pytest.raises(RuntimeError, match="estimation failed"):
        app.apply_estimated_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == 0
    assert simple_collection.get_typed("p1", Peak).get_param("cen").value == 0
    assert not app.can_undo
