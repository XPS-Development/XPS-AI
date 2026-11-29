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


@pytest.mark.parametrize("expression", ["p1 * 2", "missing + 2", "p2 + 2"])
def test_conflicting_or_invalid_constraints_leave_document_unchanged(simple_collection, expression):
    _second_spectrum(simple_collection)
    ctx = CoreContext.from_collection(simple_collection)
    second = simple_collection.get_typed("p2", Peak)
    second.set_param("cen", expr=expression)
    raw = simple_collection.get_typed("s1", Spectrum).x.copy()
    with pytest.raises(ValueError, match="expression"):
        ChargeCorrectionUseCases(ctx).preview("p1", -1, ["s1", "s2"], confirm_unknown_scale=True)
    np.testing.assert_array_equal(simple_collection.get_typed("s1", Spectrum).x, raw)
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == 0
    assert simple_collection.get_typed("p1", Peak).get_param("cen").value == 0
    assert second.get_param("cen").expr == expression


@pytest.mark.parametrize("axis_kind", ["ascending", "descending", "windows"])
def test_shift_preserves_evaluated_curves_and_irregular_grid(simple_collection, axis_kind):
    from app.query_service import QueryService
    from core.evaluation import component_y

    spectrum = simple_collection.get_typed("s1", Spectrum)
    axis = np.linspace(-10, 10, len(spectrum.x)) ** 3
    if axis_kind == "descending":
        axis = axis[::-1].copy()
    elif axis_kind == "windows":
        axis = np.concatenate((axis[:100], axis[:100]))
    spectrum.x = axis
    original = spectrum.x.copy()
    ctx = CoreContext.from_collection(simple_collection)
    query = QueryService(ctx)
    region, components = query.get_region_dto_repr("r1")
    before = [component_y(component, region.x, region.y) for component in components]
    executor = CommandExecutor(ctx, UndoRedoStack(), create_default_registry())
    executor.execute(
        ChargeCorrectionUseCases(ctx).preview("p1", -1, ["s1"], confirm_unknown_scale=True).change
    )
    shifted_region, shifted_components = query.get_region_dto_repr("r1")
    for expected, component in zip(before, shifted_components, strict=True):
        np.testing.assert_allclose(
            component_y(component, shifted_region.x, shifted_region.y), expected, atol=1e-12
        )
    executor.execute(ChargeCorrectionUseCases(ctx).reset(["s1"]))
    np.testing.assert_array_equal(ctx.data.get_spectrum_data("s1")[0], original)


def test_custom_model_energy_contract_controls_reference_and_transfer(simple_collection):
    from app.dto_service import DTOService
    from core.math_models import ParameterSpec
    from core.post_processing import step_from_components

    class CustomPeak(PseudoVoigtPeakModel):
        name = "custom-reference"
        parameter_schema = (
            ParameterSpec("position", 0),
            ParameterSpec("edge", 5),
            ParameterSpec("width", 1),
        )
        absolute_energy_parameters = ("position", "edge")
        reference_position_parameter = "position"

    peak = Peak(
        model=CustomPeak(), region_id="r1", component_id="custom", position=2, edge=5, width=1
    )
    simple_collection.add(peak)
    ctx = CoreContext.from_collection(simple_collection)
    service = ChargeCorrectionUseCases(ctx)
    executor = CommandExecutor(ctx, UndoRedoStack(), create_default_registry())
    executor.execute(service.preview("custom", 1, ["s1"], confirm_unknown_scale=True).change)
    assert peak.get_param("position").value == 1
    assert peak.get_param("edge").value == 4
    assert peak.get_param("width").value == 1
    assert not peak.get_param("position").vary
    descriptor = step_from_components("s1", [DTOService(ctx).get_component("custom")]).peaks[0]
    assert descriptor.position == 1
    executor.execute(service.reset(["s1"]))
    assert peak.get_param("position").value == 2
    assert peak.get_param("edge").value == 5


def test_fit_and_csv_use_working_axis_after_correction(simple_collection, tmp_path):
    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters

    app = AppOrchestrator(simple_collection, AppParameters())
    app.apply_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    raw = simple_collection.get_typed("s1", Spectrum).x.copy()
    app.optimize_regions(spectrum_ids=["s1"])
    peak = simple_collection.get_typed("p1", Peak)
    assert peak.get_param("cen").value == pytest.approx(-1)
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == -1
    path = tmp_path / "spectrum.csv"
    app.export_spectrum("s1", path)
    exported = np.loadtxt(path, delimiter=",", skiprows=1)
    np.testing.assert_allclose(exported[:, 0], raw - 1)


def test_zero_shift_can_fix_and_release_reference(simple_collection):
    ctx = CoreContext.from_collection(simple_collection)
    service = ChargeCorrectionUseCases(ctx)
    executor = CommandExecutor(ctx, UndoRedoStack(), create_default_registry())
    param = simple_collection.get_typed("p1", Peak).get_param("cen")
    executor.execute(service.preview("p1", 0, ["s1"], confirm_unknown_scale=True).change)
    assert not param.vary
    executor.execute(
        service.preview("p1", 0, ["s1"], confirm_unknown_scale=True, fix_reference=False).change
    )
    assert param.vary
    executor.undo()
    assert not param.vary
    executor.undo()
    assert param.vary


def test_link_after_different_corrections_stays_on_working_scale(simple_collection):
    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters

    _second_spectrum(simple_collection)
    second = simple_collection.get_typed("p2", Peak)
    second.set_param("cen", value=1.3)
    app = AppOrchestrator(simple_collection, AppParameters())
    app.apply_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    app.apply_charge_correction("p2", 1, ["s2"], confirm_unknown_scale=True, fix_reference=False)
    second.set_param("cen", expr="p1 + 2")
    app.optimize_regions(spectrum_ids=["s1", "s2"])
    first = simple_collection.get_typed("p1", Peak)
    assert second.get_param("cen").value == pytest.approx(first.get_param("cen").value + 2)
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == pytest.approx(-1)
    assert simple_collection.get_typed("s2", Spectrum).charge_correction == pytest.approx(-0.3)


def test_csv_evaluation_uses_region_indices_when_windows_repeat(simple_collection, tmp_path):
    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters

    spectrum = simple_collection.get_typed("s1", Spectrum)
    spectrum.x = np.tile(np.linspace(0, 1, 100), 2)
    region = simple_collection.get_typed("r1", Region)
    region.slice_ = slice(100, 180)
    app = AppOrchestrator(simple_collection, AppParameters())
    app.apply_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    path = tmp_path / "evaluated.csv"
    app.export_spectrum("s1", path, include_evaluated_components=True)
    import csv

    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["peak_sum"] == "nan"
    assert rows[100]["peak_sum"] != "nan"
    assert rows[179]["peak_sum"] != "nan"
    assert rows[180]["peak_sum"] == "nan"


def test_copy_with_link_uses_working_coordinates(simple_collection):
    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters

    source = simple_collection.get_typed("s1", Spectrum)
    simple_collection.add(Spectrum(source.x.copy(), source.y.copy(), id_="s2"))
    app = AppOrchestrator(simple_collection, AppParameters())
    app.apply_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    assert app.copy_decomposition("s1", ["s2"], {("p1", "cen"): True}) == ["s2"]
    region_id = app.query.get_regions_ids("s2")[0]
    peak_id = app.query.get_peaks_ids(region_id)[0]
    copied = app.query.get_component_dto(peak_id)
    assert copied.parameters["cen"].value == -1
    assert copied.parameters["cen"].expr is not None
    source_bounds = app.query.get_region_slice("r1", mode="value")
    target_bounds = app.query.get_region_slice(region_id, mode="value")
    assert target_bounds == pytest.approx(source_bounds, abs=0.11)
    with pytest.raises(ValueError, match="Conflicting expression"):
        app.reset_charge_correction(["s1"])


def test_correction_marks_postprocessing_stale_and_refreshes_matching_input(simple_collection):
    from dataclasses import replace

    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters
    from app.post_processing import build_matching_input
    from core.post_processing import MatchingSeries, PeakDescriptor, SeriesStep, match_series
    from core.post_processing.fingerprint import input_fingerprint
    from core.post_processing.state import PostProcessingSeries

    series = PostProcessingSeries("pp", "Series", ("s1",))
    matching = MatchingSeries(
        "pp", (SeriesStep("s1", (PeakDescriptor("p1", "r1", "pseudo-voigt", 0, 1, 1, 1, 0),)),)
    )
    series = replace(
        series,
        result=match_series(matching),
        input_fingerprint=input_fingerprint(simple_collection, series),
    )
    simple_collection.post_processing[series.id_] = series
    app = AppOrchestrator(simple_collection, AppParameters())
    assert not app.query.get_post_processing_series("pp").stale
    app.apply_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    assert app.query.get_post_processing_series("pp").stale
    current = build_matching_input(app.query, series)
    assert current.steps[0].peaks[0].position == -1
    assert current.steps[0].peaks[0].component_id == "p1"
    table = app.query.get_post_processing_table("pp")
    position_index = next(i for i, column in enumerate(table.columns) if column.id_ == "position")
    assert table.rows[0].cells[position_index].value == -1
    assert simple_collection.post_processing["pp"].result.series.steps[0].peaks[0].position == 0
    app.undo()
    assert not app.query.get_post_processing_series("pp").stale


def test_transitive_constraint_outside_selection_blocks_transfer(simple_collection):
    _second_spectrum(simple_collection)
    source = simple_collection.get_typed("s1", Spectrum)
    simple_collection.add(Spectrum(source.x.copy(), source.y.copy(), id_="s3"))
    simple_collection.add(Region(slice(20, 180), parent_id="s3", id_="r3"))
    third = Peak(model=PseudoVoigtPeakModel(), region_id="r3", component_id="p3", cen=3)
    third.set_param("cen", expr="p2 + 1")
    simple_collection.add(third)
    simple_collection.get_typed("p2", Peak).set_param("cen", expr="p1 + 2")
    service = ChargeCorrectionUseCases(CoreContext.from_collection(simple_collection))
    with pytest.raises(ValueError, match="p3"):
        service.preview("p1", -1, ["s1", "s2"], confirm_unknown_scale=True)
    assert all(
        simple_collection.get_typed(sid, Spectrum).charge_correction == 0
        for sid in ("s1", "s2", "s3")
    )


def test_saved_correction_can_reset_after_reference_deletion(simple_collection):
    from core.io.serialization import deserialize, serialize

    ctx = CoreContext.from_collection(simple_collection)
    executor = CommandExecutor(ctx, UndoRedoStack(), create_default_registry())
    executor.execute(
        ChargeCorrectionUseCases(ctx).preview("p1", -1, ["s1"], confirm_unknown_scale=True).change
    )
    simple_collection.remove("p1")
    restored_result = deserialize(serialize(simple_collection), mode="new")
    assert isinstance(restored_result, tuple)
    restored, _ = restored_result
    spectrum = restored.get_typed("s1", Spectrum)
    assert spectrum.correction_reference_peak_id == "p1"
    assert spectrum.charge_correction == -1
    np.testing.assert_array_equal(spectrum.working_x, spectrum.x - 1)
    restored_ctx = CoreContext.from_collection(restored)
    restored_executor = CommandExecutor(restored_ctx, UndoRedoStack(), create_default_registry())
    restored_executor.execute(ChargeCorrectionUseCases(restored_ctx).reset(["s1"]))
    assert spectrum.charge_correction == 0
    assert spectrum.correction_reference_peak_id is None
    np.testing.assert_array_equal(spectrum.working_x, spectrum.x)


def test_estimated_preview_is_applied_once_and_rejects_stale_state(simple_collection, monkeypatch):
    import app.orchestration as orchestration
    from app.parameters import AppParameters

    app = orchestration.AppOrchestrator(simple_collection, AppParameters())
    original_optimize = orchestration.optimize
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return original_optimize(*args, **kwargs)

    monkeypatch.setattr(orchestration, "optimize", count)
    preview = app.estimate_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    assert len(calls) == 1
    app.apply_charge_correction_preview(preview)
    assert len(calls) == 1
    app.undo()
    preview = app.preview_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    simple_collection.get_typed("p1", Peak).set_param("sig", value=2)
    with pytest.raises(ValueError, match="document changed"):
        app.apply_charge_correction_preview(preview)
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == 0


def test_split_corrected_region_preserves_reference_constraints_and_undo(simple_collection):
    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters

    app = AppOrchestrator(simple_collection, AppParameters(automatic_methods=False))
    app.apply_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True)
    peak = simple_collection.get_typed("p1", Peak)
    peak.set_param("cen", lower=-3, upper=2)
    x = app.query.get_spectrum_dto("s1").x
    app.split_region("r1", float(x[95]))
    moved = simple_collection.get_typed("p1", Peak)
    assert moved is peak
    assert moved.parent_id != "r1"
    assert (moved.get_param("cen").lower, moved.get_param("cen").upper) == (-3, 2)
    assert not moved.get_param("cen").vary
    app.undo()
    assert peak.parent_id == "r1"
    assert not peak.get_param("cen").vary


def test_fit_with_free_reference_changes_position_without_changing_correction(simple_collection):
    from app.orchestration import AppOrchestrator
    from app.parameters import AppParameters

    app = AppOrchestrator(simple_collection, AppParameters())
    app.apply_charge_correction("p1", -1, ["s1"], confirm_unknown_scale=True, fix_reference=False)
    peak = simple_collection.get_typed("p1", Peak)
    peak.set_param("cen", value=-0.6)
    app.optimize_regions(spectrum_ids=["s1"])
    assert peak.get_param("cen").value == pytest.approx(-1, abs=0.1)
    assert peak.get_param("cen").vary
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == -1


def test_scaled_constraint_rejects_even_equal_shifts(simple_collection):
    _second_spectrum(simple_collection)
    first = simple_collection.get_typed("p1", Peak)
    second = simple_collection.get_typed("p2", Peak)
    first.set_param("cen", value=1)
    second.set_param("cen", value=2, expr="p1 * 2")
    service = ChargeCorrectionUseCases(CoreContext.from_collection(simple_collection))
    with pytest.raises(ValueError, match="Conflicting expression"):
        service.preview("p1", 0, ["s1", "s2"], confirm_unknown_scale=True)
    assert first.get_param("cen").value == 1
    assert second.get_param("cen").value == 2


def test_stale_linked_reference_is_rejected_before_delta_calculation(simple_collection):
    _second_spectrum(simple_collection)
    first = simple_collection.get_typed("p1", Peak)
    second = simple_collection.get_typed("p2", Peak)
    first.set_param("cen", value=0, expr="p2 + 2")
    second.set_param("cen", value=1)
    service = ChargeCorrectionUseCases(CoreContext.from_collection(simple_collection))
    # The proposed shift would make the stale value match the expression, but
    # it must not be used as a reference position in the first place.
    with pytest.raises(ValueError, match="Conflicting expression"):
        service.preview("p1", 3, ["s1"], confirm_unknown_scale=True)
    assert simple_collection.get_typed("s1", Spectrum).charge_correction == 0
