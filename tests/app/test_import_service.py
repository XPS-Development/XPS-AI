"""Tests for import service."""

from app.command.changes import CompositeChange, CreateSpectrum, SetMetadata
from app.command.core import CommandExecutor, UndoRedoStack, create_default_registry
from app.import_service import import_spectra
from core.metadata import SpectrumMetadata
from core.objects import Spectrum


def test_import_spectra_returns_composite_change():
    """import_spectra returns a CompositeChange."""
    change = import_spectra("tests/data/test_1_spec.txt")
    assert isinstance(change, CompositeChange)
    assert len(change.changes) >= 2


def test_import_spectra_creates_spectrum_and_metadata_changes():
    """import_spectra produces CreateSpectrum and SetSpectrumMetadata per spectrum."""
    change = import_spectra("tests/data/test_1_spec.txt")
    create_changes = [c for c in change.changes if isinstance(c, CreateSpectrum)]
    set_md_changes = [c for c in change.changes if isinstance(c, SetMetadata)]
    assert len(create_changes) == 1
    assert len(set_md_changes) == 1


def test_import_spectra_execute_via_command_executor(empty_collection):
    """import_spectra change can be executed via CommandExecutor."""
    from core.services import CoreContext

    ctx = CoreContext.from_collection(empty_collection)
    stack = UndoRedoStack()
    executor = CommandExecutor(ctx, stack, create_default_registry())

    change = import_spectra("tests/data/test_1_spec.txt")
    executor.execute(change)

    assert len(empty_collection.objects_index) >= 1
    spectrum_ids = [
        oid
        for oid, obj in empty_collection.objects_index.items()
        if obj.__class__.__name__ == "Spectrum"
    ]
    assert len(spectrum_ids) == 1
    metadata = ctx.metadata.get_metadata(spectrum_ids[0])
    assert metadata is not None
    assert isinstance(metadata, SpectrumMetadata)
    assert metadata.name == "Ag3d"
    assert "test_1_spec.txt" in metadata.file
    assert empty_collection.get_typed(spectrum_ids[0], Spectrum).energy_scale == "BE"


def test_import_preserves_selected_kinetic_scale(empty_collection):
    """The imported scale follows the parser output and survives undo and redo."""
    from core.services import CoreContext

    ctx = CoreContext.from_collection(empty_collection)
    executor = CommandExecutor(ctx, UndoRedoStack(), create_default_registry())
    executor.execute(import_spectra("tests/data/test_1_spec.txt", use_binding_energy=False))
    spectrum = next(
        obj for obj in empty_collection.objects_index.values() if isinstance(obj, Spectrum)
    )
    assert spectrum.energy_scale == "KE"
    executor.undo()
    executor.redo()
    assert empty_collection.get_typed(spectrum.id_, Spectrum).energy_scale == "KE"


def test_import_spectra_undo_removes_spectra(empty_collection):
    """Undo after import removes the created spectra."""
    from core.services import CoreContext

    ctx = CoreContext.from_collection(empty_collection)
    stack = UndoRedoStack()
    executor = CommandExecutor(ctx, stack, create_default_registry())

    change = import_spectra("tests/data/test_1_spec.txt")
    executor.execute(change)
    assert len(empty_collection.objects_index) >= 1

    executor.undo()
    assert len(empty_collection.objects_index) == 0


def test_import_spectra_vamas_creates_multiple_spectra(empty_collection):
    """Import from VAMAS file creates one spectrum per block."""
    from core.services import CoreContext

    ctx = CoreContext.from_collection(empty_collection)
    stack = UndoRedoStack()
    executor = CommandExecutor(ctx, stack, create_default_registry())

    change = import_spectra("tests/data/test_1_spec.vms")
    executor.execute(change)

    spectrum_count = sum(
        1 for obj in empty_collection.objects_index.values() if obj.__class__.__name__ == "Spectrum"
    )
    assert spectrum_count >= 1


def test_import_spectra_averaged_regions_creates_multiple_spectra(empty_collection):
    """Import from averaged-regions CSV creates one spectrum per column pair."""
    from core.services import CoreContext

    ctx = CoreContext.from_collection(empty_collection)
    stack = UndoRedoStack()
    executor = CommandExecutor(ctx, stack, create_default_registry())

    change = import_spectra("tests/data/test_averaged_regions.csv")
    create_changes = [c for c in change.changes if isinstance(c, CreateSpectrum)]
    set_md_changes = [c for c in change.changes if isinstance(c, SetMetadata)]
    assert len(create_changes) == 3
    assert len(set_md_changes) == 3

    executor.execute(change)

    spectrum_ids = [
        oid
        for oid, obj in empty_collection.objects_index.items()
        if obj.__class__.__name__ == "Spectrum"
    ]
    assert len(spectrum_ids) == 3
    names: set[str] = set()
    for sid in spectrum_ids:
        metadata = ctx.metadata.get_metadata(sid)
        assert isinstance(metadata, SpectrumMetadata)
        names.add(metadata.name)
    assert names == {"C1s", "O1s", "Ti2p"}

    executor.undo()
    assert len(empty_collection.objects_index) == 0
