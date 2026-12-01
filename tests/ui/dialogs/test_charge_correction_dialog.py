"""Charge-correction dialog previews the shift and applies the current selection."""

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

from core.math_models import PseudoVoigtPeakModel
from core.objects import Peak, Spectrum
from ui.controller import ControllerWrapper
from ui.dialogs.charge_correction_dialog import ChargeCorrectionDialog
from ui.trees.properties_panel import PropertiesPanel


def test_different_reference_requires_confirmation(simple_collection, monkeypatch):
    app = QApplication.instance() or QApplication([])
    simple_collection.add(
        Peak(model=PseudoVoigtPeakModel(), region_id="r1", component_id="p2", cen=2)
    )
    controller = ControllerWrapper(collection=simple_collection)
    controller.apply_charge_correction("p1", -1, ["s1"])
    dialog = ChargeCorrectionDialog(controller, "p2")
    dialog.target.setText("0")
    answers = iter((QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes))

    def question(_parent, _title, text, _buttons, default):
        assert "-1.00 → -2.00 eV" in text
        assert default == QMessageBox.StandardButton.No
        return next(answers)

    monkeypatch.setattr(QMessageBox, "question", question)
    spectrum = simple_collection.get_typed("s1", Spectrum)
    dialog._apply()
    assert spectrum.charge_correction == -1
    assert spectrum.correction_reference_peak_id == "p1"
    dialog._apply()
    assert spectrum.charge_correction == -2
    assert spectrum.correction_reference_peak_id == "p2"
    dialog.close()
    assert app is not None


def test_target_row_click_and_drag(simple_collection):
    app = QApplication.instance() or QApplication([])
    source = simple_collection.get_typed("s1", Spectrum)
    for sid in ("s2", "s3", "s4"):
        simple_collection.add(Spectrum(source.x, source.y, id_=sid))
    dialog = ChargeCorrectionDialog(ControllerWrapper(collection=simple_collection), "p1")
    dialog.show()
    QApplication.processEvents()
    tree = dialog.targets
    first = tree.visualItemRect(dialog._spectrum_items["s2"]).center()
    last = tree.visualItemRect(dialog._spectrum_items["s4"]).center()
    QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=first)
    assert dialog._selected_ids() == ["s1", "s2"]

    QTest.mousePress(tree.viewport(), Qt.MouseButton.LeftButton, pos=last)
    tree.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(first),
            QPointF(tree.viewport().mapToGlobal(first)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    QTest.mouseRelease(tree.viewport(), Qt.MouseButton.LeftButton, pos=first)
    assert dialog._selected_ids() == ["s1", "s2", "s3", "s4"]
    dialog.search.setText("S3")
    assert not dialog._spectrum_items["s3"].isHidden()
    assert dialog._spectrum_items["s2"].isHidden()
    assert dialog._selected_ids() == ["s1", "s2", "s3", "s4"]
    dialog.search.clear()
    assert not dialog._spectrum_items["s2"].isHidden()
    dialog.close()
    assert app is not None


def test_preview_keeps_reference_selected(simple_collection):
    app = QApplication.instance() or QApplication([])
    controller = ControllerWrapper(collection=simple_collection)
    dialog = ChargeCorrectionDialog(controller, "p1")
    file_item = dialog.targets.topLevelItem(0)
    assert file_item is not None
    item = file_item.child(0).child(0)
    assert item.checkState(0) == Qt.CheckState.Checked
    assert not item.flags() & Qt.ItemFlag.ItemIsUserCheckable
    dialog.target.setText("-1")
    button = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert button.isEnabled()
    assert dialog.preview_label.text() == "-1.00 eV"
    dialog._apply()
    assert controller.query.get_spectrum_dto("s1").x[0] == simple_collection.get("s1").x[0] - 1
    assert controller.can_undo
    dialog.close()
    assert app is not None


def test_charge_footer_opens_reference_in_another_spectrum(simple_collection):
    app = QApplication.instance() or QApplication([])
    source = simple_collection.get_typed("s1", Spectrum)
    simple_collection.add(Spectrum(source.x, source.y, id_="s2"))
    controller = ControllerWrapper(collection=simple_collection)
    controller.set_selection("s2")
    panel = PropertiesPanel(controller)
    assert panel._charge_summary.isHidden()
    assert panel._charge_reference.isHidden()

    controller.apply_charge_correction("p1", -1, ["s1", "s2"])
    panel.refresh()
    assert not panel._charge_summary.isHidden()
    assert not panel._charge_reference.isHidden()
    assert "-1.00 eV" in panel._charge_summary.text()
    panel._charge_reference.linkActivated.emit("open")
    reopened = panel.findChild(ChargeCorrectionDialog)
    assert reopened is not None
    assert reopened.target.text() == "-1.00"
    assert reopened._selected_ids() == ["s1", "s2"]
    reopened.close()
    panel._charge_reference.linkActivated.emit("reference")
    assert controller.selected_spectrum_id == "s1"
    assert controller.selected_component_id == "p1"
    from_peak = ChargeCorrectionDialog(controller, "p1")
    assert from_peak.target.text() == "-1.00"
    assert from_peak._selected_ids() == ["s1", "s2"]
    from_peak.close()
    QApplication.processEvents()
    panel.close()
    assert app is not None
