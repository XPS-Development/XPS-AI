"""Charge-correction dialog previews the shift and applies the current selection."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialogButtonBox

from ui.controller import ControllerWrapper
from ui.dialogs.charge_correction_dialog import ChargeCorrectionDialog


def test_preview_requires_scale_confirmation_and_keeps_reference_selected(simple_collection):
    app = QApplication.instance() or QApplication([])
    controller = ControllerWrapper(collection=simple_collection)
    dialog = ChargeCorrectionDialog(controller, "s1")
    item = dialog.targets.item(0)
    assert item.checkState() == Qt.CheckState.Checked
    assert not item.flags() & Qt.ItemFlag.ItemIsEnabled
    dialog.target.setText("-1")
    button = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not button.isEnabled()
    dialog.confirm_unknown.setChecked(True)
    assert button.isEnabled()
    assert "-1.0000" in dialog.preview_label.text()
    dialog._apply()
    assert controller.query.get_spectrum_dto("s1").x[0] == simple_collection.get("s1").x[0] - 1
    assert controller.can_undo
    dialog.close()
    assert app is not None
