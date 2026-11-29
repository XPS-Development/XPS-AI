"""Dialog for selecting reference peaks and charge-correction targets."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from ui.controller import ControllerWrapper


class ChargeCorrectionDialog(QDialog):
    """Preview and apply a correction to explicitly selected spectra."""

    def __init__(
        self, controller: ControllerWrapper, spectrum_id: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._spectra, self._references = controller.charge_correction_options()
        self.setWindowTitle("Charge correction")
        self.resize(560, 560)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.reference = QComboBox(self)
        names = {s.id_: s.name for s in self._spectra}
        for reference in self._references:
            self.reference.addItem(
                f"{names.get(reference.spectrum_id, reference.spectrum_id)} / "
                f"{reference.region_id} / {reference.name}",
                reference.peak_id,
            )
        index = next(
            (i for i, ref in enumerate(self._references) if ref.spectrum_id == spectrum_id), -1
        )
        if index >= 0:
            self.reference.setCurrentIndex(index)
        self.current = QLabel(self)
        self.target = QLineEdit(self)
        self.target.setValidator(QDoubleValidator(self.target))
        self.target.setPlaceholderText("Enter reference energy (eV)")
        form.addRow("Reference peak", self.reference)
        form.addRow("Current position", self.current)
        form.addRow("Target energy (eV)", self.target)
        layout.addLayout(form)
        layout.addWidget(QLabel("Spectra to correct (reference spectrum is required):", self))
        self.targets = QListWidget(self)
        for spectrum in self._spectra:
            previous = (
                f"; target {spectrum.target:.4f} eV, reference {spectrum.reference_peak_id}"
                if spectrum.target is not None
                else ""
            )
            item = QListWidgetItem(
                f"{spectrum.name} [{spectrum.scale or 'unknown'}]  "
                f"current {spectrum.correction:+.4f} eV{previous}",
                self.targets,
            )
            item.setData(Qt.ItemDataRole.UserRole, spectrum.id_)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if spectrum.id_ == spectrum_id else Qt.CheckState.Unchecked
            )
        layout.addWidget(self.targets)
        self.confirm_unknown = QCheckBox(
            "I confirm spectra with unknown scale use the same energy scale", self
        )
        layout.addWidget(self.confirm_unknown)
        self.fix_reference = QCheckBox("Fix reference position at the target", self)
        self.fix_reference.setChecked(True)
        layout.addWidget(self.fix_reference)
        self.estimate = QCheckBox("Estimate reference position with a fit before correction", self)
        layout.addWidget(self.estimate)
        self.fit_group = QCheckBox("Fit selected spectra after correction", self)
        self.fit_group.setEnabled(False)
        layout.addWidget(self.fit_group)
        self.preview_label = QLabel(self)
        self.preview_label.setWordWrap(True)
        layout.addWidget(self.preview_label)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        self.buttons.accepted.connect(self._apply)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.reference.currentIndexChanged.connect(self._reference_changed)
        self.target.textChanged.connect(self._update_preview)
        self.targets.itemChanged.connect(self._update_preview)
        self.confirm_unknown.toggled.connect(self._update_preview)
        self.fix_reference.toggled.connect(self._update_preview)
        self.estimate.toggled.connect(self._estimate_changed)
        self._reference_changed()

    def _selected_ids(self) -> list[str]:
        return [
            self.targets.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.targets.count())
            if self.targets.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _reference_changed(self) -> None:
        index = self.reference.currentIndex()
        if index < 0:
            self.current.setText("No eligible reference peaks")
            self._update_preview()
            return
        reference = self._references[index]
        spectrum = next(s for s in self._spectra if s.id_ == reference.spectrum_id)
        residual = (
            f"; residual {reference.position - spectrum.target:+.4f} eV"
            if spectrum.target is not None and spectrum.reference_peak_id == reference.peak_id
            else ""
        )
        self.current.setText(
            f"{reference.position:.4f} eV ({spectrum.scale or 'unknown scale'}){residual}"
        )
        self.fix_reference.setEnabled(not bool(reference.expr))
        self.estimate.setEnabled(not bool(reference.expr))
        if reference.expr:
            self.estimate.setChecked(False)
        for i in range(self.targets.count()):
            item = self.targets.item(i)
            required = item.data(Qt.ItemDataRole.UserRole) == reference.spectrum_id
            if required:
                item.setCheckState(Qt.CheckState.Checked)
            item.setFlags(
                item.flags() & ~Qt.ItemFlag.ItemIsEnabled
                if required
                else item.flags() | Qt.ItemFlag.ItemIsEnabled
            )
        self._update_preview()

    def _estimate_changed(self, checked: bool) -> None:
        self.fit_group.setEnabled(checked)
        self._update_preview()

    def _update_preview(self, *_args: object) -> None:
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        try:
            peak_id = self.reference.currentData()
            if not peak_id or not self.target.text().strip():
                raise ValueError("Choose a reference peak and enter a target energy.")
            preview_fn = (
                self._controller.estimate_charge_correction
                if self.estimate.isChecked()
                else self._controller.preview_charge_correction
            )
            preview = preview_fn(
                peak_id,
                float(self.target.text()),
                self._selected_ids(),
                confirm_unknown_scale=self.confirm_unknown.isChecked(),
                fix_reference=self.fix_reference.isChecked() and self.fix_reference.isEnabled(),
            )
        except (ValueError, KeyError, RuntimeError) as exc:
            self.preview_label.setText(str(exc))
            ok.setEnabled(False)
            return
        names = {s.id_: s.name for s in self._spectra}
        lines = [
            f"Reference position: {preview.current_position:.4f} eV; "
            f"additional shift: {preview.delta:+.4f} eV"
        ]
        lines.extend(
            f"{names.get(sid, sid)}: {old:+.4f} → {new:+.4f} eV"
            for sid, old, new in preview.corrections
        )
        self.preview_label.setText("\n".join(lines))
        ok.setEnabled(True)

    def _apply(self) -> None:
        try:
            kwargs = dict(
                confirm_unknown_scale=self.confirm_unknown.isChecked(),
                fix_reference=self.fix_reference.isChecked() and self.fix_reference.isEnabled(),
            )
            if self.estimate.isChecked():
                self._controller.apply_estimated_charge_correction(
                    self.reference.currentData(),
                    float(self.target.text()),
                    self._selected_ids(),
                    fit_group=self.fit_group.isChecked(),
                    **kwargs,
                )
            else:
                self._controller.apply_charge_correction(
                    self.reference.currentData(),
                    float(self.target.text()),
                    self._selected_ids(),
                    **kwargs,
                )
        except (ValueError, KeyError, RuntimeError) as exc:
            QMessageBox.warning(self, "Charge correction", str(exc))
            self._update_preview()
            return
        self.accept()
