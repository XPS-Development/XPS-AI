"""Charge correction using a reference peak selected in the properties tree."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QDoubleValidator, QIcon, QMouseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ui.assets import icon_path
from ui.controller import ControllerWrapper
from ui.trees.grouping import (
    ID_DISPLAY_CHARS,
    iter_spectrum_groups,
    peak_label,
)
from ui.trees.name_id_delegate import ObjectIdPrefixRole, ObjectIdRole
from ui.trees.tree_search import make_search_text, matches_search
from ui.trees.tree_style import configure_picker_tree


class ChargeTargetTree(QTreeWidget):
    """Toggle target rows and paint the same check state across a drag."""

    _drag_state: Qt.CheckState | None = None
    _last_item: QTreeWidgetItem | None = None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Toggle a spectrum with a click anywhere on its row."""
        item = self.itemAt(event.position().toPoint())
        if (
            event.button() == Qt.MouseButton.LeftButton
            and item is not None
            and item.flags() & Qt.ItemFlag.ItemIsUserCheckable
            and item.data(0, Qt.ItemDataRole.CheckStateRole) is not None
        ):
            self._drag_state = (
                Qt.CheckState.Unchecked
                if item.checkState(0) == Qt.CheckState.Checked
                else Qt.CheckState.Checked
            )
            self._last_item = item
            self.setCurrentItem(item)
            item.setCheckState(0, self._drag_state)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Apply the drag state to visible spectra between pointer positions."""
        state = self._drag_state
        previous = self._last_item
        if state is None or previous is None or not event.buttons() & Qt.MouseButton.LeftButton:
            super().mouseMoveEvent(event)
            return
        item = self.itemAt(event.position().toPoint())
        if item is not None and item is not previous:
            step = (
                self.itemBelow
                if self.visualItemRect(item).top() > self.visualItemRect(previous).top()
                else self.itemAbove
            )
            current = step(previous)
            while current is not None:
                if (
                    current.flags() & Qt.ItemFlag.ItemIsUserCheckable
                    and current.data(0, Qt.ItemDataRole.CheckStateRole) is not None
                ):
                    current.setCheckState(0, state)
                if current is item:
                    break
                current = step(current)
            self._last_item = item
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Finish the drag without toggling the pressed row a second time."""
        if event.button() == Qt.MouseButton.LeftButton and self._drag_state is not None:
            self._drag_state = None
            self._last_item = None
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ChargeCorrectionDialog(QDialog):
    """Preview and apply a correction to explicitly selected spectra."""

    def __init__(
        self,
        controller: ControllerWrapper,
        peak_id: str,
        parent: QWidget | None = None,
        *,
        corrected_spectrum_id: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._peak_id = peak_id
        spectra, references = controller.charge_correction_options()
        reference = next(ref for ref in references if ref.peak_id == peak_id)
        spectrum = next(s for s in spectra if s.id_ == reference.spectrum_id)
        previous = {s.id_: s.target for s in spectra if s.reference_peak_id == peak_id}
        saved_target = previous.get(corrected_spectrum_id or reference.spectrum_id)
        if saved_target is None and len(set(previous.values())) == 1:
            saved_target = next(iter(previous.values()))
        restored_ids = {
            sid
            for sid, target in previous.items()
            if saved_target is not None and target == saved_target
        }
        self.setWindowTitle("Charge correction")
        self.resize(560, 560)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.target = QLineEdit(self)
        self.target.setValidator(QDoubleValidator(self.target))
        self.target.setPlaceholderText("Enter reference energy (eV)")
        if saved_target is not None:
            text = f"{saved_target:.2f}"
            self.target.setText(text if float(text) == saved_target else str(saved_target))
        self.preview_label = QLabel(self)
        self.preview_label.setWordWrap(True)
        peak_index = controller.query.get_peaks_ids(reference.region_id).index(peak_id) + 1
        name = peak_label(controller.query.get_component_dto(peak_id).name, peak_index)
        form.addRow("Reference peak", QLabel(f"{spectrum.name} / {name}", self))
        self.current_position = QLabel(self)
        form.addRow("Current position", self.current_position)
        form.addRow("Target energy (eV)", self.target)
        form.addRow("Calculated shift", self.preview_label)
        layout.addLayout(form)
        layout.addWidget(QLabel("Spectra to correct", self))
        self.search = QLineEdit(self)
        self.search.setObjectName("ExprSearchField")
        self.search.setPlaceholderText("Search file, group, spectrum…")
        self.search.addAction(
            QIcon(str(icon_path("search.svg"))), QLineEdit.ActionPosition.LeadingPosition
        )
        layout.addWidget(self.search)
        self.targets = ChargeTargetTree(self)
        configure_picker_tree(self.targets)
        self._spectrum_items: dict[str, QTreeWidgetItem] = {}
        for file in iter_spectrum_groups(controller.query):
            file_item = QTreeWidgetItem(self.targets, [file.label])
            for group in file.groups:
                group_item = QTreeWidgetItem(file_item, [group.label])
                for entry in group.spectra:
                    sid = entry.spectrum_id
                    label = entry.label
                    required = sid == reference.spectrum_id
                    item = QTreeWidgetItem(
                        group_item, [f"{label} (reference)" if required else label]
                    )
                    item.setData(0, ObjectIdPrefixRole, sid[:ID_DISPLAY_CHARS])
                    item.setData(0, ObjectIdRole, sid)
                    if required:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(
                        0,
                        Qt.CheckState.Checked
                        if required or sid in restored_ids
                        else Qt.CheckState.Unchecked,
                    )
                    self._spectrum_items[sid] = item
        self.targets.expandAll()
        layout.addWidget(self.targets)
        self.fix_reference = QCheckBox("Fix reference position during optimization", self)
        self.fix_reference.setToolTip(
            "Keep the reference peak at the target energy in subsequent fits."
        )
        self.fix_reference.setEnabled(not bool(reference.expr))
        self.fix_reference.setChecked(not bool(reference.expr))
        layout.addWidget(self.fix_reference)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        self.buttons.accepted.connect(self._apply)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.target.textChanged.connect(self._update_preview)
        self.search.textChanged.connect(self._filter_targets)
        self.targets.itemChanged.connect(self._update_preview)
        controller.propertiesNeedsRefresh.connect(self._update_preview)
        self._update_preview()

    def _filter_targets(self, text: str) -> None:
        def update(item: QTreeWidgetItem, ancestor_matches: bool = False) -> bool:
            search_text = make_search_text(item.text(0), item.data(0, ObjectIdRole))
            matches = ancestor_matches or matches_search(text, search_text)
            visible = matches
            for row in range(item.childCount()):
                visible = update(item.child(row), matches) or visible
            item.setHidden(not visible)
            if text.strip() and visible and item.childCount():
                item.setExpanded(True)
            return visible

        root = self.targets.invisibleRootItem()
        for row in range(root.childCount()):
            update(root.child(row))

    def _selected_ids(self) -> list[str]:
        return [
            sid
            for sid, item in self._spectrum_items.items()
            if item.checkState(0) == Qt.CheckState.Checked
        ]

    def _update_preview(self, *_args: object) -> None:
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        try:
            ref = self._controller.query.get_component_dto(self._peak_id)
            name = ref.model.reference_position_parameter
            if name is None:
                raise ValueError("Reference peak position is unavailable")
            parameter = ref.parameters[name]
            self.current_position.setText(f"{parameter.value:.2f} eV")
            self.fix_reference.setEnabled(not bool(parameter.expr))
            if not self.target.text().strip():
                self.preview_label.clear()
                ok.setEnabled(False)
                return
            preview = self._controller.preview_charge_correction(
                self._peak_id, float(self.target.text()), self._selected_ids()
            )
        except (ValueError, KeyError, RuntimeError) as exc:
            self.preview_label.setText(str(exc))
            ok.setEnabled(False)
            return
        self.preview_label.setText(f"{preview.delta:+.2f} eV")
        ok.setEnabled(True)

    def _apply(self) -> None:
        try:
            target = float(self.target.text())
            selected_ids = self._selected_ids()
            preview = self._controller.preview_charge_correction(
                self._peak_id, target, selected_ids
            )
            spectra, _ = self._controller.charge_correction_options()
            different_reference = {
                spectrum.id_: spectrum.name
                for spectrum in spectra
                if spectrum.reference_peak_id not in (None, self._peak_id)
                and spectrum.correction != 0
            }
            affected = [
                f"{different_reference[sid]}: {old:+.2f} → {new:+.2f} eV"
                for sid, old, new in preview.corrections
                if sid in different_reference
            ]
            if affected:
                answer = QMessageBox.question(
                    self,
                    "Apply another charge correction?",
                    "These spectra were corrected using a different reference peak. "
                    "The new shift will be added to their existing correction.\n\n"
                    + "\n".join(affected),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            self._controller.apply_charge_correction(
                self._peak_id,
                target,
                selected_ids,
                fix_reference=self.fix_reference.isEnabled() and self.fix_reference.isChecked(),
            )
        except (ValueError, KeyError, RuntimeError) as exc:
            QMessageBox.warning(self, "Charge correction", str(exc))
            self._update_preview()
            return
        self.accept()
