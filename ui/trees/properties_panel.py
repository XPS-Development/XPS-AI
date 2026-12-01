"""Properties panel with optimize action above the properties tree."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..assets import icon_path
from ..dialogs.charge_correction_dialog import ChargeCorrectionDialog
from ..dialogs.copy_decomposition_dialog import CopyDecompositionDialog
from ..dialogs.optimize_confirm import confirm_and_optimize
from .properties import PropertiesView

if TYPE_CHECKING:
    from ..controller import ControllerWrapper


class PropertiesPanel(QWidget):
    """
    Composite widget: optimize button row + :class:`PropertiesView`.

        Top bar: Optimize regions and Copy decomposition for the selected
        spectrum. Per-region optimize lives on each region row in the tree.
    """

    def __init__(self, controller: ControllerWrapper, parent: QWidget | None = None) -> None:
        """
        Initialize the properties panel.

        Parameters
        ----------
        controller : ControllerWrapper
            Application controller.
        parent : QWidget or None, optional
            Parent widget.
        """
        super().__init__(parent)
        self.setObjectName("PropertiesPanel")
        self._controller = controller

        self._optimize_regions_btn = QPushButton("Optimize regions", self)
        self._optimize_regions_btn.setIcon(QIcon(str(icon_path("optimize.svg"))))
        self._copy_decomposition_btn = QPushButton("Copy decomposition…", self)
        self._view = PropertiesView(controller, self)
        self._charge_summary = QLabel(self)
        self._charge_summary.setStyleSheet("color: gray")
        self._charge_reference = QLabel(
            '<a href="open" style="color: gray">Open charge correction</a>'
            ' &nbsp; <a href="reference" style="color: gray">Reference peak</a>',
            self,
        )
        self._charge_reference.setTextFormat(Qt.TextFormat.RichText)
        self._charge_reference.setTextInteractionFlags(
            Qt.TextInteractionFlag.LinksAccessibleByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByKeyboard
        )
        self._charge_reference.linkActivated.connect(self._open_charge_reference)

        charge_row = QHBoxLayout()
        charge_row.addWidget(self._charge_summary)
        charge_row.addStretch(1)
        charge_row.addWidget(self._charge_reference)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(4)
        btn_row.addWidget(self._optimize_regions_btn)
        btn_row.addWidget(self._copy_decomposition_btn)
        btn_row.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 0)
        layout.setSpacing(4)
        layout.addLayout(btn_row)
        layout.addWidget(self._view)
        layout.addLayout(charge_row)

        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._optimize_regions_btn.clicked.connect(self._on_optimize_regions)
        self._copy_decomposition_btn.clicked.connect(self._on_copy_decomposition)
        self._update_button_state(self._controller.selected_spectrum_id)

    @property
    def view(self) -> PropertiesView:
        """Return the underlying properties tree view."""
        return self._view

    def refresh(self) -> None:
        """Rebuild the properties tree from the controller."""
        self._view.refresh()
        self._update_button_state(self._controller.selected_spectrum_id)

    def on_controller_selection_changed(
        self,
        spectrum_id: str | None,
        region_id: str | None,
        component_id: str | None,
    ) -> None:
        """
        Forward selection changes to the properties view and refresh buttons.

        Parameters
        ----------
        spectrum_id, region_id, component_id : str or None
            Current controller selection.
        """
        self._view.on_controller_selection_changed(spectrum_id, region_id, component_id)
        self._update_button_state(spectrum_id)

    def _update_button_state(self, spectrum_id: object) -> None:
        """Enable Optimize / Copy when a spectrum with regions is selected."""
        has_spectrum = isinstance(spectrum_id, str) and bool(spectrum_id)
        has_regions = False
        if has_spectrum:
            has_regions = bool(self._controller.query.get_regions_ids(spectrum_id))
        self._optimize_regions_btn.setVisible(has_spectrum)
        self._optimize_regions_btn.setEnabled(has_spectrum and has_regions)
        self._copy_decomposition_btn.setVisible(has_spectrum)
        self._copy_decomposition_btn.setEnabled(has_spectrum and has_regions)
        self._update_charge_summary(spectrum_id)

    def _update_charge_summary(self, spectrum_id: object) -> None:
        spectra, references = self._controller.charge_correction_options()
        correction = next((s for s in spectra if s.id_ == spectrum_id), None)
        self._charge_summary.setVisible(correction is not None and correction.correction != 0)
        if correction is None or correction.correction == 0:
            self._charge_reference.hide()
            return
        self._charge_summary.setText(f"Charge correction: {correction.correction:+.2f} eV")
        self._charge_reference.setVisible(
            any(ref.peak_id == correction.reference_peak_id for ref in references)
        )

    def _open_charge_reference(self, link: str) -> None:
        spectra, references = self._controller.charge_correction_options()
        sid = self._controller.selected_spectrum_id
        correction = next((s for s in spectra if s.id_ == sid), None)
        if correction is None:
            return
        for ref in references:
            if ref.peak_id == correction.reference_peak_id:
                if link == "open":
                    dialog = ChargeCorrectionDialog(
                        self._controller,
                        ref.peak_id,
                        self.window(),
                        corrected_spectrum_id=correction.id_,
                    )
                    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                    dialog.show()
                else:
                    self._controller.set_selection(ref.spectrum_id, ref.region_id, ref.peak_id)
                return

    def _on_optimize_regions(self) -> None:
        """Optimize all regions of the selected spectrum."""
        spectrum_id = self._controller.selected_spectrum_id
        if spectrum_id is None:
            return
        confirm_and_optimize(
            self,
            self._controller,
            spectrum_ids=[spectrum_id],
        )

    def _on_copy_decomposition(self) -> None:
        """Open a non-modal copy-decomposition window for the selected spectrum."""
        spectrum_id = self._controller.selected_spectrum_id
        if spectrum_id is None:
            return
        dialog = CopyDecompositionDialog(
            self._controller,
            spectrum_id,
            parent=self.window(),
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
