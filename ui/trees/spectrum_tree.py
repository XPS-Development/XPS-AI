"""Spectrum tree model and widget grouped by file and group metadata."""

from dataclasses import dataclass, field
from typing import Any, Optional

from PySide6.QtCore import (
    QAbstractItemModel,
    QEvent,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    Qt,
)
from PySide6.QtGui import QColor, QHelpEvent, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QInputDialog,
    QMenu,
    QMessageBox,
    QStyleOptionViewItem,
    QToolTip,
    QTreeView,
    QWidget,
)

from .. import theme
from ..controller import ControllerWrapper
from ..dialogs.export_options_dialog import export_peaks, export_spectra
from .grouping import (
    ID_DISPLAY_CHARS,
    STATUS_COLORS,
    collect_spectrum_ids,
    iter_spectrum_groups,
    peak_label,
    structure_status,
)
from .name_id_delegate import (
    ComponentColorRole,
    NameWithIdDelegate,
    ObjectIdPrefixRole,
    ObjectIdRole,
)
from .tree_search import make_search_text
from .tree_style import EditorTreeView, apply_editor_tree_style

_DEFAULT_INDEX = QModelIndex()
_CALIBRATION_GUTTER = 72


class SpectrumTreeDelegate(NameWithIdDelegate):
    """Reserve a narrow lane for the calibration bracket."""

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Keep spectrum labels clear of the active bracket."""
        view = self.parent()
        if isinstance(view, SpectrumTreeWidget) and view._calibration_rows:
            option = QStyleOptionViewItem(option)
            option.rect = option.rect.adjusted(0, 0, -_CALIBRATION_GUTTER, 0)
        super().paint(painter, option, index)


@dataclass
class SpectrumTreeItem:
    r"""
    Node in the spectrum tree hierarchy.

    Each item represents either a file, a group within a file, or a single
    spectrum leaf node. Only spectrum nodes carry a ``spectrum_id``; parent
    nodes are used purely for grouping.

    Parameters
    ----------
    label : str
        Text shown in the tree view (without id suffix).
    kind : str
        Item type identifier (e.g. ``\"file\"``, ``\"group\"``, ``\"spectrum\"``).
    parent : SpectrumTreeItem or None, optional
        Parent item in the hierarchy.
    spectrum_id : str or None, optional
        Identifier of the spectrum associated with this item (for leaf nodes).
    search_text : str, optional
        Lowercase text the search box matches. Spectrum rows include the
        spectrum id and the ids of its regions and components.
    """

    _label: str
    label: str
    kind: str
    parent: Optional["SpectrumTreeItem"] = None
    spectrum_id: str | None = None
    search_text: str = ""
    _row: int = 0
    children: list["SpectrumTreeItem"] = field(default_factory=list)

    def child(self, row: int) -> Optional["SpectrumTreeItem"]:
        """Return child at the given row index."""
        if 0 <= row < len(self.children):
            return self.children[row]
        return None

    def row(self) -> int:
        """Return this item's row among its siblings."""
        return self._row

    def append_child(self, item: "SpectrumTreeItem") -> None:
        """Append ``item`` as a child and set its row index."""
        item._row = len(self.children)
        self.children.append(item)


class SpectrumTreeModel(QAbstractItemModel):
    r"""
    Tree model exposing File → Group → Spectrum hierarchy.

    The model reads all spectra and their metadata from a
    :class:`ControllerWrapper` instance. It groups spectra first by
    ``metadata.file`` and then by ``metadata.group``. Spectra without metadata
    are placed under generic \"No file\" / \"No group\" buckets.
    """

    def __init__(self, controller: ControllerWrapper, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._root_item = SpectrumTreeItem(_label="Root", label="Root", kind="root")
        self.refresh()

    # ------------------------------------------------------------------
    # Required model API
    # ------------------------------------------------------------------

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = _DEFAULT_INDEX) -> int:
        """Return the number of child rows under ``parent``."""
        if not parent.isValid():
            item = self._root_item
        else:
            item = parent.internalPointer()
        if not isinstance(item, SpectrumTreeItem):
            return 0
        return len(item.children)

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = _DEFAULT_INDEX) -> int:
        """Return the number of columns (always 1)."""
        del parent
        return 1

    def index(
        self,
        row: int,
        column: int,
        parent: QModelIndex | QPersistentModelIndex = _DEFAULT_INDEX,
    ) -> QModelIndex:
        """Return the index of the child at ``row`` under ``parent``."""
        if column != 0 or row < 0:
            return QModelIndex()

        if not parent.isValid():
            parent_item = self._root_item
        else:
            parent_item = parent.internalPointer()

        if not isinstance(parent_item, SpectrumTreeItem):
            return QModelIndex()

        child_item = parent_item.child(row)
        if child_item is None:
            return QModelIndex()
        return self.createIndex(row, column, child_item)

    def parent(self, index: QModelIndex | QPersistentModelIndex) -> QModelIndex:  # ty: ignore[invalid-method-override]
        """Return the parent index of ``index``."""
        if not index.isValid():
            return QModelIndex()

        item = index.internalPointer()
        if not isinstance(item, SpectrumTreeItem):
            return QModelIndex()

        parent_item = item.parent
        if parent_item is None or parent_item is self._root_item:
            return QModelIndex()

        return self.createIndex(parent_item.row(), 0, parent_item)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return the label for display and edit roles, plus optional gray id."""
        if not index.isValid():
            return None

        item = index.internalPointer()
        if not isinstance(item, SpectrumTreeItem):
            return None

        if role == ObjectIdRole and item.spectrum_id is not None:
            return item.spectrum_id

        if role == ObjectIdPrefixRole and item.spectrum_id is not None:
            if self._controller.get_app_parameters().show_spectrum_id_in_tree:
                return item.spectrum_id[:ID_DISPLAY_CHARS]
            return None

        if role == ComponentColorRole:
            status = self._structure_status_for_item(item)
            return STATUS_COLORS.get(status)

        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return item.label

        return None

    def _structure_status_for_item(self, item: SpectrumTreeItem) -> str:
        """Return aggregated structural status for spectrum/file/group nodes."""
        return structure_status(
            self._controller.query,
            kind=item.kind,
            object_id=item.spectrum_id,
            child_spectrum_ids=collect_spectrum_ids(
                item,
                children=lambda node: node.children,
                spectrum_id_of=lambda node: node.spectrum_id if node.kind == "spectrum" else None,
            ),
        )

    def flags(self, index: QModelIndex | QPersistentModelIndex) -> Qt.ItemFlag:
        """Return enabled and selectable flags for valid indexes."""
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Rebuild tree from controller data."""
        self.beginResetModel()
        self._root_item.children.clear()

        for file_row in iter_spectrum_groups(self._controller.query):
            file_item = SpectrumTreeItem(
                _label=file_row.raw_key,
                label=file_row.label,
                kind="file",
                parent=self._root_item,
                search_text=make_search_text(file_row.label),
            )
            self._root_item.append_child(file_item)

            for group_row in file_row.groups:
                group_item = SpectrumTreeItem(
                    kind="group",
                    parent=file_item,
                    _label=group_row.raw_key,
                    label=group_row.label,
                    search_text=make_search_text(group_row.label),
                )
                file_item.append_child(group_item)

                for spectrum in group_row.spectra:
                    object_ids = self._controller.query.get_subtree_ids(spectrum.spectrum_id)
                    spectrum_item = SpectrumTreeItem(
                        _label=spectrum.raw_name,
                        label=spectrum.label,
                        kind="spectrum",
                        parent=group_item,
                        spectrum_id=spectrum.spectrum_id,
                        search_text=make_search_text(spectrum.label, *object_ids),
                    )

                    group_item.append_child(spectrum_item)

        self.endResetModel()

    def item_from_index(self, index: QModelIndex) -> SpectrumTreeItem | None:
        """
        Return the :class:`SpectrumTreeItem` associated with an index.

        Parameters
        ----------
        index : QModelIndex
            Model index obtained from a connected view.

        Returns
        -------
        SpectrumTreeItem or None
            Backing item instance, if any.
        """
        if not index.isValid():
            return None
        item = index.internalPointer()
        if isinstance(item, SpectrumTreeItem):
            return item
        return None


class SpectrumTreeWidget(EditorTreeView):
    """
    View for the spectrum tree hierarchy.

    This widget owns a :class:`SpectrumTreeModel` instance and forwards
    selection changes to the provided :class:`ControllerWrapper` so that the
    rest of the UI can react via Qt signals.
    """

    def __init__(self, controller: ControllerWrapper, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._applied_default_expand = False
        self._syncing_selection = False
        self._calibration_rows: dict[int, tuple[bool, bool, bool, bool]] = {}
        self._calibration_tooltip = ""
        self._model = SpectrumTreeModel(controller, self)
        self.setModel(self._model)
        self.setItemDelegate(SpectrumTreeDelegate(self, swatch_size=6))
        self.setHeaderHidden(True)
        self.setSelectionMode(QTreeView.SelectionMode.ExtendedSelection)
        apply_editor_tree_style(self, row_separators=False)

        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu_requested)

        selection_model = self.selectionModel()
        selection_model.selectionChanged.connect(self._on_selection_changed)
        controller.selectionChanged.connect(self._refresh_calibration_bracket)
        self.expanded.connect(self._refresh_calibration_bracket)
        self.collapsed.connect(self._refresh_calibration_bracket)

    @property
    def model(self) -> SpectrumTreeModel:
        """Return the underlying spectrum tree model."""
        return self._model

    def refresh(self) -> None:
        """Refresh tree contents from the controller while preserving expand/collapse state."""
        expanded = self._collect_expanded_stable_keys()
        self._model.refresh()
        if expanded:
            self._restore_expanded_stable_keys(expanded)
            self._applied_default_expand = True
        elif not self._applied_default_expand:
            self.expandAll()
            self._applied_default_expand = True
        self._refresh_calibration_bracket()

    def refresh_structure_status(self) -> None:
        """
        Re-query structural status dots without rebuilding the hierarchy.

        Call after auto-fit / optimize so file/group/spectrum markers update
        immediately even though those commands do not emit hierarchy refresh.
        """
        self._emit_structure_status_changed(QModelIndex())
        self._refresh_calibration_bracket()

    def _refresh_calibration_bracket(self, *_args: object) -> None:
        self._calibration_rows.clear()
        self._calibration_tooltip = ""
        selected = self._controller.selected_spectrum_id
        if selected is not None:
            spectra, references = self._controller.charge_correction_options()
            current = next((s for s in spectra if s.id_ == selected), None)
            peak_id = current.reference_peak_id if current is not None else None
            if peak_id is None:
                source_peaks = {ref.peak_id for ref in references if ref.spectrum_id == selected}
                used = {s.reference_peak_id for s in spectra} & source_peaks
                if len(used) == 1:
                    peak_id = next(iter(used))
            reference = next((ref for ref in references if ref.peak_id == peak_id), None)
            if reference is not None:
                linked = {s.id_ for s in spectra if s.reference_peak_id == peak_id}
                linked.add(reference.spectrum_id)
                rows: list[SpectrumTreeItem] = []

                def collect(parent: QModelIndex) -> None:
                    for row in range(self._model.rowCount(parent)):
                        index = self._model.index(row, 0, parent)
                        item = self._model.item_from_index(index)
                        if item is not None:
                            rows.append(item)
                        if self.isExpanded(index):
                            collect(index)

                collect(QModelIndex())
                endpoints = [i for i, item in enumerate(rows) if item.spectrum_id in linked]
                if len(endpoints) >= 2:
                    first, last = endpoints[0], endpoints[-1]
                    for i in range(first, last + 1):
                        row_item = rows[i]
                        self._calibration_rows[id(row_item)] = (
                            i > first,
                            i < last,
                            row_item.spectrum_id in linked,
                            row_item.spectrum_id == reference.spectrum_id,
                        )
                    query = self._controller.query
                    peak = query.get_component_dto(reference.peak_id)
                    number = query.get_peaks_ids(reference.region_id).index(reference.peak_id) + 1
                    source = next(s.name for s in spectra if s.id_ == reference.spectrum_id)
                    self._calibration_tooltip = (
                        f"Shared reference: {source} / {peak_label(peak.name, number)}"
                    )
        self.viewport().update()

    def drawRow(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Draw a continuous bracket, with branches only on related spectra."""
        super().drawRow(painter, option, index)
        state = self._calibration_rows.get(id(index.internalPointer()))
        if state is None:
            return
        above, below, linked, reference = state
        x = self.viewport().width() - 10
        y = option.rect.center().y()
        painter.save()
        painter.setPen(QColor(theme.TEXT_MUTED))
        painter.drawLine(
            x, option.rect.top() if above else y, x, option.rect.bottom() + 1 if below else y
        )
        if linked:
            painter.drawLine(x - 9, y, x, y)
        if reference:
            rect = option.rect
            painter.drawText(
                x - 62,
                rect.y(),
                49,
                rect.height(),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                "Ref.",
            )
        painter.restore()

    def viewportEvent(self, event: QEvent) -> bool:
        """Describe the shared reference on linked spectrum rows."""
        if isinstance(event, QHelpEvent):
            index = self.indexAt(event.pos())
            state = self._calibration_rows.get(id(index.internalPointer()))
            if state is not None and state[2]:
                QToolTip.showText(event.globalPos(), self._calibration_tooltip, self)
                return True
        return super().viewportEvent(event)

    def _emit_structure_status_changed(self, parent: QModelIndex) -> None:
        """Emit dataChanged for ComponentColorRole under ``parent``."""
        for row in range(self._model.rowCount(parent)):
            idx = self._model.index(row, 0, parent)
            self._model.dataChanged.emit(idx, idx, [ComponentColorRole])
            self._emit_structure_status_changed(idx)

    @staticmethod
    def _stable_key_for_item(item: SpectrumTreeItem) -> tuple[Any, ...]:
        """Return a key stable across model rebuilds for the given tree item."""
        if item.kind == "file":
            return ("file", item._label)
        if item.kind == "group":
            parent = item.parent
            file_l = parent._label if parent is not None and parent.kind == "file" else None
            return ("group", file_l, item._label)
        if item.kind == "spectrum":
            g_parent = item.parent
            file_l = None
            group_l = None
            if g_parent is not None and g_parent.kind == "group":
                group_l = g_parent._label
                f_parent = g_parent.parent
                if f_parent is not None and f_parent.kind == "file":
                    file_l = f_parent._label
            return ("spectrum", file_l, group_l, item.spectrum_id)
        return ("other", item.kind, item._label)

    def _collect_expanded_stable_keys(self) -> set[tuple[Any, ...]]:
        """Return stable keys for all expanded nodes in the tree."""
        keys: set[tuple[Any, ...]] = set()

        def walk(parent: QModelIndex) -> None:
            for row in range(self._model.rowCount(parent)):
                idx = self._model.index(row, 0, parent)
                if self.isExpanded(idx):
                    item = self._model.item_from_index(idx)
                    if item is not None:
                        keys.add(self._stable_key_for_item(item))
                walk(idx)

        walk(QModelIndex())
        return keys

    def _restore_expanded_stable_keys(self, keys: set[tuple[Any, ...]]) -> None:
        """Expand nodes whose stable keys match a previously expanded set."""

        def walk(parent: QModelIndex) -> None:
            for row in range(self._model.rowCount(parent)):
                idx = self._model.index(row, 0, parent)
                item = self._model.item_from_index(idx)
                if item is not None and self._stable_key_for_item(item) in keys:
                    self.setExpanded(idx, True)
                walk(idx)

        walk(QModelIndex())

    # ------------------------------------------------------------------
    # Selection helpers
    # ------------------------------------------------------------------

    def _collect_spectra_in_subtree(
        self, item: SpectrumTreeItem, acc: list[str], seen: set[str]
    ) -> None:
        """
        Collect spectrum identifiers from the subtree rooted at ``item``.

        The traversal follows the tree order so that the first collected
        spectrum can be used as a stable primary selection.

        Parameters
        ----------
        item : SpectrumTreeItem
            Tree item whose subtree should be traversed.
        acc : list[str]
            List used to accumulate spectrum identifiers in order.
        seen : set[str]
            Set of already collected identifiers used to preserve uniqueness.
        """
        if (
            item.kind == "spectrum"
            and item.spectrum_id is not None
            and item.spectrum_id not in seen
        ):
            seen.add(item.spectrum_id)
            acc.append(item.spectrum_id)
        for child in item.children:
            self._collect_spectra_in_subtree(child, acc, seen)

    def get_selected_items(self) -> list[SpectrumTreeItem]:
        """
        Return unique tree items corresponding to the current selection.

        Returns
        -------
        list[SpectrumTreeItem]
            Unique items backing the currently selected indexes.
        """
        items: list[SpectrumTreeItem] = []
        for index in self.selectionModel().selectedIndexes():
            item = self._model.item_from_index(index)
            if item is not None and item not in items:
                items.append(item)
        return items

    def get_selected_spectrum_ids(self) -> list[str]:
        """
        Return spectrum identifiers represented by the current selection.

        File and group items are expanded to all spectra contained within
        their subtree. Spectrum items contribute their own ``spectrum_id``.

        Returns
        -------
        list[str]
            Unique spectrum identifiers covered by the selection, in a stable
            tree order suitable for determining a primary spectrum.
        """
        selected_items = self.get_selected_items()
        spectrum_ids: list[str] = []
        seen: set[str] = set()
        for item in selected_items:
            self._collect_spectra_in_subtree(item, spectrum_ids, seen)
        return spectrum_ids

    def get_primary_spectrum_id(self) -> str | None:
        """
        Return the primary spectrum identifier for the current selection.

        The primary spectrum is defined as the first spectrum identifier in the
        ordered list returned by :meth:`get_selected_spectrum_ids`.

        Returns
        -------
        str or None
            Primary spectrum identifier or None if no spectra are selected.
        """
        spectrum_ids = self.get_selected_spectrum_ids()
        if not spectrum_ids:
            return None
        return spectrum_ids[0]

    def spectrum_index(self, spectrum_id: str) -> QModelIndex:
        """Find the tree row for a spectrum, including under collapsed groups."""

        def find(parent: QModelIndex) -> QModelIndex:
            for row in range(self._model.rowCount(parent)):
                index = self._model.index(row, 0, parent)
                item = self._model.item_from_index(index)
                if item is not None and item.spectrum_id == spectrum_id:
                    return index
                child = find(index)
                if child.isValid():
                    return child
            return QModelIndex()

        return find(QModelIndex())

    def select_spectrum_index(self, index: QModelIndex) -> None:
        """Reveal and select a spectrum without overwriting its component selection."""
        parent = index.parent()
        while parent.isValid():
            self.expand(parent)
            parent = parent.parent()
        self._syncing_selection = True
        try:
            self.setCurrentIndex(index)
            self.scrollTo(index)
        finally:
            self._syncing_selection = False

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_selection_changed(self, _selected: Any, _deselected: Any) -> None:
        """
        Forward spectrum selection to the controller wrapper.

        Parameters
        ----------
        selected : QItemSelection
            Newly selected indexes.
        _deselected : QItemSelection
            No longer selected indexes (unused).
        """
        del _selected, _deselected
        if self._syncing_selection:
            return

        # Preserve single-spectrum semantics for the rest of the UI by
        # forwarding only the primary spectrum from the current (possibly
        # multi-)selection.
        primary_spectrum_id = self.get_primary_spectrum_id()
        self._controller.set_selection(primary_spectrum_id, None)

    def _on_context_menu_requested(self, pos: QPoint) -> None:
        """
        Show context menu for rename/delete/copy operations.

        Parameters
        ----------
        pos : QPoint
            Position in viewport coordinates where the menu was requested.
        """
        index = self.indexAt(pos)
        if not index.isValid():
            return

        item = self._model.item_from_index(index)
        if item is None:
            return

        menu = QMenu(self)

        if item.kind == "spectrum":
            rename_action = menu.addAction("Rename spectrum")
            rename_action.triggered.connect(lambda: self._handle_rename(item))
            delete_action = menu.addAction("Delete spectrum")
            delete_action.triggered.connect(lambda: self._handle_delete(item))
            if item.spectrum_id is not None:
                spectrum_id = item.spectrum_id
                reset_action = menu.addAction("Reset charge correction for selected spectra")
                reset_action.triggered.connect(lambda: self._reset_charge_correction(spectrum_id))
                copy_id_action = menu.addAction("Copy spectrum ID")
                copy_id_action.triggered.connect(lambda: self._handle_copy_id(item))
                export_menu = menu.addMenu("Export...")
                export_spectrum_action = export_menu.addAction("Export spectrum")
                export_spectrum_action.triggered.connect(lambda: self._handle_export_spectrum(item))
                export_peaks_action = export_menu.addAction("Export peaks")
                export_peaks_action.triggered.connect(lambda: self._handle_export_peaks(item))
                export_all_spectra_action = export_menu.addAction("Export all selected spectra")
                export_all_spectra_action.triggered.connect(
                    self._handle_export_all_selected_spectra
                )
                export_all_peaks_action = export_menu.addAction(
                    "Export peaks from all selected spectra"
                )
                export_all_peaks_action.triggered.connect(
                    self._handle_export_peaks_all_selected_spectra
                )
        elif item.kind == "group":
            rename_action = menu.addAction("Rename group")
            rename_action.triggered.connect(lambda: self._handle_rename(item))
            delete_action = menu.addAction("Delete group")
            delete_action.triggered.connect(lambda: self._handle_delete(item))
            export_menu = menu.addMenu("Export...")
            export_all_spectra_action = export_menu.addAction("Export all selected spectra")
            export_all_spectra_action.triggered.connect(self._handle_export_all_selected_spectra)
            export_all_peaks_action = export_menu.addAction(
                "Export peaks from all selected spectra"
            )
            export_all_peaks_action.triggered.connect(
                self._handle_export_peaks_all_selected_spectra
            )
        elif item.kind == "file":
            rename_action = menu.addAction("Rename file")
            rename_action.triggered.connect(lambda: self._handle_rename(item))
            delete_action = menu.addAction("Delete file")
            delete_action.triggered.connect(lambda: self._handle_delete(item))
            export_menu = menu.addMenu("Export...")
            export_all_spectra_action = export_menu.addAction("Export all selected spectra")
            export_all_spectra_action.triggered.connect(self._handle_export_all_selected_spectra)
            export_all_peaks_action = export_menu.addAction(
                "Export peaks from all selected spectra"
            )
            export_all_peaks_action.triggered.connect(
                self._handle_export_peaks_all_selected_spectra
            )
        if menu.isEmpty():
            return

        menu.popup(self.viewport().mapToGlobal(pos))

    def _reset_charge_correction(self, spectrum_id: str) -> None:
        ids = self.get_selected_spectrum_ids()
        if spectrum_id not in ids:
            ids = [spectrum_id]
        try:
            self._controller.reset_charge_correction(ids)
        except (ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Charge correction", str(exc))

    def _handle_rename(self, item: SpectrumTreeItem) -> None:
        """
        Handle rename action for spectrum, group, or file items.

        Parameters
        ----------
        item : SpectrumTreeItem
            Tree item to rename.
        """
        new_label, ok = QInputDialog.getText(self, "Rename", "New name:", text=item._label)
        if not ok:
            return
        new_label = new_label.strip()
        if not new_label or new_label == item._label:
            return

        if item.kind == "spectrum" and item.spectrum_id is not None:
            self._controller.rename_spectrum(item.spectrum_id, new_label)
        elif item.kind == "group":
            parent = item.parent
            if parent is None or parent.kind != "file":
                return
            file_label = parent._label
            self._controller.rename_group(file_label, item._label, new_label)
        elif item.kind == "file":
            self._controller.rename_file(item._label, new_label)

        self.refresh()

    def _handle_delete(self, item: SpectrumTreeItem) -> None:
        """
        Handle delete action for spectrum, group, or file items.

        Parameters
        ----------
        item : SpectrumTreeItem
            Tree item to delete.
        """
        if item.kind == "spectrum" and item.spectrum_id is not None:
            self._controller.full_remove_object(item.spectrum_id)
        elif item.kind == "group":
            parent = item.parent
            if parent is None or parent.kind != "file":
                return
            file_label = parent._label
            self._controller.remove_group(file_label, item._label)
        elif item.kind == "file":
            self._controller.remove_file(item._label)

        self.refresh()

    def _handle_copy_id(self, item: SpectrumTreeItem) -> None:
        """
        Copy the spectrum identifier of a spectrum item to the clipboard.

        Parameters
        ----------
        item : SpectrumTreeItem
            Spectrum item whose ID should be copied.
        """
        if item.spectrum_id is None:
            return
        QApplication.clipboard().setText(item.spectrum_id)

    def _handle_export_spectrum(self, item: SpectrumTreeItem) -> None:
        """
        Export a spectrum item into a CSV-like file.

        Parameters
        ----------
        item : SpectrumTreeItem
            Spectrum item to export.
        """
        if item.spectrum_id is None:
            return
        export_spectra(self._controller, [item.spectrum_id], parent=self)

    def _handle_export_peaks(self, item: SpectrumTreeItem) -> None:
        """Export peak parameters of spectrum item."""
        if item.spectrum_id is None:
            return
        export_peaks(self._controller, [item.spectrum_id], parent=self)

    def _handle_export_all_selected_spectra(self) -> None:
        spectrum_ids = self.get_selected_spectrum_ids()
        if not spectrum_ids:
            return
        export_spectra(self._controller, spectrum_ids, parent=self)

    def _handle_export_peaks_all_selected_spectra(self) -> None:
        spectrum_ids = self.get_selected_spectrum_ids()
        if not spectrum_ids:
            return
        export_peaks(self._controller, spectrum_ids, parent=self)
