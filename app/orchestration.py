"""
Thin orchestration layer for spectra analysis.

Aggregates app services and the command/change pipeline into a single entry point
for running services, applying changes (create/update/metadata/remove), and undo/redo.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal

from numpy.typing import NDArray

from core.collection import CoreCollection
from core.fitting.fit_scope import format_expression_problems
from core.fitting.optimization import build_contexts, optimize
from core.metadata import Metadata
from core.post_processing import LinkConstraints, MatchingResult, MatchingSettings
from core.services import CoreContext

from .command.changes import (
    BaseChange,
    CompositeChange,
    CreateRegion,
    CreateSpectrum,
    FullRemoveObject,
    ParameterField,
    RemoveMetadata,
    RemoveObject,
    SetMetadata,
    UpdateMultipleParameterValues,
    UpdateParameter,
    UpdateRegionSlice,
)
from .command.commands import Command, UpdateParameterCommand, UpdateRegionSliceCommand
from .command.core import CommandExecutor, UndoRedoStack, create_default_registry
from .command.refresh import UiRefresh
from .csv_export import CSVExportService
from .error_dump import apply_safe_execution_to_class
from .import_service import import_spectra as import_spectra_changes
from .nn_service import NNService
from .optimization import OptimizationService
from .parameters import AppParameters
from .paths import resolve_resource_path
from .post_processing import PostProcessingInput
from .query_service import QueryService
from .serialization import SerializationService
from .usecases import (
    AnalysisUseCases,
    CopyDecompositionUseCases,
    DocumentUseCases,
    EditingUseCases,
    ExportUseCases,
    HierarchyUseCases,
    PostProcessingUseCases,
)
from .usecases.analysis import FitScopePreview
from .usecases.analytical_tables import AnalyticalTableUseCases
from .usecases.charge_correction import (
    ChargeCorrectionPreview,
    ChargeCorrectionUseCases,
    ChargeReferenceOption,
    ChargeSpectrumOption,
)


class AppOrchestrator:
    """
    Single entry point for app services and command execution.

    Holds core context, undo/redo stack, command executor, QueryService,
    NN service, and optimization service. All mutating operations go through
    the command executor for undo/redo support.
    """

    def __init__(
        self,
        collection: CoreCollection,
        params: AppParameters,
    ) -> None:
        """
        Initialize the orchestrator with a core collection and parameters.

        Parameters
        ----------
        collection : CoreCollection
            The core spectrum collection (mutable state).
        params : AppParameters
            Parameters governing import, NN, optimization, and serialization behavior.
        """
        self._core_collection = collection
        self._params = params
        self.__ctx = CoreContext.from_collection(collection)
        self._query = QueryService(self.__ctx)

        self.__stack = UndoRedoStack()
        self._executor = CommandExecutor(self.__ctx, self.__stack, create_default_registry())

        self._nn = NNService(
            model_path=resolve_resource_path(params.nn_model_path),
            pred_threshold=params.nn_pred_threshold,
            smooth=params.nn_smooth,
            interp_num=params.nn_interp_num,
            peak_model_name=params.default_peak_model,
            background_model_name=params.default_background_model,
        )
        self._optimization = OptimizationService()
        self._serialization = SerializationService()
        self._csv_export = CSVExportService()
        self._editing = EditingUseCases(self._query, params)
        self._copy = CopyDecompositionUseCases(self._query)
        self._analysis = AnalysisUseCases(self._query, self._nn, self._optimization, params)
        self._charge_correction = ChargeCorrectionUseCases(self.__ctx)
        self._hierarchy = HierarchyUseCases(self._query)
        self._post_processing = PostProcessingUseCases(self._query)
        self._tables = AnalyticalTableUseCases(self._query)
        self._export = ExportUseCases(self._query, self._csv_export)
        self._document = DocumentUseCases(
            self._core_collection,
            self.__ctx.metadata,
            self._serialization,
            self._params,
            self._executor,
        )
        self._pending_ui_refresh = UiRefresh(0)

    @property
    def core_collection(self) -> CoreCollection:
        """The core spectrum collection (mutable state)."""
        return self._core_collection

    @property
    def ctx(self) -> CoreContext:
        """
        Core services context (internal; for tests and low-level access only).

        Prefer using :attr:`query` for read operations in application code.
        """
        return self.__ctx

    @property
    def query(self) -> QueryService:
        """
        Read-only query service exposing collection, metadata and DTO queries.

        Returns
        -------
        QueryService
            Query façade bound to the current core context.
        """
        return self._query

    @property
    def params(self) -> AppParameters:
        """
        Application parameters governing import, NN, optimization, and serialization.

        Returns
        -------
        AppParameters
            Mutable parameter set used by the orchestrator and its services.
        """
        return self._params

    def reconfigure_services_from_params(self) -> None:
        """
        Reconfigure internal services to reflect the current AppParameters values.

        Currently this refreshes the NN service with updated NN-related
        parameters; other services read parameters lazily when invoked.
        """
        self._nn = NNService(
            model_path=resolve_resource_path(self._params.nn_model_path),
            pred_threshold=self._params.nn_pred_threshold,
            smooth=self._params.nn_smooth,
            interp_num=self._params.nn_interp_num,
            peak_model_name=self._params.default_peak_model,
            background_model_name=self._params.default_background_model,
        )
        self._analysis.set_nn(self._nn)

    def apply_params(self, params: AppParameters) -> None:
        """
        Replace application parameters and reconfigure dependent services.

        Parameters
        ----------
        params : AppParameters
            New parameter set to install.
        """
        self._params = params
        self.reconfigure_services_from_params()
        self._editing = EditingUseCases(self._query, self._params)
        self._analysis = AnalysisUseCases(self._query, self._nn, self._optimization, self._params)
        self._document = DocumentUseCases(
            self._core_collection,
            self.__ctx.metadata,
            self._serialization,
            self._params,
            self._executor,
        )

    @property
    def can_undo(self) -> bool:
        """True if there is at least one command to undo."""
        return self.__stack.can_undo

    @property
    def can_redo(self) -> bool:
        """True if there is at least one command to redo."""
        return self.__stack.can_redo

    @property
    def is_dirty(self) -> bool:
        """True if there are unsaved changes."""
        return self.__stack.is_dirty

    def execute(self, change: BaseChange) -> None:
        """
        Execute a change (build command, apply, push to undo stack).

        Accumulates :class:`~app.command.refresh.UiRefresh` flags from the
        executed command for later consumption by the UI layer.

        Parameters
        ----------
        change : BaseChange
            Any change (single or CompositeChange).
        """
        cmd = self._executor.execute(change)
        self._pending_ui_refresh |= cmd.combined_ui_refresh()

    def preview_charge_correction(
        self,
        peak_id: str,
        target: float,
        spectrum_ids: Sequence[str],
        *,
        confirm_unknown_scale: bool = False,
        fix_reference: bool = True,
    ) -> ChargeCorrectionPreview:
        """Calculate and validate the requested correction without changing the document."""
        return self._charge_correction.preview(
            peak_id,
            target,
            spectrum_ids,
            confirm_unknown_scale=confirm_unknown_scale,
            fix_reference=fix_reference,
        )

    def charge_correction_options(
        self,
    ) -> tuple[tuple[ChargeSpectrumOption, ...], tuple[ChargeReferenceOption, ...]]:
        """Return spectra and reference peaks available to the correction dialog."""
        return self._charge_correction.options()

    def apply_charge_correction(
        self,
        peak_id: str,
        target: float,
        spectrum_ids: Sequence[str],
        *,
        confirm_unknown_scale: bool = False,
        fix_reference: bool = True,
    ) -> None:
        """Revalidate and apply a correction as one undoable command."""
        preview = self.preview_charge_correction(
            peak_id,
            target,
            spectrum_ids,
            confirm_unknown_scale=confirm_unknown_scale,
            fix_reference=fix_reference,
        )
        self.execute(preview.change)

    def reset_charge_correction(self, spectrum_ids: Sequence[str]) -> None:
        """Undo accumulated corrections on the selected spectra."""
        self.execute(self._charge_correction.reset(spectrum_ids))

    def estimate_charge_correction(
        self,
        peak_id: str,
        target: float,
        spectrum_ids: Sequence[str],
        *,
        confirm_unknown_scale: bool = False,
        fix_reference: bool = True,
    ) -> ChargeCorrectionPreview:
        """Fit the reference region with a temporarily free position, without writing state."""
        initial_stamp = self._charge_correction.document_stamp()
        _, references = self._charge_correction.options()
        reference = next((ref for ref in references if ref.peak_id == peak_id), None)
        if reference is None:
            raise ValueError("Reference peak is unavailable")
        if reference.expr:
            raise ValueError(
                "A position controlled by an expression cannot be freed for estimation"
            )
        scope = self._analysis.preview_fit_scope(region_ids=[reference.region_id])
        if scope.expression_problems:
            raise ValueError(format_expression_problems(scope.expression_problems))
        region_reprs = []
        for region_id in scope.expanded_region_ids:
            region, components = self._query.get_region_dto_repr(region_id, normalized=False)
            temporary = []
            for component in components:
                if component.id_ == peak_id:
                    name = component.model.reference_position_parameter
                    assert name is not None
                    params = dict(component.parameters)
                    params[name] = replace(params[name], vary=True)
                    component = replace(component, parameters=params)
                temporary.append(component)
            region_reprs.append((region, tuple(temporary)))
        results = optimize(
            build_contexts(region_reprs), require_success=True, **self._params.optimization_kwargs
        )
        if self._charge_correction.document_stamp() != initial_stamp:
            raise ValueError("The document changed during reference estimation; preview again")
        estimated = {
            (result.component_id, name): value
            for result in results
            for name, value in result.parameters.items()
        }
        if (
            peak_id,
            self._query.get_component_dto(peak_id).model.reference_position_parameter,
        ) not in estimated:
            raise ValueError("Reference estimation did not produce a position")
        return self._charge_correction.preview(
            peak_id,
            target,
            spectrum_ids,
            confirm_unknown_scale=confirm_unknown_scale,
            fix_reference=fix_reference,
            estimated_values=estimated,
        )

    def apply_estimated_charge_correction(
        self,
        peak_id: str,
        target: float,
        spectrum_ids: Sequence[str],
        *,
        confirm_unknown_scale: bool = False,
        fix_reference: bool = True,
        fit_group: bool = False,
    ) -> None:
        """Estimate and apply the correction, optionally followed by a group fit."""
        preview = self.estimate_charge_correction(
            peak_id,
            target,
            spectrum_ids,
            confirm_unknown_scale=confirm_unknown_scale,
            fix_reference=fix_reference,
        )
        self.execute(preview.change)
        if fit_group:
            self.optimize_regions(spectrum_ids=spectrum_ids)

    def apply_charge_correction_preview(
        self,
        preview: ChargeCorrectionPreview,
        *,
        fit_group: bool = False,
    ) -> None:
        """Apply exactly the previewed state if its document inputs are still current."""
        if preview.document_stamp != self._charge_correction.document_stamp():
            raise ValueError("The document changed after the preview; preview again")
        self.execute(preview.change)
        if fit_group:
            try:
                self.optimize_regions(
                    spectrum_ids=[state.spectrum_id for state in preview.change.spectra]
                )
            except Exception as exc:
                raise RuntimeError(f"Correction applied, but group fit failed: {exc}") from exc

    def execute_optional(self, change: BaseChange | None) -> None:
        """Execute ``change`` when it is not ``None``; otherwise no-op."""
        if change is not None:
            self.execute(change)

    def consume_pending_ui_refresh(self) -> UiRefresh:
        """
        Return and clear UI refresh flags accumulated since the last consume.

        Returns
        -------
        UiRefresh
            Combined flags from executed commands (and document ops that set
            pending explicitly).
        """
        flags = self._pending_ui_refresh
        self._pending_ui_refresh = UiRefresh(0)
        return flags

    def undo(self) -> None:
        """Undo the last executed command."""
        self._executor.undo()

    def redo(self) -> None:
        """Redo the last undone command."""
        self._executor.redo()

    def peek_undo_command(self) -> Command | None:
        """
        Return the command that would be undone next, without modifying stacks.

        Returns
        -------
        Command or None
            The top undo command, or None if nothing to undo.
        """
        return self._executor.peek_undo_command()

    def peek_redo_command(self) -> Command | None:
        """
        Return the command that would be redone next, without modifying stacks.

        Returns
        -------
        Command or None
            The top redo command, or None if nothing to redo.
        """
        return self._executor.peek_redo_command()

    # ---- App services ----

    def import_spectra(self, path: str | Path | Sequence[str | Path]) -> None:
        """
        Parse one or more spectrum files and create spectra with metadata.

        Import behavior (use_binding_energy, use_cps) is governed by AppParameters.
        Multiple paths are applied as a single undoable composite change.

        Parameters
        ----------
        path : str or Path or sequence of those
            Path(s) to spectrum file(s) (.txt, .csv, .dat, .vms, .vamas).
        """
        paths = (path,) if isinstance(path, (str, Path)) else tuple(path)
        if not paths:
            return
        changes: list[BaseChange] = []
        for file_path in paths:
            change = import_spectra_changes(
                file_path,
                use_binding_energy=self._params.import_use_binding_energy,
                use_cps=self._params.import_use_cps,
            )
            changes.extend(change.changes)
        self.execute(CompositeChange(changes=changes))

    def copy_decomposition(
        self,
        source_spectrum_id: str,
        target_spectrum_ids: Sequence[str],
        link_flags: Mapping[tuple[str, str], bool],
        *,
        rescale_intensities: bool = True,
        overwrite_targets: set[str] | frozenset[str] | None = None,
        optimize_after: bool = False,
    ) -> list[str]:
        """
        Copy the source spectrum's regions/peaks onto selected targets.

        Each target is one undoable composite. When ``optimize_after`` is True,
        successfully updated targets are optimized afterward.

        Parameters
        ----------
        source_spectrum_id
            Template spectrum.
        target_spectrum_ids
            Destinations.
        link_flags
            ``(source_component_id, param_name) -> link_to_source``.
        rescale_intensities
            Scale intensity parameters between spectrum norms.
        overwrite_targets
            Targets whose existing regions are removed first.
        optimize_after
            Run :meth:`optimize_regions` on copied targets.

        Returns
        -------
        list of str
            Target spectrum ids that received a copy.
        """
        changes = self._copy.copy_decomposition(
            source_spectrum_id,
            target_spectrum_ids,
            link_flags,
            rescale_intensities=rescale_intensities,
            overwrite_targets=overwrite_targets,
        )
        applied: list[str] = []
        for target_id, change in changes:
            self.execute(change)
            applied.append(target_id)
        if optimize_after and applied:
            self.optimize_regions(spectrum_ids=applied)
        return applied

    def load_nn_model(self, model_path: str | Path) -> None:
        """
        Load the NN model into the segmenter pipeline.

        Parameters
        ----------
        model_path : str or Path
            Path to the NN model file.
        """
        resolved = resolve_resource_path(model_path)
        if resolved is None:
            return
        self._nn.load_model(resolved)

    def run_segmenter(
        self,
        spectrum_ids: Sequence[str],
    ) -> None:
        """
        Run the segmenter pipeline and execute CompositeChange containing CreateRegion/CreateBackground/CreatePeak changes.

        Parameters
        ----------
        spectrum_ids : Sequence of str
            Identifiers of the parent spectra for CreateRegion.
        """
        change = self._analysis.run_segmenter(spectrum_ids)
        self.execute_optional(change)

    def auto_fit(self, spectrum_ids: Sequence[str], **kwargs) -> None:
        """
        Run the NN segmenter then region optimization for the given spectra.

        This performs two separate command executions (two undo steps): first
        :meth:`run_segmenter`, then :meth:`optimize_regions`, so optimization
        sees regions created by the segmenter.

        Parameters
        ----------
        spectrum_ids : Sequence of str
            Parent spectrum identifiers to process.
        **kwargs
            Forwarded to :meth:`optimize_regions` (merged with
            ``AppParameters.optimization_kwargs``).

        Notes
        -----
        If ``spectrum_ids`` is empty, this method returns without doing anything.
        """
        if not spectrum_ids:
            return
        self.run_segmenter(spectrum_ids)
        self.optimize_regions(spectrum_ids=spectrum_ids, **kwargs)

    def preview_fit_scope(
        self,
        *,
        region_ids: Sequence[str] | None = None,
        spectrum_ids: Sequence[str] | None = None,
    ) -> FitScopePreview:
        """
        Preview expression-closed regions for an upcoming optimize (read-only).

        Parameters
        ----------
        region_ids : Sequence of str, optional
            Regions the user selected.
        spectrum_ids : Sequence of str, optional
            Spectra whose regions form the selection.

        Returns
        -------
        FitScopePreview
            Selected vs expanded region sets for a confirmation dialog.
        """
        return self._analysis.preview_fit_scope(
            region_ids=region_ids,
            spectrum_ids=spectrum_ids,
        )

    def optimize_regions(
        self,
        *,
        region_ids: Sequence[str] | None = None,
        spectrum_ids: Sequence[str] | None = None,
        expand_linked: bool = True,
        **kwargs,
    ) -> None:
        """
        Run optimization and execute UpdateMultipleParameterValues changes.

        When ``expand_linked`` is True, expands to the expression-dependency
        closure before fitting. Default optimization kwargs from AppParameters
        are merged with explicit kwargs; caller values override defaults on
        conflict.

        Parameters
        ----------
        region_ids : Sequence of str
            Identifiers of the regions to optimize.
        spectrum_ids : Sequence of str
            Identifiers of the spectra to optimize.
        expand_linked : bool, default True
            If True, include expression-linked regions outside the selection.
        **kwargs
            Passed to lmfit.minimize; overrides AppParameters.optimization_kwargs.
        """
        self.execute(
            self._analysis.optimize_regions(
                region_ids=region_ids,
                spectrum_ids=spectrum_ids,
                expand_linked=expand_linked,
                **kwargs,
            )
        )

    # ---- Parameters and models ----

    def update_parameter(
        self,
        component_id: str,
        name: str,
        parameter_field: ParameterField,
        new_value: str | bool | float | None,
        *,
        normalized: bool = False,
    ) -> None:
        """Update a single parameter attribute; executed as a command."""
        self.execute(
            UpdateParameter(
                component_id=component_id,
                name=name,
                parameter_field=parameter_field,
                new_value=new_value,
                normalized=normalized,
            )
        )

    def preview_parameter_value(
        self,
        component_id: str,
        name: str,
        value: float,
        *,
        normalized: bool = False,
    ) -> None:
        """
        Apply a parameter value without recording undo (live preview).

        Parameters
        ----------
        component_id : str
            Component identifier.
        name : str
            Parameter name.
        value : float
            Preview value.
        normalized : bool, optional
            Whether ``value`` is normalized.
        """
        self.__ctx.component.set_parameter(
            component_id,
            name,
            normalized=normalized,
            value=value,
        )
        self._pending_ui_refresh |= UiRefresh.PLOT

    def commit_parameter_preview(
        self,
        component_id: str,
        name: str,
        old_value: float,
        new_value: float,
        *,
        normalized: bool = False,
    ) -> None:
        """
        Record undo for a value already applied via :meth:`preview_parameter_value`.

        Parameters
        ----------
        component_id : str
            Component identifier.
        name : str
            Parameter name.
        old_value : float
            Value before the preview drag started.
        new_value : float
            Final value already present on the component.
        normalized : bool, optional
            Whether values are normalized.
        """
        if float(old_value) == float(new_value):
            return
        cmd = UpdateParameterCommand(
            component_id=component_id,
            name=name,
            parameter_field="value",
            new_value=new_value,
            old_value=old_value,
            normalized=normalized,
        )
        self._executor.record(cmd)
        # Value is already applied and visible; skip PROPERTIES rebuild so the
        # open slider editor is not destroyed mid-commit.
        self._pending_ui_refresh |= UiRefresh.PLOT | UiRefresh.DOCUMENT

    def preview_region_slice(
        self,
        region_id: str,
        start: int | float,
        stop: int | float,
        *,
        mode: Literal["value", "index"] = "value",
    ) -> None:
        """
        Apply a region slice without recording undo (live preview).

        Parameters
        ----------
        region_id : str
            Region identifier.
        start, stop : int or float
            Preview bounds in ``mode`` units.
        mode : {"value", "index"}, optional
            Whether bounds are axis values or sample indices.
        """
        change = UpdateRegionSlice(region_id=region_id, start=start, stop=stop, mode=mode)
        cmd = UpdateRegionSliceCommand.from_change(change, self.__ctx)
        cmd.apply(self.__ctx)
        self._pending_ui_refresh |= UiRefresh.PLOT

    def commit_region_slice_preview(
        self,
        region_id: str,
        old_start_index: int,
        old_stop_index: int,
    ) -> None:
        """
        Record undo for a slice already applied via :meth:`preview_region_slice`.

        Parameters
        ----------
        region_id : str
            Region identifier.
        old_start_index, old_stop_index : int
            Index bounds before the preview drag started.
        """
        new_start, new_stop = self.__ctx.region.get_slice(region_id, mode="index")
        if int(old_start_index) == int(new_start) and int(old_stop_index) == int(new_stop):
            return
        cmd = UpdateRegionSliceCommand(
            region_id=region_id,
            new_start=int(new_start),
            new_stop=int(new_stop),
            old_start=int(old_start_index),
            old_stop=int(old_stop_index),
        )
        self._executor.record(cmd)
        self._pending_ui_refresh |= UiRefresh.PLOT | UiRefresh.DOCUMENT

    def update_parameters(
        self,
        component_id: str,
        parameters: dict[str, str | bool | float],
        *,
        normalized: bool = False,
    ) -> None:
        """Update multiple parameter values at once; executed as a command."""
        parameters_f: dict[str, float] = {k: float(v) for k, v in parameters.items()}
        self.execute(
            UpdateMultipleParameterValues(
                component_id=component_id,
                parameters=parameters_f,
                normalized=normalized,
            )
        )

    def update_region_slice(
        self,
        region_id: str,
        start: int | float | None = None,
        stop: int | float | None = None,
        mode: Literal["value", "index"] = "index",
    ) -> None:
        """Update the index slice of an existing region; executed as a command."""
        self.execute(self._editing.update_region_slice(region_id, start, stop, mode=mode))

    def split_region(self, region_id: str, x: float) -> None:
        """Split a region at axis position ``x`` into two regions; one undo step."""
        self.execute_optional(self._editing.split_region(region_id, x))

    def replace_peak_model(
        self,
        peak_id: str,
        new_model_name: str,
        parameters: dict[str, float] | None = None,
    ) -> None:
        """Replace a peak's model (and optionally parameters); executed as a command."""
        self.execute(
            self._editing.replace_peak_model(
                peak_id,
                new_model_name,
                parameters=parameters,
            )
        )

    def replace_background_model(
        self,
        region_id: str,
        new_model_name: str,
        parameters: dict[str, float] | None = None,
        background_id: str | None = None,
    ) -> None:
        """Replace a background's model; executed as a command."""
        self.execute(
            self._editing.replace_background_model(
                region_id,
                new_model_name,
                parameters=parameters,
                background_id=background_id,
            )
        )

    # ---- Create ----

    def create_spectrum(
        self,
        x: NDArray,
        y: NDArray,
        spectrum_id: str | None = None,
    ) -> None:
        """Create a new spectrum; executed as a command."""
        self.execute(CreateSpectrum(x=x, y=y, spectrum_id=spectrum_id))

    def create_region(
        self,
        spectrum_id: str,
        start: int | float | None = None,
        stop: int | float | None = None,
        region_id: str | None = None,
        mode: Literal["value", "index"] = "index",
    ) -> None:
        """Create a new region; executed as a command."""
        self.execute(
            CreateRegion(
                spectrum_id=spectrum_id,
                start=start,
                stop=stop,
                region_id=region_id,
                mode=mode,
            )
        )

    def create_cursor_peak(self, region_id: str, cen: float, height: float) -> None:
        """Create a pseudo-Voigt peak from a plot click; executed as a command."""
        self.execute(self._editing.create_cursor_peak(region_id, cen, height))

    def create_peak(
        self,
        region_id: str,
        model_name: str,
        parameters: dict[str, float] | None = None,
        peak_id: str | None = None,
        peak_index: int | None = None,
    ) -> None:
        """Create a new peak component; executed as a command."""
        self.execute(
            self._editing.create_peak(
                region_id,
                model_name,
                parameters=parameters,
                peak_id=peak_id,
                peak_index=peak_index,
            )
        )

    def create_background(
        self,
        region_id: str,
        model_name: str,
        parameters: dict[str, float] | None = None,
        background_id: str | None = None,
    ) -> None:
        """Create or replace a background component; executed as a command."""
        self.execute(
            self._editing.create_background(
                region_id,
                model_name,
                parameters=parameters,
                background_id=background_id,
            )
        )

    # ---- Metadata ----

    def set_metadata(self, obj_id: str, metadata: Metadata) -> None:
        """Set metadata for an object; executed as a command."""
        self.execute(SetMetadata(obj_id=obj_id, metadata=metadata))

    def rename_spectrum(self, spectrum_id: str, new_name: str) -> None:
        """
        Rename a single spectrum by updating its SpectrumMetadata.

        Parameters
        ----------
        spectrum_id : str
            Identifier of the spectrum to rename.
        new_name : str
            New display name for the spectrum.
        """
        self.execute(self._hierarchy.rename_spectrum(spectrum_id, new_name))

    def rename_component(self, component_id: str, new_name: str | None) -> None:
        """
        Set the optional display name of a peak or background.

        Parameters
        ----------
        component_id : str
            Component identifier.
        new_name : str or None
            New label, or ``None``/blank to clear.
        """
        self.execute(self._editing.rename_component(component_id, new_name))

    def rename_group(self, file_label: str, old_group_label: str, new_group_label: str) -> None:
        """
        Rename a group within a file by updating SpectrumMetadata.group.

        Parameters
        ----------
        file_label : str
            File label whose group should be renamed.
        old_group_label : str
            Existing group label.
        new_group_label : str
            New group label.
        """
        self.execute_optional(
            self._hierarchy.rename_group(file_label, old_group_label, new_group_label)
        )

    def rename_file(self, old_file_label: str, new_file_label: str) -> None:
        """
        Rename a file bucket by updating SpectrumMetadata.file for all spectra.

        Parameters
        ----------
        old_file_label : str
            Existing file label.
        new_file_label : str
            New file label.
        """
        self.execute_optional(self._hierarchy.rename_file(old_file_label, new_file_label))

    # ---- Remove ----

    def remove_object(self, obj_id: str) -> None:
        """Remove an object from the collection (cascades to children); executed as a command."""
        self.execute(RemoveObject(obj_id=obj_id))

    def remove_metadata(self, obj_id: str) -> None:
        """Remove metadata for an object; executed as a command."""
        self.execute(RemoveMetadata(obj_id=obj_id))

    def full_remove_object(self, obj_id: str) -> None:
        """Remove an object and its metadata (and all descendants' metadata); executed as a command."""
        self.execute(FullRemoveObject(obj_id=obj_id))

    def remove_group(self, file_label: str, group_label: str) -> None:
        """
        Remove all spectra belonging to a given file/group combination.

        Parameters
        ----------
        file_label : str
            File label whose group contents should be removed.
        group_label : str
            Group label to remove.
        """
        self.execute_optional(self._hierarchy.remove_group(file_label, group_label))

    def remove_file(self, file_label: str) -> None:
        """
        Remove all spectra associated with a given file label.

        Parameters
        ----------
        file_label : str
            File label whose spectra should be removed.
        """
        self.execute_optional(self._hierarchy.remove_file(file_label))

    # ---- Serialization ----

    def create_post_processing_series(self, name: str, spectrum_ids: Sequence[str]) -> str:
        """Create an ordered series and return its stable ID."""
        change = self._post_processing.create(name, spectrum_ids)
        self.execute(change)
        return change.series_id

    def edit_post_processing_series(
        self,
        series_id: str,
        *,
        name: str | None = None,
        spectrum_ids: Sequence[str] | None = None,
        settings: MatchingSettings | None = None,
        constraints: LinkConstraints | None = None,
    ) -> None:
        """Apply one undoable series configuration or analytical-column edit."""
        self.execute(
            self._post_processing.edit(
                series_id,
                name=name,
                spectrum_ids=spectrum_ids,
                settings=settings,
                constraints=constraints,
            )
        )

    def remove_post_processing_series(self, series_id: str) -> None:
        """Remove a series through command history."""
        self.execute(self._post_processing.remove(series_id))

    def name_post_processing_track(self, series_id: str, track_id: str, name: str | None) -> None:
        """Name a track using its persistent component anchor."""
        self.execute(self._post_processing.name_track(series_id, track_id, name))

    def prepare_post_processing(self, series_id: str) -> PostProcessingInput:
        """Capture immutable inputs for synchronous matching."""
        return self._post_processing.prepare(series_id)

    def run_post_processing(self, series_id: str) -> None:
        """Run matching synchronously and apply the complete result as one undo step."""
        self.execute(self._post_processing.run(series_id))

    def create_analytical_table(
        self, name: str, selections: tuple[tuple[str, str], ...] = ()
    ) -> str:
        """Create an independent table from selected trends."""
        change = self._tables.create(name, selections)
        self.execute(change)
        return change.table_id

    def edit_analytical_table(
        self,
        table_id: str,
        *,
        name: str | None = None,
        selections: tuple[tuple[str, str], ...] | None = None,
        refresh_alignment: bool = False,
        column_order: tuple[str, ...] | None = None,
        plotted_columns: tuple[str, ...] | None = None,
    ) -> None:
        """Edit a table and optionally rebuild explicit row correspondence."""
        self.execute(
            self._tables.edit(
                table_id,
                name=name,
                selections=selections,
                refresh_alignment=refresh_alignment,
                column_order=column_order,
                plotted_columns=plotted_columns,
            )
        )

    def remove_analytical_table(self, table_id: str) -> None:
        """Remove an independent table through undo history."""
        self.execute(self._tables.remove(table_id))

    def set_post_processing_link(
        self, series_id: str, source_id: str, target_id: str, linked: bool
    ) -> None:
        """Manually assign or break one adjacent link, with immediate recalculation."""
        self.execute(self._post_processing.set_link(series_id, source_id, target_id, linked))

    def set_post_processing_settings(self, series_id: str, values: Mapping[str, float]) -> None:
        """Validate user-supplied matcher parameters behind the app boundary."""
        self.execute(self._post_processing.edit(series_id, settings=MatchingSettings(**values)))

    def export_analytical_table(
        self, table_id: str, path: str | Path, *, precision: int | None = None
    ) -> None:
        """Export one current independent table and its source/operation definitions."""
        self._export.export_analytical_table(table_id, path, precision=precision)

    def save_analytical_metric(
        self,
        table_id: str,
        *,
        name: str,
        operation: str,
        tracks: tuple[str, ...],
        denominator: tuple[str, ...] = (),
        reference_row_id: str | None = None,
        metric_id: str | None = None,
    ) -> None:
        """Save a column through the validated application use-case."""
        self.execute(
            self._tables.save_metric(
                table_id,
                name=name,
                operation=operation,
                tracks=tracks,
                denominator=denominator,
                reference_row_id=reference_row_id,
                metric_id=metric_id,
            )
        )

    def remove_analytical_metric(self, table_id: str, metric_id: str) -> None:
        """Remove a column through command history."""
        self.execute(self._tables.remove_metric(table_id, metric_id))

    def export_post_processing(
        self,
        series_id: str,
        path: str | Path,
        *,
        view: Literal["components"] = "components",
        separator: str = ",",
        precision: int | None = None,
    ) -> None:
        """Export current table values and their calculation definitions."""
        self._export.export_post_processing(
            series_id, path, view=view, separator=separator, precision=precision
        )

    def apply_post_processing_result(
        self, job: PostProcessingInput, result: MatchingResult
    ) -> None:
        """Apply a current matching result as one undoable command."""
        self.execute(self._post_processing.apply_result(job, result))

    def dump_collection(
        self,
        path: str | Path | None = None,
        *,
        indent: int | None = None,
    ) -> None:
        """
        Save collection and metadata to a JSON file.

        If path or indent are omitted, AppParameters defaults are used.
        Gzip output and compression level are controlled only by
        ``AppParameters.default_serialization_use_gzip`` and
        ``AppParameters.default_serialization_compresslevel``.

        Parameters
        ----------
        path : str or Path or None, optional
            File path. If None, uses AppParameters.default_serialization_path.
        indent : int or None, optional
            JSON indentation level. If None, uses AppParameters.default_serialization_indent.

        Raises
        ------
        ValueError
            If path is None and no default path is set.
        """
        self._document.dump_collection(path, indent=indent)
        self._pending_ui_refresh |= UiRefresh.DOCUMENT

    def load_collection(
        self,
        path: str | Path,
        *,
        mode: Literal["append", "replace"] | None = None,
    ) -> None:
        """
        Load collection and metadata from a JSON file.

        If mode is omitted, AppParameters.default_serialization_mode is used.
        The undo/redo stack is cleared after a successful load.
        Plain vs gzip input is auto-detected (``.gz`` suffix or gzip magic bytes).

        Parameters
        ----------
        path : str or Path
            Path to the JSON file (plain or gzip-compressed).
        mode : {"append", "replace"} or None, optional
            - append: add loaded objects to the current collection/metadata.
            - replace: clear current collection/metadata in-place, then load.
            If None, uses AppParameters.default_serialization_mode (must be append or replace).
        """
        self._document.load_collection(path, mode=mode)
        self._pending_ui_refresh |= UiRefresh.ALL

    def new_collection(self) -> None:
        """
        Clear collection, metadata, undo stack, and reset save path.

        Used when creating a new document (e.g. File > New).
        """
        self._document.new_collection()
        self._pending_ui_refresh |= UiRefresh.ALL

    # ---- CSV export ----

    def export_peak_parameters(
        self,
        spectrum_id: str,
        path: str | Path,
        *,
        normalized: bool = False,
        separator: str = ",",
        use_xps_peak_names: bool = False,
        precision: int | None = None,
    ) -> None:
        """
        Export peak parameters for all peaks in a spectrum to a CSV-like file.

        Parameters
        ----------
        spectrum_id : str
            Identifier of the spectrum whose peaks are exported.
        path : str or Path
            Output file path.
        normalized : bool, optional
            If True, export normalized parameters.
        separator : str, optional
            Column separator character.
        use_xps_peak_names : bool, optional
            If True, apply pseudo-voigt XPS aliases.
        """
        self._export.export_peak_parameters(
            spectrum_id,
            path,
            normalized=normalized,
            separator=separator,
            use_xps_peak_names=use_xps_peak_names,
            precision=precision,
        )

    def export_spectrum(
        self,
        spectrum_id: str,
        path: str | Path,
        *,
        normalized: bool = False,
        separator: str = ",",
        include_evaluated_components: bool = False,
        include_background: bool = True,
        include_difference: bool = True,
        precision: int | None = None,
    ) -> None:
        """
        Export a full spectrum DTO representation to a CSV-like file.

        Parameters
        ----------
        spectrum_id : str
            Identifier of the spectrum to export.
        path : str or Path
            Output file path.
        normalized : bool, optional
            If True, export normalized spectrum data.
        separator : str, optional
            Column separator character.
        include_evaluated_components : bool, optional
            If True, include evaluated model columns.
        include_background : bool, optional
            If True, include background model column.
        include_difference : bool, optional
            If True, include residual/difference column.
        """
        self._export.export_spectrum(
            spectrum_id,
            path,
            normalized=normalized,
            separator=separator,
            include_evaluated_components=include_evaluated_components,
            include_background=include_background,
            include_difference=include_difference,
            precision=precision,
        )

    def set_default_save_path(self, path: str | Path | None) -> None:
        """Set the default save path (stored in AppParameters)."""
        self._params.default_serialization_path = path

    def get_default_save_path(self) -> Path | None:
        """Return the default save path from AppParameters."""
        p = self._params.default_serialization_path
        return Path(p) if p is not None else None


apply_safe_execution_to_class(AppOrchestrator)
