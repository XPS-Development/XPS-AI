"""Prepare charge correction as a validated, undoable document change."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from app.command.changes import ApplyChargeCorrection, ChargeParameterState, ChargeSpectrumState
from core.fitting.expressions import validate_transferred_expressions
from core.objects import Component, Peak, Region, Spectrum

if TYPE_CHECKING:
    from collections.abc import Sequence

    from core.services import CoreContext


@dataclass(frozen=True)
class ChargeCorrectionPreview:
    """Calculated shift and per-spectrum totals for display."""

    reference_spectrum_id: str
    current_position: float
    delta: float
    corrections: tuple[tuple[str, float, float], ...]


@dataclass(frozen=True)
class ChargeSpectrumOption:
    """Spectrum details needed to select and inspect correction targets."""

    id_: str
    name: str
    scale: Literal["BE", "KE"] | None
    correction: float
    target: float | None
    reference_peak_id: str | None


@dataclass(frozen=True)
class ChargeReferenceOption:
    """A peak whose model exposes a reference position."""

    peak_id: str
    spectrum_id: str
    region_id: str
    name: str
    position: float
    expr: str | None


class ChargeCorrectionUseCases:
    """Calculate and validate corrections without changing the document."""

    def __init__(self, ctx: CoreContext) -> None:
        self._ctx = ctx

    def options(self) -> tuple[tuple[ChargeSpectrumOption, ...], tuple[ChargeReferenceOption, ...]]:
        """Project selectable spectra and reference peaks without exposing domain objects."""
        collection = self._ctx.query.collection
        spectra = []
        references = []
        for obj in collection.objects_index.values():
            if isinstance(obj, Spectrum):
                metadata = self._ctx.metadata.get_metadata(obj.id_)
                spectra.append(
                    ChargeSpectrumOption(
                        obj.id_,
                        getattr(metadata, "name", None) or obj.id_,
                        obj.energy_scale,
                        obj.charge_correction,
                        obj.correction_target,
                        obj.correction_reference_peak_id,
                    )
                )
            elif isinstance(obj, Peak) and obj.model.reference_position_parameter is not None:
                assert obj.parent_id is not None
                region = collection.get_typed(obj.parent_id, Region)
                assert region.parent_id is not None
                param = obj.get_param(obj.model.reference_position_parameter)
                references.append(
                    ChargeReferenceOption(
                        obj.id_,
                        region.parent_id,
                        region.id_,
                        obj.name or obj.id_,
                        param.value,
                        param.expr,
                    )
                )
        return tuple(spectra), tuple(references)

    def preview(
        self,
        peak_id: str,
        target: float,
        spectrum_ids: Sequence[str],
        *,
        confirm_unknown_scale: bool = False,
    ) -> ChargeCorrectionPreview:
        """Calculate the shift from the current stored position and selected spectra."""
        collection = self._ctx.query.collection
        peak = collection.get_typed(peak_id, Peak)
        assert peak.parent_id is not None
        region = collection.get_typed(peak.parent_id, Region)
        assert region.parent_id is not None
        spectrum = collection.get_typed(region.parent_id, Spectrum)
        name = peak.model.reference_position_parameter
        if name is None:
            raise ValueError(f"Peak {peak_id} has no reference position")
        parameter = peak.get_param(name)
        current_position = parameter.value
        if not math.isfinite(target) or not math.isfinite(current_position):
            raise ValueError("Reference position and target must be finite")
        ids = tuple(dict.fromkeys(spectrum_ids))
        if spectrum.id_ not in ids:
            raise ValueError("The reference spectrum must be selected")
        spectra = [collection.get_typed(sid, Spectrum) for sid in ids]
        known_scales = {s.energy_scale for s in spectra if s.energy_scale is not None}
        if len(known_scales) > 1:
            raise ValueError("Binding and kinetic energy scales cannot be mixed")
        if any(s.energy_scale is None for s in spectra) and not confirm_unknown_scale:
            raise ValueError("Confirm the common energy scale for spectra with unknown scale")
        delta = target - current_position
        if not math.isfinite(delta):
            raise ValueError("Correction delta must be finite")
        corrections = tuple(
            (s.id_, s.charge_correction, s.charge_correction + delta) for s in spectra
        )
        if not all(math.isfinite(total) for _, _, total in corrections):
            raise ValueError("Accumulated correction must be finite")
        return ChargeCorrectionPreview(
            spectrum.id_,
            current_position,
            delta,
            corrections,
        )

    def apply(
        self,
        peak_id: str,
        target: float,
        spectrum_ids: Sequence[str],
        *,
        confirm_unknown_scale: bool = False,
        fix_reference: bool = True,
    ) -> ApplyChargeCorrection:
        """Validate the current decomposition and prepare one correction command."""
        preview = self.preview(
            peak_id, target, spectrum_ids, confirm_unknown_scale=confirm_unknown_scale
        )
        states = tuple(
            ChargeSpectrumState(sid, total, preview.reference_spectrum_id, peak_id, target)
            for sid, _, total in preview.corrections
        )
        return self._prepare(
            {state.spectrum_id: preview.delta for state in states},
            states,
            reference_peak_id=peak_id,
            fix_reference=fix_reference,
        )

    def reset(self, spectrum_ids: Sequence[str]) -> ApplyChargeCorrection:
        """Prepare a reset that transfers current fit parameters to the raw axis."""
        collection = self._ctx.query.collection
        spectra = [collection.get_typed(sid, Spectrum) for sid in dict.fromkeys(spectrum_ids)]
        if not spectra:
            raise ValueError("Select at least one spectrum")
        states = tuple(ChargeSpectrumState(s.id_, 0.0, None, None, None) for s in spectra)
        return self._prepare({s.id_: -s.charge_correction for s in spectra}, states)

    def _prepare(
        self,
        shifts: dict[str, float],
        spectra: tuple[ChargeSpectrumState, ...],
        *,
        reference_peak_id: str | None = None,
        fix_reference: bool = False,
    ) -> ApplyChargeCorrection:
        collection = self._ctx.query.collection
        components = [
            obj for obj in collection.objects_index.values() if isinstance(obj, Component)
        ]
        if reference_peak_id is not None:
            peak = collection.get_typed(reference_peak_id, Peak)
            name = peak.model.reference_position_parameter
            assert name is not None
            if peak.get_param(name).expr:
                current = {
                    (component.id_, pname): (param.value, param.lower, param.upper, param.expr)
                    for component in components
                    for pname, param in component.parameters.items()
                }
                validate_transferred_expressions(current, {(reference_peak_id, name)})
        proposed: dict[tuple[str, str], tuple[float, float, float, str | None]] = {}
        affected: set[tuple[str, str]] = set()
        updates = []
        for component in components:
            assert component.parent_id is not None
            region = collection.get_typed(component.parent_id, Region)
            shift = shifts.get(region.parent_id)
            for name, param in component.parameters.items():
                key = (component.id_, name)
                moved = shift is not None and name in component.model.absolute_energy_parameters
                value = param.value + shift if moved else param.value
                lower = param.lower + shift if moved and math.isfinite(param.lower) else param.lower
                upper = param.upper + shift if moved and math.isfinite(param.upper) else param.upper
                proposed[key] = (value, lower, upper, param.expr)
                if shift is not None:
                    affected.add(key)
                fix = (
                    fix_reference
                    and component.id_ == reference_peak_id
                    and name == component.model.reference_position_parameter
                    and not param.expr
                )
                if moved or fix:
                    if not math.isfinite(value) or math.isnan(lower) or math.isnan(upper):
                        raise ValueError(f"Invalid shifted parameter {component.id_}.{name}")
                    if (math.isfinite(param.lower) and not math.isfinite(lower)) or (
                        math.isfinite(param.upper) and not math.isfinite(upper)
                    ):
                        raise ValueError(f"Shifted bounds overflow: {component.id_}.{name}")
                    if not lower <= value <= upper:
                        raise ValueError(f"Parameter outside bounds: {component.id_}.{name}")
                    updates.append(
                        ChargeParameterState(
                            component.id_,
                            name,
                            value,
                            lower,
                            upper,
                            param.vary and not fix,
                            param.expr,
                        )
                    )
        validate_transferred_expressions(proposed, affected)
        return ApplyChargeCorrection(spectra, tuple(updates))
