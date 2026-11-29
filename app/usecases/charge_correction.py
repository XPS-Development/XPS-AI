"""Prepare charge correction as a validated, undoable document change."""

from __future__ import annotations

import hashlib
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
    """Calculated residual shift and complete state ready for execution."""

    reference_spectrum_id: str
    reference_peak_id: str
    position_parameter: str
    current_position: float
    target: float
    delta: float
    corrections: tuple[tuple[str, float, float], ...]
    change: ApplyChargeCorrection
    document_stamp: str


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
    vary: bool


class ChargeCorrectionUseCases:
    """Calculate and validate corrections without changing the document."""

    def __init__(self, ctx: CoreContext) -> None:
        self._ctx = ctx

    def document_stamp(self) -> str:
        """Identify all numerical and constraint inputs used by a prepared preview."""
        collection = self._ctx.query.collection
        digest = hashlib.sha256(collection.generation.encode())
        for obj in sorted(collection.objects_index.values(), key=lambda item: item.id_):
            digest.update(repr((obj.id_, obj.parent_id, type(obj).__name__)).encode())
            if isinstance(obj, Spectrum):
                digest.update(
                    repr((obj.x.dtype.str, obj.x.shape, obj.y.dtype.str, obj.y.shape)).encode()
                )
                digest.update(obj.x.tobytes())
                digest.update(obj.y.tobytes())
                digest.update(
                    repr(
                        (
                            obj.charge_correction,
                            obj.energy_scale,
                            obj.correction_reference_spectrum_id,
                            obj.correction_reference_peak_id,
                            obj.correction_target,
                        )
                    ).encode()
                )
            elif isinstance(obj, Region):
                digest.update(repr(obj.slice_).encode())
            elif isinstance(obj, Component):
                digest.update(
                    repr(
                        (
                            obj.model.name,
                            obj.model.absolute_energy_parameters,
                            obj.model.reference_position_parameter,
                        )
                    ).encode()
                )
                for name, param in sorted(obj.parameters.items()):
                    digest.update(
                        repr(
                            (name, param.value, param.lower, param.upper, param.vary, param.expr)
                        ).encode()
                    )
        return digest.hexdigest()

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
                        param.vary,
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
        fix_reference: bool = True,
        estimated_values: dict[tuple[str, str], float] | None = None,
    ) -> ChargeCorrectionPreview:
        """Prepare a correction relative to a peak on the current working axis."""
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
        if parameter.expr:
            current = {
                (component.id_, pname): (param.value, param.lower, param.upper, param.expr)
                for component in collection.objects_index.values()
                if isinstance(component, Component)
                for pname, param in component.parameters.items()
            }
            validate_transferred_expressions(current, {(peak_id, name)})
        current_position = (estimated_values or {}).get((peak_id, name), parameter.value)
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
        shifts = {s.id_: delta for s in spectra}
        states = tuple(
            ChargeSpectrumState(s.id_, s.charge_correction + delta, spectrum.id_, peak_id, target)
            for s in spectra
        )
        if not all(math.isfinite(s.correction) for s in states):
            raise ValueError("Accumulated correction must be finite")
        change = self._prepare(
            shifts,
            states,
            peak_id if not parameter.expr else None,
            reference_vary=not fix_reference,
            estimated_values=estimated_values,
        )
        return ChargeCorrectionPreview(
            spectrum.id_,
            peak_id,
            name,
            current_position,
            target,
            delta,
            tuple((s.id_, s.charge_correction, s.charge_correction + delta) for s in spectra),
            change,
            self.document_stamp(),
        )

    def reset(self, spectrum_ids: Sequence[str]) -> ApplyChargeCorrection:
        """Prepare a reset that transfers current fit parameters to the raw axis."""
        collection = self._ctx.query.collection
        spectra = [collection.get_typed(sid, Spectrum) for sid in dict.fromkeys(spectrum_ids)]
        if not spectra:
            raise ValueError("Select at least one spectrum")
        states = tuple(ChargeSpectrumState(s.id_, 0.0, None, None, None) for s in spectra)
        return self._prepare({s.id_: -s.charge_correction for s in spectra}, states, None)

    def _prepare(
        self,
        shifts: dict[str, float],
        spectra: tuple[ChargeSpectrumState, ...],
        fixed_peak_id: str | None,
        *,
        reference_vary: bool | None = None,
        estimated_values: dict[tuple[str, str], float] | None = None,
    ) -> ApplyChargeCorrection:
        collection = self._ctx.query.collection
        components = [
            obj for obj in collection.objects_index.values() if isinstance(obj, Component)
        ]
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
                fitted_value = (estimated_values or {}).get(key, param.value)
                value = fitted_value + shift if moved else fitted_value
                lower = param.lower + shift if moved and math.isfinite(param.lower) else param.lower
                upper = param.upper + shift if moved and math.isfinite(param.upper) else param.upper
                proposed[key] = (value, lower, upper, param.expr)
                if shift is not None or key in (estimated_values or {}):
                    affected.add(key)
                fix = (
                    component.id_ == fixed_peak_id
                    and name == component.model.reference_position_parameter
                )
                if moved or fix or key in (estimated_values or {}):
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
                            reference_vary if fix and reference_vary is not None else param.vary,
                            param.expr,
                        )
                    )
        validate_transferred_expressions(proposed, affected)
        return ApplyChargeCorrection(spectra, tuple(updates))
