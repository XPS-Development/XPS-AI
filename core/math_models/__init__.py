"""Parametric peak and background models with a name-based registry."""

from typing import Any, ClassVar, cast

from .base_models import (
    BaseBackgroundModel,
    BasePeakModel,
    ParametricModelLike,
)
from .base_models import (
    ParameterSpec as ParameterSpec,
)
from .models import (
    AsymPseudoVoigtPeakModel,
    ConstantBackgroundModel,
    LinearBackgroundModel,
    PseudoVoigtPeakModel,
    ShirleyBackgroundModel,
    TailPseudoVoigtPeakModel,
)
from .normalization import NormalizationContext as NormalizationContext

# NOTE: all core objects have the same ParametricModel instance


class ModelRegistry:
    """Name-to-instance registry for parametric peak and background models."""

    _registry: ClassVar[dict[str, ParametricModelLike]] = {}

    @classmethod
    def register(cls, model_cls: type[Any]) -> None:
        """Register a model class by instantiating it under ``model_cls.name``."""
        instance = cast(ParametricModelLike, model_cls())
        names = {parameter.name for parameter in instance.parameter_schema}
        energies = set(instance.absolute_energy_parameters)
        if not energies <= names:
            raise ValueError(f"Unknown absolute energy parameters for {instance.name}")
        if instance.reference_position_parameter is not None and (
            instance.reference_position_parameter not in energies
        ):
            raise ValueError(f"Reference position is not an absolute energy for {instance.name}")
        cls._registry[instance.name] = instance

    @classmethod
    def get(cls, name: str) -> ParametricModelLike:
        """Return the registered model instance for ``name``."""
        return cls._registry[name]

    @classmethod
    def get_peak_model_names(cls) -> list[str]:
        """Return names of all registered peak models."""
        return [n for n, m in cls._registry.items() if isinstance(m, BasePeakModel)]

    @classmethod
    def get_background_model_names(cls) -> list[str]:
        """Return names of all registered background models."""
        return [n for n, m in cls._registry.items() if isinstance(m, BaseBackgroundModel)]


ModelRegistry.register(PseudoVoigtPeakModel)
ModelRegistry.register(AsymPseudoVoigtPeakModel)
ModelRegistry.register(TailPseudoVoigtPeakModel)
ModelRegistry.register(ConstantBackgroundModel)
ModelRegistry.register(LinearBackgroundModel)
ModelRegistry.register(ShirleyBackgroundModel)
