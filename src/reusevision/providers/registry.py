"""Lazy provider registry and capability-specific factories."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Optional

from reusevision.domain import (
    Capability,
    ClassificationProvider,
    DetectionProvider,
    DirectCountProvider,
    ProviderCapabilities,
    ProviderConfigurationError,
    UnknownProviderError,
    UnsupportedCapabilityError,
)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    capabilities: ProviderCapabilities
    detection_factory: Optional[str] = None
    count_factory: Optional[str] = None
    classification_factory: Optional[str] = None
    notes: tuple[str, ...] = ()

    def supports(self, capability: Capability | str) -> bool:
        return self.capabilities.supports(_normalize_capability(capability))


_PROVIDERS: dict[str, ProviderSpec] = {
    "openrouter": ProviderSpec(
        name="openrouter",
        capabilities=ProviderCapabilities(
            detection_boxes=True,
            detection_masks=True,
            direct_count=True,
            classification=True,
        ),
        detection_factory=(
            "reusevision.providers.openrouter.detection:OpenRouterDetectionProvider"
        ),
        count_factory="reusevision.providers.openrouter.counting:OpenRouterCountProvider",
        classification_factory=(
            "reusevision.providers.openrouter.classification:OpenRouterClassificationProvider"
        ),
        notes=("Instance-mask support is model-dependent.",),
    ),
    "gemini": ProviderSpec(
        name="gemini",
        capabilities=ProviderCapabilities(
            detection_boxes=True,
            detection_masks=True,
        ),
        detection_factory="reusevision.providers.gemini.detection:GeminiDetectionProvider",
    ),
    "sam3": ProviderSpec(
        name="sam3",
        capabilities=ProviderCapabilities(
            detection_boxes=True,
            detection_masks=True,
        ),
        detection_factory="reusevision.providers.sam3.detection:Sam3DetectionProvider",
    ),
    "yoloe": ProviderSpec(
        name="yoloe",
        capabilities=ProviderCapabilities(
            detection_boxes=True,
            detection_masks=True,
        ),
        detection_factory="reusevision.providers.yoloe.detection:YoloeDetectionProvider",
    ),
    "siglip2": ProviderSpec(
        name="siglip2",
        capabilities=ProviderCapabilities(classification=True),
        classification_factory=(
            "reusevision.providers.siglip2.classification:Siglip2ClassificationProvider"
        ),
    ),
}

_PROVIDER_ALIASES = {
    "or": "openrouter",
    "open-router": "openrouter",
    "google": "gemini",
    "native-gemini": "gemini",
    "local": "sam3",
    "sam": "sam3",
    "yolo-e": "yoloe",
    "siglip": "siglip2",
}


def normalize_provider_name(provider: str) -> str:
    normalized = provider.strip().lower()
    resolved = _PROVIDER_ALIASES.get(normalized, normalized)
    if resolved not in _PROVIDERS:
        raise UnknownProviderError(
            f"Unsupported provider '{provider}'. Choose from: {', '.join(_PROVIDERS)}."
        )
    return resolved


def _normalize_capability(capability: Capability | str) -> Capability:
    if isinstance(capability, Capability):
        return capability
    normalized = capability.strip().lower().replace("-", "_")
    aliases = {
        "detection": Capability.DETECTION_BOXES,
        "bbox": Capability.DETECTION_BOXES,
        "boxes": Capability.DETECTION_BOXES,
        "segmentation": Capability.DETECTION_MASKS,
        "segm": Capability.DETECTION_MASKS,
        "masks": Capability.DETECTION_MASKS,
        "counting": Capability.DIRECT_COUNT,
        "count": Capability.DIRECT_COUNT,
        "direct_counting": Capability.DIRECT_COUNT,
        "classify": Capability.CLASSIFICATION,
    }
    if normalized in aliases:
        return aliases[normalized]
    return Capability(normalized)


def get_provider_spec(provider: str) -> ProviderSpec:
    return _PROVIDERS[normalize_provider_name(provider)]


def list_providers(capability: Capability | str | None = None) -> tuple[str, ...]:
    if capability is None:
        return tuple(_PROVIDERS)
    resolved = _normalize_capability(capability)
    return tuple(
        name for name, spec in _PROVIDERS.items() if spec.supports(resolved)
    )


def supports_capability(provider: str, capability: Capability | str) -> bool:
    return get_provider_spec(provider).supports(capability)


def _require_factory(
    provider: str,
    capability: Capability,
    factory_path: Optional[str],
) -> Any:
    spec = get_provider_spec(provider)
    if not spec.supports(capability) or factory_path is None:
        raise UnsupportedCapabilityError(
            f"Provider '{spec.name}' does not support capability '{capability.value}'."
        )
    module_name, attribute_name = factory_path.split(":", 1)
    return getattr(import_module(module_name), attribute_name)


def _require_model_name(provider: str, model_name: Optional[str]) -> str:
    if model_name is None or not model_name.strip():
        raise ProviderConfigurationError(
            f"A model name is required for provider '{provider}'."
        )
    return model_name.strip()


def create_detection_provider(
    provider: str,
    *,
    model_name: Optional[str] = None,
    client: Any = None,
    api_key: Optional[str] = None,
    reasoning_effort: str = "low",
    confidence_threshold: Optional[float] = None,
    checkpoint_path: Optional[str | Path] = None,
    device: Optional[str] = None,
    prompt_profile: str = "detection",
    runtime: Any = None,
    require_masks: bool = False,
) -> DetectionProvider:
    spec = get_provider_spec(provider)
    factory = _require_factory(
        spec.name,
        Capability.DETECTION_MASKS if require_masks else Capability.DETECTION_BOXES,
        spec.detection_factory,
    )
    if spec.name == "openrouter":
        return factory(
            _require_model_name(spec.name, model_name),
            client=client,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
            prompt_profile=prompt_profile,
        )
    if spec.name == "gemini":
        return factory(
            _require_model_name(spec.name, model_name),
            client=client,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
        )
    if spec.name == "sam3":
        return factory(
            runtime=runtime,
            checkpoint_path=checkpoint_path,
            confidence_threshold=(
                0.3 if confidence_threshold is None else confidence_threshold
            ),
            device=device,
        )
    return factory(
        model_name=model_name,
        runtime=runtime,
        confidence_threshold=(
            0.1 if confidence_threshold is None else confidence_threshold
        ),
    )


def create_count_provider(
    provider: str,
    *,
    model_name: Optional[str] = None,
    client: Any = None,
    api_key: Optional[str] = None,
    reasoning_effort: str = "low",
) -> DirectCountProvider:
    spec = get_provider_spec(provider)
    factory = _require_factory(
        spec.name,
        Capability.DIRECT_COUNT,
        spec.count_factory,
    )
    return factory(
        _require_model_name(spec.name, model_name),
        client=client,
        api_key=api_key,
        reasoning_effort=reasoning_effort,
    )


def create_classification_provider(
    provider: str,
    *,
    model_name: Optional[str] = None,
    client: Any = None,
    api_key: Optional[str] = None,
    reasoning_effort: str = "low",
    cache_dir: str | Path = ".hf_cache",
    runtime: Any = None,
) -> ClassificationProvider:
    spec = get_provider_spec(provider)
    factory = _require_factory(
        spec.name,
        Capability.CLASSIFICATION,
        spec.classification_factory,
    )
    if spec.name == "openrouter":
        return factory(
            _require_model_name(spec.name, model_name),
            client=client,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
        )
    return factory(
        model_name=(
            model_name or "google/siglip2-so400m-patch14-384"
        ),
        cache_dir=cache_dir,
        runtime=runtime,
    )


def create_provider(
    provider: str,
    capability: Capability | str,
    **kwargs: Any,
) -> DetectionProvider | DirectCountProvider | ClassificationProvider:
    resolved = _normalize_capability(capability)
    if resolved is Capability.DETECTION_MASKS:
        spec = get_provider_spec(provider)
        if not spec.supports(Capability.DETECTION_MASKS):
            raise UnsupportedCapabilityError(
                f"Provider '{spec.name}' does not support capability "
                f"'{Capability.DETECTION_MASKS.value}'."
            )
        return create_detection_provider(provider, require_masks=True, **kwargs)
    if resolved is Capability.DETECTION_BOXES:
        return create_detection_provider(provider, **kwargs)
    if resolved is Capability.DIRECT_COUNT:
        return create_count_provider(provider, **kwargs)
    return create_classification_provider(provider, **kwargs)
