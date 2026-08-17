"""Inference-provider registry.

Concrete provider packages are imported only when their factory is called.
"""

from .registry import (
    ProviderSpec,
    create_classification_provider,
    create_count_provider,
    create_detection_provider,
    create_provider,
    get_provider_spec,
    list_providers,
    normalize_provider_name,
    supports_capability,
)

__all__ = [
    "ProviderSpec",
    "create_classification_provider",
    "create_count_provider",
    "create_detection_provider",
    "create_provider",
    "get_provider_spec",
    "list_providers",
    "normalize_provider_name",
    "supports_capability",
]
