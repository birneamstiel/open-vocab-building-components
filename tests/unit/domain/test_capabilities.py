from __future__ import annotations

import pytest

from reusevision.domain import Capability, ProviderCapabilities


def test_provider_capabilities_are_independent_and_detect_then_count_uses_boxes() -> None:
    capabilities = ProviderCapabilities(
        detection_boxes=True,
        detection_masks=False,
        direct_count=False,
        classification=True,
    )

    assert capabilities.supports(Capability.DETECTION_BOXES)
    assert not capabilities.supports(Capability.DETECTION_MASKS)
    assert not capabilities.supports(Capability.DIRECT_COUNT)
    assert capabilities.supports(Capability.CLASSIFICATION)
    assert capabilities.detect_then_count


def test_provider_capabilities_accept_the_canonical_string_values() -> None:
    capabilities = ProviderCapabilities(direct_count=True)

    assert capabilities.supports("direct_count")


def test_provider_capabilities_reject_an_unknown_capability() -> None:
    with pytest.raises(ValueError, match="not a valid Capability"):
        ProviderCapabilities().supports("captioning")
