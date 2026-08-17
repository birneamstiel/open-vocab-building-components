"""Domain-level errors raised while selecting or running inference providers."""

from __future__ import annotations


class ReuseEvalError(Exception):
    """Base class for errors with a useful user-facing message."""


class ProviderError(ReuseEvalError):
    """Base class for provider configuration and inference errors."""


class UnknownProviderError(ProviderError, ValueError):
    """Raised when a provider name is not registered."""


class UnsupportedCapabilityError(ProviderError, ValueError):
    """Raised when a provider cannot perform a requested capability."""


class ProviderConfigurationError(ProviderError, RuntimeError):
    """Raised when credentials or provider options are invalid."""


class ProviderResponseError(ProviderError, ValueError):
    """Raised when a backend response does not satisfy its response contract."""
