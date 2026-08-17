"""Compatibility entry point for the task-named classification CLI.

Prefer the ``reusevision-classification`` command or
``python -m reusevision.cli.classification`` in new integrations.
"""

from reusevision.cli.classification import build_parser, main, print_result

__all__ = ["build_parser", "main", "print_result"]


if __name__ == "__main__":
    raise SystemExit(main())
