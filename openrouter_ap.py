"""Compatibility entry point for the task-named detection CLI.

Prefer the ``reusevision-detection`` command or
``python -m reusevision.cli.detection`` in new integrations.
"""

from reusevision.cli.detection import build_parser, main, print_result

__all__ = ["build_parser", "main", "print_result"]


if __name__ == "__main__":
    raise SystemExit(main())
