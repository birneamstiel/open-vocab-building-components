"""Compatibility entry point for the task-named counting CLI.

Prefer the ``reusevision-counting`` command or
``python -m reusevision.cli.counting`` in new integrations.
"""

from reusevision.cli.counting import build_parser, main, print_result

__all__ = ["build_parser", "main", "print_result"]


if __name__ == "__main__":
    raise SystemExit(main())
