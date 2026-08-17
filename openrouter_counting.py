"""Compatibility entry point for the task-named counting CLI.

Prefer the ``reuse-eval-counting`` command or
``python -m reuse_eval.cli.counting`` in new integrations.
"""

from reuse_eval.cli.counting import build_parser, main, print_result

__all__ = ["build_parser", "main", "print_result"]


if __name__ == "__main__":
    raise SystemExit(main())
