"""Compatibility entry point for the task-named detection CLI.

Prefer the ``reuse-eval-detection`` command or
``python -m reuse_eval.cli.detection`` in new integrations.
"""

from reuse_eval.cli.detection import build_parser, main, print_result

__all__ = ["build_parser", "main", "print_result"]


if __name__ == "__main__":
    raise SystemExit(main())
