"""Compatibility entry point for the task-named classification CLI.

Prefer the ``reuse-eval-classification`` command or
``python -m reuse_eval.cli.classification`` in new integrations.
"""

from reuse_eval.cli.classification import build_parser, main, print_result

__all__ = ["build_parser", "main", "print_result"]


if __name__ == "__main__":
    raise SystemExit(main())
