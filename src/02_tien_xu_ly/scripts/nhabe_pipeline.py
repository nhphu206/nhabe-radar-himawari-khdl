#!/usr/bin/env python3
"""Workspace-local wrapper for the academic preprocessing command-line interface."""

import _bootstrap  # noqa: F401
from nhabe_preprocessing.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
