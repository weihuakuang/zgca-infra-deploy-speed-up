"""Module entry point for `python3 -m evoinfra`."""
from __future__ import annotations

import sys

from evoinfra.cli import main

if __name__ == "__main__":
    sys.exit(main())
