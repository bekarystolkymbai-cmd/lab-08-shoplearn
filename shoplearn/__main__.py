"""Entry point of ``python -m shoplearn``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
