"""Allow ``python -m grid_maintenance``."""

import sys

from grid_maintenance.cli import main

if __name__ == "__main__":
    sys.exit(main())
