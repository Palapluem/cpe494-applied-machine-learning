#!/usr/bin/env python3
"""Run the history collector from its original starter path."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from collect_history import parse_args, run


if __name__ == "__main__":
    run(parse_args())
