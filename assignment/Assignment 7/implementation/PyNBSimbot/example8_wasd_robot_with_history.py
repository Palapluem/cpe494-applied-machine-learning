#!/usr/bin/env python3
"""Run the WASD example from its original starter path."""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    runpy.run_path(str(ROOT / "example8_wasd_robot_with_history.py"), run_name="__main__")
