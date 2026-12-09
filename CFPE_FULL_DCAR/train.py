#!/usr/bin/env python3
from __future__ import annotations
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import CFPE_FULL_DCAR.encoder  # noqa: F401

runpy.run_path(str(ROOT / "train.py"), run_name="__main__")
