#!/usr/bin/env python3
"""GEAR 独立训练入口(与 BGDC/train.py 同模式).

用法(项目根目录):
    python GEAR/train.py -c configs/test/visdrone_gear_full_20260802.yml --seed=0
"""
from __future__ import annotations
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import GEAR.decoder  # noqa: F401  注册 GEARDFINETransformer

runpy.run_path(str(ROOT / "train.py"), run_name="__main__")
