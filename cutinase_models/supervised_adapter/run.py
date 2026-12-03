"""Extant MLM 活性监督适配及标签置换对照。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pet_activity" / "objectives"))
from functional import main


if __name__ == "__main__":
    main("supervised")
    main("supervised_shuffle")
