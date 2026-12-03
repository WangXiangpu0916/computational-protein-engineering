"""Extant MLM 活性与 MLM 多任务适配。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pet_activity" / "objectives"))
from functional import main


if __name__ == "__main__":
    main("multitask")
