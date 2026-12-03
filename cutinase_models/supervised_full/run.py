"""全参数活性监督及标签置换对照。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pet_activity" / "objectives"))
from scratch import main


if __name__ == "__main__":
    main("scratch_supervised")
    main("scratch_shuffle")
