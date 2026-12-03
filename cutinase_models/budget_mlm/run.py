"""等预算 MLM。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pet_activity" / "objectives"))
from phylo import main


if __name__ == "__main__":
    main(("budget_mlm",))
