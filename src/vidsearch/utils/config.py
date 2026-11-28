from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(ROOT / path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
