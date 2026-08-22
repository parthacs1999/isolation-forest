import pickle
from pathlib import Path
from typing import Optional

MODEL_DIR = Path(__file__).parent.parent / "saved_models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "isolation_forest.pkl"


def save_model(forest, feature_names: list) -> None:
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"forest": forest, "feature_names": feature_names}, f)

def load_model() -> Optional[dict]:
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)