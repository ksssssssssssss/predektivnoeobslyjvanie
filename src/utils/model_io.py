"""Загрузка сохранённой модели и проверка входной схемы."""
import json
import math
import os
from pathlib import Path

import joblib

from src.utils.features import FEATURES

MODEL_ARTIFACTS = Path(__file__).resolve().parents[1] / "models" / "artifacts"


def load_model():
    folder = Path(os.getenv("MODEL_DIR", str(MODEL_ARTIFACTS)))
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    threshold = meta["threshold"]
    if meta["features"] != FEATURES or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Несовместимые признаки или порог в meta.json")
    model = joblib.load(folder / "model.joblib")
    if list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
        raise ValueError("Сохранённая модель не соответствует схеме признаков или классов")
    return model, meta
