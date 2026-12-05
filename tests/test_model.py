"""Проверка требований модели на отложенной выборке (из PostgreSQL) — интеграционный тест."""
import json, os
import numpy as np, pytest
from src.utils.model_io import load_model, ROOT

PRED = os.path.join(ROOT, "data/processed/test_preds.npz")


@pytest.mark.skipif(not os.path.exists(PRED), reason="нет сохранённых предсказаний")
def test_business_requirements():
    d = np.load(PRED); _, meta = load_model()
    pred = d["p_RandomForest"] >= meta["threshold"]; y = d["y"].astype(bool)
    recall = (pred & y).sum() / y.sum(); fpr = (pred & ~y).sum() / (~y).sum()
    assert recall >= 0.85 and fpr < 0.15


def test_model_meta_consistent():
    model, meta = load_model()
    assert 0 < meta["threshold"] < 1 and len(meta["features"]) == model.n_features_in_
