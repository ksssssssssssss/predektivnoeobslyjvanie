"""Обучение и сравнение моделей предиктивного обслуживания."""
import json, os, time, warnings
import joblib, numpy as np, pandas as pd, psycopg2
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             precision_recall_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_predict, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

from src.utils.model_io import MODEL_ARTIFACTS

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DSN = os.getenv("PG_DSN", "host=/tmp user=postgres dbname=pm")
SEED = 42
RAW_FEATS = ["type_ord", "air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]
ENG_FEATS = RAW_FEATS + ["temp_diff_k", "power_w", "wear_torque"]
ALL_FEATS = ENG_FEATS + ["low_diff_low_rpm", "power_out_of_range", "high_wear"]
MIN_RECALL, MAX_FPR = 0.85, 0.15
THR_RECALL = 0.88  # запас по recall при подборе порога на OOF


def load():
    with psycopg2.connect(DSN) as c:
        df = pd.read_sql("select * from enriched.machine_features order by udi", c)
        ft = pd.read_sql("select udi, failure_type from cleaned.machine_data", c)
    df = df.merge(ft, on="udi")
    return df


def pick_threshold(y, p):
    """Рабочий порог с минимальным FPR при Recall не ниже THR_RECALL."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= THR_RECALL)[0]
    i = ok[0]  # наименьший FPR среди порогов с нужным recall
    return float(thr[i]), float(fpr[i]), float(tpr[i])


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(threshold=thr, recall=tp / (tp + fn), fpr=fp / (fp + tn),
                precision=tp / max(tp + fp, 1), f1=f1_score(y, pred),
                roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def main():
    df = load()
    y = df["target"].values
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=SEED)
    Xtr, Xte, ytr, yte = df.loc[idx_tr, ALL_FEATS], df.loc[idx_te, ALL_FEATS], y[idx_tr], y[idx_te]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    out = {"n_train": len(idx_tr), "n_test": len(idx_te),
           "pos_train": int(ytr.sum()), "pos_test": int(yte.sum())}

    # ---------- 3.1 Baseline: логистическая регрессия ----------
    base = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=2000, random_state=SEED))])
    base.fit(Xtr[RAW_FEATS], ytr)
    pb = base.predict_proba(Xte[RAW_FEATS])[:, 1]
    out["baseline_default_thr"] = metrics(yte, pb, 0.5)
    oof = cross_val_predict(base, Xtr[RAW_FEATS], ytr, cv=cv, method="predict_proba")[:, 1]
    thr, _, _ = pick_threshold(ytr, oof)
    out["baseline_tuned_thr"] = metrics(yte, pb, thr)

    # ---------- 3.2 Алгоритмы + подбор гиперпараметров ----------
    spw = (ytr == 0).sum() / ytr.sum()
    models = {
        "LogReg": (Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED))]),
                   {"m__C": [0.01, 0.1, 1, 10, 100]}),
        "RandomForest": (RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                         {"n_estimators": [200, 400], "max_depth": [5, 8, 12, None],
                          "min_samples_leaf": [1, 3, 5, 10], "max_features": ["sqrt", 0.5]}),
        "LightGBM": (LGBMClassifier(scale_pos_weight=spw, random_state=SEED, verbose=-1, n_jobs=4),
                     {"n_estimators": [100, 200, 400], "learning_rate": [0.02, 0.05, 0.1],
                      "num_leaves": [7, 15, 31], "min_child_samples": [5, 10, 20], "subsample": [0.8, 1.0],
                      "subsample_freq": [1], "colsample_bytree": [0.7, 1.0]}),
        "SVM-RBF": (Pipeline([("sc", StandardScaler()), ("m", SVC(probability=True, class_weight="balanced", random_state=SEED))]),
                    {"m__C": [0.5, 1, 5, 20], "m__gamma": ["scale", 0.05, 0.2]}),
        "MLP": (Pipeline([("sc", StandardScaler()), ("m", MLPClassifier(max_iter=600, early_stopping=True, random_state=SEED))]),
                {"m__hidden_layer_sizes": [(32,), (64, 32), (64, 64)], "m__alpha": [1e-4, 1e-3, 1e-2],
                 "m__learning_rate_init": [1e-3, 5e-3]}),
    }
    res, fitted = {}, {}
    for name, (est, grid) in models.items():
        t0 = time.time()
        # вес класса в MLP не поддерживается -> передаём как есть
        rs = RandomizedSearchCV(est, grid, n_iter=min(12, int(np.prod([len(v) for v in grid.values()]))),
                                scoring="average_precision", cv=cv, random_state=SEED, n_jobs=4)
        rs.fit(Xtr, ytr)
        best = rs.best_estimator_
        oof = cross_val_predict(clone(best), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        thr, ofpr, orec = pick_threshold(ytr, oof)
        pt = best.predict_proba(Xte)[:, 1]
        m = metrics(yte, pt, thr)
        m.update(oof_recall=orec, oof_fpr=ofpr, cv_pr_auc=float(rs.best_score_), best_params={k: (v if not isinstance(v, tuple) else list(v)) for k, v in rs.best_params_.items()},
                 oof_pr_auc=float(average_precision_score(ytr, oof)), fit_s=round(time.time() - t0, 1))
        res[name], fitted[name] = m, (best, thr, pt)
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "best_params"}, m["best_params"], flush=True)
    out["models"] = res

    # ---------- выбор лучшей: из удовлетворяющих требованиям -> max precision/PR-AUC по CV ----------
    # выбор только по кросс-валидации (тест не используется): OOF recall/FPR на train + PR-AUC
    cand = {k: v for k, v in res.items() if v["oof_recall"] >= MIN_RECALL and v["oof_fpr"] < MAX_FPR} or res
    best_name = max(cand, key=lambda k: res[k]["oof_pr_auc"])
    out["best_model"] = best_name
    best, thr, pt = fitted[best_name]
    if hasattr(best, 'n_jobs'):
        best.set_params(n_jobs=1)  # инференс одного объекта: без накладных расходов на потоки

    # ---------- анализ ошибок ----------
    pred = (pt >= thr).astype(int)
    te = df.loc[idx_te].copy(); te["p"] = pt; te["pred"] = pred
    err = te[te.target == 1].groupby("failure_type").agg(n=("pred", "size"), detected=("pred", "sum"))
    err["recall"] = err.detected / err.n
    out["recall_by_failure_type"] = err.reset_index().to_dict("records")
    out["fn_examples"] = te[(te.target == 1) & (te.pred == 0)][["udi", "failure_type", "p"]].round(3).to_dict("records")

    # ---------- гипотезы ----------
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    def cvscores(est, feats):
        s = []
        for a, b in rcv.split(Xtr, ytr):
            e = clone(est).fit(df.loc[idx_tr[a], feats], ytr[a])
            s.append(average_precision_score(ytr[b], e.predict_proba(df.loc[idx_tr[b], feats])[:, 1]))
        return np.array(s)
    lgb_best = fitted["LightGBM"][0]
    s_raw, s_eng = cvscores(lgb_best, RAW_FEATS), cvscores(lgb_best, ALL_FEATS)
    t1 = stats.ttest_rel(s_eng, s_raw)
    lr_best = fitted["LogReg"][0]
    s_lr = cvscores(lr_best, ALL_FEATS)
    t2 = stats.ttest_rel(s_eng, s_lr)
    out["hypotheses"] = {
        "H1_features": dict(pr_auc_raw=float(s_raw.mean()), pr_auc_eng=float(s_eng.mean()), p=float(t1.pvalue)),
        "H2_boosting_vs_logreg": dict(pr_auc_lgbm=float(s_eng.mean()), pr_auc_logreg=float(s_lr.mean()), p=float(t2.pvalue)),
    }
    # H3: балансировка классов — сравнение FPR при Recall >= THR_RECALL на CV
    def fpr_at_recall(est):
        o = cross_val_predict(est, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        return pick_threshold(ytr, o)[1]
    unb = clone(lgb_best).set_params(scale_pos_weight=1)
    out["hypotheses"]["H3_class_weight"] = dict(fpr_weighted=fpr_at_recall(clone(lgb_best)), fpr_unweighted=fpr_at_recall(unb))

    # ---------- латентность и сохранение ----------
    row = Xte.iloc[[0]]
    ts = []
    for _ in range(300):
        t0 = time.perf_counter(); best.predict_proba(row); ts.append((time.perf_counter() - t0) * 1000)
    out["latency_ms"] = dict(p50=float(np.percentile(ts, 50)), p95=float(np.percentile(ts, 95)))
    MODEL_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    final = Pipeline([("model", best)]) if not hasattr(best, "steps") else best
    joblib.dump(final, MODEL_ARTIFACTS / "model.joblib")
    json.dump(dict(threshold=thr, features=ALL_FEATS, model=best_name, min_recall=MIN_RECALL, max_fpr=MAX_FPR),
              open(MODEL_ARTIFACTS / "meta.json", "w"), indent=2)
    # данные для графиков
    np.savez(os.path.join(ROOT, "data/processed/test_preds.npz"), y=yte, p=pt, pb=pb,
             **{f"p_{k}": v[2] for k, v in fitted.items()})
    if hasattr(best, "feature_importances_"):
        out["feature_importance"] = dict(zip(ALL_FEATS, map(float, best.feature_importances_)))
    elif hasattr(best, "steps") and hasattr(best.steps[-1][1], "feature_importances_"):
        out["feature_importance"] = dict(zip(ALL_FEATS, map(float, best.steps[-1][1].feature_importances_)))
    json.dump(out, open(os.path.join(ROOT, "data/processed/results.json"), "w"), indent=2, ensure_ascii=False)
    print("BEST", best_name, out["models"][best_name])
    print(json.dumps({k: out[k] for k in ["baseline_default_thr", "baseline_tuned_thr", "hypotheses", "latency_ms", "recall_by_failure_type"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
