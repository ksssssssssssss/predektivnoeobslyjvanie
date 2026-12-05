"""Графики для отчёта/презентации + статистика EDA."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, psycopg2
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "docs", "figures")
DSN = os.getenv("PG_DSN", "host=/tmp user=postgres dbname=pm")
BLUE, GREY, DARK, RED, GREEN = "#1E88E5", "#B8C0D0", "#1F2430", "#E5533D", "#2E9E5B"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a93a6", "axes.labelcolor": DARK, "text.color": DARK, "font.size": 12})
NAMES = {"air_temp_k": "Темп. воздуха, K", "process_temp_k": "Темп. процесса, K", "rot_speed_rpm": "Обороты, об/мин",
         "torque_nm": "Момент, Н·м", "tool_wear_min": "Износ, мин", "temp_diff_k": "ΔT, K", "power_w": "Мощность, Вт",
         "wear_torque": "Износ×момент", "type_ord": "Тип (L/M/H)", "low_diff_low_rpm": "Флаг: ΔT↓ и обороты↓",
         "power_out_of_range": "Флаг: мощность вне нормы", "high_wear": "Флаг: износ ≥200"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)


def eda():
    with psycopg2.connect(DSN) as c:
        raw = pd.read_sql("select * from raw.machine_data", c)
        df = pd.read_sql("select e.*, m.failure_type from enriched.machine_features e join cleaned.machine_data m using(udi)", c)
    num = ["air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]
    stats = {"n_raw": len(raw), "n_clean": len(df), "pos_rate": float(df.target.mean()), "pos": int(df.target.sum()),
             "dupes": int(raw.duplicated(subset=["udi"]).sum()), "nulls": int(raw.isna().sum().sum())}
    out = {}
    for c_ in num:
        q1, q3 = df[c_].quantile([.25, .75]); i = q3 - q1
        out[c_] = int(((df[c_] < q1 - 1.5 * i) | (df[c_] > q3 + 1.5 * i)).sum())
    stats["outliers_iqr"] = out
    stats["corr_with_target"] = df[num + ["temp_diff_k", "power_w", "wear_torque"]].corrwith(df.target).round(3).to_dict()
    stats["corr_air_process"] = float(df.air_temp_k.corr(df.process_temp_k))
    stats["fail_by_type"] = df.groupby("type_ord").target.mean().round(4).to_dict()
    stats["describe"] = df[num].describe().round(1).to_dict()
    json.dump(stats, open(os.path.join(ROOT, "data/processed/eda.json"), "w"), indent=2)

    # 1 баланс классов + тип отказа
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(["Норма", "Отказ"], [(df.target == 0).sum(), (df.target == 1).sum()], color=[GREY, BLUE])
    for i, v in enumerate([(df.target == 0).sum(), (df.target == 1).sum()]): ax[0].text(i, v, f"{v}", ha="center", va="bottom")
    ax[0].set_title("Баланс целевой переменной (3.3% отказов)")
    ft = df[df.target == 1].failure_type.value_counts()
    ax[1].barh(ft.index[::-1], ft.values[::-1], color=BLUE); ax[1].set_title("Типы отказов (Target=1)")
    save(fig, "eda_balance.png")
    # 2 корреляции
    cols = num + ["temp_diff_k", "power_w", "wear_torque", "target"]
    cm = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5)); im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([NAMES.get(c, "Target") for c in cols], rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels([NAMES.get(c, "Target") for c in cols], fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)): ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, shrink=.8); ax.set_title("Корреляционная матрица"); save(fig, "eda_corr.png")
    # 3 распределения норма/отказ
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for a, c_ in zip(axs, ["tool_wear_min", "torque_nm", "rot_speed_rpm", "temp_diff_k"]):
        a.hist(df[df.target == 0][c_], bins=35, alpha=.75, color=GREY, density=True, label="Норма")
        a.hist(df[df.target == 1][c_], bins=35, alpha=.8, color=BLUE, density=True, label="Отказ")
        a.set_title(NAMES[c_], fontsize=11); a.set_yticks([])
    axs[0].legend(frameon=False); save(fig, "eda_dist.png")


def results():
    r = json.load(open(os.path.join(ROOT, "data/processed/results.json")))
    d = np.load(os.path.join(ROOT, "data/processed/test_preds.npz")); y = d["y"]
    best = r["best_model"]; thr = r["models"][best]["threshold"]
    # сравнение моделей
    names = list(r["models"]); fig, ax = plt.subplots(figsize=(10, 4.4)); x = np.arange(len(names)); w = .27
    ax.bar(x - w, [r["models"][n]["recall"] for n in names], w, color=BLUE, label="Recall")
    ax.bar(x, [r["models"][n]["precision"] for n in names], w, color=GREEN, label="Precision")
    ax.bar(x + w, [r["models"][n]["pr_auc"] for n in names], w, color=GREY, label="PR-AUC")
    ax.axhline(.85, color=RED, ls="--", lw=1); ax.text(len(names) - .5, .86, "цель Recall ≥ 0.85", color=RED, ha="right", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.05); ax.legend(frameon=False, ncol=3, loc="lower left")
    ax.set_title("Сравнение алгоритмов на отложенной выборке"); save(fig, "model_compare.png")
    # ROC + PR
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    for n, c in [("LogReg", GREY), ("MLP", "#8E7CC3"), ("LightGBM", GREEN), ("RandomForest", BLUE)]:
        f, t, _ = roc_curve(y, d[f"p_{n}"]); ax[0].plot(f, t, color=c, lw=2.2 if n == best else 1.4, label=n)
        p, rc, _ = precision_recall_curve(y, d[f"p_{n}"]); ax[1].plot(rc, p, color=c, lw=2.2 if n == best else 1.4, label=n)
    m = r["models"][best]; ax[0].scatter([m["fpr"]], [m["recall"]], color=RED, zorder=5, label="рабочая точка")
    ax[0].axvline(.15, color=RED, ls=":", lw=1); ax[0].axhline(.85, color=RED, ls=":", lw=1)
    ax[0].set_xlabel("FPR"); ax[0].set_ylabel("Recall (TPR)"); ax[0].set_title("ROC"); ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision–Recall"); save(fig, "roc_pr.png")
    # confusion matrix
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4)); ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=18, color="white" if cm[i, j] > 900 else DARK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Прогноз: норма", "Прогноз: отказ"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Факт: норма", "Факт: отказ"])
    ax.set_title(f"Матрица ошибок ({best})"); [s.set_visible(False) for s in ax.spines.values()]; save(fig, "confusion.png")
    # важность признаков
    fi = pd.Series(r["feature_importance"]).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.6)); ax.barh([NAMES[i] for i in fi.index], fi.values, color=BLUE)
    ax.set_title("Важность признаков (Random Forest)"); save(fig, "feature_importance.png")



if __name__ == "__main__":
    eda()
    results()
