"""Generate build-time figures and data products from saved run outputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import mannwhitneyu
from src.data import ROOT, NUMERIC, LABELS, display_data
from src.charts import rate_table

FIG = ROOT / "dist/figures"


def figures(df, r, imp):
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.titleweight": "bold",
        "axes.labelcolor": "#284457", "text.color": "#142D42"})
    teal, coral = "#087F8C", "#DE735D"

    def save(fig, name):
        fig.tight_layout(pad=2)
        fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for target, label, color in [(0, "阴性", teal), (1, "阳性", coral)]:
        ax.hist(df.loc[df.target == target, "age"], bins=np.arange(25, 85, 5),
                alpha=.7, label=label, color=color)
    ax.set(xlabel="年龄（岁）", ylabel="样本数", title="年龄与诊断标签分布")
    ax.legend(); save(fig, "age_distribution")

    g = rate_table(df, "胸痛类型")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(g["胸痛类型"], g["mean"] * 100, color=teal)
    for i, row in g.iterrows():
        ax.text(i, row["mean"] * 100 + 2, f"n={row['count']}", ha="center")
    ax.set(ylim=(0, 100), ylabel="阳性占比（%）", title="胸痛类型与样本阳性占比")
    save(fig, "chest_pain")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar([v["name"] for v in r["models"].values()],
           [v["cv_auc_mean"] for v in r["models"].values()],
           yerr=[v["cv_auc_std"] for v in r["models"].values()],
           color=["#ACBAC4", teal, "#5476AD", coral], capsize=5)
    ax.set(ylim=(0, 1), ylabel="ROC-AUC", title="训练集 5 折交叉验证（均值 ± 标准差）")
    save(fig, "cv_comparison")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for key, v in r["models"].items():
        c = r["curves"][key]
        ax.plot(c["fpr"], c["tpr"], label=f"{v['name']}  AUC={v['test']['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#999"); ax.legend(loc="lower right")
    ax.set(xlabel="假阳性率", ylabel="真阳性率", title="独立测试集 ROC 曲线",
           xlim=(0, 1), ylim=(0, 1.02)); save(fig, "roc")

    key = r["selected_model"]
    cm = np.array(r["models"][key]["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.imshow(cm, cmap="GnBu")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=26, color="#102F43")
    ax.set(xticks=[0, 1], xticklabels=["预测阴性", "预测阳性"],
           yticks=[0, 1], yticklabels=["实际阴性", "实际阳性"],
           title="极端随机树混淆矩阵（阈值 0.50）"); save(fig, "confusion_matrix")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    i = imp.sort_values("importance")
    ax.barh(i.feature.map(LABELS), i.importance, xerr=i["std"], color=teal,
            error_kw={"ecolor": "#8CA5B1", "capsize": 2})
    ax.axvline(0, color="#AAA", linewidth=.8)
    ax.set(xlabel="打乱特征后 ROC-AUC 的下降", title="测试集置换重要性（30 次重复）")
    save(fig, "importance")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for key, v in r["models"].items():
        c = r["curves"][key]
        ax.plot(c["recall"], c["precision"], label=v["name"])
    ax.axhline(r["test_positive"] / r["test_n"], color="#AAA", linestyle="--")
    ax.legend()
    ax.set(xlabel="召回率", ylabel="精确率", title="独立测试集 Precision–Recall 曲线",
           xlim=(0, 1), ylim=(0, 1.02)); save(fig, "pr")

    c = r["curves"][key]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(c["calibration_predicted"], c["calibration_observed"], "o-", color=teal, label="极端随机树")
    ax.plot([0, 1], [0, 1], "--", color="#AAA", label="理想校准")
    ax.legend()
    ax.set(xlabel="分箱平均预测分数", ylabel="分箱实际阳性占比",
           title="校准诊断（5 个等频分箱）", xlim=(0, 1), ylim=(0, 1))
    save(fig, "calibration")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    r = json.loads((ROOT / "reports/results.json").read_text(encoding="utf-8"))
    df = display_data(pd.read_csv(ROOT / "data/processed/heart_clean.csv"))
    imp = pd.read_csv(ROOT / "reports/feature_importance.csv")
    figures(df, r, imp)

    stats = []
    for c in NUMERIC:
        a = df.loc[df.target == 0, c]
        b = df.loc[df.target == 1, c]
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        stats.append({"feature": c, "negative_median": float(a.median()),
                      "positive_median": float(b.median()), "p": float(p)})
    order = np.argsort([s["p"] for s in stats]); last = 0
    for rank, idx in enumerate(order):
        last = max(last, min(1, (len(stats) - rank) * stats[idx]["p"]))
        stats[idx]["p_holm"] = last
    pd.DataFrame(stats).to_csv(ROOT / "reports/association_tests.csv", index=False)

    a = rate_table(df, "年龄组")
    b = rate_table(df, "胸痛类型")
    presentation = {"results": r,
        "age_groups": a.assign(年龄组=a["年龄组"].astype(str)).to_dict(orient="records"),
        "chest_pain": b.to_dict(orient="records"),
        "importance": imp.assign(label=imp.feature.map(LABELS)).to_dict(orient="records"),
        "statistics": stats}
    (ROOT / "reports/presentation_data.json").write_text(
        json.dumps(presentation, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Eight build-time figures, association tests and presentation data generated.")


if __name__ == "__main__":
    main()
