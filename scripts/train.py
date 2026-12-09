"""Deterministic split, training-only model selection, held-out evaluation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import hashlib
import platform
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix,
    roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from src.data import ROOT, NUMERIC, CATEGORICAL, FEATURES, CHOICES, prepare_data

SEED = 42

def make_pipeline(estimator):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    category = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(categories=[list(CHOICES[c]) for c in CATEGORICAL], handle_unknown="ignore", sparse_output=False))])
    return Pipeline([("preprocess", ColumnTransformer([("numeric", numeric, NUMERIC), ("category", category, CATEGORICAL)])), ("model", estimator)])

def metrics(y, prob, threshold=0.5):
    pred = prob >= threshold
    return {"roc_auc": float(roc_auc_score(y, prob)), "average_precision": float(average_precision_score(y, prob)),
        "accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)),
        "brier": float(brier_score_loss(y, prob)), "confusion_matrix": confusion_matrix(y, pred, labels=[0,1]).tolist()}

def bootstrap_auc(y, prob):
    rng = np.random.default_rng(SEED)
    values = []
    y = np.asarray(y)
    for _ in range(1000):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], prob[idx]))
    return np.quantile(values, [0.025, 0.975]).tolist()

def main():
    for name in ("data/processed", "models", "reports/figures"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    df, quality = prepare_data()
    df.to_csv(ROOT / "data/processed/heart_clean.csv", index=False)
    X, y = df[FEATURES], df.target
    train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.25, stratify=y, random_state=SEED)
    Xtr, Xte, ytr, yte = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
    estimators = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=3, random_state=SEED, n_jobs=1),
        "extra_trees": ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=SEED, n_jobs=1),
    }
    names = {"dummy": "先验基线", "logistic": "逻辑回归", "random_forest": "随机森林", "extra_trees": "极端随机树"}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = {}, {}
    # Model selection is decided without consulting any held-out labels or scores.
    for key, estimator in estimators.items():
        pipeline = make_pipeline(estimator)
        scores = cross_validate(pipeline, Xtr, ytr, cv=cv, scoring={"auc": "roc_auc", "ap": "average_precision", "accuracy": "accuracy"}, n_jobs=1)
        results[key] = {"name": names[key], "cv_auc_mean": float(scores["test_auc"].mean()),
            "cv_auc_std": float(scores["test_auc"].std(ddof=1)), "cv_auc_folds": scores["test_auc"].tolist(),
            "cv_ap_mean": float(scores["test_ap"].mean()), "cv_accuracy_mean": float(scores["test_accuracy"].mean())}
        fitted[key] = clone(pipeline).fit(Xtr, ytr)
    selected = max((k for k in estimators if k != "dummy"), key=lambda k: results[k]["cv_auc_mean"])
    predictions = pd.DataFrame({"record_id": df.iloc[test_idx].record_id.to_numpy(), "target": yte.to_numpy()})
    curves = {}
    for key, model in fitted.items():
        prob = model.predict_proba(Xte)[:,1]
        predictions[key] = prob
        results[key]["test"] = metrics(yte, prob)
        results[key]["test_auc_ci95"] = bootstrap_auc(yte, prob)
        fpr, tpr, _ = roc_curve(yte, prob)
        precision, recall, _ = precision_recall_curve(yte, prob)
        frac, mean = calibration_curve(yte, prob, n_bins=5, strategy="quantile")
        curves[key] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "precision": precision.tolist(), "recall": recall.tolist(),
                       "calibration_observed": frac.tolist(), "calibration_predicted": mean.tolist()}
    best = fitted[selected]
    importance = permutation_importance(best, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=SEED, n_jobs=1)
    pd.DataFrame({"feature": FEATURES, "importance": importance.importances_mean, "std": importance.importances_std}).sort_values("importance", ascending=False).to_csv(ROOT / "reports/feature_importance.csv", index=False)
    predictions.to_csv(ROOT / "reports/test_predictions.csv", index=False)
    split = df[["record_id"]].copy()
    split["split"] = "train"
    split.loc[test_idx, "split"] = "test"
    split.to_csv(ROOT / "data/processed/split.csv", index=False)
    df.iloc[test_idx].head(5)[FEATURES].to_csv(ROOT / "data/prediction_template.csv", index=False)
    joblib.dump(best, ROOT / "models/selected_model.joblib")
    bundle = {"seed": SEED, "selected_model": selected, "selection_rule": "highest mean 5-fold training ROC-AUC",
        "threshold": 0.5, "train_n": len(train_idx), "test_n": len(test_idx), "train_positive": int(ytr.sum()), "test_positive": int(yte.sum()),
        "quality": quality, "models": results, "curves": curves,
        "python_version": platform.python_version(), "sklearn_version": sklearn.__version__,
        "raw_sha256": hashlib.sha256((ROOT / "data/raw/processed.cleveland.data").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((ROOT / "models/selected_model.joblib").read_bytes()).hexdigest()}
    (ROOT / "reports/results.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"selected": selected, "quality": quality, "models": {k: {"cv_auc": v["cv_auc_mean"], "test": v["test"]} for k,v in results.items()}}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
