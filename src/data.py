"""Data contracts shared by acquisition, training and the interactive system."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
LABELS = {"age": "年龄", "sex": "性别", "cp": "胸痛类型", "trestbps": "静息收缩压", "chol": "血清胆固醇", "fbs": "空腹血糖升高", "restecg": "静息心电图", "thalach": "最大心率", "exang": "运动诱发心绞痛", "oldpeak": "ST 段压低", "slope": "ST 段斜率", "ca": "显影血管数", "thal": "铊负荷试验"}
CHOICES = {
    "sex": {0: "女性", 1: "男性"},
    "cp": {1: "典型心绞痛", 2: "非典型心绞痛", 3: "非心绞痛性疼痛", 4: "无症状"},
    "fbs": {0: "≤120 mg/dL", 1: ">120 mg/dL"},
    "restecg": {0: "正常", 1: "ST-T 异常", 2: "左心室肥大"},
    "exang": {0: "否", 1: "是"},
    "slope": {1: "上升", 2: "平坦", 3: "下降"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "正常", 6: "固定缺损", 7: "可逆缺损"},
}
# Permissible demonstration inputs, wider than the observed training range.
BOUNDS = {"age": (18, 100), "trestbps": (60, 260), "chol": (80, 700), "thalach": (50, 240), "oldpeak": (0, 10)}

def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject malformed batch inputs before prediction; missing ca/thal are allowed."""
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError("缺少字段：" + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("数据表没有记录。")
    x = frame[FEATURES].copy()
    for col in FEATURES:
        original = x[col]
        x[col] = pd.to_numeric(original, errors="coerce")
        if (original.notna() & x[col].isna()).any():
            raise ValueError(f"{col} 包含无法解析的数值。")
        if np.isinf(x[col]).any():
            raise ValueError(f"{col} 包含无穷值。")
        if col not in ("ca", "thal") and x[col].isna().any():
            raise ValueError(f"{col} 不能为空。仅 ca、thal 可留空。")
        observed = x[col].dropna()
        if col in CHOICES and not observed.isin(CHOICES[col]).all():
            raise ValueError(f"{col} 必须使用编码 {list(CHOICES[col])}。")
        if col in BOUNDS and not observed.between(*BOUNDS[col]).all():
            raise ValueError(f"{col} 必须在 {BOUNDS[col]} 范围内。")
    return x.astype(float)

def read_raw() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data/raw/processed.cleveland.data", header=None, names=FEATURES + ["num"], na_values="?")
    validate_features(df)
    if df["num"].isna().any() or not df["num"].isin(range(5)).all():
        raise ValueError("原始标签必须为 0~4，且不能为空。")
    return df

def prepare_data() -> tuple[pd.DataFrame, dict]:
    raw = read_raw()
    duplicates = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()
    # Stable record numbers refer to the original file's row, not patient identity.
    df.insert(0, "record_id", df.index + 1)
    df["target"] = (df["num"] > 0).astype(int)
    quality = {"raw_rows": len(raw), "clean_rows": len(df), "duplicate_rows_removed": duplicates,
               "missing_cells": int(raw[FEATURES].isna().sum().sum()),
               "rows_with_missing": int(raw[FEATURES].isna().any(axis=1).sum()),
               "missing_by_column": raw[FEATURES].isna().sum().astype(int).to_dict(),
               "positive": int(df.target.sum()), "negative": int((df.target == 0).sum()),
               "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC}}
    return df.reset_index(drop=True), quality

def display_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["诊断标签"] = df.target.map({0: "阴性", 1: "阳性"})
    df["性别"] = df.sex.map(CHOICES["sex"])
    df["年龄组"] = pd.cut(df.age, [0, 39, 49, 59, 69, 100], labels=["<40", "40–49", "50–59", "60–69", "≥70"])
    for c in ("cp", "exang", "thal"):
        df[LABELS[c]] = df[c].map(CHOICES[c]).fillna("缺失")
    return df
