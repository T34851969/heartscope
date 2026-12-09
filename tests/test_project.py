"""Regression checks for data leakage, metric integrity and input contracts."""
import json
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score,confusion_matrix
from src.data import ROOT,FEATURES,NUMERIC,validate_features,prepare_data,display_data
from src.charts import overview,exploration,evaluation

@pytest.fixture(scope="module")
def bundle():
    df,q=prepare_data()
    r=json.loads((ROOT/"reports/results.json").read_text(encoding="utf-8"))
    return df,q,r

def test_original_data_integrity(bundle):
    df,q,r=bundle
    manifest=json.loads((ROOT/"data/source_manifest.json").read_text(encoding="utf-8"))
    for name,meta in manifest["files"].items():
        assert hashlib.sha256((ROOT/"data/raw"/name).read_bytes()).hexdigest()==meta["sha256"]
    assert len(df)==303 and q["missing_cells"]==6
    assert df.target.equals((df.num>0).astype(int))

def test_split_and_preprocessing_are_training_only(bundle):
    df,_,r=bundle
    split=pd.read_csv(ROOT/"data/processed/split.csv")
    tr=set(split.loc[split.split=="train","record_id"])
    te=set(split.loc[split.split=="test","record_id"])
    assert not tr&te
    assert tr|te==set(df.record_id)
    assert len(tr)==227 and len(te)==76
    model=joblib.load(ROOT/"models/selected_model.joblib")
    train=df[df.record_id.isin(tr)]
    stats=model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"].statistics_
    np.testing.assert_allclose(stats,train[NUMERIC].median().to_numpy())
    cat_stats=model.named_steps["preprocess"].named_transformers_["category"].named_steps["impute"].statistics_
    from src.data import CATEGORICAL
    np.testing.assert_allclose(cat_stats,[train[c].mode().iloc[0] for c in CATEGORICAL])

def test_saved_metrics_and_predictions_agree(bundle):
    df,_,r=bundle
    p=pd.read_csv(ROOT/"reports/test_predictions.csv")
    key=r["selected_model"]
    assert key==max([k for k in r["models"] if k!="dummy"],key=lambda k:r["models"][k]["cv_auc_mean"])
    model=joblib.load(ROOT/"models/selected_model.joblib")
    x=df.set_index("record_id").loc[p.record_id,FEATURES]
    np.testing.assert_allclose(model.predict_proba(x)[:,1],p[key])
    assert roc_auc_score(p.target,p[key])==pytest.approx(r["models"][key]["test"]["roc_auc"])
    assert confusion_matrix(p.target,p[key]>=.5).tolist()==r["models"][key]["test"]["confusion_matrix"]

@pytest.mark.parametrize("column,value",[("age",-1),("cp",0),("thal",2),("sex",3),("chol",float("inf")),("age","bad"),("age",None)])
def test_reject_bad_inputs(bundle,column,value):
    df,_,_=bundle
    x=df.head(1)[FEATURES].astype(object)
    x.loc[0,column]=value
    with pytest.raises(ValueError):validate_features(x)

def test_allowed_missing_and_empty_input(bundle):
    df,_,_=bundle
    x=df.head(1)[FEATURES].copy();x.loc[0,["ca","thal"]]=np.nan
    assert validate_features(x)[["ca","thal"]].isna().all().all()
    with pytest.raises(ValueError):validate_features(x.iloc[:0])
    with pytest.raises(ValueError):validate_features(x.drop(columns="cp"))

def test_twenty_charts_and_single_record_filter(bundle):
    df,_,r=bundle
    p=pd.read_csv(ROOT/"reports/test_predictions.csv")
    imp=pd.read_csv(ROOT/"reports/feature_importance.csv")
    charts={**overview(display_data(df)),**exploration(display_data(df)),**evaluation(r,p,imp,r["selected_model"])}
    assert set(charts)==set(range(1,21))
    for i,f in charts.items():
        assert f.layout.meta["chart_id"]==i
        assert len(f.data)>0
        f.to_json()
    assert len(exploration(display_data(df.head(1))))==8
