import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, log_loss


@st.cache_resource(show_spinner="Training next-pitch prediction model...", max_entries=1)
def train_pitch_model(cache_key: str, df: pd.DataFrame):
    import lightgbm as lgb
    from src.data_loaders import _release_memory

    if df.empty:
        return None

    model_df = df.copy()
    if len(model_df) > 40000:
        model_df = model_df.iloc[-40000:].copy()

    pitch_counts = model_df["pitch_name"].value_counts()
    min_class_n = max(15, int(len(model_df) * 0.01))
    valid_pitches = pitch_counts[pitch_counts >= min_class_n].index.tolist()
    model_df = model_df[model_df["pitch_name"].isin(valid_pitches)].copy()

    if len(valid_pitches) < 2 or len(model_df) < 80:
        return None

    if not {"r1", "r2", "r3"}.issubset(model_df.columns):
        model_df["r1"] = model_df["on_1b"].notna().astype(int)
        model_df["r2"] = model_df["on_2b"].notna().astype(int)
        model_df["r3"] = model_df["on_3b"].notna().astype(int)

    cat_cols = ["stand", "tto", "opp_team", "prev_pitch", "prev_height", "prev_result"]
    num_cols = ["balls", "strikes", "outs_when_up", "r1", "r2", "r3", "pitch_number"]
    feature_cols = cat_cols + num_cols

    categories = {}
    for col in cat_cols:
        model_df[col] = model_df[col].astype(object).fillna("Unknown").astype(str).astype("category")
        categories[col] = model_df[col].cat.categories.tolist()

    for col in num_cols:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce").fillna(0)

    classes = sorted(model_df["pitch_name"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    model_df["target"] = model_df["pitch_name"].map(class_to_idx)

    split_idx = int(len(model_df) * 0.80)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(classes),
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=20,
        subsample_for_bin=5000,
        n_jobs=2,
        random_state=42,
        verbose=-1,
    )
    clf.fit(train_df[feature_cols], train_df["target"])

    probs = clf.predict_proba(test_df[feature_cols])
    preds = probs.argmax(axis=1)
    y_test = test_df["target"].values

    top1 = accuracy_score(y_test, preds) * 100
    top2 = np.mean([y in np.argsort(p)[-2:] for y, p in zip(y_test, probs)]) * 100
    ll = log_loss(y_test, probs, labels=list(range(len(classes))))
    naive_acc = (y_test == train_df["target"].mode()[0]).mean() * 100
    test_n = len(test_df)

    del model_df, train_df, test_df, probs, preds, y_test
    _release_memory()

    return {
        "clf": clf,
        "classes": classes,
        "cat_cols": cat_cols,
        "categories": categories,
        "metrics": {
            "test_n": test_n,
            "naive_acc": naive_acc,
            "top1": top1,
            "top2": top2,
            "log_loss": ll,
        },
    }


def predict_situation_probs(model_bundle: dict, situation: dict) -> pd.Series:
    """Predict next-pitch probabilities (%) for a single situation dict."""
    row = pd.DataFrame([situation])
    for col in model_bundle["cat_cols"]:
        row[col] = pd.Categorical(row[col], categories=model_bundle["categories"][col])
    probs = model_bundle["clf"].predict_proba(row)[0] * 100.0
    return pd.Series(probs, index=model_bundle["classes"]).sort_values(ascending=False)
