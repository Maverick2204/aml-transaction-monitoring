"""Alert ranking (rules-only baseline, Isolation Forest, LightGBM) and evaluation."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from aml.graph_features import GRAPH_FEATURES

RULES = ["r_structuring", "r_rapid_movement", "r_fan_in", "r_fan_out"]
ACCT_FEATURES = ["out_n", "in_n", "out_usd", "in_usd", "out_cpty", "in_cpty", "struct_n", "max_usd",
                 "ach_share", "cash_share", "btc_share", "cross_bank_share", "round_share", "n_currencies"]
FEATURES = RULES + ACCT_FEATURES + GRAPH_FEATURES
LABEL = "is_laundering"


def rules_score(df: pd.DataFrame) -> np.ndarray:
    """Rules-only queue: more rules fired first, then larger money moved."""
    return df[RULES].sum(axis=1).to_numpy() * 1e12 + (df["in_usd"] + df["out_usd"]).to_numpy()


def train_lgbm(train: pd.DataFrame) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                               min_child_samples=50, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=42, verbose=-1,
                               deterministic=True, force_row_wise=True)  # reproducible metrics
    return model.fit(train[FEATURES].astype(float), train[LABEL])


def iforest_score(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    iso = IsolationForest(n_estimators=200, random_state=42).fit(train[FEATURES].astype(float))
    return -iso.score_samples(test[FEATURES].astype(float))  # higher = more anomalous


def precision_at_k(y: np.ndarray, score: np.ndarray, k: int) -> float:
    # stable sort so ties keep input order, deterministically
    top = np.argsort(-score, kind="stable")[:k]
    return float(np.asarray(y)[top].mean())


def alerts_to_recall(y: np.ndarray, score: np.ndarray, recall: float) -> int:
    """How many alerts an investigator must work, top-down, to catch `recall` of all true positives."""
    hits = np.cumsum(np.asarray(y)[np.argsort(-score, kind="stable")])
    return int(np.searchsorted(hits, recall * hits[-1]) + 1)


def evaluate(y, scores: dict, ks=(100, 500, 1000)) -> dict:
    y = np.asarray(y)
    out = {}
    for name, s in scores.items():
        m = {f"precision@{k}": precision_at_k(y, s, k) for k in ks}
        m["average_precision"] = float(average_precision_score(y, s))
        n80 = alerts_to_recall(y, s, 0.8)
        m["alerts_for_80pct_recall"] = n80
        m["false_alerts_for_80pct_recall"] = n80 - int(np.ceil(0.8 * y.sum()))
        out[name] = m
    return out


def explain(model: lgb.LGBMClassifier, df: pd.DataFrame, top_n: int = 3) -> list:
    """Top features pushing each alert's score up, from LightGBM's built-in SHAP contributions."""
    contrib = model.predict(df[FEATURES].astype(float), pred_contrib=True)[:, :-1]  # last col = bias
    reasons = []
    for i, row in enumerate(contrib):
        idx = [j for j in np.argsort(-row)[:top_n] if row[j] > 0]
        reasons.append("; ".join(f"{FEATURES[j]}={df[FEATURES[j]].iat[i]:.4g} (+{row[j]:.2f})" for j in idx))
    return reasons
