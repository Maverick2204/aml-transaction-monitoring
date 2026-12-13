"""End-to-end run: load -> SQL rules -> graph features -> LightGBM ranking -> alert queue + Power BI exports.

    python -m aml.pipeline [--csv data/raw/HI-Small_Trans.csv]
"""
import argparse
import json
import pathlib
import time

import duckdb
import numpy as np
import pandas as pd

from aml.graph_features import add_graph_features
from aml.ranking import FEATURES, LABEL, RULES, evaluate, explain, iforest_score, rules_score, train_lgbm

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
TEST_START = pd.Timestamp("2022-09-07")  # train on Sept 1-6, test on Sept 7-10
LAST_DAY = "2022-09-10"


def run_sql(con, name: str, **params):
    sql = (ROOT / "sql" / name).read_text()
    for k, v in params.items():
        sql = sql.replace("{" + k + "}", str(v))
    con.execute(sql)


def build_alerts(con, csv: str) -> pd.DataFrame:
    run_sql(con, "01_load.sql", csv=csv)
    run_sql(con, "02_rules.sql", last_day=LAST_DAY)
    return con.execute("SELECT * FROM alerts").df()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data/raw/HI-Small_Trans.csv"))
    ap.add_argument("--db", default=str(ROOT / "data/aml.duckdb"))
    args = ap.parse_args()
    if not pathlib.Path(args.csv).exists():
        raise SystemExit(f"{args.csv} not found - see README 'Data' to download HI-Small_Trans.csv")
    OUT.mkdir(exist_ok=True)
    t0 = time.time()

    con = duckdb.connect(args.db)
    alerts = build_alerts(con, args.csv)
    n_tx, n_ml = con.execute("SELECT count(*), sum(is_laundering) FROM tx_raw").fetchone()
    n_acct_days, n_ml_days = con.execute("SELECT count(*), sum(is_laundering) FROM acct_day").fetchone()
    print(f"{n_tx:,} transactions -> {len(alerts):,} rule alerts ({time.time() - t0:.0f}s)")

    alerts = add_graph_features(con, alerts)
    alerts["day"] = pd.to_datetime(alerts["day"])
    train, test = alerts[alerts.day < TEST_START].copy(), alerts[alerts.day >= TEST_START].copy()

    model = train_lgbm(train)
    test["rules_score"] = rules_score(test)
    test["model_score"] = model.predict_proba(test[FEATURES].astype(float))[:, 1]
    test["iforest_score"] = iforest_score(train, test)
    metrics = evaluate(test[LABEL], {
        "rules_only": test["rules_score"].to_numpy(),
        "isolation_forest": test["iforest_score"].to_numpy(),
        "lightgbm": test["model_score"].to_numpy(),
    })
    r, m = metrics["rules_only"], metrics["lightgbm"]
    summary = {
        "transactions": int(n_tx), "laundering_transactions": int(n_ml),
        "account_days_monitored": int(n_acct_days), "laundering_account_days": int(n_ml_days),
        "rule_alerts_total": len(alerts),
        "rule_recall_of_laundering_account_days": float(alerts[LABEL].sum() / n_ml_days),
        "train_alerts": len(train), "test_alerts": len(test), "test_true_alerts": int(test[LABEL].sum()),
        "false_alerts_cut_in_top100_pct": 100 * (1 - (1 - m["precision@100"]) / (1 - r["precision@100"])),
        "false_alerts_cut_at_80pct_recall_pct": 100 * (1 - m["false_alerts_for_80pct_recall"] / r["false_alerts_for_80pct_recall"]),
        "metrics_test_period": metrics,
        "lightgbm_top_features_by_gain": dict(sorted(
            zip(FEATURES, model.booster_.feature_importance("gain").round(1).tolist()), key=lambda kv: -kv[1])[:10]),
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))

    # Alert queue: test-period alerts in model order, each with what fired and why it ranks high.
    test = test.sort_values("model_score", ascending=False)
    test["rank"] = np.arange(1, len(test) + 1)
    test["rules_rank"] = test["rules_score"].rank(ascending=False, method="first").astype(int)
    test["rules_fired"] = test[RULES].apply(lambda row: ", ".join(c[2:] for c in RULES if row[c]), axis=1)
    test["top_features"] = explain(model, test)
    queue_cols = ["rank", "alert_id", "day", "acct", "rules_fired", "top_features", "model_score",
                  "rules_rank", "in_usd", "out_usd", "in_cpty", "out_cpty", LABEL]
    test[queue_cols].to_csv(OUT / "alert_queue.csv", index=False, float_format="%.4f")

    # Power BI: one row per alert x pattern that fired, so volume/trend can be sliced by pattern.
    alerts["split"] = np.where(alerts.day < TEST_START, "train", "test")
    long = alerts.melt(id_vars=["alert_id", "day", "split", LABEL], value_vars=RULES, var_name="pattern")
    long = long[long.value].assign(pattern=lambda d: d.pattern.str[2:])
    (long.groupby(["day", "pattern", "split"])
         .agg(alerts=("alert_id", "count"), true_alerts=(LABEL, "sum")).reset_index()
         .to_csv(OUT / "alerts_by_pattern_daily.csv", index=False, date_format="%Y-%m-%d"))

    print(json.dumps({k: v for k, v in summary.items() if k != "lightgbm_top_features_by_gain"}, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
