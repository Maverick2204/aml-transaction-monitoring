"""Self-checks on a tiny planted dataset. Run: python -m pytest tests  (or python -m tests.test_pipeline)"""
import tempfile

import duckdb
import numpy as np
import pandas as pd

from aml.graph_features import build_graph, node_features
from aml.pipeline import build_alerts
from aml.ranking import alerts_to_recall, precision_at_k

HEADER = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering\n"


def _row(src, dst, usd, hour=10, fmt="ACH", y=0):
    return f"2022/09/01 {hour:02d}:00,001,{src},001,{dst},{usd},US Dollar,{usd},US Dollar,{fmt},{y}\n"


def _alerts():
    rows = [_row("STRUCT", f"R{i}", 9500, y=1) for i in range(3)]          # structuring
    rows += [_row("SRC", "MULE", 5000), _row("MULE", "DST", 4800, hour=12)]  # rapid in-out
    rows += [_row(f"S{i}", "GATHER", 100) for i in range(3)]               # fan-in
    rows += [_row("SCATTER", f"T{i}", 100) for i in range(5)]              # fan-out
    rows += [_row("NORMAL", "SHOP", 100)]
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write(HEADER + "".join(rows))
    return build_alerts(duckdb.connect(), f.name).set_index("acct")


def test_each_rule_fires_only_on_its_pattern():
    a = _alerts()
    assert a.loc["001_STRUCT", "r_structuring"] and a.loc["001_STRUCT", "is_laundering"] == 1
    assert a.loc["001_MULE", "r_rapid_movement"]
    assert a.loc["001_GATHER", "r_fan_in"]
    assert a.loc["001_SCATTER", "r_fan_out"]
    assert "001_NORMAL" not in a.index and "001_SHOP" not in a.index
    assert len(a) == 4, a.index.tolist()


def test_graph_cycles_and_two_hop():
    G = build_graph(pd.DataFrame({"src": ["a", "b", "c", "x"], "dst": ["b", "c", "a", "a"], "usd": [1.0, 2.0, 3.0, 4.0]}))
    f = node_features(G, ["a", "x"])
    assert f.loc["a", "g_cycle3"] == 1 and f.loc["a", "g_cycle2"] == 0 and f.loc["a", "g_scc_size"] == 3
    assert f.loc["a", "g_hop2_out"] == 1 and f.loc["a", "g_hop2_out_usd"] == 2.0  # a->b->c
    assert f.loc["x", "g_scc_size"] == 0


def test_ranking_metrics():
    y, s = np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])
    assert precision_at_k(y, s, 2) == 0.5
    assert alerts_to_recall(y, s, 1.0) == 3 and alerts_to_recall(y, s, 0.5) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
