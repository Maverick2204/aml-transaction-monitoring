"""Graph features for alerted accounts, built with networkx on a trailing window of transactions."""
import datetime as dt

import networkx as nx
import pandas as pd

WINDOW_DAYS = 3   # laundering patterns in this data (cycles, scatter-gather) span several days
MAX_NEIGHBOURS = 500  # shortcut: hubs expand only their first 500 neighbours (edges sorted, so deterministic) for 2-hop/cycle checks; raise if hub recall matters

GRAPH_FEATURES = ["g_in_deg", "g_out_deg", "g_hop2_in", "g_hop2_out",
                  "g_hop2_in_usd", "g_hop2_out_usd", "g_cycle2", "g_cycle3", "g_scc_size"]


def build_graph(edges: pd.DataFrame) -> nx.DiGraph:
    """edges: src, dst, usd (already summed per pair)."""
    G = nx.DiGraph()
    G.add_weighted_edges_from(edges[["src", "dst", "usd"]].itertuples(index=False), weight="usd")
    return G


def _first(it, n=MAX_NEIGHBOURS):
    out = []
    for x in it:
        if len(out) == n:
            break
        out.append(x)
    return out


def node_features(G: nx.DiGraph, nodes) -> pd.DataFrame:
    scc_size = {}
    for comp in nx.strongly_connected_components(G):
        if len(comp) > 1:  # size 1 means the node is on no cycle
            for n in comp:
                scc_size[n] = len(comp)

    rows = []
    for a in nodes:
        if a not in G:
            rows.append(dict.fromkeys(GRAPH_FEATURES, 0))
            continue
        succ, pred = _first(G.successors(a)), _first(G.predecessors(a))
        succ2 = {w for s in succ for w in _first(G.successors(s))} - {a}
        pred2 = {w for p in pred for w in _first(G.predecessors(p))} - {a}
        pred_set = set(pred)
        rows.append({
            "g_in_deg": G.in_degree(a),
            "g_out_deg": G.out_degree(a),
            "g_hop2_in": len(pred2),
            "g_hop2_out": len(succ2),
            # money flowing into a's senders / out of a's receivers: the 2-hop flow around a
            "g_hop2_in_usd": sum(G.in_degree(p, weight="usd") for p in pred),
            "g_hop2_out_usd": sum(G.out_degree(s, weight="usd") for s in succ),
            "g_cycle2": int(bool(pred_set.intersection(succ))),
            "g_cycle3": int(bool(pred_set & succ2)),
            "g_scc_size": scc_size.get(a, 0),
        })
    return pd.DataFrame(rows, index=list(nodes))


def add_graph_features(con, alerts: pd.DataFrame) -> pd.DataFrame:
    """Per alert day d, build the graph of transactions in [d - WINDOW_DAYS + 1, d] (no look-ahead)."""
    parts = []
    for day, grp in alerts.groupby("day"):
        start = pd.Timestamp(day) - dt.timedelta(days=WINDOW_DAYS - 1)
        edges = con.execute(
            "SELECT src, dst, sum(usd) AS usd FROM txn WHERE day BETWEEN ? AND ? GROUP BY 1, 2 ORDER BY 1, 2",
            [start.date(), pd.Timestamp(day).date()]).df()
        feats = node_features(build_graph(edges), grp["acct"].unique())
        parts.append(grp.join(feats, on="acct"))
        print(f"  graph {pd.Timestamp(day).date()}: {len(edges):,} edges, {len(grp):,} alerts")
    return pd.concat(parts).sort_values("alert_id").reset_index(drop=True)
