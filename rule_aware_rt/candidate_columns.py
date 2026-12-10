"""Extra columns on the `candidates` table that act before the model (sheet rows E11 and E18).

E11, view key `anchor_columns: true`: where a candidate sits relative to its issue's top-10 TF-IDF hits (the
"anchors": candidates with text_rank <= 10). Three columns, computed from the code graph as it stood when the issue
was filed; no label is read:
    anchor_hops            call-graph hops to the nearest OTHER top-10 hit (1..MAX_HOPS; MAX_HOPS + 1 = none
                           within MAX_HOPS). Shortest path by message passing over the undirected call graph.
    anchor_same_file       number of OTHER top-10 hits in the same file (by file path). The sheet says "file or
                           class"; a class lives in one file, so sharing a class implies sharing the file and the
                           count is the same.
    anchor_best_neighbour  largest text_score among the candidate's call-graph neighbours (one hop) that are on the
                           issue's shortlist (0 when none). Functions off the shortlist have no text score.

E18, view key `past_fixes: true`: one column
    past_fixes             number of earlier TRAINING issues whose fix changed this function's lineage (an ancestor
                           version, through previous_version_id) and whose fix was already done when this issue was
                           filed. A fix's time is when the changed versions ended (function_end.valid_to: the fix
                           commit), so "done before the issue was filed" means fix time <= issue time. That fix time
                           is always after the earlier issue's own time, so later issues can never count, and the
                           issue itself is excluded by id. Only training-split gold (tasks/issue-functions/train.parquet)
                           is read, for every issue, including validation and test issues.

The control for either (view key `column_shuffle_seed: <int>`): the new columns' values permuted within each issue,
the rows of one candidate kept together, so every issue keeps the same multiset of values but they land on random
candidates.

PyG: the call graph of each issue is an `edge_index`; `HopDistance` (a MessagePassing layer, aggr="min") runs
Bellman-Ford style rounds, one channel per anchor, to get hop distances; `NeighbourMax` (aggr="max") gives the best
neighbour's text score; `to_undirected` makes the call edges two-way. A numpy path gives the same numbers when PyG is
missing (the tests check both).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANCHOR_COLUMNS = ("anchor_hops", "anchor_same_file", "anchor_best_neighbour")
PAST_FIX_COLUMNS = ("past_fixes",)
MAX_HOPS = 3
TOP_K = 10

try:
    import torch
    from torch_geometric.nn import MessagePassing
    from torch_geometric.utils import to_undirected

    class HopDistance(MessagePassing):
        """One shortest-path round: d_i <- min(d_i, min over neighbours j of d_j + 1), per channel (aggr="min")."""

        def __init__(self):
            super().__init__(aggr="min")

        def forward(self, dist, edge_index):
            msg = self.propagate(edge_index, x=dist, size=(dist.size(0), dist.size(0)))
            # PyG fills a node that receives no message with 0; such a node must keep its own distance
            has_in = torch.zeros(dist.size(0), dtype=torch.bool)
            has_in[edge_index[1]] = True
            msg[~has_in] = float("inf")
            return torch.minimum(dist, msg)

        def message(self, x_j):
            return x_j + 1.0

    class NeighbourMax(MessagePassing):
        """The largest neighbour value (aggr="max"); a node with no neighbour gets 0 (PyG's fill value)."""

        def __init__(self):
            super().__init__(aggr="max")

        def forward(self, x, edge_index):
            return self.propagate(edge_index, x=x, size=(x.size(0), x.size(0)))

    HAVE_PYG = True
except ImportError:   # pragma: no cover
    HAVE_PYG = False


# ----------------------------------------------------------------------------------------------- E11: anchor columns

def _hops_numpy(n, sources, edge_index, max_hops):
    """[n, len(sources)] hop distances (inf beyond max_hops), undirected edges."""
    s, t = np.concatenate([edge_index[0], edge_index[1]]), np.concatenate([edge_index[1], edge_index[0]])
    dist = np.full((n, len(sources)), np.inf)
    dist[sources, np.arange(len(sources))] = 0.0
    for _ in range(max_hops):
        msg = np.full_like(dist, np.inf)
        np.minimum.at(msg, t, dist[s] + 1.0)
        dist = np.minimum(dist, msg)
    return dist


def _hops_pyg(n, sources, edge_index, max_hops):
    ei = to_undirected(torch.from_numpy(edge_index), num_nodes=n)
    dist = torch.full((n, len(sources)), float("inf"), dtype=torch.float64)
    dist[torch.as_tensor(sources), torch.arange(len(sources))] = 0.0
    layer = HopDistance()
    for _ in range(max_hops):
        dist = layer(dist, ei)
    return dist.numpy()


def _neighbour_max_numpy(n, values, edge_index):
    s, t = np.concatenate([edge_index[0], edge_index[1]]), np.concatenate([edge_index[1], edge_index[0]])
    out = np.zeros(n)
    np.maximum.at(out, t, values[s])
    return out


def _neighbour_max_pyg(n, values, edge_index):
    ei = to_undirected(torch.from_numpy(edge_index), num_nodes=n)
    out = NeighbourMax()(torch.tensor(values, dtype=torch.float64).unsqueeze(1), ei).squeeze(1).numpy()
    return np.maximum(out, 0.0)   # aggr="max" fills nodes without neighbours with 0; text scores are >= 0


def anchor_columns(candidates: pd.DataFrame, functions: pd.DataFrame, calls: pd.DataFrame,
                   max_hops: int = MAX_HOPS, top_k: int = TOP_K, use_pyg: bool | None = None) -> pd.DataFrame:
    """The three ANCHOR_COLUMNS for every row of `candidates` (its row order).

    candidates: issue_id, function_id, text_score, text_rank (1 = best), time (the issue's time).
    functions: function_id, path (the file's path), valid_from, valid_to (version lifetime; valid_to may be NaT).
    calls: caller_id, callee_id, time. A call counts for an issue when it was there at the issue's time and both
    function versions were alive then."""
    use_pyg = HAVE_PYG if use_pyg is None else use_pyg
    if use_pyg and not HAVE_PYG:
        raise ImportError("torch_geometric is not installed")
    hops_fn, nmax_fn = (_hops_pyg, _neighbour_max_pyg) if use_pyg else (_hops_numpy, _neighbour_max_numpy)
    fn = functions.set_index("function_id")
    far = np.datetime64("2262-01-01")
    vf = fn.valid_from.to_numpy("datetime64[us]")
    vt = fn.valid_to.fillna(pd.Timestamp(far)).to_numpy("datetime64[us]")
    pos_of = pd.Series(np.arange(len(fn)), index=fn.index)
    c_src = pos_of.reindex(calls.caller_id.astype("int64")).to_numpy()
    c_dst = pos_of.reindex(calls.callee_id.astype("int64")).to_numpy()
    ok = ~(np.isnan(c_src) | np.isnan(c_dst))
    c_src, c_dst = c_src[ok].astype(np.int64), c_dst[ok].astype(np.int64)
    c_time = calls.time.to_numpy("datetime64[us]")[ok]
    path = fn.path.astype(object).to_numpy()

    out = np.zeros((len(candidates), 3))
    for _, rows in candidates.groupby("issue_id", sort=False).indices.items():
        sub = candidates.iloc[rows]
        t = np.datetime64(sub.time.iloc[0], "us")
        alive = (vf[c_src] <= t) & (vt[c_src] > t) & (vf[c_dst] <= t) & (vt[c_dst] > t) & (c_time <= t)
        es, ed = c_src[alive], c_dst[alive]
        cand_pos = pos_of.reindex(sub.function_id.astype("int64")).to_numpy()
        if np.isnan(cand_pos).any():
            raise ValueError("a candidate function is missing from the functions table")
        cand_pos = cand_pos.astype(np.int64)
        nodes, inv = np.unique(np.concatenate([cand_pos, es, ed]), return_inverse=True)   # compact node ids
        k = len(cand_pos)
        local = inv[:k]
        edge_index = np.stack([inv[k:k + len(es)], inv[k + len(es):]]).astype(np.int64)
        n = len(nodes)
        is_anchor = sub.text_rank.to_numpy() <= top_k
        anchors = np.flatnonzero(is_anchor)
        # anchor_hops: distance to the nearest anchor other than the candidate itself
        if len(anchors):
            dist = hops_fn(n, local[anchors], edge_index, max_hops)[local]          # [k, n_anchors]
            dist[anchors, np.arange(len(anchors))] = np.inf                          # not itself
            hops = dist.min(axis=1)
        else:
            hops = np.full(k, np.inf)
        out[rows, 0] = np.where(np.isfinite(hops), hops, max_hops + 1)
        # anchor_same_file: other anchors with the same file path
        p = path[cand_pos]
        anchor_paths = pd.Series(p[anchors]).value_counts()
        same = pd.Series(p).map(anchor_paths).fillna(0).to_numpy() - is_anchor
        out[rows, 1] = same
        # anchor_best_neighbour: best text score among shortlisted call neighbours
        score = np.zeros(n)
        score[local] = sub.text_score.to_numpy("float64")
        out[rows, 2] = nmax_fn(n, score, edge_index)[local]
    return pd.DataFrame(out, columns=list(ANCHOR_COLUMNS), index=candidates.index)


# ----------------------------------------------------------------------------------------------- E18: past fixes

def lineage_roots(functions: pd.DataFrame) -> pd.Series:
    """function_id -> the first version of its lineage (follow previous_version_id to the end), by pointer jumping."""
    ids = functions.function_id.to_numpy("int64")
    pos = pd.Series(np.arange(len(ids)), index=ids)
    prev = pos.reindex(functions.previous_version_id.astype("Float64").fillna(-1).astype("int64")).to_numpy()
    parent = np.where(np.isnan(prev), np.arange(len(ids)), prev).astype(np.int64)
    while True:
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt
    return pd.Series(ids[parent], index=ids)


def past_fixes(candidates: pd.DataFrame, functions: pd.DataFrame, train_gold: pd.DataFrame,
               issue_time: pd.Series) -> pd.Series:
    """past_fixes for every row of `candidates` (its row order).

    candidates: issue_id, function_id, time. functions: function_id, previous_version_id, valid_to.
    train_gold: issue_id, function_id (one row per changed function of a TRAINING issue; only these labels are read).
    issue_time: issue_id -> time, for the training issues."""
    if train_gold.empty:
        return pd.Series(np.zeros(len(candidates)), index=candidates.index, name="past_fixes")
    roots = lineage_roots(functions)
    valid_to = functions.set_index("function_id").valid_to
    g = train_gold[["issue_id", "function_id"]].astype("int64").drop_duplicates()
    g = g.assign(root=g.function_id.map(roots), end=g.function_id.map(valid_to),
                 filed=g.issue_id.map(issue_time))
    if g.root.isna().any():
        raise ValueError("a gold function is missing from the functions table")
    # a fix is done when its last changed version ended; a gold version that never ended has no fix time: dropped
    fix_time = g.groupby("issue_id").end.max()
    g = g.assign(fixed=g.issue_id.map(fix_time)).dropna(subset=["fixed"])
    g = g[g.fixed > g.filed]   # a fix always comes after its issue; anything else is a data error, not history
    fixes = g[["issue_id", "root", "fixed"]].drop_duplicates()
    c = pd.DataFrame({"row": np.arange(len(candidates)), "issue_id": candidates.issue_id.to_numpy("int64"),
                      "root": candidates.function_id.astype("int64").map(roots).to_numpy(),
                      "time": candidates.time.to_numpy()})
    m = c.merge(fixes, on="root", suffixes=("", "_past"))
    m = m[(m.fixed <= m.time) & (m.issue_id_past != m.issue_id)]
    counts = m.groupby("row").issue_id_past.nunique()
    return pd.Series(counts.reindex(np.arange(len(candidates)), fill_value=0).to_numpy("float64"),
                     index=candidates.index, name="past_fixes")


# ----------------------------------------------------------------------------------------------- control

def shuffle_within_issue(cols: pd.DataFrame, issue_id, seed: int) -> pd.DataFrame:
    """The rows of `cols` permuted within each issue (one candidate's values stay together)."""
    rng = np.random.default_rng(seed)
    issue = np.asarray(issue_id)
    order = np.arange(len(cols))
    for _, idx in pd.Series(np.arange(len(cols))).groupby(issue, sort=True).indices.items():
        order[idx] = idx[rng.permutation(len(idx))]
    return pd.DataFrame(cols.to_numpy()[order], columns=cols.columns, index=cols.index)


# ----------------------------------------------------------------------------------------------- one export folder

def add_candidate_columns(folder, view: dict) -> dict:
    """Add the view's E11 / E18 columns to `<folder>/db/candidates.parquet` in place. Returns counts to print.

    Reads db/candidates, db/functions (no code), function_end, db/calls, db/files, db/issues and, for past_fixes
    only, tasks/issue-functions/train.parquet (training gold). Never reads validation or test labels."""
    from pathlib import Path
    d = Path(folder)
    cands = pd.read_parquet(d / "db" / "candidates.parquet")
    clash = (set(ANCHOR_COLUMNS) | set(PAST_FIX_COLUMNS)) & set(cands.columns)
    if clash:
        raise ValueError(f"candidates already has {sorted(clash)}")
    fn = pd.read_parquet(d / "db" / "functions.parquet",
                         columns=["function_id", "file_id", "valid_from", "previous_version_id"])
    fn = fn.merge(pd.read_parquet(d / "function_end.parquet"), on="function_id", how="left")
    new = []
    if view.get("anchor_columns"):
        files = pd.read_parquet(d / "db" / "files.parquet", columns=["file_id", "path"])
        fn_p = fn.merge(files, on="file_id", how="left")
        new.append(anchor_columns(cands, fn_p, pd.read_parquet(d / "db" / "calls.parquet")))
    if view.get("past_fixes"):
        gold = pd.read_parquet(d / "tasks" / "issue-functions" / "train.parquet").explode("function_id")
        times = pd.read_parquet(d / "db" / "issues.parquet", columns=["issue_id", "time"]).set_index("issue_id").time
        new.append(past_fixes(cands, fn, gold.dropna(subset=["function_id"]), times).to_frame())
    if not new:
        return {}
    cols = pd.concat(new, axis=1)
    if view.get("column_shuffle_seed") is not None:
        cols = shuffle_within_issue(cols, cands.issue_id.to_numpy("int64"), view["column_shuffle_seed"])
    pd.concat([cands, cols], axis=1).to_parquet(d / "db" / "candidates.parquet", index=False)
    return {f"candidates_nonzero_{c}": int((cols[c] > 0).sum()) for c in cols.columns}
