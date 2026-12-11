"""E35 laptop experiment: edge-conditioned message passing, "a function as an operator on what flows through it".

Symbolic analysis says WHICH shortlisted functions to connect (call links, shared_state data-flow links); a code
embedding of the function the data passes through (the callee of a call, the writer of a shared_state link) says
WHAT the connection does: the message along the edge is computed by PyG's NNConv, whose per-edge weight matrix is a
small MLP of the edge's features.

Reuses E33 exactly (scripts/gnn_reranker.py): R0's saved validation scores, TF-IDF scores, the same 4 node features,
the same 5-fold cross-fitting over the 104 validation issues, fold seeds, early stopping, listwise loss and metric.

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/e35_edge_conditioned.py --scores <R0 per_candidate.parquet> --tfidf <TF-IDF per_candidate.parquet> \
        --out <folder>

Arms:
    A  mlp        E33's features-only MLP (E33's own class and trainer, no edges) - sanity check, E33 gave 0.4209
    B  mp_type    NNConv on the call + shared_state edges, edge features = edge-type one-hot only
    C  mp_emb     NNConv, edge features = type one-hot + 32-dim code embedding of the callee / writer (the idea)
    D  mp_emb_perm   C with the edge embeddings permuted among the edges of each issue
    E  mp_emb_shuf   C with the edges' endpoints relabeled by one permutation of the issue's shortlist

Code embedding: sentence-transformers is not installed on the laptop and E16 kept only cosine scores, so the embedding
is TF-IDF of the function code + TruncatedSVD to 32 dims, fit per repository on all its function versions' code
(no labels), then standardised.
Edges: an edge exists only if both ends are in the issue's shortlist and the link's time is at or before the issue's
time. Each link gives two directed edges (forward and reverse, own type one-hot); both carry the same embedding.
Validation rows only; the test split is dropped as each file is read.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import NNConv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rule_aware_rt import dataflow, runs  # noqa: E402
from rule_aware_rt.gnn_reranker import TrainConfig, issue_graph, listwise_loss, predict, train_reranker  # noqa: E402
from rule_aware_rt.metrics import paired_comparison  # noqa: E402
from gnn_reranker import K_FOLDS, STOP_FRAC, export_folder, load_scores, recalls, sha  # noqa: E402  (E33)

EMB_DIM = 32
N_TYPES = 4   # call caller->callee, call callee->caller, shared_state writer->reader, reader->writer


def code_embeddings(fns: pd.DataFrame, seed: int = 0) -> dict[int, np.ndarray]:
    code = fns.code.fillna("").astype(str).to_numpy()
    X = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]+", sublinear_tf=True, min_df=2, max_features=50000,
                        dtype=np.float32).fit_transform(code)
    Z = TruncatedSVD(EMB_DIM, random_state=seed).fit_transform(X)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    return dict(zip(fns.function_id.astype("int64").to_numpy(), Z.astype(np.float32)))


def st_embeddings(path: Path, repo: str) -> dict[int, np.ndarray]:
    """Variant 2: all-MiniLM-L12-v2 vectors of the repo's shortlisted functions, PCA to 32 dims (fit on those
    vectors only, no labels), standardised."""
    from sklearn.decomposition import PCA
    v = pd.read_parquet(path)
    v = v[v.repo == repo]
    X = v[[c for c in v.columns if c.startswith("e") and c[1:].isdigit()]].to_numpy(np.float32)
    Z = PCA(EMB_DIM, random_state=0).fit_transform(X)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    return dict(zip(v.function_id.astype("int64").to_numpy(), Z.astype(np.float32)))


def repo_links(d: Path, fns: pd.DataFrame) -> pd.DataFrame:
    """All call and shared_state links of a repo: src (callee / writer), dst (caller / reader), kind, time.
    `carrier` = the function the data passes through, whose embedding is the edge's feature."""
    calls = pd.read_parquet(d / "db" / "calls.parquet")
    ss, _ = dataflow.build_shared_state(fns)
    a = pd.DataFrame({"u": calls.caller_id.astype("int64"), "v": calls.callee_id.astype("int64"),
                      "carrier": calls.callee_id.astype("int64"), "kind": 0, "time": calls.time})
    b = pd.DataFrame({"u": ss.writer_id.astype("int64"), "v": ss.reader_id.astype("int64"),
                      "carrier": ss.writer_id.astype("int64"), "kind": 1, "time": ss.time})
    out = pd.concat([a, b], ignore_index=True)
    out = out[out.u != out.v]
    return out.sort_values("time").drop_duplicates(["u", "v", "kind"], keep="first")


def issue_edges(g: pd.DataFrame, L: pd.DataFrame, t) -> pd.DataFrame:
    fset = set(g.function_id.astype(int))
    e = L[L.u.isin(fset) & L.v.isin(fset) & (L.time <= t)]
    return e


def build_graphs(df, links, emb, arm: str, seed: int) -> tuple[dict, dict]:
    """PyG graphs for one arm/seed. Returns graphs and edge stats."""
    out, stats = {}, []
    rng = np.random.default_rng(10_000 + seed)
    for (repo, issue), g in df.groupby(["repo", "issue_id"], sort=True):
        fids = g.function_id.astype(int).to_numpy()
        pos = pd.Series(np.arange(len(g)), index=fids)
        e = issue_edges(g, links[repo], g.time.iloc[0])
        stats.append((repo, int(issue), int((e.kind == 0).sum()), int((e.kind == 1).sum())))
        u, v = pos[e.u.to_numpy()].to_numpy(), pos[e.v.to_numpy()].to_numpy()
        kind = e.kind.to_numpy()
        E = np.stack([emb[repo][c] for c in e.carrier.to_numpy()]) if len(e) else np.zeros((0, EMB_DIM), np.float32)
        if arm == "mp_emb_perm" and len(e):
            E = E[rng.permutation(len(e))]
        if arm == "mp_emb_shuf":   # one permutation of the shortlist relabels both endpoints (degree kept)
            p = rng.permutation(len(g))
            u, v = p[u], p[v]
        # message goes data-source -> data-user: callee -> caller (type 1), writer -> reader (type 2),
        # plus reverse edges (types 0, 3)
        src = np.concatenate([v * (kind == 0) + u * (kind == 1), u * (kind == 0) + v * (kind == 1)])
        dst = np.concatenate([u * (kind == 0) + v * (kind == 1), v * (kind == 0) + u * (kind == 1)])
        typ = np.concatenate([np.where(kind == 0, 1, 2), np.where(kind == 0, 0, 3)])
        oh = np.eye(N_TYPES, dtype=np.float32)[typ]
        ea = np.concatenate([oh, np.concatenate([E, E])], axis=1) if arm != "mp_type" else oh
        d = issue_graph(g.score.to_numpy(), g.tfidf.to_numpy(), g.label.to_numpy(), {})
        if arm == "mlp":   # E33's features-only graph, exactly
            out[(repo, int(issue))] = d
            continue
        d.edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long).reshape(2, -1)
        d.edge_attr = torch.tensor(ea, dtype=torch.float32).reshape(-1, ea.shape[1] if ea.ndim == 2 else N_TYPES)
        out[(repo, int(issue))] = d
    return out, pd.DataFrame(stats, columns=["repo", "issue_id", "calls", "shared_state"])


class EdgeCondReranker(nn.Module):
    """E33's architecture with NNConv in place of RGCNConv: input Linear+ReLU, two NNConv layers with skip
    connections, output = RT's z-score + Linear(h) initialised at zero."""

    def __init__(self, in_dim, edge_dim, hidden=32, layers=2, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(
            NNConv(hidden, hidden, nn.Sequential(nn.Linear(edge_dim, 16), nn.ReLU(), nn.Linear(16, hidden * hidden)),
                   aggr="mean") for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, data):
        h = torch.relu(self.inp(data.x))
        for conv in self.convs:
            h = h + self.drop(torch.relu(conv(h, data.edge_index, data.edge_attr)))
        return data.base + self.out(h).squeeze(-1)


def train_ec(train, stop, seed, cfg: TrainConfig):
    """E33's train_reranker loop with the edge-conditioned model."""
    torch.manual_seed(seed)
    model = EdgeCondReranker(train[0].x.shape[1], train[0].edge_attr.shape[1], cfg.hidden, cfg.layers, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tr, st = Batch.from_data_list(train), Batch.from_data_list(stop)
    model.eval()
    with torch.no_grad():
        best, best_state, bad = listwise_loss(model(st), st.y, st.batch).item(), copy.deepcopy(model.state_dict()), 0
    for _ in range(cfg.max_epochs):
        model.train()
        opt.zero_grad()
        listwise_loss(model(tr), tr.y, tr.batch).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            loss = listwise_loss(model(st), st.y, st.batch).item()
        if loss < best - 1e-6:
            best, best_state, bad = loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def cross_fit(graphs, keys, seed, cfg, mlp: bool) -> dict:
    """Identical fold logic to E33's cross_fit (same rng calls, so the same folds and stop sets per seed)."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(keys)) % K_FOLDS
    scores = {}
    for k in range(K_FOLDS):
        tr = [keys[i] for i in np.flatnonzero(fold != k) if bool(graphs[keys[i]].y.any())]
        tr = [tr[i] for i in rng.permutation(len(tr))]
        n_stop = int(round(STOP_FRAC * len(tr)))
        args = ([graphs[x] for x in tr[n_stop:]], [graphs[x] for x in tr[:n_stop]])
        model = train_reranker(*args, 0, seed=seed * 100 + k, cfg=cfg) if mlp else \
            train_ec(*args, seed=seed * 100 + k, cfg=cfg)
        held = [keys[i] for i in np.flatnonzero(fold == k)]
        for key, s in zip(held, predict(model, [graphs[x] for x in held])):
            scores[key] = s
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--tfidf", type=Path, required=True)
    ap.add_argument("--dataset", default="dev6")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--st-emb", type=Path, default=None,
                    help="variant 2: parquet of (repo, function_id, e0..e383) sentence-transformer vectors; "
                         "arms C2, D2, E2 use them (PCA to 32 dims per repo, no labels) instead of TF-IDF + SVD")
    a = ap.parse_args()
    work = Path(os.environ["CS224W_WORK"])
    print(f"scores {a.scores.parent.name} sha256 {sha(a.scores)}")
    print(f"tfidf  {a.tfidf.parent.name} sha256 {sha(a.tfidf)}")
    df = load_scores(a.scores, a.tfidf).sort_values(["repo", "issue_id"], kind="stable").reset_index(drop=True)
    ds = runs.load_dataset(a.dataset, ROOT)
    links, emb = {}, {}
    times = []
    for repo in sorted(df.repo.unique()):
        e = ds["exports"][repo]
        folder = export_folder(work, repo, e["id"])
        assert (folder / "fingerprint.txt").read_text().strip() == e["fingerprint"], repo
        val_ids = set(df.issue_id[df.repo == repo].astype(int))
        c = pd.read_parquet(folder / "db" / "candidates.parquet")
        c = c[c.issue_id.astype(int).isin(val_ids)]
        for i in val_ids:
            assert set(c.function_id[c.issue_id == i].astype(int)) == \
                set(df.function_id[(df.repo == repo) & (df.issue_id == i)]), (repo, i)
        times.append(c[["issue_id", "function_id", "time"]].assign(repo=repo))
        fns = pd.read_parquet(folder / "db" / "functions.parquet")
        emb[repo] = code_embeddings(fns) if a.st_emb is None else st_embeddings(a.st_emb, repo)
        links[repo] = repo_links(folder, fns)
        print(f"{repo}: {len(fns)} function versions, {int((links[repo].kind == 0).sum())} calls, "
              f"{int((links[repo].kind == 1).sum())} shared_state links", flush=True)
    t = pd.concat(times).astype({"issue_id": "int64", "function_id": "int64"})
    df = df.merge(t, on=["repo", "issue_id", "function_id"], how="left", validate="one_to_one")
    assert df.time.notna().all()
    df = df.sort_values(["repo", "issue_id"], kind="stable").reset_index(drop=True)

    keys = sorted({(r, int(i)) for r, i in zip(df.repo, df.issue_id)})
    assert len(keys) == 104, len(keys)
    base = recalls(df, None)
    print(f"rt: R@10 {base.mean():.4f}")
    cfg = TrainConfig()
    a.out.mkdir(parents=True, exist_ok=True)
    per = {"rt": [base] * a.seeds}
    arms = ["mlp", "mp_type", "mp_emb", "mp_emb_perm", "mp_emb_shuf"] if a.st_emb is None else \
        ["mlp", "mp_emb", "mp_emb_perm", "mp_emb_shuf"]
    if a.st_emb is not None:
        print(f"st-emb {a.st_emb.name} sha256 {sha(a.st_emb)}")
    for arm in arms:
        per[arm] = []
        for seed in range(a.seeds):
            graphs, st = build_graphs(df, links, emb, arm, seed)
            if arm == "mp_emb" and seed == 0:
                print(f"edge coverage: issues with >=1 call edge {(st.calls > 0).sum()}/104, with >=1 shared_state "
                      f"edge {(st.shared_state > 0).sum()}/104, with any {((st.calls + st.shared_state) > 0).sum()}"
                      f"/104; mean links per issue: calls {st.calls.mean():.1f}, shared_state "
                      f"{st.shared_state.mean():.1f} (each link = 2 directed edges); median calls "
                      f"{st.calls.median():.0f}, shared_state {st.shared_state.median():.0f}", flush=True)
                st.to_csv(a.out / "edge_counts.csv", index=False)
            sc = cross_fit(graphs, keys, seed, cfg, mlp=(arm == "mlp"))
            per[arm].append(recalls(df, sc))
            print(f"{arm:12s} seed {seed}: R@10 {per[arm][-1].mean():.4f}", flush=True)
    mean_issue = {arm: pd.concat(v, axis=1).mean(axis=1) for arm, v in per.items()}
    rows = []
    for arm, v in per.items():
        m = np.array([s.mean() for s in v])
        c = paired_comparison(mean_issue[arm].values, mean_issue["mlp"].values)
        rows.append({"arm": arm, "r10_mean": m.mean(), "r10_sd": m.std(ddof=1), "vs_A": c["mean_diff"],
                     "lo": c["ci_low"], "hi": c["ci_high"], "w/t/l": f"{c['wins']}/{c['ties']}/{c['losses']}"})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    res = {}
    for x, y in (("mp_emb", "mlp"), ("mp_emb", "mp_emb_perm"), ("mp_emb", "mp_emb_shuf"), ("mp_emb", "mp_type"),
                 ("mp_type", "mlp"), ("mlp", "rt")):
        if x not in mean_issue or y not in mean_issue:
            continue
        c = paired_comparison(mean_issue[x].values, mean_issue[y].values)
        res[(x, y)] = c
        print(f"{x} - {y}: {c['mean_diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] "
              f"w/t/l {c['wins']}/{c['ties']}/{c['losses']}")
    ok = res[("mp_emb", "mlp")]["ci_low"] > 0 and res[("mp_emb", "mp_emb_perm")]["ci_low"] > 0
    print(f"Decision rule (C > A and C > D, both intervals above 0): {'PASS' if ok else 'FAIL - no detectable effect'}")
    pd.DataFrame(mean_issue).to_csv(a.out / "per_issue_r10_seedmean.csv")
    table.to_csv(a.out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
