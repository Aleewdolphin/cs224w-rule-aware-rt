"""Build notebooks/07_pyg_graph_smoothing.ipynb: graph smoothing (S03) and its two-hop version (E17) in PyG.

    python scripts/build_07_pyg_smoothing.py            # rewrite the notebook
    python scripts/build_07_pyg_smoothing.py --check    # exit 1 if the committed notebook differs from this source

The notebook is self-contained for Colab (CPU is enough): it downloads the six dev6 exports from the team Drive,
builds one PyG graph per issue over its shortlist, and re-ranks the shortlist with graph smoothing written as a
`MessagePassing` layer, with weights chosen by grid search on training issues and then learned by gradient descent.
`$CS224W_BUILDS_DIR` points it at a folder of already downloaded export zips instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "07_pyg_graph_smoothing.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md(r"""
# Graph smoothing for issue localization, in PyG

**CS224W project: Rule-Aware Relational Transformers for Repository-Level Issue Localization**

**The task.** Given a GitHub issue, rank the functions of the repository so that the functions its fix changed come first. We score a ranking with **Recall@K**: the share of the changed functions that appear in the top K, averaged over issues. The denominator is *every* changed function, including ones the shortlist below never retrieved.

**Why a graph.** A bug fix rarely touches one isolated function: the functions it changes tend to call each other, sit in the same class or file, and have been changed together before. Text matching (TF-IDF between the issue and each function's code) misses functions whose code does not share the issue's words. Graph smoothing lets a function borrow score from its neighbours: if the functions around it match the issue, it probably matters too.

**What this notebook does.**

1. Downloads the six repositories we train on (attrs, dynaconf, flask, jupyter-ai, poetry, twine) as our pipeline exports them.
2. Builds one small PyG graph per issue: its shortlist of candidate functions (about 130: the 50 best TF-IDF matches plus their call and co-change neighbours), with three link types: **calls**, **siblings** (same file, class or parent function) and **co-change** (changed in the same commit before the issue).
3. Writes graph smoothing as a PyG `MessagePassing` layer and batches all issues into one disjoint graph with `Batch`.
4. Chooses the smoothing weights by grid search on training issues (our published baseline S03), adds a **second hop** (experiment E17, in the spirit of LightGCN's layer combination from lecture 11), and finally **learns** the weights by gradient descent with a listwise loss.
5. Compares everything with TF-IDF alone on validation and test issues.

**How to run.** *Runtime -> Run all.* A CPU runtime is enough; the whole notebook takes a few minutes.
""")

md("## 1. Setup")

code(r"""
import importlib.util
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

if importlib.util.find_spec("torch_geometric") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], check=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Batch, Data, HeteroData
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import coalesce, scatter, softmax, subgraph, to_undirected

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
import torch_geometric
print("torch", torch.__version__, "| torch_geometric", torch_geometric.__version__)
""")

md(r"""
## 2. Data

Each repository is one export of our pipeline (notebook 01): a relational database of function **versions** (GREPO keeps every version of every function, with the time it appeared), their links, the issues, and one candidate row per (issue, shortlisted function) with its TF-IDF score. Exports are zips on the team Drive; the ids below are the exact builds our RT baseline (R0) trained on.
""")

code(r"""
EXPORTS = {   # repository -> (export id, Drive file id)
    "attrs": ("attrs_2026-11-11_62c2924", "1Cz4JwlRj9CEo9G5a9Y4OZmqGdzDqbGg7"),
    "dynaconf": ("dynaconf_2026-11-11_62c2924", "1f5_53ttBYrDZRWyhULKWuTAMqiRHmvJ6"),
    "flask": ("flask_2026-11-11_7e23136", "1fm8Rn2cH33SlBhkLgLG7cVznn4bSpiX0"),
    "jupyter-ai": ("jupyter-ai_2026-11-11_62c2924", "1P2C1KEFxwgoxXvWImzY9ajcZ3qTAE-8t"),
    "poetry": ("poetry_2026-11-11_2db541e", "1EBY4mdyTIy97rCaW5TTcG9K4WpwHY2Lk"),
    "twine": ("twine_2026-11-11_62c2924", "191CxKeQl8ww1zFoGPX8t5ZLTrfIwJnN8"),
}
LOCAL = os.environ.get("CS224W_BUILDS_DIR")   # a folder of downloaded zips, if you have them
DATA = Path("grepo_exports")
DATA.mkdir(exist_ok=True)

for repo, (export_id, drive_id) in EXPORTS.items():
    folder = DATA / repo
    if (folder / "db").exists():
        continue
    zip_path = Path(LOCAL) / f"{export_id}.zip" if LOCAL else DATA / f"{export_id}.zip"
    if not zip_path.exists():
        print("downloading", export_id)
        urllib.request.urlretrieve(f"https://drive.usercontent.google.com/download?id={drive_id}&export=download&confirm=t", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(folder)
print(sorted(p.name for p in DATA.iterdir() if p.is_dir()))
""")

code(r"""
def load(repo):
    d = DATA / repo
    t = {name: pd.read_parquet(d / "db" / f"{name}.parquet") for name in ("functions", "calls", "cochange", "candidates", "issues")}
    gold = pd.concat([pd.read_parquet(d / "tasks" / "issue-functions" / f"{s}.parquet").assign(split=s) for s in ("train", "val", "test")])
    t["gold"] = {int(i): set(map(int, f)) for i, f in zip(gold.issue_id, gold.function_id)}
    t["split"] = dict(zip(gold.issue_id.astype(int), gold.split))
    return t

tables = {repo: load(repo) for repo in EXPORTS}
summary = pd.DataFrame({repo: {"function versions": len(t["functions"]), "call links": len(t["calls"]),
                               "co-change events": len(t["cochange"]), "issues": len(t["split"]),
                               "candidates per issue": round(t["candidates"].groupby("issue_id").size().mean())}
                        for repo, t in tables.items()}).T
summary
""")

md(r"""
### The repository as a heterogeneous graph

Before cutting it into per-issue pieces, here is one repository (twine) as a PyG `HeteroData` object: files, classes and function versions as node types, with containment, call, co-change and previous-version links as edge types. This is the graph our Relational Transformer reads as tables; graph smoothing below uses the function-to-function part of it.
""")

code(r"""
def hetero(repo):
    f = tables[repo]["functions"]
    g = HeteroData()
    g["function"].num_nodes = int(f.function_id.max()) + 1
    g["file"].num_nodes = int(f.file_id.max()) + 1
    g["class"].num_nodes = int(f.class_id.max()) + 1 if f.class_id.notna().any() else 0
    edge = lambda a, b: torch.tensor(np.stack([np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)]))
    c, cc = tables[repo]["calls"], tables[repo]["cochange"]
    g["function", "calls", "function"].edge_index = edge(c.caller_id, c.callee_id)
    g["function", "cochanged_with", "function"].edge_index = edge(cc.function_id, cc.other_function_id)
    prev = f[f.previous_version_id.notna()]
    g["function", "previous_version", "function"].edge_index = edge(prev.function_id, prev.previous_version_id)
    g["file", "contains", "function"].edge_index = edge(f.file_id, f.function_id)
    in_class = f[f.class_id.notna()]
    g["class", "contains", "function"].edge_index = edge(in_class.class_id, in_class.function_id)
    return g

print(hetero("twine"))
""")

md(r"""
## 3. One PyG graph per issue

For an issue, the nodes are its shortlisted function versions (all alive when the issue was filed) and the node feature is the TF-IDF score `x`. Three link types, each stored as its own `*_index` / `*_weight` pair so `Batch` can offset them:

- **calls**: the repository's call links, cut down to the shortlist with `torch_geometric.utils.subgraph`, made undirected.
- **siblings**: two functions with the same direct parent (parent function, else class, else file).
- **co-change**: two functions whose earlier versions were changed in the same commit *before* the issue (never after, so no leakage from the fix itself). Versions are matched through their lineage (the chain of previous versions); a pair changed together n times gets weight log(1 + n).

`y` marks the functions the fix changed; `n_gold` counts all of them, including those outside the shortlist, so Recall@K stays honest.
""")

code(r"""
def lineage_roots(f):
    root = dict()
    for fid, prev in zip(f.function_id.astype(int), f.previous_version_id):
        root[fid] = root[int(prev)] if pd.notna(prev) else fid   # a previous version always has a smaller id
    return root

def issue_graphs(repo):
    t = tables[repo]
    f = t["functions"]
    n_func = int(f.function_id.max()) + 1
    calls = to_undirected(torch.tensor(t["calls"][["caller_id", "callee_id"]].to_numpy(np.int64).T), num_nodes=n_func)
    calls = calls[:, calls[0] != calls[1]]
    parent = np.where(f.parent_function_id.notna(), "f" + f.parent_function_id.astype(str),
                      np.where(f.class_id.notna(), "c" + f.class_id.astype(str), "F" + f.file_id.astype(str)))
    parent_of = dict(zip(f.function_id.astype(int), parent))
    root = lineage_roots(f)
    cc = t["cochange"]
    co_a = cc.function_id.map(root).to_numpy(np.int64)
    co_b = cc.other_function_id.map(root).to_numpy(np.int64)
    co_time = cc.time.to_numpy()
    issue_time = dict(zip(t["issues"].issue_id.astype(int), t["issues"].time.to_numpy()))

    graphs = []
    for issue, cand in t["candidates"].groupby("issue_id", sort=True):
        issue = int(issue)
        fid = cand.function_id.to_numpy(np.int64)
        n = len(fid)
        pos = {int(x): i for i, x in enumerate(fid)}

        call_index, _ = subgraph(torch.from_numpy(fid), calls, relabel_nodes=True, num_nodes=n_func)

        groups = pd.Series(np.arange(n)).groupby([parent_of[int(x)] for x in fid]).agg(list)
        sib = [(a, b) for g in groups if len(g) > 1 for a in g for b in g if a != b]
        sib_index = torch.tensor(sib, dtype=torch.long).T.reshape(2, -1)

        lin = {root[int(x)]: i for i, x in enumerate(fid)}
        past = co_time <= issue_time[issue]
        a = np.array([lin.get(int(v), -1) for v in co_a[past]], dtype=np.int64)
        b = np.array([lin.get(int(v), -1) for v in co_b[past]], dtype=np.int64)
        ok = (a >= 0) & (b >= 0) & (a != b)
        co = torch.tensor(np.stack([np.r_[a[ok], b[ok]], np.r_[b[ok], a[ok]]]))
        co_index, co_count = coalesce(co, torch.ones(co.size(1)), num_nodes=n, reduce="sum")

        gold = t["gold"][issue]
        graphs.append(Data(
            x=torch.tensor(cand.text_score.to_numpy(np.float64)), fid=torch.from_numpy(fid),
            y=torch.tensor([int(x) in gold for x in fid]), n_gold=torch.tensor([len(gold)]),
            calls_index=call_index, calls_weight=torch.ones(call_index.size(1)),
            sib_index=sib_index, sib_weight=torch.ones(sib_index.size(1)),
            co_index=co_index, co_weight=torch.log1p(co_count),
            num_nodes=n, repo=repo, issue=issue, split=t["split"][issue]))
    return graphs

graphs = [g for repo in EXPORTS for g in issue_graphs(repo)]
SPLITS = ("train", "val", "test")
batches = {(repo, s): Batch.from_data_list([g for g in graphs if g.repo == repo and g.split == s]) for repo in EXPORTS for s in SPLITS}
for s in SPLITS:
    b = [batches[repo, s] for repo in EXPORTS]
    print(f"{s:5s}: {sum(x.num_graphs for x in b):4d} issues, {sum(x.num_nodes for x in b):6d} candidate nodes, "
          f"{sum(x.calls_index.size(1) for x in b):6d} call / {sum(x.sib_index.size(1) for x in b):7d} sibling / "
          f"{sum(x.co_index.size(1) for x in b):7d} co-change links")
graphs[0]
""")

md(r"""
## 4. Graph smoothing as a `MessagePassing` layer

`NeighbourMean` computes, for every node, the weighted mean of a scalar over its neighbours along one link type: messages `w * x_j`, summed (`aggr="add"`), divided by the node's total link weight (0 for a node with no links).

`GraphSmoothing` mixes the three link types and stacks hops, like LightGCN: no learned transform, just propagation, and the layers are summed.

$$h_1 = \alpha\,\overline{x}_{\text{calls}} + \beta\,\overline{x}_{\text{siblings}} + \gamma\,\overline{x}_{\text{co-change}}, \qquad h_2 = \text{the same mixture applied to } h_1$$
$$\text{score} = x + h_1 + \delta\,h_2$$

With δ = 0 this is our published baseline S03 (one hop); δ > 0 is experiment E17 (two hops). The weights are buffers when chosen by grid search. When learned, they are `nn.Parameter`s kept non-negative with a softplus, like the grid.
""")

code(r"""
RELATIONS = ("calls", "sib", "co")

class NeighbourMean(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, x, edge_index, edge_weight):
        total = self.propagate(edge_index, x=x.unsqueeze(-1), edge_weight=edge_weight).squeeze(-1)
        deg = scatter(edge_weight, edge_index[1], dim=0, dim_size=x.size(0), reduce="sum")
        return torch.where(deg > 0, total / deg.clamp_min(1e-12), torch.zeros_like(total))

    def message(self, x_j, edge_weight):
        return edge_weight.unsqueeze(-1) * x_j


class GraphSmoothing(nn.Module):
    def __init__(self, weights=(0.0, 0.0, 0.0), delta=0.0, learn=False):
        super().__init__()
        raw = torch.tensor([*weights, delta], dtype=torch.float64)
        self.learn = learn
        if learn:   # softplus(p) = weight, started at the given weights (a weight of 0 starts just above it)
            self.p = nn.Parameter(torch.log(torch.expm1(raw.clamp_min(1e-3))))
        else:
            self.register_buffer("p", raw)
        self.mean = NeighbourMean()

    def weights(self):
        return nn.functional.softplus(self.p) if self.learn else self.p   # alpha, beta, gamma, delta

    def mix(self, h, data, w):
        return sum(w[j] * self.mean(h, data[f"{r}_index"], data[f"{r}_weight"]) for j, r in enumerate(RELATIONS))

    def forward(self, data):
        w = self.weights()
        h1 = self.mix(data.x, data, w)
        return data.x + h1 + w[3] * self.mix(h1, data, w)
""")

md(r"""
## 5. Recall@K on a batch

Within each issue, candidates are ranked by score (ties broken by function id, as in the rest of the project). Recall@K = (changed functions in the top K) / (all changed functions of the issue).
""")

code(r"""
KS = (1, 5, 10)

def recall(batch, scores, ks=KS):
    scores = scores.detach().numpy()
    out = np.zeros((batch.num_graphs, len(ks)))
    ptr, y, fid, n_gold = batch.ptr.numpy(), batch.y.numpy(), batch.fid.numpy(), batch.n_gold.numpy()
    for i in range(batch.num_graphs):
        a, b = ptr[i], ptr[i + 1]
        order = np.lexsort((fid[a:b], -scores[a:b]))
        hits = np.cumsum(y[a:b][order])
        out[i] = [hits[min(k, b - a) - 1] / n_gold[i] for k in ks]
    return out   # one row per issue

def ceiling(batch):
    return scatter(batch.y.double(), batch.batch, reduce="sum").numpy() / batch.n_gold.numpy()

for s in SPLITS:
    r10 = np.concatenate([recall(batches[repo, s], batches[repo, s].x)[:, 2] for repo in EXPORTS])
    cov = np.concatenate([ceiling(batches[repo, s]) for repo in EXPORTS])
    print(f"{s:5s}: TF-IDF R@10 {r10.mean():.3f}, shortlist coverage (best any re-ranker can do) {cov.mean():.3f}")
""")

md(r"""
## 6. Weights by grid search on training issues (S03), then a second hop (E17)

As in our published baseline, α, β, γ are chosen for each repository from {0, 0.1, 0.25, 0.5, 1} by training Recall@10 (ties go to the smaller total weight). The second-hop weight δ is then chosen the same way with α, β, γ fixed, so δ = 0 (plain S03) is always available and the comparison changes one thing. Validation and test are never looked at here.
""")

code(r"""
GRID = (0, 0.1, 0.25, 0.5, 1.0)
WEIGHTS, DELTA, chosen = {}, {}, []
for repo in EXPORTS:
    train = batches[repo, "train"]
    means = [NeighbourMean()(train.x, train[f"{r}_index"], train[f"{r}_weight"]) for r in RELATIONS]   # computed once
    search = sorted(((recall(train, train.x + a * means[0] + b * means[1] + c * means[2])[:, 2].mean(), a, b, c)
                     for a in GRID for b in GRID for c in GRID), key=lambda t: (-t[0], t[1] + t[2] + t[3]))
    r10_one, *WEIGHTS[repo] = search[0]
    deltas = sorted(((recall(train, GraphSmoothing(WEIGHTS[repo], d)(train))[:, 2].mean(), d) for d in GRID), key=lambda t: (-t[0], t[1]))
    r10_two, DELTA[repo] = deltas[0]
    r10_tfidf = recall(train, train.x)[:, 2].mean()
    chosen.append({"repo": repo, "alpha (calls)": WEIGHTS[repo][0], "beta (siblings)": WEIGHTS[repo][1],
                   "gamma (co-change)": WEIGHTS[repo][2], "delta (2nd hop)": DELTA[repo],
                   "train R@10 TF-IDF": r10_tfidf, "train R@10 one hop": r10_one, "train R@10 two hops": r10_two})
pd.DataFrame(chosen).round(3)
""")

md(r"""
## 7. Learning the weights by gradient descent

The same layer with `learn=True` makes α, β, γ, δ trainable, one layer per repository, started from the grid's choice. The loss is **listwise**: within each issue, a softmax over its candidates' scores (`torch_geometric.utils.softmax` with the batch vector groups nodes by issue), and we maximise the probability of the changed functions. TF-IDF scores are small (about 0.1), so the softmax temperature is learned too. Issues whose shortlist holds no changed function carry no signal and drop out of the loss on their own.
""")

code(r"""
learned, curves = {}, {}
for repo in EXPORTS:
    train = batches[repo, "train"]
    model = GraphSmoothing(WEIGHTS[repo], DELTA[repo], learn=True)
    log_tau = nn.Parameter(torch.tensor(np.log(0.05)))
    opt = torch.optim.Adam([*model.parameters(), log_tau], lr=0.05)
    curves[repo] = []
    for step in range(201):
        opt.zero_grad()
        p = softmax(model(train) / log_tau.exp(), train.batch)
        loss = -(torch.log(p.clamp_min(1e-12)) * train.y).sum() / train.y.sum()
        loss.backward()
        opt.step()
        if step % 20 == 0:
            curves[repo].append((step, loss.item(), recall(train, model(train))[:, 2].mean()))
    learned[repo] = model
    w = model.weights().tolist()
    print(f"{repo:10s} loss {curves[repo][0][1]:.3f} -> {curves[repo][-1][1]:.3f}, train R@10 {curves[repo][0][2]:.3f} -> "
          f"{curves[repo][-1][2]:.3f}; alpha {w[0]:.3f} beta {w[1]:.3f} gamma {w[2]:.3f} delta {w[3]:.3f}, temperature {log_tau.exp().item():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
for repo, c in curves.items():
    steps, losses, r10s = zip(*c)
    axes[0].plot(steps, losses, label=repo)
    axes[1].plot(steps, r10s, label=repo)
axes[0].set_title("listwise loss (train)"); axes[1].set_title("Recall@10 (train)")
for ax in axes:
    ax.set_xlabel("step")
axes[1].legend(fontsize=7); plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Results on validation and test

Four rankers of the same shortlists: TF-IDF alone, one-hop smoothing (S03), two-hop smoothing (E17) and the learned two-hop layer, each with its own repository's weights; issues are then pooled over the six repositories. The paired 95% interval compares each method with TF-IDF issue by issue (10,000 bootstrap resamples of issues).
""")

code(r"""
methods = {
    "TF-IDF": lambda repo, b: b.x,
    "one hop (S03)": lambda repo, b: GraphSmoothing(WEIGHTS[repo], 0.0)(b),
    "two hops (E17)": lambda repo, b: GraphSmoothing(WEIGHTS[repo], DELTA[repo])(b),
    "two hops, learned": lambda repo, b: learned[repo](b),
}

def pooled(method, split):
    return np.concatenate([recall(batches[repo, split], methods[method](repo, batches[repo, split])) for repo in EXPORTS])

def paired_ci(a, b, n_boot=10_000, seed=0):
    d = a - b
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    return d.mean(), *np.percentile(boot, [2.5, 97.5])

rows = []
with torch.no_grad():
    for s in ("val", "test"):
        base = pooled("TF-IDF", s)
        for name in methods:
            r = pooled(name, s)
            diff, lo, hi = paired_ci(r[:, 2], base[:, 2])
            rows.append({"split": s, "method": name, "issues": len(r), **{f"R@{k}": r[:, j].mean() for j, k in enumerate(KS)},
                         "R@10 vs TF-IDF": diff, "CI low": lo, "CI high": hi})
results = pd.DataFrame(rows)
results.round(3)
""")

code(r"""
coverage = {s: np.concatenate([ceiling(batches[repo, s]) for repo in EXPORTS]).mean() for s in ("val", "test")}
fig, ax = plt.subplots(figsize=(8, 3.5))
names, x, w = list(methods), np.arange(2), 0.2
for j, name in enumerate(names):
    vals = [results[(results.split == s) & (results.method == name)]["R@10"].item() for s in ("val", "test")]
    ax.bar(x + (j - 1.5) * w, vals, w, label=name, color=["#d2c295", "#b1040e", "#8c1515", "#4d4f53"][j])
for s_i, s in enumerate(("val", "test")):
    ax.axhline(coverage[s], xmin=s_i / 2 + 0.05, xmax=s_i / 2 + 0.45, ls="--", c="gray", lw=1)
ax.set_xticks(x, ["validation", "test"]); ax.set_ylabel("Recall@10"); ax.set_ylim(0, 1)
ax.set_title("Re-ranking the shortlist (dashed: shortlist coverage, the ceiling)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
## 9. What we learned

- **On training issues, the graph helps.** With weights chosen per repository, smoothing raises training Recall@10 over TF-IDF in five of six repositories (attrs keeps all weights at 0).
- **Re-ranking this shortlist, it does not carry over.** On validation and test, one-hop and two-hop smoothing land level with TF-IDF: the paired intervals contain 0. Ranking *every* function instead, the same smoothing is our best non-neural ranker (S03 in our results sheet: val+test Recall@10 0.409 against 0.376 for TF-IDF). The shortlist already holds the 50 best text matches plus their call and co-change neighbours, so most of what smoothing adds on the full ranking is lifting functions that are *outside* this shortlist. That is the motivation for our experiment E08, which builds the shortlist itself by graph-smoothing score (top 200: 76% of the validation issues' changed functions in the shortlist against 58% today, and RT's Recall@10 +0.030 over 3 seeds, not yet significant).
- **One hop is enough.** The second-hop weight δ is 0 or small in every repository and changes the rankings very little (experiment E17: no detectable difference). Neighbours of neighbours are mostly the same file or class again, so they add little new evidence; LightGCN-style layer stacking stops paying once the extra layers stop reaching new nodes.
- **Learning the weights** with a listwise loss lowers the loss, but training Recall@10 does not rise with it: with only four weights, the loss rewards raising the changed functions' probability everywhere, while Recall@10 only counts the top 10. The grid, which optimises Recall@10 directly, is the better tool here.

All numbers re-rank the RT shortlist (about 130 candidates per issue), so they differ from S03 in the sheet, which ranks every function of the repository.
""")

def build():
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    return nb


def sources(nb) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build notebooks/07_pyg_graph_smoothing.ipynb from this file.")
    parser.add_argument("--check", action="store_true", help="only compare the committed notebook with this source")
    args = parser.parse_args()
    nb = build()
    if args.check:
        same = NOTEBOOK.exists() and sources(nb) == sources(json.loads(NOTEBOOK.read_text(encoding="utf-8")))
        print("notebooks/07_pyg_graph_smoothing.ipynb is current" if same else
              "notebooks/07_pyg_graph_smoothing.ipynb is out of date: run `python scripts/build_07_pyg_smoothing.py`")
        sys.exit(0 if same else 1)
    nbf.write(nb, NOTEBOOK)
    print(len(nb.cells), "cells ->", NOTEBOOK.relative_to(ROOT))


if __name__ == "__main__":
    main()
