"""E33 laptop experiment: a relational GNN re-ranker on R0's saved scores, scored by 5-fold cross-validation over the
104 validation issues (R0 has no scores on its training issues, and they would be over-fitted anyway).

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/gnn_reranker.py --scores <R0 per_candidate.parquet> --tfidf <TF-IDF per_candidate.parquet> \
        --out <folder for per-issue results>

Arms (all scored on the same 104 validation issues; test rows are dropped as soon as a file is read):
    a  rt          R0's score alone (must give 0.4073)
    b  mlp         the same model with no edges (node features only)
    c  gnn_all     all six edge types
    d  gnn_shuf    all six edge types, every issue's shortlist relabeled by one permutation (runs.shuffle_rule_links)
    e  gnn_code    calls, same class, same file, co-change
    f  gnn_rules   one-link rule links and chain-rule links (confidence >= 0.10)
    g  gnn_rules_shuf  f with the shortlist relabeled as in d (the matched control for f)

Edges come from the rule builds' rule_links tables, read through runs.apply_view. The one-link build at confidence
>= 0.01 holds every one-link rule, so its links of templates calls/calls^-1, sameClass, sameFile, cochange/
cochangeOften are exactly those code facts, dated at or before the issue (checked in E29's note).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rule_aware_rt import runs  # noqa: E402
from rule_aware_rt.evaluation import issue_recalls  # noqa: E402
from rule_aware_rt.gnn_reranker import TrainConfig, issue_graph, predict, train_reranker  # noqa: E402
from rule_aware_rt.metrics import paired_comparison  # noqa: E402

ONE_LINK = "pool-dev6_2026-11-11_7e23136"
TWO_LINK = "pool-dev6_2026-12-10_8024db3"
RULE_CONF = 0.10
RELATIONS = ["calls", "sameClass", "sameFile", "cochange", "rule1", "chain"]
CODE_OF = {"calls": "calls", "calls^-1": "calls", "sameClass": "sameClass", "sameFile": "sameFile",
           "cochange": "cochange", "cochangeOften": "cochange"}
ARMS = {"gnn_all": RELATIONS, "gnn_shuf": RELATIONS, "gnn_code": RELATIONS[:4], "gnn_rules": RELATIONS[4:],
        "gnn_rules_shuf": RELATIONS[4:], "mlp": []}
K_FOLDS = 5
STOP_FRAC = 0.2
WIN_GAIN = 0.05


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_scores(scores: Path, tfidf: Path) -> pd.DataFrame:
    keys = ["repo", "issue_id", "function_id"]
    s = pd.read_parquet(scores)
    s = s[s.split == "val"].reset_index(drop=True)          # never keep test rows
    t = pd.read_parquet(tfidf)
    t = t[t.split == "val"][keys + ["score"]].rename(columns={"score": "tfidf"})
    df = s.merge(t, on=keys, how="left", validate="one_to_one")
    assert df.tfidf.notna().all(), "RT candidates without a TF-IDF score"
    return df


def export_folder(work: Path, repo: str, export_id: str) -> Path:
    return work / "repos" / repo / export_id / f"grepo-{repo}"


def link_table(work: Path, repo: str, candidates: pd.DataFrame, val_ids: set[int]) -> pd.DataFrame:
    """All typed links of one repo's validation issues: columns issue_id, function_id (receiver), other_function_id
    (sender), rel. A rule link (f, g) says "if g is changed, f probably is too", so the message goes g -> f."""
    parts = []
    for build, view, how in ((ONE_LINK, {"tables": "rules", "rule_min_conf": 0.01}, "one"),
                             (TWO_LINK, {"tables": "rules", "rule_min_conf": RULE_CONF, "rule_shapes": ["chain"]}, "chain")):
        folder = work / "rules" / build
        manifest = json.loads((folder / "manifest.json").read_text())
        rules, links = runs.apply_view(pd.read_parquet(folder / repo / "rules.parquet"),
                                       pd.read_parquet(folder / repo / "rule_links.parquet"), view, manifest)
        links = links[links.issue_id.astype(int).isin(val_ids)]
        rules = rules.set_index("rule_id")
        tmpl = links.rule_id.map(rules.template)
        conf = links.rule_id.map(rules.std_confidence)
        if how == "one":
            code = tmpl.map(CODE_OF)
            parts.append(links[code.notna()].assign(rel=code[code.notna()]))
            parts.append(links[conf >= RULE_CONF].assign(rel="rule1"))
        else:
            parts.append(links.assign(rel="chain"))
    out = pd.concat(parts, ignore_index=True)[["issue_id", "function_id", "other_function_id", "rel"]]
    return out.astype({"issue_id": "int64", "function_id": "int64", "other_function_id": "int64"})


def graphs_for(df: pd.DataFrame, links: dict[str, pd.DataFrame], relations: list[str]) -> dict:
    rel_id = {r: i for i, r in enumerate(relations)}
    out = {}
    for (repo, issue), g in df.groupby(["repo", "issue_id"], sort=True):
        pos = pd.Series(np.arange(len(g)), index=g.function_id.to_numpy())
        L = links[repo]
        L = L[(L.issue_id == issue) & L.rel.isin(relations)].drop_duplicates()
        edges = {}
        for r, lr in L.groupby("rel"):
            dst, src = pos.reindex(lr.function_id).to_numpy(), pos.reindex(lr.other_function_id).to_numpy()
            assert not (np.isnan(dst).any() or np.isnan(src).any()), f"{repo} {issue}: link outside the shortlist"
            edges[rel_id[r]] = (src.astype(np.int64), dst.astype(np.int64))
        out[(repo, int(issue))] = issue_graph(g.score.to_numpy(), g.tfidf.to_numpy(), g.label.to_numpy(), edges)
    return out


def cross_fit(graphs: dict, keys: list, num_relations: int, seed: int, cfg: TrainConfig) -> dict:
    """5-fold CV over issues: train on 4 folds (20% of them held out for early stopping), score the 5th."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(keys)) % K_FOLDS
    scores = {}
    for k in range(K_FOLDS):
        tr = [keys[i] for i in np.flatnonzero(fold != k) if bool(graphs[keys[i]].y.any())]
        tr = [tr[i] for i in rng.permutation(len(tr))]
        n_stop = int(round(STOP_FRAC * len(tr)))
        model = train_reranker([graphs[x] for x in tr[n_stop:]], [graphs[x] for x in tr[:n_stop]],
                               num_relations, seed=seed * 100 + k, cfg=cfg)
        held = [keys[i] for i in np.flatnonzero(fold == k)]
        for key, s in zip(held, predict(model, [graphs[x] for x in held])):
            scores[key] = s
    return scores


def recalls(df: pd.DataFrame, scores: dict | None) -> pd.Series:
    d = df.copy()
    if scores is not None:
        d["score"] = np.concatenate([scores[(r, int(i))] for (r, i), _ in d.groupby(["repo", "issue_id"], sort=True)])
        d = d.sort_values(["repo", "issue_id"], kind="stable")
    return issue_recalls(d).set_index(["repo", "issue_id"])["R@10"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--tfidf", type=Path, required=True)
    ap.add_argument("--dataset", default="dev6")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    work = Path(os.environ["CS224W_WORK"])
    print(f"scores {a.scores.parent.name} sha256 {sha(a.scores)}")
    print(f"tfidf  {a.tfidf.parent.name} sha256 {sha(a.tfidf)}")
    df = load_scores(a.scores, a.tfidf).sort_values(["repo", "issue_id"], kind="stable").reset_index(drop=True)
    ds = runs.load_dataset(a.dataset, ROOT)
    links, cands = {}, {}
    for repo in sorted(df.repo.unique()):
        e = ds["exports"][repo]
        folder = export_folder(work, repo, e["id"])
        assert (folder / "fingerprint.txt").read_text().strip() == e["fingerprint"], repo
        val_ids = set(df.issue_id[df.repo == repo].astype(int))
        cands[repo] = pd.read_parquet(folder / "db" / "candidates.parquet")
        cands[repo] = cands[repo][cands[repo].issue_id.astype(int).isin(val_ids)]
        for i in val_ids:   # the scored candidates are the export's shortlist
            assert set(cands[repo].function_id[cands[repo].issue_id == i].astype(int)) == \
                set(df.function_id[(df.repo == repo) & (df.issue_id == i)]), (repo, i)
        links[repo] = link_table(work, repo, cands[repo], val_ids)
    allL = pd.concat(links.values())
    print("links on validation shortlists:", allL.drop_duplicates().rel.value_counts().to_dict())
    for b in (ONE_LINK, TWO_LINK):
        print(f"rule build {b} manifest sha256 {sha(work / 'rules' / b / 'manifest.json')[:16]}")

    keys = sorted({(r, int(i)) for r, i in zip(df.repo, df.issue_id)})
    assert len(keys) == 104, len(keys)
    base = recalls(df, None)
    print(f"a rt: R@10 {base.mean():.4f}")
    cfg = TrainConfig()
    a.out.mkdir(parents=True, exist_ok=True)
    per = {"rt": [base] * a.seeds}
    for arm, rels in ARMS.items():
        per[arm] = []
        for seed in range(a.seeds):
            L = links
            if arm.endswith("_shuf"):   # one permutation per issue relabels every edge type the same way
                L = {r: runs.shuffle_rule_links(links[r], cands[r], seed) for r in links}
            graphs = graphs_for(df, L, rels)
            sc = cross_fit(graphs, keys, len(rels), seed, cfg)
            per[arm].append(recalls(df, sc))
            print(f"{arm:10s} seed {seed}: R@10 {per[arm][-1].mean():.4f}", flush=True)
    rows = []
    mean_issue = {arm: pd.concat(v, axis=1).mean(axis=1) for arm, v in per.items()}
    for arm, v in per.items():
        m = np.array([s.mean() for s in v])
        c = paired_comparison(mean_issue[arm].values, mean_issue["rt"].values)
        rows.append({"arm": arm, "r10_mean": m.mean(), "r10_sd": m.std(ddof=1) if len(m) > 1 else 0.0,
                     "r10_min": m.min(), "r10_max": m.max(), "vs_rt": c["mean_diff"], "lo": c["ci_low"],
                     "hi": c["ci_high"], "w/t/l": f"{c['wins']}/{c['ties']}/{c['losses']}"})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    for x, y in (("gnn_all", "gnn_shuf"), ("gnn_all", "mlp"), ("gnn_code", "gnn_shuf"), ("gnn_rules", "gnn_rules_shuf"),
                 ("gnn_rules", "mlp")):
        c = paired_comparison(mean_issue[x].values, mean_issue[y].values)
        print(f"{x} - {y}: {c['mean_diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] "
              f"w/t/l {c['wins']}/{c['ties']}/{c['losses']}")
    best = table[table.arm != "rt"].sort_values("vs_rt").iloc[-1]
    met = best.vs_rt >= WIN_GAIN and best.lo > 0
    print(f"Win rule (+{WIN_GAIN} over RT, interval above 0): {'MET' if met else 'NOT MET'} (best arm {best.arm})")
    pd.DataFrame({arm: s for arm, s in mean_issue.items()}).to_csv(a.out / "per_issue_r10_seedmean.csv")
    table.to_csv(a.out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
