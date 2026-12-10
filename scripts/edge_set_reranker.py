"""E06 laptop experiment: a learned graph re-ranker (two RGCNConv layers) whose one changed factor is the edge set:
none / raw relations / rule links / raw + rules, with shuffled-rule controls. Scored on the 104 dev6 validation
issues by cross-fitting (each issue is scored by a model that never saw its labels). Test rows are dropped as soon
as a file is read.

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/edge_set_reranker.py --condition text --folds issue \
        --scores <R0 s0 per_candidate.parquet> [<R0 s1> <R0 s2>] --tfidf <TF-IDF per_candidate.parquet> --out <dir>

Conditions:
    text  "separate graph model, not RT": node features are the TF-IDF score and rank only; the output is TF-IDF's
          standardised score + a learned correction. R0's file is read only for the shortlist and the labels.
          Model seeds 0, 1, 2.
    rt    stacked on RT (as E33): node features are RT's and TF-IDF's scores and ranks; seed i uses R0 seed i's
          scores (one --scores file per seed).
Folds: issue (5 random folds, fold seed = model seed) or repo (leave-one-repo-out, 6 folds).

Arms (sheet row E06: A0 none, A1 raw, A2 rules, A3 raw + rules):
    mlp             A0  no edges (node features only)
    raw             A1  raw relations: calls, sameClass, sameFile, co-change (the row's baseline)
    rules           A2  rule links: one-link rules at confidence >= 0.10 and chain rules at >= 0.10
    rules_shuf          A2 with the rule links shuffled within each issue's shortlist
    raw_rules       A3  raw + rules (the row's new arm)
    raw_rules_shuf      raw real + rule links shuffled (the matched control for A3)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gnn_reranker import (ONE_LINK, TWO_LINK, export_folder, link_table, load_scores, recalls,  # noqa: E402
                          sha)
from rule_aware_rt import runs  # noqa: E402
from rule_aware_rt.edge_set_reranker import assign_folds, protocol_verdict, shuffle_only, text_issue_graph  # noqa: E402
from rule_aware_rt.gnn_reranker import TrainConfig, issue_graph, predict, train_reranker  # noqa: E402
from rule_aware_rt.metrics import paired_comparison  # noqa: E402

RAW = ["calls", "sameClass", "sameFile", "cochange"]
RULES = ["rule1", "chain"]
ARMS = {"mlp": [], "raw": RAW, "rules": RULES, "rules_shuf": RULES, "raw_rules": RAW + RULES,
        "raw_rules_shuf": RAW + RULES}
COMPARISONS = [("raw_rules", "raw", "primary: A3 raw+rules vs A1 raw"),
               ("rules", "rules_shuf", "condition 2: A2 rules vs A2 shuffled"),
               ("raw_rules", "raw_rules_shuf", "A3 vs A3 with rules shuffled"),
               ("raw", "mlp", "A1 raw vs A0 none"), ("rules", "mlp", "A2 rules vs A0 none"),
               ("raw_rules", "mlp", "A3 vs A0 none")]
STOP_FRAC = 0.2
WIN_GAIN = 0.05


def graphs_for(df, links, relations, condition):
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
        if condition == "text":
            out[(repo, int(issue))] = text_issue_graph(g.tfidf.to_numpy(), g.label.to_numpy(), edges)
        else:
            out[(repo, int(issue))] = issue_graph(g.score.to_numpy(), g.tfidf.to_numpy(), g.label.to_numpy(), edges)
    return out


def cross_fit(graphs, keys, fold, num_relations, seed, cfg):
    rng = np.random.default_rng(seed + 7919)
    scores = {}
    for k in np.unique(fold):
        tr = [keys[i] for i in np.flatnonzero(fold != k) if bool(graphs[keys[i]].y.any())]
        tr = [tr[i] for i in rng.permutation(len(tr))]
        n_stop = int(round(STOP_FRAC * len(tr)))
        model = train_reranker([graphs[x] for x in tr[n_stop:]], [graphs[x] for x in tr[:n_stop]],
                               num_relations, seed=seed * 100 + int(k), cfg=cfg)
        held = [keys[i] for i in np.flatnonzero(fold == k)]
        for key, s in zip(held, predict(model, [graphs[x] for x in held])):
            scores[key] = s
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["text", "rt"], required=True)
    ap.add_argument("--folds", choices=["issue", "repo"], default="issue")
    ap.add_argument("--scores", type=Path, nargs="+", required=True)
    ap.add_argument("--tfidf", type=Path, required=True)
    ap.add_argument("--dataset", default="dev6")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    work = Path(os.environ["CS224W_WORK"])
    for p in a.scores:
        print(f"scores {p.parent.name} sha256 {sha(p)}")
    print(f"tfidf  {a.tfidf.parent.name} sha256 {sha(a.tfidf)}")
    if a.condition == "rt":
        assert len(a.scores) == a.seeds, "condition rt needs one R0 scores file per seed"
    dfs = [load_scores(p, a.tfidf).sort_values(["repo", "issue_id", "function_id"], kind="stable")
           .reset_index(drop=True) for p in a.scores]
    for d in dfs[1:]:   # every R0 seed scores the same shortlist with the same labels
        assert d[["repo", "issue_id", "function_id", "label"]].equals(dfs[0][["repo", "issue_id", "function_id", "label"]])
    df0 = dfs[0]
    ds = runs.load_dataset(a.dataset, ROOT)
    links, cands = {}, {}
    for repo in sorted(df0.repo.unique()):
        e = ds["exports"][repo]
        folder = export_folder(work, repo, e["id"])
        assert (folder / "fingerprint.txt").read_text().strip() == e["fingerprint"], repo
        val_ids = set(df0.issue_id[df0.repo == repo].astype(int))
        c = pd.read_parquet(folder / "db" / "candidates.parquet")
        cands[repo] = c[c.issue_id.astype(int).isin(val_ids)]
        for i in val_ids:
            assert set(cands[repo].function_id[cands[repo].issue_id == i].astype(int)) == \
                set(df0.function_id[(df0.repo == repo) & (df0.issue_id == i)]), (repo, i)
        links[repo] = link_table(work, repo, cands[repo], val_ids)
    print("links on validation shortlists:", pd.concat(links.values()).drop_duplicates().rel.value_counts().to_dict())
    for b in (ONE_LINK, TWO_LINK):
        print(f"rule build {b} manifest sha256 {sha(work / 'rules' / b / 'manifest.json')[:16]}")

    keys = sorted({(r, int(i)) for r, i in zip(df0.repo, df0.issue_id)})
    assert len(keys) == 104, len(keys)
    cfg = TrainConfig()
    a.out.mkdir(parents=True, exist_ok=True)

    def df_for(seed):
        d = dfs[seed] if a.condition == "rt" else df0
        return d.sort_values(["repo", "issue_id"], kind="stable")

    alone = []
    for seed in range(a.seeds):
        d = df_for(seed).copy()
        if a.condition == "text":
            d["score"] = d.tfidf
        alone.append(recalls(d, None))
    per = {"alone": alone}
    print(f"scorer alone ({a.condition}): " + " ".join(f"{s.mean():.4f}" for s in alone))
    for arm, rels in ARMS.items():
        per[arm] = []
        for seed in range(a.seeds):
            L = links
            if arm.endswith("_shuf"):   # only the rule edge types are relabeled; raw edges stay real
                L = {r: shuffle_only(links[r], set(RULES), lambda x, r=r: runs.shuffle_rule_links(x, cands[r], seed))
                     for r in links}
            d = df_for(seed)
            graphs = graphs_for(d, L, rels, a.condition)
            fold = assign_folds(keys, a.folds, seed)
            sc = cross_fit(graphs, keys, fold, len(rels), seed, cfg)
            per[arm].append(recalls(d, sc))
            print(f"{arm:15s} seed {seed}: R@10 {per[arm][-1].mean():.4f}", flush=True)

    long = pd.concat([s.rename("R@10").reset_index().assign(arm=arm, seed=i) for arm, v in per.items()
                      for i, s in enumerate(v)], ignore_index=True)
    long.to_csv(a.out / "per_issue_per_seed_r10.csv", index=False)
    mean_issue = {arm: pd.concat(v, axis=1).mean(axis=1) for arm, v in per.items()}
    seed_means = {arm: [s.mean() for s in v] for arm, v in per.items()}
    rows = []
    for arm in per:
        m = np.array(seed_means[arm])
        c = paired_comparison(mean_issue[arm].values, mean_issue["alone"].values)
        rows.append({"arm": arm, "r10_mean": m.mean(), "r10_sd": m.std(ddof=1), "r10_min": m.min(), "r10_max": m.max(),
                     "vs_alone": c["mean_diff"], "lo": c["ci_low"], "hi": c["ci_high"],
                     "w/t/l": f"{c['wins']}/{c['ties']}/{c['losses']}"})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(f"\n== condition {a.condition}, folds {a.folds}, {a.seeds} seeds ==")
    print(table.round(4).to_string(index=False))
    comp = []
    for x, y, what in COMPARISONS:
        c = paired_comparison(mean_issue[x].values, mean_issue[y].values)
        ahead = sum(n > b for n, b in zip(seed_means[x], seed_means[y]))
        v = protocol_verdict(c["ci_low"], c["ci_high"], seed_means[x], seed_means[y])
        win = c["mean_diff"] >= WIN_GAIN and c["ci_low"] > 0
        comp.append({"comparison": f"{x} - {y}", "what": what, "diff": c["mean_diff"], "lo": c["ci_low"],
                     "hi": c["ci_high"], "w/t/l": f"{c['wins']}/{c['ties']}/{c['losses']}",
                     "seeds_ahead": f"{ahead}/{a.seeds}", "protocol": v, "team_win": win})
    comp = pd.DataFrame(comp)
    print(comp.round(4).to_string(index=False))
    p1 = comp.iloc[0].protocol == "beats"
    p2 = comp.iloc[1].protocol == "beats"
    print(f"Row E06 pass rule (A3 > A1 AND A2 > A2-shuffled, protocol section 5): {'PASS' if p1 and p2 else 'FAIL'}")
    table.to_csv(a.out / "summary.csv", index=False)
    comp.to_csv(a.out / "comparisons.csv", index=False)


if __name__ == "__main__":
    main()
