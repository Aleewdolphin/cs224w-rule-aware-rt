"""E27 laptop gate: one learned weight per link type, applied after RT, on R0's saved validation scores.
Cross-fitted over the 104 validation issues exactly as E33 (5 folds at the issue level, fold seed 0..4).

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/typed_score_layer.py --scores <R0 per_candidate.parquet> --out <folder>

Arms (test rows are dropped as soon as the scores file is read):
    rt            R0 alone (must give 0.4073)
    shared        one weight, all code links merged (calls, same class, same file, co-change): E26's layer
    typed3        three weights: calls | same container (same class or same file) | co-change   (the sheet's arm)
    typed5        five weights: calls | same class | same file | co-change | one-link rule links (conf >= 0.10)
    *_shuf        the same arm on links relabeled by one random permutation of each issue's shortlist
                  (runs.shuffle_rule_links, seed = fold seed): same link structure, wrong functions

Links: the one-link rule build's rule_links (conf >= 0.01 holds every one-link template, so templates calls/calls^-1,
sameClass, sameFile, cochange/cochangeOften are exactly those code facts, dated at or before the issue), read through
runs.apply_view, as in E33 (scripts/gnn_reranker.py on exp/e33-gnn-reranker).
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
from rule_aware_rt.metrics import paired_comparison  # noqa: E402
from rule_aware_rt.typed_score_layer import fit, issue_graph, predict  # noqa: E402

ONE_LINK = "pool-dev6_2026-11-11_7e23136"
RULE_CONF = 0.10
CODE_OF = {"calls": "calls", "calls^-1": "calls", "sameClass": "sameClass", "sameFile": "sameFile",
           "cochange": "cochange", "cochangeOften": "cochange"}
# arm -> {link type: relation index}
GROUPS = {
    "shared": {"calls": 0, "sameClass": 0, "sameFile": 0, "cochange": 0},
    "typed3": {"calls": 0, "sameClass": 1, "sameFile": 1, "cochange": 2},
    "typed5": {"calls": 0, "sameClass": 1, "sameFile": 2, "cochange": 3, "rule1": 4},
}
REL_NAMES = {"shared": ["all code links"], "typed3": ["calls", "same container", "co-change"],
             "typed5": ["calls", "same class", "same file", "co-change", "rule links"]}
ARMS = ["shared", "typed3", "typed5", "shared_shuf", "typed3_shuf", "typed5_shuf"]
K_FOLDS = 5
WIN_GAIN = 0.05


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def link_table(work: Path, repo: str, val_ids: set[int]) -> pd.DataFrame:
    """Typed links of one repo's validation issues: issue_id, function_id (receiver), other_function_id (sender), rel."""
    folder = work / "rules" / ONE_LINK
    manifest = json.loads((folder / "manifest.json").read_text())
    rules, links = runs.apply_view(pd.read_parquet(folder / repo / "rules.parquet"),
                                   pd.read_parquet(folder / repo / "rule_links.parquet"),
                                   {"tables": "rules", "rule_min_conf": 0.01}, manifest)
    links = links[links.issue_id.astype(int).isin(val_ids)]
    rules = rules.set_index("rule_id")
    tmpl, conf = links.rule_id.map(rules.template), links.rule_id.map(rules.std_confidence)
    code = tmpl.map(CODE_OF)
    out = pd.concat([links[code.notna()].assign(rel=code[code.notna()]), links[conf >= RULE_CONF].assign(rel="rule1")])
    return out[["issue_id", "function_id", "other_function_id", "rel"]].astype(
        {"issue_id": "int64", "function_id": "int64", "other_function_id": "int64"})


def graphs_for(df: pd.DataFrame, links: dict, group: dict) -> dict:
    R = max(group.values()) + 1
    out = {}
    for (repo, issue), g in df.groupby(["repo", "issue_id"], sort=True):
        pos = pd.Series(np.arange(len(g)), index=g.function_id.to_numpy())
        L = links[repo]
        L = L[(L.issue_id == issue) & L.rel.isin(group)]
        L = L.assign(r=L.rel.map(group))[["function_id", "other_function_id", "r"]].drop_duplicates()  # merged types count once
        edges = {}
        for r, lr in L.groupby("r"):
            dst, src = pos.reindex(lr.function_id).to_numpy(), pos.reindex(lr.other_function_id).to_numpy()
            assert not (np.isnan(dst).any() or np.isnan(src).any()), f"{repo} {issue}: link outside the shortlist"
            edges[int(r)] = (src.astype(np.int64), dst.astype(np.int64))
        out[(repo, int(issue))] = issue_graph(g.score.to_numpy(), g.label.to_numpy(), edges, R)
    return out


def cross_fit(graphs: dict, keys: list, R: int, seed: int):
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(keys)) % K_FOLDS
    scores, weights = {}, []
    for k in range(K_FOLDS):
        model = fit([graphs[keys[i]] for i in np.flatnonzero(fold != k)], R)
        weights.append(model.w.detach().numpy().copy())
        held = [keys[i] for i in np.flatnonzero(fold == k)]
        for key, s in zip(held, predict(model, [graphs[x] for x in held])):
            scores[key] = s
    return scores, weights


def recalls(df: pd.DataFrame, scores: dict | None) -> pd.Series:
    d = df.copy()
    if scores is not None:
        d["score"] = np.concatenate([scores[(r, int(i))] for (r, i), _ in d.groupby(["repo", "issue_id"], sort=True)])
    return issue_recalls(d).set_index(["repo", "issue_id"])["R@10"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--dataset", default="dev6")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    work = Path(os.environ["CS224W_WORK"])
    print(f"scores {a.scores.parent.name} sha256 {sha(a.scores)}")
    s = pd.read_parquet(a.scores)
    df = s[s.split == "val"].sort_values(["repo", "issue_id"], kind="stable").reset_index(drop=True)  # test dropped
    del s
    ds = runs.load_dataset(a.dataset, ROOT)
    links, cands = {}, {}
    for repo in sorted(df.repo.unique()):
        e = ds["exports"][repo]
        folder = work / "repos" / repo / e["id"] / f"grepo-{repo}"
        assert (folder / "fingerprint.txt").read_text().strip() == e["fingerprint"], repo
        val_ids = set(df.issue_id[df.repo == repo].astype(int))
        c = pd.read_parquet(folder / "db" / "candidates.parquet")
        cands[repo] = c[c.issue_id.astype(int).isin(val_ids)]
        for i in val_ids:
            assert set(cands[repo].function_id[cands[repo].issue_id == i].astype(int)) == \
                set(df.function_id[(df.repo == repo) & (df.issue_id == i)]), (repo, i)
        links[repo] = link_table(work, repo, val_ids)
    print("links on validation shortlists:", pd.concat(links.values()).drop_duplicates().rel.value_counts().to_dict())
    print(f"rule build {ONE_LINK} manifest sha256 {sha(work / 'rules' / ONE_LINK / 'manifest.json')[:16]}")

    keys = sorted({(r, int(i)) for r, i in zip(df.repo, df.issue_id)})
    assert len(keys) == 104, len(keys)
    base = recalls(df, None)
    print(f"rt: R@10 {base.mean():.4f}")
    a.out.mkdir(parents=True, exist_ok=True)
    per, wrows = {"rt": [base] * a.seeds}, []
    for arm in ARMS:
        kind = arm.removesuffix("_shuf")
        group = GROUPS[kind]
        per[arm] = []
        for seed in range(a.seeds):
            L = {r: runs.shuffle_rule_links(links[r], cands[r], seed) for r in links} if arm.endswith("_shuf") else links
            sc, ws = cross_fit(graphs_for(df, L, group), keys, max(group.values()) + 1, seed)
            per[arm].append(recalls(df, sc))
            for k, w in enumerate(ws):
                wrows += [{"arm": arm, "seed": seed, "fold": k, "rel": REL_NAMES[kind][j], "w": float(w[j])}
                          for j in range(len(w))]
            print(f"{arm:12s} seed {seed}: R@10 {per[arm][-1].mean():.4f}", flush=True)
    mean_issue = {arm: pd.concat(v, axis=1).mean(axis=1) for arm, v in per.items()}
    rows = []
    for arm, v in per.items():
        m = np.array([x.mean() for x in v])
        c = paired_comparison(mean_issue[arm].values, mean_issue["rt"].values)
        rows.append({"arm": arm, "r10_mean": m.mean(), "r10_sd": m.std(ddof=1), "r10_min": m.min(), "r10_max": m.max(),
                     "vs_rt": c["mean_diff"], "lo": c["ci_low"], "hi": c["ci_high"],
                     "w/t/l": f"{c['wins']}/{c['ties']}/{c['losses']}"})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    pairs = []
    for x, y in (("typed3", "shared"), ("typed5", "shared"), ("typed3", "typed3_shuf"), ("typed5", "typed5_shuf"),
                 ("shared", "shared_shuf"), ("typed5", "typed3")):
        c = paired_comparison(mean_issue[x].values, mean_issue[y].values)
        pairs.append({"a": x, "b": y, "diff": c["mean_diff"], "lo": c["ci_low"], "hi": c["ci_high"],
                      "w/t/l": f"{c['wins']}/{c['ties']}/{c['losses']}", "wilcoxon_p": c["wilcoxon_p"]})
        print(f"{x} - {y}: {c['mean_diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] "
              f"w/t/l {c['wins']}/{c['ties']}/{c['losses']}")
    W = pd.DataFrame(wrows)
    wsum = W.groupby(["arm", "rel"], sort=False).w.agg(["mean", "min", "max"]).reset_index()
    wsum["sign_flip"] = (wsum["min"] < 0) & (wsum["max"] > 0)
    print("\nFitted weights over the 25 fits (5 seeds x 5 folds), on standardised RT scores:")
    print(wsum.round(3).to_string(index=False))
    pd.DataFrame(mean_issue).to_csv(a.out / "per_issue_r10_seedmean.csv")
    table.to_csv(a.out / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(a.out / "pairs.csv", index=False)
    W.to_csv(a.out / "weights.csv", index=False)


if __name__ == "__main__":
    main()
