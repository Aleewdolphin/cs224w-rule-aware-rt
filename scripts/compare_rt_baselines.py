"""Compare fine-tuned RT with every baseline on the same val+test issues, and split recall loss by cause.

Reads per-issue results only (no GPU):
  results/<repo>_per_issue.csv                           notebook 01 (random, TF-IDF, TF-IDF + graph smoothing,
                                                         shortlist coverage), keyed by GREPO issue_key
  results/rule_propagation_per_issue.csv                 notebook 03, keyed by RelBench issue_id
  results/rt_finetune_{plain,rules}_ctx1024_steps480.csv notebook 04, keyed by RelBench issue_id
and each export's eval_issue_gold.parquet to map issue_key <-> issue_id.

Writes:
  results/rt_vs_baselines.csv         Recall@K per method, pooled, for val, test and val+test
  results/rt_vs_baselines_by_repo.csv Recall@10 per method, repo and split
  results/rt_vs_baselines_paired.csv  paired per-issue Recall@10 differences: bootstrap 95% CI, Wilcoxon p
  results/recall_loss_by_cause.csv    Recall@10 lost to the K = 10 cap, to the shortlist and to ranking

Usage (from the repo root): python scripts/compare_rt_baselines.py [path/to/data/relbench]

DATASET=6repo compares the six-repo runs instead (adds flask and poetry): it reads notebook 04's
results/rt_finetune_6repo_{plain,rules}_ctx1024_steps960.csv and notebook 03's results/6repo/rule_propagation_per_issue.csv,
and writes its four CSVs to results/6repo/.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS = Path("results")
RELBENCH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/relbench")
DATASET = os.environ.get("DATASET", "4repo")
assert DATASET in ("4repo", "6repo"), DATASET
OUT = RESULTS if DATASET == "4repo" else RESULTS / DATASET
OUT.mkdir(exist_ok=True)
REPOS = ["twine", "jupyter-ai", "dynaconf", "attrs"] + (["flask", "poetry"] if DATASET == "6repo" else [])
K = ["R@1", "R@5", "R@10"]
RT_RUN = "ctx1024_steps480" if DATASET == "4repo" else "ctx1024_steps960"
RT_PREFIX = "" if DATASET == "4repo" else f"{DATASET}_"
SEED, BOOT = 0, 10_000

TFIDF, SMOOTH, RULEPROP = "TF-IDF text match", "TF-IDF + graph smoothing", "rule propagation"
ZS, RT, RT_RULES = "RT-J zero-shot", "RT-J fine-tuned, plain", "RT-J fine-tuned, rule tables"
ORDER = ["random", TFIDF, SMOOTH, RULEPROP, ZS, "RT-J zero-shot, rule tables", RT, RT_RULES]

# --- load per-issue results into one long table keyed by (repo, issue_id) ---------------------------------
gold = pd.concat([pd.read_parquet(RELBENCH / f"grepo-{r}" / "eval_issue_gold.parquet").assign(repo=r) for r in REPOS])
gold = gold[gold.split.isin(["val", "test"])][["repo", "issue_id", "issue_key", "split", "n_gold"]]

parts, shortlist = [], []
for r in REPOS:
    p = pd.read_csv(RESULTS / f"{r}_per_issue.csv").assign(repo=r)
    p = p[p.method.isin(["random", TFIDF, SMOOTH])].merge(gold, on=["repo", "issue_key", "split", "n_gold"])
    parts.append(p)
    shortlist.append(p[p.method == TFIDF][["repo", "issue_id", "split", "n_gold", "cov_shortlist"]])
rp = pd.read_csv(OUT / "rule_propagation_per_issue.csv").merge(gold, on=["repo", "issue_id", "split"])
parts.append(rp.assign(method=RULEPROP))
rt_tfidf = {}
for variant in ["plain", "rules"]:
    d = pd.read_csv(RESULTS / f"rt_finetune_{RT_PREFIX}{variant}_{RT_RUN}.csv").merge(gold, on=["repo", "issue_id", "split"])
    rt_tfidf[variant] = d[d.method == TFIDF].set_index(["repo", "issue_id"])["R@10"]
    names = {"RT-J fine-tuned": RT if variant == "plain" else RT_RULES,
             "RT-J zero-shot": ZS if variant == "plain" else "RT-J zero-shot, rule tables"}
    parts.append(d[d.method.isin(names)].assign(method=lambda x: x.method.map(names)))

long = pd.concat(parts)[["repo", "split", "issue_id", "method"] + K]
wide = long.pivot_table(index=["repo", "split", "issue_id"], columns="method", values=K)
wide = wide.reindex(columns=pd.MultiIndex.from_product([K, ORDER]))
assert wide.notna().all().all(), "every method must cover every val/test issue"
n_issues = len(wide)

# notebook 04 re-scores TF-IDF on its own copy of the shortlist; it must match notebook 01 issue by issue
r10 = wide["R@10"].droplevel("split")
for variant, s in rt_tfidf.items():
    assert np.allclose(s.reindex(r10.index), r10[TFIDF]), f"TF-IDF in notebook 04 ({variant}) differs from notebook 01"

# --- pooled and per-repo tables ------------------------------------------------------------------------------
rows = []
for split, sub in [("val", wide.xs("val", level="split", drop_level=False)),
                   ("test", wide.xs("test", level="split", drop_level=False)), ("val+test", wide)]:
    for m in ORDER:
        rows.append({"method": m, "split": split, "issues": len(sub), **{k: sub[(k, m)].mean() for k in K}})
pooled = pd.DataFrame(rows)
pooled.to_csv(OUT / "rt_vs_baselines.csv", index=False)

by_repo = wide["R@10"].groupby(level=["repo", "split"]).mean().reset_index()
by_repo.to_csv(OUT / "rt_vs_baselines_by_repo.csv", index=False)

# --- paired tests --------------------------------------------------------------------------------------------
rng = np.random.default_rng(SEED)


def paired(a, b):
    d = (a - b).to_numpy()
    boots = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nonzero = d[d != 0]
    return {"diff": d.mean(), "ci_low": lo, "ci_high": hi, "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "ties": int((d == 0).sum()), "wilcoxon_p": wilcoxon(nonzero).pvalue if len(nonzero) else 1.0}


PAIRS = [(RT, TFIDF), (RT, SMOOTH), (RT, RULEPROP), (RT_RULES, TFIDF), (RT_RULES, RT), (RT, ZS),
         (SMOOTH, TFIDF), (RULEPROP, TFIDF)]
rows = []
for split, sub in [("val", wide.xs("val", level="split")), ("test", wide.xs("test", level="split")),
                   ("val+test", wide)]:
    for a, b in PAIRS:
        rows.append({"a": a, "b": b, "split": split, "issues": len(sub), **paired(sub[("R@10", a)], sub[("R@10", b)])})
pairs = pd.DataFrame(rows)
pairs.to_csv(OUT / "rt_vs_baselines_paired.csv", index=False)

# --- where Recall@10 is lost -----------------------------------------------------------------------------------
# ceiling_all: a perfect ranking of all candidates (only loses issues with more than 10 changed functions);
# ceiling_shortlist: a perfect ranking of the shortlist. Loss to ranking = ceiling_shortlist - method's Recall@10.
sl = pd.concat(shortlist).set_index(["repo", "issue_id"])
sl["in_shortlist"] = (sl.cov_shortlist * sl.n_gold).round()
sl["ceiling_all"] = sl.n_gold.clip(upper=10) / sl.n_gold
sl["ceiling_shortlist"] = sl.in_shortlist.clip(upper=10) / sl.n_gold
for m in [TFIDF, SMOOTH, RULEPROP, RT, RT_RULES]:
    sl[m] = r10[m].reindex(sl.index)
sl["oracle max(RT plain, TF-IDF)"] = sl[[RT, TFIDF]].max(axis=1)


def loss(g):
    out = {"issues": len(g), "gold": int(g.n_gold.sum()),
           "share_of_gold_in_shortlist": g.in_shortlist.sum() / g.n_gold.sum(),
           "mean_cov_shortlist": g.cov_shortlist.mean(),
           "ceiling_all": g.ceiling_all.mean(), "ceiling_shortlist": g.ceiling_shortlist.mean(),
           "issues_without_gold_in_shortlist": int((g.in_shortlist == 0).sum()),
           "oracle max(RT plain, TF-IDF)": g["oracle max(RT plain, TF-IDF)"].mean()}
    for m in [TFIDF, SMOOTH, RULEPROP, RT, RT_RULES]:
        out[f"R@10 {m}"] = g[m].mean()
        out[f"lost to ranking {m}"] = g.ceiling_shortlist.mean() - g[m].mean()
    out["lost to K=10 cap"] = 1 - g.ceiling_all.mean()
    out["lost to shortlist"] = g.ceiling_all.mean() - g.ceiling_shortlist.mean()
    return pd.Series(out)


causes = pd.concat([sl.groupby(level="repo").apply(loss).T, loss(sl).rename("pooled")], axis=1).T
causes.index.name = "repo"
causes.to_csv(OUT / "recall_loss_by_cause.csv")

# --- print -----------------------------------------------------------------------------------------------------
pd.set_option("display.width", 250)
print(f"{n_issues} val+test issues; TF-IDF in notebook 04 matches notebook 01 on every issue\n")
print(pooled.pivot(index="method", columns="split", values="R@10").loc[ORDER].round(3).to_string(), "\n")
print(pairs[pairs.split == "val+test"].drop(columns="split").round(3).to_string(index=False), "\n")
print(causes.T.round(3).to_string())
