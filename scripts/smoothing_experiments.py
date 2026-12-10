"""E21 (traceback-dependent smoothing weights) and E22 (sibling aggregator) on dev6 validation.

Reads the per-issue features written by scripts/smoothing_features.py (train and val issues only; test was never
scored). Every weight and every choice is fitted on TRAIN issues of each repository; validation is scored once.

    python scripts/smoothing_experiments.py --feats <dir> [--spec <rule build spec.json>] [--out <dir>]

--spec points at the dev6 rule build's spec.json; with it the baseline is checked issue by issue against the graph
smoothing scores saved in each export (results/<repo>_baseline_scores.parquet, validation rows only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rule_aware_rt import graph_smoothing as gs   # noqa: E402
from rule_aware_rt.metrics import paired_comparison   # noqa: E402

REPOS = ("attrs", "dynaconf", "flask", "jupyter-ai", "poetry", "twine")
EXT_BETA = (0.0, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
CONTROL_SEEDS = 10
MIN_GROUP = 5   # a weight set is fitted on a group only if it has at least this many train issues


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def val_r10(feats, weights, sib="mean"):
    return np.array([gs.r10(f, gs.smooth(f, *weights, sib)) for f in feats])


def compare(name, new, base):
    c = paired_comparison(new, base)
    return {"comparison": name, "new": new.mean(), "base": base.mean(), "delta": c["mean_diff"], "ci_low": c["ci_low"],
            "ci_high": c["ci_high"], "w/t/l": f"{c['wins']}/{c['ties']}/{c['losses']}", "wilcoxon_p": c["wilcoxon_p"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--feats", type=Path, required=True)
    p.add_argument("--spec", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    data = {}
    for r in REPOS:
        path = a.feats / f"{r}.pkl"
        print(f"input {path.name} sha256 {sha(path)[:12]}")
        d = pickle.load(open(path, "rb"))["issues"]
        assert not any(f["split"] == "test" for f in d)
        data[r] = {s: [f for f in d if f["split"] == s] for s in ("train", "val")}
    keys = [(r, f["issue_key"]) for r in REPOS for f in data[r]["val"]]
    print(f"validation issues: {len(keys)}")

    # ---------------- baseline S03: one weight set per repository, notebook grid, sibling mean ----------------
    base_w = {r: gs.grid_search(data[r]["train"])[1] for r in REPOS}
    base = np.concatenate([val_r10(data[r]["val"], base_w[r]) for r in REPOS])
    print("\nS03 weights (alpha calls, beta siblings, gamma co-change), fitted on train:")
    for r in REPOS:
        print(f"  {r:10s} {base_w[r]}")
    print(f"S03 validation R@10 = {base.mean():.4f} over {len(base)} issues")
    if a.spec:
        spec = json.load(open(a.spec))
        saved = []
        for r in REPOS:
            e = Path(spec["repos"][r]["export"])
            bs = pd.read_parquet(e / "results" / f"{r}_baseline_scores.parquet")
            bs = bs[(bs.split == "val") & (bs.method == "graph_smoothing")]
            gold = pd.read_parquet(e / "eval_issue_gold.parquet").set_index("issue_id").issue_key
            for iid, g in bs.groupby("issue_id"):
                top = g.sort_values("rank").head(10)
                saved.append(((r, int(gold[iid])), top.label.sum() / g.n_gold.iloc[0]))
        saved = dict(saved)
        s = np.array([saved[k] for k in keys])
        print(f"saved export scores: validation R@10 = {s.mean():.4f}; issues that differ from this rerun: "
              f"{int((np.abs(s - base) > 1e-9).sum())}")

    rows = []
    # ---------------- E22: sibling aggregator picked on train ----------------
    print("\nE22: pooled TRAIN R@10 per sibling aggregator (each repo's weights fitted on its train issues, "
          f"beta grid {EXT_BETA})")
    e22 = {}
    for agg in gs.AGGREGATORS:
        w = {r: gs.grid_search(data[r]["train"], agg, beta_grid=EXT_BETA)[1] for r in REPOS}
        tr = np.concatenate([val_r10(data[r]["train"], w[r], agg) for r in REPOS])
        va = np.concatenate([val_r10(data[r]["val"], w[r], agg) for r in REPOS])
        e22[agg] = (tr.mean(), w, va)
        print(f"  {agg:12s} train {tr.mean():.4f}  weights {w}")
    picked = max(gs.AGGREGATORS, key=lambda g: (e22[g][0], g == "mean"))
    print(f"picked on train: {picked}")
    rows.append(compare(f"E22 picked aggregator ({picked}) vs S03", e22[picked][2], base))
    rows.append(compare("E22 control: mean with the same extended beta grid vs S03", e22["mean"][2], base))
    for agg in gs.AGGREGATORS:   # descriptive only: not used to choose anything
        if agg != picked:
            rows.append(compare(f"E22 (descriptive, not picked) {agg} vs S03", e22[agg][2], base))

    # ---------------- E21: one weight set per issue kind (traceback or not) ----------------
    print("\nE21: train issues with a traceback, and the weights fitted on each group (notebook grid, sibling mean)")

    def two_sets(group_of_train, group_of_val):
        out = []
        for r in REPOS:
            tr, va = data[r]["train"], data[r]["val"]
            w = {}
            for g in (True, False):
                grp = [f for f, m in zip(tr, group_of_train[r]) if m == g]
                w[g] = gs.grid_search(grp)[1] if len(grp) >= MIN_GROUP else base_w[r]
            out.append(np.array([gs.r10(f, gs.smooth(f, *w[m])) for f, m in zip(va, group_of_val[r])]))
        return np.concatenate(out), w

    tb_tr = {r: [f["traceback"] for f in data[r]["train"]] for r in REPOS}
    tb_va = {r: [f["traceback"] for f in data[r]["val"]] for r in REPOS}
    differ = 0
    for r in REPOS:
        tr = data[r]["train"]
        wt = gs.grid_search([f for f in tr if f["traceback"]])[1] if sum(tb_tr[r]) >= MIN_GROUP else None
        wn = gs.grid_search([f for f in tr if not f["traceback"]])[1] if len(tr) - sum(tb_tr[r]) >= MIN_GROUP else None
        differ += wt is not None and wn is not None and wt != wn
        print(f"  {r:10s} train {sum(tb_tr[r])}/{len(tr)} traceback, val {sum(tb_va[r])}/{len(tb_va[r])}; "
              f"weights traceback {wt}, no traceback {wn}, shared {base_w[r]}")
    print(f"repositories whose two train-fitted weight sets differ: {differ} of {len(REPOS)}")
    e21, _ = two_sets(tb_tr, tb_va)
    ctrl = []
    for seed in range(CONTROL_SEEDS):
        rng = np.random.default_rng(seed)
        rnd_tr = {r: list(rng.permutation(tb_tr[r])) for r in REPOS}   # same group sizes, random members
        rnd_va = {r: list(rng.permutation(tb_va[r])) for r in REPOS}
        ctrl.append(two_sets(rnd_tr, rnd_va)[0])
    ctrl = np.mean(ctrl, axis=0)
    rows.append(compare("E21 two weight sets (traceback split) vs S03", e21, base))
    rows.append(compare(f"E21 two weight sets vs control (random split, same sizes, mean of {CONTROL_SEEDS} seeds)",
                        e21, ctrl))
    rows.append(compare("E21 control (random split) vs S03", ctrl, base))
    tb = np.array([f["traceback"] for r in REPOS for f in data[r]["val"]])
    for flag, label in ((True, "with traceback"), (False, "without traceback")):
        if tb[flag == tb].size:
            rows.append(compare(f"E21 two sets vs S03, val issues {label} only (n={int((tb == flag).sum())})",
                                e21[tb == flag], base[tb == flag]))

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print("\n" + table.round(4).to_string(index=False))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.out / "e21_e22_summary.csv", index=False)
        per = pd.DataFrame(keys, columns=["repo", "issue_key"]).assign(
            s03=base, e21_two_sets=e21, e21_control=ctrl, **{f"e22_{g}": e22[g][2] for g in gs.AGGREGATORS})
        per.to_csv(a.out / "e21_e22_per_issue_val.csv", index=False)
        print(f"wrote {a.out}/e21_e22_summary.csv and e21_e22_per_issue_val.csv")


if __name__ == "__main__":
    main()
