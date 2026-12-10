"""E19 and E23: hierarchy terms (file, directory, component) added to graph smoothing (S03), validation only.

Reads the per-repository files of scripts/e19_e23_dump.py (train and validation issues only; test was never saved).

    S03     = text + alpha*calls + beta*siblings + gamma*cochange          (notebook 01's weights, chosen on train)
    E19 new = S03 + w_file*pool_file + w_dir*pool_dir                      (w chosen on train, 0 allowed)
    E19 ctl = same, with file and directory membership shuffled per issue  (group sizes kept; w chosen on train)
    E23 new = S03 + w_file*pool_file + w_comp*pool_comp                    (components: Louvain on pre-validation
                                                                            co-change + call links between files)
    E23 ctl = same, with files assigned to components at random, sizes kept

Weights are chosen per repository on that repository's TRAINING issues (as notebook 01 chooses alpha, beta, gamma):
the grid value with the highest mean train Recall@10, ties to the smallest weight sum. Recall@K counts every changed
function (over the full candidate set, as S03's published number). Ranking ties are broken by function id.

    python scripts/e19_e23_hierarchy.py --dump <dir of e19_<repo>.pkl> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
import zlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rule_aware_rt.hierarchy_smoothing import (component_labels, file_components, pool_others,  # noqa: E402
                                               shuffled_components, shuffled_groups)
from rule_aware_rt.metrics import paired_comparison, rank_by_score, recall_at_k  # noqa: E402

REPOS = ("attrs", "dynaconf", "flask", "jupyter-ai", "poetry", "twine")
GRID = (0, 0.1, 0.25, 0.5, 1.0)          # notebook 01's grid
SEED = 0
WIN_GAIN = 0.05


def r10(issue: dict, score: np.ndarray) -> float:
    return recall_at_k(rank_by_score(issue["function_id"], score), issue["gold"], 10)


def features(issue: dict, comp: dict, comp_shuf: dict) -> dict:
    """The pooled terms of one issue: real and shuffled file / directory / component pooling of TF-IDF."""
    s = issue["text"]
    seed = zlib.crc32(f"{issue['repo']}:{issue['issue_key']}".encode()) + SEED
    comps = component_labels(issue["file"], comp)
    return {"file": pool_others(s, issue["file"]),
            "dir": pool_others(s, issue["directory"]),
            "comp": pool_others(s, comps),
            "file_shuf": pool_others(s, shuffled_groups(issue["file"], seed)),
            "dir_shuf": pool_others(s, shuffled_groups(issue["directory"], seed + 1)),
            "comp_shuf": pool_others(s, component_labels(issue["file"], comp_shuf))}


def choose(train: list, base_key: str, terms: tuple) -> tuple:
    """Grid weights for `terms` with the best mean train Recall@10 (ties: smallest sum, then grid order)."""
    best = None
    for w in product(GRID, repeat=len(terms)):
        r = np.mean([r10(i, i[base_key] + sum(wk * i["feat"][t] for wk, t in zip(w, terms))) for i in train])
        key = (-r, sum(w), w)
        if best is None or key < best[0]:
            best = (key, w, r)
    return best[1], best[2]


ARMS = {  # arm -> terms added to S03 (empty = S03 itself)
    "S03": (),
    "E19_file_dir": ("file", "dir"),
    "E19_ctl_shuffled": ("file_shuf", "dir_shuf"),
    "E23_file_comp": ("file", "comp"),
    "E23_ctl_random_comp": ("file", "comp_shuf"),
}


def run(dump: Path):
    rows, weights, comp_stats = [], [], []
    for repo in REPOS:
        d = pickle.load(open(dump / f"e19_{repo}.pkl", "rb"))
        assert {i["split"] for i in d["issues"]} <= {"train", "val"}, "test issues must not be in the dump"
        comp = file_components(d["file_links"], seed=SEED)
        comp_shuf = shuffled_components(comp, seed=SEED)
        sizes = pd.Series(comp).value_counts()
        comp_stats.append({"repo": repo, "files_linked": len(comp), "components": len(sizes),
                           "largest": int(sizes.max()) if len(sizes) else 0, "val_t0": d["val_t0"]})
        for i in d["issues"]:
            i["s03"] = i["smoothed_nb"]
            i["feat"] = features(i, comp, comp_shuf)
        train = [i for i in d["issues"] if i["split"] == "train"]
        val = [i for i in d["issues"] if i["split"] == "val"]
        for arm, terms in ARMS.items():
            w, tr = choose(train, "s03", terms) if terms else ((), np.mean([r10(i, i["s03"]) for i in train]))
            weights.append({"repo": repo, "arm": arm, "weights": dict(zip(terms, w)), "train_r10": round(tr, 4),
                            "alpha": d["alpha"], "beta": d["beta"], "gamma": d["gamma"]})
            for i in val:
                sc = i["s03"] + sum(wk * i["feat"][t] for wk, t in zip(w, terms))
                rows.append({"repo": repo, "issue_key": i["issue_key"], "arm": arm, "R@10": r10(i, sc)})
    return pd.DataFrame(rows), pd.DataFrame(weights), pd.DataFrame(comp_stats)


def compare(per: pd.DataFrame, new: str, base: str) -> dict:
    w = per.pivot_table(index=["repo", "issue_key"], columns="arm", values="R@10")
    c = paired_comparison(w[new].values, w[base].values)
    return {"new": new, "base": base, "n": c["n"], "new_r10": w[new].mean(), "base_r10": w[base].mean(),
            "delta": c["mean_diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"], "wins": c["wins"],
            "ties": c["ties"], "losses": c["losses"], "wilcoxon_p": c["wilcoxon_p"],
            "team_win": c["mean_diff"] >= WIN_GAIN and c["ci_low"] > 0}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dump", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    dump, out = Path(args.dump), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for repo in REPOS:
        f = dump / f"e19_{repo}.pkl"
        print(f"input {f.name} sha256 {hashlib.sha256(f.read_bytes()).hexdigest()[:12]}")
    per, weights, comps = run(dump)
    per.to_csv(out / "e19_e23_per_issue.csv", index=False)
    weights.to_csv(out / "e19_e23_weights.csv", index=False)
    print(comps.to_string(index=False))
    print(weights.to_string(index=False))
    summary = pd.DataFrame([compare(per, *pair) for pair in (
        ("E19_file_dir", "S03"), ("E19_file_dir", "E19_ctl_shuffled"), ("E19_ctl_shuffled", "S03"),
        ("E23_file_comp", "E19_file_dir"), ("E23_file_comp", "E23_ctl_random_comp"), ("E23_file_comp", "S03"))])
    summary.to_csv(out / "e19_e23_summary.csv", index=False)
    print(per.groupby("arm")["R@10"].agg(["size", "mean"]).round(4).to_string())
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
