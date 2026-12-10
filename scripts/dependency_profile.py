"""E05 measurement: at what dependency level are an issue's changed functions linked, on training and validation
issues separately (dev6 exports). Test-split task files are never opened.

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/dependency_profile.py --out <folder>

Writes pairs.csv (one row per pair, gold and control), levels.csv (the profile by split and level), coverage.csv (per
changed function: is another changed function of the same issue reachable at that level) and prints the tables.
Control: random pairs of the same issue's shortlisted candidates (up to 300 per issue, seed 0), same facts and dates.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rule_aware_rt import runs  # noqa: E402
from rule_aware_rt.dependency_profile import (LEVELS, call_distances, call_graph, directory_of,  # noqa: E402
                                              lineage_roots, package_of, pair_levels)

SPLITS = ("train", "val")      # never "test"
CONTROL_PAIRS = 300


def as_int(s: pd.Series) -> np.ndarray:
    return s.astype("float64").fillna(-1).astype(np.int64).to_numpy()


def repo_profile(folder: Path, repo: str, rng: np.random.Generator) -> pd.DataFrame:
    db = folder / "db"
    fn = pd.read_parquet(db / "functions.parquet", columns=["function_id", "file_id", "class_id", "previous_version_id"])
    cl = pd.read_parquet(db / "classes.parquet", columns=["class_id", "previous_version_id"])
    fi = pd.read_parquet(db / "files.parquet", columns=["file_id", "path", "previous_version_id"])
    flin = lineage_roots(fn.function_id.to_numpy(), as_int(fn.previous_version_id))
    clin = lineage_roots(cl.class_id.to_numpy(), as_int(cl.previous_version_id))
    filin = lineage_roots(fi.file_id.to_numpy(), as_int(fi.previous_version_id))
    f_cls, f_fil = as_int(fn.class_id), as_int(fn.file_id)
    v_cls = np.where(f_cls >= 0, clin[np.maximum(f_cls, 0)], -1)
    v_fil = np.where(f_fil >= 0, filin[np.maximum(f_fil, 0)], -1)
    paths = fi.path.to_numpy()
    v_dir = np.array([directory_of(paths[f]) if f >= 0 else "" for f in f_fil], dtype=object)
    v_pkg = np.array([package_of(paths[f]) if f >= 0 else "" for f in f_fil], dtype=object)

    calls = pd.read_parquet(db / "calls.parquet")
    c_u, c_v, c_t = flin[calls.caller_id.to_numpy()], flin[calls.callee_id.to_numpy()], calls.time.to_numpy()
    co = pd.read_parquet(db / "cochange.parquet")
    o_u, o_v, o_t = flin[co.function_id.to_numpy()], flin[co.other_function_id.to_numpy()], co.time.to_numpy()
    when = pd.read_parquet(db / "issues.parquet").set_index("issue_id").time
    cands = pd.read_parquet(db / "candidates.parquet", columns=["issue_id", "function_id"])
    cand_of = cands.groupby("issue_id").function_id.apply(lambda s: s.to_numpy())

    out = []
    for split in SPLITS:
        task = pd.read_parquet(folder / "tasks" / "issue-functions" / f"{split}.parquet")
        for issue, gold in zip(task.issue_id, task.function_id):
            t = when[issue]
            gold = np.unique(np.asarray(gold, np.int64))
            cand = cand_of.get(issue, np.zeros(0, np.int64))
            # per lineage attributes from the versions this issue mentions (gold versions win)
            vers = np.concatenate([cand, gold])
            lin = flin[vers]
            cls = dict(zip(lin, v_cls[vers])); fil = dict(zip(lin, v_fil[vers]))
            dirs = dict(zip(lin, v_dir[vers])); pkg = dict(zip(lin, v_pkg[vers]))
            g_lin = np.unique(flin[gold])
            pairs = {"gold": np.array([(a, b) for k, a in enumerate(g_lin) for b in g_lin[k + 1:]], np.int64).reshape(-1, 2)}
            c_lin = np.unique(flin[cand])
            if len(c_lin) >= 2:
                a = rng.choice(len(c_lin), (CONTROL_PAIRS, 2))
                a = a[a[:, 0] != a[:, 1]]
                pairs["control"] = np.unique(np.sort(c_lin[a], axis=1), axis=0)
            if not any(len(p) for p in pairs.values()):
                continue
            before = c_t < t
            g = call_graph(c_u[before], c_v[before], len(flin))
            srcs = np.unique(np.concatenate([p[:, 0] for p in pairs.values() if len(p)]))
            dist = call_distances(g, srcs)
            ob = o_t < t
            cochange = set(zip(np.minimum(o_u[ob], o_v[ob]).tolist(), np.maximum(o_u[ob], o_v[ob]).tolist()))
            for kind, p in pairs.items():
                if len(p):
                    out.append(pair_levels(p, dist, cls, fil, dirs, pkg, cochange).assign(
                        repo=repo, split=split, issue_id=int(issue), kind=kind, n_gold=len(g_lin)))
    return pd.concat(out, ignore_index=True)


def coverage(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per changed function (in issues with >= 2): is some other changed function of the issue linked at this level."""
    g = pairs[pairs.kind == "gold"]
    both = pd.concat([g.rename(columns={"u": "f"}).drop(columns="v"), g.rename(columns={"v": "f"}).drop(columns="u")])
    d = both.call_distance
    both = both.assign(**{"call-1": d == 1, "call<=2": d.between(1, 2), "call<=3": d.between(1, 3),
                          "class": both.same_class, "file": both.same_file, "directory": both.same_directory,
                          "package": both.same_package, "co-change": both.cochange_before,
                          "class/file/call-1/co-change": (d == 1) | both.same_class | both.same_file | both.cochange_before})
    cols = ["call-1", "call<=2", "call<=3", "class", "file", "directory", "package", "co-change",
            "class/file/call-1/co-change"]
    per_f = both.groupby(["split", "repo", "issue_id", "f"])[cols].any().reset_index()
    return per_f.groupby("split")[cols].mean().T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dev6")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    work = Path(os.environ["CS224W_WORK"])
    ds = runs.load_dataset(a.dataset, ROOT)
    rng = np.random.default_rng(0)
    parts = []
    for repo in sorted(ds["exports"]):
        e = ds["exports"][repo]
        folder = work / "repos" / repo / e["id"] / f"grepo-{repo}"
        assert (folder / "fingerprint.txt").read_text().strip() == e["fingerprint"], repo
        zp = work / "repos" / repo / f"{e['id']}.zip"
        print(f"{repo}: export {e['id']} fingerprint ok; zip sha256 "
              f"{hashlib.sha256(zp.read_bytes()).hexdigest()[:12] if zp.exists() else 'n/a'}", flush=True)
        parts.append(repo_profile(folder, repo, rng))
    pairs = pd.concat(parts, ignore_index=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(a.out / "pairs.csv", index=False)
    pd.set_option("display.width", 200)

    n = pairs.groupby(["split", "kind"]).agg(issues=("issue_id", lambda s: s.groupby(pairs.loc[s.index, "repo"]).nunique().sum()),
                                             pairs=("u", "size"))
    print("\nIssues with at least one pair, and pairs:\n" + n.to_string())
    # profile: share of pairs whose finest level is L, and share linked at L or finer (cumulative), gold vs control
    rows = []
    for (split, kind), g in pairs.groupby(["split", "kind"]):
        # weight each issue equally so one 66-function issue does not dominate
        w = 1.0 / g.groupby(["repo", "issue_id"]).u.transform("size")
        tot = w.sum()
        cum = 0.0
        for lev in LEVELS:
            share = w[g.finest_level == lev].sum() / tot
            cum += share
            rows.append({"split": split, "kind": kind, "level": lev, "share": share, "cumulative": cum})
        rows.append({"split": split, "kind": kind, "level": "co-change before (any)",
                     "share": w[g.cochange_before].sum() / tot, "cumulative": np.nan})
    lv = pd.DataFrame(rows)
    wide = lv.pivot_table(index="level", columns=["split", "kind"], values="share", sort=False)
    wide = wide.reindex(LEVELS + ["co-change before (any)"])
    for s in ("train", "val"):
        wide[(s, "lift")] = wide[(s, "gold")] / wide[(s, "control")]
    print("\nFinest level linking two changed functions (issue-weighted share of pairs), gold vs random shortlist pairs:")
    print(wide.round(3).to_string())
    lv.to_csv(a.out / "levels.csv", index=False)
    cov = coverage(pairs)
    print("\nPer changed function (issues with >= 2 changed): share with another changed function linked at the level:")
    print(cov.round(3).to_string())
    cov.to_csv(a.out / "coverage.csv")
    byrepo = pairs[pairs.kind == "gold"].groupby(["repo", "split"]).finest_level.value_counts(normalize=True).unstack().fillna(0)
    byrepo = byrepo.reindex(columns=[l for l in LEVELS if l in byrepo.columns])
    print("\nGold pairs by repository (pair-weighted):\n" + byrepo.round(3).to_string())
    byrepo.to_csv(a.out / "by_repo.csv")


if __name__ == "__main__":
    main()
