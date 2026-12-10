"""E19/E23 step 1: run notebook 01 up to its graph-smoothing cell for each repository and save what the scorer needs.

This is the same route E17 used (scripts/e17_two_hop.py on feat/shortlist-setting): the notebook builds TF-IDF scores,
the call / sibling / co-change links and picks the one-hop weights (alpha, beta, gamma) on TRAINING issues. One added
cell then saves, per train and validation issue (test issues are dropped before saving):

  * the candidate functions alive at the issue time, their TF-IDF score and the three neighbour means (S03's parts),
  * each candidate's file path and directory (the hierarchy levels E19 pools over),
  * file-to-file links for E23's components: co-change and call links dated before the repository's first
    validation issue, so no validation fix enters the components.

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/e19_e23_dump.py --repos attrs,dynaconf,flask,jupyter-ai,poetry,twine --out <dir> --jobs 6
"""

import argparse
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent

DUMP_CELL = r"""
import pickle, posixpath
from collections import Counter
smooth_val = smoothed(ALPHA, BETA, GAMMA)

def file_of(nid):
    p, seen = parent_of.get(nid), 0
    while p is not None and seen < 50:
        if ntype[p] in (1, 2):
            return p
        p = parent_of.get(p); seen += 1
    return -1

paths = nodes.path.values
val_t0 = int(min(issues.issue_time[i] for i in range(len(issues)) if issues.split[i] == "val"))
out_issues = []
for i, rows in enumerate(cand_rows):
    if issues.split[i] not in ("train", "val"):
        continue                       # test issues are never saved
    nid = func_ids[rows]
    fids = [file_of(n) for n in nid]
    fpath = [paths[f] if f >= 0 else f"<nofile:{n}>" for f, n in zip(fids, nid)]
    s, c, b, g = graph_feats[i]
    out_issues.append({"repo": REPO, "issue_key": int(issues.issue_key[i]), "split": issues.split[i],
                       "issue_time": int(issues.issue_time[i]), "gold": [int(x) for x in issues.gold[i]],
                       "function_id": nid.astype("int64"), "text": s, "calls": c, "siblings": b, "cochange": g,
                       "file": fpath, "directory": [posixpath.dirname(p) for p in fpath],
                       "smoothed_nb": smooth_val[i]})

# E23 file graph: links dated strictly before the first validation issue.
file_pairs = Counter()
past = cochange[cochange.commit < val_t0]
for a, b in zip(past.func_a.values, past.func_b.values):
    fa, fb = file_of(a), file_of(b)
    if fa >= 0 and fb >= 0 and paths[fa] != paths[fb]:
        file_pairs[("cochange",) + tuple(sorted((paths[fa], paths[fb])))] += 1
ce = call_e[(start[call_e.src.values] < val_t0) & (start[call_e.dst.values] < val_t0)] if "start" in dir() else call_e[(nodes.start.values[call_e.src.values] < val_t0) & (nodes.start.values[call_e.dst.values] < val_t0)]
seen_pairs = set()
for a, b in zip(ce.src.values, ce.dst.values):
    fa, fb = file_of(a), file_of(b)
    if fa >= 0 and fb >= 0 and paths[fa] != paths[fb]:
        key = tuple(sorted((paths[fa], paths[fb])))
        if (lineage[a], lineage[b]) not in seen_pairs:
            seen_pairs.add((lineage[a], lineage[b]))
            file_pairs[("calls",) + key] += 1
pickle.dump({"repo": REPO, "alpha": ALPHA, "beta": BETA, "gamma": GAMMA, "val_t0": val_t0,
             "issues": out_issues, "file_links": dict(file_pairs)}, open(%(pkl)r, "wb"))
print(REPO, "saved", len(out_issues), "issues;", len(file_pairs), "file links before", val_t0)
"""


def run_repo(repo: str, out: Path) -> Path:
    nb = nbformat.read(ROOT / "notebooks" / "01_grepo_pipeline.ipynb", as_version=4)
    last = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and "def smoothed(" in c.source)
    pkl = out / f"e19_{repo}.pkl"
    nb.cells = nb.cells[: last + 1] + [nbformat.v4.new_code_cell(DUMP_CELL % {"pkl": str(pkl)})]
    scratch = Path(tempfile.mkdtemp(prefix=f"e19_{repo}_"))
    os.environ.update({"GREPO_REPO": repo, "GREPO_OUT": str(scratch)})
    NotebookClient(nb, timeout=None, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbformat.write(nb, out / f"e19_{repo}.ipynb")
    return pkl


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    repos = args.repos.split(",")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for pkl in pool.map(run_repo, repos, [out] * len(repos)):
            print("wrote", pkl)


if __name__ == "__main__":
    sys.exit(main())
