"""E17: two-hop graph smoothing against the published one-hop baseline (S03), on every repository of a dataset.

For each repository this runs notebook 01 up to its graph-smoothing cell (section 5), so the TF-IDF scores,
links and the one-hop weights (alpha, beta, gamma, chosen on training issues) are exactly notebook 01's. One
more cell then rebuilds the one-hop scores with the PyG layer in rule_aware_rt/graph_smoothing.py (checked
equal to notebook 01's), adds the second hop, and chooses its weight delta on training issues only. Per-issue
Recall@K of both goes to <out>/e17_<repo>.csv; the pooled comparison to <out>/e17_summary.csv.

    python scripts/e17_two_hop.py --repos attrs,dynaconf,flask,jupyter-ai,poetry,twine --out data/e17 --jobs 6

$GREPO_DATA is where the raw GREPO downloads are kept, as for scripts/build_data.py (default data/grepo).
"""

import argparse
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rule_aware_rt.metrics import paired_comparison  # noqa: E402

DELTAS = (0, 0.1, 0.25, 0.5, 1.0)

E17_CELL = r"""
from rule_aware_rt.graph_smoothing import GraphSmoothing, graph_from_scipy

DELTAS = %(deltas)r
layer = GraphSmoothing({"calls": ALPHA, "siblings": BETA, "cochange": GAMMA}, hop_weights=(1.0, 1.0))
hop_lists = []
for i, rows in enumerate(cand_rows):
    nid = func_ids[rows]
    graphs = {"calls": graph_from_scipy(A_calls[nid][:, nid]), "siblings": graph_from_scipy(A_sib[nid][:, nid]),
              "cochange": graph_from_scipy(cochange_adj(issues.issue_time[i], rows))}
    h1, h2 = layer.hops(torch.from_numpy(text_scores[i]).double(), graphs)
    hop_lists.append((text_scores[i], h1.numpy(), h2.numpy()))

one_hop = smoothed(ALPHA, BETA, GAMMA)
assert all(np.allclose(s + h1, o, rtol=1e-9, atol=1e-12) for (s, h1, _), o in zip(hop_lists, one_hop)), \
    "the PyG one-hop scores should equal notebook 01's graph smoothing"

def two_hop(delta):
    return [s + h1 + delta * h2 for s, h1, h2 in hop_lists]

def train_r10(scores):
    return np.mean([recall_at_k(rank(cand_rows[i], scores[i]), issues.gold[i], 10) for i in train_idx])

search2 = sorted(((train_r10(two_hop(d)), d) for d in DELTAS), key=lambda x: (-x[0], x[1]))
DELTA = search2[0][1]
print(f"{REPO}: alpha={ALPHA} beta={BETA} gamma={GAMMA}; delta on train: " +
      ", ".join(f"{d}: {r:.3f}" for r, d in sorted(search2, key=lambda x: x[1])) + f" -> delta={DELTA}")

two = two_hop(DELTA)
out = []
for i in range(len(issues)):
    row = {"repo": REPO, "issue_key": issues.issue_key[i], "split": issues.split[i], "n_gold": len(issues.gold[i]),
           "n_candidates": len(cand_rows[i]), "alpha": ALPHA, "beta": BETA, "gamma": GAMMA, "delta": DELTA}
    for name, sc in (("one_hop", one_hop), ("two_hop", two)):
        ranked = rank(cand_rows[i], sc[i])
        row.update({f"{name}_r{k}": recall_at_k(ranked, issues.gold[i], k) for k in KS})
    out.append(row)
pd.DataFrame(out).to_csv(%(csv)r, index=False)
"""


def run_repo(repo: str, out: Path) -> Path:
    nb = nbformat.read(ROOT / "notebooks" / "01_grepo_pipeline.ipynb", as_version=4)
    last = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and "def smoothed(" in c.source)
    csv = out / f"e17_{repo}.csv"
    nb.cells = nb.cells[: last + 1] + [nbformat.v4.new_code_cell(E17_CELL % {"deltas": DELTAS, "csv": str(csv)})]
    scratch = Path(tempfile.mkdtemp(prefix=f"e17_{repo}_"))
    os.environ.update({"GREPO_REPO": repo, "GREPO_OUT": str(scratch)})
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbformat.write(nb, out / f"e17_{repo}.ipynb")
    return csv


def summarize(per_issue: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, d in [("val", per_issue[per_issue.split == "val"]), ("test", per_issue[per_issue.split == "test"]),
                     ("val+test", per_issue[per_issue.split.isin(["val", "test"])])]:
        for k in (1, 5, 10):
            p = paired_comparison(d[f"two_hop_r{k}"], d[f"one_hop_r{k}"])
            rows.append({"split": split, "K": k, "issues": len(d), "one_hop (S03)": d[f"one_hop_r{k}"].mean(),
                         "two_hop (E17)": d[f"two_hop_r{k}"].mean(), "delta": p["mean_diff"], "ci_low": p["ci_low"],
                         "ci_high": p["ci_high"], "wins": p["wins"], "ties": p["ties"], "losses": p["losses"],
                         "wilcoxon_p": p["wilcoxon_p"]})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repos", required=True, help="comma-separated repositories")
    p.add_argument("--out", default=str(ROOT / "data" / "e17"), help="folder for the per-repository and pooled results")
    p.add_argument("--jobs", type=int, default=1, help="how many repositories to run at the same time")
    args = p.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    repos = args.repos.split(",")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        csvs = list(pool.map(run_repo, repos, [out] * len(repos)))
    per_issue = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    weights = per_issue.drop_duplicates("repo")[["repo", "alpha", "beta", "gamma", "delta"]]
    print(weights.to_string(index=False))
    summary = summarize(per_issue)
    summary.to_csv(out / "e17_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
