"""Per-issue graph smoothing features for E21/E22, built with notebook 01's own code on the raw GREPO data.

Runs notebook 01's cells for data loading, issues/split and TF-IDF (1, 3, 5, 9, 11) and the link-building part of
cell 13 (stopping before its grid search and evaluation), then computes, for every TRAIN and VALIDATION issue,
the candidates' TF-IDF score and the neighbour aggregates of calls, siblings (mean, sum, max, Adamic-Adar) and
co-change with the PyG layer in rule_aware_rt/graph_smoothing.py. Test issues are dropped before anything is
scored or saved. Writes one pickle per repository.

    python scripts/smoothing_features.py --repo twine --out <dir>
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def notebook_namespace(repo: str) -> dict:
    os.environ["GREPO_REPO"] = repo
    os.environ.pop("GREPO_OUT", None)
    nb = json.load(open(ROOT / "notebooks" / "01_grepo_pipeline.ipynb"))
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    link_part = cells[13].split("def smoothed(")[0]   # links and features only: no grid search, no evaluation
    ns: dict = {"display": lambda *a, **k: None, "__name__": "nb01"}
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        with contextlib.redirect_stdout(io.StringIO()):   # the notebook prints nothing about test labels here
            for src in (cells[1], cells[3], cells[5], cells[9], cells[11], link_part):
                exec(compile(src, "nb01", "exec"), ns)
    finally:
        os.chdir(cwd)
    return ns


def build(repo: str) -> dict:
    import numpy as np
    from rule_aware_rt import graph_smoothing as gs

    ns = notebook_namespace(repo)
    issues, cand_rows, func_ids, text_scores = ns["issues"], ns["cand_rows"], ns["func_ids"], ns["text_scores"]
    A_calls, A_sib, cochange_adj, neighbour_mean = ns["A_calls"], ns["A_sib"], ns["cochange_adj"], ns["neighbour_mean"]
    out = []
    for i in range(len(issues)):
        split = issues.split[i]
        if split == "test":
            continue
        rows = cand_rows[i]
        nid = func_ids[rows]
        s = text_scores[i]
        calls, sib = A_calls[nid][:, nid], A_sib[nid][:, nid]
        co = cochange_adj(issues.issue_time[i], rows)
        f = {"issue_key": int(issues.issue_key[i]), "split": split, "traceback": gs.has_traceback(issues.text[i]),
             "ids": nid, "gold": np.asarray(issues.gold[i]), "text": s,
             "calls": gs.propagate(calls, s), "cochange": gs.propagate(co, s),
             "sib_mean": gs.propagate(sib, s), "sib_sum": gs.propagate(sib, s, "sum"),
             "sib_max": gs.propagate(sib, s, "max"),
             "sib_adamic_adar": gs.propagate(gs.adamic_adar(calls + sib, sib), s)}
        # the PyG layer must equal notebook 01's numpy neighbour mean exactly (up to float rounding)
        for key, adj in (("calls", calls), ("sib_mean", sib), ("cochange", co)):
            assert np.allclose(f[key], neighbour_mean(adj, s), rtol=1e-9, atol=1e-12), (repo, i, key)
        out.append(f)
    return {"repo": repo, "issues": out}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = build(a.repo)
    pickle.dump(d, open(a.out / f"{a.repo}.pkl", "wb"))
    n = {s: sum(f["split"] == s for f in d["issues"]) for s in ("train", "val")}
    print(f"{a.repo}: {n['train']} train, {n['val']} val issues saved (test dropped)")


if __name__ == "__main__":
    main()
