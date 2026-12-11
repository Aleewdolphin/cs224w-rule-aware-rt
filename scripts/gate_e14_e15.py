"""Laptop gates for E14 (drop the previous-version link) and E15 (shared_state data-flow links). No model, no GPU.

Validation issues only: the test split's labels are never read (eval_issue_gold and candidates are filtered to
validation issues as they are read; tasks/candidate-changed/test.parquet is never opened).

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    ~/github/cs224w-run/.venv/bin/python scripts/gate_e14_e15.py            # dev6, every repository

Reads the unpacked dev6 exports under $CS224W_WORK/repos/<repo>/<export id>/grepo-<repo>/. Graph statistics use
PyTorch Geometric: each repository's links are a `torch_geometric.data.Data` graph over function versions, and
degrees, undirected 1-hop and 2-hop neighbourhoods come from `torch_geometric.utils`.

E15 count gate (decided before the numbers were computed; notes/experiments/e15_dataflow_links.md):
  PASS if, pooled over dev6's validation issues with at least two changed shortlisted functions,
    (a) a changed pair is joined by a shared_state link at least 2x as often as a random shortlist pair, and
    (b) among SAME-CLASS pairs (RT already sees "same class" through class_id), changed pairs share state at least
        1.5x as often as random same-class pairs, and
    (c) at least 10 changed pairs are joined by a shared_state link.
"""

from __future__ import annotations

import itertools
import warnings
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from torch_geometric.data import Data
from torch_geometric.utils import degree, to_torch_coo_tensor, to_undirected

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rule_aware_rt import dataflow  # noqa: E402


def export_dir(repo: str, export_id: str) -> Path:
    return Path(os.environ["CS224W_WORK"]) / "repos" / repo / export_id / f"grepo-{repo}"


def val_pairs(d: Path) -> pd.DataFrame:
    """One row per unordered pair of shortlisted functions of a validation issue with >= 2 changed shortlisted
    functions: issue_id, time, f, g, changed_pair (both changed)."""
    gold = pd.read_parquet(d / "eval_issue_gold.parquet", filters=[("split", "==", "val")])
    val_ids = [int(i) for i in gold.issue_id]
    task = pd.read_parquet(d / "tasks" / "candidate-changed" / "val.parquet")
    cands = pq.read_table(d / "db" / "candidates.parquet", filters=[("issue_id", "in", val_ids)]).to_pandas()
    df = cands.merge(task[["candidate_id", "changed"]], on="candidate_id", how="inner")
    rows = []
    for issue, grp in df.groupby("issue_id"):
        fns = sorted(set(int(f) for f in grp.function_id))
        changed = set(int(f) for f in grp.function_id[grp.changed.astype(bool)])
        if len(changed) < 2:
            continue
        t = grp.time.iloc[0]
        for f, g in itertools.combinations(fns, 2):
            rows.append((int(issue), t, f, g, f in changed and g in changed))
    return pd.DataFrame(rows, columns=["issue_id", "time", "f", "g", "changed_pair"])


def pair_set(src, dst, time=None) -> dict:
    """{frozenset(f, g): earliest time} for an edge list, direction ignored."""
    out = {}
    for k, (a, b) in enumerate(zip(src, dst)):
        key = frozenset((int(a), int(b)))
        t = time[k] if time is not None else None
        if key not in out or (t is not None and t < out[key]):
            out[key] = t
    return out


def two_hop(edge_index: torch.Tensor, n: int) -> set:
    """Pairs within two hops in the undirected graph (PyG sparse adjacency, squared)."""
    und = to_undirected(edge_index, num_nodes=n)
    if und.numel() == 0:
        return set()
    a = to_torch_coo_tensor(und, size=n).coalesce()
    a2 = torch.sparse.mm(a, a).coalesce()
    idx = torch.cat([und, a2.indices()], dim=1).t().tolist()
    return {frozenset(p) for p in idx if p[0] != p[1]}


def e15_repo(repo: str, d: Path) -> tuple[dict, pd.DataFrame]:
    fns = pd.read_parquet(d / "db" / "functions.parquet")
    links, stats = dataflow.build_shared_state(fns)
    n = int(fns.function_id.max()) + 1
    g = Data(edge_index=torch.tensor([links.writer_id.astype("int64").tolist(), links.reader_id.astype("int64").tolist()],
                                     dtype=torch.long).reshape(2, -1), num_nodes=n)
    und = to_undirected(g.edge_index, num_nodes=n)
    deg = degree(und[0], num_nodes=n) if und.numel() else torch.zeros(n)
    ids = torch.tensor(fns.function_id.astype("int64").to_numpy())
    methods = torch.tensor(fns.function_id[fns.class_id.notna()].astype("int64").to_numpy())
    calls = pd.read_parquet(d / "db" / "calls.parquet")
    co = pd.read_parquet(d / "db" / "cochange.parquet")
    call_ei = torch.tensor([calls.caller_id.astype("int64").tolist(), calls.callee_id.astype("int64").tolist()]).reshape(2, -1)
    call_deg = degree(to_undirected(call_ei, num_nodes=n)[0], num_nodes=n) if len(calls) else torch.zeros(n)
    summary = {
        "repo": repo, "function versions": len(fns), "unparsed": stats["unparsed"],
        "shared_state links": len(links), "of which module scope": stats["links_module"],
        "share of versions with a link": float((deg[ids] > 0).float().mean()),
        "share of methods with a link": float((deg[methods] > 0).float().mean()) if len(methods) else 0.0,
        "mean degree (linked versions)": float(deg[deg > 0].mean()) if (deg > 0).any() else 0.0,
        "share of versions with a call": float((call_deg[ids] > 0).float().mean()),
    }
    ss = pair_set(links.writer_id, links.reader_id, links.time.to_numpy())
    ss2 = two_hop(g.edge_index, n)
    cl = pair_set(calls.caller_id, calls.callee_id, calls.time.to_numpy())
    cc = pair_set(co.function_id, co.other_function_id, co.time.to_numpy())
    cls = dict(zip(fns.function_id.astype("int64"), fns.class_id))
    fil = dict(zip(fns.function_id.astype("int64"), fns.file_id))
    pairs = val_pairs(d)
    out = []
    for r in pairs.itertuples(index=False):
        key = frozenset((r.f, r.g))
        t = r.time.to_datetime64()
        same_class = pd.notna(cls[r.f]) and pd.notna(cls[r.g]) and int(cls[r.f]) == int(cls[r.g])
        out.append({"repo": repo, "issue_id": r.issue_id, "changed_pair": r.changed_pair,
                    "shared_state": key in ss and ss[key] <= t,
                    "shared_state_after_issue": key in ss and ss[key] > t,
                    "shared_state_2hop": key in ss2,
                    "calls": key in cl and cl[key] <= t, "cochange": key in cc and cc[key] <= t,
                    "same_class": bool(same_class), "same_file": bool(pd.notna(fil[r.f]) and pd.notna(fil[r.g]) and int(fil[r.f]) == int(fil[r.g]))})
    return summary, pd.DataFrame(out)


def rate(df: pd.DataFrame, col: str) -> str:
    return f"{df[col].mean():.3f} ({int(df[col].sum())}/{len(df)})" if len(df) else "n/a"


def e14_repo(repo: str, d: Path) -> dict:
    """Laptop proxy for E14: at each validation issue's time, how many function rows RT may sample are old versions
    (superseded by then), and how long the previous-version chain behind a shortlisted function is."""
    fns = pd.read_parquet(d / "db" / "functions.parquet", columns=["function_id", "valid_from", "previous_version_id"])
    end = pd.read_parquet(d / "function_end.parquet").set_index("function_id").valid_to
    fns["valid_to"] = fns.function_id.map(end)
    gold = pd.read_parquet(d / "eval_issue_gold.parquet", filters=[("split", "==", "val")])
    issues = pd.read_parquet(d / "db" / "issues.parquet").set_index("issue_id").time
    cands = pq.read_table(d / "db" / "candidates.parquet",
                          filters=[("issue_id", "in", [int(i) for i in gold.issue_id])]).to_pandas()
    prev = dict(zip(fns.function_id, fns.previous_version_id))
    depth = {}

    def chain(f):
        k, seen = 0, set()
        while pd.notna(prev.get(f)) and f not in seen:
            seen.add(f)
            f, k = int(prev[f]), k + 1
        return k
    old_share = []
    for i in gold.issue_id:
        t = issues[i]
        live = fns[fns.valid_from <= t]
        old_share.append(float((live.valid_to.notna() & (live.valid_to <= t)).mean()))
    for f in set(int(x) for x in cands.function_id):
        depth[f] = chain(f)
    return {"repo": repo, "val issues": len(gold), "old versions among sampleable function rows": sum(old_share) / len(old_share),
            "mean previous-version chain of a shortlisted function": sum(depth.values()) / max(1, len(depth)),
            "rows with previous_version_id": float(fns.previous_version_id.notna().mean())}


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)     # torch's "sparse support is beta" notices
    warnings.filterwarnings("ignore", category=FutureWarning)
    ds = yaml.safe_load((ROOT / "datasets" / "dev6.yaml").read_text())
    summaries, pairs, e14 = [], [], []
    for repo, e in ds["exports"].items():
        d = export_dir(repo, e["id"])
        s, p = e15_repo(repo, d)
        summaries.append(s)
        pairs.append(p)
        e14.append(e14_repo(repo, d))
    pd.set_option("display.width", 200)
    print("== E14 proxy (laptop; the real gate is the Colab CPU preprocess count) ==")
    print(pd.DataFrame(e14).round(3).to_string(index=False))
    print("\n== E15: shared_state links per repository ==")
    print(pd.DataFrame(summaries).round(3).to_string(index=False))
    allp = pd.concat(pairs, ignore_index=True)
    ch, rnd = allp[allp.changed_pair], allp[~allp.changed_pair]
    print(f"\n== E15: validation pairs ({allp.issue_id.groupby(allp.repo).nunique().sum()} issues with >= 2 changed "
          f"shortlisted functions; {len(ch)} changed pairs, {len(rnd)} other shortlist pairs) ==")
    rows = []
    for col in ("shared_state", "shared_state_2hop", "calls", "cochange", "same_class", "same_file"):
        rows.append({"link": col, "changed pairs": rate(ch, col), "other shortlist pairs": rate(rnd, col),
                     "lift": round(ch[col].mean() / rnd[col].mean(), 2) if rnd[col].mean() > 0 else float("inf")})
    print(pd.DataFrame(rows).to_string(index=False))
    sc_ch, sc_rnd = ch[ch.same_class], rnd[rnd.same_class]
    print(f"\nwithin same-class pairs: changed {rate(sc_ch, 'shared_state')}, other {rate(sc_rnd, 'shared_state')}")
    new = ch[ch.shared_state & ~ch.calls & ~ch.cochange]
    print(f"changed pairs: same class {int(ch.same_class.sum())}, same class AND shared state "
          f"{int((ch.same_class & ch.shared_state).sum())}, shared state but no calls and no earlier co-change "
          f"{len(new)}, shared state but not same class {int((ch.shared_state & ~ch.same_class).sum())}")
    print(f"leakage check: candidate pairs whose shared_state link is dated after the issue: "
          f"{int(allp.shared_state_after_issue.sum())} (they are not counted above; RT's time filter hides them)")
    print("\nper repository (changed pairs with shared_state / changed pairs; other pairs rate):")
    for repo, grp in allp.groupby("repo"):
        c, o = grp[grp.changed_pair], grp[~grp.changed_pair]
        print(f"  {repo:11s} changed {rate(c, 'shared_state')}   other {rate(o, 'shared_state')}   calls changed {rate(c, 'calls')}")
    lift = ch.shared_state.mean() / max(rnd.shared_state.mean(), 1e-12)
    lift_sc = sc_ch.shared_state.mean() / max(sc_rnd.shared_state.mean(), 1e-12) if len(sc_ch) else 0.0
    ok = lift >= 2 and lift_sc >= 1.5 and int(ch.shared_state.sum()) >= 10
    print(f"\nGATE (a) lift {lift:.2f} >= 2: {lift >= 2}; (b) same-class lift {lift_sc:.2f} >= 1.5: {lift_sc >= 1.5}; "
          f"(c) {int(ch.shared_state.sum())} changed pairs linked >= 10: {int(ch.shared_state.sum()) >= 10}")
    print("E15 count gate:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
