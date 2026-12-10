"""E11/E18 laptop gate: new candidate columns on dev6 validation issues only, no model. usage: gate.py <worktree>"""
import os, sys, time, shutil, tempfile
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, sys.argv[1])
from rule_aware_rt import candidate_columns as cc
from rule_aware_rt.evaluation import issue_recalls
W = Path(os.environ["CS224W_WORK"])
ds = yaml.safe_load(open(Path(sys.argv[1]) / "datasets/dev6.yaml"))
views = {"E11 real": {"anchor_columns": True}, "E11 shuffled": {"anchor_columns": True, "column_shuffle_seed": 0},
         "E18 real": {"past_fixes": True}, "E18 shuffled": {"past_fixes": True, "column_shuffle_seed": 0}}
frames = {k: [] for k in views}
tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
for repo, e in ds["exports"].items():
    d = W / "repos" / repo / e["id"] / f"grepo-{repo}"
    val = pd.read_parquet(d / "tasks/candidate-changed/val.parquet")          # validation labels only
    gold = pd.read_parquet(d / "eval_issue_gold.parquet").query("split == 'val'").set_index("issue_id").n_gold
    for name, view in views.items():
        out = tmp / repo
        if out.exists(): shutil.rmtree(out)
        out.mkdir(parents=True)
        for sub in ("db", "tasks/issue-functions"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        for f in ("db/candidates.parquet", "db/functions.parquet", "db/calls.parquet", "db/files.parquet",
                  "db/issues.parquet", "function_end.parquet", "tasks/issue-functions/train.parquet"):
            os.symlink(d / f, out / f) if f != "db/candidates.parquet" else shutil.copy(d / f, out / f)
        t0 = time.time(); cc.add_candidate_columns(out, view); dt = time.time() - t0
        cands = pd.read_parquet(out / "db/candidates.parquet")
        df = cands.merge(val[["candidate_id", "changed"]], on="candidate_id")
        df = df.assign(repo=repo, tier="familiar", split="val", label=df.changed.astype(bool),
                       n_gold=df.issue_id.map(gold).astype(int), tiebreak=df.text_rank)
        frames[name].append(df)
        print(f"{repo:12s} {name:13s} {dt:6.1f}s", flush=True)
shutil.rmtree(tmp)
def r10(df, score):
    return issue_recalls(df.assign(score=score))["R@10"].mean()
pd.set_option("display.width", 250)
for name, parts in frames.items():
    df = pd.concat(parts, ignore_index=True)
    ch, un = df[df.label], df[~df.label]
    cols = [c for c in (*cc.ANCHOR_COLUMNS, *cc.PAST_FIX_COLUMNS) if c in df]
    print(f"\n== {name}: {df.groupby(['repo','issue_id']).ngroups} val issues, {len(df)} candidates, {len(ch)} changed")
    print(f"R@10 text alone {r10(df, df.text_score):.4f}")
    rows = []
    for c in cols:
        # hops: fewer is closer, so rank by its negative
        v = -df[c] if c == "anchor_hops" else df[c]
        rec = {"column": c, "mean changed": ch[c].mean(), "mean unchanged": un[c].mean(),
               "nonzero changed": (ch[c] > 0).mean(), "nonzero unchanged": (un[c] > 0).mean(),
               "R@10 col alone": r10(df, v)}
        if c == "anchor_hops":
            rec["nonzero changed"], rec["nonzero unchanged"] = (ch[c] <= 1).mean(), (un[c] <= 1).mean()  # share within 1 hop
        z = v / (v.abs().max() or 1)    # scale to [-1, 1] so weights compare across columns
        for lam in (0.03, 0.1, 0.3):
            rec[f"R@10 text+{lam}"] = r10(df, df.text_score + lam * z)
        rows.append(rec)
    print(pd.DataFrame(rows).set_index("column").T.round(4))
