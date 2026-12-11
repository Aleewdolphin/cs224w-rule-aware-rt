"""E16 gate, no model: does the embedding score rank changed functions better than TF-IDF, alone or mixed?

Validation issues only (tasks/candidate-changed/val.parquet); the test split is never opened. Every ranking breaks
ties by TF-IDF text rank, as notebook 04 does. Recall@10 divides by n_gold (all changed functions, including those
the shortlist missed), as everywhere in this project.

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    ~/github/cs224w-run/.venv/bin/python scripts/e16_gate.py            # reads $CS224W_WORK/repos/<repo>/<export>/
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rule_aware_rt.emb_column import add_emb_columns, load_scores  # noqa: E402
from rule_aware_rt.metrics import recall_at_k_from_labels  # noqa: E402

K = 10


def val_frame(work: Path, dataset: str = "dev6") -> pd.DataFrame:
    ds = yaml.safe_load((ROOT / "datasets" / f"{dataset}.yaml").read_text())
    frames = []
    for repo, e in ds["exports"].items():
        d = work / "repos" / repo / e["id"] / f"grepo-{repo}"
        cands = pd.read_parquet(d / "db" / "candidates.parquet")
        scores = load_scores(e["id"])
        real = add_emb_columns(cands, scores)
        shuf = add_emb_columns(cands, scores, shuffle_seed=0)
        cands = real.assign(emb_shuf=shuf.emb_score.to_numpy(), emb_rank_shuf=shuf.emb_rank.to_numpy())
        val = pd.read_parquet(d / "tasks" / "candidate-changed" / "val.parquet")[["candidate_id", "changed"]]
        gold = pd.read_parquet(d / "eval_issue_gold.parquet")
        gold = gold[gold.split == "val"].set_index("issue_id").n_gold
        df = val.merge(cands, on="candidate_id", how="left", validate="one_to_one")
        df["n_gold"] = df.issue_id.map(gold)
        frames.append(df.assign(repo=repo))
    return pd.concat(frames, ignore_index=True)


def z(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby(["repo", "issue_id"])[col]
    return ((df[col] - g.transform("mean")) / g.transform("std").replace(0, 1)).fillna(0)


def per_issue_recall(df: pd.DataFrame, score: pd.Series) -> pd.Series:
    df = df.assign(_s=score.to_numpy())
    return df.groupby(["repo", "issue_id"]).apply(
        lambda g: recall_at_k_from_labels(g._s.to_numpy(), g.changed.to_numpy(), K, n_gold=int(g.n_gold.iloc[0]),
                                          tiebreak=g.text_rank.to_numpy()), include_groups=False)


def boot_ci(diff: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    work = Path(os.environ.get("CS224W_WORK", ""))
    df = val_frame(work)
    zt = z(df, "text_score")
    arms = {"text_score alone (TF-IDF)": -df.text_rank}
    for name, emb, rank in (("real", "emb_score", "emb_rank"), ("permuted", "emb_shuf", "emb_rank_shuf")):
        ze = z(df, emb)
        arms[f"emb_score alone [{name}]"] = df[emb]
        for w in (0.25, 0.5, 1.0):
            arms[f"z(text) + {w} z(emb) [{name}]"] = zt + w * ze
        arms[f"rank fusion 1/(60+r_text)+1/(60+r_emb) [{name}]"] = 1 / (60 + df.text_rank) + 1 / (60 + df[rank])
    base = per_issue_recall(df, arms["text_score alone (TF-IDF)"])
    print(f"validation: {df.groupby(['repo', 'issue_id']).ngroups} issues, {len(df)} candidates, "
          f"{int(df.changed.sum())} changed on the shortlist\n")
    print(f"{'ranking':58s} R@10   vs TF-IDF  95% CI (paired bootstrap over issues)")
    for name, s in arms.items():
        r = per_issue_recall(df, s)
        lo, hi = boot_ci((r - base).to_numpy())
        print(f"{name:58s} {r.mean():.3f}  {r.mean() - base.mean():+.3f}   [{lo:+.3f}, {hi:+.3f}]")

    ch = df[df.changed == 1]
    t10, e10, p10 = ch.text_rank <= K, ch.emb_rank <= K, ch.emb_rank_shuf <= K
    print(f"\nchanged functions on validation shortlists: {len(ch)}")
    print(f"  in TF-IDF top {K}: {int(t10.sum())}; in emb top {K}: {int(e10.sum())}; both: {int((t10 & e10).sum())}")
    print(f"  emb top {K} but not TF-IDF top {K}: {int((e10 & ~t10).sum())} (permuted column: {int((p10 & ~t10).sum())})")
    print(f"  TF-IDF top {K} but not emb top {K}: {int((t10 & ~e10).sum())}")
    print(f"  mean emb_score changed / unchanged: {ch.emb_score.mean():.3f} / {df[df.changed == 0].emb_score.mean():.3f}")
    print(f"  median emb_rank of changed: {ch.emb_rank.median():.0f}; median text_rank of changed: {ch.text_rank.median():.0f}; "
          f"shortlist size median {df.groupby(['repo', 'issue_id']).size().median():.0f}")


if __name__ == "__main__":
    main()
