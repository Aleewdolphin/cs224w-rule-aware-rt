"""One CSV row per comparison: old interval (issues only), new primary interval (issues and seeds),
repository-clustered interval, wins/ties/losses and the minimum detectable effect. Validation rows only.

Usage:
    python scripts/interval_report.py --runs DIR [DIR ...] --out interval_report.csv

Each DIR holds run folders named <run id>/per_candidate.parquet. Test rows are dropped before anything
is computed. The method is written up in notes/eval_intervals.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rule_aware_rt.evaluation import issue_recalls  # noqa: E402
from rule_aware_rt.metrics import (  # noqa: E402
    clustered_paired_interval,
    minimum_detectable_effect,
    paired_comparison,
    pooled_seed_variance,
    seed_issue_bootstrap,
    with_borrowed_seed_noise,
)

R0 = ["dev6_rules__plain__s0__e2bc658", "r0_seeds__plain__s1__b8d0d7c", "r0_seeds__plain__s2__b8d0d7c"]
# arm name -> run ids, seed 0 first (None for a seed not run)
ARMS = {
    "R0 plain": R0,
    "rules>=0.05": ["dev6_rules__rules__s0__cee0cde", "rules_seeds__rules__s1__2234fda", "rules_seeds__rules__s2__2234fda"],
    "sparse>=0.11": ["e09_rule_controls__sparse__s0__c0e1ff7", "sparse_seeds__sparse__s1__5617a58",
                     "sparse_seeds__sparse__s2__5617a58"],
    "shuffled 0.05": ["e09_rule_controls__shuffled__s0__c0e1ff7", "rules_seeds__shuffled__s1__026dcd1",
                      "rules_seeds__shuffled__s2__026dcd1"],
    "chain_only": ["chain_rules__chain_only__s0__8442f5a", "chain_seeds__chain_only__s1__aa81db4",
                   "chain_seeds__chain_only__s2__aa81db4"],
    "chain_shuffled": ["chain_rules__chain_shuffled__s0__8442f5a", "chain_seeds__chain_shuffled__s1__aa81db4",
                       "chain_seeds__chain_shuffled__s2__aa81db4"],
    "top2": ["rule_variants__top2__s0__026dcd1"],
    "top5": ["rule_variants__top5__s0__026dcd1"],
    "sparse_shuffled": ["rule_variants__sparse_shuffled__s0__026dcd1"],
    "twolink": ["two_link_rules__twolink__s0__8442f5a"],
    "twolink_hi": ["two_link_rules__twolink_hi__s0__8442f5a"],
    "twolink_shuffled": ["two_link_rules__twolink_shuffled__s0__8442f5a"],
    "allshapes": ["two_link_rules__allshapes__s0__8442f5a"],
    "chain_hi": ["chain_variants__chain_hi__s0__a18ae6f"],
    "parallel_only": ["chain_variants__parallel_only__s0__a18ae6f"],
    "parallel_shuffled": ["chain_variants__parallel_shuffled__s0__a18ae6f"],
    "E01 issue_bce": ["e01_e03_issue_loss__issue_bce__s0__e3921f8", "e01_e03_issue_loss__issue_bce__s1__e3921f8",
                      "e01_e02_seed2__issue_bce__s2__5e9797f"],
    "E02 issue_listwise": ["e01_e03_issue_loss__issue_listwise__s0__e3921f8",
                           "e01_e03_issue_loss__issue_listwise__s1__e3921f8",
                           "e01_e02_seed2__issue_listwise__s2__5e9797f"],
    "E03 issue_count": ["e01_e03_issue_loss__issue_count__s0__e3921f8", "e01_e03_issue_loss__issue_count__s1__e3921f8"],
    "E03 issue_listwise_count": ["e01_e03_issue_loss__issue_listwise_count__s0__e3921f8",
                                 "e01_e03_issue_loss__issue_listwise_count__s1__e3921f8"],
    "E01 issue_bce_1440": ["e01_longer__issue_bce_1440__s0__8621052", "e01_longer__issue_bce_1440__s1__8621052"],
    "E36 stack5": ["stack_top5_1440__stack5__s0__3232aba", "stack_top5_1440__stack5__s1__3232aba",
                   "stack_top5_1440__stack5__s2__3232aba"],
    "R0 rerun (H100)": ["r0_checkpoint__plain__s0__e3c6962"],  # a rerun of the R0 recipe, not R0 itself
    "E11 anchor": ["e11_anchor_columns__anchor__s0__88d8eb2"],
    "E11 anchor_shuffled": ["e11_anchor_columns__anchor_shuffled__s0__88d8eb2"],
    "E14 no_prev_version": ["e14_drop_prev_version__no_prev_version__s0__ee60ae8",
                            "links_seeds__no_prev_version__s1__8cefde0", "links_seeds__no_prev_version__s2__8cefde0"],
    "E15 shared_state": ["e15_dataflow_links__shared_state__s0__ee60ae8", "links_seeds__shared_state__s1__8cefde0",
                         "links_seeds__shared_state__s2__8cefde0"],
    "E15 shared_state_shuffled": ["e15_dataflow_links__shared_state_shuffled__s0__ee60ae8"],
    "E16 emb_col": ["e16_embedding_column__emb_col__s0__841bca0", "e16_seeds__emb_col__s1__6cdc302",
                    "e16_seeds__emb_col__s2__6cdc302"],
    "E16 emb_col_permuted": ["e16_embedding_column__emb_col_permuted__s0__841bca0"],
    "E18 past_fixes": ["e18_past_fixes__past_fixes__s0__88d8eb2"],
    "E18 past_fixes_shuffled": ["e18_past_fixes__past_fixes_shuffled__s0__88d8eb2"],
    "E25A plain": ["e25_sampler__plain__s0__aa64acc"],
    "E25A chain_only": ["e25_sampler__chain_only__s0__aa64acc"],
    "E25A chain_shuffled": ["e25_sampler__chain_shuffled__s0__aa64acc"],
    "E25B plain": ["e25_sampler_bw8__plain__s0__aa64acc"],
    "E25B chain_only": ["e25_sampler_bw8__chain_only__s0__aa64acc"],
    "E25B chain_shuffled": ["e25_sampler_bw8__chain_shuffled__s0__aa64acc"],
    "E32 chain_cols": ["e32_rule_columns__chain_cols__s0__6ac9574"],
    "E32 chain_cols_shuffled": ["e32_rule_columns__chain_cols_shuffled__s0__6ac9574"],
    "E32 cols_only": ["e32_rule_columns__cols_only__s0__6ac9574"],
    "E31 plain ctx2048": ["context_size__plain__s0__a18ae6f"],
    "E31 chain_only ctx2048": ["context_size__chain_only__s0__a18ae6f"],
    "E31 chain_shuffled ctx2048": ["context_size__chain_shuffled__s0__a18ae6f"],
}
# (arm, baseline); every arm other than R0 is also compared with R0 on the seeds it has
PAIRS = [
    ("rules>=0.05", "shuffled 0.05"), ("chain_only", "chain_shuffled"), ("sparse>=0.11", "sparse_shuffled"),
    ("twolink", "twolink_shuffled"), ("E25B chain_only", "E25B plain"),
    ("E25B chain_only", "E25B chain_shuffled"), ("E25A chain_only", "E25A plain"), ("E25A chain_only", "E25A chain_shuffled"),
    ("parallel_only", "parallel_shuffled"), ("E02 issue_listwise", "E01 issue_bce"), ("E03 issue_count", "E01 issue_bce"),
    ("E03 issue_listwise_count", "E01 issue_bce"), ("E36 stack5", "E01 issue_bce"),
    ("E36 stack5", "E01 issue_bce_1440"), ("E01 issue_bce_1440", "E01 issue_bce"), ("E11 anchor", "E11 anchor_shuffled"),
    ("E15 shared_state", "E15 shared_state_shuffled"), ("E16 emb_col", "E16 emb_col_permuted"),
    ("E18 past_fixes", "E18 past_fixes_shuffled"), ("E32 chain_cols", "E32 chain_cols_shuffled"),
    ("E31 chain_only ctx2048", "E31 plain ctx2048"), ("E31 chain_shuffled ctx2048", "E31 plain ctx2048"),
    ("E31 chain_only ctx2048", "E31 chain_shuffled ctx2048"),
]
WIN_GAIN = 0.05


def find(dirs, run):
    for d in dirs:
        p = Path(d) / run / "per_candidate.parquet"
        if p.exists():
            return p
    return None


def val_r10(path) -> pd.Series:
    pc = pd.read_parquet(path, columns=None)
    val = [s for s in pc.split.unique() if str(s).startswith("val")]
    if len(val) != 1:
        raise ValueError(f"{path}: expected one validation split, found {val}")
    pc = pc[pc.split == val[0]]  # test rows dropped before anything else
    return issue_recalls(pc).set_index(["repo", "issue_id"])["R@10"]


def verdict(diff, lo, hi):
    if lo > 0:
        return "win" if diff >= WIN_GAIN else "better, below the 0.05 bar"
    if hi < 0:
        return "worse"
    return "no detectable difference"


def compare(name, base, A, B, seeds, seed_var):
    """A, B: dict seed -> per-issue Series. Compare on the seeds both have."""
    common = [s for s in seeds if s in A and s in B]
    a = pd.concat([A[s] for s in common], axis=1)
    b = pd.concat([B[s] for s in common], axis=1)
    a, b = a.align(b, join="inner", axis=0)
    if len(a) != 104:
        raise ValueError(f"{name} vs {base}: {len(a)} common issues, expected 104")
    old = paired_comparison(a.mean(axis=1).values, b.mean(axis=1).values)
    new = with_borrowed_seed_noise(seed_issue_bootstrap(a.values.T, b.values.T), seed_var)
    clu = clustered_paired_interval(a.mean(axis=1).values, b.mean(axis=1).values, a.index.get_level_values("repo"))
    f = lambda x: round(x, 4)  # noqa: E731
    return {
        "arm": name, "baseline": base, "seeds_used": " ".join(f"s{s}" for s in common), "n_seeds": len(common),
        "n_issues": len(a), "arm_mean": f(a.values.mean()), "baseline_mean": f(b.values.mean()),
        "mean_diff": f(new["mean_diff"]),
        "old_ci_low": f(old["ci_low"]), "old_ci_high": f(old["ci_high"]),
        "new_ci_low": f(new["ci_low"]), "new_ci_high": f(new["ci_high"]), "new_se": f(new["se"]),
        "seed_noise_in_interval": new["seed_noise"], "seed_sd_borrowed": f(seed_var ** 0.5),
        "repo_ci_low": f(clu["ci_low"]), "repo_ci_high": f(clu["ci_high"]), "repo_se": f(clu["se"]),
        "wins": old["wins"], "ties": old["ties"], "losses": old["losses"], "wilcoxon_p": f(old["wilcoxon_p"]),
        "mde_80pct_power": f(minimum_detectable_effect(new["se"])),
        "verdict_old": verdict(old["mean_diff"], old["ci_low"], old["ci_high"]),
        "verdict_new": verdict(new["mean_diff"], new["ci_low"], new["ci_high"]),
        "verdict_repo_clustered": verdict(clu["mean_diff"], clu["ci_low"], clu["ci_high"]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="folders that contain <run id>/per_candidate.parquet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # runs in the folders that no arm above lists: grouped by <experiment>__<arm>, compared with R0 on their seeds
    listed = {r for runs in ARMS.values() for r in runs if r}
    auto = {}
    for d in args.runs:
        for p in sorted(Path(d).glob("*/per_candidate.parquet")):
            parts = p.parent.name.split("__")
            if p.parent.name in listed or len(parts) != 4 or not parts[2][1:].isdigit():
                continue
            auto.setdefault(f"auto {parts[0]}/{parts[1]}", {})[int(parts[2][1:])] = p.parent.name
    for arm, by_seed in auto.items():
        ARMS[arm] = [by_seed.get(s) for s in range(max(by_seed) + 1)]
        print("not in the arm list, compared with R0 only:", arm, sorted(by_seed))
    vals, missing = {}, []
    for arm, runs in ARMS.items():
        vals[arm] = {}
        for s, run in enumerate(runs):
            p = find(args.runs, run) if run else None
            if p is None:
                if run:
                    missing.append(run)
                continue
            vals[arm][s] = val_r10(p)
    multi = [pd.concat([v[s] for s in sorted(v)], axis=1).sort_index().values.T for v in vals.values() if len(v) >= 2]
    seed_var = pooled_seed_variance(multi)
    print(f"pooled seed-to-seed sd of one run's mean Recall@10: {seed_var ** 0.5:.4f} ({len(multi)} arms with seeds)")
    rows = [compare(arm, "R0 plain", vals[arm], vals["R0 plain"], sorted(vals[arm]), seed_var)
            for arm in ARMS if arm != "R0 plain" and vals[arm]]
    rows += [compare(a, b, vals[a], vals[b], sorted(vals[a]), seed_var) for a, b in PAIRS if vals[a] and vals[b]]
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    if missing:
        print("missing runs (skipped):", " ".join(map(str, missing)))
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(out[["arm", "baseline", "seeds_used", "mean_diff", "old_ci_low", "old_ci_high", "new_ci_low",
                   "new_ci_high", "repo_ci_low", "repo_ci_high", "mde_80pct_power", "verdict_old",
                   "verdict_new"]].to_string(index=False))
    print(f"wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":

    main()
