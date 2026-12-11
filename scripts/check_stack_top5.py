"""E36 no-GPU check: the stacked view is exactly the sum of its four parts, on the same candidates, and reads no label.

Puts dataset dev6 together seven times (plain, the stacked view of experiments/stack_top5*.yaml, and each of the four
data changes alone, as E14, E15, E16 and E11 ran them) and checks, per repository:

  1. same candidates: the stacked `candidates` table has the plain table's rows, in the same order, with every plain
     column unchanged; the task files (labels and splits) are byte-identical to plain
  2. each new column equals the one its own experiment used (anchor_* from E11, emb_* from E16)
  3. `shared_state` equals E15's table; files / classes / functions equal E14's (no `previous_version_id`)
  4. the manifest is plain's, minus the previous-version foreign keys, plus `shared_state`
  5. dates: every `shared_state` row is dated at or after the `valid_from` of both its ends
  6. labels: with every label of every split flipped (train, val and test task files), the stacked view is
     rebuilt and every table comes out byte-for-byte the same, so nothing in it reads a label

usage:  source ~/github/cs224w-run/pipeline_scratch/env.sh   (or set CS224W_DRIVE)
        python scripts/check_stack_top5.py [work folder]
"""
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rule_aware_rt import runs  # noqa: E402

PARTS = {
    "E14 no_prev_version": {"tables": "plain", "drop_links": ["previous_version"]},
    "E15 shared_state": {"tables": "plain", "extra_links": ["shared_state"]},
    "E16 emb_col": {"tables": "plain", "emb_column": True},
    "E11 anchor": {"tables": "plain", "anchor_columns": True},
}
ANCHOR = ["anchor_hops", "anchor_same_file", "anchor_best_neighbour"]
EMB = ["emb_score", "emb_rank"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(folder: Path) -> dict:
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def flip_labels(repo_dir: Path) -> int:
    """Flip every label in every task file of one assembled repository (all splits). Returns files changed."""
    n = 0
    for p in sorted((repo_dir / "tasks").rglob("*.parquet")):
        df = pd.read_parquet(p)
        for col in df.columns:
            if col in ("label", "changed", "target") or pd.api.types.is_bool_dtype(df[col]):
                df[col] = ~df[col].astype(bool) if pd.api.types.is_bool_dtype(df[col]) else 1 - df[col]
                n += 1
            elif col == "function_id" and df[col].map(lambda v: hasattr(v, "__len__")).all():
                df[col] = df[col].map(lambda v: list(v)[:0])   # gold lists emptied
                n += 1
        df.to_parquet(p, index=False)
    return n


def main() -> None:
    drive = Path(os.environ["CS224W_DRIVE"])
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="stack_top5_check_"))
    ds = runs.load_dataset("dev6", ROOT)
    stack_views = set()
    for name, n_runs in (("stack_top5_1440", 3), ("stack_top5", 6)):
        exp = runs.load_experiment(name, ROOT)
        grid = runs.expand_grid(exp)
        assert len(grid) == n_runs, (name, len(grid))
        stack_views |= {yaml.safe_dump(r["view"], sort_keys=True) for r in grid}
        print(f"{name}: {len(grid)} runs, steps {exp['model']['steps']}: "
              + ", ".join(f"{k}/{n_runs} {r['arm']} s{r['seed']}" for k, r in enumerate(grid)))
    assert len(stack_views) == 1, "every arm of both files must use the same view"
    stack = yaml.safe_load(stack_views.pop())

    info = {"plain": runs.assemble_dataset(ds, {"tables": "plain"}, work / "plain", drive)}
    info["stack"] = runs.assemble_dataset(ds, stack, work / "stack", drive)
    for name, view in PARTS.items():
        info[name] = runs.assemble_dataset(ds, view, work / name.split()[0], drive)
    print(info["stack"]["line"])

    totals = {"candidates": 0, "shared_state": 0, "late_links": 0, "train_issues": 0, "val_issues": 0}
    for repo in info["stack"]["repos"]:
        d = {k: Path(v["dir"]) / "relbench" / f"grepo-{repo}" for k, v in info.items()}
        plain = pd.read_parquet(d["plain"] / "db" / "candidates.parquet")
        st = pd.read_parquet(d["stack"] / "db" / "candidates.parquet")
        # 1. same candidates, same order, plain columns unchanged; task files identical
        assert list(st.columns) == list(plain.columns) + ANCHOR + EMB, list(st.columns)
        pd.testing.assert_frame_equal(st[plain.columns], plain)
        assert tree(d["stack"] / "tasks") == tree(d["plain"] / "tasks"), "task files differ from plain"
        # 2. each column equals its own experiment's
        pd.testing.assert_frame_equal(st[ANCHOR], pd.read_parquet(d["E11 anchor"] / "db" / "candidates.parquet")[ANCHOR])
        pd.testing.assert_frame_equal(st[EMB], pd.read_parquet(d["E16 emb_col"] / "db" / "candidates.parquet")[EMB])
        # 3. link tables equal their own experiments'
        ss = pd.read_parquet(d["stack"] / "db" / "shared_state.parquet")
        pd.testing.assert_frame_equal(ss, pd.read_parquet(d["E15 shared_state"] / "db" / "shared_state.parquet"))
        for table in ("files", "classes", "functions"):
            got = pd.read_parquet(d["stack"] / "db" / f"{table}.parquet")
            assert "previous_version_id" not in got.columns
            pd.testing.assert_frame_equal(got, pd.read_parquet(d["E14 no_prev_version"] / "db" / f"{table}.parquet"))
        other = {p.name for p in (d["plain"] / "db").glob("*.parquet")} - {"candidates.parquet", "files.parquet",
                                                                          "classes.parquet", "functions.parquet"}
        for name in sorted(other):   # every other table is plain's, untouched
            assert sha(d["stack"] / "db" / name) == sha(d["plain"] / "db" / name), name
        assert {p.name for p in (d["stack"] / "db").glob("*.parquet")} == {p.name for p in (d["plain"] / "db").glob("*.parquet")} | {"shared_state.parquet"}
        # 4. manifest
        man, pman = (yaml.safe_load((d[k] / "manifest.yaml").read_text()) for k in ("stack", "plain"))
        assert set(man["tables"]) == set(pman["tables"]) | {"shared_state"}
        for table, spec in pman["tables"].items():
            (spec.get("fkeys") or {}).pop("previous_version_id", None)
            assert man["tables"][table] == spec, table
        # 5. dates of shared_state rows
        fn = pd.read_parquet(d["stack"] / "db" / "functions.parquet", columns=["function_id", "valid_from"])
        start = fn.set_index("function_id").valid_from
        ends = [c for c in ss.columns if c.endswith("_id")]
        late = sum(int((ss["time"].to_numpy() < start.reindex(ss[c]).to_numpy()).sum()) for c in ends)
        # 6. flip every label, rebuild the stacked changes on a copy of plain, compare every db file
        flipped = work / "flipped" / repo
        if flipped.exists():
            shutil.rmtree(flipped)
        shutil.copytree(d["plain"], flipped)
        n_flipped = flip_labels(flipped)
        assert n_flipped > 0 and tree(flipped / "tasks") != tree(d["plain"] / "tasks"), "the label flip changed nothing"
        from rule_aware_rt.candidate_columns import add_candidate_columns
        from rule_aware_rt.emb_column import add_emb_columns, load_scores
        add_candidate_columns(flipped, stack)
        add_emb_columns(pd.read_parquet(flipped / "db" / "candidates.parquet"), load_scores(ds["exports"][repo]["id"])
                        ).to_parquet(flipped / "db" / "candidates.parquet", index=False)
        runs.apply_link_view(flipped, stack)
        for p in sorted((d["stack"] / "db").glob("*.parquet")):
            pd.testing.assert_frame_equal(pd.read_parquet(flipped / "db" / p.name), pd.read_parquet(p))
        assert (flipped / "manifest.yaml").read_text() == (d["stack"] / "manifest.yaml").read_text()

        split = {s: pd.read_parquet(d["stack"] / "tasks" / "issue-functions" / f"{s}.parquet") for s in ("train", "val")}
        totals["candidates"] += len(st); totals["shared_state"] += len(ss); totals["late_links"] += late
        totals["train_issues"] += len(split["train"]); totals["val_issues"] += len(split["val"])
        print(f"  {repo:11s} candidates {len(st):7,d} (same rows and order as plain)  shared_state {len(ss):7,d} "
              f"(dated before an end: {late})  label files flipped {n_flipped}: tables identical  "
              f"issues train {len(split['train'])} val {len(split['val'])}")
    print(f"total: {totals}")
    assert totals["late_links"] == 0
    print("STACK_TOP5_CHECK_OK")


if __name__ == "__main__":
    main()
