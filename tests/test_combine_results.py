"""scripts/combine_results.py must reproduce the committed cross-repository tables from the per-repo CSVs."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("combine_results", ROOT / "scripts" / "combine_results.py")
combine_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(combine_results)


def test_reproduces_committed_coverage_table_byte_for_byte(tmp_path):
    coverage, _ = combine_results.combine(ROOT / "results")
    out = tmp_path / "combined_shortlist_coverage.csv"
    coverage.to_csv(out, index=False)
    assert out.read_bytes() == (ROOT / "results" / "combined_shortlist_coverage.csv").read_bytes()


def test_committed_baselines_table_is_current(tmp_path):
    _, baselines = combine_results.combine(ROOT / "results")
    committed = pd.read_csv(ROOT / "results" / "combined_baselines.csv")
    pd.testing.assert_frame_equal(baselines.reset_index(drop=True), committed, check_dtype=False)


def test_pooled_numbers_match_the_milestone_draft():
    _, b = combine_results.combine(ROOT / "results")
    row = b[(b.method == "TF-IDF text match") & (b.split == "val+test")].iloc[0]
    assert row.issues == 111
    assert (round(row["R@1"], 3), round(row["R@5"], 3), round(row["R@10"], 3)) == (0.125, 0.365, 0.465)
