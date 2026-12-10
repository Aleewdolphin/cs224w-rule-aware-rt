"""rule_aware_rt/runs.py, collapse_versions: the `versions: changed` view (the context-diet experiment).

GREPO writes a new version row for every function, class and file a commit touches, even when its code did not
change (81% of twine's function rows). The view keeps only versions that changed and points every reference at the
version kept. It must lose no code, keep every reference valid and in time order, and leave the candidates and labels
the runs are scored on exactly as they were.
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from rule_aware_rt import runs
from rule_aware_rt.runs import PipelineError

ROOT = Path(__file__).resolve().parents[1]
TWINE = ROOT / "data" / "relbench" / "grepo-twine"
T = [pd.Timestamp("2020-01-01") + pd.Timedelta(days=d) for d in range(10)]

MANIFEST = {
    "name": "grepo-tiny",
    "tables": {
        "files": {"pkey": "file_id", "time_col": "valid_from", "fkeys": {"previous_version_id": "files"}},
        "classes": {
            "pkey": "class_id",
            "time_col": "valid_from",
            "fkeys": {"file_id": "files", "previous_version_id": "classes"},
        },
        "functions": {
            "pkey": "function_id",
            "time_col": "valid_from",
            "fkeys": {
                "file_id": "files",
                "class_id": "classes",
                "parent_function_id": "functions",
                "previous_version_id": "functions",
            },
        },
        "calls": {"pkey": None, "time_col": "time", "fkeys": {"caller_id": "functions", "callee_id": "functions"}},
        "instantiates": {
            "pkey": None,
            "time_col": "time",
            "fkeys": {"function_id": "functions", "class_id": "classes"},
        },
        "inherits": {"pkey": None, "time_col": "time", "fkeys": {"class_id": "classes", "parent_class_id": "classes"}},
        "cochange": {
            "pkey": None,
            "time_col": "time",
            "fkeys": {"function_id": "functions", "other_function_id": "functions"},
        },
        "issues": {"pkey": "issue_id", "time_col": "time", "fkeys": {}},
        "candidates": {
            "pkey": "candidate_id",
            "time_col": "time",
            "fkeys": {"issue_id": "issues", "function_id": "functions"},
        },
    },
}


def write(folder: Path, name: str, rows: list[dict], columns: list[str]) -> None:
    pd.DataFrame(rows, columns=columns).to_parquet(folder / name, index=False)


def tiny_export(folder: Path) -> Path:
    """Two files (one touched copy), two classes (one copy), and two functions over three commits:
    foo: v0 (t0), v1 an untouched copy (t2), v2 changed (t3). bar: v0 (t0), v1 an untouched copy (t2)."""
    db = folder / "db"
    db.mkdir(parents=True)
    (folder / "manifest.yaml").write_text(yaml.safe_dump(MANIFEST, sort_keys=False))
    nan = None
    write(
        db,
        "files.parquet",
        [
            {
                "file_id": 0,
                "path": "a.py",
                "is_python": True,
                "is_test": False,
                "valid_from": T[0],
                "previous_version_id": nan,
            },
            {
                "file_id": 1,
                "path": "a.py",
                "is_python": True,
                "is_test": False,
                "valid_from": T[2],
                "previous_version_id": 0,
            },
        ],
        ["file_id", "path", "is_python", "is_test", "valid_from", "previous_version_id"],
    )
    write(
        db,
        "classes.parquet",
        [
            {
                "class_id": 0,
                "file_id": 0,
                "name": "A",
                "code": "class A: ...",
                "valid_from": T[0],
                "previous_version_id": nan,
            },
            {
                "class_id": 1,
                "file_id": 0,
                "name": "B",
                "code": "class B(A): ...",
                "valid_from": T[0],
                "previous_version_id": nan,
            },
            {
                "class_id": 2,
                "file_id": 1,
                "name": "A",
                "code": "class A: ...",
                "valid_from": T[2],
                "previous_version_id": 0,
            },
        ],
        ["class_id", "file_id", "name", "code", "valid_from", "previous_version_id"],
    )
    fcols = [
        "function_id",
        "file_id",
        "class_id",
        "parent_function_id",
        "name",
        "signature",
        "code",
        "is_test",
        "valid_from",
        "previous_version_id",
    ]
    write(
        db,
        "functions.parquet",
        [
            {
                "function_id": 0,
                "file_id": 0,
                "class_id": 0,
                "parent_function_id": nan,
                "name": "A.foo",
                "signature": "()",
                "code": "def foo(): x",
                "is_test": False,
                "valid_from": T[0],
                "previous_version_id": nan,
            },
            {
                "function_id": 1,
                "file_id": 0,
                "class_id": nan,
                "parent_function_id": nan,
                "name": "bar",
                "signature": "()",
                "code": "def bar(): z",
                "is_test": False,
                "valid_from": T[0],
                "previous_version_id": nan,
            },
            {
                "function_id": 2,
                "file_id": 1,
                "class_id": 2,
                "parent_function_id": nan,
                "name": "A.foo",
                "signature": "()",
                "code": "def foo(): x",
                "is_test": False,
                "valid_from": T[2],
                "previous_version_id": 0,
            },
            {
                "function_id": 3,
                "file_id": 1,
                "class_id": nan,
                "parent_function_id": nan,
                "name": "bar",
                "signature": "()",
                "code": "def bar(): z",
                "is_test": False,
                "valid_from": T[2],
                "previous_version_id": 1,
            },
            {
                "function_id": 4,
                "file_id": 1,
                "class_id": 2,
                "parent_function_id": nan,
                "name": "A.foo",
                "signature": "()",
                "code": "def foo(): y",
                "is_test": False,
                "valid_from": T[3],
                "previous_version_id": 2,
            },
        ],
        fcols,
    )
    write(
        db,
        "calls.parquet",
        [
            {"caller_id": 0, "callee_id": 1, "time": T[0]},
            {"caller_id": 2, "callee_id": 3, "time": T[2]},  # the same call between the copies: one fact, first at t0
            {"caller_id": 4, "callee_id": 3, "time": T[3]},  # the changed foo still calls bar: a new fact at t3
        ],
        ["caller_id", "callee_id", "time"],
    )
    write(
        db,
        "instantiates.parquet",
        [
            {"function_id": 1, "class_id": 0, "time": T[0]},
            {"function_id": 3, "class_id": 2, "time": T[2]},
        ],
        ["function_id", "class_id", "time"],
    )
    write(
        db,
        "inherits.parquet",
        [{"class_id": 1, "parent_class_id": 0, "time": T[0]}, {"class_id": 1, "parent_class_id": 2, "time": T[2]}],
        ["class_id", "parent_class_id", "time"],
    )
    write(
        db,
        "cochange.parquet",
        [  # co-change rows are events: one per commit, and the count matters
            {"function_id": 0, "other_function_id": 1, "time": T[1]},
            {"function_id": 2, "other_function_id": 3, "time": T[2]},
            {"function_id": 0, "other_function_id": 1, "time": T[2]},  # the same commit seen from the older versions
        ],
        ["function_id", "other_function_id", "time"],
    )
    write(
        db,
        "issues.parquet",
        [{"issue_id": 0, "text": "foo breaks", "time": T[2]}, {"issue_id": 1, "text": "foo again", "time": T[4]}],
        ["issue_id", "text", "time"],
    )
    write(
        db,
        "candidates.parquet",
        [
            {"candidate_id": 0, "issue_id": 0, "function_id": 2, "text_score": 0.9, "text_rank": 1, "time": T[2]},
            {"candidate_id": 1, "issue_id": 0, "function_id": 3, "text_score": 0.1, "text_rank": 2, "time": T[2]},
            {"candidate_id": 2, "issue_id": 1, "function_id": 4, "text_score": 0.9, "text_rank": 1, "time": T[4]},
            {"candidate_id": 3, "issue_id": 1, "function_id": 3, "text_score": 0.1, "text_rank": 2, "time": T[4]},
        ],
        ["candidate_id", "issue_id", "function_id", "text_score", "text_rank", "time"],
    )
    for task in ("candidate-changed", "issue-functions"):
        (folder / "tasks" / task).mkdir(parents=True)
    write(
        folder / "tasks" / "candidate-changed",
        "val.parquet",
        [{"candidate_id": 0, "timestamp": T[2], "changed": 1}, {"candidate_id": 1, "timestamp": T[2], "changed": 0}],
        ["candidate_id", "timestamp", "changed"],
    )
    write(
        folder / "tasks" / "candidate-changed",
        "test.parquet",
        [{"candidate_id": 2, "timestamp": T[4], "changed": 1}, {"candidate_id": 3, "timestamp": T[4], "changed": 0}],
        ["candidate_id", "timestamp", "changed"],
    )
    write(
        folder / "tasks" / "issue-functions",
        "val.parquet",
        [{"issue_id": 0, "function_id": [2], "timestamp": T[2]}],
        ["issue_id", "function_id", "timestamp"],
    )
    write(
        folder,
        "eval_issue_gold.parquet",
        [
            {"issue_id": 0, "issue_key": 10, "split": "val", "n_gold": 1},
            {"issue_id": 1, "issue_key": 11, "split": "test", "n_gold": 1},
        ],
        ["issue_id", "issue_key", "split", "n_gold"],
    )
    write(
        folder,
        "function_end.parquet",
        [
            {"function_id": 0, "valid_to": T[2]},
            {"function_id": 1, "valid_to": T[2]},
            {"function_id": 2, "valid_to": T[3]},
            {"function_id": 3, "valid_to": None},
            {"function_id": 4, "valid_to": None},
        ],
        ["function_id", "valid_to"],
    )
    return folder


def read(folder: Path, table: str) -> pd.DataFrame:
    return pd.read_parquet(folder / "db" / f"{table}.parquet")


def check_references(folder: Path) -> None:
    """Every primary key is the row's position (RT's preprocessing reads it so), every foreign key points at a row
    that exists, and never at a row dated after the row that points at it."""
    manifest = yaml.safe_load((folder / "manifest.yaml").read_text())["tables"]
    tables = {t: read(folder, t) for t in manifest}
    for name, spec in manifest.items():
        df = tables[name]
        if spec["pkey"]:
            assert df[spec["pkey"]].tolist() == list(range(len(df))), f"{name}.{spec['pkey']} is not 0..n-1"
        for col, target in spec["fkeys"].items():
            tspec = manifest[target]
            ref = df[[col, spec["time_col"]]].dropna(subset=[col]) if spec["time_col"] else df[[col]].dropna()
            born = tables[target].set_index(tspec["pkey"])[tspec["time_col"]]
            missing = set(ref[col].astype(int)) - set(born.index)
            assert not missing, f"{name}.{col} points at missing {target} rows {sorted(missing)[:5]}"
            if spec["time_col"] and tspec["time_col"]:
                late = ref[born.loc[ref[col].astype(int)].to_numpy() > ref[spec["time_col"]].to_numpy()]
                assert late.empty, f"{name}.{col} points at {target} rows dated after it:\n{late.head()}"


def test_untouched_copies_go_and_every_reference_moves_to_the_version_kept(tmp_path):
    folder = tiny_export(tmp_path / "grepo-tiny")
    counts = runs.collapse_versions(folder)
    assert counts == {
        "files": (2, 1),
        "classes": (3, 2),
        "functions": (5, 3),
        "calls": (3, 2),
        "instantiates": (2, 1),
        "inherits": (2, 1),
        "cochange": (3, 2),
    }
    f = read(folder, "functions").set_index("function_id")
    # kept: foo v0, bar v0, foo v2 (export id 4), renumbered 0, 1, 2: RT reads an id as the row's position
    assert list(f.index) == [0, 1, 2] and f.code[2] == "def foo(): y"
    assert f.previous_version_id[2] == 0, "the changed foo now follows the first foo"
    assert f.file_id[2] == 0 and f.class_id[2] == 0, "and lives in the file and class versions kept"
    calls = read(folder, "calls")
    assert calls[["caller_id", "callee_id"]].values.tolist() == [[0, 1], [2, 1]]
    assert calls.time.tolist() == [T[0], T[3]], "a repeated fact keeps the time it first held"
    co = read(folder, "cochange")
    assert co.values.tolist() == [[0, 1, T[1]], [0, 1, T[2]]], "one row per commit: the count of co-changes survives"
    assert read(folder, "instantiates").values.tolist() == [[1, 0, T[0]]]
    assert read(folder, "inherits").values.tolist() == [[1, 0, T[0]]]
    check_references(folder)


def test_the_scored_candidates_and_their_code_are_unchanged(tmp_path):
    folder = tiny_export(tmp_path / "grepo-tiny")
    before = read(folder, "candidates").merge(
        read(folder, "functions")[["function_id", "code", "name"]], on="function_id"
    )
    gold = pd.read_parquet(folder / "eval_issue_gold.parquet")
    runs.collapse_versions(folder)
    after = read(folder, "candidates").merge(
        read(folder, "functions")[["function_id", "code", "name"]], on="function_id"
    )
    assert after.candidate_id.tolist() == before.candidate_id.tolist()
    assert after.code.tolist() == before.code.tolist() and after.name.tolist() == before.name.tolist(), "no code lost"
    assert after.function_id.tolist() == [0, 1, 2, 1]
    assert pd.read_parquet(folder / "eval_issue_gold.parquet").equals(gold)
    assert pd.read_parquet(folder / "tasks" / "issue-functions" / "val.parquet").function_id[0].tolist() == [0]
    original = pd.read_parquet(folder / runs.ORIGINAL_CANDIDATES)
    assert original.function_id.tolist() == [2, 3, 4, 3], "the export's own ids, for joins with other runs"
    end = pd.read_parquet(folder / "function_end.parquet").set_index("function_id").valid_to
    assert end[0] == T[3] and pd.isna(end[1]) and pd.isna(end[2]), "a kept version ends when its last copy ended"


def test_candidate_frame_reports_the_exports_function_ids(tmp_path):
    folder = tiny_export(tmp_path / "relbench" / "grepo-tiny")
    want = runs.candidate_frame(tmp_path, "tiny", "familiar")
    runs.collapse_versions(folder)
    got = runs.candidate_frame(tmp_path, "tiny", "familiar")
    pd.testing.assert_frame_equal(got, want)


def test_collapsing_twice_changes_nothing_and_a_second_call_is_refused(tmp_path):
    folder = tiny_export(tmp_path / "grepo-tiny")
    runs.collapse_versions(folder)
    with pytest.raises(PipelineError, match="already"):
        runs.collapse_versions(folder)


def test_rule_links_follow_the_versions_kept(tmp_path):
    folder = tiny_export(tmp_path / "grepo-tiny")
    write(
        folder / "db",
        "rule_links.parquet",
        [{"issue_id": 0, "function_id": 2, "other_function_id": 3, "rule_id": 0, "confidence": 0.3, "time": T[2]}],
        ["issue_id", "function_id", "other_function_id", "rule_id", "confidence", "time"],
    )
    runs.collapse_versions(folder)
    assert read(folder, "rule_links")[["function_id", "other_function_id"]].values.tolist() == [[0, 1]]


def test_view_key_versions(tmp_path):
    assert runs.view_label({"tables": "plain", "versions": "changed"}) == "plain+changed"
    assert runs.view_label({"tables": "plain", "versions": "all"}) == "plain"
    assert runs.view_label({"tables": "rules", "rule_min_conf": 0.1, "versions": "changed"}) == "rules>=0.1+changed"


@pytest.mark.skipif(not (TWINE / "db" / "functions.parquet").exists(), reason="needs the local twine export")
def test_on_the_real_twine_export(tmp_path):
    import shutil

    folder = tmp_path / "grepo-twine"
    shutil.copytree(TWINE, folder)
    before = read(folder, "candidates").merge(read(folder, "functions")[["function_id", "code"]], on="function_id")
    counts = runs.collapse_versions(folder)
    # 9,997 -> 3,346 function rows. Not 81%: a function whose class got a new version keeps its own new version,
    # so it points at the class as it is then (the view drops only rows that would say nothing new).
    assert counts["functions"][1] < 0.4 * counts["functions"][0], counts
    after = read(folder, "candidates").merge(read(folder, "functions")[["function_id", "code"]], on="function_id")
    assert len(after) == len(before) and after.code.tolist() == before.code.tolist()
    check_references(folder)
