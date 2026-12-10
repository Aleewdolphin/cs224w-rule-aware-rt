"""E14 / E15 view keys (drop_links, extra_links, extra_links_shuffle_seed) and rule_aware_rt/dataflow.py."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from rule_aware_rt import dataflow, runs
from rule_aware_rt.runs import PipelineError

ROOT = Path(__file__).resolve().parents[1]
T0 = pd.Timestamp("2020-01-01")

CLASS_A = [   # class version 0: __init__ writes x and y, get_x reads x, bump reads and writes y, helper reads nothing
    "def __init__(self, x):\n        self.x = x\n        self.y = 0",
    "def get_x(self):\n        return self.x",
    "def bump(self):\n        self.y += 1\n        self.helper()",
    "def helper(self):\n        return 1",
]


def functions() -> pd.DataFrame:
    """Two class versions of one class (the second a later commit), one module-level pair, one broken function."""
    code = CLASS_A + CLASS_A + ["def setup():\n    global CONFIG\n    CONFIG = {}", "def use():\n    return CONFIG['a']",
                                "def broken(:\n    pass"]
    n = len(code)
    df = pd.DataFrame({
        "function_id": range(n),
        "file_id": pd.array([0] * 4 + [1] * 4 + [2, 2, 2], dtype="Int64"),
        "class_id": pd.array([0] * 4 + [1] * 4 + [None] * 3, dtype="Int64"),
        "parent_function_id": pd.array([None] * n, dtype="Int64"),
        "name": [f"f{i}" for i in range(n)], "signature": "", "code": code, "is_test": False,
        "valid_from": [T0] * 4 + [T0 + pd.Timedelta(days=5)] * 4 + [T0] * 3,
        "previous_version_id": pd.array([None] * 4 + [0, 1, 2, 3] + [None] * 3, dtype="Int64"),
    })
    df["valid_from"] = df.valid_from.astype("datetime64[us]")
    return df


def test_state_access_reads_writes_and_skips_method_calls():
    a = dataflow.state_access("def bump(self):\n        self.y += 1\n        self.helper()\n        z = self.x")
    assert a["self_writes"] == {"y"} and a["self_reads"] == {"y", "x"}, "a call self.helper() is not a read"
    g = dataflow.state_access("def setup():\n    global CONFIG\n    CONFIG = {}\n    local = 1\n    return local")
    assert g["module_writes"] == {"CONFIG"} and "local" not in g["module_reads"]
    assert dataflow.state_access("def broken(:\n    pass") is None


def test_shared_state_links_are_within_a_class_version_dated_like_calls():
    links, stats = dataflow.build_shared_state(functions())
    assert stats["unparsed"] == 1 and stats["links_module"] == 1
    got = {(int(w), int(r), n) for w, r, n in zip(links.writer_id, links.reader_id, links.name)}
    assert {(0, 1, "self.x"), (0, 2, "self.y"), (4, 5, "self.x"), (4, 6, "self.y"), (8, 9, "global CONFIG")} <= got
    assert not (links.writer_id == links.reader_id).any() and not links.duplicated(["writer_id", "reader_id", "scope"]).any()
    fn = functions().set_index("function_id")
    same = [fn.class_id[w] == fn.class_id[r] for w, r, s in zip(links.writer_id, links.reader_id, links.scope) if s == "self"]
    assert all(same), "a self link never leaves its class version"
    later = links[links.writer_id >= 4].query("scope == 'self'")
    assert (later.time == T0 + pd.Timedelta(days=5)).all(), "time = the later valid_from of the two ends, as in calls"
    assert str(links.writer_id.dtype) == "Int64" and links.time.dtype == fn.valid_from.dtype


def test_shuffled_shared_state_keeps_classes_degrees_and_cells():
    fns = functions()
    links, _ = dataflow.build_shared_state(fns)
    out = dataflow.shuffle_shared_state(links, fns, 0)
    assert len(out) == len(links) and (out.dtypes == links.dtypes).all()
    for col in ("name", "scope", "time"):
        pd.testing.assert_series_equal(out[col], links[col])
    cls = fns.set_index("function_id").class_id
    s = out.scope == "self"
    assert (out.writer_id[s].map(cls).values == links.writer_id[s].map(cls).values).all(), "links stay in their class"
    assert not (out.writer_id == out.reader_id).any()
    assert sorted(out.writer_id.value_counts()) == sorted(links.writer_id.value_counts())
    pd.testing.assert_frame_equal(out, dataflow.shuffle_shared_state(links, fns, 0))
    assert not out.equals(dataflow.shuffle_shared_state(links, fns, 1)) or not out.equals(links)


def assembled_folder(tmp_path: Path) -> Path:
    out = tmp_path / "grepo-x"
    (out / "db").mkdir(parents=True)
    fns = functions()
    fns.to_parquet(out / "db" / "functions.parquet", index=False)
    pd.DataFrame({"class_id": [0, 1], "file_id": pd.array([0, 1], dtype="Int64"), "valid_from": [T0, T0],
                  "previous_version_id": pd.array([None, 0], dtype="Int64")}).to_parquet(out / "db" / "classes.parquet", index=False)
    pd.DataFrame({"caller_id": pd.array([1], dtype="Int64"), "callee_id": pd.array([2], dtype="Int64"), "time": [T0]}) \
        .to_parquet(out / "db" / "calls.parquet", index=False)
    man = {"name": "x", "tables": {
        "classes": {"pkey": "class_id", "time_col": "valid_from", "fkeys": {"file_id": "files", "previous_version_id": "classes"}},
        "functions": {"pkey": "function_id", "time_col": "valid_from",
                      "fkeys": {"file_id": "files", "class_id": "classes", "previous_version_id": "functions"}},
        "calls": {"pkey": None, "time_col": "time", "fkeys": {"caller_id": "functions", "callee_id": "functions"}}}}
    (out / "manifest.yaml").write_text(yaml.safe_dump(man, sort_keys=False))
    return out


def test_no_link_keys_change_nothing(tmp_path):
    out = assembled_folder(tmp_path)
    before = {p.name: p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}
    assert runs.apply_link_view(out, {"tables": "plain"}) == {}
    assert {p.name: p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()} == before
    assert runs.view_label({"tables": "plain"}) == "plain"
    assert runs.view_label({"tables": "rules", "rule_min_conf": 0.1, "rule_shuffle_seed": 0}) == "rules>=0.1+shuffle0"


def test_drop_previous_version_removes_column_and_foreign_key(tmp_path):
    out = assembled_folder(tmp_path)
    counts = runs.apply_link_view(out, {"tables": "plain", "drop_links": ["previous_version"]})
    man = yaml.safe_load((out / "manifest.yaml").read_text())
    for table in ("functions", "classes"):
        assert "previous_version_id" not in man["tables"][table]["fkeys"]
        assert "previous_version_id" not in pd.read_parquet(out / "db" / f"{table}.parquet").columns
    assert man["tables"]["functions"]["fkeys"] == {"file_id": "files", "class_id": "classes"}
    assert len(pd.read_parquet(out / "db" / "functions.parquet")) == 11, "same rows"
    assert sorted(counts["previous_version_id dropped"]) == ["classes", "functions"]
    assert runs.view_label({"tables": "plain", "drop_links": ["previous_version"]}) == "plain-previous_version"


def test_drop_a_link_table_and_add_shared_state(tmp_path):
    out = assembled_folder(tmp_path)
    counts = runs.apply_link_view(out, {"tables": "plain", "drop_links": ["calls"], "extra_links": ["shared_state"]})
    man = yaml.safe_load((out / "manifest.yaml").read_text())
    assert "calls" not in man["tables"] and not (out / "db" / "calls.parquet").exists()
    assert man["tables"]["shared_state"] == {"pkey": None, "time_col": "time",
                                             "fkeys": {"writer_id": "functions", "reader_id": "functions"}}
    links = pd.read_parquet(out / "db" / "shared_state.parquet")
    assert counts["shared_state"] == len(links) > 0 and counts["shared_state_unparsed"] == 1
    out2 = assembled_folder(tmp_path / "shuf")
    runs.apply_link_view(out2, {"tables": "plain", "extra_links": ["shared_state"], "extra_links_shuffle_seed": 0})
    shuf = pd.read_parquet(out2 / "db" / "shared_state.parquet")
    assert len(shuf) == len(links) and shuf.name.equals(links.name)


def test_link_keys_are_checked():
    for bad in ({"drop_links": ["nope"]}, {"drop_links": []}, {"extra_links": ["calls"]},
                {"extra_links_shuffle_seed": 0}, {"extra_links": ["shared_state"], "extra_links_shuffle_seed": -1},
                {"extra_links": ["shared_state"], "extra_links_shuffle_seed": True}):
        with pytest.raises(PipelineError):
            runs.check_links({"tables": "plain", **bad})
    assert runs.view_label({"tables": "plain", "extra_links": ["shared_state"], "extra_links_shuffle_seed": 0}) \
        == "plain+shared_state_shuffle0"


def test_e14_e15_experiment_files_and_unchanged_hashes():
    e14 = runs.load_experiment("e14_drop_prev_version", ROOT)
    e15 = runs.load_experiment("e15_dataflow_links", ROOT)
    dev6 = runs.load_experiment("dev6_rules", ROOT)
    for e in (e14, e15):
        assert e["model"] == dev6["model"] and e["dataset"] == "dev6" and e["grid"]["seed"] == [0]
    assert [runs.view_label(r["view"]) for r in runs.expand_grid(e14)] == ["plain-previous_version"]
    assert [(r["arm"], runs.view_label(r["view"])) for r in runs.expand_grid(e15)] == [
        ("shared_state", "plain+shared_state"), ("shared_state_shuffled", "plain+shared_state_shuffle0")]
    assert {s["sheet_id"] for s in e15["sheet"].values()} == {"E15"} and e14["sheet"]["no_prev_version"]["baseline"] == "R0"
    # the new optional keys change nothing for files that do not use them (hashes from before this change)
    assert runs.config_hash(runs.config_of(dev6)) == "bb880a3e51234795"
    assert runs.config_hash(runs.config_of(runs.load_experiment("e09_rule_controls", ROOT))) == "1882be444955c023"
    assert json.dumps(dev6["grid"]["arm"]["plain"]["view"]) == '{"tables": "plain"}'
