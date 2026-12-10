"""rule_aware_rt/runs.py: names, the experiment file, dataset checks, the one Drive-write function, run folders.

Everything runs against a tiny made-up export in a temporary "Drive" folder: no real data, no GPU.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from rule_aware_rt import runs
from rule_aware_rt.runs import PipelineError

GIT = {"commit": "ab12cd3" + "0" * 33, "commit7": "ab12cd3", "branch": "some-branch", "dirty": False}


@pytest.fixture(autouse=True)
def default_runs_folder(monkeypatch):
    monkeypatch.delenv(runs.RUNS_FOLDER_ENV, raising=False)   # a scratch setting in the shell must not change the tests


# ---------------------------------------------------------------------------------------------------
# a tiny export and rule build
# ---------------------------------------------------------------------------------------------------

def make_export(folder: Path, n_issues: int = 10, n_cands: int = 4) -> Path:
    """An export with the files runs.py reads: 10 issues (8 train, 1 val, 1 test), 4 candidates each."""
    (folder / "db").mkdir(parents=True)
    t0 = pd.Timestamp("2020-01-01")
    split = ["train"] * (n_issues - 2) + ["val", "test"]
    issues = pd.DataFrame({"issue_id": range(n_issues), "text": "an issue", "time": [t0 + pd.Timedelta(days=i) for i in range(n_issues)]})
    cands = pd.DataFrame([{"candidate_id": i * n_cands + j, "issue_id": i, "function_id": 100 + j, "text_score": 1.0 / (j + 1),
                           "text_rank": j + 1, "time": issues.time[i]} for i in range(n_issues) for j in range(n_cands)])
    issues.to_parquet(folder / "db" / "issues.parquet", index=False)
    cands.to_parquet(folder / "db" / "candidates.parquet", index=False)
    for s in runs.SPLITS:
        ids = [i for i in range(n_issues) if split[i] == s]
        part = cands[cands.issue_id.isin(ids)]
        (folder / "tasks" / "candidate-changed").mkdir(parents=True, exist_ok=True)
        (folder / "tasks" / "issue-functions").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"candidate_id": part.candidate_id, "timestamp": part.time, "changed": (part.text_rank == 2).astype(int)}) \
            .to_parquet(folder / "tasks" / "candidate-changed" / f"{s}.parquet", index=False)
        pd.DataFrame({"issue_id": ids, "function_id": [[101, 999]] * len(ids), "timestamp": issues.time[ids]}) \
            .to_parquet(folder / "tasks" / "issue-functions" / f"{s}.parquet", index=False)
    pd.DataFrame({"issue_id": range(n_issues), "issue_key": range(n_issues), "split": split, "n_gold": 2}) \
        .to_parquet(folder / "eval_issue_gold.parquet", index=False)
    (folder / "manifest.yaml").write_text(yaml.safe_dump({"name": "x", "tables": {"issues": {}, "candidates": {}}}))
    (folder / "results").mkdir()
    (folder / "results" / "side.csv").write_text("not a table for RT\n")
    (folder / "fingerprint.txt").write_text(runs.export_fingerprint(folder) + "\n")
    return folder


def make_rules(folder: Path, repos: list[str]) -> None:
    rules = pd.DataFrame({"rule_id": [0, 1, 2], "template": ["a", "b", "c"], "shape": ["one link", "chain", "one link"],
                          "std_confidence": [0.5, 0.2, 0.05]})
    links = pd.DataFrame({"issue_id": [0, 0, 9], "function_id": [100, 101, 102], "other_function_id": [101, 102, 103],
                          "rule_id": pd.array([0, 1, 2], dtype="Int64"), "confidence": [0.5, 0.2, 0.05],
                          "time": pd.Timestamp("2020-01-01")})
    for repo in repos:
        (folder / repo).mkdir(parents=True)
        rules.to_parquet(folder / repo / "rules.parquet", index=False)
        links.to_parquet(folder / repo / "rule_links.parquet", index=False)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake Drive holding dataset `tiny` (repositories alpha, twine; a rule build mined on both) and a checkout."""
    drive, root = tmp_path / "drive", tmp_path / "checkout"
    monkeypatch.setenv("CS224W_DRIVE", str(drive))
    monkeypatch.setenv("CS224W_CACHE", str(tmp_path / "cache"))
    for d in runs.drive_folders():
        (drive / d).mkdir(parents=True)
    exports = {}
    for repo in ("alpha", "twine"):
        export_id = f"{repo}_2026-01-01_ab12cd3"
        folder = make_export(tmp_path / "build" / export_id)
        z = runs.zip_folder(folder, tmp_path / "build" / f"{export_id}.zip")
        runs.drive_write(runs.export_zip(drive, repo, export_id), src=z)
        exports[repo] = {"id": export_id, "tier": "familiar", "fingerprint": (folder / "fingerprint.txt").read_text().strip(),
                         "sha256": runs.sha256_file(z)}
    rule_id = "pool-tiny_2026-01-01_ab12cd3"
    make_rules(tmp_path / "build" / rule_id, list(exports))
    manifest = {"id": rule_id, "pool": "pool-tiny", "code_commit": "ab12cd3",
                "mined_on": {r: {"export": e["id"], "fingerprint": e["fingerprint"]} for r, e in exports.items()},
                "applied_to": {r: e["id"] for r, e in exports.items()},
                "chosen": {"min_std_confidence": 0.2, "maxad": 3}, "min_confidence_written": 0.01}
    (tmp_path / "build" / rule_id / "manifest.json").write_text(json.dumps(manifest))
    z = runs.zip_folder(tmp_path / "build" / rule_id, tmp_path / "build" / f"{rule_id}.zip")
    runs.drive_write(runs.rule_zip(drive, rule_id), src=z)
    (root / "datasets").mkdir(parents=True)
    (root / "experiments").mkdir()
    ds = {"exports": exports, "rules": rule_id, "rules_sha256": runs.sha256_file(z)}
    (root / "datasets" / "tiny.yaml").write_text(yaml.safe_dump(ds, sort_keys=False))
    exp = {"dataset": "tiny", "model": {"init": "stub"}, "baseline_arm": "plain",
           "grid": {"arm": {"plain": {"view": {"tables": "plain"}}, "rules": {"view": {"tables": "rules", "rule_min_conf": 0.2}}},
                    "seed": [0, 1]}}
    (root / "experiments" / "exp.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
    return {"drive": drive, "root": root, "manifest": manifest, "exp": exp, "tmp": tmp_path}


def write_experiment(world, name, **changes):
    exp = json.loads(json.dumps(world["exp"]))
    for key, value in changes.items():
        if key == "model":
            exp["model"].update(value)
        else:
            exp[key] = value
    (world["root"] / "experiments" / f"{name}.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
    return name


# ---------------------------------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------------------------------

def test_run_and_build_ids_carry_the_commit():
    assert runs.run_id("pilot_rules", "plain", 0, GIT) == "pilot_rules__plain__s0__ab12cd3"
    assert runs.run_id("pilot_rules", "plain", 0, {**GIT, "dirty": True}) == "pilot_rules__plain__s0__ab12cd3-dirty"
    assert runs.build_id("twine", GIT, "2026-11-10") == "twine_2026-11-10_ab12cd3"
    assert runs.repo_of_export("filesystem_spec_2026-11-10_ab12cd3") == "filesystem_spec"
    with pytest.raises(PipelineError):
        runs.run_id("bad__name", "plain", 0, GIT)


def test_drive_root_names_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("CS224W_DRIVE", raising=False)
    if not Path(runs.COLAB_DRIVE).exists():
        with pytest.raises(PipelineError, match="CS224W_DRIVE is not set"):
            runs.drive_root()
    monkeypatch.setenv("CS224W_DRIVE", str(tmp_path / "nowhere"))
    with pytest.raises(PipelineError, match="not a folder"):
        runs.drive_root()


# ---------------------------------------------------------------------------------------------------
# the one Drive-write function
# ---------------------------------------------------------------------------------------------------

def test_drive_write_refuses_an_existing_path(tmp_path):
    dest = tmp_path / "builds" / "rules" / "x.zip"
    runs.drive_write(dest, b"first")
    with pytest.raises(PipelineError, match="refusing to overwrite"):
        runs.drive_write(dest, b"second")
    assert dest.read_bytes() == b"first"
    assert [p.name for p in dest.parent.iterdir()] == ["x.zip"], "no temporary file is left behind"


def test_drive_write_replaces_only_inside_an_unfinished_run(tmp_path):
    folder = tmp_path / "runs_rounds" / "exp__plain__s0__ab12cd3"
    runs.drive_write(folder / "run.json", json.dumps({"status": "running"}))
    runs.drive_write(folder / "log.txt", "one", replace_in_unfinished_run=True)
    runs.drive_write(folder / "log.txt", "two", replace_in_unfinished_run=True)
    assert (folder / "log.txt").read_text() == "two"
    runs.drive_write(folder / "run.json", json.dumps({"status": "done"}), replace_in_unfinished_run=True)
    with pytest.raises(PipelineError, match="done run is frozen"):
        runs.drive_write(folder / "log.txt", "three", replace_in_unfinished_run=True)
    build = runs.drive_write(tmp_path / "builds" / "rules" / "x.zip", b"first")
    with pytest.raises(PipelineError, match="only files directly inside runs_rounds"):
        runs.drive_write(build, b"second", replace_in_unfinished_run=True)
    old = runs.drive_write(tmp_path / "runs" / "exp__plain__s0__0000000" / "log.txt", "old")   # the old folder
    with pytest.raises(PipelineError, match="only files directly inside runs_rounds"):
        runs.drive_write(old, "changed", replace_in_unfinished_run=True)
    with pytest.raises(PipelineError, match="only runs_rounds/results.csv"):
        runs.drive_write(folder / "log.txt", "x", rebuilt=True)


# ---------------------------------------------------------------------------------------------------
# where runs go: runs_rounds/, with the old runs/ read for comparisons
# ---------------------------------------------------------------------------------------------------

def test_new_runs_go_to_runs_rounds_and_an_override_names_another_folder(tmp_path, monkeypatch):
    assert runs.runs_folder() == "runs_rounds" and runs.RUNS_FOLDER == "runs_rounds"
    assert runs.run_dir(tmp_path, "x__plain__s0__ab12cd3") == tmp_path / "runs_rounds" / "x__plain__s0__ab12cd3"
    assert "runs" not in runs.drive_folders() and "runs_rounds" in runs.drive_folders()
    monkeypatch.setenv(runs.RUNS_FOLDER_ENV, "runs_scratch")
    assert runs.run_dir(tmp_path, "r") == tmp_path / "runs_scratch" / "r"
    monkeypatch.setenv(runs.RUNS_FOLDER_ENV, "a/b")
    with pytest.raises(PipelineError, match="not a path"):
        runs.runs_folder()


def test_reading_falls_back_to_the_old_folder_and_says_so(tmp_path):
    def put(folder, rid, start):
        runs.drive_write(tmp_path / folder / rid / "run.json", json.dumps(
            {"run_id": rid, "experiment": rid.split("__")[0], "arm": "plain", "seed": 0, "status": "done", "start": start}))
    put("runs", "baselines_dev6__tfidf__s0__843d85e", "2026-12-01")
    put("runs", "both__plain__s0__1111111", "2026-12-02")            # in both folders: the new copy wins
    put("runs_rounds", "both__plain__s0__1111111", "2026-12-03")
    put("runs_rounds", "dev6_rules__plain__s0__2222222", "2026-12-04")
    found = {r["run_id"]: r for r in runs.list_runs(tmp_path)}
    assert set(found) == {"baselines_dev6__tfidf__s0__843d85e", "both__plain__s0__1111111", "dev6_rules__plain__s0__2222222"}
    assert found["baselines_dev6__tfidf__s0__843d85e"]["old_folder"] is True
    assert found["both__plain__s0__1111111"]["old_folder"] is False and found["both__plain__s0__1111111"]["start"] == "2026-12-03"
    assert [r["run_id"] for r in runs.list_runs(tmp_path, old=False)] == ["both__plain__s0__1111111", "dev6_rules__plain__s0__2222222"]
    line = runs.old_folder_line(list(found.values()))
    assert line.startswith("NOTE: 1 run(s) read from the old folder runs/") and "baselines_dev6__tfidf__s0__843d85e" in line
    assert runs.old_folder_line([found["dev6_rules__plain__s0__2222222"]]) == ""


# ---------------------------------------------------------------------------------------------------
# fingerprint
# ---------------------------------------------------------------------------------------------------

def test_fingerprint_follows_the_evaluation_candidates_not_the_rule_tables(tmp_path):
    a, b = make_export(tmp_path / "a"), make_export(tmp_path / "b")
    assert runs.export_fingerprint(a) == runs.export_fingerprint(b)
    pd.DataFrame({"rule_id": [0]}).to_parquet(b / "db" / "rules.parquet")          # rule tables: no change
    train = b / "tasks" / "candidate-changed" / "train.parquet"
    pd.read_parquet(train).head(3).to_parquet(train, index=False)                  # training rows: no change
    assert runs.export_fingerprint(a) == runs.export_fingerprint(b)
    val = b / "tasks" / "candidate-changed" / "val.parquet"
    pd.read_parquet(val).head(3).to_parquet(val, index=False)                      # a shorter shortlist: changes
    assert runs.export_fingerprint(a) != runs.export_fingerprint(b)
    assert runs.dataset_fingerprint({"x": "1", "y": "2"}) == runs.dataset_fingerprint({"y": "2", "x": "1"})
    assert runs.dataset_fingerprint({"x": "1", "y": "2"}) != runs.dataset_fingerprint({"x": "1", "y": "3"})


# ---------------------------------------------------------------------------------------------------
# the experiment file
# ---------------------------------------------------------------------------------------------------

def test_grid_expands_arms_then_seeds_and_shards_split_it(world):
    exp = runs.load_experiment("exp", world["root"])
    grid = runs.expand_grid(exp)
    assert [(r["arm"], r["seed"]) for r in grid] == [("plain", 0), ("plain", 1), ("rules", 0), ("rules", 1)]
    assert grid[2]["view"] == {"tables": "rules", "rule_min_conf": 0.2}
    all_ids = [r["run_id"] for r in runs.todo(exp, GIT, world["drive"])["runs"]]
    halves = [[r["run_id"] for r in runs.todo(exp, GIT, world["drive"], f"{i}/2")["runs"]] for i in (0, 1)]
    assert sorted(halves[0] + halves[1]) == sorted(all_ids) and not set(halves[0]) & set(halves[1])
    with pytest.raises(PipelineError, match="SHARD"):
        runs.parse_shard("2/2")


@pytest.mark.parametrize("changes, message", [
    ({"cache": True}, "cache: true"),
    ({"model": {"init": "run:exp__plain__s0__ab12cd3"}}, "re-scoring"),
    ({"model": {"init": "rt-j", "train": False, "steps": 10}}, "zero-shot"),
    ({"model": {"select_by": "val_r10"}}, "select_by"),
])
def test_switches_that_are_not_switched_on_are_refused(world, changes, message):
    name = write_experiment(world, "later", **changes)
    with pytest.raises(PipelineError, match="not available yet") as e:
        runs.load_experiment(name, world["root"])
    assert message in str(e.value)


def test_claiming_is_refused_and_bad_files_are_named(world):
    exp = runs.load_experiment("exp", world["root"])
    with pytest.raises(PipelineError, match="not available yet"):
        runs.todo(exp, GIT, world["drive"], claim=True)
    with pytest.raises(PipelineError, match="no experiments/nope.yaml"):
        runs.load_experiment("nope", world["root"])
    with pytest.raises(PipelineError, match="baseline_arm"):
        runs.load_experiment(write_experiment(world, "bad", baseline_arm="other"), world["root"])
    with pytest.raises(PipelineError, match="steps"):
        runs.load_experiment(write_experiment(world, "nosteps", model={"init": "rt-j"}), world["root"])


def test_smoke_means_small_settings(world):
    exp = runs.load_experiment(write_experiment(world, "smoke", smoke=True, model={"init": "rt-j", "steps": 480}), world["root"])
    assert exp["smoke"] and exp["model"]["ctx"] == 256 and exp["model"]["steps"] == 20


# ---------------------------------------------------------------------------------------------------
# dataset assembly and its three checks
# ---------------------------------------------------------------------------------------------------

def test_dataset_checks_pass_for_a_matching_rule_build(world):
    runs.check_dataset(runs.load_dataset("tiny", world["root"]), world["manifest"])


def test_a_mismatched_export_is_refused(world):
    ds = runs.load_dataset("tiny", world["root"])
    ds["exports"]["alpha"]["id"] = "alpha_2026-02-02_ffffff0"   # another export of the same repository
    with pytest.raises(PipelineError, match="row number") as e:
        runs.check_dataset(ds, world["manifest"])
    assert "alpha_2026-02-02_ffffff0" in str(e.value) and "alpha_2026-01-01_ab12cd3" in str(e.value)


def test_an_unseen_repository_in_the_pool_is_refused(world):
    ds = runs.load_dataset("tiny", world["root"])
    ds["exports"]["alpha"]["tier"] = "unseen"
    with pytest.raises(PipelineError, match="unseen repository alpha is in the pool"):
        runs.check_dataset(ds, world["manifest"])


def test_a_pool_repository_missing_from_the_dataset_is_refused(world):
    ds = runs.load_dataset("tiny", world["root"])
    manifest = json.loads(json.dumps(world["manifest"]))
    manifest["mined_on"]["gamma"] = {"export": "gamma_2026-01-01_ab12cd3"}
    with pytest.raises(PipelineError, match="mined on gamma"):
        runs.check_dataset(ds, manifest)


def test_views_plain_drops_rule_tables_and_rules_filters_by_confidence(world):
    ds = runs.load_dataset("tiny", world["root"])
    plain = runs.assemble_dataset(ds, {"tables": "plain"}, world["tmp"] / "plain", world["drive"])
    db = world["tmp"] / "plain" / "relbench" / "grepo-alpha" / "db"
    assert not (db / "rules.parquet").exists() and not (db.parent / "results").exists()
    assert plain["view"] == "plain" and plain["line"].startswith("dataset tiny: 2 exports + pool-tiny_2026-01-01_ab12cd3, sha256 ok")

    info = runs.assemble_dataset(ds, {"tables": "rules", "rule_min_conf": 0.2}, world["tmp"] / "rules", world["drive"])
    db = world["tmp"] / "rules" / "relbench" / "grepo-alpha" / "db"
    assert list(pd.read_parquet(db / "rules.parquet").rule_id) == [0, 1]
    assert list(pd.read_parquet(db / "rule_links.parquet").rule_id) == [0, 1]
    assert info["view"] == "rules>=0.2" and info["counts"]["alpha"] == {"rules": 2, "rule_links": 2}
    assert set(yaml.safe_load((db.parent / "manifest.yaml").read_text())["tables"]) >= {"rules", "rule_links"}

    runs.assemble_dataset(ds, {"tables": "rules"}, world["tmp"] / "default", world["drive"])   # the build's own threshold
    assert len(pd.read_parquet(world["tmp"] / "default" / "relbench" / "grepo-alpha" / "db" / "rules.parquet")) == 2

    runs.assemble_dataset(ds, {"tables": "rules", "rule_min_conf": 0.01, "rule_shapes": ["one link"]}, world["tmp"] / "shapes", world["drive"])
    db = world["tmp"] / "shapes" / "relbench" / "grepo-alpha" / "db"
    assert list(pd.read_parquet(db / "rules.parquet").template) == ["a", "c"]
    assert list(pd.read_parquet(db / "rules.parquet").rule_id) == [0, 1], "ids are row numbers, so they are renumbered"
    assert list(pd.read_parquet(db / "rule_links.parquet").rule_id) == [0, 1]
    with pytest.raises(PipelineError, match="below"):
        runs.assemble_dataset(ds, {"tables": "rules", "rule_min_conf": 0.001}, world["tmp"] / "x", world["drive"])


# ---------------------------------------------------------------------------------------------------
# rule_shuffle_seed: the shuffled-links control
# ---------------------------------------------------------------------------------------------------

SHORTLIST = list(range(100, 112))   # every issue's shortlist: 12 functions, two of them (110, 111) never linked


def many_links() -> pd.DataFrame:
    """Rule links with the export's columns and dtypes: 3 issues, 2 rules, several links per (issue, rule)."""
    import numpy as np

    rng, rows = np.random.default_rng(7), []
    for issue in (0, 1, 2):
        for rule, conf in ((0, 0.5), (1, 0.2)):
            for _ in range(12):
                f, g = rng.choice(np.arange(100, 110), 2, replace=False)
                rows.append((issue, int(f), int(g), rule, conf, pd.Timestamp("2020-01-01") + pd.Timedelta(days=issue)))
    df = pd.DataFrame(rows, columns=["issue_id", "function_id", "other_function_id", "rule_id", "confidence", "time"])
    df = df.drop_duplicates(["issue_id", "function_id", "other_function_id", "rule_id"], ignore_index=True)  # as in the export
    for col in ("issue_id", "function_id", "other_function_id", "rule_id"):
        df[col] = df[col].astype("Int64")
    return df


def shortlist(issues=(0, 1, 2)) -> pd.DataFrame:
    return pd.DataFrame([{"candidate_id": 100 * i + k, "issue_id": i, "function_id": f}
                         for i in issues for k, f in enumerate(SHORTLIST)])


def degrees(df: pd.DataFrame, col: str) -> dict:
    """Per (issue, rule): the sorted list of how many links each function has in `col` (out- or in-degrees)."""
    return {k: sorted(v.value_counts().tolist()) for k, v in df.groupby(["issue_id", "rule_id"])[col]}


def test_shuffled_links_keep_the_structure_and_relabel_the_functions():
    links, cands = many_links(), shortlist()
    out = runs.shuffle_rule_links(links, cands, 0)
    assert len(out) == len(links) and list(out.columns) == list(links.columns) and (out.dtypes == links.dtypes).all()
    for col in ("issue_id", "rule_id", "confidence", "time"):   # row by row, unchanged
        pd.testing.assert_series_equal(out[col], links[col])
    assert degrees(out, "function_id") == degrees(links, "function_id")
    assert degrees(out, "other_function_id") == degrees(links, "other_function_id")
    assert not (out.function_id == out.other_function_id).any(), "no self-links"
    assert not out.duplicated(["issue_id", "function_id", "other_function_id", "rule_id"]).any(), "no duplicate rows"
    assert set(out.function_id) | set(out.other_function_id) <= set(SHORTLIST)
    assert (out.function_id != links.function_id).mean() > 0.5, "the functions must actually change"
    for issue, grp in links.groupby("issue_id"):   # one permutation per issue, the same for every rule
        new = out.loc[grp.index]
        pairs = list(zip(grp.function_id, new.function_id)) + list(zip(grp.other_function_id, new.other_function_id))
        assert len(dict(pairs)) == len(set(pairs)), f"issue {issue}: one function mapped to two"
    assert (out.function_id.isin([110, 111]) | out.other_function_id.isin([110, 111])).any(), \
        "functions without links are part of the permutation"
    pd.testing.assert_frame_equal(links, many_links())   # the input is not changed in place


def test_shuffled_links_are_the_same_whatever_the_seed_run_or_row_order():
    links, cands = many_links(), shortlist()
    one, two = runs.shuffle_rule_links(links, cands, 0), runs.shuffle_rule_links(links, cands, 0)
    pd.testing.assert_frame_equal(one, two)
    again = runs.shuffle_rule_links(links.sample(frac=1, random_state=3), cands.sample(frac=1, random_state=4), 0)
    pd.testing.assert_frame_equal(again.loc[links.index], one)
    assert not runs.shuffle_rule_links(links, cands, 1).equals(one), "another seed, another shuffle"


def test_a_link_outside_its_issues_shortlist_is_refused():
    with pytest.raises(PipelineError, match="outside their issue's shortlist"):
        runs.shuffle_rule_links(many_links(), shortlist(issues=(0, 1)), 0)


def test_shuffle_seed_in_a_view_changes_the_label_and_nothing_when_absent(world):
    ds = runs.load_dataset("tiny", world["root"])
    real = runs.assemble_dataset(ds, {"tables": "rules", "rule_min_conf": 0.01}, world["tmp"] / "real", world["drive"])
    shuf = runs.assemble_dataset(ds, {"tables": "rules", "rule_min_conf": 0.01, "rule_shuffle_seed": 0},
                                 world["tmp"] / "shuf", world["drive"])
    assert real["view"] == "rules>=0.01" and shuf["view"] == "rules>=0.01+shuffle0"
    assert real["counts"] == shuf["counts"]
    db = "relbench/grepo-alpha/db/rule_links.parquet"
    a, b = pd.read_parquet(world["tmp"] / "real" / db), pd.read_parquet(world["tmp"] / "shuf" / db)
    assert a.drop(columns=["function_id", "other_function_id"]).equals(b.drop(columns=["function_id", "other_function_id"]))
    rules = pd.read_parquet(world["tmp"] / "build" / "pool-tiny_2026-01-01_ab12cd3" / "alpha" / "rules.parquet")
    links, cands = many_links(), shortlist()
    for view in ({"tables": "rules", "rule_min_conf": 0.01}, {"tables": "rules", "rule_min_conf": 0.2}):
        r0, l0 = runs.apply_view(rules, links, view, world["manifest"])
        r1, l1 = runs.apply_view(rules, links, {**view, "rule_shuffle_seed": None}, world["manifest"], candidates=cands)
        pd.testing.assert_frame_equal(l0, l1)
        pd.testing.assert_frame_equal(r0, r1)
        _, l2 = runs.apply_view(rules, links, {**view, "rule_shuffle_seed": 0}, world["manifest"], candidates=cands)
        assert len(l2) == len(l0) and not l2.equals(l0)
        assert degrees(l2, "other_function_id") == degrees(l0, "other_function_id")
        assert runs.view_label(view) != runs.view_label({**view, "rule_shuffle_seed": 0})
        with pytest.raises(PipelineError, match="candidates"):
            runs.apply_view(rules, links, {**view, "rule_shuffle_seed": 0}, world["manifest"])


def test_shuffle_seed_is_refused_on_a_plain_view_and_when_not_a_whole_number(world):
    grid = json.loads(json.dumps(world["exp"]["grid"]))
    grid["arm"]["plain"]["view"]["rule_shuffle_seed"] = 0
    with pytest.raises(PipelineError, match="arm plain: rule_shuffle_seed shuffles rule links, so it needs `tables: rules`"):
        runs.load_experiment(write_experiment(world, "plain_shuffle", grid=grid), world["root"])
    ds = runs.load_dataset("tiny", world["root"])
    with pytest.raises(PipelineError, match="needs `tables: rules`"):
        runs.assemble_dataset(ds, {"tables": "plain", "rule_shuffle_seed": 0}, world["tmp"] / "x", world["drive"])
    for bad in (True, 0.5, -1, "0"):
        grid = json.loads(json.dumps(world["exp"]["grid"]))
        grid["arm"]["rules"]["view"]["rule_shuffle_seed"] = bad
        with pytest.raises(PipelineError, match="whole number"):
            runs.load_experiment(write_experiment(world, "bad_seed", grid=grid), world["root"])
    grid = json.loads(json.dumps(world["exp"]["grid"]))
    grid["arm"]["rules"]["view"]["rule_shuffle_seed"] = 3
    exp = runs.load_experiment(write_experiment(world, "good_seed", grid=grid), world["root"])
    assert exp["grid"]["arm"]["rules"]["view"]["rule_shuffle_seed"] == 3
    assert runs.config_hash(runs.config_of(exp)) != runs.config_hash(runs.config_of(runs.load_experiment("exp", world["root"])))


def test_a_changed_zip_on_drive_is_refused(world):
    ds = runs.load_dataset("tiny", world["root"])
    ds["exports"]["alpha"]["sha256"] = "0" * 64
    with pytest.raises(PipelineError, match="sha256"):
        runs.assemble_dataset(ds, {"tables": "plain"}, world["tmp"] / "x", world["drive"])


def test_smoke_keeps_one_repository_and_few_issues(world):
    ds = runs.load_dataset("tiny", world["root"])
    info = runs.assemble_dataset(ds, {"tables": "plain"}, world["tmp"] / "smoke", world["drive"], smoke=True)
    assert info["repos"] == ["twine"]
    frame = runs.candidate_frame(world["tmp"] / "smoke", "twine", "familiar")
    assert set(frame.split) == {"val", "test"} and frame.issue_id.nunique() == 2


# ---------------------------------------------------------------------------------------------------
# run folders and the stub model
# ---------------------------------------------------------------------------------------------------

def do_run(world, exp, run, ds):
    record = runs.start_run(world["drive"], exp, run, GIT, ds, "plain")
    data = runs.assemble_dataset(ds, run["view"], world["tmp"] / "data", world["drive"])
    frames = [runs.candidate_frame(data["dir"], r, t) for r, t in data["tiers"].items()]
    per = pd.concat(frames, ignore_index=True)
    per["score"] = runs.stub_scores(run["seed"], per)
    return runs.save_run(world["drive"], record, per, log="stub\n", train_minutes=0.0, score_minutes=0.0)


def test_runs_are_saved_once_and_the_todo_list_shrinks(world):
    exp, ds = runs.load_experiment("exp", world["root"]), runs.load_dataset("tiny", world["root"])
    state = runs.todo(exp, GIT, world["drive"])
    assert state["line"] == "experiment exp @ ab12cd3: 4 runs, 0 done → exp__plain__s0__ab12cd3"
    record = do_run(world, exp, state["next"], ds)
    folder = runs.run_dir(world["drive"], record["run_id"])
    assert sorted(p.name for p in folder.iterdir()) == ["log.txt", "per_candidate.parquet", "run.json"]
    saved = json.loads((folder / "run.json").read_text())
    assert saved["status"] == "done" and saved["stub"] and saved["branch"] == "some-branch" and saved["commit"] == GIT["commit"]
    assert saved["fingerprint"] == ds["fingerprint"] and saved["rule_build"] == ds["rules"]
    assert "@" not in json.dumps(saved), "no email address in run.json"
    per = pd.read_parquet(folder / "per_candidate.parquet")
    assert list(per.columns) == runs.PER_CANDIDATE_COLUMNS and set(per.split) == {"val", "test"}

    state = runs.todo(exp, GIT, world["drive"])
    assert (state["done"], state["next"]["run_id"]) == (1, "exp__plain__s1__ab12cd3")
    with pytest.raises(PipelineError, match="already done"):
        runs.start_run(world["drive"], exp, {**state["runs"][0]}, GIT, ds, "plain")
    with pytest.raises(PipelineError, match="frozen"):
        runs.write_log(world["drive"], record["run_id"], "changed afterwards")
    for run in [r for r in state["runs"] if r["status"] != "done"]:
        do_run(world, exp, run, ds)
    assert runs.todo(exp, GIT, world["drive"])["line"] == "experiment exp @ ab12cd3: 4 runs, 4 done: nothing to do"
    assert len(runs.list_runs(world["drive"], "exp")) == 4

    other = {**GIT, "commit7": "9999999", "commit": "9999999" + "0" * 33}
    state = runs.todo(exp, other, world["drive"])   # another commit: its own to-do list, and it sees the earlier runs
    assert state["done"] == 0 and len(state["elsewhere"]) == 4
    runs.drive_write(world["drive"] / "runs" / "exp__plain__s0__2e2c90b" / "run.json", json.dumps({"status": "running"}))
    state = runs.todo(exp, other, world["drive"])   # a run of this experiment in the old folder is named, not resumed
    assert state["elsewhere"][-1] == "exp__plain__s0__2e2c90b (in the old runs/ folder, read only)" and len(state["elsewhere"]) == 5
    assert state["next"]["run_id"] == "exp__plain__s0__9999999" and state["next"]["status"] == "not started"


def test_a_run_left_running_is_picked_up_again(world):
    exp, ds = runs.load_experiment("exp", world["root"]), runs.load_dataset("tiny", world["root"])
    first = runs.todo(exp, GIT, world["drive"])["next"]
    started = runs.start_run(world["drive"], exp, first, GIT, ds, "plain")
    state = runs.todo(exp, GIT, world["drive"])
    assert state["next"]["run_id"] == first["run_id"] and state["next"]["status"] == "running"
    again = runs.start_run(world["drive"], exp, state["next"], GIT, ds, "plain")
    assert again["start"] == started["start"] and again["resumed"] == 1


def test_stub_scores_depend_only_on_seed_repo_issue_and_function():
    frame = pd.DataFrame({"repo": ["a", "a", "b"], "issue_id": [1, 1, 1], "function_id": [5, 6, 5]})
    s0, s0_again, s1 = runs.stub_scores(0, frame), runs.stub_scores(0, frame.iloc[::-1]), runs.stub_scores(1, frame)
    assert list(s0) == list(s0_again[::-1]) and list(s0) != list(s1)
    assert len(set(s0)) == 3 and all(0 <= x < 1 for x in s0)


def test_save_run_checks_the_per_candidate_table(world):
    exp, ds = runs.load_experiment("exp", world["root"]), runs.load_dataset("tiny", world["root"])
    record = runs.start_run(world["drive"], exp, runs.todo(exp, GIT, world["drive"])["next"], GIT, ds, "plain")
    with pytest.raises(PipelineError, match="missing columns"):
        runs.save_run(world["drive"], record, pd.DataFrame({"repo": ["a"]}))


def _run_with_training_files(tmp_path, on_drive):
    folder = tmp_path / "drive" / "runs_rounds" / "exp__plain__s0__ab12cd3"
    out_root = (folder if on_drive else tmp_path / "colab" / "rt_ckpts" / folder.name) / "checkpoints"
    ckpts = out_root / "no-wandb-entity" / "rt-j-run"   # RT's trainer writes a few folders down, under its own run name
    ckpts.mkdir(parents=True)
    for name in ("resume.pt", "steps=20.safetensors"):
        (ckpts / name).write_bytes(b"x" * 1000)
    (ckpts / runs.KEPT_CHECKPOINT).write_bytes(b"best")
    runs.drive_write(folder / "run.json", json.dumps({"status": "running"}))
    runs.drive_write(folder / "per_candidate.parquet", b"scores")
    return folder, out_root, ckpts


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_by_default_training_files_stay_off_drive_and_go_when_the_run_is_done(tmp_path):
    folder, out_root, ckpts = _run_with_training_files(tmp_path, on_drive=False)
    drive = tmp_path / "drive"
    assert "left as they are" in runs.clear_checkpoints(drive, folder.name, out_root), "an unfinished run may still resume"
    assert (ckpts / "resume.pt").exists()
    runs.drive_write(folder / "run.json", json.dumps({"status": "done"}), replace_in_unfinished_run=True)
    assert "never went to Drive" in runs.clear_checkpoints(drive, folder.name, out_root)
    assert not out_root.exists()
    assert _files(folder) == ["per_candidate.parquet", "run.json"]


def test_keep_checkpoint_copies_the_selected_one_into_the_run_folder(tmp_path):
    folder, out_root, ckpts = _run_with_training_files(tmp_path, on_drive=False)
    drive = tmp_path / "drive"
    line = runs.keep_checkpoint(drive, folder.name, ckpts / runs.KEPT_CHECKPOINT)
    assert line.startswith("checkpoint kept on Drive: best_clf.safetensors")
    runs.keep_checkpoint(drive, folder.name, ckpts / runs.KEPT_CHECKPOINT)   # a second attempt of the same run does not fail
    runs.drive_write(folder / "run.json", json.dumps({"status": "done"}), replace_in_unfinished_run=True)
    runs.clear_checkpoints(drive, folder.name, out_root, keep=True)
    assert _files(folder) == ["checkpoints/best_clf.safetensors", "per_candidate.parquet", "run.json"]
    assert (folder / "checkpoints" / runs.KEPT_CHECKPOINT).read_bytes() == b"best"


@pytest.mark.parametrize("keep, left", [
    (True, ["checkpoints/no-wandb-entity/rt-j-run/best_clf.safetensors", "per_candidate.parquet", "run.json"]),
    (False, ["per_candidate.parquet", "run.json"]),
])
def test_resume_on_drive_deletes_the_training_files_once_the_run_is_done(tmp_path, keep, left):
    folder, out_root, ckpts = _run_with_training_files(tmp_path, on_drive=True)
    drive = tmp_path / "drive"
    assert "left as they are" in runs.clear_checkpoints(drive, folder.name, out_root, keep=keep)
    assert (ckpts / "resume.pt").exists(), "an unfinished run needs its resume files"
    runs.drive_write(folder / "run.json", json.dumps({"status": "done"}), replace_in_unfinished_run=True)
    line = runs.clear_checkpoints(drive, folder.name, out_root, keep=keep)
    assert "trash" in line and ("kept best_clf.safetensors" in line) == keep
    assert _files(folder) == left
    assert (folder / "checkpoints").exists() == keep, "no empty folder is left behind"


def test_resume_on_drive_keeps_everything_when_the_selected_checkpoint_is_missing(tmp_path):
    folder, out_root, ckpts = _run_with_training_files(tmp_path, on_drive=True)
    (ckpts / runs.KEPT_CHECKPOINT).unlink()
    runs.drive_write(folder / "run.json", json.dumps({"status": "done"}), replace_in_unfinished_run=True)
    assert "left as they are" in runs.clear_checkpoints(tmp_path / "drive", folder.name, out_root, keep=True)
    assert (ckpts / "resume.pt").exists()


def test_checkpoint_switches_default_to_off_and_must_be_true_or_false(world):
    exp = runs.load_experiment("exp", world["root"])
    assert exp["keep_checkpoint"] is False and exp["resume_on_drive"] is False
    assert not {"keep_checkpoint", "resume_on_drive"} & set(runs.config_of(exp)), "they change no score"
    on = runs.load_experiment(write_experiment(world, "on", keep_checkpoint=True, resume_on_drive=True), world["root"])
    assert on["keep_checkpoint"] is True and on["resume_on_drive"] is True
    assert runs.config_hash(runs.config_of(on)) == runs.config_hash(runs.config_of(exp))
    with pytest.raises(PipelineError, match="`keep_checkpoint` must be true or false"):
        runs.load_experiment(write_experiment(world, "bad", keep_checkpoint="yes"), world["root"])


def test_a_saved_run_holds_its_validation_scores(world):
    from rule_aware_rt import evaluation

    exp, ds = runs.load_experiment("exp", world["root"]), runs.load_dataset("tiny", world["root"])
    record = do_run(world, exp, runs.todo(exp, GIT, world["drive"])["next"], ds)
    saved = json.loads((runs.run_dir(world["drive"], record["run_id"]) / "run.json").read_text())
    s = saved["scores"]
    per = pd.read_parquet(runs.run_dir(world["drive"], record["run_id"]) / "per_candidate.parquet")
    val = per[(per.tier == "familiar") & (per.split == "val")]
    expected = evaluation.micro_macro(evaluation.issue_recalls(val))        # the evaluator's own Recall@K
    assert s["split"] == "val" and s["n_issues"] == 2 and s["n_repos"] == 2
    for key in ("r1_micro", "r5_micro", "r10_micro", "r1_macro", "r5_macro", "r10_macro"):
        assert s[key] == pytest.approx(expected[key])
    assert s["auroc"] == pytest.approx(evaluation.auroc(val.score.values, val.label.values))
    assert s["shortlist_coverage"] == pytest.approx(0.5)   # one of each issue's two changed functions is shortlisted
    assert not any("test" in key for key in s), "test numbers are never in run.json"


def test_sheet_fields_are_copied_into_run_json_and_change_no_config(world):
    exp_plain = runs.load_experiment("exp", world["root"])
    assert exp_plain["sheet"]["plain"] == {"sheet_id": None, "round": None, "baseline": None}, "old files still load"
    grid = json.loads(json.dumps(world["exp"]["grid"]))
    grid["arm"]["plain"].update(sheet_id="R0", round="R0")
    grid["arm"]["rules"].update(sheet_id="E28", round="R2", baseline="R0")
    exp = runs.load_experiment(write_experiment(world, "sheet", grid=grid), world["root"])
    assert exp["sheet"]["rules"] == {"sheet_id": "E28", "round": "R2", "baseline": "R0"}
    assert runs.config_hash(runs.config_of(exp)) == runs.config_hash(runs.config_of(exp_plain))
    ds = runs.load_dataset("tiny", world["root"])
    state = runs.todo(exp, GIT, world["drive"])
    rules_run = next(r for r in state["runs"] if r["arm"] == "rules")
    record = runs.start_run(world["drive"], exp, rules_run, GIT, ds, "rules>=0.2")
    saved = json.loads((runs.run_dir(world["drive"], record["run_id"]) / "run.json").read_text())
    assert (saved["sheet_id"], saved["round"], saved["baseline"]) == ("E28", "R2", "R0")
    whole = runs.load_experiment(write_experiment(world, "whole", round="R5"), world["root"])   # once for the whole file
    assert whole["sheet"]["plain"]["round"] == "R5" and whole["sheet"]["rules"]["round"] == "R5"
    grid["arm"]["plain"]["sheet"] = "R0"   # a misspelt key is still refused
    with pytest.raises(PipelineError, match="arm plain"):
        runs.load_experiment(write_experiment(world, "typo", grid=grid), world["root"])


def test_dev6_rules_names_its_sheet_rows_and_shard_0_of_2_is_plain_only():
    root = Path(__file__).resolve().parents[1]
    exp = runs.load_experiment("dev6_rules", root)
    assert exp["sheet"] == {"plain": {"sheet_id": "R0", "round": "R0", "baseline": None},
                            "rules": {"sheet_id": "E28", "round": "R2", "baseline": "R0"}}
    assert exp["model"]["ctx"] == 1024 and exp["model"]["steps"] == 960 and exp["baseline_arm"] == "plain"
    assert exp["grid"]["arm"]["rules"]["view"] == {"tables": "rules", "rule_min_conf": 0.05}
    first = [r for k, r in enumerate(runs.expand_grid(exp)) if k % 2 == runs.parse_shard("0/2")[0]]
    assert [(r["arm"], r["seed"]) for r in first] == [("plain", 0)]


def test_e09_rule_controls_copies_dev6_rules_and_runs_shuffled_then_sparse():
    root = Path(__file__).resolve().parents[1]
    e09, dev6 = runs.load_experiment("e09_rule_controls", root), runs.load_experiment("dev6_rules", root)
    for key in ("dataset", "smoke", "model"):
        assert e09[key] == dev6[key], key
    assert e09.get("baseline_arm") is None, "no arm here is the baseline: both compare with dev6_rules' plain run"
    assert e09["resume_on_drive"] is True and e09["grid"]["seed"] == [0]
    assert [(r["arm"], r["seed"], r["view"]) for r in runs.expand_grid(e09)] == [
        ("shuffled", 0, {"tables": "rules", "rule_min_conf": 0.05, "rule_shuffle_seed": 0}),
        ("sparse", 0, {"tables": "rules", "rule_min_conf": 0.11})]
    base = "dev6_rules__plain__s0__e2bc658"
    assert e09["sheet"] == {a: {"sheet_id": "E09", "round": "R2", "baseline": base} for a in ("shuffled", "sparse")}


def test_the_old_folder_cannot_be_chosen_for_new_runs(monkeypatch):
    monkeypatch.setenv(runs.RUNS_FOLDER_ENV, "runs")
    with pytest.raises(PipelineError, match="old, read-only history"):
        runs.runs_folder()


def test_a_failing_summary_still_saves_the_run_as_done(world, monkeypatch, capsys):
    from rule_aware_rt import evaluation

    def broken(*args, **kwargs):
        raise ValueError("summary broke")

    monkeypatch.setattr(evaluation, "run_scores", broken)
    exp, ds = runs.load_experiment("exp", world["root"]), runs.load_dataset("tiny", world["root"])
    record = do_run(world, exp, runs.todo(exp, GIT, world["drive"])["next"], ds)
    folder = runs.run_dir(world["drive"], record["run_id"])
    saved = json.loads((folder / "run.json").read_text())
    assert saved["status"] == "done" and saved["scores"] is None and (folder / "per_candidate.parquet").exists()
    assert "WARNING: exp__plain__s0__ab12cd3: the validation summary for run.json failed (ValueError: summary broke)" \
        in capsys.readouterr().out
    assert runs.todo(exp, GIT, world["drive"])["done"] == 1, "the trained run is not trained again"


@pytest.mark.parametrize("text, why", [
    ('{"run_id": "exp__plain__s0__ab1', "is corrupt or half-written"),
    (json.dumps({"experiment": "exp", "arm": "plain", "seed": 0, "status": "running", "start": "x"}), "has no run_id"),
    (json.dumps({"run_id": "exp__plain__s0__ab12cd3", "experiment": "exp", "arm": "plain", "seed": 0,
                 "status": "running", "start": None}), "has no start"),
])
@pytest.mark.parametrize("folder", ["runs_rounds", "runs"])
def test_an_unreadable_run_json_is_named_skipped_and_retrained(world, capsys, text, why, folder):
    from rule_aware_rt import evaluation

    bad = world["drive"] / folder / "exp__plain__s0__ab12cd3"
    bad.mkdir(parents=True)
    (bad / "run.json").write_text(text)
    assert runs.list_runs(world["drive"]) == []
    assert f"WARNING: skipped run folder {folder}/exp__plain__s0__ab12cd3: run.json {why}" in capsys.readouterr().out
    exp, ds = runs.load_experiment("exp", world["root"]), runs.load_dataset("tiny", world["root"])
    assert evaluation.report("exp", world["drive"], world["root"])["banner"] == "NO FINISHED RUNS"   # no crash
    state = runs.todo(exp, GIT, world["drive"])
    if folder == "runs_rounds":
        assert state["next"]["status"] == "unreadable"
        assert f"WARNING: exp__plain__s0__ab12cd3: run.json {why}" in state["line"] and "trained again from step 0" in state["line"]
        assert do_run(world, exp, state["next"], ds)["status"] == "done"
    else:
        assert state["next"]["status"] == "not started" and "WARNING" not in state["line"]


def test_old_folder_runs_are_history_in_progress_and_mixing_is_said(world):
    from rule_aware_rt import evaluation

    exp, ds = runs.load_experiment("exp", world["root"]), runs.load_dataset("tiny", world["root"])
    old = world["drive"] / "runs" / "exp__plain__s1__2e2c90b"
    runs.drive_write(old / "run.json", json.dumps({"run_id": old.name, "experiment": "exp", "arm": "plain", "seed": 1,
                                                    "status": "running", "start": "2026-12-10T02:56:58+00:00",
                                                    "branch": "main", "commit": "2e2c90b" + "0" * 33}))
    prog = evaluation.progress("exp", world["drive"], world["root"]).set_index(["arm", "seed"])
    assert prog.loc[("plain", 1)].status == "old runs/: running" and prog.loc[("plain", 1)].folder == "runs"
    assert evaluation.progress_line(prog.reset_index()).endswith(
        "0 running, 0 failed, 3 not started, 1 unfinished in the old runs/ folder (history, not running)")

    # an old-folder plain run (another commit) set against a new rules run: the report says so
    state = runs.todo(exp, GIT, world["drive"])
    plain = do_run(world, exp, state["runs"][0], ds)
    moved = world["drive"] / "runs" / "exp__plain__s0__2e2c90b"
    runs.run_dir(world["drive"], plain["run_id"]).rename(moved)
    record = json.loads((moved / "run.json").read_text())
    (moved / "run.json").write_text(json.dumps({**record, "run_id": moved.name, "commit": "2e2c90b" + "0" * 33}))
    do_run(world, exp, state["runs"][2], ds)
    text = evaluation.report("exp", world["drive"], world["root"])["text"]
    assert "NOTE: 1 run(s) read from the old folder runs/" in text
    assert ("WARNING: these numbers set runs from the old runs/ folder (exp__plain__s0__2e2c90b) against runs from "
            "runs_rounds/ (exp__rules__s0__ab12cd3), made by different code (different commits).") in text


def test_low_drive_space_is_said_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(runs.shutil, "disk_usage", lambda path: type("u", (), {"free": 40e9})())
    assert runs.drive_space_line(tmp_path) == "Drive free space: 40.0 GB"
    monkeypatch.setattr(runs.shutil, "disk_usage", lambda path: type("u", (), {"free": 0.4e9})())
    line = runs.drive_space_line(tmp_path)
    assert line.startswith("Drive free space: 0.4 GB. WARNING") and "without an error" in line


# ---------------------------------------------------------------------------------------------------
# E01-E03: the optional per-arm `train:` block (issue-level training)
# ---------------------------------------------------------------------------------------------------

# Config hash and view labels of every experiment file at aa81db4 (before the `train:` block existed). A file
# without the block must keep both, or its finished runs would stop matching their experiment.
PINNED_BEFORE_TRAIN_BLOCK = {
    "chain_rules": ("1ae6a8f4543aecd2", {"chain_only": "rules>=0.1[chain]", "chain_shuffled": "rules>=0.1[chain]+shuffle0"}),
    "chain_seeds": ("69e17415c836ce5a", {"chain_only": "rules>=0.1[chain]", "chain_shuffled": "rules>=0.1[chain]+shuffle0"}),
    "dev4_rules": ("48b5b84ca6998842", {"plain": "plain", "rules": "rules>=0.1"}),
    "dev6_rules": ("bb880a3e51234795", {"plain": "plain", "rules": "rules>=0.05"}),
    "e09_rule_controls": ("1882be444955c023", {"shuffled": "rules>=0.05+shuffle0", "sparse": "rules>=0.11"}),
    "rule_variants": ("e584994d04d90ab0", {"sparse_shuffled": "rules>=0.11+shuffle0", "top2": "rules>=0.3",
                                           "top5": "rules>=0.1"}),
    "rules_seeds": ("e4c28e70d1a17add", {"rules": "rules>=0.05", "shuffled": "rules>=0.05+shuffle0"}),
    "smoke": ("367d90036b02a649", {"plain": "plain", "rules": "rules>=0.1"}),
    "sparse_seeds": ("802e45d92932da0f", {"sparse": "rules>=0.11"}),
    "stub_smoke": ("64974e2a6b90d62e", {"plain": "plain", "rules": "rules>=0.1"}),
    "two_link_rules": ("a0003b8c8970f7c2", {"allshapes": "rules>=0.1", "twolink": "rules>=0.1[chain+parallel]",
                                            "twolink_hi": "rules>=0.2[chain+parallel]",
                                            "twolink_shuffled": "rules>=0.1[chain+parallel]+shuffle0"}),
}


@pytest.mark.parametrize("name", sorted(PINNED_BEFORE_TRAIN_BLOCK))
def test_older_experiment_files_keep_config_hash_view_labels_and_trainer(name):
    root = Path(__file__).resolve().parents[1]
    exp = runs.load_experiment(name, root)
    want_hash, want_labels = PINNED_BEFORE_TRAIN_BLOCK[name]
    assert runs.config_hash(runs.config_of(exp)) == want_hash
    assert {a: runs.view_label(c["view"]) for a, c in exp["grid"]["arm"].items()} == want_labels
    assert all("train" not in r for r in runs.expand_grid(exp)), "no block: RT's own trainer, as before"


def issue_arms():
    return {"bce": {"view": {"tables": "plain"}, "train": {"loop": "issue", "task_loss": "bce"}},
            "both": {"view": {"tables": "plain"},
                     "train": {"loop": "issue", "task_loss": "bce+listwise", "count_weight": 0.1}},
            "rt": {"view": {"tables": "plain"}}}


def test_train_block_is_carried_to_each_run_and_its_record(world):
    name = write_experiment(world, "issue", model={"init": "rt-j", "steps": 10}, grid={"arm": issue_arms(), "seed": [0, 1]},
                            baseline_arm="bce")
    exp = runs.load_experiment(name, world["root"])
    grid = runs.expand_grid(exp)
    assert [(r["arm"], r["seed"]) for r in grid] == [("bce", 0), ("bce", 1), ("both", 0), ("both", 1), ("rt", 0), ("rt", 1)]
    assert grid[0]["train"] == {"loop": "issue", "task_loss": "bce"} and "train" not in grid[4]
    cfg = runs.loss_config(grid[2]["train"])
    assert cfg.task_loss == "bce+listwise" and cfg.count_weight == 0.1 and not cfg.uses_rules
    assert runs.loss_config(grid[0]["train"]).count_weight == 0.0
    git = {"branch": "b", "commit": "abc1234def", "commit7": "abc1234", "dirty": False}
    state = runs.todo(exp, git, world["drive"], shard="2/6")
    assert state["next"]["arm"] == "both" and state["next"]["train"]["count_weight"] == 0.1
    ds = runs.load_dataset("tiny", world["root"])
    record = runs.start_run(world["drive"], exp, state["next"], git, ds, "plain")
    assert record["train"] == grid[2]["train"]
    plain = runs.start_run(world["drive"], exp, runs.todo(exp, git, world["drive"], shard="4/6")["next"], git, ds, "plain")
    assert "train" not in plain, "an arm without the block writes the same run.json as before"
    # a new train block is a new config
    other = write_experiment(world, "issue2", model={"init": "rt-j", "steps": 10},
                             grid={"arm": {**issue_arms(), "bce": {"view": {"tables": "plain"},
                                                                   "train": {"loop": "issue", "task_loss": "bce+listwise"}}},
                                   "seed": [0, 1]}, baseline_arm="bce")
    assert runs.config_hash(runs.config_of(runs.load_experiment(other, world["root"]))) != runs.config_hash(runs.config_of(exp))


@pytest.mark.parametrize("block, match", [
    ({"loop": "rt"}, "loop"), ({"task_loss": "bce"}, "loop"), ({"loop": "issue", "task_loss": "focal"}, "task_loss"),
    ({"loop": "issue", "task_loss": "listwise", "count_weight": 0.1}, "bce"), ({"loop": "issue", "count_weight": -1}, ">= 0"),
    ({"loop": "issue", "count_weight": "0.1"}, "not a number"), ({"loop": "issue", "rule_weight": 0.1}, "unknown keys"),
    ("issue", "mapping")])
def test_bad_train_blocks_are_refused(world, block, match):
    arms = {"a": {"view": {"tables": "plain"}, "train": block}}
    name = write_experiment(world, "bad", model={"init": "rt-j", "steps": 10}, grid={"arm": arms, "seed": [0]}, baseline_arm="a")
    with pytest.raises(PipelineError, match=match):
        runs.load_experiment(name, world["root"])


def test_the_stub_model_takes_no_train_block(world):
    arms = {"a": {"view": {"tables": "plain"}, "train": {"loop": "issue"}}}
    with pytest.raises(PipelineError, match="stub"):
        runs.load_experiment(write_experiment(world, "stubt", grid={"arm": arms, "seed": [0]}, baseline_arm="a"), world["root"])


def test_e01_e03_files_shard_one_run_per_machine():
    root = Path(__file__).resolve().parents[1]
    exp = runs.load_experiment("e01_e03_issue_loss", root)
    assert exp["dataset"] == "dev6" and exp["model"]["steps"] == 960 and exp["model"]["ctx"] == 1024
    assert exp["grid"]["seed"] == [0, 1]
    git = {"branch": "b", "commit": "abc1234def", "commit7": "abc1234", "dirty": False}
    seen = []
    for k in range(8):
        shard = runs.todo(exp, git, Path("/nonexistent-drive"), shard=f"{k}/8")["runs"]
        assert len(shard) == 1 and shard[0]["train"]["loop"] == "issue"
        seen.append((shard[0]["arm"], shard[0]["seed"]))
    assert len(set(seen)) == 8
    assert {exp["sheet"][a]["sheet_id"] for a in exp["grid"]["arm"]} == {"E01", "E02", "E03"}
    smoke = runs.load_experiment("e01_e03_smoke", root)
    assert smoke["smoke"] and {runs.loss_config(r["train"]).task_loss for r in runs.expand_grid(smoke)} == {"bce", "bce+listwise"}
    probe = runs.load_experiment("e01_probe", root)
    assert probe["model"]["steps"] == 40 and probe["dataset"] == "dev6" and not probe["smoke"]
