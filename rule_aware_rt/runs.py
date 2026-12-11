"""Bookkeeping for the experiment pipeline: where things live, what they are called, and how they are written.

Read `notes/pipeline.md` first; this file is the code behind it. Nothing here trains or scores a model.

    WHERE          drive_root, export_zip, rule_zip, run_dir          paths on the shared Drive folder
                   runs_folder, runs_root                             new runs go to runs_rounds/; runs/ is old history
    NAMES          git_info, build_id, run_id                         ids carry the commit that made them
    FINGERPRINT    export_fingerprint, dataset_fingerprint            "same evaluation issues and shortlist?"
    WRITING        drive_write                                        the ONLY function that writes to Drive
    EXPERIMENTS    load_experiment, expand_grid, todo                 the experiment file and its list of runs
    DATASETS       load_dataset, check_dataset, assemble_dataset      exports + rule build + view -> folder for RT
    RUNS           start_run, save_run, list_runs, candidate_frame    the run folder: run.json, per_candidate.parquet
                   old_folder_line                                    names runs read from the old runs/ folder
                   keep_checkpoint, clear_checkpoints                 training files are deleted once a run is done
                   drive_space_line                                   free-space warning when training on Drive
    STUB MODEL     stub_scores                                        scores from a hash: tests the pipeline, no GPU

This module is imported from the clone (laptop: the checkout; Colab: /content/repo). It is deliberately NOT
part of the copy that `scripts/sync_colab_package.py` embeds into notebooks 02 and 04, and
`rule_aware_rt/__init__.py` does not import it. Recall@K lives in `rule_aware_rt/metrics.py` only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

DRIVE_ENV = "CS224W_DRIVE"
COLAB_DRIVE = "/content/drive/MyDrive/CS224W"
# Where runs go. Every new run (training and baselines) is written to RUNS_FOLDER. The old folder `runs/` holds the
# runs made before the rounds plan; it is never written again, only read (for comparisons), and every report that
# uses a run from it says so. `$CS224W_RUNS_FOLDER` names another folder (a test, or a scratch run on a laptop).
RUNS_FOLDER = "runs_rounds"
OLD_RUNS_FOLDER = "runs"
RUNS_FOLDER_ENV = "CS224W_RUNS_FOLDER"
LEDGER_FILE = "results.csv"   # runs_rounds/results.csv: rebuilt from every run.json there (rule_aware_rt/ledger.py)
SPLITS = ("train", "val", "test")
EVAL_SPLITS = ("val", "test")
PER_CANDIDATE_COLUMNS = ["repo", "tier", "split", "issue_id", "function_id", "score", "label", "n_gold", "tiebreak"]
RULE_TABLES = {
    "rules": {"pkey": "rule_id", "time_col": None, "fkeys": {}},
    "rule_links": {"pkey": None, "time_col": "time",
                   "fkeys": {"issue_id": "issues", "function_id": "functions", "other_function_id": "functions",
                             "rule_id": "rules"}},
}
# `smoke: true` in an experiment file means exactly this (section "File formats" of notes/pipeline.md).
SMOKE = {"repos": ["twine"], "issues": {"train": 12, "val": 4, "test": 4}, "ctx": 256, "steps": 20}
# Switches that exist in the file format but are not switched on yet. Each needs its own short Colab test first.
NOT_AVAILABLE = "not available yet (it is switched on only after its own Colab test; see notes/pipeline.md)"


class PipelineError(RuntimeError):
    """A refusal with a message written for the person at the keyboard."""


# =====================================================================================================
# WHERE: the shared Drive folder
# =====================================================================================================

def drive_root(must_exist: bool = True) -> Path:
    """The team's Drive folder: `$CS224W_DRIVE` on a laptop, the mounted folder in Colab. Nothing else is hard-coded."""
    value = os.environ.get(DRIVE_ENV)
    if not value:
        if Path(COLAB_DRIVE).exists():
            return Path(COLAB_DRIVE)
        raise PipelineError(
            f"${DRIVE_ENV} is not set. Point it at the team's CS224W Drive folder, for example\n"
            f'    export {DRIVE_ENV}="$HOME/Library/CloudStorage/GoogleDrive-<you>/My Drive/CS224W"\n'
            "(in Colab the notebook mounts Drive for you). See notes/pipeline.md, 'One-time setup'.")
    root = Path(value).expanduser()
    if must_exist and not root.is_dir():
        raise PipelineError(f"${DRIVE_ENV} points at {root}, which is not a folder.")
    return root


def export_zip(drive: Path, repo: str, export_id: str) -> Path:
    return Path(drive) / "builds" / "repos" / repo / f"{export_id}.zip"


def rule_zip(drive: Path, rule_id: str) -> Path:
    return Path(drive) / "builds" / "rules" / f"{rule_id}.zip"


def runs_folder() -> str:
    """The name of the folder new runs go to: `$CS224W_RUNS_FOLDER` if set, else `runs_rounds`."""
    name = os.environ.get(RUNS_FOLDER_ENV) or RUNS_FOLDER
    if "/" in name or name in (".", ".."):
        raise PipelineError(f"${RUNS_FOLDER_ENV} = {name!r}: give a folder name inside the Drive folder, not a path")
    if name == OLD_RUNS_FOLDER:
        raise PipelineError(f"${RUNS_FOLDER_ENV} = {name!r}: {OLD_RUNS_FOLDER}/ is the old, read-only history; new runs "
                            f"may not be written there. Unset ${RUNS_FOLDER_ENV} (new runs go to {RUNS_FOLDER}/) or "
                            "name a scratch folder")
    return name


def drive_folders() -> tuple[str, ...]:
    """The folders the shared Drive folder holds (the old runs/ is not one of them: nothing new goes there)."""
    return ("builds/repos", "builds/rules", runs_folder(), "cache")


def runs_root(drive: Path) -> Path:
    """`<Drive>/runs_rounds/`: where every new run folder is written."""
    return Path(drive) / runs_folder()


def run_dir(drive: Path, run: str) -> Path:
    """The folder a run is WRITTEN to (always under runs_root). To read runs that may be old, use list_runs."""
    return runs_root(drive) / run


def repo_of_export(export_id: str) -> str:
    """`twine_2026-11-11_ab12cd3` -> `twine` (repository names may contain `_`, dates and commits do not)."""
    return export_id.rsplit("_", 2)[0]


# =====================================================================================================
# NAMES: ids carry the commit
# =====================================================================================================

def _git(root: Path, *args: str) -> str:
    res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else ""


def git_info(root: Path) -> dict:
    """Commit, branch and whether the checkout has uncommitted changes.

    `notebooks/runs/` is left out of the dirty check: those files are the saved output of a build, so building
    changes them by design. `GIT_COMMIT` / `GIT_BRANCH` override what git says, for a copy that is not a checkout.
    """
    root = Path(root)
    commit = os.environ.get("GIT_COMMIT") or _git(root, "rev-parse", "HEAD") or "unknown"
    branch = os.environ.get("GIT_BRANCH") or _git(root, "rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=no", "--", ".", ":!notebooks/runs"))
    return {"commit": commit, "commit7": commit[:7], "branch": branch, "dirty": dirty}


def is_on_main(root: Path, commit: str) -> bool:
    """True if `commit` is part of main, as far as this checkout knows (`origin/main`, else local `main`)."""
    for ref in ("origin/main", "main"):
        if _git(root, "rev-parse", "--verify", "--quiet", ref):
            res = subprocess.run(["git", "merge-base", "--is-ancestor", commit, ref], cwd=root, capture_output=True)
            return res.returncode == 0
    return False


def commit_tag(git: dict) -> str:
    return git["commit7"] + ("-dirty" if git["dirty"] else "")


def build_id(name: str, git: dict, day: str | None = None) -> str:
    """`<repo or pool>_<date>_<commit7>`: a build made by other code gets another name, so nothing is overwritten."""
    return f"{name}_{day or date.today().isoformat()}_{commit_tag(git)}"


def run_id(experiment: str, arm: str, seed: int, git: dict) -> str:
    """`<experiment>__<arm>__s<seed>__<commit7>`: two branches running an experiment of the same name cannot collide."""
    for part in (experiment, arm):
        if "__" in part or "/" in part:
            raise PipelineError(f"{part!r}: experiment and arm names must not contain '__' or '/'")
    return f"{experiment}__{arm}__s{seed}__{commit_tag(git)}"


# =====================================================================================================
# FINGERPRINT: do two exports have the same evaluation issues and shortlist?
# =====================================================================================================

FINGERPRINT_FILES = ("tasks/candidate-changed/val.parquet", "tasks/candidate-changed/test.parquet",
                     "eval_issue_gold.parquet")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export_fingerprint(export_dir: Path) -> str:
    """sha256 over the rows of an export's validation and test candidates and its per-issue gold counts.

    It changes when the shortlist or the split changes, and only then: rule tables are not part of it. Runs with
    different fingerprints were scored on different candidates and are never compared. The hash is over the rows
    (as CSV text), not the parquet bytes, so it does not depend on the pyarrow version that wrote the files.
    """
    import pandas as pd

    h = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        df = pd.read_parquet(Path(export_dir) / name)
        h.update(name.encode())
        h.update(df.to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%S.%f").encode())
    return h.hexdigest()


def dataset_fingerprint(fingerprints: dict[str, str]) -> str:
    """One sha256 for a dataset: over its repositories' fingerprints, in name order."""
    text = "\n".join(f"{repo}:{fp}" for repo, fp in sorted(fingerprints.items()))
    return hashlib.sha256(text.encode()).hexdigest()


# =====================================================================================================
# WRITING: the one function that writes to the shared Drive
# =====================================================================================================

def _run_is_done(folder: Path) -> bool:
    try:
        return json.loads((folder / "run.json").read_text())["status"] == "done"
    except (OSError, ValueError, KeyError):
        return False


def drive_write(dest: Path, data: bytes | str | None = None, *, src: Path | None = None,
                replace_in_unfinished_run: bool = False, rebuilt: bool = False) -> Path:
    """Write one file to the shared Drive. Every script and notebook writes to Drive through this function.

    The file is written under a temporary name and then renamed, so nobody ever reads half a file. If `dest`
    already exists the write is REFUSED: builds and runs get new names instead of being overwritten.

    The one exception, `replace_in_unfinished_run=True`: a file inside `runs_rounds/<run_id>/` may be replaced while
    that run's `run.json` does not say `done` (its status and log are updated as it goes). Once a run is done,
    its folder is frozen like everything else. Files in the old `runs/` folder are never replaced.

    `rebuilt=True` is for `runs_rounds/results.csv` only: the ledger is rebuilt from the run folders every time, so
    replacing it loses nothing (rule_aware_rt/ledger.py).

    Pass the content as `data` (bytes or text) or the path of a local file as `src`.
    """
    dest = Path(dest)
    if (data is None) == (src is None):
        raise ValueError("pass exactly one of data= or src=")
    if rebuilt and (dest.name != LEDGER_FILE or dest.parent.name != runs_folder()):
        raise PipelineError(f"refusing to replace {dest}: only {runs_folder()}/{LEDGER_FILE} is rebuilt in place")
    if dest.exists() and not rebuilt:
        if not replace_in_unfinished_run:
            raise PipelineError(
                f"refusing to overwrite {dest}\nNothing on the shared Drive is rewritten: a new build or run gets "
                "a new name. If this file is the result of a failed attempt, ask before deleting it by hand.")
        if dest.parent.parent.name != runs_folder():
            raise PipelineError(f"refusing to replace {dest}: only files directly inside {runs_folder()}/<run_id>/ "
                                "may be replaced")
        if _run_is_done(dest.parent):
            raise PipelineError(f"refusing to change {dest}: run {dest.parent.name} is done, and a done run is frozen")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        if src is not None:
            shutil.copyfile(src, tmp)
        elif isinstance(data, str):
            tmp.write_text(data, encoding="utf-8")
        else:
            tmp.write_bytes(data)
        if replace_in_unfinished_run or rebuilt:
            os.replace(tmp, dest)
        else:
            try:
                os.link(tmp, dest)   # fails if dest appeared meanwhile, which a plain rename would not
                tmp.unlink()
            except FileExistsError:
                raise PipelineError(f"refusing to overwrite {dest}: it appeared while this file was being written") from None
            except OSError:          # a file system without hard links (Drive in Colab): check, then rename
                if dest.exists():
                    raise PipelineError(f"refusing to overwrite {dest}: it appeared while this file was being written") from None
                os.rename(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def zip_folder(folder: Path, zip_path: Path, skip: tuple[str, ...] = ()) -> Path:
    """Zip a folder's contents (paths relative to the folder), in name order, with fixed dates: same files, same zip."""
    folder, zip_path = Path(folder), Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            rel = path.relative_to(folder).as_posix()
            if any(rel == s or rel.startswith(s.rstrip("/") + "/") for s in skip) or path.name == ".DS_Store":
                continue
            info = zipfile.ZipInfo(rel, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, path.read_bytes())
    return zip_path


def cache_dir() -> Path:
    """Where zips from Drive are unpacked on this machine (`$CS224W_CACHE`, else a folder in the temp directory)."""
    return Path(os.environ.get("CS224W_CACHE") or Path(tempfile.gettempdir()) / "cs224w_cache")


def fetch_build(zip_path: Path, sha256: str | None = None, into: Path | None = None) -> Path:
    """Unpack a build zip from Drive into the local cache (once) and return the folder. Checks the sha256 if given."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise PipelineError(f"{zip_path} is not on Drive. Was it published? (python scripts/build_data.py --publish)")
    dest = Path(into) if into else cache_dir() / zip_path.stem
    marker = dest / ".unpacked"
    if marker.exists() and (sha256 is None or marker.read_text().strip() == sha256):
        return dest
    actual = sha256_file(zip_path)
    if sha256 and actual != sha256:
        raise PipelineError(f"{zip_path.name}: sha256 is {actual[:12]}..., the dataset file says {sha256[:12]}... "
                            "The file on Drive is not the one the dataset was made from.")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    marker.write_text(actual + "\n")
    return dest


# =====================================================================================================
# EXPERIMENTS: the experiment file and its list of runs
# =====================================================================================================

MODEL_DEFAULTS = {"init": "rt-j", "train": True, "ctx": 1024, "steps": None, "passes": None,
                  "select_by": "val_auroc", "eval_seed": 0}
VIEW_KEYS = {"tables", "rule_min_conf", "rule_shapes", "rule_shuffle_seed", "rule_columns", "emb_column",
             "emb_shuffle_seed", "drop_links", "extra_links", "extra_links_shuffle_seed",
             "anchor_columns", "past_fixes", "column_shuffle_seed"}
EMB_KEYS = {"emb_column", "emb_shuffle_seed"}
# Settings a plain view may carry only together with `rule_columns: true` (they pick the rule links the columns use).
RULE_SETTING_KEYS = {"rule_min_conf", "rule_shapes", "rule_shuffle_seed", "rule_columns"}
# emb_column: true (optional, E16) adds emb_score (cosine of MiniLM embeddings of issue text and function code) and
# emb_rank to `candidates` (rule_aware_rt/emb_column.py, scores from data/emb_scores/). emb_shuffle_seed: <n>
# permutes emb_score within each issue (the control). Works with `tables: plain` or `tables: rules`.
# anchor_columns: true (optional, E11) adds anchor_hops, anchor_same_file, anchor_best_neighbour to `candidates`;
# past_fixes: true (optional, E18) adds past_fixes; column_shuffle_seed: <int> permutes those new columns within each
# issue (the control). All in rule_aware_rt/candidate_columns.py; they need no rule build and work with any `tables`.
CANDIDATE_COLUMN_KEYS = ("anchor_columns", "past_fixes", "column_shuffle_seed")
# rule_columns: true (optional, E32) adds rule-evidence columns to `candidates` (rule_aware_rt/rule_columns.py), from
# the view's rule links after threshold, shapes and shuffle. With `tables: rules` RT gets the rule tables and the
# columns; with `tables: plain` only the columns (the rule settings then pick the links the columns are built from).
# Link changes a view may make to the graph RT reads, on top of `tables` (E14, E15; notes/experiments/). All are
# optional and absent by default, so a view without them is assembled, labelled and hashed exactly as before.
#   drop_links: [previous_version]       the version -> previous version link goes: the `previous_version_id` column
#                                        and its foreign key leave files, classes and functions
#   drop_links: [calls, cochange, ...]   a link table goes from the data and the manifest
#   extra_links: [shared_state]          approximate data-flow links built from the code (rule_aware_rt/dataflow.py)
#   extra_links_shuffle_seed: 0          the control: those links shuffled within each class (or file) version
PREVIOUS_VERSION = "previous_version"
DROPPABLE_TABLES = ("calls", "instantiates", "inherits", "cochange")
EXTRA_LINKS = ("shared_state",)
# Both default to false: training files stay on Colab's disk and only scores, log and run.json go to Drive.
#   keep_checkpoint: true   copy the selected checkpoint (about 160 MB) into the run folder
#   resume_on_drive: true   train inside the run folder on Drive, so a disconnected run resumes (about 2 GB while it trains)
CHECKPOINT_SWITCHES = ("keep_checkpoint", "resume_on_drive")
# Which row of the team's spreadsheet ("Next experiments" tab) a run fills: optional, per experiment or per arm (an
# arm's value wins). Copied into run.json and the ledger; they change nothing about what a run does.
#   sheet_id: the row's ID (R0, E28)   round: R0, R2, ...   baseline: a sheet ID (R0) or a run id to compare against
SHEET_KEYS = ("sheet_id", "round", "baseline")
# How an arm trains (E01-E03). Optional per-arm block `train: {loop: issue, task_loss: bce+listwise, count_weight: 0.1}`.
# Without it an arm trains with RT's own trainer, exactly as before; an arm without the block keeps its config hash
# (the block enters the grid, and so config_of, only when the arm has it).
#   loop: issue          whole issues per step (rule_aware_rt/issue_training.py), the loop per-issue losses need
#   task_loss            bce | bce+listwise (losses.LossConfig.task_loss)
#   count_weight         >= 0; the count loss "a fix changes 1 to 10 shortlisted functions" (0 = off)
TRAIN_KEYS = {"loop", "task_loss", "count_weight"}
TRAIN_LOOPS = ("issue",)


def _check_train(block, where: str) -> dict:
    if not isinstance(block, dict):
        raise PipelineError(f"{where}: must be a mapping like {{loop: issue, task_loss: bce}}")
    unknown = set(block) - TRAIN_KEYS
    if unknown:
        raise PipelineError(f"{where}: unknown keys {sorted(unknown)}; allowed: {sorted(TRAIN_KEYS)}")
    if block.get("loop") not in TRAIN_LOOPS:
        raise PipelineError(f"{where}.loop: must be one of {list(TRAIN_LOOPS)}, not {block.get('loop')!r}")
    weight = block.get("count_weight", 0.0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise PipelineError(f"{where}.count_weight: {weight!r} is not a number")
    try:
        loss_config(block)
    except ValueError as err:
        raise PipelineError(f"{where}: {err}") from None
    return dict(block)


def loss_config(block: dict):
    """The losses.LossConfig of an arm's `train:` block (task loss and count weight; no rule loss yet)."""
    from rule_aware_rt.losses import LossConfig

    return LossConfig(task_loss=block.get("task_loss", "bce"), count_weight=float(block.get("count_weight", 0.0)))


def load_experiment(name: str, root: Path) -> dict:
    """Read and check `experiments/<name>.yaml`. Returns it with defaults filled in and `name` added.

    Switches that are not switched on yet are refused here, with the name of the switch.
    """
    path = Path(root) / "experiments" / f"{name}.yaml"
    if not path.exists():
        have = sorted(p.stem for p in (Path(root) / "experiments").glob("*.yaml"))
        raise PipelineError(f"no experiments/{name}.yaml in this checkout. Experiments here: {', '.join(have) or 'none'}")
    exp = yaml.safe_load(path.read_text()) or {}
    unknown = set(exp) - {"dataset", "smoke", "model", "grid", "baseline_arm", "outcome", "cache", "description",
                          *CHECKPOINT_SWITCHES, *SHEET_KEYS}
    if unknown:
        raise PipelineError(f"experiments/{name}.yaml: unknown keys {sorted(unknown)}")
    for key in ("dataset", "grid"):
        if key not in exp:
            raise PipelineError(f"experiments/{name}.yaml: missing '{key}'")
    model = {**MODEL_DEFAULTS, **(exp.get("model") or {})}
    unknown = set(model) - set(MODEL_DEFAULTS)
    if unknown:
        raise PipelineError(f"experiments/{name}.yaml: unknown model keys {sorted(unknown)}")
    exp["name"], exp["model"], exp["smoke"] = name, model, bool(exp.get("smoke", False))
    for key in CHECKPOINT_SWITCHES:   # where checkpoints go; they change no score, so they are not part of config_of
        if not isinstance(exp.setdefault(key, False), bool):
            raise PipelineError(f"experiments/{name}.yaml: `{key}` must be true or false")
    stub = model["init"] == "stub"

    if exp.get("cache"):
        raise PipelineError(f"experiments/{name}.yaml: `cache: true` is {NOT_AVAILABLE}")
    if str(model["init"]).startswith("run:"):
        raise PipelineError(f"experiments/{name}.yaml: `init: run:<run_id>` (re-scoring) is {NOT_AVAILABLE}")
    if model["init"] not in ("rt-j", "stub"):
        raise PipelineError(f"experiments/{name}.yaml: model.init must be rt-j or stub, not {model['init']!r}")
    if not stub and not model["train"]:
        raise PipelineError(f"experiments/{name}.yaml: `train: false` (zero-shot as its own run) is {NOT_AVAILABLE}")
    if model["select_by"] != "val_auroc":
        raise PipelineError(f"experiments/{name}.yaml: `select_by: {model['select_by']}` is {NOT_AVAILABLE}; "
                            "RT's trainer selects the checkpoint by val_auroc")
    if exp["smoke"]:
        model["ctx"], model["steps"], model["passes"] = SMOKE["ctx"], SMOKE["steps"], None
    if not stub and model["steps"] is None and model["passes"] is None:
        raise PipelineError(f"experiments/{name}.yaml: give model.steps (or model.passes)")

    grid = exp["grid"]
    arms, seeds = grid.get("arm"), grid.get("seed", [0])
    if not isinstance(arms, dict) or not arms:
        raise PipelineError(f"experiments/{name}.yaml: grid.arm must name at least one arm")
    if set(grid) - {"arm", "seed"}:
        raise PipelineError(f"experiments/{name}.yaml: grid may hold only 'arm' and 'seed'")
    for arm, cfg in arms.items():
        view = (cfg or {}).get("view") or {}
        if set(cfg or {}) - {"view", "train", *SHEET_KEYS} or set(view) - VIEW_KEYS or view.get("tables") not in ("plain", "rules"):
            raise PipelineError(f"experiments/{name}.yaml, arm {arm}: write `view: {{tables: plain}}` or "
                                "`view: {tables: rules, rule_min_conf: 0.1}` (optional: rule_shapes: [...], "
                                "rule_shuffle_seed: 0, rule_columns: true, emb_column: true, emb_shuffle_seed: 0, "
                                "drop_links: [...], extra_links: [...], extra_links_shuffle_seed: 0, "
                                "anchor_columns: true, past_fixes: true, column_shuffle_seed: 0)")
        try:
            check_shuffle_seed(view)
            check_links(view)
        except PipelineError as err:
            raise PipelineError(f"experiments/{name}.yaml, arm {arm}: {err}") from None
        if view["tables"] == "plain" and set(view) & RULE_SETTING_KEYS and not view.get("rule_columns"):
            raise PipelineError(f"experiments/{name}.yaml, arm {arm}: a plain view takes no rule settings "
                                "(unless `rule_columns: true`)")
        if "train" in (cfg or {}):
            cfg["train"] = _check_train(cfg["train"], f"experiments/{name}.yaml, arm {arm}, train")
            if stub:
                raise PipelineError(f"experiments/{name}.yaml, arm {arm}: the stub model trains nothing; drop `train:`")
    if not all(isinstance(s, int) for s in seeds) or len(set(seeds)) != len(seeds):
        raise PipelineError(f"experiments/{name}.yaml: grid.seed must be a list of different whole numbers")
    # `train` only for arms that have it, so the grid (and config hash) of every older file stays as it was
    exp["grid"] = {"arm": {a: {"view": dict(c["view"]), **({"train": dict(c["train"])} if "train" in c else {})}
                           for a, c in arms.items()}, "seed": list(seeds)}
    # kept outside the grid, so config_of (and the config hash) do not change when a sheet row is filled in
    exp["sheet"] = {a: {k: _sheet_value((c or {}).get(k, exp.get(k))) for k in SHEET_KEYS} for a, c in arms.items()}
    if exp.get("baseline_arm") is not None and exp["baseline_arm"] not in arms:
        raise PipelineError(f"experiments/{name}.yaml: baseline_arm {exp['baseline_arm']!r} is not one of the arms")
    return exp


def _sheet_value(value) -> str | None:
    return None if value is None or str(value).strip() == "" else str(value).strip()


def config_of(exp: dict) -> dict:
    """The part of an experiment file that decides what a run does (everything except notes filled in afterwards)."""
    return {k: exp[k] for k in ("dataset", "smoke", "model", "grid", "baseline_arm") if k in exp}


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def expand_grid(exp: dict) -> list[dict]:
    """Every run of an experiment, in a fixed order: arms as written in the file, then seeds.

    A run carries `train` (the arm's train block) only when its arm has one: no block means RT's own trainer.
    """
    arms = exp["grid"]["arm"]
    return [{"arm": arm, "seed": seed, "view": arms[arm]["view"],
             **({"train": dict(arms[arm]["train"])} if "train" in arms[arm] else {})}
            for arm in arms for seed in exp["grid"]["seed"]]


def parse_shard(shard: str | None) -> tuple[int, int]:
    """`"0/2"` -> (0, 2): this tab takes every second run, starting with the first. None -> all runs."""
    if not shard:
        return 0, 1
    try:
        i, n = (int(x) for x in str(shard).split("/"))
    except ValueError:
        raise PipelineError(f'SHARD must look like "0/2" (this tab, number of tabs), not {shard!r}') from None
    if not 0 <= i < n:
        raise PipelineError(f"SHARD {shard!r}: the first number must be below the second")
    return i, n


def read_run_json(folder: Path) -> dict | None:
    try:
        return json.loads((Path(folder) / "run.json").read_text())
    except (OSError, ValueError):
        return None


RUN_JSON_NEEDS = ("run_id", "experiment", "arm", "seed", "status", "start")


def inspect_run(folder: Path) -> tuple[dict | None, str | None]:
    """(record, None) for a readable run folder, else (None, why): no run.json, corrupt or half-written, or a
    record without one of RUN_JSON_NEEDS. Such a folder is never dropped silently: callers print `why`."""
    path = Path(folder) / "run.json"
    if not path.exists():
        return None, "no run.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        return None, f"run.json is corrupt or half-written ({type(err).__name__})"
    if not isinstance(record, dict):
        return None, "run.json does not hold a run record"
    missing = [k for k in RUN_JSON_NEEDS if record.get(k) is None]
    if missing:
        return None, f"run.json has no {', '.join(missing)}"
    return record, None


def todo(exp: dict, git: dict, drive: Path, shard: str | None = None, claim: bool = False) -> dict:
    """The experiment's to-do list: its grid (git) minus the finished run folders on Drive AT THIS COMMIT.

    Returns {"runs": [...], "done": n, "next": run or None, "elsewhere": [run ids at other commits], "line": str}.
    A run whose folder says `running` or `failed` is not done: it is picked up again (and resumes). A run folder whose
    run.json cannot be read is `unreadable`: it is trained again from step 0, and `line` says so and why.
    The run ids carry the commit, so after a push every run of the experiment is new and is trained again.
    """
    if claim:
        raise PipelineError(f"CLAIM = True (several tabs sharing one to-do list) is {NOT_AVAILABLE}. "
                            'Until then use one tab, or SHARD = "0/2" in one tab and "1/2" in the other.')
    i, n = parse_shard(shard)
    runs, warnings = [], []
    for k, r in enumerate(expand_grid(exp)):
        if k % n != i:
            continue
        rid = run_id(exp["name"], r["arm"], r["seed"], git)
        folder = run_dir(drive, rid)
        state, why = inspect_run(folder) if folder.exists() else (None, None)
        if why:
            warnings.append(f"WARNING: {rid}: {why}, so it will be trained again from step 0 "
                            "(its run.json is replaced when the run starts)")
        runs.append({**r, "run_id": rid, "status": state["status"] if state else "unreadable" if why else "not started"})
    done = sum(r["status"] == "done" for r in runs)
    nxt = next((r for r in runs if r["status"] != "done"), None)
    here = {r["run_id"] for r in runs}
    elsewhere = sorted(p.name for p in runs_root(drive).glob(f"{exp['name']}__*")
                       if p.name not in here and p.name.rsplit("__", 1)[-1] != commit_tag(git))
    # the same experiment run before the rounds plan: named, never rerun or resumed here
    elsewhere += sorted(f"{p.name} (in the old {OLD_RUNS_FOLDER}/ folder, read only)"
                        for p in (Path(drive) / OLD_RUNS_FOLDER).glob(f"{exp['name']}__*"))
    part = f" (shard {shard})" if n > 1 else ""
    head = f"experiment {exp['name']} @ {commit_tag(git)}{part}: {len(runs)} runs, {done} done"
    line = "\n".join([f"{head} → {nxt['run_id']}" if nxt else f"{head}: nothing to do", *warnings])
    return {"runs": runs, "done": done, "next": nxt, "elsewhere": elsewhere, "line": line}


# =====================================================================================================
# DATASETS: exports + rule build + view -> the folder RT reads
# =====================================================================================================

def load_dataset(name: str, root: Path) -> dict:
    """Read `datasets/<name>.yaml`: which export of each repository, its tier and fingerprint, and the rule build."""
    path = Path(root) / "datasets" / f"{name}.yaml"
    if not path.exists():
        have = sorted(p.stem for p in (Path(root) / "datasets").glob("*.yaml"))
        raise PipelineError(f"no datasets/{name}.yaml in this checkout. Datasets here: {', '.join(have) or 'none'}")
    ds = yaml.safe_load(path.read_text())
    ds["name"] = name
    for repo, e in ds["exports"].items():
        if e.get("tier") not in ("familiar", "unseen"):
            raise PipelineError(f"datasets/{name}.yaml, {repo}: tier must be familiar or unseen")
    ds["fingerprint"] = dataset_fingerprint({r: e["fingerprint"] for r, e in ds["exports"].items()})
    return ds


def check_dataset(dataset: dict, manifest: dict) -> None:
    """Refuse a dataset whose rule build does not belong to its exports. Three checks, each with its reason.

    1. Every export id equals the one the rule build was applied to. `rule_links` point at functions by row
       number in one specific export, so another export of the same repository would link the wrong functions.
    2. No unseen repository is in the pool the rules were mined on.
    3. Every repository the rules were mined on is a familiar repository of this dataset.
    """
    name, rules = dataset.get("name", "?"), manifest.get("id", "?")
    exports, applied, mined = dataset["exports"], manifest["applied_to"], manifest["mined_on"]
    for repo, e in exports.items():
        if applied.get(repo) != e["id"]:
            raise PipelineError(
                f"dataset {name}: {repo} uses export {e['id']}, but rule build {rules} was made for "
                f"{applied.get(repo, 'no export of this repository')}.\nRule links point at functions by row number in "
                "one export, so they would link the wrong functions. Rebuild the rules for this export: "
                f"python scripts/build_data.py --rules <pool> --dataset <new name>")
    unseen = sorted(r for r, e in exports.items() if e["tier"] == "unseen" and r in mined)
    if unseen:
        raise PipelineError(f"dataset {name}: unseen repository {', '.join(unseen)} is in the pool that rule build "
                            f"{rules} was mined on. Unseen repositories must never be mined; use a pool without them.")
    stray = sorted(r for r in mined if r not in exports or exports[r]["tier"] != "familiar")
    if stray:
        raise PipelineError(f"dataset {name}: rule build {rules} was mined on {', '.join(stray)}, which is not a "
                            "familiar repository of this dataset.")
    for repo, m in mined.items():
        if m["export"] != exports[repo]["id"]:
            raise PipelineError(f"dataset {name}: rules were mined on export {m['export']} of {repo}, "
                                f"the dataset lists {exports[repo]['id']}.")


def dataset_builds(dataset: dict, drive: Path) -> tuple[dict[str, Path], Path | None, dict | None]:
    """Unpack (once) every export of a dataset and its rule build from Drive. Returns (export folders, rule folder,
    rule manifest); each zip's sha256 is checked against the dataset file, and each export's fingerprint too."""
    exports = {}
    for repo, e in dataset["exports"].items():
        folder = fetch_build(export_zip(drive, repo, e["id"]), e.get("sha256"))
        fp = (folder / "fingerprint.txt").read_text().strip()
        if fp != e["fingerprint"]:
            raise PipelineError(f"dataset {dataset['name']}: export {e['id']} has fingerprint {fp[:12]}..., "
                                f"the dataset file says {e['fingerprint'][:12]}...")
        exports[repo] = folder
    if not dataset.get("rules"):
        return exports, None, None
    rules = fetch_build(rule_zip(drive, dataset["rules"]), dataset.get("rules_sha256"))
    manifest = json.loads((rules / "manifest.json").read_text())
    check_dataset(dataset, manifest)
    return exports, rules, manifest


def uses_rules(view: dict) -> bool:
    """Whether a view reads the rule build: rule tables for RT, or rule columns on `candidates`, or both."""
    return view.get("tables") == "rules" or bool(view.get("rule_columns"))


def check_shuffle_seed(view: dict) -> None:
    """`rule_shuffle_seed` must be a whole number >= 0, and only a view that uses rule links can shuffle them.
    Also checks `rule_columns` is true or false."""
    for key in ("rule_columns", "anchor_columns", "past_fixes", "emb_column"):
        if key in view and not isinstance(view[key], bool):
            raise PipelineError(f"{key} must be true or false, not {view[key]!r}")
    col_seed = view.get("column_shuffle_seed")
    if col_seed is not None:
        if isinstance(col_seed, bool) or not isinstance(col_seed, int) or col_seed < 0:
            raise PipelineError(f"column_shuffle_seed must be a whole number >= 0, not {col_seed!r}")
        if not (view.get("anchor_columns") or view.get("past_fixes")):
            raise PipelineError("column_shuffle_seed permutes the anchor_columns / past_fixes columns, so it needs "
                                "one of them set to true")
    if view.get("emb_shuffle_seed") is not None:
        emb_seed = view["emb_shuffle_seed"]
        if not view.get("emb_column"):
            raise PipelineError("emb_shuffle_seed shuffles the embedding column, so it needs `emb_column: true`")
        if isinstance(emb_seed, bool) or not isinstance(emb_seed, int) or emb_seed < 0:
            raise PipelineError(f"emb_shuffle_seed must be a whole number >= 0, not {emb_seed!r}")
    if view.get("rule_shuffle_seed") is None:
        return
    seed = view["rule_shuffle_seed"]
    if not uses_rules(view):
        raise PipelineError(f"rule_shuffle_seed shuffles rule links, so it needs `tables: rules`, not "
                            f"`tables: {view.get('tables')}`")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise PipelineError(f"rule_shuffle_seed must be a whole number >= 0, not {seed!r}")


def check_links(view: dict) -> None:
    """`drop_links`, `extra_links` and `extra_links_shuffle_seed`: known names, and a seed only with links to shuffle."""
    drop, extra = view.get("drop_links"), view.get("extra_links")
    for key, value, known in (("drop_links", drop, (PREVIOUS_VERSION, *DROPPABLE_TABLES)), ("extra_links", extra, EXTRA_LINKS)):
        if value is None:
            continue
        if not isinstance(value, list) or not value or len(set(value)) != len(value) or set(value) - set(known):
            raise PipelineError(f"{key} must be a non-empty list of different names from {list(known)}, not {value!r}")
    seed = view.get("extra_links_shuffle_seed")
    if seed is not None:
        if not extra:
            raise PipelineError("extra_links_shuffle_seed shuffles the extra links, so it needs `extra_links: [...]`")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise PipelineError(f"extra_links_shuffle_seed must be a whole number >= 0, not {seed!r}")


def view_label(view: dict, manifest: dict | None = None) -> str:
    """The view's label: the rule part (_rule_view_label), then the link changes (links_label: `-previous_version`,
    `+shared_state`, `+shared_state_shuffle0`), then the E11 / E18 columns (`+anchor`, `+pastfix`, `+colshuffle0`),
    then `+emb` or `+emb_shuffle<n>` when the E16 embedding column is on.

    The label names the run's view in run.json and names notebook 04's preprocessing folder, so every setting
    that changes the tables must show in it (a shuffled view must never reuse the real view's folder)."""
    label = _rule_view_label(view, manifest) + links_label(view) + candidate_columns_label(view)
    if view.get("emb_column"):
        seed = view.get("emb_shuffle_seed")
        label += "+emb" + (f"_shuffle{seed}" if seed is not None else "")
    return label


def links_label(view: dict) -> str:
    """'' for a view without link changes (E14, E15), so every other label (and preprocessing folder) is unchanged."""
    links = "".join(f"-{d}" for d in sorted(view.get("drop_links") or []))
    links += "".join(f"+{x}" for x in sorted(view.get("extra_links") or []))
    if view.get("extra_links_shuffle_seed") is not None:
        links += f"_shuffle{view['extra_links_shuffle_seed']}"
    return links


def candidate_columns_label(view: dict) -> str:
    """'' for a view without E11 / E18 columns, so every existing label (and preprocessing folder) is unchanged."""
    return ("+anchor" * bool(view.get("anchor_columns")) + "+pastfix" * bool(view.get("past_fixes"))
            + (f"+colshuffle{view['column_shuffle_seed']}" if view.get("column_shuffle_seed") is not None else ""))


def _rule_view_label(view: dict, manifest: dict | None = None) -> str:
    """A view as one short word: `plain`, `rules>=0.1`, `rules>=0.1[chain+parallel]`, `rules>=0.1+shuffle0`;
    with rule columns `rules>=0.1[chain]+cols` (tables and columns) or `plain+cols>=0.1[chain]` (columns only).

    The label names the run's view in run.json and names notebook 04's preprocessing folder, so every setting
    that changes the rule tables must show in it (a shuffled view must never reuse the real view's folder)."""
    if not uses_rules(view):
        return "plain"
    conf = view.get("rule_min_conf")
    if conf is None and manifest is not None:
        conf = manifest["chosen"]["min_std_confidence"]
    shapes = view.get("rule_shapes")
    seed = view.get("rule_shuffle_seed")
    rule_part = (f">={conf}" + (f"[{'+'.join(sorted(shapes))}]" if shapes else "")
                 + (f"+shuffle{seed}" if seed is not None else ""))
    if view["tables"] == "plain":
        return "plain+cols" + rule_part
    return "rules" + rule_part + ("+cols" if view.get("rule_columns") else "")


def shuffle_rule_links(links, candidates, seed: int):
    """A control for the rule tables: the same link structure, detached from which function is which.

    For each issue, one random permutation pi of that issue's shortlist (its rows in `candidates`, every
    shortlisted function, linked or not) relabels every link of the issue, in every rule: (f, g) -> (pi(f), pi(g)).
    The same pi serves all rules of the issue. So each rule's links keep their shape exactly (out- and in-degree
    sequences, direction, clusters, no self-links, no duplicates), and every row keeps its issue, rule, confidence,
    time and place in the table; only which functions they connect is random.

    Deterministic and independent of row order: each issue's shortlist is sorted by function id and permuted by a
    numpy Generator seeded with (seed, issue_id). A link to a function outside its issue's shortlist is refused.
    """
    import numpy as np
    import pandas as pd

    check_shuffle_seed({"tables": "rules", "rule_shuffle_seed": seed})
    links = links.copy()
    if len(links) == 0:
        return links
    cand = candidates[["issue_id", "function_id"]].drop_duplicates()
    cand = cand.astype("int64").sort_values(["issue_id", "function_id"], kind="stable").reset_index(drop=True)
    if (cand.issue_id < 0).any():
        raise PipelineError("candidates: issue_id must be >= 0 to seed the shuffle")
    linked = set(np.unique(links.issue_id.to_numpy("int64")))
    cand = cand[cand.issue_id.isin(linked)].reset_index(drop=True)
    issue, fn = cand.issue_id.to_numpy(), cand.function_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, issue[1:] != issue[:-1]])
    ends = np.r_[starts[1:], len(issue)]
    image = fn.copy()
    for a, b in zip(starts, ends):
        rng = np.random.default_rng([seed, int(issue[a])])
        image[a:b] = fn[a:b][rng.permutation(b - a)]
    pi = pd.Series(image, index=pd.MultiIndex.from_arrays([issue, fn]))
    for col in ("function_id", "other_function_id"):
        key = pd.MultiIndex.from_arrays([links.issue_id.to_numpy("int64"), links[col].to_numpy("int64")])
        new = pi.reindex(key)
        if new.isna().any():
            raise PipelineError(f"rule_links: {int(new.isna().sum())} links have a {col} outside their issue's "
                                "shortlist (candidates), so they cannot be relabeled")
        links[col] = pd.array(new.to_numpy("int64"), dtype=links[col].dtype)
    return links


def apply_view(rules, links, view: dict, manifest: dict, candidates=None):
    """The rule tables as one experiment arm sees them: rules at or above `rule_min_conf` (default: the threshold the
    rule build chose on validation), optionally only some shapes. Rule ids are renumbered 0..n-1 in the same order;
    with a threshold alone that changes nothing, because rules are numbered from the highest confidence down.
    `rule_shuffle_seed` (optional): after that filter, each issue's functions are relabeled by one random
    permutation of its shortlist (`candidates`, db/candidates.parquet; shuffle_rule_links), a control that keeps
    the link structure exactly and breaks only which functions it connects."""
    conf = view.get("rule_min_conf")
    conf = manifest["chosen"]["min_std_confidence"] if conf is None else conf
    if conf < manifest.get("min_confidence_written", 0):
        raise PipelineError(f"rule_min_conf {conf} is below {manifest['min_confidence_written']}, the lowest confidence "
                            f"rule build {manifest['id']} holds")
    keep = rules.std_confidence >= conf
    if view.get("rule_shapes"):
        unknown = set(view["rule_shapes"]) - set(rules["shape"])
        if unknown:
            raise PipelineError(f"rule_shapes {sorted(unknown)}: rule build {manifest['id']} has shapes {sorted(set(rules['shape']))}")
        keep &= rules["shape"].isin(view["rule_shapes"])
    rules = rules[keep].reset_index(drop=True)
    new_id = dict(zip(rules.rule_id, range(len(rules))))
    links = links[links.rule_id.isin(new_id)].reset_index(drop=True)
    if list(new_id) != list(new_id.values()):
        links["rule_id"] = links.rule_id.map(new_id).astype("Int64")
        rules["rule_id"] = list(new_id.values())
    if view.get("rule_shuffle_seed") is not None:
        if candidates is None:
            raise PipelineError("rule_shuffle_seed needs the export's candidates table (each issue's shortlist)")
        links = shuffle_rule_links(links, candidates, view["rule_shuffle_seed"])
    return rules, links


def apply_link_view(out: Path, view: dict) -> dict:
    """Make a view's link changes in one assembled repository folder (`<dest>/relbench/grepo-<repo>/`), in place.

    `drop_links` removes a link from the parquet data AND from manifest.yaml, so RT's preprocessing never sees it;
    `extra_links` writes the new table and adds it to the manifest with its foreign keys to `functions`.
    Returns counts for the record: {"dropped": {...}, "shared_state": n links, ...}. No link keys: nothing changes."""
    import pandas as pd

    drop, extra = view.get("drop_links") or [], view.get("extra_links") or []
    if not drop and not extra:
        return {}
    db, counts = out / "db", {}
    man = yaml.safe_load((out / "manifest.yaml").read_text())
    for name in drop:
        if name == PREVIOUS_VERSION:
            for table, spec in man["tables"].items():
                if "previous_version_id" in (spec.get("fkeys") or {}):
                    del spec["fkeys"]["previous_version_id"]
                    df = pd.read_parquet(db / f"{table}.parquet")
                    df.drop(columns="previous_version_id").to_parquet(db / f"{table}.parquet", index=False)
                    counts.setdefault("previous_version_id dropped", []).append(table)
        else:
            if name not in man["tables"]:
                raise PipelineError(f"drop_links: {out.name} has no table {name!r}")
            del man["tables"][name]
            (db / f"{name}.parquet").unlink()
            counts.setdefault("tables dropped", []).append(name)
    if "shared_state" in extra:
        from rule_aware_rt import dataflow

        links, stats = dataflow.build_shared_state(pd.read_parquet(db / "functions.parquet"))
        if view.get("extra_links_shuffle_seed") is not None:
            links = dataflow.shuffle_shared_state(links, pd.read_parquet(db / "functions.parquet"),
                                                  view["extra_links_shuffle_seed"])
        links.to_parquet(db / f"{dataflow.SHARED_STATE}.parquet", index=False)
        man["tables"][dataflow.SHARED_STATE] = json.loads(json.dumps(dataflow.SHARED_STATE_TABLE))
        counts["shared_state"] = len(links)
        counts["shared_state_unparsed"] = stats["unparsed"]
    (out / "manifest.yaml").write_text(yaml.safe_dump(man, sort_keys=False))
    return counts


def _apply_smoke(folder: Path) -> None:
    """Keep about 20 issues of an assembled export (the last training issues, the first validation and test issues)."""
    import pandas as pd

    gold = pd.read_parquet(folder / "eval_issue_gold.parquet")
    issue_time = pd.read_parquet(folder / "db" / "issues.parquet").set_index("issue_id").time
    gold = gold.assign(time=gold.issue_id.map(issue_time)).sort_values(["time", "issue_id"], kind="stable")
    keep = set()
    for split, n in SMOKE["issues"].items():
        ids = gold.issue_id[gold.split == split]
        keep |= set(ids.tail(n) if split == "train" else ids.head(n))
    gold[gold.issue_id.isin(keep)].drop(columns="time").sort_index().to_parquet(folder / "eval_issue_gold.parquet", index=False)
    issue_of = pd.read_parquet(folder / "db" / "candidates.parquet").set_index("candidate_id").issue_id
    for split in SPLITS:
        path = folder / "tasks" / "candidate-changed" / f"{split}.parquet"
        task = pd.read_parquet(path)
        task[task.candidate_id.map(issue_of).isin(keep).values].to_parquet(path, index=False)
        path = folder / "tasks" / "issue-functions" / f"{split}.parquet"
        task = pd.read_parquet(path)
        task[task.issue_id.isin(keep)].to_parquet(path, index=False)


def assemble_dataset(dataset: dict, view: dict, dest: Path, drive: Path, smoke: bool = False) -> dict:
    """Build the folder one run reads: `<dest>/relbench/grepo-<repo>/`, the layout of the old zips.

    Plain view: each export as notebook 01 wrote it. Rules view: plus `rules` and `rule_links` from the rule build,
    filtered by the view. The dataset is checked first (`check_dataset`); a mismatch is refused, not repaired.
    `smoke=True` keeps one repository and about 20 issues. Returns what was assembled, including the line to print.
    """
    import pandas as pd

    check_shuffle_seed(view)
    check_links(view)
    exports, rule_folder, manifest = dataset_builds(dataset, drive)
    if uses_rules(view) and rule_folder is None:
        raise PipelineError(f"dataset {dataset['name']} has no rule build, so it has no rules view"
                            + (" (rule_columns needs one)" if view.get("rule_columns") else ""))
    repos = [r for r in exports if not smoke or r in SMOKE["repos"]]
    if not repos:
        raise PipelineError(f"smoke runs use {SMOKE['repos']}, which dataset {dataset['name']} does not hold")
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    counts = {}
    for repo in repos:
        out = dest / "relbench" / f"grepo-{repo}"
        shutil.copytree(exports[repo], out, ignore=shutil.ignore_patterns("results", ".unpacked"))
        if uses_rules(view):
            shortlist = (pd.read_parquet(out / "db" / "candidates.parquet", columns=["issue_id", "function_id"])
                         if view.get("rule_shuffle_seed") is not None else None)
            rules, links = apply_view(pd.read_parquet(rule_folder / repo / "rules.parquet"),
                                      pd.read_parquet(rule_folder / repo / "rule_links.parquet"), view, manifest,
                                      candidates=shortlist)
            counts[repo] = {"rules": len(rules), "rule_links": len(links)}
        if view["tables"] == "rules":
            rules.to_parquet(out / "db" / "rules.parquet", index=False)
            links.to_parquet(out / "db" / "rule_links.parquet", index=False)
            man = yaml.safe_load((out / "manifest.yaml").read_text())
            man["tables"].update(json.loads(json.dumps(RULE_TABLES)))
            (out / "manifest.yaml").write_text(yaml.safe_dump(man, sort_keys=False))
        if view.get("rule_columns"):
            # labels are never read here: only db/candidates.parquet (no label column) and the view's rule links
            from rule_aware_rt.rule_columns import add_rule_columns
            cands = add_rule_columns(pd.read_parquet(out / "db" / "candidates.parquet"), links)
            cands.to_parquet(out / "db" / "candidates.parquet", index=False)
            counts[repo]["candidates_with_rule_links"] = int((cands.rule_in_links > 0).sum())
        if view.get("anchor_columns") or view.get("past_fixes"):
            # reads no validation or test label: past_fixes reads training gold only (rule_aware_rt/candidate_columns.py)
            from rule_aware_rt.candidate_columns import add_candidate_columns
            counts.setdefault(repo, {}).update(add_candidate_columns(out, view))
        if view.get("emb_column"):
            # E16: a precomputed issue-function similarity; no label is read (see rule_aware_rt/emb_column.py)
            from rule_aware_rt.emb_column import add_emb_columns, load_scores
            try:
                scores = load_scores(dataset["exports"][repo]["id"])
                cands = add_emb_columns(pd.read_parquet(out / "db" / "candidates.parquet"), scores,
                                        view.get("emb_shuffle_seed"))
            except (OSError, ValueError) as err:
                raise PipelineError(f"emb_column, {repo}: {err}") from None
            cands.to_parquet(out / "db" / "candidates.parquet", index=False)
            counts.setdefault(repo, {})["candidates_with_emb_score"] = len(cands)
        # Link changes (E14, E15) come LAST, after every candidates column: candidate_columns reads
        # functions.previous_version_id, which `drop_links: [previous_version]` removes, and each column is then
        # computed on the export exactly as its own experiment saw it.
        link_counts = apply_link_view(out, view)
        if link_counts:
            counts.setdefault(repo, {}).update(link_counts)
        if smoke:
            _apply_smoke(out)
    label = view_label(view, manifest)
    rules_part = f" + {dataset['rules']}" if dataset.get("rules") else ""
    line = (f"dataset {dataset['name']}: {len(dataset['exports'])} exports{rules_part}, sha256 ok; view {label}"
            + (f"; smoke: {', '.join(repos)} only, about {sum(SMOKE['issues'].values())} issues" if smoke else ""))
    return {"dir": dest, "repos": repos, "view": label, "counts": counts, "line": line,
            "tiers": {r: dataset["exports"][r]["tier"] for r in repos}}


# =====================================================================================================
# RUNS: the run folder
# =====================================================================================================

def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def candidate_frame(data_dir: Path, repo: str, tier: str) -> "pd.DataFrame":  # noqa: F821
    """The candidates a run must score for one repository, with their labels: one row per (issue, function).

    Familiar repositories: validation and test issues. Unseen repositories: every issue, with the repository's own
    time split in `split`. Columns: candidate_id + PER_CANDIDATE_COLUMNS without `score`. `tiebreak` is the TF-IDF
    rank, the tie-break notebook 04 has always used; `n_gold` counts all changed functions of the issue, including
    those the shortlist missed.
    """
    import pandas as pd

    d = Path(data_dir) / "relbench" / f"grepo-{repo}"
    splits = EVAL_SPLITS if tier == "familiar" else SPLITS
    task = pd.concat([pd.read_parquet(d / "tasks" / "candidate-changed" / f"{s}.parquet").assign(split=s) for s in splits],
                     ignore_index=True)
    cands = pd.read_parquet(d / "db" / "candidates.parquet")[["candidate_id", "issue_id", "function_id", "text_rank"]]
    n_gold = pd.read_parquet(d / "eval_issue_gold.parquet").set_index("issue_id").n_gold
    df = task.merge(cands, on="candidate_id", how="left", validate="one_to_one")
    return pd.DataFrame({
        "candidate_id": df.candidate_id.astype("int64"), "repo": repo, "tier": tier, "split": df.split,
        "issue_id": df.issue_id.astype("int64"), "function_id": df.function_id.astype("int64"),
        "label": df.changed.astype(bool), "n_gold": df.issue_id.map(n_gold).astype("int64"),
        "tiebreak": df.text_rank.astype("int64"),
    })


def stub_scores(seed: int, frame) -> "np.ndarray":  # noqa: F821
    """The stub model: a candidate's score is a hash of (run seed, repository, issue, function), in [0, 1).

    Deterministic, no GPU, no RT. It exists so the whole path (pick the run, assemble the data, save, evaluate,
    record) can be tested on a laptop. Its numbers mean nothing and are never recorded.
    """
    import numpy as np

    out = np.empty(len(frame))
    for k, (repo, issue, fn) in enumerate(zip(frame.repo, frame.issue_id, frame.function_id)):
        digest = hashlib.sha256(f"{seed}|{repo}|{issue}|{fn}".encode()).digest()
        out[k] = int.from_bytes(digest[:8], "big") / 2**64
    return out


def start_run(drive: Path, exp: dict, run: dict, git: dict, dataset: dict, view: str, gpu: str | None = None,
              repos: list[str] | None = None) -> dict:
    """Write `run.json` with status `running` (or take over a run that never finished). Returns the run record.

    `repos`: the repositories this run scores (default: all of the dataset; a smoke run scores one). The run's
    `fingerprint` is over exactly those, so two runs have the same fingerprint when they scored the same
    candidates. No person's name or email goes in: the branch and commit identify the run.
    """
    folder = run_dir(drive, run["run_id"])
    old, _ = inspect_run(folder)   # an unreadable run.json is started afresh (todo said so)
    if old and old["status"] == "done":
        raise PipelineError(f"run {run['run_id']} is already done; a done run is never rerun or changed")
    config = config_of(exp)
    scored = list(repos) if repos is not None else list(dataset["exports"])
    record = {
        "run_id": run["run_id"], "experiment": exp["name"], "arm": run["arm"], "seed": run["seed"],
        "config": config, "config_hash": config_hash(config),
        "dataset": dataset["name"], "exports": {r: dict(e) for r, e in dataset["exports"].items()},
        "repos": scored, "fingerprint": dataset_fingerprint({r: dataset["exports"][r]["fingerprint"] for r in scored}),
        "rule_build": dataset.get("rules"), "view": view,
        "branch": git["branch"], "commit": git["commit"], "dirty": git["dirty"], "gpu": gpu,
        "start": old["start"] if old else now(), "end": None, "train_minutes": None, "score_minutes": None,
        "best_step": None, "status": "running", "smoke": exp["smoke"], "stub": exp["model"]["init"] == "stub",
        "resumed": (old.get("resumed", 0) + 1) if old else 0,
        **({"train": dict(run["train"])} if run.get("train") else {}),   # only issue-loop arms: older records unchanged
        **{k: (exp.get("sheet") or {}).get(run["arm"], {}).get(k) for k in SHEET_KEYS},
    }
    drive_write(folder / "run.json", json.dumps(record, indent=2) + "\n", replace_in_unfinished_run=True)
    return record


def write_log(drive: Path, run: str, text: str) -> None:
    """Replace the run's `log.txt` with `text` (allowed only while the run is not done)."""
    drive_write(run_dir(drive, run) / "log.txt", text, replace_in_unfinished_run=True)


def save_run(drive: Path, record: dict, per_candidate, log: str = "", **final) -> dict:
    """Finish a run: write `per_candidate.parquet`, `log.txt`, and the final `run.json` (status `done`).

    `per_candidate` must hold PER_CANDIDATE_COLUMNS; other columns are dropped. After this the folder is frozen.
    run.json gets a `scores` block, the run's headline VALIDATION numbers (evaluation.run_scores), so the ledger and
    the sheet line need no second scoring pass. Test numbers are not in it: they stay behind notebook 05's rule.
    The block is computed before anything is written. If computing it fails, the run is still saved as done with
    `scores: null` and a WARNING is printed: a summary error never marks a trained run failed or makes it retrain.
    `steps` (if given) is the step budget the trainer was given; the stub model trains nothing, so it gives none.
    """
    import io

    missing = [c for c in PER_CANDIDATE_COLUMNS if c not in per_candidate.columns]
    if missing:
        raise PipelineError(f"per_candidate is missing columns {missing}")
    if per_candidate.score.isna().any():
        raise PipelineError("per_candidate has candidates without a score")
    if per_candidate.duplicated(["repo", "issue_id", "function_id"]).any():
        raise PipelineError("per_candidate has a (repo, issue, function) more than once")
    merged = {**record, **final}
    try:
        from rule_aware_rt import evaluation   # imported here, not at the top: evaluation imports this module

        scores = evaluation.run_scores(per_candidate, best_step=merged.get("best_step"), steps=merged.get("steps"),
                                       steps_trained=merged.get("steps_trained"))
        json.dumps(scores, allow_nan=False)
    except Exception as err:   # noqa: BLE001: the summary is a convenience; the saved scores are what matter
        scores = None
        print(f"WARNING: {record['run_id']}: the validation summary for run.json failed ({type(err).__name__}: {err}). "
              "The run is saved as done with scores: null; notebook 05 evaluates it from per_candidate.parquet.")
    folder = run_dir(drive, record["run_id"])
    buf = io.BytesIO()
    per_candidate[PER_CANDIDATE_COLUMNS].sort_values(["repo", "issue_id", "function_id"], kind="stable") \
        .reset_index(drop=True).to_parquet(buf, index=False)
    drive_write(folder / "per_candidate.parquet", buf.getvalue(), replace_in_unfinished_run=True)
    write_log(drive, record["run_id"], log)
    record = {**merged, "end": now(), "status": "done", "scores": scores}
    drive_write(folder / "run.json", json.dumps(record, indent=2) + "\n", replace_in_unfinished_run=True)
    return record


KEPT_CHECKPOINT = "best_clf.safetensors"   # the selected checkpoint: the only checkpoint file a done run may keep
LOW_SPACE_GB = 5.0                         # a run that trains on Drive needs about this much free space while it trains


def keep_checkpoint(drive: Path, run: str, best: Path) -> str:
    """Copy the selected checkpoint from Colab's disk into the run folder (`keep_checkpoint: true`), before the run is saved."""
    dest = run_dir(drive, run) / "checkpoints" / KEPT_CHECKPOINT
    if not dest.exists():
        drive_write(dest, src=Path(best))
    return f"checkpoint kept on Drive: {dest.name}, {dest.stat().st_size / 1e6:.0f} MB"


def clear_checkpoints(drive: Path, run: str, out_root: Path, keep: bool = False) -> str:
    """Once a run is done, delete what RT's trainer left in `out_root`, and return a line that says so.

    The trainer leaves about 2 GB (a resume file and several copies of the weights), needed only to resume an
    unfinished run. `out_root` on Colab's disk: all of it goes. `out_root` inside the run folder on Drive
    (`resume_on_drive: true`): all of it goes except, with `keep`, the selected checkpoint.
    A run that is not `done` is left alone, and so is a Drive folder that should keep a checkpoint but has not exactly one.
    """
    folder, out_root = run_dir(drive, run), Path(out_root)
    record = read_run_json(folder)
    if not record or record.get("status") != "done":
        return f"checkpoints of {run} left as they are (the run is not done)"
    if folder.resolve() not in out_root.resolve().parents:
        shutil.rmtree(out_root, ignore_errors=True)
        return f"checkpoints of {run}: training files on this machine's disk deleted; they never went to Drive"
    kept = sorted(out_root.rglob(KEPT_CHECKPOINT)) if keep else []   # the trainer puts it a few folders down
    if keep and len(kept) != 1:
        return f"checkpoints of {run} left as they are (it does not have exactly one {KEPT_CHECKPOINT})"
    freed = 0
    for path in sorted(out_root.rglob("*"), reverse=True):   # deepest first, so a folder is empty when its turn comes
        if path in kept:
            continue
        if path.is_dir():
            if not any(path.iterdir()):
                path.rmdir()
            continue
        freed += path.stat().st_size
        path.unlink()
    if not keep and not any(out_root.iterdir()):
        out_root.rmdir()
    return (f"checkpoints of {run}: {'kept ' + KEPT_CHECKPOINT if keep else 'kept none'}, deleted {freed / 1e9:.1f} GB "
            f"from Drive. Deleted files sit in the Drive trash and still count until the trash is emptied")


def drive_space_line(drive: Path) -> str:
    """One line with the free space the Drive folder reports, and a warning when a training run may not fit."""
    free = shutil.disk_usage(drive).free / 1e9
    line = f"Drive free space: {free:.1f} GB"
    if free < LOW_SPACE_GB:
        line += (f". WARNING: under {LOW_SPACE_GB:.0f} GB. A run writes about 2 GB of checkpoints while it trains; if Drive "
                 f"fills up, files stop uploading without an error. Empty the Drive trash or free space first")
    return line


def fail_run(drive: Path, record: dict, error: str, log: str = "") -> None:
    """Mark a run `failed` (it stays on the to-do list and is picked up again)."""
    write_log(drive, record["run_id"], log + f"\nFAILED: {error}\n")
    drive_write(run_dir(drive, record["run_id"]) / "run.json",
                json.dumps({**record, "end": now(), "status": "failed", "error": error[-2000:]}, indent=2) + "\n",
                replace_in_unfinished_run=True)


def list_runs(drive: Path, experiment: str | None = None, old: bool = True, warn: bool = True) -> list[dict]:
    """Every run folder on Drive that has a readable `run.json` (optionally of one experiment), oldest first.

    Reads runs_rounds/ first, then (with `old`, the default) the old runs/ folder, so runs made before the rounds
    plan (the dev6 baselines, for example) can still be compared against. A run read from the old folder carries
    `old_folder: True`, and reports name it (`old_folder_line`). A run id found in both folders is taken from runs_rounds/.
    A folder whose run.json cannot be read is left out with a printed WARNING naming it (`warn=False`: no print;
    `scan_runs` returns them too).
    """
    found, bad = scan_runs(drive, old)
    if warn:
        for b in bad:
            if experiment is None or b["experiment"] == experiment:
                print(f"WARNING: skipped run folder {b['where']}: {b['problem']}")
    return [r for r in found if experiment is None or r["experiment"] == experiment]


def scan_runs(drive: Path, old: bool = True) -> tuple[list[dict], list[dict]]:
    """(readable runs oldest first, unreadable run folders). Folders whose names start with `_` or `.` are not runs.

    An unreadable folder: {"run_id": folder name, "experiment": its first part, "folder", "where", "old_folder",
    "problem"}; see inspect_run."""
    roots = [runs_root(drive)] + ([Path(drive) / OLD_RUNS_FOLDER] if old else [])
    out, bad, seen = [], [], set()
    for k, root in enumerate(roots):
        for folder in sorted(p for p in root.glob("*") if p.is_dir() and not p.name.startswith(("_", "."))):
            record, problem = inspect_run(folder)
            if problem:
                bad.append({"run_id": folder.name, "experiment": folder.name.split("__")[0], "folder": folder,
                            "where": f"{root.name}/{folder.name}", "old_folder": k > 0, "problem": problem})
            elif record["run_id"] not in seen:
                seen.add(record["run_id"])
                out.append({**record, "folder": folder, "old_folder": k > 0})
    return sorted(out, key=lambda r: (str(r["start"]), r["run_id"])), bad


def old_folder_line(records: list[dict]) -> str:
    """One line naming the runs read from the old runs/ folder, or "" if there are none. Reports print it."""
    old = sorted({r["run_id"] for r in records if r.get("old_folder")})
    if not old:
        return ""
    return (f"NOTE: {len(old)} run(s) read from the old folder {OLD_RUNS_FOLDER}/ (history from before the rounds plan; "
            f"new runs go to {runs_folder()}/): {', '.join(old)}")
