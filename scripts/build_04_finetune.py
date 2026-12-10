"""Build notebooks/04_rt_finetune.ipynb.

    python scripts/build_04_finetune.py      # run from the project root; rewrites the notebook

The notebook runs in two ways, chosen by `EXPERIMENT` in its first code cell:

* `EXPERIMENT = None` (the old way, still works): every cell below marked `legacy(...)` runs exactly as before,
  with `VARIANT`, `DATASET`, the zips in CS224W/ProjectFiles/ and checkpoints in rt_ckpts/. The only change to
  those cells is the line `if EXPERIMENT is None:` above them (and the indentation that goes with it).
* `EXPERIMENT = "<name>"` (experiment mode, pipeline pull request): the notebook reads experiments/<name>.yaml
  from a clone of the repository, runs every run of its grid that is not finished yet, and writes one run folder
  per run to CS224W/runs_rounds/ on Drive. See notes/pipeline.md.

The experiment loop is built from the same code fragments as the legacy cells (PREPROCESS, TRAIN, SCORE below), so
both ways train and score with the same code.
"""

import sys
import textwrap
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sync_colab_package import package_cell_source  # noqa: E402

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

LEGACY_GUARD = "if EXPERIMENT is None:"            # the old way only
RT_GUARD = "if EXPERIMENT is None or not STUB:"    # the old way, and experiment mode with a real model


def legacy(source, guard=LEGACY_GUARD):
    """A cell of the old notebook, unchanged except that it runs under `guard`."""
    return guard + "\n" + textwrap.indent(source.strip(), "    ")


def inside(source, levels):
    """A code fragment indented for use inside the experiment loop."""
    return textwrap.indent(source.strip(), "    " * levels)


def swap(source, old, new):
    assert source.count(old) == 1, f"expected exactly one {old!r} in the fragment"
    return source.replace(old, new)

md(r"""
# Fine-tuning RT-J on GREPO: plain RT (rules off)

**CS224W project: Rule-Aware Relational Transformers for Repository-Level Issue Localization**

RT-J's RelBench quickstart matches the published AUROC (0.8255 against 0.826), so the setup is right; zero-shot, RT-J was pretrained on business databases and does not know code.

This notebook trains RT-J on the training issues of every repository in the zip at once (one model for all of them), selects the checkpoint by validation AUROC, and scores Recall@1, 5 and 10 on validation and test next to zero-shot RT-J and TF-IDF on the same shortlist. It trains one **variant** per run:

- `"plain"`: the plan's plain RT baseline (no rule tables, no rule attention, no consistency loss). Uses notebook 01's export only.
- `"rules"`: the same, plus the `rules` and `rule_links` tables from notebook 03 (AMIE). RT reads every table in the export, so the only difference between the two runs is the rule tables.

`DATASET` picks the build: `"4repo"` (twine, jupyter-ai, dynaconf, attrs; `grepo_relbench_plain.zip` and `grepo_relbench.zip`) or `"6repo"` (adds flask and poetry, with rules mined over all six; `grepo_relbench_6repo_plain.zip` and `grepo_relbench_6repo_rules.zip`).

The first fine-tuning run (Nov 9, before the issue-text fix in PR #1) used mismatched issue texts; its numbers are superseded.

**Recipe.** RT's own fine-tuning recipe (`examples/finetune` in the RT repository): warm start from RT-J, train an additive delta pulled back toward the pretrained weights, the Muon optimizer at learning rate 5e-4, batches of 256 labelled rows, and a running average of the weights (SWA) that is used for selection. We shorten it to fit a Colab session: a fixed step budget instead of 50,000 steps, one context size (1024 cells), and no refit on train plus validation before test.

**Before you run**

1. *Runtime -> Change runtime type -> **A100** GPU* (or L4). Same as `02_rt_colab.ipynb`.
2. Set `VARIANT` and `DATASET` in section 2. With `USE_DRIVE = True` the zip is read from the team folder `MyDrive/CS224W/ProjectFiles/` (see CONTRIBUTING.md) and checkpoints are kept in `MyDrive/CS224W/rt_ckpts/`, so a disconnected session resumes where it stopped. With `USE_DRIVE = False` you upload the zip when asked.
3. *Runtime -> Run all.* Expect about 30 to 45 minutes on an A100 for `"4repo"` (480 steps) and about an hour for `"6repo"` (960 steps); about twice that on an L4.
""")

md(r"""
## 0. Which way to run

**The old way (nothing changes):** leave `EXPERIMENT = None` and use the notebook as before (`VARIANT` and `DATASET` in section 2).

**Experiment mode:** set `EXPERIMENT` to the name of a file in `experiments/` on your branch, and `BRANCH` to that branch. The notebook then clones the branch, reads the experiment file, and for every run of its grid that is not finished yet: puts the dataset together from `CS224W/builds/` on Drive, trains, scores every candidate, and saves a run folder `CS224W/runs_rounds/<run_id>/` (with its validation scores in `run.json`), then rebuilds `CS224W/runs_rounds/results.csv` and prints the line to paste into the team sheet. Training files stay on Colab's disk unless the experiment file says otherwise. The saved scores are validation numbers only, for the sheet; the paired test and anything on test come from `05_evaluate.ipynb`. `SHARD = "0/2"` runs the 1st, 3rd, ... run of the grid (arms in file order, then seeds), so for an experiment with two arms and one seed it runs the first arm only. Run all again after a disconnect: finished runs are skipped and an unfinished one is trained again (it resumes only with `resume_on_drive: true`). Steps for people: `notes/pipeline.md`.

One-time setup for experiment mode: a GitHub token that can read this repository (a classic token with the `repo` scope, unless you own the repository) saved in Colab's Secrets (the key icon on the left) as `GH_TOKEN`, with notebook access switched on; and the shared `CS224W` folder added to your Drive as a shortcut.
""")

code(r"""
EXPERIMENT = None   # None: the old way. "smoke", "dev4_rules", ...: run experiments/<name>.yaml from BRANCH
BRANCH = "main"     # the branch that holds the experiment file and the code (Colab clones it)
COMMIT = None       # None: the head of BRANCH. "<sha>": finish a batch after the branch has moved on
SHARD = None        # None: this tab does every run. "0/2" in one tab and "1/2" in another: two tabs share the runs
CLAIM = False       # several tabs sharing one to-do list: not available yet, leave False
GITHUB_REPO = "Aleewdolphin/cs224w-rule-aware-rt"

import os
EXPERIMENT = os.environ.get("CS224W_EXPERIMENT") or EXPERIMENT   # a laptop run (nbconvert) sets these instead of editing
SHARD = os.environ.get("CS224W_SHARD") or SHARD
print("the old way: VARIANT and DATASET in section 2" if EXPERIMENT is None else f"experiment mode: {EXPERIMENT}")
""")

code(r"""
# Experiment mode, cell "code": get the branch's code and experiment file. On a laptop the checkout itself is used.
STUB = False
if EXPERIMENT is not None:
    import subprocess
    import sys
    from pathlib import Path

    import yaml

    IN_COLAB = "google.colab" in sys.modules

    def git(*args, cwd=None):
        res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
        if res.returncode:   # the message must not show the token, so the command line is not printed
            raise RuntimeError(f"git {args[0]} failed. Check BRANCH, COMMIT and the GH_TOKEN secret.\n{res.stderr[-400:].replace(os.environ.get('GH_TOKEN', '<token>'), '<token>')}") from None
        return res.stdout.strip()

    if IN_COLAB:
        from google.colab import userdata
        os.environ["GH_TOKEN"] = userdata.get("GH_TOKEN")
        REPO_DIR = Path("/content/repo")
        if not REPO_DIR.exists():
            git("clone", "--quiet", f"https://{os.environ['GH_TOKEN']}@github.com/{GITHUB_REPO}.git", str(REPO_DIR))
        git("fetch", "--quiet", "origin", cwd=REPO_DIR)
        git("checkout", "--quiet", "-B", BRANCH, f"origin/{BRANCH}", cwd=REPO_DIR)
        if COMMIT:
            git("checkout", "--quiet", COMMIT, cwd=REPO_DIR)
        os.environ["GIT_BRANCH"] = BRANCH   # a pinned commit has no branch name of its own
        print(f"cloned {BRANCH} @ {git('rev-parse', '--short=7', 'HEAD', cwd=REPO_DIR)}")
    else:
        REPO_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
        print(f"laptop: using this checkout, {git('rev-parse', '--abbrev-ref', 'HEAD', cwd=REPO_DIR)} @ "
              f"{git('rev-parse', '--short=7', 'HEAD', cwd=REPO_DIR)} (BRANCH and COMMIT are not used)")
    _file = REPO_DIR / "experiments" / f"{EXPERIMENT}.yaml"
    assert _file.exists(), f"no experiments/{EXPERIMENT}.yaml on this branch"
    STUB = (yaml.safe_load(_file.read_text()).get("model") or {}).get("init") == "stub"   # stub: no GPU, no RT install
""")

md("## 1. Setup")

SETUP_PIP = r"""
!nvidia-smi --query-gpu=name,memory.total --format=csv
%pip install -q relational-transformer "relbench>=3"
"""
code(legacy(SETUP_PIP, RT_GUARD))

cells.append(nbf.v4.new_code_cell(package_cell_source()))  # Recall@K and losses from rule_aware_rt/

code(r"""
# Experiment mode, cells "drive" and "pick run": use the clone's rule_aware_rt (it has the pipeline modules, which the
# copy in the cell above does not), find the Drive folder, read the experiment and list what is left to do.
if EXPERIMENT is not None:
    for _mod in [m for m in sys.modules if m.split(".")[0] == "rule_aware_rt"]:
        del sys.modules[_mod]
    sys.path.insert(0, str(REPO_DIR))
    from rule_aware_rt import evaluation, ledger, runs

    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive")
        print("Drive mounted")
    DRIVE = runs.drive_root()
    GIT = runs.git_info(REPO_DIR)
    EXP = runs.load_experiment(EXPERIMENT, REPO_DIR)
    DS = runs.load_dataset(EXP["dataset"], REPO_DIR)
    STATE = runs.todo(EXP, GIT, DRIVE, SHARD, claim=CLAIM)
    print(STATE["line"])
    if STATE["elsewhere"]:
        print("runs of this experiment at other commits (not rerun here; set COMMIT to continue one of those batches):")
        for _r in STATE["elsewhere"]:
            print("   ", _r)
""")

IMPORTS = r"""
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from rule_aware_rt import recall_at_ks_from_labels

assert torch.cuda.is_available(), "no GPU: Runtime -> Change runtime type -> L4"
assert torch.cuda.get_device_capability()[0] >= 8, (
    f"{torch.cuda.get_device_name()} predates Ampere. RT's bf16 attention needs an L4, A100 or newer"
)
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"GPU: {torch.cuda.get_device_name(0)}, {GPU_GB:.0f} GB")

from rt import RelationalTransformer
from rt.data import get_tasks
from rt.eval import build_evaluator
from rt.train import main as train

BASE_CKPT = "stanford-star/rt-j"
base_model = RelationalTransformer.from_pretrained(BASE_CKPT, device="cuda").to(torch.bfloat16)
cfg = base_model.config
print(f"RT-J: {sum(p.numel() for p in base_model.parameters()) / 1e6:.1f}M parameters, text embedder {cfg['embedder']}")
"""
code(legacy(IMPORTS, RT_GUARD))

md("## 2. Data")

DATA_CELL = r"""
DATA = Path("/content/data")
VARIANT = "plain"  # "plain" (no rule tables) or "rules" (with notebook 03's rules and rule_links)
DATASET = "6repo"  # "4repo" (the Nov 9 zips) or "6repo" (adds flask and poetry; rules mined over all six)
USE_DRIVE = True   # True: read the zip from the team Drive folder and keep checkpoints there

ZIP_NAME = {("4repo", "plain"): "grepo_relbench_plain.zip", ("4repo", "rules"): "grepo_relbench.zip"}.get(
    (DATASET, VARIANT), f"grepo_relbench_{DATASET}_{VARIANT}.zip")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ZIP = Path("/content/drive/MyDrive/CS224W/ProjectFiles") / ZIP_NAME
    OUT_ROOT = "/content/drive/MyDrive/CS224W/rt_ckpts"
else:
    OUT_ROOT = "/content/rt_ckpts"
    ZIP = Path(ZIP_NAME)
    if not ZIP.exists():
        from google.colab import files
        ZIP = Path(next(iter(files.upload())))
assert ZIP.exists(), f"{ZIP} not found"
zipfile.ZipFile(ZIP).extractall(DATA)
REPOS = sorted(p.name.removeprefix("grepo-") for p in (DATA / "relbench").iterdir() if p.is_dir())
for r in REPOS:
    has_rules = (DATA / "relbench" / f"grepo-{r}" / "db" / "rules.parquet").exists()
    assert has_rules == (VARIANT == "rules"), (
        f"{ZIP.name} {'has' if has_rules else 'lacks'} rule tables for {r}, but VARIANT = {VARIANT!r}")
assert len(REPOS) == int(DATASET.removesuffix("repo")), f"{ZIP.name} holds {len(REPOS)} repositories, but DATASET = {DATASET!r}"
print(f"{DATASET}, variant {VARIANT}: {ZIP.name}, repositories {REPOS}")
sizes = pd.DataFrame({
    s: {r: len(pd.read_parquet(DATA / "relbench" / f"grepo-{r}" / "tasks" / "candidate-changed" / f"{s}.parquet")) for r in REPOS}
    for s in ("train", "val", "test")
})
display(sizes)
TRAIN_ROWS = int(sizes["train"].sum())
"""
code(legacy(DATA_CELL))

md(r"""
## 3. Preprocess for RT

Same as `02_rt_colab.ipynb`: RT's on-disk format plus `all-MiniLM-L12-v2` embeddings of every text cell. About a minute per repository.
""")

PREPROCESS = r"""
PRE = f"/content/rt_pre_{DATASET}_{VARIANT}"  # the local disk survives a session restart, so another build's leftovers must not be reused
for r in REPOS:
    if (Path(PRE) / f"grepo-{r}" / "meta.json").exists():
        print("already preprocessed:", r); continue
    t0 = time.time()
    cmd = (f"from rt.preprocess import one; one(dataset='{DATA}/relbench/grepo-{r}', out_dir='{PRE}', "
           f"embedder='{cfg['embedder']}', batch_size=1024, skip_tasks=False, embed=True, "
           f"upload_repo=None, public=False, revision=None)")
    res = subprocess.run([sys.executable, "-c", cmd], capture_output=True, text=True)
    if res.returncode:
        print(res.stdout[-3000:], res.stderr[-3000:]); raise RuntimeError(f"preprocessing failed for {r}")
    print(f"preprocessed {r} in {time.time() - t0:.0f}s")
"""
code(legacy(PREPROCESS))

md(r"""
## 4. Fine-tune

One model on the `candidate-changed` task of every repository in the zip. Every context RT samples holds only rows dated strictly before the row being predicted, so a candidate never sees the labels of its own issue's other candidates.

`TOTAL_STEPS` sets the budget: about 170 steps is one pass over the training candidates. Validation AUROC is computed every `EVAL_FREQ` steps, the best checkpoint is kept, and training stops early once validation has not improved for `PATIENCE` steps.

The per-step loss goes only to Weights & Biases, which is off, so the cell is quiet while it trains. Progress shows as `time_to_first_step` (after compiling, a few minutes), `resume_saved_at_step` every 10 minutes, and `saved: best_clf` whenever validation improves. If a session disconnects with `USE_DRIVE = True`, rerunning the notebook resumes from the last saved step.
""")

TRAIN = r"""
CTX = 1024
TOTAL_STEPS = 480 if DATASET == "4repo" else 960   # about 2.8 and 2.4 passes over the training candidates
EVAL_FREQ = 40
PATIENCE = 240
TOKENS_PER_GPU = 2**17 if GPU_GB > 60 else 2**16 if GPU_GB > 30 else 2**15
RUN_ID = f"rt-j-{VARIANT}-grepo{len(REPOS)}-ctx{CTX}-steps{TOTAL_STEPS}"  # a new repo set never resumes old checkpoints
TASKS = [(f"grepo-{r}", "candidate-changed") for r in REPOS]
print(f"{TRAIN_ROWS:,} training candidates, batch 256, {TRAIN_ROWS / 256:.0f} steps per pass; "
      f"{TOTAL_STEPS} steps is {TOTAL_STEPS * 256 / TRAIN_ROWS:.1f} passes. {TOKENS_PER_GPU // CTX} rows per micro-batch.")

import os, shutil
_os_link = os.link

def _link_or_copy(src, dst, **kwargs):
    try:
        _os_link(src, dst, **kwargs)
    except PermissionError:  # Google Drive's Colab mount does not allow hard links, which rt.train uses to publish checkpoints
        shutil.copy2(src, dst)

os.link = _link_or_copy

t0 = time.time()
train(
    embedder=cfg["embedder"], d_text=cfg["d_text"],
    num_blocks=12, d_model=512, num_heads=8, d_ff=2048,
    compile=True, materialize_attn_masks=True, loss_fn="bce",
    load_ckpt_path=BASE_CKPT, delta_finetune=True,
    db_task_list=TASKS, train_splits=["train"], pre_dir=PRE, stage_dir=None,
    tokens_per_gpu=TOKENS_PER_GPU, num_workers=4, prefetch_factor=2,
    ctx_size_list=[CTX], local_ctx_size_list=[128, 256, 512, 1024], bfs_width_list=[16, 64, 256],
    prefer_latest_list=[False, True], num_walks=1_000, walk_length=20, mask_prob_max=0.0,
    items_per_task=1_000_000_000,
    optimizer="muon", lr=5e-4, wd=0.1, lr_warmup_steps=0, lr_decay_steps=0, grad_norm_max=1.0,
    total_bs=256, total_steps=TOTAL_STEPS, early_stop_after_steps=PATIENCE, can_select_init_model=False,
    swa_momentum=0.9999, seed=0, mmap_populate=True, timeout_per_item=10.0, eval_freq=EVAL_FREQ,
    keep_all_ckpts=False, vector_db_path=None, db_cutoff=None, eval_live=False, resume_save_mins=10.0,
    eval_splits=["val"], eval_db_task_list=TASKS, eval_pre_dir=PRE, eval_tokens_per_gpu=2 * TOKENS_PER_GPU,
    eval_num_workers=2, eval_prefetch_factor=2, eval_num_walks=1_000, eval_walk_length=20,
    eval_items_per_task=1_000_000_000, eval_ctx_size_list=[CTX], eval_mmap_populate=True,
    eval_shuffle_seed=0, eval_context_seed=1, eval_ensemble_size=1, eval_vector_db_path=None,
    eval_lcs_bw_pl_grid=[(256, 32, True)],
    run_id=RUN_ID, targets={}, project="grepo-finetune", wandb_entity=None, run_name=RUN_ID,
    wandb_disabled=True, out_root=OUT_ROOT,
)
TRAIN_MINUTES = (time.time() - t0) / 60
RUN_DIR = Path(OUT_ROOT) / "no-wandb-entity" / "grepo-finetune" / RUN_ID
print(f"training took {TRAIN_MINUTES:.0f} minutes; checkpoints in {RUN_DIR}")
"""
code(legacy(TRAIN))

md(r"""
## 5. Score: fine-tuned against zero-shot RT-J and TF-IDF

All three rank the same shortlist. **Recall@K** for an issue is the number of its changed functions in the top K divided by **all** of its changed functions, including those the shortlist missed, as in `01_grepo_pipeline.ipynb` and `02_rt_colab.ipynb`. Zero-shot RT-J is rescored here at the same context size, so the two RT rows differ only in training.
""")

SCORE = r"""
best_path = RUN_DIR / "best_clf.safetensors"
tuned_model = RelationalTransformer.from_pretrained(str(best_path), device="cuda").to(torch.bfloat16)
from safetensors import safe_open
with safe_open(str(best_path), framework="pt") as f:
    BEST_STEP = int(f.metadata()["step"])
print(f"selected checkpoint: step {BEST_STEP} of {TOTAL_STEPS}")

def make_evaluator(tasks, ctx):
    return build_evaluator(
        tasks, PRE,
        embedder=cfg["embedder"], d_text=cfg["d_text"], device="cuda",
        ctx_size_list=[ctx], local_ctx_size=256, bfs_width=32, prefer_latest=True,
        num_walks=10_000, walk_length=20, tokens_per_gpu=2**16,
        items_per_task=10_000_000, num_workers=2, prefetch_factor=2,
        shuffle_seed=0, context_seed=0, mmap_populate=True, vector_db_path=None,
        db_cutoff=None,
    )

def predict(models, repo, split, ctx=CTX):
    db = f"grepo-{repo}"
    ev = make_evaluator(get_tasks(PRE, [(db, "candidate-changed")], (split,)), ctx)
    _task, _ctx, labels, out, _n, node_idxs = next(iter(ev.evaluate_raw([(m, name) for name, m in models.items()], [ctx], with_node_idxs=True)))
    info = json.loads((Path(PRE) / db / "table_info.json").read_text())
    offset = info[f"candidate-changed:{split.capitalize()}"]["node_idx_offset"]
    labels_df = pd.read_parquet(DATA / "relbench" / db / "tasks" / "candidate-changed" / f"{split}.parquet")
    pred = labels_df.iloc[np.asarray(node_idxs) - offset].reset_index(drop=True)
    assert (pred.changed.values == (np.asarray(labels) > 0)).all(), "row mapping is wrong"
    for name in models:
        pred[name] = torch.sigmoid(torch.tensor(out[name], dtype=torch.float32)).numpy()
    return pred

def recall_rows(repo, split, pred, methods):
    db = DATA / "relbench" / f"grepo-{repo}"
    cands = pd.read_parquet(db / "db" / "candidates.parquet")[["candidate_id", "issue_id", "text_rank"]]
    gold = pd.read_parquet(db / "eval_issue_gold.parquet").set_index("issue_id")
    df = pred.merge(cands, on="candidate_id")
    rows = []
    for issue_id in gold.index[gold.split == split]:
        g = df[df.issue_id == issue_id]
        scores = {m: g[m].values for m in methods}
        scores["TF-IDF text match"] = -g.text_rank.values
        for method, s in scores.items():  # ties broken by TF-IDF rank
            rows.append({"repo": repo, "split": split, "issue_id": issue_id, "method": method,
                         **recall_at_ks_from_labels(s, g.changed.values, ks=(1, 5, 10),
                                                    n_gold=gold.n_gold[issue_id], tiebreak=g.text_rank.values)})
    return rows

MODELS = {"RT-J zero-shot": base_model, "RT-J fine-tuned": tuned_model}
rows, aucs = [], []
for repo in REPOS:
    for split in ("val", "test"):
        pred = predict(MODELS, repo, split)
        rows += recall_rows(repo, split, pred, MODELS)
        for m in MODELS:
            aucs.append({"repo": repo, "split": split, "method": m,
                         "AUROC": roc_auc_score(pred.changed, pred[m]) if pred.changed.nunique() > 1 else np.nan})
        print(repo, split, {m: round(aucs[-len(MODELS) + i]["AUROC"], 3) for i, m in enumerate(MODELS)})
results = pd.DataFrame(rows)
"""
code(legacy(SCORE))

TABLES = r"""
order = ["TF-IDF text match", "RT-J zero-shot", "RT-J fine-tuned"]
by_split = results.groupby(["split", "method"])[["R@1", "R@5", "R@10"]].mean().round(3)
pooled = results.groupby("method")[["R@1", "R@5", "R@10"]].mean().round(3).reindex(order)
pooled.insert(0, "issues", results.groupby("method").size().reindex(order))
print(f"Pooled over val and test, {len(REPOS)} repositories, context {CTX}, checkpoint step {BEST_STEP}, {TRAIN_MINUTES:.0f} min training:")
display(pooled)
display(by_split)
print("Recall@10 by repository and split:")
display(results.pivot_table(index=["repo", "split"], columns="method", values="R@10")[order].round(3))
print("AUROC on candidates:")
display(pd.DataFrame(aucs).pivot_table(index=["repo", "split"], columns="method", values="AUROC").round(3))

tag = ("" if DATASET == "4repo" else f"{DATASET}_") + f"{VARIANT}_ctx{CTX}_steps{TOTAL_STEPS}"
auroc = pd.DataFrame(aucs).assign(best_step=BEST_STEP, train_minutes=round(TRAIN_MINUTES))
for out in [Path(".")] + ([RUN_DIR] if USE_DRIVE else []):  # Colab's own disk is wiped when the session ends
    results.to_csv(out / f"rt_finetune_{tag}.csv", index=False)
    auroc.to_csv(out / f"rt_finetune_auroc_{tag}.csv", index=False)
print(f"saved rt_finetune_{tag}.csv and rt_finetune_auroc_{tag}.csv (Files panel on the left"
      + (f"; also in Drive at {RUN_DIR}" if USE_DRIVE else "") + ")")
"""
code(legacy(TABLES))

# ---- experiment mode: the loop over the experiment's runs, built from the fragments above -------------------------
PRE_LINE, _, PREPROCESS_BODY = PREPROCESS.strip().partition("\n")
assert PRE_LINE.startswith('PRE = f"/content/rt_pre_{DATASET}_{VARIANT}"')   # the legacy folder; experiment mode names its own below
_settings, _tasks, _rest = TRAIN.strip().partition("TASKS = [")
TRAIN_BODY = _tasks + _rest
_load, _defs, _rest = SCORE.strip().partition("def make_evaluator")
_defs, _loop, _ = (_defs + _rest).partition("MODELS = {")
SCORE_LOAD, SCORE_DEFS = _load, _defs
assert _settings and _load and _loop

# The same training call as the legacy cell, with three things taken from the experiment instead of fixed:
# the seed, the local context sizes (none above the context size), and which repositories are trained on.
EXP_TRAIN = swap(TRAIN_BODY, "swa_momentum=0.9999, seed=0,", "swa_momentum=0.9999, seed=SEED,")
EXP_TRAIN = swap(EXP_TRAIN, "local_ctx_size_list=[128, 256, 512, 1024]", "local_ctx_size_list=[c for c in (128, 256, 512, 1024) if c <= CTX]")
EXP_TRAIN = swap(EXP_TRAIN, 'TASKS = [(f"grepo-{r}", "candidate-changed") for r in REPOS]',
                 'TASKS = [(f"grepo-{r}", "candidate-changed") for r in TRAIN_REPOS]')
EXP_SCORE_DEFS = swap(SCORE_DEFS, "shuffle_seed=0, context_seed=0,", "shuffle_seed=0, context_seed=EVAL_SEED,")

# E01-E03: an arm with a `train: {loop: issue, ...}` block trains on whole issues (rule_aware_rt/issue_training.py)
# instead of calling rt.train. Everything around it is shared with RT's trainer: the data, the step budget, the
# evaluation cadence and patience, the selection rule (validation AUROC of the weight average, per repository then
# the mean, as RT's evaluator), and the scoring (the selected weights are saved where RT's trainer saves them, as
# best_clf.safetensors with its step, so SCORE_LOAD and predict() below run unchanged). The training contexts use
# the same sampler settings as the rt.train call above; validation uses its evaluator's (256, 32, latest, seed 1).
ISSUE_TRAIN = r"""
from rule_aware_rt import issue_training as it
from rt.model.checkpoints import load_model, resolve_checkpoint, save_model

TRAIN_OPT = RUN["train"]
LOSS_CONFIG = runs.loss_config(TRAIN_OPT)
CHUNK = TOKENS_PER_GPU // CTX   # contexts per forward pass: RT's micro-batch at this context size
RUN_DIR = Path(OUT_ROOT) / "no-wandb-entity" / "grepo-finetune" / RUN_ID   # where RT's trainer would put it
ISSUES = {"train": [], "val": []}   # never the test split
for r in TRAIN_REPOS:
    for s in ISSUES:
        ISSUES[s] += it.load_issues(DATA / "relbench" / f"grepo-{r}", r, s, it.rt_node_offset(PRE, r, s), loss=LOSS_CONFIG)
say(f"issue loop ({TRAIN_OPT}): {len(ISSUES['train'])} training issues ({sum(i.n for i in ISSUES['train']):,} candidates, "
    f"largest {max(i.n for i in ISSUES['train'])}), {len(ISSUES['val'])} validation issues; {CHUNK} contexts per chunk")
common = dict(embedder=cfg["embedder"], d_text=cfg["d_text"], ctx_size=CTX, walk_length=20, chunk_cap=CHUNK,
              device="cuda", timeout_per_item=10.0)
train_scorer = it.RTScorer(PRE, TRAIN_REPOS, ["train"], local_ctx_size_list=[c for c in (128, 256, 512, 1024) if c <= CTX],
                           bfs_width_list=[16, 64, 256], prefer_latest_list=[False, True], num_walks=1_000,
                           context_seed=SEED, vary_context=True, cache_batches=8, **common)   # pass 2 reuses pass 1's contexts
eval_scorer = it.RTScorer(PRE, TRAIN_REPOS, ["val"], local_ctx_size_list=[256], bfs_width_list=[32],
                          prefer_latest_list=[True], num_walks=1_000, context_seed=1, vary_context=False, **common)
train_scorer.expect(ISSUES["train"])
eval_scorer.expect(ISSUES["val"])
t0 = time.time()   # preflight: RT's sampler must serve every requested row with its own label (it.check_rt_batch)
_rng = np.random.default_rng(0)
_sample = [ISSUES["train"][k] for k in _rng.choice(len(ISSUES["train"]), size=min(50, len(ISSUES["train"])), replace=False)]
for _scorer, _group in [(train_scorer, _sample), (eval_scorer, ISSUES["val"])]:
    for _issue in _group:
        for _start in range(0, _issue.n, CHUNK):
            _scorer.batch(_issue.repo, _issue.split, _issue.node_idxs[_start:_start + CHUNK], context=0)
say(f"preflight passed: {len(_sample)} training and {len(ISSUES['val'])} validation issues ({time.time() - t0:.0f}s)")

import torch._dynamo
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)   # a few padded chunk sizes
net = RelationalTransformer.from_pretrained(BASE_CKPT, device="cuda", compile=True, materialize_attn_masks=True, loss_fn="bce").to(torch.bfloat16)
eval_net = RelationalTransformer.from_pretrained(BASE_CKPT, device="cuda", compile=True, materialize_attn_masks=True, loss_fn="bce").to(torch.bfloat16)
BASE_STATE = load_model(resolve_checkpoint(BASE_CKPT)[1])   # delta fine-tuning pulls toward these, as rt.train does
# Budget: the same number of gradient updates as rt.train (TOTAL_STEPS), and about the same candidates per update.
# A step takes whole issues until it holds ISSUE_FILL candidates; with dev6's training issues (about 123 candidates
# each) a fill of 176 gives a mean of about 256 candidates per step, RT's batch (a fill of 256 would give about 321).
ISSUE_FILL = 176
SETTINGS = it.TrainSettings(
    loss=LOSS_CONFIG, total_steps=TOTAL_STEPS, candidates_per_step=ISSUE_FILL, chunk_size=CHUNK, eval_every=EVAL_FREQ,
    patience=PATIENCE, lr=5e-4, wd=0.1, grad_norm_max=1.0, swa_momentum=0.9999, optimizer="muon",
    select_weights="swa", seed=SEED, select_metric="val_auroc",
)
t0 = time.time()
RESULT = it.train_on_issues(
    net=net, eval_net=eval_net, train_score=train_scorer, eval_score=eval_scorer,
    train_issues=ISSUES["train"], val_issues=ISSUES["val"], settings=SETTINGS, out_dir=RUN_DIR,
    base_state=BASE_STATE, log=lambda text: say(f"[{(time.time() - t0) / 60:.1f} min] {text}"),
)
TRAIN_MINUTES = (time.time() - t0) / 60
save_model({k: v.contiguous() for k, v in torch.load(RESULT.best_path, map_location="cpu", weights_only=True).items()},
           RUN_DIR / "best_clf.safetensors", metadata={"step": RESULT.best_step})
(RUN_DIR / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")   # what from_pretrained reads next to the weights
_hist = RESULT.history
ISSUE_EXTRA = {"issue_training": {
    **TRAIN_OPT,
    "budget": "same number of gradient updates as RT's trainer (model.steps), and about the same candidates per "
              "update: each update takes whole issues until it holds at least fill_candidates (RT: 256 per update)",
    "fill_candidates": ISSUE_FILL, "steps_trained": int(_hist.step.max()),
    "candidates_seen": int(_hist.candidates.sum()), "mean_candidates_per_step": round(float(_hist.candidates.mean()), 1),
    "stopped_early": bool(RESULT.stopped_early), "select_metric": "val_auroc (per repository, then the mean)",
    "best_val_auroc": round(float(RESULT.best_metric), 5),
}}
say(f"issue loop: {ISSUE_EXTRA['issue_training']['steps_trained']} steps, mean {ISSUE_EXTRA['issue_training']['mean_candidates_per_step']} "
    f"candidates per step; best validation AUROC {RESULT.best_metric:.4f} at step {RESULT.best_step}")
del net, eval_net, train_scorer, eval_scorer, BASE_STATE
torch.cuda.empty_cache()
"""

md(r"""
## Experiment mode: every run of the experiment

Skipped the old way. For each run that is not finished: cell "data" (put the dataset together and apply the run's view), "train" (the same call as section 4, with the experiment's context size, steps and seed; skipped for the stub model), "score + save" (a score for every validation and test candidate, saved with `run.json`). Then the next run, until the list is empty. Validation Recall@K is printed for direction only; the numbers to report come from `05_evaluate.ipynb`.
""")

code(r"""
if EXPERIMENT is not None:
    import tempfile
    import time

    import pandas as pd

    SCRATCH = Path("/content") if IN_COLAB else Path(tempfile.mkdtemp(prefix="cs224w_04_"))
    while STATE["next"] is not None:
        RUN = STATE["next"]
        RUN_ID, SEED, LOG = RUN["run_id"], RUN["seed"], []

        def say(text):
            print(text)
            LOG.append(text)

        LOG.append(STATE["line"])
        if RUN["status"] != "not started":
            say(f"resuming {RUN_ID} (it was left {RUN['status']}; training continues from the last saved step if its checkpoints are still there, else from step 0)")
        # ---- data
        DATA = SCRATCH / "data" / RUN_ID
        INFO = runs.assemble_dataset(DS, RUN["view"], DATA, DRIVE, smoke=EXP["smoke"])
        REPOS, TIERS = INFO["repos"], INFO["tiers"]
        TRAIN_REPOS = [r for r in REPOS if TIERS[r] == "familiar"]   # an unseen repository is never trained or selected on
        say(INFO["line"])
        RECORD = runs.start_run(DRIVE, EXP, RUN, GIT, DS, INFO["view"], repos=REPOS,
                                gpu=None if STUB else torch.cuda.get_device_name(0))
        runs.write_log(DRIVE, RUN_ID, "\n".join(LOG) + "\n")
        RESUME_ON_DRIVE = EXP["resume_on_drive"]
        if RESUME_ON_DRIVE and not STUB:
            print(runs.drive_space_line(DRIVE))   # a full Drive stops uploading without an error, so say it before training
        REAL_LINK = os.link   # the train fragment swaps os.link for a copy on Drive; put back after every run (see finally)
        try:
            TRAIN_MINUTES, BEST_STEP, TOTAL_STEPS, ISSUE_EXTRA = 0.0, None, None, {}
            t_score = time.time()
            if STUB:
                PER = pd.concat([runs.candidate_frame(DATA, r, TIERS[r]) for r in REPOS], ignore_index=True)
                PER["score"] = runs.stub_scores(SEED, PER)
                say("stub model: scores come from a hash of (seed, repository, issue, function); no training")
            else:
                # ---- train
                CTX, EVAL_SEED = EXP["model"]["ctx"], EXP["model"]["eval_seed"]
                PRE = str(SCRATCH / "rt_pre" / (f"{DS['name']}_{INFO['view']}" + ("_smoke" if EXP["smoke"] else "")).replace(">=", "-ge-").replace("[", "-").replace("]", "").replace("+", "-"))
__PREPROCESS__
                TRAIN_ROWS = int(sum(len(pd.read_parquet(DATA / "relbench" / f"grepo-{r}" / "tasks" / "candidate-changed" / "train.parquet")) for r in TRAIN_REPOS))
                TOTAL_STEPS = EXP["model"]["steps"] or max(1, round(EXP["model"]["passes"] * TRAIN_ROWS / 256))
                EVAL_FREQ = min(40, max(1, TOTAL_STEPS // 2))
                PATIENCE = min(240, TOTAL_STEPS)
                TOKENS_PER_GPU = 2**17 if GPU_GB > 60 else 2**16 if GPU_GB > 30 else 2**15
                # RT's trainer saves and resumes here: this machine's disk (gone when the session ends), or the run folder on Drive
                OUT_ROOT = str((runs.run_dir(DRIVE, RUN_ID) if RESUME_ON_DRIVE else SCRATCH / "rt_ckpts" / RUN_ID) / "checkpoints")
                if RUN.get("train") is None:   # RT's own trainer: every arm without a `train:` block
__TRAIN__
                else:   # the arm's `train:` block (E01-E03): whole issues per step, rule_aware_rt/issue_training.py
__ISSUE_TRAIN__
                say(f"trained {TOTAL_STEPS} steps at context {CTX} in {TRAIN_MINUTES:.0f} minutes")
                runs.write_log(DRIVE, RUN_ID, "\n".join(LOG) + "\n")
                # ---- score
                t_score = time.time()
__SCORE_LOAD__
__SCORE_DEFS__
                frames = []
                for repo in REPOS:
                    frame = runs.candidate_frame(DATA, repo, TIERS[repo])
                    for split in sorted(set(frame.split)):
                        pred = predict({"score": tuned_model}, repo, split)
                        frames.append(frame[frame.split == split].merge(pred[["candidate_id", "score"]], on="candidate_id", validate="one_to_one"))
                PER = pd.concat(frames, ignore_index=True)
                say(f"selected checkpoint: step {BEST_STEP} of {TOTAL_STEPS}")
                if EXP["keep_checkpoint"] and not RESUME_ON_DRIVE:
                    say(runs.keep_checkpoint(DRIVE, RUN_ID, best_path))
                del tuned_model
                torch.cuda.empty_cache()
            # ---- save
            val = evaluation.issue_recalls(PER[(PER.tier == "familiar") & (PER.split == "val")])
            say(f"val Recall@K (direction only; report from notebook 05): "
                + ", ".join(f"R@{k} {val[f'R@{k}'].mean():.3f}" for k in (1, 5, 10)) + f" over {len(val)} issues")
            LOG.append(f"saved {RUN_ID}, status done")
            runs.save_run(DRIVE, RECORD, PER, log="\n".join(LOG) + "\n", train_minutes=round(TRAIN_MINUTES, 1),
                          score_minutes=round((time.time() - t_score) / 60, 1), best_step=BEST_STEP, steps=TOTAL_STEPS,
                          **ISSUE_EXTRA)
            print(f"saved {RUN_ID}, status done")
            if not STUB:
                print(runs.clear_checkpoints(DRIVE, RUN_ID, OUT_ROOT, keep=EXP["keep_checkpoint"]))   # about 2 GB a run, no longer needed
        except BaseException as err:   # also a manual interrupt: the run stays on the to-do list
            runs.fail_run(DRIVE, RECORD, f"{type(err).__name__}: {err}", log="\n".join(LOG) + "\n")
            raise
        finally:
            os.link = REAL_LINK   # else the next run's fragment would wrap its own wrapper and recurse forever
        try:   # the run is saved; the ledger is derived from the run folders, so a failure here loses nothing
            print(ledger.after_run(DRIVE, RUN_ID))
        except Exception as err:
            print(f"WARNING: {runs.LEDGER_FILE} not rebuilt ({type(err).__name__}: {err}). The run is saved; "
                  "on a laptop: python scripts/evaluate.py --ledger")
        STATE = runs.todo(EXP, GIT, DRIVE, SHARD, claim=CLAIM)
        print(STATE["line"])
""".replace("__PREPROCESS__", inside(PREPROCESS_BODY, 4)).replace("__TRAIN__", inside(EXP_TRAIN, 5))
     .replace("__ISSUE_TRAIN__", inside(ISSUE_TRAIN, 5))
     .replace("__SCORE_LOAD__", inside(SCORE_LOAD, 4)).replace("__SCORE_DEFS__", inside(EXP_SCORE_DEFS, 4)))

md(r"""
## What to report

- Pooled Recall@1, 5 and 10 for TF-IDF, zero-shot RT-J and fine-tuned RT-J, plus the split and per-repository tables. Fine-tuned RT-J is the plan's "plain RT" baseline for the milestone.
- The selected step and training minutes, which size the later runs (rule tables, rule attention, consistency loss, ablations).
- The ceiling: the shortlist holds only about half to two-thirds of the changed functions on the larger repositories, so no re-ranker of it can exceed that recall.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "accelerator": "GPU",
    "colab": {"gpuType": "L4", "provenance": []},
})
for i, c in enumerate(nb.cells):
    c.id = f"cell-{i:02d}"  # stable ids, so rebuilding gives a clean diff
nbf.write(nb, str(Path(__file__).resolve().parents[1] / "notebooks" / "04_rt_finetune.ipynb"))
print("written")
