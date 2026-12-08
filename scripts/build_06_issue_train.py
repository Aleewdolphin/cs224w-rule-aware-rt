"""Build notebooks/06_rt_issue_train.ipynb: fine-tune RT-J with the training step that scores whole issues.

Edit this script, not the notebook, then run `python scripts/build_06_issue_train.py`. The training loop
itself is rule_aware_rt/issue_training.py (tested in tests/test_issue_training.py); the notebook only wires
it to Colab, Drive and RT.
"""

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sync_colab_package import TRAINING_FILES, package_cell_source  # noqa: E402

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# Fine-tuning RT-J on whole issues: the semantic-loss experiments

**CS224W project: Rule-Aware Relational Transformers for Repository-Level Issue Localization**

Notebook 04 fine-tunes RT-J with RT's own training loop, which samples candidate rows one at a time. The listwise loss, the count loss and the rule loss in `rule_aware_rt/losses.py` all need every candidate of an issue at once, so this notebook trains with `rule_aware_rt/issue_training.py` instead: each step takes whole issues (about 256 candidates, notebook 04's batch size), computes the loss per issue, and keeps RT's fine-tuning recipe (Muon, delta fine-tuning toward RT-J, the weight average that is scored). The checkpoint is chosen by **validation Recall@10**, not AUROC.

One run per (export, loss) pair; the four rows of the experiment table:

| run | `VARIANT` | `LOSS` | role |
|---|---|---|---|
| fine-tuned RT, no rules | `"plain"` | `"PLAIN_RT"` | **the baseline**, retrained in this loop so every row shares it |
| + semantic loss, still no rules | `"plain"` | `"RT_NO_RULES"` | what the count loss adds without rules |
| + rule tables | `"rules"` | `"PLAIN_RT"` | rule tables only |
| + rule tables + consistency loss | `"rules"` | `"RT_WITH_RULES"` | full model (without rule attention) |

**Sanity check first:** the `PLAIN_RT` run here should land near notebook 04's plain RT (pooled Recall@10 0.442 on the 111 validation and test issues, one run). If it is clearly worse, the loop differs from RT's in something that matters; find out before reading anything into the other rows. Known differences, all deliberate, are listed at the top of `rule_aware_rt/issue_training.py`.

**Before you run**

1. *Runtime -> Change runtime type -> **A100** GPU* (or L4, about twice as slow).
2. Set `VARIANT`, `LOSS` and `SEED` in section 2. With `USE_DRIVE = True` the zip is read from `MyDrive/CS224W/ProjectFiles/` and the run is kept in `MyDrive/CS224W/issue_runs/<run id>/`, so a disconnected session resumes where it stopped (the last validation step).
3. *Runtime -> Run all.* Each step runs the model on its candidates twice (once to get the loss, once to backpropagate it chunk by chunk), so expect about 4/3 of notebook 04's training time at the same step count.
""")

md("## 1. Setup")

code(r"""
!nvidia-smi --query-gpu=name,memory.total --format=csv
%pip install -q relational-transformer "relbench>=3"
""")

cells.append(nbf.v4.new_code_cell(package_cell_source(TRAINING_FILES)))  # Recall@K, losses, the issue loop

code(r"""
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rule_aware_rt import issue_training as it
from rule_aware_rt import losses

assert torch.cuda.is_available(), "no GPU: Runtime -> Change runtime type -> A100 or L4"
assert torch.cuda.get_device_capability()[0] >= 8, (
    f"{torch.cuda.get_device_name()} predates Ampere. RT's bf16 attention needs an L4, A100 or newer"
)
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"GPU: {torch.cuda.get_device_name(0)}, {GPU_GB:.0f} GB")

from rt import RelationalTransformer

BASE_CKPT = "stanford-star/rt-j"
base_model = RelationalTransformer.from_pretrained(BASE_CKPT, device="cuda").to(torch.bfloat16)
cfg = base_model.config
BASE_STATE = {n: p.detach().clone() for n, p in base_model.named_parameters()}
print(f"RT-J: {sum(p.numel() for p in base_model.parameters()) / 1e6:.1f}M parameters, text embedder {cfg['embedder']}")
""")

md("## 2. Data and run settings")

code(r"""
DATA = Path("/content/data")
VARIANT = "plain"     # "plain" (notebook 01's export) or "rules" (with notebook 03's rules and rule_links)
LOSS = "PLAIN_RT"     # "PLAIN_RT", "RT_NO_RULES" or "RT_WITH_RULES" (rule_aware_rt/losses.py)
SEED = 0              # issue order; run 2-3 seeds per row before comparing rows
USE_DRIVE = True      # True: read the zip from the team Drive folder and keep the run there

LOSS_CONFIG = getattr(losses, LOSS)
assert not LOSS_CONFIG.uses_rules or VARIANT == "rules", f"{LOSS} uses rule links: set VARIANT = 'rules'"
ZIP_NAME = {"plain": "grepo_relbench_plain.zip", "rules": "grepo_relbench.zip"}[VARIANT]
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ZIP = Path("/content/drive/MyDrive/CS224W/ProjectFiles") / ZIP_NAME
    RUNS = Path("/content/drive/MyDrive/CS224W/issue_runs")
else:
    RUNS = Path("/content/issue_runs")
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
print(f"variant {VARIANT}, loss {LOSS}: {ZIP.name}, repositories {REPOS}")
print(LOSS_CONFIG)
""")

md(r"""
## 3. Preprocess for RT

Same as notebooks 02 and 04: RT's on-disk format plus `all-MiniLM-L12-v2` embeddings of every text cell, about a minute per repository. The folder is named after the variant, because Colab's disk survives "Restart session" and a folder from the other export would otherwise be reused.
""")

code(r"""
PRE = f"/content/rt_pre_{VARIANT}"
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
""")

md(r"""
## 4. Issues, scorers and the preflight

Each issue's candidates in `candidate_id` order, with RT's row index, labels, `n_gold` (all changed functions, including those the shortlist missed), TF-IDF rank and, for `RT_WITH_RULES`, the rule links.

Two samplers, both RT's own: training uses notebook 04's training settings (a random context size, BFS width and recency preference per candidate) and a new context seed every pass; scoring uses notebook 04's evaluation settings and a fixed seed.

**Preflight.** RT's sampler silently swaps a row whose context fails to build for another row, which would pair one candidate's label with another's logit. Every batch is checked (each row on the requested node, with the export's label); the preflight runs that check over every validation and test issue and a sample of training issues before any GPU time is spent.
""")

code(r"""
CTX = 1024
TOKENS_PER_GPU = 2**17 if GPU_GB > 60 else 2**16 if GPU_GB > 30 else 2**15   # notebook 04's micro-batch
CHUNK = TOKENS_PER_GPU // CTX       # contexts per forward pass, with gradients

ISSUES = {s: [] for s in ("train", "val", "test")}
for r in REPOS:
    for s in ISSUES:
        ISSUES[s] += it.load_issues(DATA / "relbench" / f"grepo-{r}", r, s, it.rt_node_offset(PRE, r, s), loss=LOSS_CONFIG)
sizes = pd.DataFrame({s: {"issues": len(v), "candidates": sum(i.n for i in v), "largest issue": max(i.n for i in v)}
                      for s, v in ISSUES.items()})
display(sizes)
if LOSS_CONFIG.uses_rules:
    n_links = [len(i.rule_links[0]) for i in ISSUES["train"]]
    print(f"rule links per training issue after filtering: median {np.median(n_links):.0f}, max {max(n_links)}")

common = dict(embedder=cfg["embedder"], d_text=cfg["d_text"], ctx_size=CTX, walk_length=20, chunk_cap=CHUNK,
              device="cuda", timeout_per_item=10.0)
train_scorer = it.RTScorer(PRE, REPOS, ["train"], local_ctx_size_list=[128, 256, 512, 1024],
                           bfs_width_list=[16, 64, 256], prefer_latest_list=[False, True], num_walks=1_000,
                           context_seed=SEED, vary_context=True, **common)
eval_scorer = it.RTScorer(PRE, REPOS, ["val", "test"], local_ctx_size_list=[256], bfs_width_list=[32],
                          prefer_latest_list=[True], num_walks=10_000, context_seed=0, vary_context=False, **common)
train_scorer.expect(ISSUES["train"])
eval_scorer.expect(ISSUES["val"] + ISSUES["test"])

t0 = time.time()
rng = np.random.default_rng(0)
sample = [ISSUES["train"][k] for k in rng.choice(len(ISSUES["train"]), size=min(50, len(ISSUES["train"])), replace=False)]
for scorer, group in [(train_scorer, sample), (eval_scorer, ISSUES["val"] + ISSUES["test"])]:
    for issue in group:
        for start in range(0, issue.n, CHUNK):
            scorer.batch(issue.repo, issue.split, issue.node_idxs[start:start + CHUNK], context=0)
print(f"preflight passed: {len(sample)} training and {len(ISSUES['val']) + len(ISSUES['test'])} validation/test "
      f"issues, every row on its node with its label ({time.time() - t0:.0f}s)")
""")

md(r"""
## 5. Fine-tune on whole issues

`TOTAL_STEPS = 480` matches notebook 04's plain baseline (about 2.8 passes at 256 candidates per step). Validation Recall@10 of the weight average is computed every `EVAL_EVERY` steps; the best is kept in `best.pt` and training stops once validation has not improved for `PATIENCE` steps. Each validation step also saves the run, so rerunning the notebook after a disconnect resumes there; a finished run is not retrained.
""")

code(r"""
TOTAL_STEPS = 480
SETTINGS = it.TrainSettings(
    loss=LOSS_CONFIG, total_steps=TOTAL_STEPS, candidates_per_step=256, chunk_size=CHUNK, eval_every=40,
    patience=240, lr=5e-4, wd=0.1, grad_norm_max=1.0, swa_momentum=0.9999, optimizer="muon",
    select_weights="swa", seed=SEED,
)
RUN_ID = f"issue-{VARIANT}-{LOSS}-grepo{len(REPOS)}-ctx{CTX}-steps{TOTAL_STEPS}-s{SEED}"
RUN_DIR = RUNS / RUN_ID
print(f"run {RUN_ID}: {sum(i.n for i in ISSUES['train']):,} training candidates, {CHUNK} contexts per chunk")

torch._dynamo.config.cache_size_limit = 32   # a few padded chunk sizes, in training and scoring
net = RelationalTransformer.from_pretrained(BASE_CKPT, device="cuda", compile=True).to(torch.bfloat16)
eval_net = RelationalTransformer.from_pretrained(BASE_CKPT, device="cuda", compile=True).to(torch.bfloat16)

t0 = time.time()
RESULT = it.train_on_issues(
    net=net, eval_net=eval_net, train_score=train_scorer, eval_score=eval_scorer,
    train_issues=ISSUES["train"], val_issues=ISSUES["val"], settings=SETTINGS, out_dir=RUN_DIR,
    base_state=BASE_STATE,
)
TRAIN_MINUTES = (time.time() - t0) / 60
print(f"best validation Recall@10 {RESULT.best_metric:.3f} at step {RESULT.best_step}; "
      f"{'stopped early; ' if RESULT.stopped_early else ''}{TRAIN_MINUTES:.0f} minutes in this session")
display(RESULT.history.dropna(subset=["val_R@10"]).round(4))
""")

md(r"""
## 6. Score: validation and test

The selected weights against TF-IDF on the same shortlist. Recall@K divides by **all** of an issue's changed functions, including those the shortlist missed. Test is scored once, here, after selection on validation.

Outputs, in `RUN_DIR` and the Files panel:
- `rt_issue_<run id>.csv`: Recall@1/5/10 per issue and method, in notebook 04's format (`repo, split, issue_id, method, R@1, R@5, R@10`), so `scripts/compare_rt_baselines.py` and `paired_comparison` can read it.
- `per_candidate_<run id>.parquet`: every candidate's score and label, so any other metric can be computed later without the GPU.
""")

code(r"""
eval_net.load_state_dict(torch.load(RUN_DIR / "best.pt", weights_only=True))
eval_net.eval()
EVAL = ISSUES["val"] + ISSUES["test"]
scores = it.score_issues(eval_net, eval_scorer, EVAL, CHUNK, context=0)
method = f"RT-J issue loop, {LOSS}"
rt_rows = it.issue_recalls(EVAL, scores).assign(method=method)
tfidf_rows = it.issue_recalls(EVAL, [-i.tiebreak.astype(float) for i in EVAL]).assign(method="TF-IDF text match")
results = pd.concat([tfidf_rows, rt_rows], ignore_index=True)[["repo", "split", "issue_id", "method", "R@1", "R@5", "R@10"]]
per_candidate = it.per_candidate_frame(EVAL, scores)

pooled = results.groupby("method")[["R@1", "R@5", "R@10"]].mean().round(3)
pooled.insert(0, "issues", results.groupby("method").size())
print(f"Pooled over validation and test, {len(REPOS)} repositories, {VARIANT} export, loss {LOSS}, "
      f"step {RESULT.best_step}:")
display(pooled)
display(results.groupby(["split", "method"])[["R@1", "R@5", "R@10"]].mean().round(3))
print("Recall@10 by repository and split:")
display(results.pivot_table(index=["repo", "split"], columns="method", values="R@10").round(3))

for out in [Path(".")] + ([RUN_DIR] if USE_DRIVE else []):   # Colab's own disk is wiped when the session ends
    results.to_csv(out / f"rt_issue_{RUN_ID}.csv", index=False)
    per_candidate.to_parquet(out / f"per_candidate_{RUN_ID}.parquet", index=False)
print(f"saved rt_issue_{RUN_ID}.csv and per_candidate_{RUN_ID}.parquet"
      + (f" (also in Drive at {RUN_DIR})" if USE_DRIVE else ""))
""")

md(r"""
## What to report

- Pooled Recall@1, 5 and 10 against TF-IDF, the split and per-repository tables, the selected step and the training time.
- For `PLAIN_RT`: the comparison with notebook 04's plain RT (0.442). This is the check that the loop is sound.
- Rows against the baseline with `rule_aware_rt.metrics.paired_comparison` on the per-issue Recall@10 in `rt_issue_<run id>.csv`, ideally over 2-3 seeds per row (`SEED`): the evaluation set is small (111 issues), so differences under about 0.05 cannot be told apart from one run each.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "accelerator": "GPU",
    "colab": {"gpuType": "A100", "provenance": []},
})
for i, c in enumerate(nb.cells):
    c.id = f"cell-{i:02d}"  # stable ids, so rebuilding gives a clean diff
nbf.write(nb, "notebooks/06_rt_issue_train.ipynb")
print("written")
