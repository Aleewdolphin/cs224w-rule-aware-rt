import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Fine-tuning RT-J on GREPO: plain RT (rules off)

**CS224W project: Rule-Aware Relational Transformers for Repository-Level Issue Localization**

`02_rt_colab.ipynb` ran RT-J with no training. On our four repositories it reached Recall@10 of 0.034, below the TF-IDF ranking of the same shortlist (0.086), while its RelBench quickstart matched the published AUROC (0.8255 against 0.826). So the setup is right and the pretrained model does not transfer to code without training.

This notebook trains RT-J on the training issues of all four repositories at once (one model for the four repositories), selects the checkpoint by validation AUROC, and scores Recall@1, 5 and 10 on validation and test next to zero-shot RT-J and TF-IDF on the same shortlist. This is the "plain RT" baseline of the project plan: no rule tables, no rule attention, no consistency loss.

**Recipe.** RT's own fine-tuning recipe (`examples/finetune` in the RT repository): warm start from RT-J, train an additive delta pulled back toward the pretrained weights, the Muon optimizer at learning rate 5e-4, batches of 256 labelled rows, and a running average of the weights (SWA) that is used for selection. We shorten it to fit a Colab session: a fixed step budget instead of 50,000 steps, one context size (1024 cells), and no refit on train plus validation before test.

**Before you run**

1. *Runtime -> Change runtime type -> **L4** GPU* (or A100). Same as `02_rt_colab.ipynb`.
2. Have `grepo_relbench.zip` ready (from `colab_upload/`). Set `USE_DRIVE = True` in section 2 to read it from `MyDrive/cs224w/grepo_relbench.zip`; that also saves checkpoints to Drive, so a disconnected session resumes where it stopped.
3. *Runtime -> Run all.* Expect about 1 to 1.5 hours on an L4 and about half that on an A100 (setup about 10 minutes, training most of the rest, scoring about 10 minutes).
""")

md("## 1. Setup")

code(r"""
!nvidia-smi --query-gpu=name,memory.total --format=csv
%pip install -q relational-transformer "relbench>=3"
""")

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
from sklearn.metrics import roc_auc_score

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
""")

md("## 2. Data")

code(r"""
DATA = Path("/content/data")
ZIP = Path("grepo_relbench.zip")
USE_DRIVE = False  # True: read the zip from Google Drive and keep checkpoints there

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ZIP = Path("/content/drive/MyDrive/cs224w/grepo_relbench.zip")
    OUT_ROOT = "/content/drive/MyDrive/cs224w/rt_ckpts"
else:
    OUT_ROOT = "/content/rt_ckpts"
    if not ZIP.exists():
        from google.colab import files
        ZIP = Path(next(iter(files.upload())))
zipfile.ZipFile(ZIP).extractall(DATA)
REPOS = sorted(p.name.removeprefix("grepo-") for p in (DATA / "relbench").iterdir() if p.is_dir())
sizes = pd.DataFrame({
    s: {r: len(pd.read_parquet(DATA / "relbench" / f"grepo-{r}" / "tasks" / "candidate-changed" / f"{s}.parquet")) for r in REPOS}
    for s in ("train", "val", "test")
})
display(sizes)
TRAIN_ROWS = int(sizes["train"].sum())
""")

md(r"""
## 3. Preprocess for RT

Same as `02_rt_colab.ipynb`: RT's on-disk format plus `all-MiniLM-L12-v2` embeddings of every text cell. About a minute per repository.
""")

code(r"""
PRE = "/content/rt_pre"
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
## 4. Fine-tune

One model on the `candidate-changed` task of all four repositories. Every context RT samples holds only rows dated strictly before the row being predicted, so a candidate never sees the labels of its own issue's other candidates.

`TOTAL_STEPS` sets the budget: 160 steps is about one pass over the training candidates. Validation AUROC is computed every `EVAL_FREQ` steps, the best checkpoint is kept, and training stops early once validation has not improved for `PATIENCE` steps.

The per-step loss goes only to Weights & Biases, which is off, so the cell is quiet while it trains. Progress shows as `time_to_first_step` (after compiling, a few minutes), `resume_saved_at_step` every 10 minutes, and `saved: best_clf` whenever validation improves. If a session disconnects with `USE_DRIVE = True`, rerunning the notebook resumes from the last saved step.
""")

code(r"""
CTX = 1024
TOTAL_STEPS = 480   # about 3 passes over the training candidates
EVAL_FREQ = 40
PATIENCE = 160
TOKENS_PER_GPU = 2**17 if GPU_GB > 60 else 2**16 if GPU_GB > 30 else 2**15
RUN_ID = f"rt-j-grepo4-ctx{CTX}-steps{TOTAL_STEPS}"
TASKS = [(f"grepo-{r}", "candidate-changed") for r in REPOS]
print(f"{TRAIN_ROWS:,} training candidates, batch 256, {TRAIN_ROWS / 256:.0f} steps per pass; "
      f"{TOTAL_STEPS} steps is {TOTAL_STEPS * 256 / TRAIN_ROWS:.1f} passes. {TOKENS_PER_GPU // CTX} rows per micro-batch.")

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
""")

md(r"""
## 5. Score: fine-tuned against zero-shot RT-J and TF-IDF

All three rank the same shortlist. **Recall@K** for an issue is the number of its changed functions in the top K divided by **all** of its changed functions, including those the shortlist missed, as in `01_grepo_pipeline.ipynb` and `02_rt_colab.ipynb`. Zero-shot RT-J is rescored here at the same context size, so the two RT rows differ only in training.
""")

code(r"""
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
        orders = {m: g.sort_values([m, "text_rank"], ascending=[False, True]) for m in methods}
        orders["TF-IDF text match"] = g.sort_values("text_rank")
        for method, order in orders.items():
            rows.append({"repo": repo, "split": split, "issue_id": issue_id, "method": method,
                         **{f"R@{k}": order.changed.values[:k].sum() / gold.n_gold[issue_id] for k in (1, 5, 10)}})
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
""")

code(r"""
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

tag = f"ctx{CTX}_steps{TOTAL_STEPS}"
results.to_csv(f"rt_finetune_{tag}.csv", index=False)
pd.DataFrame(aucs).assign(best_step=BEST_STEP, train_minutes=round(TRAIN_MINUTES)).to_csv(f"rt_finetune_auroc_{tag}.csv", index=False)
print(f"saved rt_finetune_{tag}.csv and rt_finetune_auroc_{tag}.csv (download from the Files panel on the left)")
""")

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
nbf.write(nb, "notebooks/03_rt_finetune_colab.ipynb")
print("written")
