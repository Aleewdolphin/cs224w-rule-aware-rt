# E01 / E02 / E03: training on whole issues (round R3)

Branch `exp/e01-e03-issue-loss` (from aa81db4). Experiment files: `experiments/e01_e03_issue_loss.yaml` (the wave),
`experiments/e01_e03_smoke.yaml` (plumbing), `experiments/e01_probe.yaml` (speed). Baseline: R0 (plain RT, dev6).

## What each experiment asks

| Sheet row | Arm | Question |
|---|---|---|
| E01 | `issue_bce` | Does the new loop (each step = all candidates of a few whole issues) with plain BCE land near R0 (val Recall@10 0.407 seed 0, 0.396 mean of 3 seeds)? If not, nothing trained in this loop compares with R0. |
| E02 | `issue_listwise` | Does adding a listwise loss (softmax over one issue's candidates) to BCE raise Recall@10? Compared with `issue_bce`. |
| E03 | `issue_count`, `issue_listwise_count` | Does the count loss (weight 0.1: "a fix changes 1 to 10 shortlisted functions", no rules) help, on BCE and on BCE + listwise? Compared with `issue_bce` (and `issue_listwise`). |

The sheet rows still say dev4 and "W4": both are stale. R0 is on dev6 and W4 does not exist yet, so every arm uses
R0's setup (dev6, plain tables, context 1024, 960 steps). Seeds 0 and 1 (the sheet asks 3 for E02/E03): a screen.

## What changes

- `rule_aware_rt/runs.py`: an optional per-arm block `train: {loop: issue, task_loss: bce|bce+listwise, count_weight: w}`,
  checked on the laptop (it must build a `losses.LossConfig`). It enters the grid, the run and run.json only for arms
  that have it, so every older experiment file keeps its config hash and view labels (pinned in `tests/test_runs.py`).
- `scripts/build_04_finetune.py` (notebook 04, experiment mode): `if RUN.get("train") is None:` runs the `rt.train`
  call exactly as before (same text, one indent deeper; checked); `else` trains with `rule_aware_rt/issue_training.py`.
  Data, scoring (`predict()` with eval_seed 0), `per_candidate.parquet`, `run.json`, ledger: shared and unchanged.
- `rule_aware_rt/issue_training.py`: selection by validation AUROC (`select_metric="val_auroc"`, as RT's evaluator:
  AUROC per repository, then the mean); the step's loss computed on the issues as one **PyG graph batch**
  (`issue_batch_loss`: per-issue BCE with `torch_geometric.utils.scatter(..., batch, reduce="mean")`, listwise as
  `-log scatter(torch_geometric.utils.softmax(logits, batch) * labels, batch)`: the per-group softmax GAT uses over a
  node's neighbours, here over an issue's candidates); forward passes pack several issues of one repository into one
  chunk (fewer padded passes); the training scorer reuses pass 1's sampled contexts in pass 2 (`cache_batches`).

## Fairness and leakage

- **Budget rule: the same number of gradient updates as R0 (960) and about the same candidates per update.** A step
  takes whole issues until it holds 176 candidates; on dev6's training issues (about 123 candidates each) that gives a
  mean of about 256 per step, RT's batch (measured on the pod: 250-259 per step for seeds 0 and 1). A fill of 256, as
  the plan had, would give about 321 per step, 25% more data than R0. run.json records `issue_training`: the fill,
  steps trained, candidates seen and the mean per step.
- Same selection as R0: the weight average (SWA, momentum 0.9999), validation AUROC every 40 steps, patience 240, the
  validation contexts of RT's evaluator in R0 (local context 256, BFS width 32, latest first, context seed 1). Same
  optimizer recipe (Muon + AdamW, lr 5e-4, delta pull to RT-J's weights read from RT-J's own file, clipping 1.0).
- Only the train split of familiar repositories is trained on, only their validation split is read during training
  (`ISSUES = {"train", "val"}`; the evaluation scorer is built on `["val"]`). The test split is read only by the shared
  scoring step after selection, exactly as in every R0 run, and only into `per_candidate.parquet`. run.json and the
  log carry validation numbers only. Nobody looks at test; no `--test`.
- Count-loss settings (1 to 10 functions, confidence 0.87) are the preset from training issues, not tuned on validation.
- What still differs from R0 on purpose (this is what E01 measures): whole-issue batches, the loss averaged per issue
  then over issues, AUROC selection by our code rather than RT's evaluator (same definition).

## Commands (on a pod, after checking out the bundle's head; `run_shard.sh` runs notebook 04)

    bash run_shard.sh repo_2link e01_e03_smoke 0/1          # both smoke runs (or 0/2 and 1/2 on two pods)
    bash run_shard.sh repo_2link e01_probe 0/1              # 40 steps on dev6: minutes per step
    bash run_shard.sh repo_2link e01_e03_issue_loss k/8     # k = 0..7, one run per pod

Then `python scripts/evaluate.py` over the run folders; compare arms with `issue_bce`, and `issue_bce` with R0.

## G0: RT's API, checked on a pod (CPU only, RT 1.11.0, torch 2.8.0, torch_geometric 2.8.1)

Read in `/usr/local/lib/python3.12/dist-packages/rt`: `RustlerDataset(**kwargs)` takes exactly the keywords the
adapter passes; `process_batch(tup, d_text)`; `Sampler.batch_for_nodes_py(node_idxs, dataset_idx, ctx_size)`; the
model's `forward(batch, return_embeddings)` returns `(loss, yhat_dict, losses, sorted_is_targets)` and `predict()`
reads logits exactly as `RTScorer` does; `Muon(..., adjust_lr_fn="match_rms_adamw", compile=...)`; `SwaState` is the
formula `WeightAverage` copies; `get_tasks(pre_dir, pairs, splits)`; selection is `max` of the per-task AUROC mean;
no dropout anywhere in RT. On real dev6 data (read only, a finished run's preprocessing), on CPU: the sampler gives
identical batches for the same rows and context seed (also after a rebuild) and different ones for a new seed; every
validation row of all six repositories is served on its node with its label (5 s); RT-J's forward gives one float
logit per row; RT-J's weight file is bf16 and its names match the model's; `best_clf.safetensors` written as the
notebook writes it (`save_model` with its step, RT-J's `config.json` beside it) loads back through `from_pretrained`
with identical weights and step.

## Not verified (needs the GPU smoke and probe)

- Backward through RT-J on a GPU in this loop, torch.compile with several chunk sizes (cache limit raised to 32),
  pass 2 reproducing pass 1 within tolerance on bf16 kernels, memory at 128 contexts of 1024 cells with a graph.
- Speed. Expected about 1.4x R0's training time per step (one extra forward without a graph, sampling on the main
  thread, some padding) plus R0's scoring time; the probe gives the real number.
