# Experiment protocol: how every training run is split, trained, selected, compared and recorded

Owen, 2026-12-07. **Draft for the team to agree on.** The pipeline (`notes/pipeline.md`) says *where* runs and results live; this note says *how* a run is done so that any two runs can be compared and any result can be read without asking who ran it.
Agreed so far: checkpoints are chosen by validation Recall@10 (`select_by: val_r10`, now the default).

Everything here is a default.
An experiment may depart from a default only by saying so in its experiment file (section 7), and the departure is then part of what it tests.

## 0. Why now

- Our numbers so far come from runs with different budgets (480 and 960 steps), checkpoints chosen by AUROC, one seed each, and settings picked while looking at validation and test together.
- The six-repo validation set is 104 issues, 40 of them from poetry, and most issues tie between methods, so differences under about 0.04 Recall@10 cannot be detected.
- The familiar test split has been looked at many times (milestone, rule threshold, `rt_vs_baselines.md`). It can no longer support a final claim on its own.

## 1. Splits

### 1.1 Familiar repositories (the six we train on)

Per repository, issues are ordered by the time they were filed and split **80 / 10 / 10** into train, validation and test, as notebook 01 does today (kept, so old and new numbers stay comparable).

One change: a **purge**.
A training issue whose fix lands after the validation cut is removed from training, because its labels come from the future of validation issues (the `split-by-fix-time` item in TODO.md).
This changes the data, so it is a new dataset (`dev6p`), not an edit of `dev6`.
`dev6p` is not built yet; until it is, experiments use `dev6` and say so.
The build prints how many issues the purge removes per repository; if it is more than 5% anywhere, the team looks before using it.

| split | used for | never used for |
|---|---|---|
| train | fitting weights; mining rules (training fixes only) | anything measured |
| validation | choosing the checkpoint, early stopping, every hyperparameter and threshold | claims |
| familiar test | comparing arms during development (section 5), reported as "development" numbers | choosing anything |

### 1.2 Unseen repositories (the clean test, new)

Because the familiar test is no longer clean, final claims come from **unseen repositories**: repositories we never train on, never mine rules on and never tune on (the `unseen` tier the pipeline already supports, and the transfer claim the proposal makes).

- **How many:** 4 to 6, chosen before any run is evaluated on them, and written in `configs/repos.yaml`.
- **Which:** GREPO Python repositories with one snapshot shard, under 500 MB, at least 80 labelled issues, and no shared code with the six familiar ones; choose by these criteria, not by how well anything scores on them.
- **Which issues:** the later 50% by filing time of each unseen repository; the earlier issues exist in its tables as history (code, links, co-change) but their labels are never used for training or rules.
- **When they are opened:** once per final configuration, through the confirmation step (section 6). Every opening is logged.

Unseen repositories also add test issues, which is the only cheap way to make small differences detectable.

### 1.3 Candidates

Evaluation ranks **every non-test function that exists when the issue is filed**, with nothing cut in preprocessing.
A model that cannot afford the full set (RT) reranks a shortlist, and the shortlist recipe is part of the dataset's name and fingerprint; it is a cost setting of that model, never a filter on what is evaluated.
Recall@K always divides by all of an issue's changed functions, so a function the shortlist misses counts as a miss (as `rule_aware_rt/metrics.py` already does).
For RT, the shortlist size is the smallest N whose coverage on **training** issues is within 0.01 of the full set.

## 2. Training, the fixed recipe

| setting | default | why |
|---|---|---|
| budget | in **passes over the training issues**, not steps; the same for every arm of an experiment | steps mean different things for 4 and 6 repositories and for notebooks 04 and 06 |
| maximum passes | set once per model by a calibration experiment (section 8), then fixed | |
| validation check | every 1/4 pass | |
| checkpoint selection | best **validation Recall@10, micro over issues**; a tie goes to the earlier check (`select_by: val_r10`, `runs.select_check`) | the metric we report; AUROC disagreed with it on jupyter-ai |
| weights scored | the weight average (SWA) at the selected check, as notebook 06 does | |
| early stopping | notebook 06: stop after 2 passes without a validation improvement. Notebook 04: none, the whole budget runs, because RT's trainer can only stop early by AUROC | |
| under-training flag | if the best check is the last one, the run is flagged `best_at_end` (in `run.json` and `results/master/`) and the budget is raised for **all** arms before the result is read | the rules run in notebook 04 peaked at its last step |
| optimizer and RT recipe | as notebook 04 and `issue_training.py` run it (Muon + AdamW, clipping, pull toward RT-J, SWA, constant learning rate) | |
| seeds | **3** per arm: 0, 1, 2. The seed sets initial sampling order and context sampling. Scoring uses `eval_seed: 0` | one run cannot separate differences under about 0.05 |
| loss | `PLAIN_RT` (BCE) until the loss experiment decides between `bce` and `bce+listwise`; the winner becomes the default for every later arm | |

### Hyperparameters

- A hyperparameter is tuned only on validation, with a grid declared in the experiment file before it runs.
- **The baseline arm gets the same tuning budget as the new arm.** A new method tuned against an untuned baseline does not count.
- Rule thresholds, loss weights and fusion weights are hyperparameters.

## 3. One question per experiment

Each experiment changes **one factor** against a `baseline_arm` and holds everything else fixed: dataset, budget, recipe, seeds and evaluation.
If two things change, it is two experiments.

## 4. Metrics

- **Primary:** Recall@10, micro over issues (every issue counts once).
- **Always shown next to it:** Recall@1 and @5; macro over repositories (each repository counts once, so poetry's 40% of issues cannot decide alone); a per-repository table; the shortlist ceiling for shortlist models.
- Per-issue recall is **averaged over the 3 seeds first**, and paired tests are run on those averages.

## 5. Decision rule (written before the run)

On the comparison set (validation during development; familiar test for development claims after merging; unseen test for final claims):

- **"A beats B"** only if the 95% bootstrap interval (10,000 resamples of issues) of the paired difference in primary Recall@10 excludes 0 **and** A is ahead in at least 2 of the 3 seeds taken one at a time.
- **"B beats A"** by the same rule in the other direction.
- Otherwise **"no detectable difference"**, reported with the interval and the smallest difference the set could have detected. Never "A trails B" when the interval contains 0.
- Each experiment names **one** primary comparison. Every other comparison it reports is exploratory and says so.

## 6. What may be seen when

| numbers | seen when | the pipeline today |
|---|---|---|
| validation | always | yes (`DEV` banner) |
| familiar test | every run's commit is on main | yes (`CONFIRM` banner) |
| unseen test | only through `evaluate.py --confirm <experiment>`, which writes a line to `results/confirmations.csv` (experiment, arms, commit, date); a second opening of the same experiment is printed as a warning | **to add** |

A setting chosen after looking at familiar or unseen test numbers must say so in the experiment's `outcome`.

## 7. The experiment file

The pipeline's `experiments/<name>.yaml` gains four required fields, filled in **before** the first run, so the file states the question and how it will be answered:

```yaml
question: Does the listwise term improve ranking over BCE alone?
factor: task loss (bce vs bce+listwise); everything else as the protocol defaults
hypothesis: bce+listwise > bce on validation Recall@10, because Recall@K ranks candidates against each other
decision: adopt bce+listwise as the default loss if it beats bce by section 5; otherwise keep bce
dataset: dev6            # dev6p once it is built
model: {init: rt-j, train: true, trainer: issue, ctx: 1024, passes: 4, select_by: val_r10, eval_seed: 0}
grid:
  arm:
    bce: {view: {tables: plain}, loss: PLAIN_RT}
    listwise: {view: {tables: plain}, loss: {base: PLAIN_RT, task_loss: bce+listwise}}
  seed: [0, 1, 2]
baseline_arm: bce
outcome:   # after evaluation: the decision taken, the numbers, and anything that departed from the protocol
```

Files are never edited once a run exists; a changed plan is a new file (as the pipeline already requires).

## 8. Order of experiments

1. **Calibration** (no comparison): the plain arm, one seed, with a generous budget, to fix each model's maximum passes from where validation stops improving. Notebook 06 must also land near notebook 04's plain RT (0.442 on dev4) here.
2. **Loss:** `bce` vs `bce+listwise` (the example above). The winner becomes the default.
3. Every later experiment (rules, shortlist, fusion, the graph reranker, new rule families) uses the defaults fixed by 1 and 2.

## 9. Tracking

- **Source of truth:** `results/master/<run_id>.csv` in git, one file per run, written by `evaluate.py --write-master` (exists).
- **The team sheet** is generated from those files by a script, never typed by hand: one row per run (run id, experiment, arm, seed, commit, dataset and fingerprint, shortlist recipe, budget, selected check, `best_at_end`, validation R@1/5/10 micro and macro, status) and one row per experiment (question, decision rule, verdict, interval, link to its file).
- An experiment's verdict is written into its `outcome` field and the sheet in the same pull request that adds its master files.

## 10. What the code needs

| change | where |
|---|---|
| ~~`select_by: val_r10` switched on, with the tie rule and the `best_at_end` flag~~ done: notebook 04 keeps every check and selects after training; needs its Colab smoke test (`experiments/smoke_r10.yaml`) | `rule_aware_rt/runs.py`, `scripts/build_04_finetune.py` |
| notebook 06 runs from experiment files (`trainer: issue`, `loss:` per arm) and writes run folders | `scripts/build_06_issue_train.py`, `runs.py` |
| required `question`, `factor`, `hypothesis`, `decision` fields | `runs.load_experiment` |
| seed-averaged paired test and the section 5 verdict | `rule_aware_rt/evaluation.py` (reusing `metrics.paired_comparison`) |
| unseen tier: `configs/repos.yaml`, later-50% issues, `--confirm` and its log | `runs.py`, `evaluation.py`, `scripts/evaluate.py`, `scripts/build_data.py` |
| the purge and the full candidate set as dataset settings | notebook 01, `scripts/build_data.py` |
| the sheet export | `scripts/export_sheet.py` |

Each change comes with tests first, as the rest of `rule_aware_rt/` does.

## 11. For the team to decide

1. The unseen repositories (section 1.2): which 4 to 6.
2. Whether the familiar test may also back a claim if the unseen test agrees, or stays development only.
3. The GPU budget: 3 seeds × 2 arms × the calibrated passes, per experiment.
