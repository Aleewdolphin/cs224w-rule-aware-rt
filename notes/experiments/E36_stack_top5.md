# E36: the five best changes of Dec 10 in one run (round R3)

## Question

Each of five changes, tried alone on Dec 10, moved validation Recall@10 up a little against R0 (plain RT, dev6, 0.407
seed 0, 0.396 over 3 seeds), most of them inside the noise. Do they add up when one model gets all five?

## What is combined

| # | Experiment | What changes | Setting in the experiment file | Input branch, commit |
|---|---|---|---|---|
| 1 | E01 | training on whole issues, standard loss | `train: {loop: issue, task_loss: bce}` | exp/e01-e03-issue-loss, 8621052 |
| 2 | E15 | one more link table, `shared_state` (A writes `self.x`, B reads it) | `extra_links: [shared_state]` | exp/e14-e15-links, 8cefde0 |
| 3 | E14 | the link from a version to its previous version is taken away | `drop_links: [previous_version]` | exp/e14-e15-links, 8cefde0 |
| 4 | E16 | `emb_score`, `emb_rank` on each candidate (MiniLM cosine, issue text and function code) | `emb_column: true` | exp/e16-embedding, 6cdc302 |
| 5 | E11 | `anchor_hops`, `anchor_same_file`, `anchor_best_neighbour` on each candidate | `anchor_columns: true` | exp/e11-e18-columns, 88d8eb2 |

Branch `exp/stack-top5` starts at 8621052 and merges the other three branches with real merge commits (4a19b00,
d3304b1, 4fdad6a). The merges conflicted only in `rule_aware_rt/runs.py` and `scripts/sync_colab_package.py`; both
were resolved as the union. All four data changes compose: none replaces what another one writes.

## The two files

- `experiments/stack_top5_1440.yaml`, the MAIN run: arm `stack5` (all five), 1,440 updates, seeds 0, 1, 2.
  The 1.5x training length (1,440 updates) is Abe's intuition, not a tuned value: the issue-level runs were still
  improving at 960 updates. It means this run is not like-for-like with R0's 960 updates.
- `experiments/stack_top5.yaml`, the fallback at 960 updates: arms `stack5` (all five) and `stack4_data` (changes
  2 to 5 with RT's own per-candidate trainer, no `train:` block), seeds 0, 1, 2.

Everything else is R0's recipe: `{init: rt-j, train: true, ctx: 1024, select_by: val_auroc, eval_seed: 0}`.

## How the dataset is put together

No new build and no new dataset file. Both files use dataset `dev6` (`datasets/dev6.yaml`, sha256 `b13e7091...`,
unchanged): the same six export zips R0 used (their sha256 values are in that file), the same 824 training and 104
validation issues, the same 150-candidate TF-IDF shortlist. The four data changes are view keys: notebook 04 applies
them when it puts the dataset together for a run (`runs.assemble_dataset`), in this order:

1. anchor columns, from `candidates`, `functions`, `function_end`, `files`, `calls` (the call graph as it stood when
   the issue was filed);
2. embedding columns, read from `data/emb_scores/emb_scores_dev6.parquet` (in git, sha256 `66ee544a...`, the file E16
   used);
3. link changes last: `previous_version_id` and its foreign key leave files, classes and functions; `shared_state` is
   built from the function code. Last because step 1 reads `functions.previous_version_id`.

The view's label is `plain-previous_version+shared_state+anchor+emb`.

## Leakage check

`scripts/check_stack_top5.py` (laptop, no model) builds plain, the stacked view and each change alone, and checks for
every repository: the stacked `candidates` table has plain's rows in plain's order with every plain column unchanged;
the task files (labels, splits) are byte-identical to plain; each new column and table equals the one its own
experiment used; every `shared_state` row is dated at or after the start of both its ends, so RT's time filter hides
it from earlier issues; and with every label of every split flipped, every table of the stacked view comes out the
same, so nothing in it reads a label. The anchor columns use only call edges that existed when the issue was filed
(E11's note and test); the embedding compares the issue's own text with the code of the shortlisted version.

## Commands

    ~/github/cs224w-run/.venv/bin/python -m pytest -q                      # 360 passed, 2 skipped
    source ~/github/cs224w-run/pipeline_scratch/env.sh
    ~/github/cs224w-run/.venv/bin/python scripts/check_stack_top5.py       # ends with STACK_TOP5_CHECK_OK
    # GPU, one run per machine (queue lines `<bundle> <experiment> <shard>`):
    stack.bundle stack_top5_1440 0/3      # seed 0;  1/3 seed 1;  2/3 seed 2
    stack.bundle stack_top5 0/6           # fallback: 0/6 to 2/6 stack5 seeds 0 to 2, 3/6 to 5/6 stack4_data seeds 0 to 2

## Checked without a GPU

- Tests: 360 passed, 2 skipped (every input branch's own tests are in that number).
- `runs.load_experiment` and `runs.expand_grid`: 3 runs for `stack_top5_1440`, 6 for `stack_top5`.
- `scripts/check_stack_top5.py` on the laptop, all six repositories: 129,267 candidates, the same rows and order as
  plain; 90,140 `shared_state` links, 0 dated before one of their ends; 6 label files flipped per repository and every
  table identical; 824 training and 104 validation issues. It ended with `STACK_TOP5_CHECK_OK`.
- On rented machine pod-top5, CPU only (nice 19, GPU hidden, in `/workspace/stack`), from a bundle of this branch,
  the way the queue fetches it: the stacked view was put together from the machine's own builds (161 s), then RT's
  real preprocessing (RT 1.11.0) read it: 10 tables with `shared_state`, no `previous_version_id`, and all five new
  numbers as columns of `candidates`. The issue loop's loader and RT's sampler then served 10 training issues and
  every validation issue, each row on its own node with its own label. RT-J's forward pass through the issue loop's
  scorer gave finite scores on twine (8 rows; the other repositories had no forward pass). All six repositories
  passed (824 training and 104 validation issues loaded); the log, `/workspace/stack/check.log` on pod-top5, ends
  with `STACK_POD_CHECK_OK`. The check ran at the commit before this note; only this note changed after it.

## Not yet known

- Whether the five add up. Alone, at seed 0: shared_state 0.436, no_prev_version 0.428, emb_col 0.428 against R0's
  0.407, each with a paired 95% interval that includes 0. Gains that small can overlap or cancel.
- Which change a gain comes from. There is no control arm (no shuffled column or link); `stack4_data` in the 960
  file separates issue-level training from the four data changes, nothing finer.
- Whether 1,440 updates is the right length. It was not tuned, and R0 trained for 960.
- Backward passes, memory and speed of this view in the issue loop on a GPU. The context now holds five more numbers
  per candidate and one more table; nothing here ran on a GPU.
- Selection is on validation AUROC and the result is read on the same validation issues; test is untouched.
