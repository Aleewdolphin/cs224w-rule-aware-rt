# E04: fusing RT's score with graph smoothing's (how to rerun)

**What it tests.** After RT has scored a shortlist, mix RT's score with the graph smoothing baseline's score of the
same candidates: `(1 - a) * RT + a * graph smoothing`, each scaled per issue. No training and no GPU: it reads
saved scores.

**Result on R0's scores (validation, 104 issues): win rule not met.**

| Arm, all on RT's shortlist | Recall@10 | Against plain RT (paired 95% interval) |
|---|---|---|
| plain RT (R0) | 0.4073 | |
| graph smoothing alone | 0.4537 | +0.0464 (-0.0107 to +0.1070) |
| fusion, `a` fitted | 0.4482 | +0.0409 (-0.0055 to +0.0891) |
| rank fusion, nothing fitted | 0.4513 | +0.0440 (-0.0048 to +0.0950) |

Fusion is no better than graph smoothing alone (-0.0055, interval -0.0422 to +0.0264). The fitted `a` differs
between the two halves of the issues (0.15 and 0.75). RT's shortlist holds 301 of the 519 changed functions (58%),
which caps every arm. The test split was not read.

## What you need

| Item | Value |
|---|---|
| Code | branch `exp/e04-score-fusion`, which starts from `main` at `e2bc658` (the code R0 ran on). The numbers above came from commit `48a8c1e`. |
| RT scores (input) | run `dev6_rules__plain__s0__e2bc658` (R0), file `CS224W/runs_rounds/dev6_rules__plain__s0__e2bc658/per_candidate.parquet`, sha256 starts `08858ef0f553` |
| Graph smoothing scores (input) | run `baselines_dev6__graph_smoothing__s0__843d85e`, file `CS224W/runs/baselines_dev6__graph_smoothing__s0__843d85e/per_candidate.parquet`, sha256 starts `c2e4cdd0988d` |

Both input files are already in the shared Drive folder, so nothing has to be regenerated.

## Command

```bash
git fetch origin && git checkout exp/e04-score-fusion
export CS224W_DRIVE="$HOME/Library/CloudStorage/GoogleDrive-<your account>/My Drive/CS224W"
python scripts/score_fusion.py \
  --scores "$CS224W_DRIVE/runs_rounds/dev6_rules__plain__s0__e2bc658/per_candidate.parquet" \
  --gs     "$CS224W_DRIVE/runs/baselines_dev6__graph_smoothing__s0__843d85e/per_candidate.parquet"
```

It only reads the two files and takes under a minute. The first two lines of output print each file's sha256, so
check them against the table. The output should end with `Win rule for fusion ...: NOT MET` and the numbers above.

To run it on another RT run (for example a later round's winner), change `--scores` to that run's
`per_candidate.parquet`. If that run uses a different shortlist, use the graph smoothing baseline run of the same
dataset for `--gs`. Do not add `--test`: the test split is read once, at the end, for the chain of winners.

Tests: `python -m pytest tests/test_score_fusion.py` (made-up data, no Drive needed).
