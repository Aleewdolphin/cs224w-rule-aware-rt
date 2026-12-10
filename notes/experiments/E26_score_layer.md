# E26: smoothing layer on RT's saved scores (how to rerun)

**What it tests.** After RT has scored a shortlist, add to each candidate's score a weight `w` times the mean RT
score of its linked candidates (calls, same container, co-change). No training and no GPU: it reads saved scores.

**Result on R0's scores (validation, 104 issues): stopped, no gain.**
Recall@10 is 0.3769 with the layer against 0.4073 for plain RT: a difference of -0.0304, paired 95% interval
-0.0618 to -0.0064. Links rewired at random do as well (0.4088), and so do neighbours' TF-IDF scores (0.4215).
The fitted `w` changes sign between the two halves of the issues (+0.85 and -0.25). The test split was not read.

## What you need

| Item | Value |
|---|---|
| Code | branch `exp/e26-score-layer`, which starts from `main` at `e2bc658` (the code R0 ran on). The numbers above came from commit `cf4d6fb`. |
| RT scores (input) | run `dev6_rules__plain__s0__e2bc658` (R0), file `CS224W/runs_rounds/dev6_rules__plain__s0__e2bc658/per_candidate.parquet`, sha256 starts `08858ef0f553` |
| TF-IDF scores (input) | run `baselines_dev6__tfidf__s0__843d85e`, file `CS224W/runs/baselines_dev6__tfidf__s0__843d85e/per_candidate.parquet`, sha256 starts `91260b8939bc` |
| Links (input) | the dev6 exports named in `datasets/dev6.yaml`, read from `CS224W/builds/` |

## Command

```bash
git fetch origin && git checkout exp/e26-score-layer
export CS224W_DRIVE="$HOME/Library/CloudStorage/GoogleDrive-<your account>/My Drive/CS224W"
python scripts/score_layer.py \
  --scores "$CS224W_DRIVE/runs_rounds/dev6_rules__plain__s0__e2bc658/per_candidate.parquet" \
  --tfidf  "$CS224W_DRIVE/runs/baselines_dev6__tfidf__s0__843d85e/per_candidate.parquet"
```

It only reads from the Drive folder; the exports are unpacked into a temp folder on your machine (`$CS224W_CACHE`
to choose where). It takes a few minutes. The script prints the sha256 of the scores file, so check it against
the table. The output should end with `Stop rule (plan E26): STOP` and the numbers above.

To run it on another RT run (for example a later round's winner), change `--scores` to that run's
`per_candidate.parquet`. Do not add `--test`: the test split is read once, at the end, for the chain of winners.

Tests: `python -m pytest tests/test_score_layer.py` (made-up data, no Drive needed).
