# E07: observable-body rules (issue mentions, similar past issues, history) against S04 (how to rerun)

**What it tests.** S04's rules have bodies that link a candidate function to *other* candidates (calls, overrides,
same class, ...). E07 swaps in rules whose body is known when the issue is filed, and keeps everything else of S04:
the same candidates, the same scoring `s'(f) = s(f) + 0.1 * sum of confidence x body weight`, the same tie-break.
No training, no GPU: it reads the dev6 exports and S04's saved scores.

**Result: stopped at the probe. No rule reaches standard confidence 0.2 on train, so the E07 arm is S04 unchanged
(new rules alone = TF-IDF).** Validation, 104 issues: S04 Recall@10 0.4397 (reproduced from its saved file);
new rules alone 0.4067, difference -0.0330, paired 95% interval -0.0657 to -0.0074; S04 + new rules 0.4397,
difference 0. The win rule (gain >= 0.05, interval above 0) is not met. The test split was not read.

## Rules (head `changed(i, f)`; train issues only; f = every non-test function existing at i's time)

| Rule | Body | Support | Body size | Std conf. | Passes |
|---|---|---|---|---|---|
| M1 mentionsName | issue text contains f's name as an identifier (4+ chars, not `__dunder__`) | 333 | 14,675 | 0.023 | no |
| M2 mentionsClass | text contains f's class name (4+ chars) | 283 | 11,735 | 0.024 | no |
| M3 mentionsFile | text contains f's file name (`_make.py`) or dotted module (`attr._make`) | 730 | 14,070 | 0.052 | no |
| H1 similarPast | one of the 5 most similar training issues filed strictly earlier (TF-IDF cosine > 0, vectorizer fitted on training texts) changed f's lineage | 1,119 | 14,629 | 0.077 | no |
| H2 changedOften | f's lineage changed by 2+ training fixes filed strictly earlier | 1,794 | 57,296 | 0.031 | no |
| H3 modifiedRecent | f's current version created 1 to 30 commit-days before the issue | 3,109 | 259,573 | 0.012 | no |

Standard confidence = support / body size, as notebook 03 recounts it for AMIE (computed in pandas, not by AMIE).
The base rate of `changed` over these 612,681 (issue, function) pairs is 0.008, so the rules carry 1.5x to 10x
lift, but none comes near 0.2. Pairs of rules joined by AND were also checked on train: the best, M1 AND H1,
reaches 0.188 (support 94). Restricted to the shortlist, the confidences rise to between 0.03 and 0.10.

## Validation (104 issues; shortlist coverage 0.748 mean over issues, 0.580 of all changed functions)

| Arm | R@1 | R@5 | R@10 | R@10 minus S04 [95% interval] |
|---|---|---|---|---|
| S04 as saved | 0.093 | 0.319 | 0.4397 | |
| E07 new rules alone (no rule passes = TF-IDF) | 0.100 | 0.315 | 0.4067 | -0.033 [-0.066, -0.007] |
| E07 S04 + new rules (= S04) | 0.093 | 0.319 | 0.4397 | 0 |
| explore: M3 + H1 (conf >= S04's tau 0.05), lambda 0.1 | 0.100 | 0.328 | 0.4171 | -0.023 [-0.048, -0.004] |
| explore: S04 + M3 + H1, lambda 0.1 | 0.095 | 0.328 | 0.4397 | 0 (no issue changes) |
| explore: M3 + H1, lambda 1.0 (chosen on train) | 0.121 | 0.330 | 0.4334 | -0.006 [-0.042, +0.027] |
| explore: S04 + M3 + H1, lambda 1.0 (chosen on train) | 0.141 | 0.319 | 0.4389 | -0.001 [-0.038, +0.033] |

The "explore" rows are not the E07 decision. M3 and H1 fire on half of the changed functions in the shortlist
(0.50) and on 15% of the unchanged ones; S04's rules fire on 99% and 95%. So the new rules are much more
selective, but they mostly reorder functions TF-IDF already ranks high. The one hint: R@1 rises from 0.093 to
0.141 when they are added to S04 with lambda 1.0. That is not tested here and would need its own interval.

## What you need

| Item | Value |
|---|---|
| Code | branch `exp/e07-observable-rules`, from `main` at `cee0cde`; numbers from commit `1781ef5` |
| S04 scores | run `baselines_dev6__rule_propagation__s0__843d85e`, `CS224W/runs/.../per_candidate.parquet`, sha256 `411a8d59d372e51d0574a98287a59633ac8c838f85e4da8a96ecddc732281349` |
| TF-IDF scores (check only) | run `baselines_dev6__tfidf__s0__843d85e`, `per_candidate.parquet`, sha256 `91260b8939bcfc47e47e11b49addb721251176a6a42f6f3a1018519e691f666b` |
| Exports | the six dev6 exports in `datasets/dev6.yaml`, unpacked under `$CS224W_WORK/repos/<repo>/<export id>/grepo-<repo>/`; the script checks each `fingerprint.txt` |

## Command

```bash
git checkout exp/e07-observable-rules
export CS224W_WORK=<folder holding repos/<repo>/<export id>/>   # e.g. pipeline_scratch/work
python scripts/observable_rules.py \
  --s04   <copy of>/baselines_dev6__rule_propagation__s0__843d85e/per_candidate.parquet \
  --tfidf <copy of>/baselines_dev6__tfidf__s0__843d85e/per_candidate.parquet
```

It runs on the CPU in about 10 seconds and gives the same output on every run. It prints the sha256 of each input,
the rule table, the leakage probe, the validation table and the paired intervals. The output should end with
`E07 decision: 0 of 6 rules pass the probe; STOP at the probe`. Do not add a test-split option. Tests:
`python -m pytest tests/test_observable_rules.py` (made-up data).

## Leakage checks

- Done: history rules read only training issues filed strictly earlier (asserted). The issue-similarity vectorizer
  is fitted on training texts only. The script drops S04's test rows before anything else. It reads no
  test-split task file. Candidates and labels are asserted equal to S04's file, and TF-IDF scores to the TF-IDF
  run's.
- Done: issue time against the fix. The changed versions all exist at the issue's time, and none ends before the
  next commit-day. H3 leaves out versions created on the issue's own day. Rule "(probe) createdOnIssueDay" has
  confidence 0.025, so no spike there.
- Done: 85 training texts look like PR descriptions or carry a patch (`Fixes #n`, `diff --git`). On them the
  mention rules are 1.5 to 2.2 times as confident (M2 0.047 against 0.021) but stay far below 0.2. No rule scores
  implausibly high.
- Not done: the exports have only one text field per issue, with no comments and no edit times. So it cannot be
  ruled out that a body was edited after the fix, or that an "issue" is really the fixing PR. H1 on validation
  reads every training issue, a longer history than the training issues had when the confidence was counted.

## What it does and does not show

It shows that one-atom observable rules, counted the way AMIE counts standard confidence over all live
functions, fall far short of the 0.2 bar. Unlike S04's bodies, they do not condition on another changed function.
It does not show that issue mentions or history are useless as features: TF-IDF already uses the text, and the
train-tuned exploratory arm ties S04 on Recall@10. Not tested: rules scored only on the shortlist, weighted
combinations, longer windows, and adding the signal to RT's scores (out of scope here, covered by the score-layer
experiments).
