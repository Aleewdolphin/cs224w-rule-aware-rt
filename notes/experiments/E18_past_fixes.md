# E18: past-fix count on `candidates`

## The sheet row (round R4, acts on "5a RT inputs (columns)")

- Question: "Do functions fixed before get fixed again, and does RT use that?"
- Factor: "one new column: past_fixes". New arm: "adds past_fixes (fixes to this function's lineage that were done before the issue was filed)"
- Hypothesis: "past_fixes > none". Decision: "Gate first. Then adopt if the paired CI on val excludes 0". Notes: "4th column of the list E11 came from. Count only fixes done before the issue was filed, not just filed before."

## What the column is

View key `past_fixes: true` (`rule_aware_rt/candidate_columns.py`). For a candidate of issue i: the number of training issues j (j != i) whose fix changed a version in the candidate's lineage, where the fix was done at or before issue i's time.

- Lineage: follow `previous_version_id` back to the first version.
- Fix time of issue j: when its changed versions ended (`function_end.valid_to`, which is the fix commit; the latest one if there are several). This is always after issue j's own time, so only issues filed strictly earlier can count. A fix filed earlier but not yet done does not count (the note's rule).
- Labels: only `tasks/issue-functions/train.parquet` (training gold) is read, for every split. So validation issues see training history only, and no validation or test label is opened. Splits are by time (dev6: training issues are before `val_timestamp`), so every training issue is earlier than every validation issue, but its fix may land later; such a fix is not counted.
- Control (not in the row, added for an honest comparison): `column_shuffle_seed: 0` permutes past_fixes within each issue.
- Baseline: R0 (0.407, seed 0). The row says "E11's arm if adopted, else W3"; neither exists yet.

## Leakage check

`test_past_fixes_leakage`: for every issue, replacing or removing the gold of that issue and of every later issue leaves its column unchanged. `test_past_fixes_known_answers` covers "filed before but fixed after" (not counted).

## Gate (laptop, dev6, validation only: 104 issues, 13,834 candidates, 301 changed; no model)

Text alone: Recall@10 0.4067. Blend: text + w x past_fixes / max; ties by text rank.

| | mean changed / unchanged | non-zero changed / unchanged | R@10 alone | text+0.03 | text+0.1 | text+0.3 |
|---|---|---|---|---|---|---|
| real | 4.65 / 2.28 | 73% / 66% | 0.180 | 0.420 | 0.420 | 0.396 |
| permuted | 2.24 / 2.34 | 59% / 66% | 0.083 | 0.409 | 0.409 | 0.318 |

Verdict: passes. Changed functions have twice as many past fixes as unchanged ones, the permuted copy shows no gap, and a small weight adds about 0.013 Recall@10 over text and over the control. The column is common (two thirds of candidates are non-zero), so RT must use its size, not just whether it is non-zero.

## Commands

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/gate_candidate_columns.py .        # the gate (validation only)
    python -m pytest -q tests/test_candidate_columns.py
    # GPU: experiments/e18_past_fixes.yaml, run 0 past_fixes, run 1 past_fixes_shuffled; SHARD "0/2" and "1/2"
