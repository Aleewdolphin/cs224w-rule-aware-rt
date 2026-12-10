# E21: issue-dependent link weights in graph smoothing (dev6 validation)

**Question.** Does letting the kind of issue (has a Python traceback or not) choose graph smoothing's link weights
beat one shared weight set (S03)?

**Result: no. Two weight sets score 0.4362 against S03's 0.4585 (-0.0224, interval -0.0535 to +0.0011), and do not
beat a random split of the same sizes either. Not adopted.**

## Method (CS224W terms)

Same scorer as S03 and E22: one round of message passing (PyG `MessagePassing` layer `NeighbourAggregate`,
`rule_aware_rt/graph_smoothing.py`) over calls, siblings and co-change, with mean aggregation, added to the TF-IDF
score. Here the mixing weights (a, b, g) of the three relation types become a function of the query: two sets,
one for issues whose text has a traceback, one for the rest. This is the query-conditioned retrieval idea of the
course's GraphRAG lecture and GNN-RAG: the issue chooses which relations to propagate over (a traceback names a
call stack, so calls and co-change might matter more). The weights are a hard two-way gate, not learned
attention.

Traceback detector: `Traceback (most recent call last)` or a `File "...", line N` frame in the issue text
(issue text only, nothing else about the issue).

## Protocol, and why it is leakage-free

- Features: `scripts/smoothing_features.py` (notebook 01's own cells, test issues dropped before scoring).
- Each repository's weights are fitted on its TRAINING issues: one set on the traceback group, one on the rest
  (notebook 01 grid 0/0.1/0.25/0.5/1, ties to the smallest weights). A group with under 5 training issues would
  fall back to the shared set (did not happen; the smallest group is twine's 6).
- Control (the row's): two sets over a random split of the same sizes, within each repository, for both training
  and validation issues; averaged over 10 seeds so the comparison is against its expected value.
- The row's first check, "on train, do the two groups' best weights differ": yes, in 6 of 6 repositories, so the
  experiment was run.
- Baseline reproduced exactly: S03 validation R@10 = 0.4585 (104 issues), all per-issue values equal the scores
  saved in the exports. Test is not read (the row's "report val+test once" is left to the end-of-project read).

## Results (validation, 104 issues: 12 with a traceback, 2 per repository; paired bootstrap 10,000 resamples)

Train traceback share: attrs 15/111, dynaconf 21/123, flask 9/70, jupyter-ai 20/131, poetry 24/322, twine 6/67.

| Comparison | New | Base | Delta (95% interval) | W/T/L |
|---|---|---|---|---|
| two sets (traceback split) vs S03 | 0.4362 | 0.4585 | -0.0224 (-0.0535 to +0.0011) | 2/95/7 |
| two sets vs control (random split) | 0.4362 | 0.4492 | -0.0130 (-0.0413 to +0.0086) | 14/80/10 |
| control vs S03 | 0.4492 | 0.4585 | -0.0094 (-0.0170 to -0.0027) | 6/81/17 |
| two sets vs S03, traceback issues only (n=12) | 0.1442 | 0.3368 | -0.1926 (-0.4259 to -0.0167) | 0/8/4 |
| two sets vs S03, other issues (n=92) | 0.4743 | 0.4744 | -0.0001 (-0.0082 to +0.0093) | 2/87/3 |

All the loss is on the 12 traceback issues: weights fitted on 6 to 24 training tracebacks per repository
overfit (for example attrs moves from no smoothing to a=1, b=0.5, g=1). Splitting the training issues at
random also loses (control vs S03), so a smaller fitting set alone costs about 0.01.

Verdict against the row's pass rule (interval excludes 0 against S03 and against the control, in the new arm's
favour): not met; the point estimate is negative. Team win rule (+0.05, interval excluding 0): not met.
With 12 traceback validation issues the test has little power for that subgroup.

## Commands and input hashes

Same commands and inputs as E22 (`notes/experiments/E22_smoothing_aggregator.md`): one run of
`scripts/smoothing_experiments.py` prints both experiments. Per-issue validation scores of every arm:
`$SCRATCH/e21e22/out/e21_e22_per_issue_val.csv` (scratch, not committed).
