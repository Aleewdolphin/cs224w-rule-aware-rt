# E19: file and directory levels added to graph smoothing (laptop, validation only)

**Question.** Does adding "the best TF-IDF score among the other functions in my file" and "... in my directory" to
graph smoothing (S03) rank changed functions higher than graph smoothing alone? And is any gain due to the real file
and directory membership (against a shuffled control)?

**Result: null.** +0.0094 Recall@10 over S03 (interval -0.0222 to +0.0423, 9 wins / 91 ties / 4 losses), and
+0.0070 over the shuffled control (-0.0246 to +0.0397). The row's pass rule (both intervals exclude 0) and the team's
win rule (+0.05, interval above 0) are both not met. The test split was not read.

## Method (CS224W terms)

- S03 (baseline, unchanged): TF-IDF score plus weighted neighbour means over call, sibling and co-change links
  (one round of message passing with mean aggregation, no learned transform; notebook 01, weights alpha, beta, gamma
  picked per repository on training issues).
- New terms: `pool_file(f)` and `pool_dir(f)` = max TF-IDF over the OTHER candidate functions in f's file / directory.
  Written as a PyG `MessagePassing` layer (`GroupMaxPool`, aggregation `max`) on a bipartite function-to-group graph:
  hierarchical pooling with a hard cluster assignment (as in DiffPool, L13), then unpooling back to the members.
  The member's own score is masked out (second max), so the term adds only neighbour evidence.
- Score: `S03 + w_file * pool_file + w_dir * pool_dir`, `w` from notebook 01's grid {0, 0.1, 0.25, 0.5, 1}, picked per
  repository on TRAINING issues (best mean train Recall@10; ties to the smallest sum; 0 allowed).
- Control: file and directory labels permuted among each issue's candidates (group sizes kept), weights picked on
  train the same way.

Code: `rule_aware_rt/hierarchy_smoothing.py` (tests `tests/test_hierarchy_smoothing.py`), drivers
`scripts/e19_e23_dump.py` and `scripts/e19_e23_hierarchy.py`.

## Why it is leakage-free

- Every weight is chosen on training issues only; validation labels are used only to report.
- Candidates are the functions alive at the issue's time (notebook 01); file and directory come from the candidate's
  own containment links at that version. The S03 parts are notebook 01's own (co-change only from commits up to the
  issue time).
- The dump step drops test issues before anything is saved; the scorer asserts no test issue is present.

## Baseline reproduced

S03 validation Recall@10 = **0.4585** over 104 issues, equal to the saved run
`baselines_dev6__graph_smoothing__s0__843d85e` (per_candidate.parquet sha256 starts `c2e4cdd0988d`): 0.4585, and
the per-repository multisets of per-issue Recall@10 are identical (issue ids are renumbered in the export, so the
match is per repository, not per id). Note: this is S03 on its full candidate set; the 0.4537 in E04 is S03 restricted
to RT's shortlist.

## Results (validation, 104 issues of dev6, Recall@10)

| Arm | R@10 | vs S03: delta [95% paired bootstrap] | W/T/L |
|---|---|---|---|
| S03 graph smoothing | 0.4585 | | |
| E19 new: + file + directory | 0.4679 | +0.0094 [-0.0222, +0.0423] | 9/91/4 |
| Control: shuffled membership | 0.4609 | +0.0024 [0.0000, +0.0072] | 1/103/0 |
| New vs control | | +0.0070 [-0.0246, +0.0397] | 8/92/4 |

Weights picked on train (w_file, w_dir): attrs (0.5, 0), dynaconf (0.1, 0.1), flask (0, 0.25), jupyter-ai
(0.5, 0.25), poetry (0, 0.25), twine (0.5, 0.5). Train Recall@10 rose by 0.002 to 0.012 per repository. The control
picked 0 on most repositories, as expected for noise.

## Commands

```bash
source ~/github/cs224w-run/pipeline_scratch/env.sh      # GREPO_DATA = raw GREPO downloads
python scripts/e19_e23_dump.py --repos attrs,dynaconf,flask,jupyter-ai,poetry,twine --out <dump> --jobs 6
python scripts/e19_e23_hierarchy.py --dump <dump> --out <out>
```

The dump runs notebook 01 (this branch) up to its graph-smoothing cell, as E17 did, in about a minute; the scorer runs
in 10 seconds. Dump sha256 prefixes: attrs `79fbda0a426d`, dynaconf `6c8117d5c8a4`, flask `8f6e7bf04f47`,
jupyter-ai `820273ba73b1`, poetry `3011abe98bc9`, twine `ca638f2485a3` (pickles; hashes may differ across Python
versions, the Recall numbers should not). Outputs: `e19_e23_per_issue.csv`, `e19_e23_weights.csv`,
`e19_e23_summary.csv`.

## How it differs from the row

- The row says "max TF-IDF of other functions"; that is what is used (max, self excluded).
- The control shuffles membership among each issue's candidates (= the repository at the issue's time), sizes kept.
- "Report val+test once" was not done: test is read once at the end for the chain of winners, and this arm did not
  win.
