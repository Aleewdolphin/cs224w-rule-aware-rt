# E05: dependency-level profile of co-changed functions (a measurement, not a model)

**Question (sheet row E05).** When one issue's fix changes several functions, at what level are those functions
linked to each other: call, class, file, directory, package? The dominant level should decide which edge types
E06 uses and the rule level for E07.

**Answer.** Same class and same file dominate. On validation, 64% of the changed functions (in issues that change
two or more) share a class with another changed function, and 93% share a file. Against random pairs from the
same shortlist, a same-class link is 7 to 11 times more likely and a same-file link 4 to 5 times more likely.
Direct calls are rare: only 8% (validation) and 15% (training) of changed functions call or are called by another
changed function. Calls are enriched, but they reach few functions. Same directory and same package are less
common for changed pairs than for random pairs, so they carry no signal at all. Co-change before the issue reaches
about 40% of changed functions, at about 2.2 times the random rate. Training and validation agree.

## Method, with the CS224W term for each part (`rule_aware_rt/dependency_profile.py`, `scripts/dependency_profile.py`)
- **Units.** Functions are versioned, so every function, class and file is mapped to its lineage (the first
  version of its `previous_version_id` chain).
- **Pairs.** For each issue, take every pair of its changed functions (`tasks/issue-functions/{train,val}`).
- **Control.** Up to 300 random pairs of the same issue's shortlisted candidates (`db/candidates`, seed 0),
  measured with exactly the same facts and dates. "Lift" is the gold share divided by the control share.
- **Call distance.**
  - For each issue, the undirected call graph over lineages, using calls dated strictly before the issue, is
    built as a PyG `Data` (`torch_geometric.utils.to_undirected`).
  - Hop distances 1 to 3 come from `torch_geometric.utils.k_hop_subgraph`. That is the **k-hop neighbourhood**,
    which is the receptive field of a k-layer message-passing GNN (L6-L7): call-2 means a 2-layer GNN over calls
    could pass a message between the two functions.
- **Structural levels.** Same class lineage, same file lineage, same directory, and same package (the top-level
  directory, skipping a leading `src/` or `lib/`).
- **Finest level.** Each pair gets the first that holds of call-1 < call-2 < call-3 < class < file < directory <
  package < none.
- **Co-change** (a history link, so not part of that order): the two lineages were changed in one commit dated
  before the issue.
- **Shares.** Every issue gets equal weight, so one 66-function fix does not dominate.
- **Not measured: "semantic"** (text similarity). There was no time tonight. It is left open.

## Protocol, and why it is leakage-free
Nothing is fitted. Every fact is dated strictly before its issue. Training and validation issues are measured
separately. The test-split task files are not read by the script.

One caution: while inspecting the schema by hand, one `head()` of flask's `tasks/issue-functions/test.parquet`
was printed. Its function ids were cut off in the display, and nothing from it was used.

## Results
Issues with at least 2 changed lineages: 554 training issues (55,282 pairs) and 59 validation issues (4,710 pairs).

**Finest level linking two changed functions** (issue-weighted share of pairs; `E05_data/levels.csv`):

| Level | Train: gold | Train: control | Train: lift | Val: gold | Val: control | Val: lift |
|---|---|---|---|---|---|---|
| call-1 | 0.047 | 0.006 | 7.6 | 0.015 | 0.004 | 4.1 |
| call-2 | 0.043 | 0.016 | 2.8 | 0.083 | 0.010 | 8.2 |
| call-3 | 0.026 | 0.013 | 2.0 | 0.011 | 0.012 | 0.9 |
| same class | 0.303 | 0.041 | 7.4 | 0.360 | 0.033 | 11.0 |
| same file | 0.269 | 0.063 | 4.3 | 0.277 | 0.059 | 4.7 |
| same directory | 0.131 | 0.256 | 0.5 | 0.073 | 0.267 | 0.3 |
| same package | 0.170 | 0.540 | 0.3 | 0.182 | 0.605 | 0.3 |
| none | 0.011 | 0.066 | 0.2 | 0.000 | 0.012 | 0 |
| co-change before (any level) | 0.196 | 0.090 | 2.2 | 0.259 | 0.114 | 2.3 |

**Reach:** the share of changed functions (in issues with 2 or more changed) that have at least one other changed
function linked at the level (`E05_data/coverage.csv`):

| Level | Train | Val |
|---|---|---|
| call-1 | 0.154 | 0.079 |
| call within 2 hops | 0.232 | 0.163 |
| call within 3 hops | 0.247 | 0.168 |
| same class | 0.578 | 0.637 |
| same file | 0.893 | 0.930 |
| co-change before | 0.394 | 0.399 |
| any of class, file, call-1, co-change | 0.936 | 0.964 |

**By repository** (`E05_data/by_repo.csv`): the profile varies.
- attrs is file-level (0.89 of validation pairs).
- flask and twine are class-level.
- jupyter-ai and poetry spread their changes across a package (0.50 to 0.67 at package level), where no single
  link type helps.

## What it implies for the model
1. Container links (same class, same file) are the level to give RT or a re-ranker. They reach about 90% of
   changed functions, with a 4 to 11 times lift. This agrees with E27, where the same-container weight was the
   only one that was stable across folds.
2. Call edges are enriched but sparse. They reach 8 to 15% of changed functions, and going from 1 to 3 hops (a
   deeper GNN) adds little, because call-3 is near the base rate.
3. Same directory and same package should not be used as edges: changed pairs sit there less often than random
   pairs do.
4. Co-change is a real, weaker, history-level signal.
5. A caution: a link that reaches the changed functions does not mean RT is missing it. E29, E33 and E27 all
   found that smoothing RT's scores along such links adds nothing beyond shuffled links. Most likely RT already
   ranks functions in the same file or class as the hits near each other.

## Command
```bash
source ~/github/cs224w-run/pipeline_scratch/env.sh      # gives $CS224W_WORK (exports)
python scripts/dependency_profile.py --out /private/tmp/claude-501/s/475669385130/scratchpad/e05
```
It takes about 3 minutes on a laptop CPU. The full `pairs.csv` (25 MB) stays in the scratch folder; the summary
CSVs are in `notes/experiments/E05_data/`. Tests: `python -m pytest tests/test_typed_score_layer.py` (it holds the
E05 unit tests too).

## Inputs
The exports are named in `datasets/dev6.yaml`, and each fingerprint is checked. The zip sha256 of each starts with:

| Repository | Zip sha256 starts |
|---|---|
| attrs | `40d0c775e68e` |
| dynaconf | `ac19abc9d08f` |
| flask | `be87a64315e1` |
| jupyter-ai | `110eb549b34e` |
| poetry | `ed7525e70abe` |
| twine | `6089b95e5332` |
