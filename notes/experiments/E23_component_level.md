# E23: a component level above the file, in place of the directory (laptop, validation only)

**Question.** Do components (groups of files that change together and call each other) locate changed functions
better than directories do, inside graph smoothing with hierarchy terms (E19's new arm)?

**Result: null, slightly negative.** Replacing the directory term with a component term gives 0.4589 against E19's
0.4679: -0.0091 (interval -0.0451 to +0.0230, 4 wins / 97 ties / 3 losses). Against random components of the same
sizes: -0.0013 (-0.0302 to +0.0275). Neither the row's pass rule nor the team's win rule is met. Test not read.

## Method (CS224W terms)

- Baseline (the row's): E19's new arm, `S03 + w_file * pool_file + w_dir * pool_dir` (see E19 note).
- New arm: `S03 + w_file * pool_file + w_comp * pool_comp`, where `pool_comp(f)` is the max TF-IDF over the other
  candidates in f's component, computed with the same PyG `GroupMaxPool` layer (hierarchical pooling, L13).
- Components: a weighted file graph built from (1) co-change, i.e. the bipartite file-commit graph folded onto files
  (folded networks, L1), and (2) call links between functions of different files; weight log1p(count) per kind,
  summed. Communities by Louvain (community detection; networkx, seed 0). A file with no such links is its own
  component.
- Control: the same component labels randomly reassigned among the linked files (component sizes kept).
- Weights: notebook 01's grid, per repository on TRAINING issues, as in E19.

Components found: attrs 2 (27 files linked), dynaconf 11 (125), flask 7 (98), jupyter-ai 6 (42), poetry 12 (368),
twine 2 (19).

## Why it is leakage-free, and one bias

- Component links use only commits and call links dated strictly before the repository's first validation issue, so
  no validation fix is in the components. Weights use training issues only.
- Bias (against the new arm, not toward it): the components include the fixes of training issues, so the train
  Recall@10 that picks `w_comp` is in-sample for the component term and may over-weight it. On validation that can
  only hurt the component arm. A stricter version would rebuild components before each training issue.

## Results (validation, 104 issues of dev6, Recall@10)

| Arm | R@10 | delta [95% paired bootstrap] | W/T/L |
|---|---|---|---|
| S03 graph smoothing | 0.4585 | | |
| E19 new arm (baseline here) | 0.4679 | | |
| E23 new: file + component | 0.4589 | vs E19: -0.0091 [-0.0451, +0.0230] | 4/97/3 |
| Control: random components | 0.4602 | new vs control: -0.0013 [-0.0302, +0.0275] | 2/100/2 |
| | | new vs S03: +0.0003 [-0.0274, +0.0225] | 8/93/3 |

Weights (w_file, w_comp) on train: attrs (0.5, 0), dynaconf (0.1, 1.0), flask (0, 0.5), jupyter-ai (0.5, 0.25),
poetry (0, 0.5), twine (0.5, 0.25).

## Commands

Same two commands as E19 (`scripts/e19_e23_dump.py`, then `scripts/e19_e23_hierarchy.py`); one run produces both rows.
Input hashes are in the E19 note.

## How it differs from the row

- "Co-change and call links of fixes before the validation period": co-change is over all commits that modify
  non-test functions (notebook 01's definition, mass refactors over 30 functions skipped), not only issue-fix commits;
  calls are all call links whose two ends exist before the first validation issue.
- The cut-off is per repository (its first validation issue), not one global date.
