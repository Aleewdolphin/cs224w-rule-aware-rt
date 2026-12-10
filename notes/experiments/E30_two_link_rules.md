# E30: two-link rules

## What changed

Notebook 03 (generated from `scripts/build_03_amie.py`), pipeline mode only:

- The exported `rules` and `rule_links` tables now use the pooled **maxad-4** rules (`EXPORT_CFG = ("pooled", 4)`), so they hold two-link rules (shape `chain`: f -r1- h -r2- g; shape `parallel`: f and g linked by two relations at once) as well as the one-link rules. Before, the export used the validation choice (maxad 3), which only has one-link rules.
- The lowest confidence written is `EXPORT_MIN_CONF = 0.10` (it was 0.01), to keep the rule zip small. A size guard (`EXPORT_MAX_LINK_ROWS = 25,000,000`) would drop the lowest-confidence chains if the links got too big. On dev6 it did not trigger.
- Before writing, the notebook prints the number of link rows for each rule and for each shape.
- The rule-propagation baseline is unchanged: validation still picks maxad 3, tau 0.05, lambda 0.1 (val R@10 0.440).
- By-hand mode (no `RULE_BUILD_SPEC`) is unchanged.

This changes what `--rules pool-dev6` exports from commit 8024db3 on. The old build `pool-dev6_2026-11-11_7e23136` (named in `datasets/dev6.yaml`) can still be rebuilt from its own commit, and neither that build nor that file is touched.

## Why

A one-link rule ("f calls g") mostly repeats an edge that RT already reads in the export's own tables. A chain rule ("f overrides h, and h overrides g"; "f calls h, and h calls g") links functions that no single edge links, so it can add information RT does not already have. Parallel rules ("f calls g and they share a file") are stricter versions of a single edge. They add a confidence signal, not new pairs.

## Build

- Code commit: `8024db3` (branch `exp/two-link-rules`)
- Rule build: `pool-dev6_2026-12-10_8024db3`. Mined on the 6 dev6 repositories; links written for the dev6 exports.
- Zip: 5,454,528 bytes, sha256 `f884023188e8c241d3cae894cbf5a73ba28a90c416d1e35e62d5342b3411fd0e`
- Rules: 27 (5 one link, 12 parallel, 10 chain). Link rows, all repositories: 718,346 one link, 1,448,706 parallel, 397,581 chain (2,564,633 in all).
- Top two-link rules (confidence, support): overrides^-1 & sameFile 0.926/188; overrides & sameFile 0.791/283; overrides . overrides 0.610/50; calls & sameFile 0.372/331; overrides . overrides^-1 0.318/239; calls & cochange 0.295/141; calls^-1 & sameFile 0.209/326; calls . calls 0.189/241.
- The run notebook is saved as `notebooks/runs/03_pool-dev6_2link.ipynb`. `03_pool-dev6.ipynb` is still the Nov 11 run.

Commands:

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/build_data.py --rules pool-dev6 --dataset dev6_2link --exports-from dev6   # 11 min

## Arms (`experiments/two_link_rules.yaml`, dataset `dev6_2link`, seed 0, vs R0)

| arm | view | rules | links | links per issue |
|---|---|---|---|---|
| twolink | >= 0.10, chain + parallel | 22 (10 chain, 12 parallel) | 1,846,287 | 1,786 |
| allshapes | >= 0.10, all shapes | 27 | 2,564,633 | 2,480 |
| twolink_shuffled | twolink, shortlist relabeled (seed 0) | 22 | 1,846,287 | 1,786 |
| twolink_hi | >= 0.20, chain + parallel | 7 (2 chain, 5 parallel) | 62,683 | 61 |

Per-issue counts are averaged over all issues. `twolink_hi` keeps only the override-based chains, so it is a sparse arm.

## Leakage

- What is asserted: every rule link is backed by facts dated at or before its issue's time, for every shape. For chains, the notebook checks that some intermediate function h exists for which every relation of both steps was first dated at or before the issue. This check is computed again from the raw events (first date per pair; for `cochangeOften`, the date of the 3rd co-change commit) and does not reuse the code that made the links. The build printed "leakage check passed" for all three shapes.
- Rules are mined only from training fixes, and both ends of every link are in the issue's shortlist.
- What is not asserted: the intermediate function h of a chain may be any function, including one outside the shortlist. The links do not record which h was used. Rule confidences come from training fixes before the validation cutoff, as before. As in every build, notebook 03 also reports test recall once for the propagation baseline. No `--test` run was made.

## Not yet run

None of the four GPU arms has run. Before they can run, the rule zip has to be uploaded to the shared Drive (`builds/rules/pool-dev6_2026-12-10_8024db3.zip`) or published with `python scripts/build_data.py --publish --dataset dev6_2link`.
