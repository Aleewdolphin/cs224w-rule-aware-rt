# E14: drop the previous-version link from what RT reads

## The sheet row (team sheet, "Next experiments", row E14), quoted

- Title: "Cleaner graph: drop the previous-version link"
- Question: "Does RT do better when its context holds the live graph instead of old copies of functions?"
- Factor changed: "manifest: previous_version_id no longer a link"
- Baseline arm: "W1 (winner of Round 1), today's export"
- New arm: "plain RT, same rows, previous_version_id dropped as a foreign key"
- Hypothesis: "live neighbours in context rise, and Recall@10 rises"
- Decision rule: "Colab CPU gate first. Then adopt if the paired CI on val excludes 0"
- Seeds: "1 to screen, 3 if it passes". Notes: "Report the clean-subset Recall@10 too: more of other issues' rows enter the context."

## Where this differs from the row

- Baseline: R0 (dev6_rules' plain run, validation Recall@10 0.407 seed 0, 0.396 over 3 seeds), not W1. Round 1 has no winner yet, and R0 is the same recipe minus the one change.
- The link is dropped from all three tables that carry it (functions, classes, files), not only functions: the row says "previous_version_id", and the same column links old copies of classes and files too.
- The column is removed, not only its foreign key. A column left in the table without its foreign key would be read by RT as a number (a row id), which is noise.
- The Colab CPU gate (count the context cells by table with and without the link) is NOT done here: RT is not installed on the laptop. A laptop proxy is below.

## What was built

A view key, no new export: `drop_links: [previous_version]` (rule_aware_rt/runs.py, `apply_link_view`). When the run's data folder is assembled, `previous_version_id` is deleted from `files`, `classes` and `functions` (parquet column) and from their `fkeys` in `manifest.yaml`. Every row stays. Label `plain-previous_version` (so notebook 04's preprocessing folder is new). Without the key nothing changes: the config hashes and view labels of all 11 earlier experiment files are identical before and after (checked; `tests/test_links.py` pins two).

The same key can also drop a whole link table (`drop_links: [calls]`, or instantiates, inherits, cochange), for later ablations.

## Laptop proxy (validation issues only; `scripts/gate_e14_e15.py`)

| repo | val issues | old versions among the function rows dated before the issue | previous-version chain behind a shortlisted function (mean) |
|---|---|---|---|
| attrs | 14 | 0.979 | 94.7 |
| dynaconf | 15 | 0.914 | 44.0 |
| flask | 9 | 0.989 | 10.7 |
| jupyter-ai | 16 | 0.951 | 17.3 |
| poetry | 40 | 0.981 | 28.0 |
| twine | 10 | 0.958 | 28.7 |

Read: at an issue's time, 91 to 99% of the function rows RT may sample are superseded copies, and every shortlisted function has a chain of 11 to 95 older copies behind it, one previous-version hop each. That chain is the path along which RT's neighbour sampling reaches old copies. Dropping the link cuts that path; old copies stay reachable only through their own calls, co-change and class rows. Whether this frees context cells for live neighbours is exactly what the Colab CPU gate must count.

## Leakage

Nothing is added, only a column removed, so this view cannot leak anything the export did not already hold.

## Commands

    # laptop proxy
    source ~/github/cs224w-run/pipeline_scratch/env.sh
    ~/github/cs224w-run/.venv/bin/python scripts/gate_e14_e15.py
    # GPU run: notebook 04, experiment mode
    EXPERIMENT = "e14_drop_prev_version"   # one run, SHARD not needed

## Limits and what to check on the first run

- RT's preprocessing has never seen a functions table without `previous_version_id`. If any code in RT or notebook 04 names that column, it will fail on the first preprocess (nothing in this repository does).
- The proxy counts rows, not context cells; the 72% figure is a cell count from RT's sampler.
- Report the clean-subset Recall@10 too, as the sheet asks.
