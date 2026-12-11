# E15: data-flow links between functions (`shared_state`)

## The sheet row (team sheet, "Next experiments", row E15), quoted

- Title: "Data-flow links between functions"
- Question: "Do functions that share data (one writes what another reads) change together beyond the links we have?"
- Factor changed: "one new link table: dataflow"
- Baseline arm: "S03 graph smoothing on the laptop; W1 (winner of Round 1) on the GPU"
- New arm: "graph smoothing + dataflow term (weight tuned on train); then RT + dataflow table. Control: dataflow ends shuffled within the repo"
- Hypothesis: "dataflow links reach changed functions that calls, same class, same file and co-change miss"
- Decision rule: "Count gate first. Then adopt if the paired CI on val excludes 0 against the baseline AND the shuffled table"
- Notes: "Abe's priority. Function code only: the export has no file code or decorators."

## Where this differs from the row

- The table is called `shared_state`, and it is approximate data flow: shared attributes on `self` (and module names written after `global`), not full def-use analysis.
- No graph-smoothing arm (S03 + dataflow term). Only the RT arms and the count gate are built here.
- Baseline: R0 (0.407 seed 0, 0.396 over 3 seeds), not W1 (Round 1 has no winner yet).
- Control: shuffled within each class version (and within each file version for module links), not "within the repo". RT already knows "same class" through `class_id`; a repository-wide shuffle would also add cross-class connections, so a difference could come from "more cross-class links" rather than "which functions share state". The class-level shuffle keeps the class structure and the degree sequence of every class and breaks only which two functions share state (the same idea as the per-issue relabeling of `rule_shuffle_seed`).

## What was built

- `rule_aware_rt/dataflow.py`. For each function VERSION, Python's `ast` lists the attributes read and written on its first argument (`self.x`, `cls.x`; `self.f()` calls are not reads; `self.x += 1` is both) and the module names it writes after `global` or reads. Two versions are linked writer -> reader when one writes a name the other reads and both are in the same class version (`scope: self`) or file version (`scope: module`). One row per (writer, reader, scope); the names go in one text cell (`self.x, self.y`). Code that does not parse is counted and skipped.
- View keys (rule_aware_rt/runs.py, `apply_link_view`): `extra_links: [shared_state]` writes `db/shared_state.parquet` and adds to `manifest.yaml`
  `shared_state: {pkey: null, time_col: time, fkeys: {writer_id: functions, reader_id: functions}}`.
  `extra_links_shuffle_seed: 0` is the control. Labels `plain+shared_state`, `plain+shared_state_shuffle0`. Default: off; earlier experiments are unchanged.
- `scripts/gate_e14_e15.py`, the count gate. PyTorch Geometric: each repository's links are a `torch_geometric.data.Data` graph over function versions; `torch_geometric.utils.to_undirected` and `degree` give the per-function counts, and `to_torch_coo_tensor` gives the sparse adjacency whose square is the 2-hop neighbourhood.

## Dating and leakage

The export dates a `calls` row at the later `valid_from` of caller and callee (checked on twine: 1,392 of 1,392 rows). `shared_state` rows are dated the same way. Both ends are versions from the same class (or file) version, which share one `valid_from`, so a link exists from the commit that made both versions and never earlier; RT's time filter hides it from earlier issues. The links are computed from code the functions table already holds at that version, so they carry no information the export did not already have at that time. Check in the gate: 0 validation candidate pairs have a link dated after their issue.

## Count gate (laptop, validation issues only, no model)

Criterion, fixed before running: PASS if (a) changed pairs are joined by `shared_state` at least 2x as often as other shortlist pairs, (b) among same-class pairs, changed pairs share state at least 1.5x as often as other same-class pairs, (c) at least 10 changed pairs are linked.

Links per repository:

| repo | function versions | unparsed | links | module-scope | versions with a link | methods with a link | versions with a call |
|---|---|---|---|---|---|---|---|
| attrs | 57,281 | 0 | 4,032 | 9 | 7.8% | 11.2% | 34.7% |
| dynaconf | 32,217 | 41 | 11,214 | 392 | 29.3% | 47.1% | 34.7% |
| flask | 162,906 | 2,111 | 25,860 | 0 | 15.7% | 24.7% | 11.2% |
| jupyter-ai | 10,536 | 1 | 3,389 | 0 | 30.1% | 35.2% | 10.4% |
| poetry | 159,043 | 0 | 43,927 | 6 | 26.9% | 50.5% | 29.4% |
| twine | 9,997 | 0 | 1,718 | 0 | 19.0% | 52.9% | 17.5% |

Validation pairs: 50 of the 104 validation issues have at least two changed functions in their shortlist; 1,039 changed pairs, 435,483 other shortlist pairs.

| link (pair joined, dated at or before the issue) | changed pairs | other shortlist pairs | lift |
|---|---|---|---|
| shared_state | 2.6% (27) | 0.33% (1,453) | 7.8 |
| shared_state within 2 hops | 4.4% (46) | 1.4% (5,989) | 3.2 |
| calls | 2.3% (24) | 0.38% (1,673) | 6.0 |
| co-change (earlier commits) | 1.3% (13) | 0.46% (2,017) | 2.7 |
| same class | 15.0% (156) | 3.6% (15,563) | 4.2 |
| same file | 72.5% (753) | 10.4% (45,364) | 7.0 |

- Within same-class pairs: changed pairs share state 17.3% (27/156), other same-class pairs 9.0% (1,395/15,563): lift 1.93.
- Of the 27 linked changed pairs: all 27 are same class (by construction for `self` links); 26 have no calls link and no earlier co-change. So shared state adds pairs that calls and co-change miss, but not pairs outside "same class".
- Per repository, changed-pair share: attrs 2/510, dynaconf 5/86, flask 8/181, jupyter-ai 6/177, poetry 4/74, twine 2/11. Attrs (most changed pairs) barely has any.

**Verdict: the count gate PASSES** (lift 7.8 >= 2; same-class lift 1.93 >= 1.5; 27 >= 10). Plainly: the signal is real but small. Shared state picks out co-changed pairs better than chance and a little better than calls, and within a class it doubles the odds; but it touches 2.6% of changed pairs, all inside classes RT already groups. Expect a small effect on Recall@10 at best; the shuffled arm is what tells a real effect from "more rows in the context".

## Commands

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    ~/github/cs224w-run/.venv/bin/python scripts/gate_e14_e15.py    # about 90 s, prints the tables above
    # GPU runs: notebook 04, experiment mode
    EXPERIMENT = "e15_dataflow_links"   # SHARD "0/2" = shared_state, "1/2" = shared_state_shuffled

## Limits

- Python is dynamic, so the links are approximate: attributes reached through another name, `setattr`/`getattr`, properties, inherited attributes (only one class version is linked, not parent classes), and module names written at module level (the export has no file code) are missed. Nested functions count toward their parent.
- `__init__` writes most attributes, so it is a hub in most classes.
- flask: 2,111 of 162,906 versions did not parse (1.3%), all skipped and counted; old Python 2 code is the likely cause.
- The table adds rows: 90,140 in all (flask 25,860 against 19,869 `calls` rows; poetry 43,927 against 85,766). They compete for the same 1,024 context cells. Building it at assembly time parses every function version (about a minute for all six repositories on a laptop).
- Unverified: RT's preprocessing on the new table (a link table with two text columns, `name` and `scope`). Assembly was tested on a made-up export, not on the real dev6 folder through RT.
