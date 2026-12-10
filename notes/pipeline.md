# The experiment pipeline: how to build data, run, evaluate and record

This is a proposal (pull request `abraham-pipeline`). Nothing you run today breaks: see "What stays the same".

## The idea in one picture

**GitHub holds what we decided. Drive holds what happened. Colab is a GPU we borrow: it reads both and writes only to Drive.**

```
step            LAPTOP                         GITHUB             DRIVE  CS224W/           COLAB (GPU)

1 data build    notebook 01, once per repo ────────────────────▶ builds/repos/<repo>/
2 rule mining   notebook 03, once per pool ────────────────────▶ builds/rules/
                datasets/<name>.yaml ────────▶ commit
3 experiment    experiments/<name>.yaml ─────▶ push ─────────────────────── clone ───────▶ notebook 04
                                                                 builds/ ───── dataset ──▶ train, score
                                                                 runs_rounds/<run_id>/ ◀── run.json, scores
                                                                 runs_rounds/results.csv   the ledger, for the sheet
4 evaluation    notebook 05 (no GPU) ◀────────────────────────── runs_rounds/ (+ old runs/, read only)
5 record        results/master/<run_id>.csv ─▶ pull request
```

Three rules make it safe for three people on three branches:

1. **Nothing shared is overwritten.** Every build and every run gets a new name that ends with the commit of the code that made it. A second write to the same place is refused.
2. **Settings live in git, data on Drive, results in run folders.** An experiment is a small file, `experiments/<name>.yaml`, not an edit in a notebook cell.
3. **One evaluator.** Notebook 04 saves a score for every candidate, plus the run's headline validation numbers in `run.json` (computed by the same evaluator code). Every reported number, the paired test and anything on test come from notebook 05 (or `scripts/evaluate.py`, which prints the same).

**Where runs go.** Every new run, training or baseline, is written to `CS224W/runs_rounds/<run_id>/`. The old `CS224W/runs/` holds the runs made before the rounds plan. Code from this change on never writes there, but any Colab tab running older code still does: a pinned `COMMIT` from before this change, or a branch that has not taken main in. Those runs land in `runs/` and never reach `results.csv`, so make sure your branch has taken main in before a batch. Reports still read `runs/`, so the published dev6 baselines (`baselines_dev6__*__s0__843d85e`) can be compared against, and they print a `NOTE: ... read from the old folder runs/` line naming every run taken from there. On a laptop, `CS224W_DRIVE` chooses the Drive folder (point it at a scratch folder to test), and `CS224W_RUNS_FOLDER` can name another runs folder inside it.

## What stays the same

- **Notebook 04 with `EXPERIMENT = None`** (the default) runs exactly as before: `VARIANT`, `DATASET`, the zips in `CS224W/ProjectFiles/`, checkpoints in `rt_ckpts/`. Its cells are unchanged except for one line, `if EXPERIMENT is None:`, above each.
- **Notebook 03 opened and run by hand** behaves as before: it reads `data/relbench/` and writes the rule tables into each export.
- **Notebook 01** run by hand writes where it always did. Notebook 02 is not touched.
- The files in `results/` and `results/6repo/` are not rewritten. `CS224W/ProjectFiles/` and `rt_ckpts/` on Drive are only read.
- If you want an old-style zip from the new builds: `python scripts/build_data.py --legacy-zip --dataset dev6`.

## Words

| word | meaning |
|---|---|
| export | one repository as tables, made by notebook 01. Name: `<repo>_<date>_<commit>` |
| pool | the repositories whose **training** fixes the rules are mined on (`configs/pools.yaml`) |
| rule build | the rules mined on one pool, plus the rule links for every repository of a dataset. Name: `<pool>_<date>_<commit>` |
| dataset | a list in git: which export of each repository, and which rule build (`datasets/<name>.yaml`) |
| view | how one arm of an experiment sees a dataset: `plain` (no rule tables) or `rules` at or above a confidence |
| run | one training + scoring (or one baseline). Name: `<experiment>__<arm>__s<seed>__<commit>` |
| fingerprint | a hash of a repository's validation and test candidates. Same fingerprint = same shortlist and split = comparable |
| familiar / unseen | a repository we train on (time split 80/10/10) / one we never train, mine or tune on |

Datasets today: `dev4` (twine, jupyter-ai, dynaconf, attrs; its tables equal the Nov 9 zip) and `dev6` (plus flask and poetry).

## One-time setup (each person)

1. **Drive.** In the browser, right-click the shared `CS224W` folder, Organize, Add shortcut, My Drive. You now have `MyDrive/CS224W/` with `builds/`, `runs_rounds/` (made by the first run), `cache/`, and the old `runs/`.
2. **GitHub token for Colab.** On GitHub: Settings, Developer settings, Personal access tokens, Tokens (classic), new token with only the `repo` box ticked and a short expiry. A fine-grained token works only for the owner of the repository; for everyone else GitHub answers 403. A classic `repo` token can reach every private repository you can, so paste it only into Colab's Secrets. In Colab open the key icon on the left (Secrets), add it as `GH_TOKEN`, and switch notebook access on.
3. **Laptop (only if you build data or evaluate on a laptop).** Install Google Drive for desktop, then tell the scripts where the folder is:
   ```
   export CS224W_DRIVE="$HOME/Library/CloudStorage/GoogleDrive-<your account>/My Drive/CS224W"
   ```
4. **Check it.** On a laptop:
   ```
   python scripts/check_setup.py
   ```
   In Colab: open `notebooks/00_check_setup.ipynb` and Run all. Both print the commit, the Drive folders, the builds and datasets found, and name anything missing.

## 1. Build data (laptop, no GPU)

Needed when a repository is added, or notebook 01 or the shortlist changes.

```
python scripts/build_data.py --repo twine
python scripts/build_data.py --all-missing --jobs 4
```

The first builds one repository; the second builds every repository named in `configs/pools.yaml` that has no current export on this machine, four at a time. Each repository is one separate run of notebook 01, so a failure in one does not stop the others; run the same command again to retry only the failed ones.

You see one line per repository as it finishes (`ok` / `FAILED`, minutes), then per repository: issues per split, shortlist coverage (the ceiling on recall), TF-IDF validation Recall@10, and how many non-test paths contain "test". Look at these before going on. The executed notebook is saved as `notebooks/runs/<repo>.ipynb`.

Builds stay on your machine (in `data/builds/`, or `$CS224W_WORK`) until you publish them. Raw downloads go to `data/grepo/` (or `$GREPO_DATA`).

## 2. Mine rules and name the dataset (laptop, no GPU)

Needed when a relation, a mining setting, the pool, or any export changes.

1. (Only for a new relation) add it to `build_events` in `scripts/build_03_amie.py`, then `python scripts/build_03_amie.py` to regenerate notebook 03.
2. Mine, and write the dataset file:
   ```
   python scripts/build_data.py --rules pool-dev4 --dataset my_dataset
   ```
   Rules are mined on the pool's training fixes only. You see: `mining on 4 repos (pool-dev4), applying to 4`, AMIE's time, each rule with its recounted confidence and support, rule links per issue, and rule propagation's validation Recall@10.
   - A new pool is a new line in `configs/pools.yaml`. Never edit a pool that a rule build has used.
   - If you changed only notebook 03, reuse the exports of an existing dataset: add `--exports-from dev4`.
   - A dataset may hold more repositories than the pool: `--repos a,b,c --unseen c`.
3. Commit `datasets/my_dataset.yaml` (and `notebooks/runs/`), then publish:
   ```
   python scripts/build_data.py --publish --dataset my_dataset
   ```
   This copies each export and the rule build to Drive (`builds/repos/<repo>/<id>.zip (sha256 ..., fingerprint ...)`), and saves the baselines (TF-IDF, graph smoothing, rule propagation) as runs of `baselines_my_dataset`. Anything already on Drive is left alone.

The rule build holds every usable rule down to confidence 0.01. Which rules a model sees is chosen per experiment (`rule_min_conf`), without a new build. Its `manifest.json` says which repositories and exports the rules were mined on and applied to. A dataset whose exports do not match its rule build is refused: rule links point at functions by row number, so they are valid for one exact export only.

## 3. Run an experiment (Colab GPU)

1. On your branch, write `experiments/<name>.yaml` (copy `experiments/dev4_rules.yaml`):
   ```yaml
   dataset: dev4
   smoke: false                 # true: twine only, about 20 issues, context 256, 20 steps
   model: {init: rt-j, train: true, ctx: 1024, steps: 480, select_by: val_r10, eval_seed: 0}
   grid:
     arm:
       plain: {view: {tables: plain}}
       rules: {view: {tables: rules, rule_min_conf: 0.1}}   # optional: rule_shapes: [one link, chain, parallel]
     seed: [0]
   baseline_arm: plain
   outcome:                     # fill in after evaluation
   # optional, per arm (or once for the whole file): the run's row in the team sheet, copied into run.json
   #   plain: {view: {tables: plain}, sheet_id: R0, round: R0}
   #   rules: {view: {...}, sheet_id: E28, round: R2, baseline: R0}   # baseline: a sheet ID or a run id
   # optional, both false when left out (see "Drive space" below):
   # keep_checkpoint: true      copy the selected checkpoint (about 160 MB) into the run folder
   # resume_on_drive: true      train inside the run folder on Drive, so a disconnected run resumes
   ```
   Commit and **push**. An experiment file is not edited once a run exists: copy it to a new name.

   **Checkpoint selection.** `select_by: val_r10` (the default, the team's choice in `notes/experiment_protocol.md`) chooses the checkpoint by validation Recall@10. RT's trainer can only select and stop early by AUROC, so with `val_r10` it keeps every check and runs the whole budget; after training, notebook 04 scores every weight-averaged check on the validation issues, keeps the best (a tie goes to the earlier check), and writes the table of checks into `run.json` with `best_at_end: true` when the last check won (the budget was too small: raise it for every arm). Keeping every check takes about 0.3 GB per check while training, so with `resume_on_drive: true` the notebook says how much free Drive space the run needs. `select_by: val_auroc` is RT's own selection, kept for the experiment files that already use it.
2. In Colab: File, Open notebook, GitHub tab, this repository, your branch, `notebooks/04_rt_finetune.ipynb`. Runtime, Change runtime type, A100 or L4 (paid compute units; the notebook refuses the free T4).
3. In the first code cell set `EXPERIMENT = "<name>"` and `BRANCH = "<your branch>"`. Run all. Allow the Drive popup within about two minutes; if the cell fails with `mount failed`, Run all again.
4. You see, in order: `cloned <branch> @ <commit>`, `Drive mounted`, `experiment <name> @ <commit>: 2 runs, 0 done → <run_id>`, `dataset dev4: 4 exports + pool-dev4_..., sha256 ok; view plain`, training output, `saved <run_id>, status done`, then the next run, and at the end `2 runs, 2 done: nothing to do`.
5. After a disconnect: Run all again. Finished runs are skipped; an unfinished run says `resuming <run_id>` and is trained again from step 0. With `resume_on_drive: true` it continues from its last saved step instead (saved about every 10 minutes).

The to-do list is the experiment's grid minus the run folders that are finished **at this commit**. If the branch has moved on and you want to finish an old batch, set `COMMIT = "<sha>"`. Run ids end with the commit, so **a push gives every run new ids: Run all after any push trains every run of that experiment again.** Do not push to the branch in the middle of a batch (or pin `COMMIT` to the batch's commit). The notebook lists runs of the same experiment made at other commits, and in the old `runs/` folder, so you can see what already exists, but it does not stop you retraining them. A run folder whose `run.json` cannot be read is named with a `WARNING` and trained again from step 0. Two tabs: `SHARD = "0/2"` in one and `"1/2"` in the other. The grid is ordered by arm as written in the file, then seed, and `"0/2"` takes the 1st, 3rd, ... run: with two arms and one seed, `"0/2"` is the first arm only (in `dev6_rules`, `plain`, sheet row R0) and `"1/2"` the second.

Each run writes `CS224W/runs_rounds/<run_id>/`: `run.json` (settings, dataset, branch, commit, times, sheet row; no names or emails), `per_candidate.parquet` (a score for every validation and test candidate), `log.txt`. That is a few MB. When the run is saved, `run.json` also gets a `scores` block: validation Recall@1/5/10 (micro and macro), AUROC, shortlist coverage (the share of the validation issues' changed functions that are in the shortlist at all), the number of validation issues, the selected checkpoint step and the step budget (empty for the stub model, which trains nothing). Validation only: test numbers stay behind notebook 05's rule. If that summary fails, the run is still saved as done, with `scores: null` and a printed warning; it is never trained again for that.

**The ledger and the sheet.** After every run the notebook rebuilds `CS224W/runs_rounds/results.csv` from every `run.json` in that folder: one line per run (done, running, failed, or unreadable), with `run_id`, `sheet_id`, `val_r10`, `val_r10_mean_over_seeds`, the baseline run actually used (`baseline_run_id`, `baseline_val_r10`), `delta_val_r10_unpaired`, `baseline_match` (how the baseline was found, and whether it was scored on the same data), `sheet_recorded`, and the `error` of a failed run. It then prints the block to paste into the team sheet ("Next experiments" tab). The sheet's Val R@10 columns are means over seeds, so the block gives the mean over the finished seeds of that arm at that commit and says how many. A baseline value is printed only together with the run(s) it came from; if there is no baseline run yet, no baseline value is printed and the cells come one at a time, so the baseline cell is left alone.

**Add your experiment to the rounds plan.** On each arm of the experiment file put `sheet_id` (the row's ID in the sheet, for example E28), `round` (R1, R2, ...) and `baseline`: the run the arm is compared against. `baseline` may be a sheet ID such as R0 (then the R0 run with the same commit is preferred, then the same data, then the same seed, then the latest) or a run id; once the baseline run exists, prefer its run id, so the comparison cannot change under you. The round's own baseline arm has no `baseline`. See `experiments/dev6_rules.yaml`.

**Run notebook 04 on a laptop** (no GPU: only the stub model, `model: {init: stub}`, makes sense here; the environment variables replace editing the first cell):

```
export CS224W_DRIVE=<a scratch Drive folder>        # never the shared one for a test
cd notebooks
CS224W_EXPERIMENT=stub_smoke CS224W_SHARD=0/2 python -m nbconvert --to notebook --execute 04_rt_finetune.ipynb \
    --output-dir /tmp/nb04 --ExecutePreprocessor.timeout=-1
```

**Record (after a run, before you fill in the sheet).** Run `--ledger` right before filling in the sheet, not only the block the notebook printed: another tab's run may have finished since, or a block printed in Colab may be stale.

```
python scripts/evaluate.py --ledger                      # rebuild results.csv; print every line not yet in the sheet
python scripts/evaluate.py --paste <run_id>              # print one run's line again (writes nothing)
python scripts/evaluate.py --mark-recorded <run_id> ...  # after pasting: the ledger then says sheet_recorded = yes
```

**Drive space.** Training files (a resume file and several copies of the weights, about 2 GB a run) stay on Colab's disk and are deleted when the run is saved, so a run costs a few MB of Drive. The price: Colab's disk is wiped when a session ends, so a run cut off by a disconnect is trained again from the start. Two optional lines in the experiment file change this. `keep_checkpoint: true` copies the selected checkpoint, `best_clf.safetensors` (about 160 MB), into the run folder; nothing reads it today, so ask for it only for a model you will reuse. `resume_on_drive: true` trains inside the run folder on Drive so that a disconnected run resumes; it needs about 5 GB free while a run trains, because files the trainer replaces go to the Drive trash and still count. The notebook then prints `Drive free space: ... GB` before each run, and deletes the training files from Drive when the run is saved. Empty the Drive trash after such a batch. If Drive fills up, files stop uploading without an error: the notebook says `status done` but the run folder on Drive stays `running`.

**No GPU needed to test your experiment file:** set `model: {init: stub}`. Scores then come from a hash, everything else is the real path, and it runs on a laptop in seconds (`experiments/stub_smoke.yaml`).

## 4. Evaluate (no GPU)

Open `notebooks/05_evaluate.ipynb` (Colab CPU runtime, or Jupyter on a laptop), set `EXPERIMENT`, Run all. Or in a terminal:

```
python scripts/evaluate.py --experiment dev4_rules
python scripts/evaluate.py --all
```

You see progress (done / running / failed / not started), then Recall@1/5/10 per arm, micro (over issues) and macro (over repositories), mean ± standard deviation over seeds, and a paired test against `baseline_arm`. `--all` lists every run on Drive, whatever branch made it.

The first line says what kind of numbers these are:

- `STUB` or `SMOKE`: a plumbing test, never recorded.
- `DEV: val only, branch ...`: a run's commit is not on main yet. Only validation is shown, so test stays clean.
- `CONFIRM`: every run's commit is on main. Test and unseen repositories are shown too.

Runs whose data has different fingerprints are shown in separate tables and are never compared.

## 5. Record the results (laptop, then a pull request)

```
python scripts/evaluate.py --experiment dev4_rules --write-master
python scripts/evaluate.py --master
```

The first writes `results/master/<run_id>.csv`: one small file per run, one row per tier and split, with the commit, dataset, rule build and view needed to rerun it. You see `results/master/: +2 files (2 rows), 0 changed`. Commit the new files on your branch; they merge with your pull request. One file per run means three branches never edit the same file. The second command prints the whole record as one table. Stub, smoke and `-dirty` runs are refused.

## Someone changes ... they follow ...

| someone changes | they follow | new on Drive | new in git, on their branch |
|---|---|---|---|
| the data (notebook 01, the shortlist) | section 1 for the repositories affected, then section 2 | exports, a rule build | `datasets/<new>.yaml` |
| the rules (a relation, mining settings, the pool) | section 2 | a rule build | a pool line, `datasets/<new>.yaml` |
| the model, a loss, a view | section 3 | runs | `experiments/<new>.yaml`, code |

A branch adds new files (`datasets/`, `experiments/`, pool names) and never edits one that a build or run has used. Two branches choosing the same new name show up as a git conflict when the second one merges.

## Smoke test on Colab (once, about 15 minutes, under $1)

This is the test that the pipeline works end to end with the real RT-J. Until it passes, the pull request stays a draft.

1. Laptop: one-time setup above, then `python scripts/check_setup.py`. You see the commit, the Drive folders and `dataset dev4`.
2. Laptop, with `CS224W_DRIVE` pointing at the real shared folder (and `CS224W_WORK` at the folder that holds the built zips):
   ```
   python scripts/build_data.py --publish --dataset dev4
   ```
   You see four exports and one rule build copied, each with its sha256, then three baseline runs saved. Nothing is overwritten.
3. Colab, L4 (a few minutes of paid compute units; the free T4 is refused): open `notebooks/04_rt_finetune.ipynb` from branch `abraham-pipeline`. Set `EXPERIMENT = "smoke"` and `BRANCH = "abraham-pipeline"`. Run all. You see `experiment smoke @ <commit>: 2 runs, 0 done → smoke__plain__s0__<commit>`, then `dataset dev4: 4 exports + pool-dev4_2026-11-11_62c2924, sha256 ok; view plain; smoke: twine only, about 20 issues`, training, and two lines `saved smoke__..., status done`, each followed by a `checkpoints of ...: training files on this machine's disk deleted` line.
4. Colab: Run all again. You see `2 runs, 2 done: nothing to do`.
5. Colab CPU runtime or laptop: `notebooks/05_evaluate.ipynb` with `EXPERIMENT = "smoke"`. You see the `SMOKE` banner, validation Recall@K for both arms, and both run ids with the commit.
6. Browser: open `CS224W/runs_rounds/`. Two folders `smoke__plain__s0__<commit>` and `smoke__rules__s0__<commit>`, each with `run.json`, `per_candidate.parquet`, `log.txt`.

`experiments/smoke.yaml` trains the real RT-J for 20 steps on about 20 issues of twine at context 256, so its numbers mean nothing. Optional next: `experiments/dev4_rules.yaml` (20 to 45 minutes per run on an A100), to compare with 0.442 (plain) and 0.438 (rules) from the old way.

## Not available yet

These are in the file format but refused with "not available yet". Each is switched on after its own short Colab test.

| feature | switch |
|---|---|
| several tabs sharing one to-do list | `CLAIM = True` in notebook 04 |
| a preprocessing cache on Drive | `cache: true` |
| re-scoring a finished run | `init: run:<run_id>`, `train: false` |
| zero-shot as its own run | `init: rt-j`, `train: false` |

Also later: tiers and unseen repositories from `configs/repos.yaml`, promoting a run to the reported result (`results/current.yaml`), and the report tables in notebook 05.

## Where things live

```
CS224W/                                            the shared Drive folder
  builds/repos/<repo>/<repo>_<date>_<commit>.zip   db/, tasks/, eval_issue_gold.parquet, function_end.parquet,
                                                   provenance.json, fingerprint.txt, results/ (notebook 01's tables)
  builds/rules/<pool>_<date>_<commit>.zip          manifest.json; per repository: rules.parquet, rule_links.parquet
  runs_rounds/<run_id>/                            run.json, per_candidate.parquet, log.txt (checkpoints/ only if asked for)
  runs_rounds/results.csv                          the ledger: one line per run, rebuilt after every run
  runs_rounds/_sheet_recorded/<run_id>.txt         written by --mark-recorded: this run is in the sheet
  runs/<run_id>/                                   runs from before the rounds plan, and from tabs still on older code
  cache/
  ProjectFiles/                                    the old zips (only read from now on)
```

| in git | what |
|---|---|
| `configs/pools.yaml` | rule pools |
| `datasets/<name>.yaml` | which exports and rule build; each zip's sha256 |
| `experiments/<name>.yaml` | one experiment: dataset, model settings, arms, seeds |
| `results/master/<run_id>.csv` | the record of each evaluated run |
| `rule_aware_rt/runs.py`, `rule_aware_rt/evaluation.py`, `rule_aware_rt/ledger.py` | the bookkeeping, the evaluator and the ledger behind the scripts and notebooks |
| `scripts/build_03_amie.py`, `build_04_finetune.py`, `build_05_evaluate.py` | the sources notebooks 03, 04 and 05 are generated from |

`per_candidate.parquet` columns: `repo, tier, split, issue_id, function_id, score, label`, plus `n_gold` (all changed functions of the issue, so recall can be computed from this file alone) and `tiebreak` (the TF-IDF rank, the tie-break notebook 04 has always used). Changing this file's columns, or the `rule_links` columns, needs a pull request that names who reads them.

## Check the whole pipeline on a laptop

```
python scripts/check_pipeline.py
python scripts/check_pipeline.py --only A5
```

It runs every step against a scratch Drive folder with the stub model (no GPU), including three branches at once, and prints PASS, FAIL or SKIP per check. Point `CS224W_DRIVE` at a scratch folder for this, never at the real one.
