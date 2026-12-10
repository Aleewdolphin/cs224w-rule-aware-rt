# Working together

How the three of us (Abraham, Annie, Owen) keep this repo runnable and our numbers trustworthy. Change these rules through a PR like anything else.

## Setup (once per machine)

```bash
git clone https://github.com/Aleewdolphin/cs224w-rule-aware-rt.git
cd cs224w-rule-aware-rt
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                    # includes nbstripout
nbstripout --install --attributes .gitattributes   # one-time git setup: strips notebook outputs on commit
```

- `.venv/` lives in the repo root and is gitignored. Never commit it; everyone builds their own from `requirements.txt`.
- **After pulling a change to `requirements.txt`, rerun `pip install -r requirements.txt`** (fast: installed packages are skipped). The `nbstripout --install` step only needs to happen once per clone.
- macOS python.org installs: if the GREPO download fails with `CERTIFICATE_VERIFY_FAILED`, run `"/Applications/Python 3.x/Install Certificates.command"` once.
- RT (`notebooks/02_rt_colab.ipynb`) needs an L4 or A100 in Colab. The free T4 doesn't work.
- AMIE (`notebooks/03_amie_rules.ipynb`) needs Java 11+ and the AMIE 4.0.0 jar, neither of which pip can install:
  ```bash
  brew install openjdk            # macOS; keg-only, notebook 03 finds /opt/homebrew/opt/openjdk/bin/java
  mkdir -p tools/amie && curl -L -o tools/amie/amie4.0.0.jar \
    https://github.com/dig-team/AMIE/releases/download/v4.0.0/amie4.0.0.jar
  shasum -a 256 tools/amie/amie4.0.0.jar   # bbf65ef5b54f896a7c6d05e3faeaf5b58262e3828e61ae6dc3f3c71c932b8485
  ```
  `tools/` is gitignored (the jar is 96 MB). Set `JAVA=` or `AMIE_JAR=` if yours live elsewhere.

## Branches and pull requests

- `main` always runs and is what we hand in. Nobody pushes to it directly.
- One branch per task ideally, named `fix/...`, `feat/...` or `chore/...`. However if there is a lot of work we can keep it more general (e.g. bugfix-plus-setup that this doc is merged into) Keep branches short-lived (a day or two).
- One branch per experiment, named `exp/...`, started from `main` at the commit the round's baseline ran on (or with that `main` merged in). Each experiment is then compared with the same baseline, and one person's changes stay out of another person's run.
- Merge with a PR and **"Create a merge commit"**, not squash. Every run id ends in the commit it ran from (`e08_sm200__plain__s0__956c758`). A merge commit keeps that commit in `main`'s history, so the run can be rerun; a squash replaces it with a new commit and the run id then points at nothing on `main`.
- Do not delete, rebase or force-push a branch that has runs on Drive. A branch with no runs can be deleted after merging.
- Before opening a PR, update from `main` (`git merge origin/main` if the branch has runs, since a rebase rewrites the commits the run ids name) and re-run whatever you changed.
- Review: Only PRs that change results, data pipeline etc. need approval - else self-merge is fine.

### What a reviewer checks

For a PR that needs approval, one teammate checks these five things and says in the PR which ones they checked:

1. **The numbers reproduce.** The reported numbers match the run files on Drive (`run.json`, `per_candidate.parquet`), and any interval can be recomputed from the saved scores.
2. **No leakage.** Nothing fitted or chosen uses validation or test labels, or anything dated after the issue. Test is not read.
3. **The comparison is fair.** The experiment differs from its baseline only where the PR says it does: list every difference in dataset, steps, seed and settings.
4. **Nothing else breaks.** `python -m pytest` passes on the branch, and the PR does not change what existing datasets, experiments or the baseline run.
5. **The repo's rules hold.** No file a build or run has used is edited, and `per_candidate.parquet` and the `rule_links` columns are unchanged or the PR names who reads them.

## Notebooks

- `nbstripout` removes outputs on commit, so code diffs stay readable and merges don't conflict. Your local copy keeps its outputs.
- **Exception:** `notebooks/runs/*.ipynb` keep their outputs. They are the record of each repo's run.
- All of these rules live in the committed `.gitattributes`. Use `--attributes .gitattributes` as in Setup. A plain `nbstripout --install` writes to `.git/info/attributes`, which overrides `.gitattributes` and would strip `runs/` too.
- Put reusable logic (metrics, shortlist, export) in functions, not loose cells, so it can move into `.py` modules later.

## Building data, running experiments, recording results

**The steps are in `notes/pipeline.md`.** In short:

1. **Build data** on a laptop: `python scripts/build_data.py --repo <repo>` runs notebook 01, `python scripts/build_data.py --rules <pool> --dataset <name>` runs notebook 03 and writes `datasets/<name>.yaml`, `python scripts/build_data.py --publish --dataset <name>` copies the builds to the shared Drive folder. Every build is named `<repo or pool>_<date>_<commit>` and is never overwritten.
2. **Run an experiment** in Colab: write `experiments/<name>.yaml` on your branch, push, open notebook 04 from that branch, set `EXPERIMENT` and `BRANCH`, Run all. Each run writes `CS224W/runs_rounds/<run_id>/` on Drive and prints the line to paste into the team sheet. A tab on older code (a pinned `COMMIT`, or a branch that has not taken main in) still writes to the old `CS224W/runs/`, and those runs never reach `runs_rounds/results.csv`. A push in the middle of a batch gives every run a new id, so Run all then retrains the whole experiment: do not push mid-batch.
3. **Evaluate** with `notebooks/05_evaluate.ipynb` or `python scripts/evaluate.py --experiment <name>`. Branch runs show validation only.
4. **Record** with `python scripts/evaluate.py --experiment <name> --write-master` and commit the new files in `results/master/`.

Rules that keep three people on three branches out of each other's way:

- Nothing on the shared Drive folder is overwritten. Scripts and notebooks write there only through `rule_aware_rt.runs.drive_write`, which refuses an existing path.
- A branch **adds** files in `datasets/`, `experiments/` and lines in `configs/pools.yaml`. It never edits one that a build or a run has used: copy it to a new name.
- `per_candidate.parquet` (what a run saves) and the `rule_links` columns are contracts. Changing either needs a pull request that names who reads them.
- Run `python scripts/check_pipeline.py` (laptop, no GPU, a scratch folder as `CS224W_DRIVE`) after changing anything in the pipeline.

## Generated files and data

| what | where it lives | who regenerates it |
|---|---|---|
| exports and rule builds (`builds/`), run folders (`runs_rounds/`; `runs/` is old history) | shared Google Drive folder `CS224W/`, **not git** | whoever builds or runs; never overwritten |
| `datasets/*.yaml`, `experiments/*.yaml`, `results/master/*.csv` | git | whoever adds them, on their branch |
| `data/grepo/`, `data/relbench/`, `data/rt_pre/` | local only (gitignored); rebuilt by notebook 01 / 02 | anyone |
| `results/*.csv`, `figures/*.png` | git | Abraham |
| `grepo_relbench.zip` (RelBench export for Colab) | shared Google Drive folder, **not git** (see below) | Annie (data pipeline owner) |

- Owners regenerate their files on `main` after a merge, so two branches never fight over them.

### Old way (still works): the Colab zip, via Google Drive

Everything in this section still works as written. The pipeline above replaces it step by step; nothing here was removed. To get an old-style zip from the new builds, run `python scripts/build_data.py --legacy-zip --dataset <name>`.

`grepo_relbench.zip` is notebook 01's RelBench export (`data/relbench/`) for every repo we've run, zipped so notebook 02 can use it in Colab. It's a build output: rebuild it, don't edit it.

**Sharing it**
- One copy lives in Abraham's Drive folder `CS224W/ProjectFiles/`, always named `grepo_relbench.zip` ([CS224W folder](https://drive.google.com/drive/folders/1kMwLg0LWHmHySB1Ltxgo89y3FsjGArOZ); ask Abraham for access). Each of us right-clicks the `CS224W` folder → *Organize → Add shortcut* → *My Drive*, so it appears at `MyDrive/CS224W/`. Older builds stay alongside it with a date and commit in the name (e.g. `grepo_relbench_2026-11-08_21ea255.zip`).
- Notebook 02 then reads `/content/drive/MyDrive/CS224W/ProjectFiles/grepo_relbench.zip` (paths are case-sensitive). Set `USE_DRIVE = True` in its data cell and allow the Drive connection when asked.
- Without Drive access you can still upload the zip by hand (`USE_DRIVE = False`), but you'll have to do it every session.

**Rebuilding it** (after any change to notebook 01, on `main`):
```bash
cd notebooks
for r in twine jupyter-ai dynaconf attrs; do   # any GREPO repos; add more names here
  GREPO_REPO=$r jupyter nbconvert --to notebook --execute 01_grepo_pipeline.ipynb --output /tmp/01_$r.ipynb
done
jupyter nbconvert --to notebook --execute 03_amie_rules.ipynb --output-dir runs   # rules for all repos at once
cd ../data && rm -f grepo_relbench.zip && zip -rq grepo_relbench.zip relbench/
```
Notebook 03 uses every `grepo-<repo>/` folder in `data/relbench/`, so that folder must hold exactly the repos you want in the zip: delete the folder of any repo you are leaving out. It checks that the training issues it mines rules from are the ones notebook 04 trains on. When the set of repos changes, also change the `grepo4` label in notebook 04's `RUN_ID`, or it resumes checkpoints trained on the old set.
If notebook 01's download fails with `CERTIFICATE_VERIFY_FAILED` (python.org Python on macOS), run `export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")` first.
Notebook 03 must run after notebook 01 on **every** repo, since it mines pooled over them and writes `rules` / `rule_links` into each export; rerunning 01 on a repo drops its rule tables until 03 runs again. Each export's `provenance.json` records the commit of each step (and AMIE's exact command lines). When running from a copy that is not a git checkout, set `GIT_COMMIT=<hash>` so provenance stays traceable. Name archived zips `grepo_relbench_<date>_<commit>.zip`.
Then replace the file in the Drive folder, keeping the same name, and post in the team chat which commit it was built from.

**Running notebook 02:** Colab → *Runtime → Change runtime type → L4* (needs Colab Pro or GCP; the free T4 can't run RT) → *Run all*. Check that the quickstart AUROC is about 0.826 before trusting anything else. **Download the result CSVs from the Files panel before the session ends**, then commit them to `results/`.

- When you regenerate results, say in the commit message which commit of the code produced them.
- Never commit files over ~10 MB to git. Exception: paper PDFs in `reading/papers/` (summaries in `reading/README.md`).

## Dependencies

- Add new packages to `requirements.txt` in the same PR that uses them.
- Pin anything that can change our numbers (`relbench`, `relational-transformer`, `pandas`, `scikit-learn`). Leave `torch` unpinned, because Colab ships its own.

## Experiments and results

- Report Recall@1/5/10 on the time split (and the unseen-repo split once it exists). Never tune on test.
- A result counts only if it's reproducible from a commit on `main`: note the commit, the repo(s), the seed and the hardware.
- Write decisions and open questions in `notes/` so they don't get lost in chat.

## To-dos

- Open work items live in `TODO.md`: one bullet each, with an owner once someone picks it up. We may move to GitHub Issues later.
