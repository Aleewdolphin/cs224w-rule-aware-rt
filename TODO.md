# To-dos

Open work items. Add your name when you pick one up; delete it (or move it to "Done") when its PR merges. Each item has a severity (**high** / **medium** / **low**) and, where it applies, a marker in the code: search for `TODO(<name>` to find the spot (all markers below are in `notebooks/01_grepo_pipeline.ipynb`).

## Open

### High

- [ ] **Fuse RT and TF-IDF rankings** (owner: Annie; notebook 04 section 5)
  Fine-tuned RT (Recall@10 0.442) and TF-IDF (0.465) win on different repositories (RT on jupyter-ai test and dynaconf / attrs validation), so reciprocal rank fusion (k = 60) of the two rankings is the cheapest way to beat TF-IDF for the milestone. Needs the per-candidate predictions saved, which notebook 04 doesn't do yet.
  Pipeline (`notes/pipeline.md`): in experiment mode notebook 04 saves `per_candidate.parquet` for every run, and TF-IDF is saved the same way as a run of `baselines_<dataset>`. Fusion is then a few lines in notebook 05 over two run folders; no retraining.

### Medium

- [ ] **Choose RT checkpoints by validation Recall@10, not AUROC** (owner: Annie; notebook 04 section 4). Notebook 06 already selects by validation Recall@10.
  AUROC rewards ranking all candidates of all issues, Recall@10 only each issue's top 10, and the two disagree (jupyter-ai test: AUROC 0.68 with rules vs 0.60 plain, Recall@10 0.298 vs 0.314). Also train longer: the rules run's best checkpoint was its last step (480).
  Pipeline: the experiment file has the switch `select_by: val_r10`, refused as "not available yet" until it is built and tested on Colab; `steps` is a setting of the experiment file.

- [ ] **Rule tables alone don't change pooled Recall@10** (owner: Abraham/Owen; notebook 03 section 9, notebook 04 `VARIANT = "rules"`)
  0.438 with rules vs 0.442 plain on 111 issues (one run each, within noise); twine improves (test 0.389 -> 0.492), attrs drops (0.570 -> 0.505). Likely the dense `sameClass` links (next item) crowding the 1024-cell context. Try exporting without `sameClass`, and with the two-relation rules, then rerun 04.
  Pipeline: this no longer needs a new export. The rule build holds every rule down to confidence 0.01, and an experiment arm picks its own threshold: `rule_min_conf: 0.15` keeps the four rules above `sameClass` (0.111). See `experiments/dev4_rules.yaml`.
  Owen's side (PR #6): the consistency loss skips `sameClass` by default (`RT_WITH_RULES`), and `rule_aware_rt.metrics.paired_comparison` puts the difference at -0.004, 95% CI [-0.054, +0.047]. The export and rerun are Abraham's.

- [ ] **Shuffled-links control: does RT use the rule links at all?** (owner: Abraham/Owen; notebook 03 export, notebook 04 `VARIANT = "rules"`)
  RT with rule tables scores the same as plain RT, and published work on graphs fed to language models reports the model leaning on text and ignoring the graph. Test it before reading anything into a rules result. Build a shuffled export: inside each issue, every `rule_links` row keeps its issue, rule, confidence and time but gets a random pair of that issue's candidates (fixed seed), so links per issue and per rule are unchanged and only which functions are linked is destroyed. Test 1 (no training): score the trained rules checkpoint on the shuffled export and compare Recall@10 per issue with the real links, paired. No drop means the model ignores the links, so fix the export or the mechanism before running ablations; a drop means the links carry signal it uses. Test 2, only after a drop: train on shuffled links, to separate "uses the links" from "uses how many links a candidate has". Report the result either way, and repeat the control for rule attention and the consistency loss.

- [ ] **RuleLinks are dominated by same-class links** (owner: Abraham; notebook 03 section 9)
  At the validation-chosen setting (pooled rules, one link, confidence >= 0.1) each issue has 365-994 rule links, and `sameClass` (confidence 0.11) makes up 80-90% of them; RT already sees class membership through `functions.class_id`. Decide with Annie/Owen whether rule attention and the consistency loss should use all links (each carries `confidence`, so they can filter) or whether the export should drop dense, low-confidence templates. Revisit the threshold once RT's own validation score can tune it.

- [ ] **Two-relation rules are mined but not exported** (owner: Abraham; notebook 03 sections 5 and 9)
  The strongest rules combine two relations between f and g (*parallel* rules): `overrides^-1 & sameFile` (0.93, support 56), `overrides & sameFile` (0.65), `calls & sameFile` (0.37), `calls & cochange` (0.31). Chains through a third function are weaker after the recount (`overrides . overrides^-1` 0.26, `calls . calls` 0.20). The rule-propagation baseline picked one-link rules on validation, so the export has only those. Try exporting the two-relation rules above about 0.2 for RT, where the per-template attention weight can down-weight them instead of a fixed formula. (An earlier version cited `overrides^-1 . overrides` at 1.0: a tautology from AMIE binding f = g, fixed in notebook 03 by recounting; see `notes/amie_rules.md`.)

- [ ] **Hierarchy facts for AMIE, for longer-range rules** (owner: Abraham; notebook 03 section 2)
  Every rule joins two functions by one or two links, and containment stops at `sameFile` / `sameClass`: files, classes and directories are not entities, so nothing above the file reaches AMIE (no package or component level, no data or control flow). First step: two pairwise relations from the directory part of `files.path`, `sameDir(f, g)` (different files, same directory) and `sameParentDir(f, g)` (sibling directories). Both are dense, so judge them in two-relation rules (`calls & sameDir`, `cochange & sameDir`) and keep one only if a rule using it reaches confidence about 0.2 with support about 30 and adds links `sameFile` doesn't. If kept, next: files and directories as entities (`inFile`, `inDir`, `subDir`) so rules can chain function -> file -> directory; that needs rule length 6 against 4 today, so time AMIE first. Later options: imports (no table in the export, needs parsing) and shared attribute reads / writes (needs an AST pass).

- [ ] **Links through data at rest: one function writes a store, another reads it** (owner: Abraham; notebook 03 section 2)
  Two functions can be coupled only through a database table, ORM model, named dataset, key or file. GREPO has no store nodes and no reads / writes edges, only the code text and the function -> class edges (`instantiates`), so we would extract this ourselves. Probe first, on kedro and crawlee-python: take store names from the code (model or dataset classes used, SQL table names, string keys passed to load / save / get / set), and count issues with two changed functions that share a store but have no call, same-file, same-class or co-change link. Stop if that is a handful. If it is worth it: stores as entities with `reads(f, S)` / `writes(f, S)` (needs an AST pass); `changed(i,g) & writes(g,S) & reads(f,S) => changed(i,f)` is rule length 4, which we already mine. Paths of 3 and 4 hops (f writes table A, A references B, g reads B) need rule length 5 or 6; time AMIE first. The repos that would test this best are over our 500 MB limit: privacyidea, beets, Flexget (database-backed, by general knowledge; confirm in the code).

- [ ] **IDF is fitted on every function version** (owner: Annie/Owen; marker `idf-versions`, cell 10)
  Includes future versions (mild leakage, no labels), and about 85% of versions are unchanged copies from file touches, so tokens in often-touched files get down-weighted. Try fitting on one version per lineage, or only on versions with real code changes (same root cause as co-change: use `modified` / lineage consistently).

- [ ] **Per-issue queries + rank fusion for multi-issue PRs** (owner: unassigned; marker `fusion`, cell 8)
  About 20–28% of PRs link several issues (a few link 10–25). We currently join their texts into one query (`pr_issue_text`), which dilutes each issue under TF-IDF. Instead: one query row per issue, then fuse the rankings per PR with RRF, CombSUM, CombMAX or round-robin. Compare against join on all repos, overall and on multi-issue PRs only. Needs changes to the text baseline (section 4) and the RelBench export. Also decide whether to cap or exclude PRs that link more than about 5 issues.

- [ ] **Shortlist neighbours cost coverage vs. plain top-N text** (owner: Annie/Owen; marker `shortlist-vs-text`, cell 14)
  After the co-change fix (`modified`), val+test coverage of top 50 + call/co-change neighbours vs. the same number of top TF-IDF matches: jupyter-ai 0.76 vs 0.81, attrs 0.94 vs 0.89, dynaconf 0.77 vs 0.67, twine 1.00 vs 1.00 (`results/combined_shortlist_coverage.csv`; before the fix: 0.82/0.87, 0.86/0.87, 0.75/0.67). Pooled over the 111 val+test issues: 0.847 vs 0.825, so neighbours now win overall but still lose on jupyter-ai, whose shortlists shrank (test 148 -> 114 functions) because real co-change links are sparser. Notebook 03 also reports coverage when rule links pick the neighbours. **Changes results, so it needs review.**

- [ ] **Shortlist neighbours are ordered by their own text score** (owner: Annie/Owen; marker `neighbour-order`, cell 14)
  The graph expansion should catch functions text misses, but sorting neighbours by text score puts exactly those last (a function co-changed with 5 top-50 functions loses to one with a single weak link and a slightly better text score). Order by link strength instead (number or weight of links into the top 50). Likely part of why the shortlist loses to top-N text; do together with `shortlist-vs-text`.

- [ ] **Superseded versions look current in the export** (owner: Annie/Owen; marker `superseded-versions`, cell 17)
  About 90% of `functions` rows (jupyter-ai) are superseded by a newer row, and with no end time RT can't tell which version is current at the issue's time. Export only versions with real code changes (`modified`), shrinking the tables about 6-10x. Same root cause as `cochange-modified`.
  Not a leak, and **don't add an end ("close") time column**: a row's cells are visible whenever the row is, so an end time would tell RT, at issue time, that a later commit (often the fix) changes the function. The leak-free form of "this version was superseded" is a row dated when it happened, and the export already has one: the newer version's row (dated at its `valid_from`) points back through `previous_version_id`, and RT only sees it once it exists. The real problem is context budget: most rows are identical copies from file touches. Collapsing consecutive identical versions (or keeping only `modified` ones) fixes that without leaking.

### Owen: evaluation and loss work from the project plan

- [x] **Recall@K code**: `rule_aware_rt/metrics.py`, used by notebooks 01, 02 and 04 (PR #6).
- [x] **Rule-consistency penalty**: `rule_aware_rt/losses.py`: `rule_semantic_loss` plus the rule-free `count_semantic_loss`, presets per experiment, and `rule_links_by_issue` reading notebook 03's tables (PR #6).
- [ ] **Run the rule loss glue on a real notebook 03 export**: tested on tables with the export's exact columns only; needs Java and the AMIE jar locally.
- [ ] **Training step that scores whole issues** (with Annie): every loss except plain BCE needs it; RT's `rt.train` samples rows independently.
  Built: `rule_aware_rt/issue_training.py` and notebook 06 (`scripts/build_06_issue_train.py`). Tested on CPU with a stub model (exact chunked gradients, RT's optimizer recipe and weight average, selection, resume) and against RT's real sampler on twine (every row aligned with its label). **Not yet run on a GPU**: RT-J's attention has no CPU backward. Next: one `PLAIN_RT` run in notebook 06, which should land near notebook 04's plain RT (0.442) before the other rows mean anything; then `RT_NO_RULES`, then the rules rows, 2-3 seeds each.
- [ ] **Step loss for next-function prediction, with STOP**: `listwise_loss` covers step 0 without STOP.
- [ ] **Evaluation on the unseen-repository test set**: the repositories aren't chosen yet. Pipeline: datasets already carry a tier per repository (`familiar` / `unseen`), unseen repositories are refused in a rule pool, and their numbers are shown only for runs whose commit is on main.
- [ ] **Ablation runner and significance tests across seeds**: `paired_comparison` covers issue-level tests; no runner, no repeated seeds yet. Pipeline: the runner is an experiment file (`grid: arm x seed`) run by notebook 04; notebook 05 / `rule_aware_rt/evaluation.py` report mean ± sd over seeds and the paired test against `baseline_arm`. Owen to check the statistics.
- [ ] **Subset studies as code**: fix size and per repo were done once by hand (Nov 10: RT beats TF-IDF on 5+ function fixes, R@10 +0.078, 23 wins / 5 losses).
- [ ] **Rule-violation analysis**: placeholder in `rule_aware_rt/metrics.py` section 5.

### Low

- [x] **Rerunning notebook 01 drops a repo's rule tables** (owner: Abraham; notebook 03). Closed by the pipeline: run through `scripts/build_data.py`, notebook 03 writes a separate rule build and leaves the exports alone; a dataset whose exports do not match its rule build is refused. Still true when both notebooks are run by hand.
  01 rewrites `manifest.yaml` and `db/`, so `rules` / `rule_links` disappear until 03 runs again over all repos. Fine while 01 and 03 always run together (CONTRIBUTING rebuild loop); fold into the driver script (`run_repos.sh` item below).

- [x] **Script to run notebook 01 over all repos** (owner: Annie, data pipeline; suggested file `scripts/run_repos.sh`). Done as `scripts/build_data.py` (`--repo`, `--all-missing --jobs N`): one process per repository, executed notebooks saved to `notebooks/runs/`, failures listed at the end, existing exports skipped, zips named and fingerprinted. See `notes/pipeline.md`.
  The notebook handles one repo per run (`GREPO_REPO`), and the per-repo runs, `notebooks/runs/*.ipynb` and the zip were made by hand. A driver script would: run 01 for each repo given (default: twine, jupyter-ai, dynaconf, attrs) with `jupyter nbconvert --execute --output-dir notebooks/runs --output <repo>.ipynb`; keep going if one repo fails and list failures at the end; optionally build `data/grepo_relbench.zip`. Loop around the notebook rather than inside it (cells share globals; memory; per-repo failures). Then point the rebuild loop in CONTRIBUTING.md at the script. Papermill is an alternative to the env var.

- [ ] **`is_test` regex misses test files outside `tests/`** (owner: Annie/Owen; marker `test-regex`, cell 5). **Raise to medium: it affects labels.**
  Checked on all four repos (Nov 10). twine and attrs: nothing missed. jupyter-ai: 9 function versions in `packages/jupyter-ai-test/`, none labelled. **dynaconf: 343 missed, and 16 gold labels in 8 issues are test code** (`tests_functional/.../tests.py` 11, `example/django_example/polls/tests.py` 4, one in `tests_functional/custom_loader/`). The regex needs `tests_*/` directories and `tests.py` files, but must keep `dynaconf/vendor/click/testing.py` (library code) unflagged. Changes dynaconf's labels and results, so it needs review and a rerun of 01, 03 and 04.

- [ ] **Split by filing time, not fix time** (owner: Annie/Owen; marker `split-by-fix-time`, cell 8)
  A train issue's fix can land after val/test issues are filed. Harmless for the baselines; check together with the RT leakage question (`db_cutoff=None`) before RT uses train labels as context.

- [ ] **Zero-score ties ordered by node id** (owner: Annie/Owen; marker `zero-ties`, cell 10)
  Functions with no shared tokens are ranked oldest first. Consider random tie-breaking with a fixed seed.

- [ ] **Function -> class call edges (instantiations) as a link type** (owner: Annie/Owen; marker `calls-instantiation`, cell 12)
  The calls link keeps only function -> function edges; 691 of 4,867 call edges on twine are function -> class (e.g. `_make_package -> PackageFile`). Try them as a separate link. Note the export shows the same pattern: on jupyter-ai, `calls` (function -> function) has 1,017 rows vs. 10,065 in `instantiates` (function -> class), so GREPO seems to resolve many method calls to the class.

- [ ] **Sibling links are very dense** (owner: Annie/Owen; marker `dense-siblings`, cell 12)
  47,815 sibling links on twine; the neighbour mean averages over whole files. Try same-class only, or weighting by 1/sibling count.

- [ ] **Shortlist links don't match the evidence** (owner: Annie/Owen; marker `shortlist-links`, cell 14)
  The shortlist uses calls + co-change and no siblings; the section 5 grid search picked calls = 0, siblings = 0.25, co-change = 1.0. Ranking usefulness isn't coverage usefulness, so measure coverage per link type and choose from that.

## For the write-up

Not code changes; things the report has to say.

- **Scope of the task:** we evaluate PRs whose fix edits at least one existing non-test function. About half of PRs only add code (twine: 199 PRs → 101 with changed nodes → 86 with changed non-test functions).
- **One example = one PR.** Labels are everything the PR changed; when a PR links several issues, their texts are joined.
- **Split:** by the commit the issue was filed at, 80/10/10, separately within each repo.
- **Function text** for TF-IDF is path + qualified name + the first 4,000 characters of code.
- **Small evaluation sets:** 9–16 issues per split per repo; pool across repos and report confidence intervals.

- **Coverage caps RT's Recall.** RT only scores the shortlist, and Recall divides by all changed functions, so RT's Recall can't exceed shortlist coverage (jupyter-ai test about 0.80). Report coverage next to every RT number, ideally also Recall among covered functions.

- **RT gets TF-IDF as an input.** The `candidates` table carries `text_score` and `text_rank`, so "RT beats TF-IDF" means RT improves on TF-IDF. Say so, and ideally add an ablation without those columns.

- **Rules (notebook 03).** Mined with AMIE 4.0.0 (cite AMIE 3, ESWC 2020; the proposal says 3.5, footnote it). We filter on *standard* confidence: each training issue's set of changed functions is complete, so PCA confidence's open-world assumption doesn't apply. AMIE 4.0 needs `-enstd` to compute it, and `-minis 1 -minc 0` so small repos and low-confidence rules aren't dropped by its defaults.
- **Self-support.** A training fix co-changes its own functions, so naive mining lets each label support its own co-change rule: `cochangeOften` confidence 0.140 with those facts vs 0.068 without (support 859 vs 221). We drop facts between two changed functions of an issue that appear after the issue was filed.
- **How many rules clear 0.5 (Oct 30 decision).** One-link rules: none, pooled or per repo, except one on dynaconf (the strongest pooled is `overrides`, 0.44). Two-relation rules: no chain (after recounting without AMIE's f = g bindings, which had made `overrides^-1 . overrides` look like 1.0), and two pooled *parallel* rules, both about overriding methods in the same file (0.93, 0.65). So AMIE finds few confident rules, which supports the plan's fallback: hand-written rule types, scored by AMIE.
- **Rule propagation does not beat TF-IDF on test.** Pooled val+test: val R@10 0.558 vs 0.524 (TF-IDF), test 0.407 vs 0.407; graph smoothing from 01 is better on test (0.424). The plain sum over rules (lambda = 1) hurts (val R@10 0.22 at low thresholds) because dense rules swamp the text score.

## Please double-check (Nov 10 RT runs)

- **GPU and step counts.** Both runs are named `ctx1024_steps480`, but the plain run was on an L4 (Colab assigned it despite selecting A100) and its best checkpoint was step 280; confirm it ran all 480 steps before comparing it with the rules run (best step 480).
- **Rules zip provenance.** `grepo_relbench.zip` was rebuilt by Annie on Nov 9 from commit `32acd2f` (01 on all four repos, then 03); `results/amie*` and `results/rule_*` regenerated unchanged. The `grepo_relbench.zip` in Drive's `CS224W/ProjectFiles/` should be this build (24.0 MB), not the pre-fix export with the same name.
- **Zero-shot RT changed between the two runs** (Recall@10 0.255 plain vs 0.227 rules) although the model is the same, which is expected because it reads the rule tables; worth a look if anyone sees it differently.

## Please double-check (Nov 11 six-repo runs)

- **First rules attempt was a silent rerun of plain.** After plain finished, the rules run was started in the same Colab machine after "Restart session", which keeps `/content`. Notebook 04 skipped preprocessing because `/content/rt_pre/grepo-*/meta.json` already existed, so it trained on plain data and reproduced plain's numbers exactly. That run's Drive folder was renamed and the run redone on a fresh runtime; the reported rules run has different zero-shot numbers (Recall@10 0.215 vs 0.229) and best step 880 vs 440. Notebook 04 now preprocesses into `/content/rt_pre_<DATASET>_<VARIANT>`.
- **Rule-link density.** Six-repo rule links are very dense (median 1,660–8,203 per issue) at the validation-chosen threshold 0.05; threshold 0.10 keeps 5 rules with nearly the same validation score (0.425 vs 0.440) and may suit RT's 1024-cell context better.
- **Multi-shard snapshots.** Pylint (and networkx) were skipped because their GREPO snapshots are split into two arrow files, and notebook 01 only reads `data-00000-of-00001.arrow`.

## Questions for the team

- **Metric:** Recall@K only, or Hit@K too? (Hit@K is one line from the per-issue CSVs.)

## Done

- [x] **Labels at the same timestamp may leak into RT's context** (owner: Owen; was `same-time-labels`, medium)
  They don't. RT's sampler never puts a task (label) row with exactly the prediction's timestamp into the context: `same_horizon_task_row` and `edge_same_horizon_task` in `rustler/src/fly.rs` (RT v1.11.0, commit cf91f45, the PyPI version notebook 04 installs) apply to seed selection, random walks, edge expansion and the BFS. Other rows are visible up to and including the prediction's time. So an issue's candidates, which share its timestamp, never see each other's labels. **Do not add a timestamp tiebreak** (distinct times per candidate): later candidates would then see earlier ones' labels. The comment in notebook 01's export cell now says this. Still open and separate: `split-by-fix-time`.

- [x] **Commit the notebook that combines results across repos** (owner: Owen; low)
  `scripts/combine_results.py` rebuilds `results/combined_shortlist_coverage.csv` byte for byte from the per-repo CSVs and adds `results/combined_baselines.csv` (Recall@1/5/10 per method for val, test and val+test). `tests/test_combine_results.py` fails if either goes stale.

- [x] **Commit the edge-type decoding check** (owner: Owen; low)
  New cell after notebook 01's graph cell asserts it on every run. On all four repos, contains, inherits and previous-version match their columns exactly in both directions; calls are the `call` column plus links to other versions of the same callees (84% of call edges in the column on twine, 65% on dynaconf), every extra edge explained.

- [x] **Partial downloads are silently reused** (owner: Owen; was `partial-download`, low)
  Notebook 01 downloads to `<name>.part` and renames when complete. Files from before this change aren't re-checked.

- [x] **Commit-index assert** (owner: Owen; was `commit-assert`, low)
  Dict lookup instead of `list.index`, and end times are checked too (`end_commit` is `"none"` for nodes alive at the last commit). Holds on all four repos.

- [x] **Duplicate rows in `<repo>_per_issue.csv` after interactive re-runs** (owner: Owen; was `per-issue-dupes`, low)
  Notebook 01 keeps the latest row per (issue, method) before saving; `combine_results.py` refuses duplicates.

- [x] **Check that RT reads our time columns as datetimes** (owner: Annie; was `rt-time-dtype`, high)
  RT's preprocessing log for the fixed export shows column statistics computed "from 69/85 rows up to val_timestamp" and no "no timestamp" warning, so the `datetime64[us]` columns are read as times and future rows stay hidden. Casting to `[ns]` is no longer needed for correctness.

- [x] **Fine-tune plain RT and RT with rule tables** (owner: Annie; notebook 04)
  On 111 val+test issues, Recall@1/5/10: plain 0.105 / 0.303 / 0.442, with rule tables 0.104 / 0.293 / 0.438, TF-IDF 0.125 / 0.365 / 0.465, zero-shot 0.038 / 0.170 / 0.255. CSVs in `results/rt_finetune_{plain,rules}_ctx1024_steps480.csv`; write-up in `notes/milestone_annie_draft.md`.

- [x] **Six-repo build and RT runs** (owner: Annie; branch `annie-6repo`)
  Flask and poetry added (210 val+test issues), AMIE re-mined over all six (9 rules), notebook 04 run with `DATASET = "6repo"` (960 steps). Recall@10 pooled: plain RT 0.359, with rule tables 0.339, TF-IDF 0.376, graph smoothing 0.409 (significantly above plain RT, p = 0.015). Plain RT vs TF-IDF and rules vs plain are not significant. Outputs in `results/6repo/` and `results/rt_finetune_*6repo*`; write-up in `notes/milestone_annie_draft.md`.

- [x] **Co-change should use real code changes, not new versions** (owner: Abraham; was `cochange-modified`, high)
  Co-change now uses GREPO's `modified` flag. Effect on val/test (old -> new R@10 of TF-IDF + graph smoothing): twine test 0.610 -> 0.636, jupyter-ai val 0.462 -> 0.431 / test 0.227 -> 0.245, dynaconf val 0.326 -> 0.406 / test 0.259 -> 0.297, attrs unchanged (the grid search picks no graph term). Mass-refactor cutoff now skips 1-13 commits per repo instead of 110 of 278 on jupyter-ai.
