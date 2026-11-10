# To-dos

Open work items. Add your name when you pick one up; delete it (or move it to "Done") when its PR merges. Each item has a severity (**high** / **medium** / **low**) and, where it applies, a marker in the code: search for `TODO(<name>` to find the spot (all markers below are in `notebooks/01_grepo_pipeline.ipynb`).

## Open

### High

- [ ] **Co-change should use real code changes, not new versions** (owner: Annie/Owen; marker `cochange-modified`, cell 12)
  GREPO gives every function in a touched file a new version; 82% (twine) / 89% (jupyter-ai) of new function versions have identical code. Co-change currently uses `has_prev` ("got a new version"), so it mostly means "same file touched" and overlaps with siblings, and the >30-functions cutoff skips 110 of 278 jupyter-ai commits because of large files rather than mass refactors. GREPO's `modified` column matches real code changes exactly: switch to it, re-run, and compare. Affects the graph baseline, the shortlist, the RelBench `cochange` table and later AMIE rules. **Changes results, so it needs review.**

- [ ] **Check that RT reads our time columns as datetimes** (owner: Annie/Owen; marker `rt-time-dtype`, notebook 01 cell 17 and notebook 02 cell 9) — **do before trusting any RT number**
  RT hides future rows (including the fix's new function versions and co-change pairs) per prediction, but only for time columns it reads as datetimes; `db_cutoff=None` only disables an extra global cut. RT's Rust sampler asserts nanosecond datetimes, and our exports write `datetime64[us]` (pandas 3; Annie's zip too). If preprocessing treats a column as "no timestamp", its rows are "visible from every seed time", i.e. everything leaks. Notebook 02 prints the preprocessing log only on failure, so the warning would be hidden: print it always and check for that message, or cast time columns to `datetime64[ns]` in the export.

### Medium

- [ ] **IDF is fitted on every function version** (owner: Annie/Owen; marker `idf-versions`, cell 10)
  Includes future versions (mild leakage, no labels), and about 85% of versions are unchanged copies from file touches, so tokens in often-touched files get down-weighted. Try fitting on one version per lineage, or only on versions with real code changes (same root cause as co-change: use `modified` / lineage consistently).

- [ ] **Per-issue queries + rank fusion for multi-issue PRs** (owner: unassigned; marker `fusion`, cell 8)
  About 20–28% of PRs link several issues (a few link 10–25). We currently join their texts into one query (`pr_issue_text`), which dilutes each issue under TF-IDF. Instead: one query row per issue, then fuse the rankings per PR with RRF, CombSUM, CombMAX or round-robin. Compare against join on all repos, overall and on multi-issue PRs only. Needs changes to the text baseline (section 4) and the RelBench export. Also decide whether to cap or exclude PRs that link more than about 5 issues.

- [ ] **Shortlist neighbours cost coverage vs. plain top-N text** (owner: Annie/Owen; marker `shortlist-vs-text`, cell 14)
  With fixed issue text, val+test coverage of top 50 + call/co-change neighbours vs. the same number of top TF-IDF matches: jupyter-ai 0.82 vs 0.87, attrs 0.86 vs 0.87, dynaconf 0.75 vs 0.67, twine 1.00 vs 1.00 (`results/combined_shortlist_coverage.csv`). Mixed across repos: neighbours lose on jupyter-ai and attrs, win on dynaconf. Judge pooled across repos, and re-check after the co-change fix; if neighbours still lose, switch the shortlist (and the RelBench `candidates` table) to top-N text. Coverage is the ceiling for RT's Recall. **Changes results, so it needs review.**

- [ ] **Shortlist neighbours are ordered by their own text score** (owner: Annie/Owen; marker `neighbour-order`, cell 14)
  The graph expansion should catch functions text misses, but sorting neighbours by text score puts exactly those last (a function co-changed with 5 top-50 functions loses to one with a single weak link and a slightly better text score). Order by link strength instead (number or weight of links into the top 50). Likely part of why the shortlist loses to top-N text; do together with `shortlist-vs-text`.

- [ ] **Labels at the same timestamp may leak into RT's context** (owner: Annie/Owen; marker `same-time-labels`, cell 17)
  All candidates of an issue share its timestamp. If RT shows context rows with time <= the prediction's time (not <), labels of the same issue's other candidates could be visible. Test empirically: flip context labels and check whether predictions move. Related: `split-by-fix-time` (train fixes landing after val/test issues are filed).

- [ ] **Superseded versions look current in the export** (owner: Annie/Owen; marker `superseded-versions`, cell 17)
  About 90% of `functions` rows (jupyter-ai) are superseded by a newer row, and with no end time RT can't tell which version is current at the issue's time. Export only versions with real code changes (`modified`), shrinking the tables about 6-10x. Same root cause as `cochange-modified`.

### Low

- [ ] **Script to run notebook 01 over all repos** (owner: Annie, data pipeline; suggested file `scripts/run_repos.sh`)
  The notebook handles one repo per run (`GREPO_REPO`), and the per-repo runs, `notebooks/runs/*.ipynb` and the zip were made by hand. A driver script would: run 01 for each repo given (default: twine, jupyter-ai, dynaconf, attrs) with `jupyter nbconvert --execute --output-dir notebooks/runs --output <repo>.ipynb`; keep going if one repo fails and list failures at the end; optionally build `data/grepo_relbench.zip`. Loop around the notebook rather than inside it (cells share globals; memory; per-repo failures). Then point the rebuild loop in CONTRIBUTING.md at the script. Papermill is an alternative to the env var.

- [ ] **Commit the notebook that combines results across repos** (owner: Annie/Owen; no marker, see cell 0)
  Whatever produced `combined_shortlist_coverage.csv` and the pooled 93-issue table isn't in the repo.

- [ ] **Commit the edge-type decoding check** (owner: Annie/Owen; see cell 4)
  The `EDGE_TYPES` mapping has no evidence in the repo. Add a short cell that matches each edge type against the `contain` / `call` / `superclasses` / `previous` columns (about 15 lines).

- [ ] **Partial downloads are silently reused** (owner: Annie/Owen; marker `partial-download`, cell 3)
  Download to a temp file and rename when complete. Matters when adding repos (possibly what happened with tox).

- [ ] **`is_test` regex misses `*-test` packages** (owner: Annie/Owen; marker `test-regex`, cell 5)
  e.g. `jupyter-ai-test/`. For every new repo, list unflagged paths containing "test".

- [ ] **Commit-index assert** (owner: Annie/Owen; marker `commit-assert`, cell 5)
  Also check `end`; use a `{sha: index}` dict instead of `list.index` (too slow for large repos).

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

- [ ] **Duplicate rows in `<repo>_per_issue.csv` after interactive re-runs** (owner: Annie/Owen; marker `per-issue-dupes`, cell 15)
  `per_issue` is a global list appended by every `evaluate()` call. Clean top-to-bottom runs are fine; re-running cell 10 or 12 duplicates rows. Drop duplicates on (issue_key, method) before saving.

## For the write-up

Not code changes; things the report has to say.

- **Scope of the task:** we evaluate PRs whose fix edits at least one existing non-test function. About half of PRs only add code (twine: 199 PRs → 101 with changed nodes → 86 with changed non-test functions).
- **One example = one PR.** Labels are everything the PR changed; when a PR links several issues, their texts are joined.
- **Split:** by the commit the issue was filed at, 80/10/10, separately within each repo.
- **Function text** for TF-IDF is path + qualified name + the first 4,000 characters of code.
- **Small evaluation sets:** 9–16 issues per split per repo; pool across repos and report confidence intervals.

- **Coverage caps RT's Recall.** RT only scores the shortlist, and Recall divides by all changed functions, so RT's Recall can't exceed shortlist coverage (jupyter-ai test about 0.80). Report coverage next to every RT number, ideally also Recall among covered functions.

- **RT gets TF-IDF as an input.** The `candidates` table carries `text_score` and `text_rank`, so "RT beats TF-IDF" means RT improves on TF-IDF. Say so, and ideally add an ablation without those columns.

## Questions for the team

- **Metric:** Recall@K only, or Hit@K too? (Hit@K is one line from the per-issue CSVs.)
