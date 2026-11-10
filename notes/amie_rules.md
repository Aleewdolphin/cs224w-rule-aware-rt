# AMIE rules: results and decisions (week 3)

Abraham, 2026-11-09. Notebook `notebooks/03_amie_rules.ipynb` (executed run: `notebooks/runs/03_amie_rules.ipynb`), on notebook 01 exports of twine, jupyter-ai, dynaconf and attrs. Code commit b84682c, exports from a54bbf6. AMIE 4.0.0, OpenJDK 27, laptop CPU; mining takes under 6 s per run.

## What the notebook does

1. Reads notebook 01's RelBench export for every repo (its only input).
2. Collapses function versions into **lineages** (one id per function, via `previous_version_id`), so rules generalize across versions.
3. Builds facts for AMIE, entity ids prefixed by repo so the repos can be pooled: `calls`, `cochange`, `cochangeOften` (3+ commits), `sameFile`, `sameClass`, `overrides`, `usesClass`, and `changed(issue, function)` for **training issues only**. Every structural fact is dated before the val timestamp.
4. Mines pooled over the four repos and per repo, with `changed` as the only head, at length 3 (one link) and 4 (two links).
5. Turns rules of the form `changed(i,g) AND path(f,g) => changed(i,f)` into **RuleLinks** between two shortlisted candidates of the same issue, using only facts dated at or before the issue, and no labels.
6. Tunes the threshold on validation with a rule-propagation baseline and reports test once.
7. Writes `rules` and `rule_links` into each export, updates `manifest.yaml`, passes `relbench.validate`, and appends AMIE's exact commands to `provenance.json`.

Leakage checks are asserts in the notebook. Mining `changed` facts come from training issues only. Every mining fact is backed by an event before the val timestamp. Every one-link RuleLink is backed by a fact dated at or before its issue.

## How many rules clear each confidence threshold (the Oct 30 decision)

Standard confidence; rules usable as links (`results/amie_rule_counts.csv`; by shape in `results/amie_rules_by_shape.csv`).

| rules from | length | ≥0.05 | ≥0.1 | ≥0.2 | ≥0.3 | **≥0.5** | ≥0.7 |
|---|---|---|---|---|---|---|---|
| pooled | 1 link | 10 | 5 | 3 | 2 | **0** | 0 |
| pooled | 2 links | 74 | 25 | 8 | 4 | **1** | 1 |
| twine | 1 link | 7 | 5 | 3 | 1 | **0** | 0 |
| twine | 2 links | 64 | 43 | 20 | 12 | **6** | 3 |
| jupyter-ai | 1 link | 8 | 7 | 3 | 3 | **0** | 0 |
| jupyter-ai | 2 links | 65 | 33 | 12 | 9 | **4** | 2 |
| dynaconf | 1 link | 10 | 5 | 3 | 2 | **1** | 1 |
| dynaconf | 2 links | 66 | 33 | 16 | 11 | **5** | 3 |
| attrs | 1 link | 7 | 5 | 1 | 0 | **0** | 0 |
| attrs | 2 links | 53 | 19 | 5 | 2 | **0** | 0 |

**Answer:** AMIE finds very few rules at confidence 0.5 or more (pooled: none with one link, one with two links). That supports the plan's fallback: write the rule types by hand and use AMIE only to score them.

## Top 15 pooled rules

g is a function the fix changed, f the function the rule predicts, h a third function in a two-link rule (`results/amie_top_rules.csv`).

| conf. | support | template | rule |
|---|---|---|---|
| 1.00 | 96 | `overrides^-1 . overrides` | Two overrides of the same parent method change together. |
| 0.44 | 69 | `overrides^-1` | If g overrides f, f changes. |
| 0.40 | 143 | `overrides` | If f overrides g, f changes. |
| 0.38 | 248 | `overrides . overrides^-1` | If f and g override the same parent method, f changes. |
| 0.27 | 614 | `calls^-1 . calls` | If f and g have a common caller, f changes. |
| 0.26 | 379 | `calls` | If f calls g, f changes. |
| 0.24 | 1049 | `calls . calls^-1` | If f and g call a common function, f changes. |
| 0.21 | 241 | `calls . calls` | If f calls h and h calls g, f changes. |
| 0.16 | 325 | `calls^-1` | If g calls f, f changes. |
| 0.15 | 1707 | `sameClass . sameClass` | f and g sit in the same class (through a third method h). |
| 0.14 | 83 | `sameClass . calls^-1` | f is in h's class and g calls h. |
| 0.14 | 73 | `usesClass . calls^-1` | f uses the class that defines h, and g calls h. |
| 0.13 | 44 | `overrides^-1 . sameClass` | h overrides f, and h is in g's class. |
| 0.13 | 386 | `sameFile . overrides` | f is in the same file as h, and h overrides g. |
| 0.13 | 77 | `usesClass^-1 . overrides` | h uses the class that defines f, and h overrides g. |

Co-change rules are weak: `cochangeOften` 0.068, `cochange` 0.058 (pooled, one link).

## Rule propagation vs TF-IDF

Score = TF-IDF + λ × sum over firing rules of confidence × the neighbour's TF-IDF score. Rule source, length, threshold τ and λ were tuned on val pooled over the four repos (`results/rule_propagation.csv`, grid in `results/rule_propagation_tuning.csv`).

| method | val R@1 | val R@5 | val R@10 | test R@1 | test R@5 | test R@10 |
|---|---|---|---|---|---|---|
| TF-IDF | 0.142 | 0.433 | 0.524 | 0.109 | 0.297 | 0.407 |
| Graph smoothing (notebook 01) | 0.123 | 0.439 | 0.546 | 0.120 | 0.327 | **0.424** |
| Rule propagation (pooled, one link, τ 0.1, λ 0.1) | 0.151 | 0.446 | 0.558 | 0.111 | 0.278 | 0.407 |

55 val and 56 test issues. **Rule propagation does not beat TF-IDF on test**; the val gain is within noise.

## Shortlist coverage if rule links chose the neighbours

Val+test, pooled over repos (`results/rule_shortlist_coverage.csv`).

| shortlist | coverage |
|---|---|
| Notebook 01: top 50 text + call/co-change neighbours | **0.847** |
| Top 50 text + rule neighbours | 0.823 |
| Text top-N, same size | 0.829 |

Rule neighbours don't help the shortlist.

## What went into the export

`rules` (static, no time column): the 5 pooled one-link rules with confidence ≥ 0.1, each with its template, a plain-English description, support, head coverage and standard confidence; the same ids in every repo. `rule_links`: (issue, function f, other function g, rule, confidence, time = issue time), both functions in the issue's shortlist, time written as `datetime64[ns]`.

| repo | links | links per issue | candidates with a link |
|---|---|---|---|
| twine | 31,408 | 365 | 91% |
| jupyter-ai | 96,584 | 589 | 85% |
| dynaconf | 153,080 | 994 | 86% |
| attrs | 51,338 | 369 | 83% |

`sameClass` makes up 80-90% of the links.

## Departures from the proposal and the handoff

- **AMIE flags.** In AMIE 4.0, `-ompca` alone doesn't compute standard confidence; it needs `-enstd`. Its defaults `-minis 100` (drops small repos) and `-minc 0.1` (drops low-confidence rules from the output) were changed to `-minis 1 -minc 0`. Full command: `java -Xmx4G -jar tools/amie/amie4.0.0.jar -htr changed -maxad 3 -mins 5 -minhc 0.01 -minis 1 -minc 0 -ompca -enstd -ofile <rules> <facts>`.
- **Self-support filter.** A training fix changes its functions together, so its own commit creates the co-change facts its rule relies on. With those facts, `cochangeOften` has confidence 0.140 (support 859); without them, 0.068 (support 221). We drop facts between two changed functions of an issue that first appear after the issue was filed.
- **Weight on the rule term.** The handoff's plain sum (λ = 1) hurts, down to val R@10 0.22 at low thresholds, because dense rules (same file, same class) swamp the text score. λ ∈ {1, 0.3, 0.1} is tuned on val.
- **Pooled rules chosen up front,** following the proposal's argument that rules transfer to unseen repos and that RT shares the attention weight β_t per template. Per-repo rules are shown on val only. Caveat: during development a per-repo setting chosen on val was briefly evaluated on test (R@10 0.398), before this choice was made.
- **Standard confidence, not PCA:** each training issue's set of changed functions is complete, so PCA's open-world assumption doesn't apply.
- **AMIE version:** 4.0.0 instead of the proposal's 3.5; cite AMIE 3 (ESWC 2020) for the algorithm and footnote the version.
- **MiniAMIE (`-mini`)** was run for comparison only: it ignores `-htr`, approximates support and reports no standard confidence.

## Changes to notebook 01 made along the way

- Co-change uses GREPO's `modified` flag (code really changed) instead of "got a new version". Effect on R@10 of graph smoothing (val / test): twine 0.825 / 0.610 → 0.842 / 0.636, jupyter-ai 0.462 / 0.227 → 0.431 / 0.245, dynaconf 0.326 / 0.259 → 0.406 / 0.297, attrs unchanged.
- `provenance.json` per export (code commit, date; notebook 03 adds AMIE's commands and thresholds).
- `function_end.parquet`, a side file outside `db/` and the manifest (RT must not see end times). Notebook 03 needs it to know which functions exist at an issue's time; reconstructing that from the tables alone over-counts 1.4-1.9×.

## Open questions for Annie and Owen

1. **Link density:** should rule attention and the consistency loss use all links (filter on `confidence`), or should the export drop dense, low-confidence templates such as `sameClass`? RT already sees class membership through `functions.class_id`.
2. **Two-link rules:** the strongest rules (overrides of the same parent method, 1.0) have two links but aren't exported, because val picked one-link rules for the propagation baseline. Export those above about 0.2 for RT, where the per-template weight can learn how much to trust them?
3. **Threshold:** retune once RT's own validation score is available, instead of the propagation baseline's.

Tracked in TODO.md (medium: rule-link density, two-link rules; low: rule tables lost when 01 reruns).
