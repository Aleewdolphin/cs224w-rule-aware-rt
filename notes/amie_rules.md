# AMIE rules: results and decisions (week 3)

Abraham, 2026-11-09. Notebook `notebooks/03_amie_rules.ipynb` (executed run: `notebooks/runs/03_amie_rules.ipynb`), on notebook 01 exports of twine, jupyter-ai, dynaconf and attrs. Code commit 534b0ca (rule recount, see below), exports from a54bbf6. AMIE 4.0.0, OpenJDK 27, laptop CPU; mining takes under 6 s per run.

## What the notebook does

1. Reads notebook 01's RelBench export for every repo (its only input).
2. Collapses function versions into **lineages** (one id per function, via `previous_version_id`), so rules generalize across versions.
3. Builds facts for AMIE, entity ids prefixed by repo so the repos can be pooled: `calls`, `cochange`, `cochangeOften` (3+ commits), `sameFile`, `sameClass`, `overrides`, `usesClass`, and `changed(issue, function)` for **training issues only**. Every structural fact is dated before the val timestamp.
4. Mines pooled over the four repos and per repo, with `changed` as the only head, at length 3 (one link) and 4 (two relations).
5. **Recounts** every rule's support and confidence from the facts, leaving out bindings where the predicted function is the changed one (AMIE allows them; see "Correction" below).
6. Turns rules of the form `changed(i,g) AND link(f,g) => changed(i,f)` into **RuleLinks** between two shortlisted candidates of the same issue, using only facts dated at or before the issue, and no labels. The link is one relation, a **chain** of two through a third function h, or two **parallel** relations between f and g.
7. Tunes the threshold on validation with a rule-propagation baseline and reports test once.
8. Writes `rules` and `rule_links` into each export, updates `manifest.yaml`, passes `relbench.validate`, and appends AMIE's exact commands to `provenance.json`.

Leakage checks are asserts in the notebook. Mining `changed` facts come from training issues only. Every mining fact is backed by an event before the val timestamp. Every RuleLink of a one-link or parallel rule is backed by facts dated at or before its issue.

## Correction (after the first version of this note): tautological rules

AMIE lets two different variables bind to the same function, and has no option to forbid it. The first version of this note reported `overrides^-1 . overrides` (f and g are both overridden by the same method h) as the strongest rule, at confidence 1.00 with support 96. In `changed(i,g) AND overrides(h,f) AND overrides(h,g) => changed(i,f)` the binding f = g satisfies the body, and the head is then a copy of `changed(i,g)`: all 96 came from that binding, and the real support is 0. Every chain that goes out and back over one relation (`r . r^-1`, `r^-1 . r`) was inflated the same way, e.g. `calls^-1 . calls` 0.27 → 0.11 and `calls . calls^-1` 0.24 → 0.14 (42 pooled two-relation rules, 188 counting the per-repo runs). One-link rules are unaffected (f = g would need a self-loop; the recount matches AMIE exactly and the notebook asserts it).

Notebook 03 now recounts every rule from the facts without those bindings, uses the recounted numbers everywhere, and keeps AMIE's own numbers as `amie_*` columns in `results/amie/`. It also accepts **parallel** rules (two relations between f and g), which it previously skipped because they aren't chains; they turn out to be the confident two-relation rules. **Validation still picks the same pooled one-link rules, so the exported `rules` / `rule_links` hold the same rules and links, and the propagation and coverage results are unchanged;** only the counts and top-rules tables below changed. In the export, `confidence` is now the exact recounted value instead of AMIE's 6-decimal rounding (a change below 1e-6), and `rules` gains a `shape` column.

## How many rules clear each confidence threshold (the Oct 30 decision)

Recounted standard confidence; rules usable as links (`results/amie_rule_counts.csv`; by shape in `results/amie_rules_by_shape.csv`). "2, chain": two links through a third function h; "2, parallel": two relations between f and g.

| rules from | relations | ≥0.05 | ≥0.1 | ≥0.2 | ≥0.3 | **≥0.5** | ≥0.7 |
|---|---|---|---|---|---|---|---|
| pooled | 1 link | 10 | 5 | 3 | 2 | **0** | 0 |
| pooled | 2, chain | 57 | 16 | 1 | 0 | **0** | 0 |
| pooled | 2, parallel | 17 | 12 | 5 | 4 | **2** | 1 |
| twine | 1 link | 7 | 5 | 3 | 1 | **0** | 0 |
| twine | 2, chain | 46 | 22 | 7 | 6 | **2** | 1 |
| twine | 2, parallel | 14 | 12 | 8 | 4 | **0** | 0 |
| jupyter-ai | 1 link | 8 | 7 | 3 | 3 | **0** | 0 |
| jupyter-ai | 2, chain | 50 | 18 | 5 | 2 | **1** | 1 |
| jupyter-ai | 2, parallel | 12 | 9 | 4 | 4 | **2** | 1 |
| dynaconf | 1 link | 10 | 5 | 3 | 2 | **1** | 1 |
| dynaconf | 2, chain | 53 | 23 | 11 | 6 | **2** | 1 |
| dynaconf | 2, parallel | 22 | 16 | 10 | 4 | **1** | 1 |
| attrs | 1 link | 7 | 5 | 1 | 0 | **0** | 0 |
| attrs | 2, chain | 42 | 11 | 1 | 1 | **0** | 0 |
| attrs | 2, parallel | 14 | 11 | 5 | 3 | **0** | 0 |

(Before the recount, the per-repo two-link chains at ≥0.5 were 6 / 4 / 5 / 0 and pooled 1; now 2 / 1 / 2 / 0 and pooled 0.)

**Answer:** AMIE finds very few rules at confidence 0.5 or more. Pooled: none with one link, no two-link chain, and two parallel rules, both about overriding methods in the same file. That supports the plan's fallback: write the rule types by hand and use AMIE only to score them. The parallel rules suggest which hand-written types to start from: a relation restricted to the same file is much more confident than the relation alone.

## Top 15 pooled rules

g is a function the fix changed, f the function the rule predicts, h a third function in a chain (`results/amie_top_rules.csv`). "AMIE conf." is AMIE's own number where the recount differs.

| conf. | support | shape | template | rule |
|---|---|---|---|---|
| 0.93 | 56 | parallel | `overrides^-1 & sameFile` | If g overrides f in the same file, f changes (the parent method changes with its override). |
| 0.65 | 103 | parallel | `overrides & sameFile` | If f overrides g in the same file, f changes (the override changes with its parent). |
| 0.44 | 69 | one link | `overrides^-1` | If g overrides f, f changes. |
| 0.40 | 143 | one link | `overrides` | If f overrides g, f changes. |
| 0.37 | 285 | parallel | `calls & sameFile` | If f calls g in the same file, f changes. |
| 0.31 | 134 | parallel | `calls & cochange` | If f calls g and they changed together before, f changes. |
| 0.26 | 379 | one link | `calls` | If f calls g, f changes. |
| 0.26 (AMIE 0.38) | 138 | chain | `overrides . overrides^-1` | If f and g override the same parent method, f changes. |
| 0.20 | 280 | parallel | `calls^-1 & sameFile` | If g calls f in the same file, f changes. |
| 0.20 (AMIE 0.21) | 217 | chain | `calls . calls` | If f calls h and h calls g, f changes. |
| 0.18 | 132 | parallel | `calls^-1 & cochange` | If g calls f and they changed together before, f changes. |
| 0.18 | 30 | parallel | `calls^-1 & cochangeOften` | ... and they changed together in 3 or more commits. |
| 0.16 | 325 | one link | `calls^-1` | If g calls f, f changes. |
| 0.14 (AMIE 0.24) | 542 | chain | `calls . calls^-1` | If f and g call a common function, f changes. |
| 0.13 | 44 | chain | `overrides^-1 . sameClass` | h overrides f, and h is in g's class. |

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

`rules` (static, no time column): the 5 pooled one-link rules with confidence ≥ 0.1, each with its template, shape, a plain-English description, support, head coverage and standard confidence; the same ids in every repo. `rule_links`: (issue, function f, other function g, rule, confidence, time = issue time), both functions in the issue's shortlist, time written as `datetime64[ns]`.

| repo | links | links per issue | candidates with a link |
|---|---|---|---|
| twine | 31,408 | 365 | 91% |
| jupyter-ai | 96,584 | 589 | 85% |
| dynaconf | 153,080 | 994 | 86% |
| attrs | 51,338 | 369 | 83% |

`sameClass` makes up 80-90% of the links.

## Departures from the proposal and the handoff

- **Recount instead of AMIE's metrics** (see "Correction"): AMIE counts bindings where the predicted function equals the changed one, which makes out-and-back chains look stronger than they are and one rule true by construction.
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
2. **Two-relation rules:** the strongest rules are parallel (`overrides^-1 & sameFile` 0.93, `overrides & sameFile` 0.65, `calls & sameFile` 0.37) but aren't exported, because val picked one-link rules for the propagation baseline. Export those above about 0.2 for RT, where the per-template weight can learn how much to trust them? (An earlier version of this question cited a confidence-1.0 chain rule; that rule was a tautology, see "Correction".)
3. **Threshold:** retune once RT's own validation score is available, instead of the propagation baseline's.

Tracked in TODO.md (medium: rule-link density, two-link rules; low: rule tables lost when 01 reruns).
