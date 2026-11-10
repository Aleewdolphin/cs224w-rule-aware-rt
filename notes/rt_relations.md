# RT-J, how it sees our schema, relations and rules as links, AMIE, fine-tuning, and scope (for Annie and Owen)

Abraham, 2026-11-09. Sources: RT-J's model card and `config.json` on Hugging Face (`stanford-star/rt-j`), RT's source (`src/rt/model/net.py` in `stanford-star/relational-transformer`, main branch), our export's `manifest.yaml`, the GREPO paper and its file listing on ModelScope (`qingpingmomo/Grepo`), our four exports, and the papers listed at the end (abstracts and first pages only, not full reads). Nothing here has been run on a GPU (notebook 02 has not been executed yet); section 5's statistics were computed on CPU from the exports and GREPO's raw files.

## 1. What notebook 02 runs

Notebook 02 loads the released **RT-J** checkpoint and runs it **zero-shot**: no fine-tuning, no optimizer anywhere in the notebook. "Zero-shot" means the weights never change; RT still learns in context from rows it samples, including **labels of earlier candidates**, so the `same-time-labels` check applies even here.

| | RT-J |
|---|---|
| Parameters | 85.6M (85,562,530), bf16, about 171 MB |
| Architecture | 12 blocks, `d_model` 512, 8 heads, feed-forward 2048 |
| Text | `all-MiniLM-L12-v2` (384-dim), frozen and run in preprocessing, not part of the 85.6M |
| Loss | Huber (one model for classification and regression) |
| Pretraining | PluRel, then "the Join" (not RelBench; RelBench is where it's evaluated) |
| Papers | RT-J (NeurIPS 2026); RT (ICLR 2026, the original 22M model) |

Notebook 02's settings: context 2048 cells (RT-J's default is 8192), local context 256, BFS width 32, 10,000 walks of length 20, `prefer_latest`. Needs an Ampere GPU (L4/A100) for bf16.

**Tokens are cells, not words.** One token is one (row, column) value. A text cell becomes **one** MiniLM vector, so a function's whole source code is one token, cut off at MiniLM's input limit. Worth measuring how many function bodies get truncated before fine-tuning; a separate signature or docstring column may help more than anything else.

## 2. How RT sees our schema

Every block runs three masked attentions (`RelationalBlock.attn_types = ["col", "feat", "nbr"]`):

| attention | a cell attends to |
|---|---|
| `feat` | its own row, plus the rows its foreign keys point to (one hop up) |
| `nbr` | rows whose foreign keys point to its row (one hop down) |
| `col` | the same column (same table) in other rows |

Our hierarchy and relations are all foreign keys, so each is a short path:

| relation | path | hops |
|---|---|---|
| function in class, class in file | function → class → file | 1 each |
| same class / same file (AMIE's `sameClass`, `sameFile`) | f → class ← g | 2 |
| calls, co-change, rule link | f ← edge row → g | 2 |
| issue ↔ function | candidate row → issue, candidate row → function | 1 each |

RT-J has 12 layers, so depth isn't the limit. Two other things are:

1. **Context sampling.** A link only exists for RT if both rows land in the sampled context. A file with 200 functions can't fit all its children at context 2048.
2. **RT can't tell which foreign key a link came through.** The mask only records "these rows are linked" (`kv_in_f2p`, `q_in_f2p` are set membership over row ids). RT knows a neighbour's **table**, because table and column names are embedded, but not its **role**:
   - `calls`: caller and callee look the same, so call direction is lost. AMIE says direction matters (`calls` 0.26 vs `calls^-1` 0.16).
   - `inherits`: child and parent class look the same.
   - `functions.parent_function_id` vs `previous_version_id`: "the function I'm nested in" and "my older version" are both just a functions row.
   - Hierarchy across tables (function → class → file) is unaffected, because every level is a different table.

Unchecked: how RT's preprocessing treats null foreign keys (module-level functions have no `class_id`). Expected to mean "no link"; confirm on the first Colab preprocess run, along with the `rt-time-dtype` warning.

## 3. Relations and rules as entities in their own right

Short answer: **yes, and the export already does half of it.** The term is *reification*: turn a relation (or a rule) into a row/node, so it can carry attributes and be linked to.

What's already reified:

- **Each edge is a row.** `calls`, `cochange`, `inherits`, `instantiates` and `rule_links` rows are edges turned into rows, and RT attends to them as rows.
- **Each rule is a row.** `rules` holds template, plain-English description, support, head coverage and confidence; `rule_links.rule_id` points at it, so RT reads a rule's description and confidence through one `feat` hop.
- **Each rule firing is a row.** A `rule_links` row ties together the issue, f, g and the rule. That's a hyper-relational fact (a triple with extra context), in StarE's terms.

What isn't reified yet:

- **Relation types.** Each relation is its own table, so "calls" exists only as a table name. Nothing links a rule to the relations in its body (`calls^-1 . calls` is just a text string in `rules.template`).
- **Roles** (caller vs callee), per section 2.
- **Evidence.** A rule link doesn't point at the facts (the call row, the class) that made the rule fire.

### Options

| option | change to the export | what it buys | cost |
|---|---|---|---|
| A. **Relation-type table** | `relation_types` (id, name, description); `rule_atoms` (rule_id, position, relation_type_id, inverse) | Rules connect to the relations they're built from: RT can see that two rules share `calls`, and a rule from an unseen repo is described by known relation types (ULTRA's idea: represent a relation by its interactions with other relations, not by a learned id) | 2 extra tables; rule → relation is 2 hops |
| B. **Role rows** | Split each directed edge into end rows with a `role` cell (caller / callee, child / parent) | Restores direction for plain RT | Every edge costs 2-3 rows of context instead of 1 |
| C. **Evidence links** | `rule_link_evidence` (rule link → the fact rows that fired it) | RT can check whether the evidence is recent or strong | Many rows; dense templates (`sameClass`) blow up |
| D. **Rule attention reads the rule row** | No export change. Compute the bias as β = MLP(embedding of the rule's row) instead of one free β_t per template | Rules unseen in training (new repo, new template) still get a sensible weight, and the bias can encode direction (f → g under rule t), which RT's own mask can't | A small MLP; a natural ablation against the lookup-table β_t |

My suggestion: **D** for the rule-aware model (it's in our own code, costs no context, and fixes the direction problem where we need it), **A** if we export two-link rules (open question 2 in `notes/amie_rules.md`), and B/C only if plain RT turns out to need them. Any of these is a change to the proposal's design, so it's Annie's call for the model and Owen's for anything that touches the consistency loss.

### Rules as relational links (derived relations)

A rule `changed(i,g) ∧ body(f,g) ⇒ changed(i,f)` has two parts:

- **The body `body(f,g)` is itself a relation between two functions,** and it doesn't depend on the issue. In database terms it's a view (a join query); materialize it and it's an edge table like `calls`.
- **The issue part** (`changed(i,g)`, i.e. "g is in the fix") is what the model supplies at prediction time: it's the thing being predicted.

So yes, every rule body can be a relational link. What that link adds depends on the rule's shape:

| shape | example | as a link |
|---|---|---|
| one link | `calls(f,g)` | **Nothing new structurally**: it's the existing `calls` table. The rule only adds a confidence (0.26) to it. |
| chain of two links | `calls(f,h) ∧ calls(h,g)` | A **shortcut edge** f → g that skips h: RT sees it in one hop instead of four (via two `calls` rows and h), and needn't sample h into the context. Same idea as metapath neighbours in heterogeneous GNNs (HAN). |
| two parallel relations | `overrides(f,g) ∧ sameFile(f,g)` | A **filtered edge**: the intersection of two relations. Often much more confident than either alone (section 4). |

Our current `rule_links` table is **issue × pair**: one row per (issue, f, g, rule) for both functions in the issue's shortlist (365-994 rows per issue). For the five exported one-link rules, those rows repeat edges RT already has in `calls`, `sameClass` etc., plus the issue id and a confidence. An alternative export: **`rule_edges(function_id, other_function_id, rule_id, confidence, valid_from)`**, issue-independent, with `valid_from` the time the body became true. It holds only shortcut and filtered edges (chains, parallel rules), and rule attention and the consistency loss look up the edges among an issue's candidates at prediction time. That's smaller, has no per-issue duplication, and is the natural home for two-link rules. Trade-off: the per-issue table is what the proposal describes, and it makes "which rules fired for this issue" a plain query.

## 4. How AMIE mines rules, and a correction to notebook 03's two-link results

### The algorithm (AMIE, WWW 2013; AMIE+, VLDB J 2015; AMIE 3, ESWC 2020)

**Input:** a set of facts `subject relation object`. Ours: `calls`, `cochange`, `cochangeOften`, `sameFile`, `sameClass`, `overrides`, `usesClass` between function lineages, and `changed(issue, function)` for training issues.

**Rules it looks for (the "language bias"):** one head atom, a body of atoms, **connected** (atoms share variables) and **closed** (every variable appears at least twice). No constants unless `-const`. With `-htr changed` the head is always `changed(?a, ?b)`. Length is counted in atoms, head included (`-maxad`): 3 atoms = `changed(?a,?f)` + one link; 4 atoms = two links, either in a chain or in parallel.

**Search:** a queue, starting from the bare head `changed(?a,?b)`. Repeatedly take a rule and refine it by adding one atom with one of three operators:

| operator | adds | example |
|---|---|---|
| dangling atom | an atom with one existing and one **new** variable | `changed(?a,?b) ⇐ changed(?a,?f)` |
| closing atom | an atom between two **existing** variables | `… ∧ calls(?b,?f)` (now closed) |
| instantiated atom | an atom with a constant (`-const`, off for us) | `… ∧ sameFile(?b, utils.py)` |

Each refined rule is kept in the queue only if its **support** (number of distinct (a, b) pairs the rule predicts correctly) is at least `-mins` and its **head coverage** (support ÷ number of `changed` facts) at least `-minhc`. That pruning is safe because **adding an atom can only lower support**, never raise it. Confidence can go up or down, so it can't be used to prune the search. A closed rule is **output** if it passes the confidence thresholds and (skyline pruning) its confidence beats every parent it was refined from. A rule with confidence 1 ("perfect") isn't refined further.

**Counting:** support and confidence are join queries over the facts, kept in memory with indexes on every ordering of (subject, relation, object). AMIE 3's contribution is computing them **exactly** and fast (lazy evaluation, query planning, parallel workers), where AMIE+ approximated.

**The two confidences:**

- *Standard* = support ÷ number of (a, b) pairs the body predicts (anything not known is false).
- *PCA* (partial completeness) counts a prediction (a, b) as wrong only if a has **some** known `changed` fact. Our bodies always contain `changed(?a,?f)`, so every predicted issue has known changed functions and PCA brings nothing; standard is the right measure (as `notes/amie_rules.md` says).

### The correction: the confidence-1.0 rule is a tautology

AMIE lets **different variables bind to the same entity**, and has no option to forbid it (checked against `amie4.0.0.jar -help`). The top pooled rule

```
changed(?a,?f) ∧ overrides(?i,?b) ∧ overrides(?i,?f)  ⇒  changed(?a,?b)
```

is satisfied by **?b = ?f**, and then the head is a copy of the body's `changed(?a,?f)`. Recounted without that binding, its support drops from 96 to **0**: all 96 were the tautology. It also wasn't "two overrides of the same parent method", as `notes/amie_rules.md` describes it; the template `overrides^-1 . overrides` means f and g are both **overridden by** the same method h.

Any chain that goes out and back over the same relation (`r . r^-1`, `r^-1 . r`) has this problem. Recount of all 209 pooled two-link rules (it reproduces AMIE's support and body size exactly when the ?b = ?f bindings are kept):

| template | AMIE conf. (support) | without ?b = ?f |
|---|---|---|
| `overrides^-1 . overrides` | 1.00 (96) | **0.00 (0)** |
| `overrides . overrides^-1` | 0.38 (248) | 0.26 (138) |
| `calls^-1 . calls` | 0.27 (614) | 0.11 (195) |
| `calls . calls^-1` | 0.24 (1,049) | 0.14 (542) |
| `calls . calls` | 0.21 (241) | 0.20 (217) |

One-link rules are unaffected (?b = ?f would need a self-loop, and the facts have none), so **the exported `rules` / `rule_links` tables and the rule-propagation results (one-link rules) are correct.**

**Fixed in PR #3** (notebook 03 code commit 534b0ca, results c39d11b, notes aca4514). Notebook 03 now recounts every rule from the facts without those bindings, keeps AMIE's numbers as `amie_*` columns, accepts parallel rules as link templates, and gives the same output on every run. What changed:

- Pooled two-link **chains** at ≥ 0.5: 1 → **0**. Per repo: 6 / 4 / 5 / 0 → 2 / 1 / 2 / 0 (twine / jupyter-ai / dynaconf / attrs).
- Validation still picks the same pooled one-link rules, so the export holds the same rules and links, and propagation and coverage results are unchanged. Export `confidence` is now the exact recount instead of AMIE's 6-decimal rounding (a change below 1e-6), and `rules` gains a `shape` column.
- `notes/amie_rules.md` has a "Correction" section, corrected counts (one link / chain / parallel) and top-15 tables, and a rewritten open question 2.
- **New finding:** the confident two-relation rules are the **parallel** ones, which notebook 03 didn't count as usable before because they aren't chains: `overrides(g,f) ∧ sameFile(f,g)` **0.93** (support 56: the fix changes a method g that overrides f in the same file, so the parent f changes too), `overrides(f,g) ∧ sameFile` 0.65 (103: the child changes with its parent), `calls(f,g) ∧ sameFile` 0.37 (285), `calls(f,g) ∧ cochange` 0.31 (134). Here g is the changed function and f the predicted one, as in `notes/amie_rules.md`. Each is a direct link between f and g, so it fits `rule_links` (or `rule_edges`) as easily as a one-link rule. In the pooled count at ≥ 0.5, these parallel rules are the only two-relation rules left (2).

## 5. Fine-tuning: recommendation

Every model the proposal compares except zero-shot RT-J needs training: plain RT fine-tuned (the "no rules" baseline), rule-aware RT, and the ablations. Rule attention (β_t) and the consistency loss only exist during training.

**RT's own recipe** (`examples/finetune/run.py`, `plan.py`): full fine-tune from the checkpoint, Muon optimizer, lr 5e-4, weight decay 0.1, batch 256, up to 50,000 steps with early stopping after 10,000 without improvement, evaluated every 100 steps on 1,024 val rows, SWA weights (momentum 0.9999), training contexts of 128-1,024 cells. It then tunes the context setting, refits on train+val, and scores an 8-seed ensemble on test. That's where the "6.4 A100-hours per task" comes from.

**Suggested notebook split:**

| notebook | job | output |
|---|---|---|
| `04_rt_finetune.ipynb` (new, Colab) | Trains one variant, chosen by flags (`USE_RULE_TABLES`, `RULE_ATTENTION`, `CONSISTENCY_LOSS`, `SEED`) | Checkpoint (`.safetensors`) + config + provenance to Drive `CS224W/ProjectFiles/checkpoints/<variant>_<seed>/` |
| `02_rt_colab.ipynb` (becomes inference only) | Loads **any** checkpoint: `stanford-star/rt-j` for zero-shot, or a path from 04. Same preprocessing, same Recall@K code for every model | `results/rt_<variant>.csv` |

Why split: every model gets scored by exactly the same evaluation code, training (hours, may get interrupted) is separate from evaluation (minutes), and the zero-shot run is just "02 with the released checkpoint". Shared code (data loading, Recall@K) could move into a small module both notebooks import, so it isn't copied.

**A lighter recipe** to start (to tune, not settled):

- Pool all four repos into one run (`db_task_list` takes a list), on `candidate-changed`, train split only.
- Context 1,024 (RT's fine-tune size), eval at 1,024 too.
- A few thousand steps with early stopping, selection on **val Recall@10** (our metric) rather than AUROC.
- Skip the train+val refit; 3 seeds instead of an 8-seed ensemble.
- Measure throughput on an L4 first (notebook 02 already records `candidates_per_s`), then set the step budget.
- Same recipe and seeds for every variant, or the comparison means nothing.

**Where the rule mechanisms go:**

- Plain RT and "RT + rule tables" can probably use RT's training entry point (`rt.train`) as is; the only difference is whether `rules` / `rule_links` are in the manifest.
- Rule attention needs a change to RT's model: attention runs through PyTorch `flex_attention` with a `block_mask` (`net.py`, `MaskedAttention`). `flex_attention` also accepts a `score_mod` function, which is the natural place to add β to the score between two cells linked by a rule.
- The consistency loss needs its own training loop (or a hook in RT's), because RT's loss is fixed (Huber).

**Before any fine-tuning:** fix `rt-time-dtype` and check `same-time-labels` (TODO.md); a leak would make every fine-tuned number look too good.

## 6. Scope: our four repos are small, and the LLM question

### How big the changed sets are

Notebook 01's labels (non-test functions), 543 issues over the four repos:

| | twine | jupyter-ai | dynaconf | attrs | all |
|---|---|---|---|---|---|
| changed functions per issue, median | 2 | 3 | 3 | 4 | **3** |
| mean / 90th percentile / max | 3.7 / 8.5 / 27 | 7.0 / 16 / 94 | 6.8 / 13 / 104 | 7.0 / 17 / 51 | 6.4 / 15 / 104 |
| issues changing exactly 1 function | 35% | 25% | 29% | 28% | 28% |
| total size of the changed functions, LOC, median | 47 | 61 | 66 | 109 | **66** |
| lines the fix changed (added + removed), median | 12 | 14 | 15 | 35 | **17** |
| same, 90th percentile | 49 | 108 | 97 | 152 | 105 |

Val issues are smaller (median 2 functions, 44% change exactly one) than test issues (median 4).

Consequences:

- **Recall ceilings.** With a median of 3 changed functions, even a perfect ranking scores at most R@1 0.50, R@5 0.83 and R@10 0.93 (val+test), before the shortlist's own cap (coverage 0.847). Show these next to our numbers; R@10 is where there's room.
- **Small edits inside larger functions** (17 changed lines in 66): RT embeds a function's whole code as one MiniLM vector, cut off at MiniLM's limit, so the edited spot may be in the cut-off part (section 1).

How "lines changed" was measured: GREPO re-versions every function in a touched file, so the version right after the issue is usually an identical copy (median of 6 copies before a real change). The diff is taken against the first later version whose code really changed: usually the fix, sometimes a later commit. Script: not in the repo yet (was run from a scratch file); can be added to notebook 01's stats if useful.

**Possible label noise:** for 808 of 3,500 labelled functions (23%; twine 7%, jupyter-ai 33%, dynaconf 19%, attrs 20%), GREPO records no later code change at all. Either the fix changed something outside the stored code (a decorator, a comment), the lineage is broken, or GREPO's `patch_related_node_ids` marks functions near the patch, not only edited ones. If it's the last, some gold functions are false positives, which hurts every model, jupyter-ai most. Not checked against the real git diffs yet.

### Our repos vs the rest of GREPO

GREPO graph file size on ModelScope (`01_graph_construction/pyggraph/<repo>.timed.pt`; covers every version of every node, so it reflects code size × history):

| repo | graph | rank of 108 |
|---|---|---|
| attrs | 12.9 MB | 72 |
| dynaconf | 7.6 MB | 84 |
| jupyter-ai | 2.8 MB | 100 |
| twine | 1.8 MB | 103 |
| *GREPO median* | *23 MB* | |
| sphinx, astropy, mypy, matplotlib | 0.2-0.5 GB | top 20 |
| scipy, astroid, ipython | 20-25 GB | top 3 |

We chose these four because notebook 01 runs on a laptop CPU in about a minute. All four are in the bottom third.

**Fix sizes are the same everywhere.** GREPO's Table 2, over all 47,294 tasks: median 2 changed functions (90th percentile 9), 33 changed lines (90th percentile 320), 2 changed files. So localization is hard because of **repository size** (needle in a haystack), not fix size. On scipy or ipython the haystack is about 1000× twine's.

### Could an LLM just grep these?

On our four repos, probably yes, at least largely.

- GREPO's own LLM baselines are weak at Hit@10 over all functions: LocAgent (Qwen2.5-72B) about 9-12, Agentless (GPT-4o) about 22, GAT 37 (GREPO Table 3). Those agents are dated, though; a current frontier agent with grep would very likely beat them, especially on twine-sized repos.
- GREPO notes that "a non-trivial fraction of linked issues contain strong localization cues" (function names, tracebacks). Our TF-IDF baseline already reaches R@10 0.41-0.52 on that alone.
- **Contamination:** twine and attrs are popular, and their fix commits are almost certainly in LLM training data. An LLM may remember the fix instead of finding it. That's a fair argument for evaluating learned models on held-out data, but only if stated plainly.

What this means for us: on twine the 150-candidate shortlist holds almost every function, so graph structure has little left to add. Rules and links should matter most where text matching fails, which is in large repos, and the current four can't show that. The project's claim is **relative** (rule-aware RT vs plain RT vs GATv2 on the same shortlist), so it holds even if an LLM agent scores higher overall. A reviewer will still ask, so the write-up should answer it.

### Suggestions (team decisions)

1. **Add at least two mid-to-large repos** to the main evaluation (e.g. sphinx, pylint, astropy, mypy at 0.1-0.5 GB). Notebook 01 and AMIE should still work on CPU; RT preprocessing and the shortlist get heavier. This also bears on the unseen-repo test set, which isn't chosen yet.
2. **A cheap LLM baseline for context:** an agent with grep on the repo as it was at the issue's commit, on val+test only (111 issues), scored with Recall@K from its ranked output. Report it next to our models with the contamination caveat.
3. **Report fix size and repo size per repo** in the data-stats figure (Abraham, week 4), so readers see the easy/hard split.

## 7. Literature

| paper | relevant idea |
|---|---|
| ULTRA, Galkin et al., ICLR 2024 ([arXiv 2310.04562](https://arxiv.org/abs/2310.04562)) | Builds a graph whose nodes are **relations**, linked by how they interact; no per-graph relation embeddings, so one model transfers zero-shot across 57 knowledge graphs. Closest precedent for option A / D and for unseen repos. |
| Pradel, "Reification as a Transferable Vocabulary", arXiv 2609.11347, Sep 2026 ([link](https://arxiv.org/abs/2609.11347)) | Every fact becomes a node linked to its subject, object and relation type; relation types are shared anonymous nodes. Plain GNNs then match ULTRA zero-shot. Includes a preliminary probe on relational databases (rows as entities, foreign-key columns as relation types). Single-author preprint, not peer reviewed. |
| StarE, Galkin et al., EMNLP 2020 ([arXiv 2009.10847](https://arxiv.org/abs/2009.10847)) | Hyper-relational facts: a triple plus qualifiers (here: the issue and the rule on a rule link), keeping the roles of each part distinct. Up to 25 MRR points over plain triples. |
| NCRL, Cheng et al., ICLR 2023 ([arXiv 2303.03581](https://arxiv.org/abs/2303.03581)) | Treats a rule body as a composition of relations and learns it with attention; generalizes to larger unseen graphs. |
| RNNLogic, Qu et al., ICLR 2021 ([arXiv 2010.04029](https://arxiv.org/abs/2010.04029)) | Rule generator and rule-based predictor trained together with EM. |
| TCRA, Guo et al., ACL Findings 2024 ([paper](https://aclanthology.org/2024.findings-acl.812/)) | Encodes chain-like Horn rules with a "Rule-Transformer" as context for each relation's representation. Close to option A. |
| AMIE 3, Lajus, Galárraga, Suchanek, ESWC 2020 (`reading/papers/AMIE3_ESWC2020.pdf`) | The rule miner (section 4): refinement operators, support and head-coverage pruning, exact counting. |
| HAN, Wang et al., WWW 2019 ([arXiv 1903.07293](https://arxiv.org/abs/1903.07293)) | Metapath-based neighbours in heterogeneous GNNs: the same idea as turning a two-link rule into a shortcut edge. |
| GREPO, Wang et al., 2026 (`reading/papers/GREPO_2602.13921.pdf`) | Our dataset: 86 repos, 47,294 tasks; fix sizes (Table 2); LocAgent, Agentless and GNN baselines (Table 3). |
| RT, Ranjan et al., ICLR 2026 ([arXiv 2510.06377](https://arxiv.org/abs/2510.06377)) | The base model: relational attention over columns, rows and primary-foreign key links. |

## 8. Questions for Annie and Owen

1. Plain RT baseline: accept the lost call/inheritance direction, or add role rows (B) to the export for both RT runs?
2. Rule attention: per-template β_t (proposal) or β computed from the rule row (D)? Could run both as an ablation.
3. If two-link rules get exported: add `relation_types` / `rule_atoms` (A) at the same time?
4. Fine-tuning (section 5): OK with a new `04_rt_finetune.ipynb` for training, and notebook 02 as the inference/evaluation notebook for every checkpoint?
5. Scope: add two mid-to-large repos (e.g. sphinx, pylint, astropy, mypy) to the main evaluation, and an LLM-with-grep baseline on val+test? (section 6)
6. Label noise: check the 23% of gold functions with no recorded code change against real git diffs? (section 6)
7. Rule export (sections 3 and 4): now that the parallel rules (`overrides & sameFile` 0.93, `calls & sameFile` 0.37) count as usable, export them for RT? And as issue-independent `rule_edges` instead of, or next to, per-issue `rule_links`? (The AMIE recount itself is done, in PR #3.)
