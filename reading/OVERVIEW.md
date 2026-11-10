# Overview: papers, code, and AMIE 3.5 / 4.0

A short overview (about 3 pages) of the data-and-rules reading and the code that comes with it, plus a review of AMIE 3.5 and 4.0 for our rule-mining step. Per-paper summaries are in [`README.md`](README.md).

## 1. Papers at a glance

| Paper | Problem | Approach | Relevance to us |
|---|---|---|---|
| **GREPO** (2026) | Repo-level bug localization lacks a GNN benchmark | 86 Python repos, 47,294 tasks as temporal PyG graphs; LLM Rewriter + embeddings give anchor nodes; GNNs score nodes | **Our dataset.** GATv2's 37.7 is **Hit@10** over all functions with LLM-rewritten queries, not our Recall@10 on a shortlist |
| **GraphLocator** (2025) | Symptom-to-cause and one-to-many mismatches between issue and fix | LLM agent explores a code dependency graph and builds a per-issue causal issue graph | Motivates multi-hop, multi-function prediction; its causal links are per issue, ours would be rules shared across issues |
| **LogicLoc** (2026) | "Keyword shortcut": methods rely on identifiers in issues | Static analysis → Datalog facts; LLM writes Datalog queries; engine executes them | **Closest related work.** Contrast: LLM-written rules executed symbolically vs. our rules **mined from past fixes** and used **inside** RT |
| **FixLocator** (FSE 2022) | Fixes need several co-changed locations | Joint method- and statement-level models sharing parameters | Evidence that fixes come as co-changes; supports fixing our co-change definition |
| **AMIE 3** (ESWC 2020) | Rule mining doesn't scale | Exact support/confidence with pruning; >15× faster | **The algorithm we use** (via the 3.5 / 4.0 code) |
| **MiniAMIE** (WWW 2026) | Exhaustive mining is slow | Restricted rule shapes + approximate metrics | Fast iteration mode (`-mini`) in AMIE 4.0 |
| **PyClause** (IJCAI 2024) | Miners output rules but don't apply them | Library to apply rules: predict, explain, score | Computes **which rules fire per (issue, function)**: our RuleLinks table |
| **ChatRule** (PAKDD 2025) | Rule search is expensive and ignores relation meaning | LLM proposes rules; KG statistics rank them | Optional extension; fallback if AMIE finds too few rules |

## 2. Code at a glance

| Code | Language / license | Status | What we'd use it for |
|---|---|---|---|
| [qingpingmo/GREPO](https://github.com/qingpingmo/GREPO) | Python, MIT | Updated Apr 2026 | Reference for how GREPO joins anchors and prompts, and their GNN baselines; data itself comes from ModelScope |
| GraphLocator | — | No code link in the paper | Read only |
| [LogicLoc](https://anonymous.4open.science/r/LogicLoc-D9BE) | Anonymous review link | Pre-publication | Possibly a static-analysis fact extractor to borrow from |
| FixLocator | [project page](https://fixlocatorresearch.github.io/fixlocator-public) | Java-focused, 2022 | Read only |
| [dig-team/amie](https://github.com/dig-team/amie) | Java (Maven); see §3.6 for license | **v4.0.0, June 2026** | **Rule mining** |
| [symbolic-kg/PyClause](https://github.com/symbolic-kg/PyClause) | C++ core, Python API | Updated Dec 2024 | **Applying rules** → RuleLinks |
| [RManLuo/ChatRule](https://github.com/RManLuo/ChatRule) | Python, MIT | Last update Jan 2024 | Extension only |

## 3. AMIE 3.5 and 4.0: review

### 3.1 What AMIE is

AMIE mines **Horn rules** from a knowledge base of triples `subject relation object`, for example:

```
?i changed ?g  ∧  ?f cochange ?g   ⇒   ?i changed ?f
```

("if an issue's fix changed g, and f has co-changed with g, the fix also changes f"). It searches rules up to a maximum length (atoms), prunes by **support** and **head coverage**, and reports each rule with:

| Metric | Meaning |
|---|---|
| Support | Number of correct predictions (head facts the rule explains) |
| Head coverage | Support ÷ number of facts of the head relation |
| Standard confidence | Support ÷ all predictions (closed world: unknown = false) |
| PCA confidence | Support ÷ predictions for subjects that have *some* known head fact (partial completeness): AMIE's signature measure for incomplete KBs |

The **algorithm** is the AMIE 3 paper (exact metrics, aggressive pruning). **3.5 and 4.0 are code releases** with no paper of their own; for the method, cite AMIE 3.

### 3.2 Why AMIE fits this project

- The proposal needs **rules mined from training fixes only**, with confidence and support for each, feeding three mechanisms (rule tables, attention bias, consistency loss). AMIE outputs exactly that: rules with confidence scores.
- Our graph is small by KB standards: thousands of functions and tens of thousands of edges per repo, against AMIE's target of millions of facts. Full, exact mining should take seconds to minutes, so approximations aren't needed for final runs.
- Rules are **explainable** ("suggested because it co-changed with X, which the fix touched"), which the plan's rule-violation and per-rule analyses depend on.

### 3.3 Code structure (Maven multi-module)

| Module | Role | 3.5.1 | 4.0.0 |
|---|---|---|---|
| `kb` | Loads TSV/RDF into an in-memory, integer-encoded KB; query engine; parsers; **remote KB server/client** (`kb/remote`) with LRU cache | ✓ | ✓ (cleanup; some utilities removed) |
| `mining` | The miner: `AMIE` driver, **mining assistants** (`mining/assistant`: define the language bias, i.e. which rule shapes and how support and confidence are counted), variable-order strategies | ✓ | ✓ + **`miniAmie`** package, **`pyclause/AnyBurlMiningAssistant`**, `variableorder` |
| `rules` | `Rule` data structure, metrics, output formatting | ✓ (`rules/eval`) | ✓ (`rules/eval` removed; **`rules/format`** added for output formats such as AnyBURL) |
| `inference` | — | ✗ | **New:** transductive **link-prediction evaluation** of mined rules (`amie/linkprediction`: queries, rankings, metrics), driven by a Python script and a JSON config |
| `scripts`, `python-benchmark`, `output` | — | ✗ | New helper scripts and benchmarks (MiniAMIE experiments) |

Size: 99 Java files at 3.5.1 → 122 at 4.0.0; **184 commits** between them.

### 3.4 What changed

**AMIE 3.5 (May 2024; 3.5.1 June 2024)**
- **Remote mining:** `-server [TSV] -port` loads the KB on one machine; `-client -serverAddress` mines against it over WebSockets. Meant for KBs too big for one machine's memory.
- **Query cache** (`-cache`, LRU, persisted between runs; `-invalidateCache`) for remote mining.
- 3.5.1: a fix for RDF input formats being rejected.

**AMIE 4.0.0 (June 2026)**
- **MiniAMIE** (`-mini`): restricted language bias and approximate metrics, for a large speed-up with some loss of rules (WWW 2026 paper).
- **PyClause integration:** `-bias amie.mining.assistant.pyclause.AnyBurlMiningAssistant -ofmt anyburl` writes rules PyClause can load directly.
- **Write rules to a file** (`-ofile`), and **separate length limits** for rules with and without constants (`-maxad`, `-maxadc`).
- **Skip PCA confidence** (`-ompca`) when it isn't needed (faster).
- **`inference` module:** link-prediction evaluation of a rule set (ranking metrics over held-out facts).
- Remote mining and cache carried over from 3.5.

### 3.5 Options that matter for us

| Option | Default | Suggested starting point for us | Why |
|---|---|---|---|
| `-htr changed` | all relations | **only `changed` as head** | We only want rules that predict fix locations |
| `-maxad` | 3 | 3, then try 4 | Length 3 gives one- and two-hop patterns (`changed ∧ cochange`, `changed ∧ calls`); 4 allows combinations |
| `-mins` | 100 | **5 to 20** | 100 is far too high for about 100–150 training issues per repo |
| `-minhc` | 0.01 | 0.01 | Keep |
| `-minc` / `-minpca` | 0.0 (README says outputs filtered at PCA 0.1) | Filter after mining; tune on **val** (the plan's threshold tuning) | Thresholds are a design choice to tune, not a constant |
| `-const` | off | off at first | Constants (rules about specific functions) overfit a single repo |
| `-ofile`, `-oute`, `-datalog` | — | `-ofile rules.tsv` | Machine-readable output for the Rules table |
| `-mini` | off | For quick iteration only | Final rules should use exact metrics |
| `-ofmt anyburl` + AnyBURL bias | — | When moving to PyClause | Needed for RuleLinks |

### 3.6 How it plugs into our pipeline

1. **Triples file per repo** (TSV, one fact per line), built from notebook 01's tables:
   - `f calls g`, `f sibling g`, `c inherits d`, `f cochange g`: between **lineage IDs** (one ID per function across its versions), otherwise past co-changes connect dead versions.
   - `i changed f` for **training issues only**: the label relation, and the head we mine.
2. **Mine:** `java -jar amie4.0.0.jar -htr changed -maxad 3 -mins 10 -ofile rules.tsv facts.tsv` → rules with support, head coverage, standard and PCA confidence.
3. **Filter** by confidence (tuned on val) → **`Rules` table** (rule id, body pattern, confidence, support).
4. **Apply** with PyClause (or a small join in pandas for 2–3-atom rules) for each (issue, candidate function) → **`RuleLinks` table** (issue, function, rule, confidence). This becomes RT input, Annie's attention bias and Owen's consistency loss.

**Which confidence to use:** for `changed`, each training issue's set of changed functions is **complete** (we know everything its fix touched). PCA confidence assumes missing facts may be unknown, which doesn't apply here, so **standard confidence** is the more honest measure (and `-ompca` saves time). Worth stating in the write-up.

**License:** the 3.5.x `LICENSE.txt` is **CC BY-NC 3.0** (fine for coursework). 4.0.0 is intended to be **CC BY 4.0**; the tag shipped the old text by mistake, which the release notes correct.

### 3.7 Risks and open questions

- **Too few confident rules** (the open Oct 30 decision). Small repos have only about 100 training issues. Options: pool facts across repos (rules about relation patterns, not specific functions, transfer), lower `-mins`, or write rule *types* by hand and use AMIE metrics only to score them (the plan's fallback; ChatRule is the LLM version of this).
- **Co-change definition:** rules mined from today's co-change (mostly "same file touched") will mostly restate siblings. Fix `cochange-modified` first.
- **Leakage:** `changed` facts must come from training issues only, and co-change only from commits before each issue. Mine once on the train split, then freeze.
- **Java dependency:** AMIE needs Java ≥ 8 (≥ 11 is safest), which Colab has. A pinned jar version (4.0.0) should be recorded with the results.

### 3.8 Recommendation

Use **AMIE 4.0.0**:
- `-ofile` for clean output
- `-ompca` to skip PCA confidence (standard confidence is the right measure here)
- `-mini` only for fast experiments
- AnyBURL output for PyClause when building RuleLinks

The 3.5 remote server and cache aren't needed at our data size. Pin the version and the exact command line in the repo with the mined rules.
