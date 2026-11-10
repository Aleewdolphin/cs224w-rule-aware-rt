# Reading: data and rules papers

Abraham's week-1 reading list from the project plan (data, graphs and rules). For a short overview of all papers, their code, and a review of AMIE 3.5 / 4.0, see [`OVERVIEW.md`](OVERVIEW.md). PDFs are in `reading/papers/`; two couldn't be fetched automatically and are linked for manual download.

| Paper | Venue | PDF | Why we read it |
|---|---|---|---|
| GREPO (Wang et al.) | arXiv 2602.13921, 2026 | `papers/GREPO_2602.13921.pdf` | Our dataset and the GATv2 baseline |
| GraphLocator (Liu et al.) | arXiv 2512.22469, 2025 | `papers/GraphLocator_2512.22469.pdf` | Graph-guided, multi-hop issue localization |
| LogicLoc (Xu et al.) | arXiv 2604.16021, 2026 | `papers/LogicLoc_2604.16021.pdf` | Rules (Datalog) + LLM for code localization: closest to our idea |
| FixLocator (Li, Wang, Nguyen) | ESEC/FSE 2022 | **manual download** ([DOI](https://doi.org/10.1145/3540250.3549137), [project page](https://fixlocatorresearch.github.io/fixlocator-public)) | Co-change fixing locations |
| AMIE 3 (Lajus, Galárraga, Suchanek) | ESWC 2020 | `papers/AMIE3_ESWC2020.pdf` | The rule miner we use (AMIE 3.5 / 4.0 code) |
| MiniAMIE (Galárraga et al.) | WWW 2026 (short) | **manual download** ([ACM, free access, CC BY 4.0](https://dl.acm.org/doi/10.1145/3774904.3792941)) | Fast approximate mode in AMIE 4.0 |
| PyClause (Betz et al.) | IJCAI 2024 (demo) | `papers/PyClause_IJCAI2024.pdf` | Applying mined rules; integrated in AMIE 4.0 |
| ChatRule (Luo et al.) | PAKDD 2025, arXiv 2309.01538 | `papers/ChatRule_2309.01538.pdf` | LLM-proposed rules (one of our optional extensions) |

**AMIE versions.** There is no "AMIE 3.5" or "AMIE 4.0" paper. Both are code releases of [dig-team/amie](https://github.com/dig-team/amie): 3.5 (May 2024) and 4.0.0 (June 2026). For the algorithm, cite AMIE 3 (ESWC 2020). AMIE 4.0.0 adds MiniAMIE (`-mini`), PyClause integration, an option to skip PCA confidence, and a link-prediction evaluation tool; it is licensed CC BY 4.0.

---

## GREPO: A Benchmark for Graph Neural Networks on Repository-Level Bug Localization

Wang, Chen, Wang, Kang, Yang, Zheng, Zhang (Peking University, NUDT, Ant Group). arXiv 2602.13921, 2026. Code: github.com/qingpingmo/GREPO.

- **What:** the first GNN benchmark for repository-level bug localization: **86 Python repositories, 47,294 bug-fixing tasks**, each repo pre-built as a temporal PyG graph (directories, files, classes, functions; contains, calls, inherits, version edges).
- **Pipeline:** an LLM **Rewriter** turns each issue into structured cues: an *Extractor* prompt (code entities, file paths, keywords) and an *Inferer* prompt (up to five search queries). Queries are embedded (Qwen3-Embedding-8B) and matched to nodes to get **anchor nodes**; a GNN then scores nodes around the anchors.
- **Results:** all GNNs beat retrieval and LLM-agent baselines (Agentless, LocAgent, CF-RAG); attention GNNs (GAT, GATv2) do best. GATv2 averages about **37.7 Hit@10** at function/class level across their test repos.
- **For us:** this is our data. The `test_rewriter_prompt.json` we read issue text from is the Rewriter's input/output file, keyed by prompt number with a `pullrequest_idx` map (the source of the bug fixed in PR #1). Their headline metric is **Hit@K** over all functions with LLM-rewritten queries, so it isn't directly comparable to our Recall@K on a TF-IDF shortlist.

## GraphLocator: Graph-guided Causal Reasoning for Issue Localization

Liu, Peng, Gao, Liu, Zhang, Zhao, Jin. arXiv 2512.22469, 2025.

- **Problem:** two mismatches between issues and code. **Symptom-to-cause**: the issue describes a symptom, while the fix is elsewhere, several hops away. **One-to-many**: one issue needs coordinated changes in several entities.
- **Method:** an LLM agent explores a **repository dependency fractal structure (RDFS)**, a heterogeneous graph of directories, files, classes and methods with contain/use/inherit/implement edges. It finds symptom locations, then iteratively builds a **causal issue graph (CIG)**: sub-issues tied to code entities plus inferred causal links between them.
- **Results:** better localization than prior agents, and improves downstream issue resolution by about 28.7%.
- **For us:** motivates multi-hop and multi-function reasoning (our next-function prediction with STOP), and shows the same graph granularity we export to RT. Their causal links are inferred per issue by an LLM; ours would be mined rules shared across issues.

## LogicLoc: Neurosymbolic Repo-level Code Localization

Xu, Wu, Zhang, Li. arXiv 2604.16021, 2026.

- **Problem:** the **"keyword shortcut"**. Benchmark issues built from GitHub often contain exact identifiers, so methods succeed through lexical matching. With identifiers removed (**keyword-agnostic logical code localization**), embedding retrieval, LLM pipelines and graph agents all drop sharply.
- **Method:** static analysis extracts code facts into a **Datalog** database; an LLM translates the request into Datalog queries and rules; the Datalog engine executes them exactly, with the LLM iterating on results.
- **For us:** the closest prior work to "rules + learned model" for localization, so it needs a clear contrast in related work: their rules are written by an LLM per query and executed symbolically; ours are **mined from training fixes** (AMIE) and used **inside** a neural model (rule tables, attention bias, consistency loss). Their keyword-shortcut finding also explains why our TF-IDF baseline is strong (pooled R@10 0.465). Testing on identifier-stripped issues could be a useful subset study.

## FixLocator: Fault Localization to Detect Co-change Fixing Locations

Li, Wang, Nguyen. ESEC/FSE 2022. doi:10.1145/3540250.3549137. *(Summary from the abstract; PDF not fetched.)*

- **Problem:** most fault localization ranks single statements, but real fixes often need **co-changes**, several statements across one or more methods modified together.
- **Method:** dual-task learning. A **method-level** and a **statement-level** model are trained together and share parameters through cross-stitch units, so predicting one fixing location informs the others.
- **Results:** locates 26.5–155.6% more co-change fixing statements than statement-level baselines; plugged into repair tools (DEAR, CURE) it fixes 10.5–42.9% more bugs.
- **For us:** the clearest prior evidence that **fixes come as co-changes**, which motivates co-change links, co-change rules, and predicting a *set* of functions. It also supports fixing our co-change definition (`cochange-modified` in TODO.md): it should mean "edited together", not "same file touched".

## AMIE 3: Fast and Exact Rule Mining

Lajus, Galárraga, Suchanek. ESWC 2020. (AMIE: WWW 2013; AMIE+: VLDBJ 2015.)

- **What:** mines Horn rules like `livesIn(y, z) ⇐ marriedTo(x, y) ∧ livesIn(x, z)` from a knowledge base of triples, under the **open-world** assumption: missing facts are unknown, not false.
- **Metrics:** *support* (correct predictions), *head coverage* (share of head facts explained), *standard confidence*, and **PCA confidence** (counts a prediction as wrong only if the subject has *some other* known object for that relation), AMIE's key idea for incomplete data.
- **AMIE 3:** pruning and engineering that compute **exact** support and confidence (no sampling), more than 15× faster than prior systems on DBpedia, YAGO and Wikidata. Typical settings: rules up to 3 atoms, head coverage ≥ 0.01, confidence thresholds tuned per task.
- **For us:** the tool behind the proposal's rule mining. Input is a triples file; for us, `calls`, `cochange`, `sibling`, `inherits` among functions plus `changed(function, issue)` from **training** issues only. Open question from the Oct 30 decision: does it find enough rules above confidence 0.5? Is PCA confidence the right measure when "not changed" is actually known?

## MiniAMIE: Quick and Dirty Rule Mining on Knowledge Graphs

Galárraga, Guerbette, Sinouvassane, Viallard. WWW 2026 short paper (CC BY 4.0). *(Summary from the abstract; PDF via the link above.)*

- **What:** a faster AMIE variant that **restricts the language bias** (the rule shapes it searches) and **approximates** key metrics instead of computing them exactly.
- **Result:** large speed-up while keeping a set of good-quality rules; the paper discusses the speed/quality trade-off.
- **For us:** available as `-mini` in AMIE 4.0. Useful for quick iteration on the triples format and thresholds; use full AMIE (exact metrics) for final rule sets.

## PyClause: Simple and Efficient Rule Handling for Knowledge Graphs

Betz, Galárraga, Ott, Meilicke, Suchanek. IJCAI 2024 demo.

- **What:** a Python library for **applying** mined rules: predict links, explain facts (which rules fire and why), score rules, answer queries. Rule miners usually stop at producing the rule list.
- **For us:** the missing step between AMIE output and our model: computing, per (issue, function), **which rules fire** and with what confidence. That is exactly the content of the planned **RuleLinks** table and the input to rule attention and the rule-consistency loss. Integrated in AMIE 4.0.

## ChatRule: Mining Logical Rules with Large Language Models for Knowledge Graph Reasoning

Luo et al. PAKDD 2025, arXiv 2309.01538. Code: github.com/RManLuo/ChatRule.

- **What:** an LLM **proposes** candidate rules from relation names and sampled paths, combining semantics and graph structure; a ranking module scores them against the KG with standard measures (support, coverage, confidence, PCA confidence); the top rules are used for reasoning.
- **Results:** competitive rule quality and scalability on four large KGs, avoiding exhaustive search.
- **For us:** the "LLM-proposed rules" extension in the plan's cut list (only if we're ahead). Also a fallback if AMIE finds too few confident rules: propose rule types with an LLM (or by hand) and use AMIE-style metrics only to score them, as the Oct 30 decision point anticipates.

---

## Takeaways for the project

1. **Positioning:** LogicLoc (rules via LLM + Datalog, symbolic execution) and GraphLocator (LLM causal graphs) are the nearest neighbours; our angle is **rules mined from past fixes, used inside a relational transformer**.
2. **Co-change is central** (FixLocator; AMIE's input), so getting its definition right comes first: the `cochange-modified` to-do.
3. **Pipeline for rules:** AMIE (or MiniAMIE for quick iteration) → rule list → PyClause to compute which rules fire per (issue, function) → `Rules` / `RuleLinks` tables → RT.
4. **Comparisons:** GREPO's 37.7 is **Hit@10** over all functions with LLM-rewritten queries; quote it as context, not as a like-for-like baseline.
5. **Keyword shortcut** (LogicLoc): report TF-IDF strength honestly and consider an identifier-stripped subset.
