# RT-J, how it sees our schema, relations and rules as entities, and fine-tuning (for Annie and Owen)

Abraham, 2026-11-09. Sources: RT-J's model card and `config.json` on Hugging Face (`stanford-star/rt-j`), RT's source (`src/rt/model/net.py` in `stanford-star/relational-transformer`, main branch), our export's `manifest.yaml`, and the papers listed at the end (abstracts and first pages only, not full reads). Nothing here has been run: notebook 02 has not been executed yet.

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

## 4. Fine-tuning: recommendation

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

## 5. Literature

| paper | relevant idea |
|---|---|
| ULTRA, Galkin et al., ICLR 2024 ([arXiv 2310.04562](https://arxiv.org/abs/2310.04562)) | Builds a graph whose nodes are **relations**, linked by how they interact; no per-graph relation embeddings, so one model transfers zero-shot across 57 knowledge graphs. Closest precedent for option A / D and for unseen repos. |
| Pradel, "Reification as a Transferable Vocabulary", arXiv 2609.11347, Sep 2026 ([link](https://arxiv.org/abs/2609.11347)) | Every fact becomes a node linked to its subject, object and relation type; relation types are shared anonymous nodes. Plain GNNs then match ULTRA zero-shot. Includes a preliminary probe on relational databases (rows as entities, foreign-key columns as relation types). Single-author preprint, not peer reviewed. |
| StarE, Galkin et al., EMNLP 2020 ([arXiv 2009.10847](https://arxiv.org/abs/2009.10847)) | Hyper-relational facts: a triple plus qualifiers (here: the issue and the rule on a rule link), keeping the roles of each part distinct. Up to 25 MRR points over plain triples. |
| NCRL, Cheng et al., ICLR 2023 ([arXiv 2303.03581](https://arxiv.org/abs/2303.03581)) | Treats a rule body as a composition of relations and learns it with attention; generalizes to larger unseen graphs. |
| RNNLogic, Qu et al., ICLR 2021 ([arXiv 2010.04029](https://arxiv.org/abs/2010.04029)) | Rule generator and rule-based predictor trained together with EM. |
| TCRA, Guo et al., ACL Findings 2024 ([paper](https://aclanthology.org/2024.findings-acl.812/)) | Encodes chain-like Horn rules with a "Rule-Transformer" as context for each relation's representation. Close to option A. |
| RT, Ranjan et al., ICLR 2026 ([arXiv 2510.06377](https://arxiv.org/abs/2510.06377)) | The base model: relational attention over columns, rows and primary-foreign key links. |

## 6. Questions for Annie and Owen

1. Plain RT baseline: accept the lost call/inheritance direction, or add role rows (B) to the export for both RT runs?
2. Rule attention: per-template β_t (proposal) or β computed from the rule row (D)? Could run both as an ablation.
3. If two-link rules get exported: add `relation_types` / `rule_atoms` (A) at the same time?
4. Fine-tuning: OK with a new `04_rt_finetune.ipynb` for training, and notebook 02 as the inference/evaluation notebook for every checkpoint?
