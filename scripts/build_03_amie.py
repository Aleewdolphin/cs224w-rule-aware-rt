"""Build notebooks/03_amie_rules.ipynb (AMIE rules: the `rules` and `rule_links` tables).

    python scripts/build_03_amie.py            # rewrite notebooks/03_amie_rules.ipynb
    python scripts/build_03_amie.py --check    # exit 1 if the committed notebook differs from this source

The notebook is generated, the same way `scripts/build_04_finetune.py` makes notebook 04: edit the cells
here, rerun the script, commit both files.

The notebook runs in two ways:

* **By hand (the old way, still works).** Open it and run all cells. It reads every export in
  `data/relbench/`, writes `rules` and `rule_links` into each export, and writes its tables to `results/`.
* **Pipeline mode.** `scripts/build_data.py --rules <pool> --dataset <name>` runs it with the environment
  variable `RULE_BUILD_SPEC` pointing at a small JSON file. Rules are then mined on the pool's
  repositories only, links are written for every repository of the dataset, and everything goes into one
  rule-build folder with a `manifest.json`. Nothing in the exports or in `results/` is touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "03_amie_rules.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md(r'''
# AMIE rules: the Rules and RuleLinks tables

**CS224W project: Rule-Aware Relational Transformers for Repository-Level Issue Localization** (Abraham Alappat, Owen Jung, Annie Lee)

## When and how to run this notebook

**Two ways to run it.** *By hand* (the steps below): it reads every export in `data/relbench/`, writes the rule tables into each export and its result tables into `results/`. *Pipeline mode*: `python scripts/build_data.py --rules <pool> --dataset <name>` runs this same notebook with `RULE_BUILD_SPEC` set. Rules are then mined on the pool's repositories only, `rule_links` are written for every repository of the dataset, and everything goes into one rule-build folder with a `manifest.json`; the exports and `results/` are not touched. See `notes/pipeline.md`.

**When:** after notebook 01 has finished for every repository going into the zip. Run it again whenever a repository is added or removed, or notebook 01 is rerun for any of them: rules are mined over all repositories together, so one change means a rerun for all.

**How:**
1. Check that `data/relbench/` holds one `grepo-<repo>/` folder per repository you want, and no others. Notebook 01 creates these, along with `results/<repo>_per_issue.csv`, which this notebook also reads.
2. Run all cells. Every repository in `data/relbench/` is picked up (set `GREPO_REPOS=a,b,c` to use a subset instead).
3. The notebook writes `rules.parquet` and `rule_links.parquet` into each repository's `db/` folder. Section 1 checks that the training issues the rules are mined from are the ones notebook 04 trains on, and stops with the repository's name if not.
4. Zip `data/relbench/` as `grepo_relbench_<date>_<commit>.zip`, upload it to the team Drive folder, and set `ZIP_NAME` in notebook 04 to that name. If the set of repositories changed, also change the `grepo4` label in notebook 04's `RUN_ID`, so it starts fresh instead of resuming checkpoints trained on the old set.

Following the proposal, rules are mined with AMIE from **training fixes only** and reach RT as two tables: `rules` (each rule's description and confidence) and `rule_links` (pairs of shortlisted functions of the same issue that a rule connects). The same links feed the rule attention bias (weight grows with the rule's confidence) and the rule-consistency penalty.

This notebook reads notebook 01's RelBench export (`data/relbench/grepo-<repo>/`) for every repository as its **only input**, and writes `rules` and `rule_links` back into each export:

1. **Lineages.** GREPO stores one row per *version* of a function; we collapse versions to one id per function (via `previous_version_id`), so a rule learned on one version applies to the others.
2. **Facts for AMIE** (`subject relation object`), entity ids prefixed by repository so the repositories can be pooled: `calls`, `cochange` / `cochangeOften` (3+ commits), `sameFile`, `sameClass`, `overrides`, `usesClass`, and `changed(issue, function)` for **training issues only**. Every fact is dated before the validation timestamp.
3. **Mining** with AMIE 4.0.0 (algorithm: Lajus et al., *Fast and Exact Rule Mining with AMIE 3*, ESWC 2020), pooled over the repos and per repo, with `changed` as the only head.
4. **Recount** every mined rule without bindings where the predicted function is the changed one: AMIE lets two variables bind to the same function, which makes rules such as `overrides^-1 . overrides` true by construction.
5. **How many rules clear confidence 0.5?** (the plan's Oct 30 decision), by threshold and by rule shape.
6. **Rules -> tables.** A rule `changed(i,g) AND link(f,g) => changed(i,f)` links two candidates f and g of the same issue, using only facts dated at or before the issue, and no labels. The link is one relation, a chain of two, or two parallel relations between f and g.
7. **Threshold tuned on validation** with a rule-propagation baseline: TF-IDF score + the sum over firing rules of confidence x the neighbour's TF-IDF score. Test is reported once, for the setting chosen on validation.
8. **Coverage** if rule links choose the shortlist's neighbours, and **leakage checks** as asserts.

**Confidence.** We filter on AMIE's *standard* confidence (support / all predictions). Each training issue's set of changed functions is complete, so PCA confidence's open-world assumption does not apply. AMIE 4.0 only computes standard confidence with `-enstd`, and its defaults `-minis 100` (minimum facts in the head relation) and `-minc 0.1` (drop rules below confidence 0.1 from the output) would hide small repos and low-confidence rules, so we set `-minis 1 -minc 0`.

Needs Java (11 or newer) and the AMIE jar in `tools/amie/` (see CONTRIBUTING.md). Runs on a laptop CPU in a few minutes.
''')

code(r'''
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from IPython.display import display
from sklearn.feature_extraction.text import TfidfVectorizer

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RELBENCH = ROOT / "data" / "relbench"
# Pipeline mode: scripts/build_data.py points RULE_BUILD_SPEC at a JSON file that names the pool, the exports and the
# output folder. Without it (the notebook opened and run by hand) everything below behaves as it always has.
SPEC = json.load(open(os.environ["RULE_BUILD_SPEC"])) if os.environ.get("RULE_BUILD_SPEC") else None
# Every repository notebook 01 has exported, the same way notebook 04 lists the zip; GREPO_REPOS=a,b,c picks a subset.
REPOS = list(SPEC["repos"]) if SPEC else [r for r in os.environ.get("GREPO_REPOS", "").split(",") if r] or sorted(
    p.name.removeprefix("grepo-") for p in RELBENCH.glob("grepo-*") if p.is_dir())
assert REPOS, f"no grepo-<repo> folders in {RELBENCH}: run notebook 01 first"
print(f"{len(REPOS)} repositories: {', '.join(REPOS)}")
# POOL: the repositories whose training fixes the rules are mined on. REPOS: every repository that gets rule_links.
# By hand they are the same. In pipeline mode a repository outside the pool (an unseen one) only gets links.
POOL = list(SPEC["pool_repos"]) if SPEC else REPOS
assert set(POOL) <= set(REPOS), "every pool repository must be one of the repositories"
if SPEC:
    not_familiar = [r for r in POOL if SPEC["repos"][r]["tier"] != "familiar"]
    assert not not_familiar, f"rules must never be mined on an unseen repository: {not_familiar}"
    print(f"mining on {len(POOL)} repos ({SPEC['pool']}), applying to {len(REPOS)}")
WORK = Path(SPEC["work"]) if SPEC else ROOT / "data" / "amie"       # facts and raw AMIE output (gitignored)
RESULTS = Path(SPEC["out"]) / "results" if SPEC else ROOT / "results"
RULES_OUT = RESULTS / "amie"             # mined rule lists (small, committed)

def export_dir(repo):
    return Path(SPEC["repos"][repo]["export"]) if SPEC else RELBENCH / f"grepo-{repo}"

def per_issue_csv(repo):
    """Notebook 01's per-issue results for one repository."""
    return (Path(SPEC["repos"][repo]["results"]) if SPEC else RESULTS) / f"{repo}_per_issue.csv"
for d in (WORK, RULES_OUT):
    d.mkdir(parents=True, exist_ok=True)

AMIE_VERSION = "4.0.0"
AMIE_JAR = Path(os.environ.get("AMIE_JAR", ROOT / "tools" / "amie" / f"amie{AMIE_VERSION}.jar"))
AMIE_SHA256 = "bbf65ef5b54f896a7c6d05e3faeaf5b58262e3828e61ae6dc3f3c71c932b8485"  # from the v4.0.0 release notes
assert AMIE_JAR.exists(), f"missing {AMIE_JAR}: see CONTRIBUTING.md"
assert hashlib.sha256(AMIE_JAR.read_bytes()).hexdigest() == AMIE_SHA256, "AMIE jar checksum mismatch"

def find_java():
    """macOS ships a /usr/bin/java stub that fails without a JDK, so test each candidate."""
    for cand in (os.environ.get("JAVA"), shutil.which("java"), "/opt/homebrew/opt/openjdk/bin/java", "/usr/local/opt/openjdk/bin/java"):
        if cand and Path(cand).exists():
            r = subprocess.run([cand, "-version"], capture_output=True, text=True)
            if r.returncode == 0:
                return cand, (r.stderr or r.stdout).splitlines()[0]
    raise RuntimeError("Java not found: brew install openjdk (see CONTRIBUTING.md)")

JAVA, JAVA_VERSION = find_java()
GIT_COMMIT = os.environ.get("GIT_COMMIT") or subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "unknown"
print(f"repos: {REPOS}\nAMIE {AMIE_VERSION}: {AMIE_JAR.name} (checksum OK)\n{JAVA_VERSION}\ncode commit: {GIT_COMMIT}")
''')

md(r'''
## 1. Load the exports and collapse versions into lineages

Export rows are sorted by time, so a previous version always has a smaller id and one pass assigns every version the id of its first version (its **lineage**). We do the same for files and classes, so "same file" and "same class" also hold across versions.
''')

code(r'''
SPLITS = ("train", "val", "test")
TABLES = ("files", "classes", "functions", "calls", "instantiates", "inherits", "cochange", "issues", "candidates")

def lineage_roots(prev):
    prev = prev.to_numpy(dtype="float64", na_value=np.nan)
    root = np.arange(len(prev))
    for i in np.flatnonzero(~np.isnan(prev)):
        p = int(prev[i])
        assert p < i, "a previous version must come earlier in the time-sorted table"
        root[i] = root[p]
    return root

def ids(col):
    """Int64 foreign-key column -> int array with -1 for missing."""
    return col.to_numpy(dtype="float64", na_value=-1).astype(np.int64)

def load_repo(repo):
    d = export_dir(repo)
    man = yaml.safe_load(open(d / "manifest.yaml"))
    db = {t: pd.read_parquet(d / "db" / f"{t}.parquet") for t in TABLES}
    gold = pd.concat([pd.read_parquet(d / "tasks" / "issue-functions" / f"{s}.parquet").assign(split=s) for s in SPLITS],
                     ignore_index=True).rename(columns={"timestamp": "time"})
    R = dict(repo=repo, dir=d, manifest=man, db=db, gold=gold,
             val_ts=pd.Timestamp(man["val_timestamp"]), test_ts=pd.Timestamp(man["test_timestamp"]))

    fn = db["functions"]
    R["N"] = len(fn)
    R["flin"] = lineage_roots(fn.previous_version_id)
    file_lin = lineage_roots(db["files"].previous_version_id)
    class_lin = lineage_roots(db["classes"].previous_version_id)
    fid, cid = ids(fn.file_id), ids(fn.class_id)
    R["file_lin"] = np.where(fid >= 0, file_lin[np.maximum(fid, 0)], -1)
    R["class_lin"] = np.where(cid >= 0, class_lin[np.maximum(cid, 0)], -1)
    R["class_lin_of_class"] = class_lin
    R["is_test"] = fn.is_test.values
    R["valid_from"] = fn.valid_from.values
    R["short_name"] = fn.name.str.split(".").str[-1].values
    # the time a lineage first appears = its first version's time
    R["lin_first"] = pd.Series(R["valid_from"]).groupby(R["flin"]).min()
    # gold labels as lineages, and issue times
    R["gold"]["lineages"] = [sorted({int(R["flin"][f]) for f in fs}) for fs in R["gold"].function_id]
    return R

DATA = {repo: load_repo(repo) for repo in REPOS}

# The rules must be mined from exactly the issues notebook 04 trains on. 04 reads the candidate-changed task and this
# notebook reads issue-functions, so check that both put the same issues in each split, and that train ends before validation.
for repo, R in DATA.items():
    issue_of = pd.read_parquet(R["dir"] / "db" / "candidates.parquet").set_index("candidate_id").issue_id
    for s in SPLITS:
        task = pd.read_parquet(R["dir"] / "tasks" / "candidate-changed" / f"{s}.parquet")
        ours, theirs = set(R["gold"].issue_id[R["gold"].split == s]), set(issue_of.loc[task.candidate_id])
        assert ours == theirs, f"{repo}: {s} issues differ between issue-functions and candidate-changed ({len(ours ^ theirs)} issues): rerun notebook 01 for {repo}"
    assert (R["gold"].time[R["gold"].split == "train"] < R["val_ts"]).all(), f"{repo}: a training issue is dated on or after the validation timestamp"
print("split check passed: rules are mined from the issues notebook 04 trains on, in every repository")
summary = pd.DataFrame({repo: {
    "function versions": R["N"],
    "non-test lineages": len(np.unique(R["flin"][~R["is_test"]])),
    **{f"{s} issues": int((R["gold"].split == s).sum()) for s in SPLITS},
    "val timestamp": R["val_ts"].date(),
} for repo, R in DATA.items()}).T
display(summary)
''')

md(r'''
## 2. Facts, lineage level, with the time each fact first holds

| relation | meaning | direction |
|---|---|---|
| `calls(f, g)` | f calls g | directed |
| `cochange(f, g)` | the code of f and g changed in the same earlier commit (notebook 01's co-change, from GREPO's `modified` flag) | symmetric |
| `cochangeOften(f, g)` | ... in 3 or more earlier commits (the proposal's example rule) | symmetric |
| `sameFile(f, g)`, `sameClass(f, g)` | defined in the same file / class | symmetric |
| `overrides(f, g)` | f is a method of a subclass of g's class, with the same name | directed |
| `usesClass(f, g)` | f instantiates (or calls through) the class that defines g; GREPO resolves many method calls to the class | directed |
| `changed(i, f)` | issue i's fix changed f (**training issues only**) | label |

Each fact keeps the time it first holds (for co-change, every commit is kept, so counts can be cut at any time). Symmetric relations are stored in both directions. Test functions are left out, as they are from the labels.
''')

code(r'''
SYMMETRIC = {"cochange", "cochangeOften", "sameFile", "sameClass"}
COCHANGE_OFTEN = 3

def pair_events(a, b, t, R, symmetric, keep_events=False):
    df = pd.DataFrame({"a": np.asarray(a, np.int64), "b": np.asarray(b, np.int64), "time": np.asarray(t, "datetime64[ns]")})
    nontest = ~R["is_test"]
    df = df[(df.a != df.b) & nontest[df.a.values] & nontest[df.b.values]]
    if symmetric:
        df = pd.concat([df, df.rename(columns={"a": "b", "b": "a"})], ignore_index=True)
    if not keep_events:  # one row per pair, at the earliest time
        df = df.groupby(["a", "b"], as_index=False).time.min()
    return df.reset_index(drop=True)

def group_pairs(lin, group, R):
    """All ordered pairs of function lineages that share a group (file or class lineage), dated when both exist."""
    g = pd.DataFrame({"lin": lin, "grp": group}).query("grp >= 0").drop_duplicates()
    m = g.merge(g, on="grp", suffixes=("_a", "_b"))
    m = m[m.lin_a != m.lin_b]
    first = R["lin_first"]
    t = np.maximum(first.loc[m.lin_a].values, first.loc[m.lin_b].values)
    return pair_events(m.lin_a.values, m.lin_b.values, t, R, symmetric=False)

def build_events(R):
    db, flin = R["db"], R["flin"]
    ev = {}
    c = db["calls"]
    ev["calls"] = pair_events(flin[ids(c.caller_id)], flin[ids(c.callee_id)], c.time.values, R, symmetric=False)
    co = db["cochange"]
    ev["cochange"] = pair_events(flin[ids(co.function_id)], flin[ids(co.other_function_id)], co.time.values, R,
                                 symmetric=True, keep_events=True)   # one row per commit
    nt = ~R["is_test"]
    ev["sameFile"] = group_pairs(flin[nt], R["file_lin"][nt], R)
    ev["sameClass"] = group_pairs(flin[nt], R["class_lin"][nt], R)

    # overrides: method f of class C, method g of class D, C inherits D, same method name
    inh = db["inherits"]
    ccl = R["class_lin_of_class"]
    inh = pd.DataFrame({"C": ccl[ids(inh.class_id)], "D": ccl[ids(inh.parent_class_id)], "t": inh.time.values}) \
            .groupby(["C", "D"], as_index=False).t.min()
    meth = pd.DataFrame({"lin": flin, "cls": R["class_lin"], "name": R["short_name"]})[nt & (R["class_lin"] >= 0)].drop_duplicates()
    o = inh.merge(meth, left_on="C", right_on="cls").merge(meth, left_on=["D", "name"], right_on=["cls", "name"], suffixes=("_f", "_g"))
    first = R["lin_first"]
    t = np.maximum.reduce([o.t.values.astype("datetime64[ns]"), first.loc[o.lin_f].values, first.loc[o.lin_g].values]) if len(o) else []
    ev["overrides"] = pair_events(o.lin_f.values, o.lin_g.values, t, R, symmetric=False)

    # usesClass: f instantiates class C (GREPO's function -> class call edges), g is a method of C
    ins = db["instantiates"]
    ins = pd.DataFrame({"f": flin[ids(ins.function_id)], "C": ccl[ids(ins.class_id)], "t": ins.time.values}) \
            .groupby(["f", "C"], as_index=False).t.min()
    u = ins.merge(meth[["lin", "cls"]].drop_duplicates(), left_on="C", right_on="cls")
    t = np.maximum(u.t.values.astype("datetime64[ns]"), first.loc[u.lin].values) if len(u) else []
    ev["usesClass"] = pair_events(u.f.values, u.lin.values, t, R, symmetric=False)
    return ev

for R in DATA.values():
    R["events"] = build_events(R)
display(pd.DataFrame({repo: {rel: len(e) for rel, e in R["events"].items()} for repo, R in DATA.items()}).rename_axis("lineage-level rows (cochange: one per commit)"))
''')

md(r'''
## 3. Mining facts: training labels only, dated before validation, without self-support

Two cuts keep validation and test out of the rules:

- `changed` facts come only from **training** issues;
- every structural fact is dated **before the validation timestamp**.

A third cut is ours: **a training fix must not support its own rule.** A fix changes its functions together, so the fix commit itself adds `cochange(f, g)` between exactly the functions that issue labels as changed (and can add calls between them). Mined naively, `changed(i,g) AND cochange(f,g) => changed(i,f)` would be supported by the label itself, while at inference only co-changes before the issue exist. So for every training issue, facts between two of its changed functions that first appear **after** the issue was filed are dropped from the mining facts (for co-change: those commits are dropped from the count). We report how much this changes the rules.
''')

code(r'''
def gold_pair_times(R):
    """(a, b) -> earliest time of a training issue whose fix changed both a and b."""
    rows = []
    tr =R["gold"][R["gold"].split == "train"]
    for t, lins in zip(tr.time.values, tr.lineages):
        lins = np.asarray(lins)
        if len(lins) > 1:
            ii, jj = np.meshgrid(lins, lins)
            m = ii != jj
            rows.append(pd.DataFrame({"a": ii[m], "b": jj[m], "issue_time": t}))
    if not rows:
        return pd.DataFrame(columns=["a", "b", "issue_time"])
    return pd.concat(rows).groupby(["a", "b"], as_index=False).issue_time.min()

def mining_facts(R, drop_self_support=True):
    """Lineage-level facts for AMIE as a DataFrame (s, r, o) plus stats."""
    cut = R["val_ts"]
    gp = gold_pair_times(R)
    out, stats = [], {}
    for rel, e in R["events"].items():
        e = e[e.time < cut]
        n0 = len(e)
        if drop_self_support and len(gp):
            m = e.merge(gp, on=["a", "b"], how="left")
            e = e[~(m.issue_time.notna() & (m.time > m.issue_time)).values]
        stats[f"{rel}: dropped as self-support"] = n0 - len(e)
        if rel == "cochange":
            cnt = e.groupby(["a", "b"]).size().reset_index(name="n")
            out.append(cnt.assign(r="cochange")[["a", "r", "b"]])
            out.append(cnt[cnt.n >= COCHANGE_OFTEN].assign(r="cochangeOften")[["a", "r", "b"]])
        else:
            out.append(e[["a", "b"]].drop_duplicates().assign(r=rel)[["a", "r", "b"]])
    p = R["repo"]
    facts = pd.concat(out, ignore_index=True)
    facts = pd.DataFrame({"s": f"{p}:f" + facts.a.astype(str), "r": facts.r, "o": f"{p}:f" + facts.b.astype(str)})
    tr = R["gold"][R["gold"].split == "train"]
    changed = [(f"{p}:i{i}", "changed", f"{p}:f{l}") for i, lins in zip(tr.issue_id, tr.lineages) for l in lins]
    facts = pd.concat([facts, pd.DataFrame(changed, columns=["s", "r", "o"])], ignore_index=True)
    return facts, stats

def write_facts(facts, path):
    facts.to_csv(path, sep="\t", header=False, index=False)
    return path

FACTS, FACT_STATS = {}, {}
for variant, drop in (("", True), ("_with_self_support", False)):
    for repo in POOL:   # mining facts come from the pool only
        FACTS[repo + variant], st = mining_facts(DATA[repo], drop_self_support=drop)
        if drop:
            FACT_STATS[repo] = st
    FACTS["pooled" + variant] = pd.concat([FACTS[r + variant] for r in POOL], ignore_index=True)

# --- leakage checks on the mining facts ---
for repo in POOL:
    R = DATA[repo]
    f = FACTS[repo]
    ch = f[f.r == "changed"]
    issue_ids = ch.s.str.split(":i").str[1].astype(int)
    split_of = dict(zip(R["gold"].issue_id, R["gold"].split))
    assert issue_ids.map(split_of).eq("train").all(), "a changed fact comes from a val/test issue"
    held_out = {f"{repo}:i{i}" for i, s in split_of.items() if s != "train"}
    assert not (set(ch.s) & held_out), "val/test issue in mining facts"
    # every structural mining fact is backed by an event dated before the val timestamp
    st = f[f.r != "changed"]
    a, b = st.s.str.split(":f").str[1].astype(int).values, st.o.str.split(":f").str[1].astype(int).values
    for r in st.r.unique():
        e = R["events"]["cochange" if r == "cochangeOften" else r]
        e = e[e.time < R["val_ts"]]
        before = set(zip(e.a.values, e.b.values))
        m = (st.r == r).values
        assert all(p in before for p in zip(a[m], b[m])), f"{repo}: a {r} fact is not dated before the val timestamp"
        if r == "cochangeOften":
            n = e.groupby(["a", "b"]).size()
            assert (n.reindex(list(zip(a[m], b[m]))).values >= COCHANGE_OFTEN).all()
print("leakage checks passed: changed facts are training issues only; all mining facts dated before the val timestamp")

counts = pd.DataFrame({k: v.r.value_counts() for k, v in FACTS.items() if not k.endswith("_with_self_support")}).fillna(0).astype(int)
display(counts)
display(pd.DataFrame(FACT_STATS).rename_axis("facts dropped (self-support)"))
''')

md(r'''
## 4. Mine with AMIE 4.0.0

`changed` is the only head (`-htr changed`); `-mins 5` (at least five correct predictions) and `-minhc 0.01`. We mine **pooled** over all the repositories (rules are patterns over link types, so they should transfer) and **per repository**, at rule length 3 (`-maxad 3`: one link between the changed function g and f) and 4 (two relations: a chain through a third function h, or two parallel relations between f and g). `-mini` (MiniAMIE, approximate) is run for comparison only. Every command line is recorded in `provenance.json`.

**Recount without tautological bindings.** AMIE lets different variables bind to the same entity, and has no option to forbid it. In `changed(i,g) AND overrides(h,f) AND overrides(h,g) => changed(i,f)` the binding f = g satisfies the body, and the head is then a copy of `changed(i,g)`: AMIE reports this rule with confidence 1.0, all of it from that binding. Any chain that goes out and back over one relation (`r . r^-1`, `r^-1 . r`) is inflated the same way. We therefore recount every rule's support and body size exactly from the facts (a join in pandas), leaving out bindings where the predicted function equals a function the body requires to be changed, and use the recounted numbers everywhere; AMIE's own numbers are kept as `amie_*` columns. The recount reproduces AMIE exactly for one-link rules (asserted), where f = g would need a self-loop and the facts have none. Rules whose recounted support falls below `-mins` are dropped. Applying a rule never links a function to itself either (section 6).
''')

code(r'''
MINS, MINHC = 5, 0.01
COMMANDS = []

def rel(p):
    """Paths relative to the repo for provenance; the jar is recorded as tools/amie/<jar> wherever it lives."""
    if Path(p) == AMIE_JAR:
        return f"tools/amie/{AMIE_JAR.name}"
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return Path(p).name

def run_amie(name, facts, maxad, extra=()):
    fpath = write_facts(facts, WORK / f"facts_{name}.tsv")
    out = WORK / f"rules_{name}_maxad{maxad}{''.join(extra).replace('-', '_')}.tsv"
    cmd = [JAVA, "-Xmx4G", "-jar", str(AMIE_JAR), "-htr", "changed", "-maxad", str(maxad), "-mins", str(MINS),
           "-minhc", str(MINHC), "-minis", "1", "-minc", "0", "-ompca", "-enstd", *extra,
           "-searchInfoOutputPath", str(out.with_suffix(".run.csv")), "-ofile", str(out), str(fpath)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK)
    secs = time.time() - t0
    assert r.returncode == 0 and out.exists(), r.stdout[-1500:] + r.stderr[-1500:]
    COMMANDS.append({"name": name, "maxad": maxad, "extra": list(extra), "seconds": round(secs, 1),
                     "command": " ".join(["java"] + [rel(c) for c in cmd[1:]])})
    if "-mini" in extra:  # MiniAMIE: own CSV format, ignores -htr, approximate support, no standard confidence
        return pd.read_csv(out), secs
    return parse_rules(out, facts), secs

# ---- recount rules exactly, without tautological bindings ----
def recount(atoms, head, by_rel):
    """(support, body size) of `atoms => head`, leaving out bindings where the head's function equals a function that a
    body atom changed(i, .) requires to be changed. Support and body size count distinct (issue, function) pairs, as AMIE does."""
    i, _, b = head
    todo, tab = list(atoms), None
    while todo:   # join the atoms in an order where each shares a variable with those already joined
        k = 0 if tab is None else next(j for j, (s_, _, o_) in enumerate(todo) if s_ in tab.columns or o_ in tab.columns)
        s_, r_, o_ = todo.pop(k)
        assert s_ != o_, "atoms with a repeated variable are not expected"
        t = by_rel[r_].rename(columns={"s": s_, "o": o_})
        tab = t if tab is None else tab.merge(t, on=[c for c in (s_, o_) if c in tab.columns])
    for v in {a[2] for a in atoms if a[1] == "changed" and a[0] == i}:
        tab = tab[tab[b] != tab[v]]
    pairs = tab[[i, b]].drop_duplicates()
    support = len(pairs.merge(by_rel["changed"].rename(columns={"s": i, "o": b}), on=[i, b]))
    return support, len(pairs)

def canonical_rule(atoms, head):
    """The rule as text with fixed variable names (?i issue, ?f predicted, ?g changed, then ?h, ?k, ?m), atoms sorted:
    AMIE's own variable names vary from run to run."""
    i, _, f = head
    names = {i: "?i", f: "?f"}
    for a in atoms:
        if a[1] == "changed" and a[0] == i and a[2] not in names:
            names[a[2]] = "?g"
    extra = iter(["?h", "?k", "?m", "?n"])
    for a in atoms:
        for v in (a[0], a[2]):
            if v not in names:
                names[v] = next(extra)
    body = sorted((names[a[0]], a[1], names[a[2]]) for a in atoms)
    body.sort(key=lambda a: a[1] != "changed")   # changed atom first, the rest alphabetically
    return "  ".join(" ".join(a) for a in body) + "  => " + " ".join((names[i], "changed", names[f]))

# ---- parse AMIE rules and turn them into links from f (head object) to g (the changed function) ----
def parse_rules(path, facts):
    df = pd.read_csv(path, sep="\t")
    by_rel = {r: g[["s", "o"]].drop_duplicates() for r, g in facts.groupby("r")}
    n_changed = len(by_rel["changed"])
    rows = []
    for _, r in df.iterrows():
        body, head = r["Rule"].split("=>")
        b, h = body.split(), tuple(head.split())
        atoms = [tuple(b[i:i + 3]) for i in range(0, len(b), 3)]
        path = rule_path(atoms, h)
        support, body_size = recount(atoms, h, by_rel)
        if len(atoms) == 2:   # one link: no tautological binding possible, so the recount must match AMIE
            assert (support, body_size) == (int(r["Support"]), int(r["Body Size"])), f"recount differs from AMIE: {r['Rule']}"
        rows.append({"rule": canonical_rule(atoms, h), "atoms": atoms, "head": h, "path": path,
                     "template": template(path) if path else "other: " + " AND ".join(" ".join(a) for a in atoms),
                     "support": support, "head_coverage": support / n_changed,
                     "std_confidence": support / body_size if body_size else 0.0, "body_size": body_size,
                     "amie_support": int(r["Support"]), "amie_std_confidence": float(r["Standard Confidence"]),
                     "amie_body_size": int(r["Body Size"])})
    out = pd.DataFrame(rows, columns=["rule", "atoms", "head", "path", "template", "support", "head_coverage", "std_confidence",
                                      "body_size", "amie_support", "amie_std_confidence", "amie_body_size"])
    out = out[out.support >= MINS]   # AMIE's minimum support, applied to the recounted support
    # symmetric relations make AMIE report the same rule in both directions: keep one per template
    out = out.sort_values(["std_confidence", "support", "template", "rule"], ascending=[False, False, True, True]) \
             .drop_duplicates("template").reset_index(drop=True)   # ties broken by text: AMIE's output order varies
    out["n_links"] = out.path.map(lambda p: sum(len(step) for step in p) if p else np.nan)
    out["shape"] = out.path.map(shape)
    out["description"] = out.path.map(describe)
    return out

def rule_path(atoms, head):
    """For changed(i,g) AND <links from f to g> => changed(i,f): the links as a tuple of steps from f to g. Each step is a
    tuple of (relation, forward) atoms that all hold between the same two functions: one atom is a plain link, several
    atoms are parallel relations (their intersection). A chain has several steps through intermediate functions.
    None for any other shape (e.g. two changed atoms), which needs labels at inference and is not used."""
    i, _, f = head
    changed = [a for a in atoms if a[1] == "changed"]
    if len(changed) != 1 or changed[0][0] != i:
        return None
    g = changed[0][2]
    rest = [a for a in atoms if a[1] != "changed"]
    if not rest or any(i in (a[0], a[2]) for a in rest):
        return None
    if len(rest) > 1 and all({a[0], a[2]} == {f, g} for a in rest):   # parallel relations between f and g
        return (tuple(sorted((a[1], a[1] in SYMMETRIC or a[0] == f) for a in rest)),)
    path, cur = [], f
    while rest:
        nxt = [a for a in rest if cur in (a[0], a[2])]
        if len(nxt) != 1:
            return None
        a = nxt[0]
        rest.remove(a)
        path.append(((a[1], a[1] in SYMMETRIC or a[0] == cur),))   # symmetric relations: no direction
        cur = a[2] if a[0] == cur else a[0]
    return tuple(path) if cur == g else None

def atom_text(r, fwd):
    return r if r in SYMMETRIC or fwd else f"{r}^-1"

def template(path):
    """Chains as `r1 . r2`, parallel relations as `r1 & r2` (sorted, so both directions of a symmetric rule match)."""
    return " . ".join(" & ".join(sorted(atom_text(r, fwd) for r, fwd in step)) for step in path)

def shape(path):
    if not path:
        return None
    return "chain" if len(path) > 1 else ("parallel" if len(path[0]) > 1 else "one link")

REL_TEXT = {
    "calls": "{a} calls {b}",
    "cochange": "{a} and {b} changed together in an earlier commit",
    "cochangeOften": "{a} and {b} changed together in 3 or more earlier commits",
    "sameFile": "{a} and {b} are in the same file",
    "sameClass": "{a} and {b} are methods of the same class",
    "overrides": "{a} overrides {b}",
    "usesClass": "{a} uses the class that defines {b}",
}

def describe(path):
    if not path:
        return None
    names = ["f"] + ["h", "k", "m"][: len(path) - 1] + ["g"]
    parts = [REL_TEXT[r].format(a=names[j], b=names[j + 1]) if fwd else REL_TEXT[r].format(a=names[j + 1], b=names[j])
             for j, step in enumerate(path) for r, fwd in step]
    return "If the fix changes g, and " + ", and ".join(parts) + ", it also changes f."

RUNS = {}
for maxad in (3, 4):
    for name in ["pooled"] + POOL:
        RUNS[(name, maxad)], secs = run_amie(name, FACTS[name], maxad)
        print(f"{name:12s} maxad {maxad}: {len(RUNS[(name, maxad)]):4d} rules ({RUNS[(name, maxad)].path.notna().sum()} usable as links) in {secs:.1f}s")
# diagnostics, not used downstream
RUNS[("pooled_with_self_support", 3)], _ = run_amie("pooled_with_self_support", FACTS["pooled_with_self_support"], 3)
MINI = {}
for maxad in (3, 4):
    mini, secs = run_amie("pooled", FACTS["pooled"], maxad, extra=("-mini",))
    head_changed = mini[mini.headRelation == "changed"]
    MINI[maxad] = {"seconds": round(secs, 1), "rules (all heads)": len(mini), "rules with head changed": len(head_changed),
                   "exact AMIE rules (head changed)": len(RUNS[("pooled", maxad)])}
print("MiniAMIE (-mini) for comparison: it ignores -htr, approximates support and reports no standard confidence, so it is not used")
display(pd.DataFrame(MINI).T)

for (name, maxad), rules in RUNS.items():
    rules.drop(columns=["atoms", "head", "path"]).to_csv(RULES_OUT / f"rules_{name}_maxad{maxad}.csv", index=False)

# what the recount changed: rules whose confidence AMIE overstated through f = g bindings
infl = pd.concat([r.assign(**{"rules from": n, "maxad": m}) for (n, m), r in RUNS.items() if m == 4 and n in ("pooled", *POOL)])
infl = infl[infl.amie_std_confidence - infl.std_confidence > 0.005]
print(f"rules (maxad 4, pooled and per repo) whose confidence AMIE overstated through f = g bindings: {len(infl)}")
display(infl[infl["rules from"] == "pooled"][["template", "amie_std_confidence", "amie_support", "std_confidence", "support"]]
        .sort_values("amie_std_confidence", ascending=False).round(3))
''')

md(r'''
## 5. How many rules clear each confidence threshold? (Oct 30 decision)

Counted after merging the two directions of symmetric rules, with the recounted confidence. "Usable" rules have the shape `changed(i,g) AND link(f,g) => changed(i,f)`, where the link is one relation, a chain of two through a third function, or two parallel relations between f and g; they become RuleLinks. Other shapes (for example two `changed` atoms) need labels at inference.
''')

code(r'''
THRESHOLDS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
count_rows = []
for (name, maxad), rules in RUNS.items():
    for th in THRESHOLDS:
        sel = rules[rules.std_confidence >= th]
        count_rows.append({"rules from": name, "maxad": maxad, "min confidence": th,
                           "rules": len(sel), "usable as links": int(sel.path.notna().sum())})
rule_counts = pd.DataFrame(count_rows)
rule_counts.to_csv(RESULTS / "amie_rule_counts.csv", index=False)
display(rule_counts.pivot_table(index=["rules from", "maxad"], columns="min confidence", values="rules", sort=False))

shape_rows = []
for (name, maxad), rules in RUNS.items():
    if name in ("pooled", *POOL):
        for _, r in rules.iterrows():
            shape_rows.append({"rules from": name, "maxad": maxad, "template": r.template, "shape": r.shape,
                               "std_confidence": r.std_confidence, "support": r.support,
                               "amie_std_confidence": r.amie_std_confidence, "amie_support": r.amie_support})
shapes = pd.DataFrame(shape_rows)
by_shape = shapes[shapes["rules from"] == "pooled"].groupby(["maxad", "template"]).agg(
    confidence=("std_confidence", "max"), support=("support", "max")).sort_values(["maxad", "confidence"], ascending=[True, False])
shapes.to_csv(RESULTS / "amie_rules_by_shape.csv", index=False)
print("Pooled rules by shape (one row per shape):")
display(by_shape.round(3))

ss = RUNS[("pooled_with_self_support", 3)].set_index("template")[["std_confidence", "support"]]
cmp = RUNS[("pooled", 3)].set_index("template")[["std_confidence", "support"]].join(ss.add_suffix("_with_self_support"), how="outer")
print("Effect of dropping self-supporting facts (pooled, maxad 3):")
display(cmp.sort_values("std_confidence_with_self_support", ascending=False).round(3))
''')

md(r'''
### Top rules in plain English (pooled, by standard confidence)
''')

code(r'''
top = pd.concat([RUNS[("pooled", 3)].assign(maxad=3), RUNS[("pooled", 4)].assign(maxad=4)]) \
        .dropna(subset=["description"]).sort_values(["std_confidence", "support", "template"], ascending=[False, False, True]) \
        .drop_duplicates("template").head(15)
top_tbl = top[["template", "shape", "description", "std_confidence", "support", "head_coverage", "amie_std_confidence"]].reset_index(drop=True)
top_tbl.to_csv(RESULTS / "amie_top_rules.csv", index=False)
display(top_tbl.round(3))
''')

md(r'''
## 6. Applying rules to an issue: links between candidates, from facts at the issue's time

For an issue at time t, a rule `changed(i,g) AND link(f,g) => changed(i,f)` links candidate f to candidate g (f ≠ g) when the link holds among facts that first hold **at or before t** (a chain: through some function h; parallel relations: all of them) (co-change: commits up to t; `cochangeOften`: 3 or more of them). No label is used: the link says "if g turns out to be changed, f probably is too". These links are the RuleLinks rows; RT's rule attention, the consistency penalty and next-function prediction (after g is picked) all read them.
''')

code(r'''
class TimeGraph:
    """Lineage-level adjacency of each relation with every fact dated <= t."""

    def __init__(self, R):
        self.R, self.N = R, R["N"]
        self.cache_t, self.cache = None, {}
        self.ev = {r: (e.a.values, e.b.values, e.time.values.astype("datetime64[ns]")) for r, e in R["events"].items()}

    def adj(self, relname, t):
        t = np.datetime64(t, "ns")
        if t != self.cache_t:
            self.cache_t, self.cache = t, {}
        if relname not in self.cache:
            if relname == "cochangeOften":
                a, b, tt = self.ev["cochange"]
                m = tt <= t
                w = sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(self.N, self.N)).tocsr()  # duplicates summed
                w.data = (w.data >= COCHANGE_OFTEN).astype(float)
                w.eliminate_zeros()
            else:
                a, b, tt = self.ev[relname]
                m = tt <= t
                w = sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(self.N, self.N)).tocsr()
                w.data[:] = 1.0
            self.cache[relname] = w
        return self.cache[relname]

def rule_links(tg, t, rules, f_ver, g_ver):
    """Links (f, g, rule index) for f in f_ver and g in g_ver (function version ids), at time t."""
    flin, glin = tg.R["flin"][f_ver], tg.R["flin"][g_ver]
    out = []
    for k, path in zip(rules.index, rules.path):
        M = None
        for j, step in enumerate(path):
            A = None
            for r, fwd in step:   # parallel relations: the pair must be linked by all of them
                X = tg.adj(r, t)
                X = X if fwd else X.T.tocsr()
                A = X if A is None else A.multiply(X).tocsr()
            if j == 0:
                A = A[flin]
            M = A if M is None else M @ A
        M = M[:, glin].tocoo()
        keep = flin[M.row] != glin[M.col]
        if keep.any():
            out.append(np.stack([f_ver[M.row[keep]], g_ver[M.col[keep]], np.full(keep.sum(), k)], 1))
    return np.concatenate(out) if out else np.zeros((0, 3), np.int64)

# candidates (the shortlist from notebook 01) and labels per issue
for R in DATA.values():
    cand = R["db"]["candidates"]
    iss = R["db"]["issues"].set_index("issue_id")
    g = R["gold"].set_index("issue_id")
    R["issue_rows"] = [dict(issue_id=i, time=iss.time[i], split=g.split[i], gold=set(g.function_id[i]),
                            cand=grp.function_id.to_numpy(np.int64), score=grp.text_score.values, rank01=grp.text_rank.values)
                       for i, grp in cand.groupby("issue_id", sort=True)]
    R["tg"] = TimeGraph(R)

def links_for_run(rules, min_conf, repos=None):
    """{repo: [links array per issue]} among each issue's shortlist, for usable rules with confidence >= min_conf."""
    out = {}
    for repo in repos or REPOS:
        R = DATA[repo]
        rr = rules(repo) if callable(rules) else rules
        rr = rr[rr.path.notna() & (rr.std_confidence >= min_conf)]
        out[repo] = [rule_links(R["tg"], row["time"], rr, row["cand"], row["cand"]) for row in R["issue_rows"]]
    return out
''')

md(r'''
## 7. Rule-propagation baseline and the threshold, tuned on validation

$$s'(f) = s(f) + \lambda \sum_{\text{rules } r \text{ linking } f \text{ to } g,\ c_r \ge \tau} c_r\, s(g)$$

where s is the TF-IDF score and g runs over the issue's shortlist. λ = 1 is the plain sum; because a dense rule (same file, confidence about 0.08) can fire for 30+ neighbours and swamp the text score, we also try λ = 0.3 and 0.1. Recall@K divides by **all** changed functions, as in notebook 01; TF-IDF's top 10 is always inside the shortlist, so the TF-IDF row equals notebook 01's.

We use **pooled** rules, as the proposal does (rules are link patterns that should transfer to unseen repositories, and RT's attention weight β_t is shared per template); per-repository rules are shown on validation for comparison only. Rule length (3 or 4), τ and λ are tuned on the **validation** issues of all four repositories pooled, by Recall@10 (ties: Recall@5, then the higher τ, i.e. fewer rules, then the smaller λ), and test is reported once for that choice. Validation has only about 50 issues, so differences of a few points are noise.
''')

code(r'''
KS = (1, 5, 10)
TAUS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
LAMBDAS = [1.0, 0.3, 0.1]

def recalls(order_ids, gold):
    return {f"R@{k}": len(set(order_ids[:k]) & gold) / len(gold) for k in KS}

def evaluate(links_by_repo, rules_by_repo, tau, lam=1.0, keep=None):
    """Recall@K per issue. Uses labels, so it runs on the pool's repositories only. Pass a list as `keep` to also
    collect the score of every candidate (pipeline mode saves them for the baselines_<dataset> runs)."""
    rows = []
    for repo in POOL:
        R = DATA[repo]
        conf = rules_by_repo(repo).std_confidence if rules_by_repo is not None else None
        for row, L in zip(R["issue_rows"], links_by_repo[repo] if links_by_repo else [None] * len(R["issue_rows"])):
            cand, s = row["cand"], row["score"]
            score = s.copy()
            if L is not None and len(L):
                c = conf.loc[L[:, 2]].values
                m = c >= tau
                pos = {f: j for j, f in enumerate(cand)}
                fi = np.array([pos[f] for f in L[m, 0]], dtype=np.int64)
                gi = np.array([pos[g] for g in L[m, 1]], dtype=np.int64)
                np.add.at(score, fi, lam * c[m] * s[gi])
            by_score = np.lexsort((cand, -score))
            order = cand[by_score]
            rows.append({"repo": repo, "issue_id": row["issue_id"], "split": row["split"], **recalls(order, row["gold"])})
            if keep is not None:
                rank = np.empty(len(cand), np.int64)
                rank[by_score] = np.arange(1, len(cand) + 1)
                keep.append(pd.DataFrame({"repo": repo, "issue_id": row["issue_id"], "split": row["split"], "function_id": cand,
                                          "score": score, "rank": rank, "label": [f in row["gold"] for f in cand],
                                          "n_gold": len(row["gold"])}))
    return pd.DataFrame(rows)

def pooled_mean(df):
    return df.groupby("split", sort=False)[[f"R@{k}" for k in KS]].mean().reindex(list(SPLITS))

CONFIGS = {
    ("pooled", 3): lambda repo: RUNS[("pooled", 3)],
    ("pooled", 4): lambda repo: RUNS[("pooled", 4)],
    ("per-repo", 3): lambda repo: RUNS[(repo, 3)],
    ("per-repo", 4): lambda repo: RUNS[(repo, 4)],
}
# pooled rules give links to every repository; per-repository rules exist only for the pool
LINKS = {cfg: links_for_run(f, min(TAUS), None if cfg[0] == "pooled" else POOL) for cfg, f in CONFIGS.items()}

tfidf = evaluate(None, None, 0)
tuning, per_issue = [], {}
for cfg, f in CONFIGS.items():
    for tau in TAUS:
        n_rules = int(((RUNS[("pooled", cfg[1])] if cfg[0] == "pooled" else pd.concat([RUNS[(r, cfg[1])] for r in POOL])).pipe(
            lambda x: (x.path.notna() & (x.std_confidence >= tau)).sum())))
        for lam in LAMBDAS:
            df = evaluate(LINKS[cfg], f, tau, lam)
            per_issue[(cfg, tau, lam)] = df
            m = pooled_mean(df)
            tuning.append({"rules": cfg[0], "maxad": cfg[1], "tau": tau, "lambda": lam, "usable rules": n_rules,
                           **{f"val R@{k}": m.loc["val", f"R@{k}"] for k in KS}, **{f"train R@{k}": m.loc["train", f"R@{k}"] for k in KS}})
tuning = pd.DataFrame(tuning)
tf = pooled_mean(tfidf)
print("TF-IDF (pooled):", {s: {k: round(v, 3) for k, v in tf.loc[s].items()} for s in ("train", "val")})
print("Best 15 settings on validation:")
display(tuning.sort_values(["val R@10", "val R@5"], ascending=False).head(15).round(3))
print("Plain sum (lambda = 1), by tau:")
display(tuning[tuning["lambda"] == 1.0].pivot_table(index=["rules", "maxad"], columns="tau", values="val R@10", sort=False).round(3))

best = tuning[tuning.rules == "pooled"].sort_values(["val R@10", "val R@5", "tau", "lambda"], ascending=[False, False, False, True]).iloc[0]
BEST_CFG, BEST_TAU, BEST_LAM = (best["rules"], int(best["maxad"])), float(best["tau"]), float(best["lambda"])
print(f"chosen on validation: {BEST_CFG[0]} rules, maxad {BEST_CFG[1]}, tau = {BEST_TAU}, lambda = {BEST_LAM} "
      f"(val R@10 {best['val R@10']:.3f} vs TF-IDF {tf.loc['val', 'R@10']:.3f})")
''')

md(r'''
### Validation and test, next to TF-IDF and notebook 01's graph smoothing

Test is evaluated once, for the setting chosen above. "Graph smoothing" is notebook 01's TF-IDF + calls/siblings/co-change smoothing (weights from a grid search on training issues), read from `results/<repo>_per_issue.csv` and pooled over the same issues.
''')

code(r'''
chosen = per_issue[(BEST_CFG, BEST_TAU, BEST_LAM)]
gs = pd.concat([pd.read_csv(per_issue_csv(r)) for r in POOL])
gs = gs[gs.method == "TF-IDF + graph smoothing"].drop_duplicates(["repo", "issue_key"])
key_to_id = pd.concat([pd.read_parquet(DATA[r]["dir"] / "eval_issue_gold.parquet").assign(repo=r) for r in POOL])
gs = gs.merge(key_to_id[["repo", "issue_key", "issue_id"]], on=["repo", "issue_key"])
# notebook 01's TF-IDF per issue, to check that the shortlist TF-IDF here matches
tf01 = pd.concat([pd.read_csv(per_issue_csv(r)) for r in POOL])
tf01 = tf01[tf01.method == "TF-IDF text match"].drop_duplicates(["repo", "issue_key"]).merge(key_to_id[["repo", "issue_key", "issue_id"]], on=["repo", "issue_key"])
chk = tfidf.merge(tf01, on=["repo", "issue_id"], suffixes=("", "_01"))
assert len(chk) == len(tfidf) and np.allclose(chk["R@10"], chk["R@10_01"]) and np.allclose(chk["R@5"], chk["R@5_01"]), "TF-IDF on the shortlist should match notebook 01"

def table(df, name):
    out = []
    for split in ("val", "test"):
        for scope, d in [("pooled", df)] + [(r, df[df.repo == r]) for r in POOL]:
            d = d[d.split == split]
            out.append({"method": name, "split": split, "repos": scope, "issues": len(d), **d[[f"R@{k}" for k in KS]].mean().to_dict()})
    return pd.DataFrame(out)

label = f"rule propagation ({BEST_CFG[0]} rules, maxad {BEST_CFG[1]}, tau {BEST_TAU}, lambda {BEST_LAM})"
prop = pd.concat([table(tfidf, "TF-IDF text match"), table(gs, "TF-IDF + graph smoothing (01)"), table(chosen, label)], ignore_index=True)
prop.to_csv(RESULTS / "rule_propagation.csv", index=False)
tuning.to_csv(RESULTS / "rule_propagation_tuning.csv", index=False)
chosen.assign(method=label).to_csv(RESULTS / "rule_propagation_per_issue.csv", index=False)
PROPAGATION_SCORES = []   # pipeline mode: the chosen setting's score for every candidate (saved in section 9)
if SPEC:
    evaluate(LINKS[BEST_CFG], CONFIGS[BEST_CFG], BEST_TAU, BEST_LAM, keep=PROPAGATION_SCORES)
display(prop[prop.repos == "pooled"].pivot(index="method", columns="split", values=["R@1", "R@5", "R@10"]).round(3))
display(prop[prop.repos != "pooled"].pivot_table(index=["repos", "method"], columns="split", values="R@10", sort=False).round(3))
''')

md(r'''
## 8. Coverage if rule links chose the shortlist's neighbours

Notebook 01's shortlist adds the call and co-change neighbours of the top 50 text matches. Here the neighbours are instead functions linked by a chosen rule (confidence >= τ) to one of the top 50, ordered by their rule score (sum of confidence x the top-50 function's text score), up to 150. The candidate pool is every non-test function that exists at the issue's time, from notebook 01's side file `function_end.parquet` (end times are kept out of the RelBench tables, since they reveal later changes). We check that the pool and its text ranks match notebook 01 exactly. Coverage is the fraction of changed functions inside the shortlist: the ceiling on RT's Recall.
''')

code(r'''
def subtokens(text):  # same as notebook 01
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    return [t for t in re.split(r"[^A-Za-z0-9]+", text.lower()) if len(t) > 1 and not t.isdigit()]

SHORTLIST_TOP, SHORTLIST_MAX = 50, 150
best_rules = CONFIGS[BEST_CFG]
cov_rows = []
for repo in POOL:   # uses labels
    R = DATA[repo]
    db = R["db"]
    fn, nt = db["functions"], ~R["is_test"]
    text = (db["files"].path.values[ids(fn.file_id)] + " " + fn.name.values + " " + fn.code.str[:4000].values)
    vec = TfidfVectorizer(tokenizer=subtokens, lowercase=False, token_pattern=None, sublinear_tf=True, min_df=2)
    F = vec.fit_transform(text[nt])
    row_of = np.full(R["N"], -1); row_of[np.flatnonzero(nt)] = np.arange(nt.sum())
    Q = vec.transform(db["issues"].set_index("issue_id").loc[[r["issue_id"] for r in R["issue_rows"]]].text.values)
    vf, flin = R["valid_from"], R["flin"]
    # end times come from notebook 01's side file (not a RelBench table: RT must not see them)
    valid_to = pd.read_parquet(R["dir"] / "function_end.parquet").set_index("function_id").valid_to \
                 .reindex(np.arange(R["N"])).values.astype("datetime64[ns]")
    rr = best_rules(repo)
    rr = rr[rr.path.notna() & (rr.std_confidence >= BEST_TAU)]
    for q, row in enumerate(R["issue_rows"]):
        t = np.datetime64(row["time"], "ns")
        pool = np.flatnonzero(nt & (vf <= t) & ~(valid_to <= t))
        s = np.asarray((F[row_of[pool]] @ Q[q].T).todense()).ravel()
        cs = dict(zip(row["cand"], row["score"]))
        assert np.allclose([s[np.searchsorted(pool, c)] for c in row["cand"] if c in set(pool)], [cs[c] for c in row["cand"] if c in set(pool)])
        order = pool[np.lexsort((pool, -s))]
        rank_here = {f: r + 1 for r, f in enumerate(order)}
        rank_ok = np.mean([rank_here[c] == r01 for c, r01 in zip(row["cand"], row["rank01"])])
        top = order[:SHORTLIST_TOP]
        L = rule_links(R["tg"], row["time"], rr, pool, top) if len(rr) else np.zeros((0, 3), np.int64)
        sc = dict(zip(pool, s))
        gain = {}
        for f, g, k in L:
            if f not in set(top):
                gain[f] = gain.get(f, 0.0) + rr.std_confidence[k] * sc[g]
        extra = sorted(gain, key=lambda f: (-gain[f], f))[: SHORTLIST_MAX - SHORTLIST_TOP]
        rule_sl = set(top) | set(extra)
        gold = row["gold"]
        n01 = len(row["cand"])
        cov = lambda S: len(set(S) & gold) / len(gold)
        cov_rows.append({"repo": repo, "issue_id": row["issue_id"], "split": row["split"],
                         "pool": len(pool), "missing from pool": len(set(row["cand"]) - set(pool)), "text rank as in 01": rank_ok,
                         "size: 01 shortlist": n01, "size: rule shortlist": len(rule_sl),
                         "coverage: text top 50": cov(top),
                         "coverage: 01 shortlist (calls + co-change)": cov(row["cand"]),
                         "coverage: text top-N, same size as 01": cov(order[:n01]),
                         "coverage: top 50 + rule neighbours": cov(rule_sl),
                         "coverage: text top-N, same size as rule shortlist": cov(order[:len(rule_sl)])})
cov_df = pd.DataFrame(cov_rows)
assert cov_df["missing from pool"].sum() == 0, "every 01 candidate should be in the pool"
assert cov_df["text rank as in 01"].min() > 0.99, "pool or text ranks differ from notebook 01"
print("pool check passed: same text ranks as notebook 01 for every candidate")
cov_df.to_csv(RESULTS / "rule_shortlist_coverage_per_issue.csv", index=False)
cols = [c for c in cov_df.columns if c.startswith(("size", "coverage"))]
cov_tbl = pd.concat([cov_df[cov_df.split.isin(["val", "test"])].groupby("repo")[cols].mean(),
                     cov_df[cov_df.split.isin(["val", "test"])][cols].mean().rename("pooled (val+test)").to_frame().T])
cov_tbl.to_csv(RESULTS / "rule_shortlist_coverage.csv")
display(cov_tbl.round(3).T)
''')

md(r'''
## 9. Write the Rules and RuleLinks tables

By hand: into each export's `db/` folder, at the threshold chosen above. Pipeline mode: into the rule-build folder, one sub-folder per repository, with every usable **maxad-4** rule (one link, parallel and chain: `EXPORT_CFG`) down to `EXPORT_MIN_CONF` = 0.10, not the validation choice; the validation choice above is used only for the propagation baseline. The floor keeps the rule zip small: chains through same-file or same-class links are dense. If the links still exceed `EXPORT_MAX_LINK_ROWS`, the lowest-confidence chain rules are dropped (printed, and recorded in `manifest.json` under `exported`). Rules are numbered from the highest confidence down, so keeping only the rules at or above a threshold keeps the same ids; the threshold is then chosen per experiment (`rule_min_conf` in the experiment file) without a new rule build.

- **`rules`** (no time column: mined once from training fixes, so it is static): one row per usable rule at the chosen threshold, with its template (the link pattern that RT's per-template attention weight β_t is shared over), its shape (one link, chain, parallel), a plain-English description for RT to read as text, and the recounted support, head coverage and standard confidence. With pooled rules every repository gets the same table and ids.
- **`rule_links`**: one row per (issue, candidate f, candidate g, rule): "if g is changed, f probably is too", time = the issue's time, built from facts dated at or before it. f and g are both in the issue's shortlist (`candidates`).

Time columns are written as `datetime64[ns]` (TODO `rt-time-dtype`: RT's sampler expects nanoseconds).
''')

code(r'''
def check_links_dated(R, row, L, rules):
    """Leakage check: every RuleLink of a one-step rule (one link, or parallel relations) is backed by facts dated
    <= the issue's time, one per relation."""
    t = np.datetime64(row["time"], "ns")
    first = {}
    for k in np.unique(L[:, 2]):
        path = rules.path[k]
        if len(path) != 1:
            continue
        sel = L[L[:, 2] == k]
        for r, fwd in path[0]:
            a, b = R["flin"][sel[:, 0]], R["flin"][sel[:, 1]]
            if not fwd:
                a, b = b, a
            if r not in first:
                e = R["events"]["cochange" if r == "cochangeOften" else r]
                if r == "cochangeOften":   # the time of the 3rd co-change commit
                    e = e.sort_values("time", kind="stable")
                    e = e[e.groupby(["a", "b"]).cumcount() == COCHANGE_OFTEN - 1]
                    first[r] = dict(zip(zip(e.a, e.b), e.time))
                else:
                    first[r] = {kk: v for kk, v in e.groupby(["a", "b"]).time.min().items()}
            ts = np.array([first[r].get((x, y), pd.NaT) for x, y in zip(a, b)], dtype="datetime64[ns]")
            assert (~np.isnat(ts)).all() and (ts <= t).all(), f"rule link from a fact after the issue ({r})"

def check_chain_links_dated(R, row, L, rules):
    """Leakage check for chains (two steps: f -r1- h -r2- g, each step one relation or parallel relations): every
    link (f, g) must have some h with every relation of both steps backed by facts first dated <= the issue's time.
    Recomputed from R["events"] (first date per pair; cochangeOften: the date of the 3rd co-change commit), not
    from TimeGraph, so it checks rule_links() independently."""
    t = np.datetime64(row["time"], "ns")
    N = R["N"]
    if "first_dated" not in R:
        R["first_dated"] = {}
    at_t = {}   # (relation, forward) -> adjacency at this issue's time
    for k in np.unique(L[:, 2]):
        path = rules.path[k]
        if len(path) == 1:
            continue
        sel = L[L[:, 2] == k]
        a_lin, b_lin = R["flin"][sel[:, 0]], R["flin"][sel[:, 1]]
        M = None
        for j, step in enumerate(path):
            A = None
            for r, fwd in step:
                if r not in R["first_dated"]:
                    e = R["events"]["cochange" if r == "cochangeOften" else r]
                    if r == "cochangeOften":
                        e = e.sort_values("time", kind="stable")
                        e = e[e.groupby(["a", "b"]).cumcount() == COCHANGE_OFTEN - 1][["a", "b", "time"]]
                    else:
                        e = e.groupby(["a", "b"], as_index=False).time.min()
                    R["first_dated"][r] = (e.a.values, e.b.values, e.time.values.astype("datetime64[ns]"))
                if (r, fwd) not in at_t:
                    a, b, tt = R["first_dated"][r]
                    m = tt <= t
                    X = sp.csr_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(N, N))
                    at_t[(r, fwd)] = X if fwd else X.T.tocsr()
                X = at_t[(r, fwd)]
                A = X if A is None else A.multiply(X).tocsr()
            if j == 0:
                A = A[np.unique(a_lin)]
                rows = {x: i for i, x in enumerate(np.unique(a_lin))}
            M = A if M is None else M @ A
        M = M.tocsr()
        ok = np.asarray(M[[rows[x] for x in a_lin], b_lin]).ravel() > 0
        assert ok.all(), f"chain rule link from a fact after the issue ({rules.template[k]})"

# What the pipeline exports. Validation above picks BEST_CFG (maxad 3: one-link rules only) for the propagation
# baseline. The exported tables instead use the maxad-4 rules, so they also hold the two-link rules (shape `chain`:
# f -r1- h -r2- g, and `parallel`: f, g linked by two relations at once). One-link rules mostly repeat edges RT
# already reads in the export; a chain links functions that no single edge links. By hand (no SPEC) nothing changes.
EXPORT_CFG = ("pooled", 4) if SPEC else BEST_CFG
# The lowest confidence written. Was min(TAUS) = 0.01 in pipeline mode; with maxad 4 that holds 113 rules, and chains
# through sameFile / sameClass / cochange would give tens of millions of links (the rule zip must stay small enough
# to upload, about 40 MB). 0.10 keeps 27 pooled rules on dev6 (5 one-link, 10 chain, 12 parallel).
EXPORT_MIN_CONF = 0.10 if SPEC else BEST_TAU
# Size guard (pipeline mode): if the links of all repositories together exceed this many rows (about 1.6 bytes a row
# zipped, from the Nov 11 dev6 build), chain rules are dropped from the lowest confidence up until they fit.
EXPORT_MAX_LINK_ROWS = 25_000_000
export_rules = CONFIGS[EXPORT_CFG]
WRITE_TAU = EXPORT_MIN_CONF   # pipeline mode: the threshold per experiment is applied later (rule_min_conf)
CHAIN_MIN_CONF = WRITE_TAU

# link rows per rule, before writing (LINKS already holds every rule at confidence >= min(TAUS))
_rr = export_rules(REPOS[0])
_rr = _rr[_rr.path.notna() & (_rr.std_confidence >= WRITE_TAU)]
_n = pd.Series(0, index=_rr.index, dtype=np.int64)
for repo in REPOS:
    for L in LINKS[EXPORT_CFG][repo]:
        if len(L):
            idx, cnt = np.unique(L[:, 2], return_counts=True)
            _n = _n.add(pd.Series(cnt, index=idx), fill_value=0).astype(np.int64)
_n = _n.reindex(_rr.index).fillna(0).astype(np.int64)
link_count = _rr.assign(link_rows=_n.values)[["template", "shape", "std_confidence", "support", "link_rows"]]
print(f"rules at confidence >= {WRITE_TAU} (rules {EXPORT_CFG[0]}, maxad {EXPORT_CFG[1]}) and their link rows, all repositories:")
display(link_count.sort_values("std_confidence", ascending=False).round(3))
display(link_count.groupby("shape").agg(rules=("template", "size"), link_rows=("link_rows", "sum")))
if SPEC and link_count.link_rows.sum() > EXPORT_MAX_LINK_ROWS:
    chains = link_count[link_count["shape"] == "chain"].sort_values("std_confidence")
    total = link_count.link_rows.sum()
    for conf, n in zip(chains.std_confidence, chains.link_rows):
        if total <= EXPORT_MAX_LINK_ROWS:
            break
        total -= n
        CHAIN_MIN_CONF = float(np.nextafter(conf, 1))
    print(f"size guard: chain rules kept only at confidence >= {CHAIN_MIN_CONF:.4f}; {total:,} link rows")

written, LINKS_PER_TEMPLATE = {}, {}
for repo, R in DATA.items():
    rr = export_rules(repo)
    rr = rr[rr.path.notna() & (rr.std_confidence >= WRITE_TAU) & ((rr["shape"] != "chain") | (rr.std_confidence >= CHAIN_MIN_CONF))]
    rr = rr.sort_values(["std_confidence", "support", "template"], ascending=[False, False, True])
    rules_tbl = pd.DataFrame({
        "rule_id": np.arange(len(rr)),
        "template": rr.template.values,
        "n_links": rr.n_links.astype(int).values,
        "shape": rr["shape"].values,
        "description": rr.description.values,
        "amie_rule": rr.rule.values,
        "support": rr.support.values,
        "head_coverage": rr.head_coverage.values,
        "std_confidence": rr.std_confidence.values,
        "mined_from": "pooled training fixes of " + "+".join(POOL) if EXPORT_CFG[0] == "pooled" else f"training fixes of {repo}",
    })
    new_id = dict(zip(rr.index, rules_tbl.rule_id))
    link_rows = []
    for row, L in zip(R["issue_rows"], LINKS[EXPORT_CFG][repo]):
        L = L[np.isin(L[:, 2], rr.index)]
        if len(L):
            check_links_dated(R, row, L, export_rules(repo))
            check_chain_links_dated(R, row, L, export_rules(repo))
            link_rows.append(pd.DataFrame({"issue_id": row["issue_id"], "function_id": L[:, 0], "other_function_id": L[:, 1],
                                           "rule_id": [new_id[k] for k in L[:, 2]], "time": row["time"]}))
    links_tbl = pd.concat(link_rows, ignore_index=True) if link_rows else pd.DataFrame(columns=["issue_id", "function_id", "other_function_id", "rule_id", "time"])
    links_tbl["confidence"] = links_tbl.rule_id.map(dict(zip(rules_tbl.rule_id, rules_tbl.std_confidence)))
    links_tbl["time"] = pd.to_datetime(links_tbl.time).astype("datetime64[ns]")
    links_tbl = links_tbl.sort_values(["time", "issue_id", "function_id", "other_function_id", "rule_id"], kind="stable").reset_index(drop=True)
    for c in ("issue_id", "function_id", "other_function_id", "rule_id"):
        links_tbl[c] = links_tbl[c].astype("Int64")
    links_tbl = links_tbl[["issue_id", "function_id", "other_function_id", "rule_id", "confidence", "time"]]

    # every link joins two shortlisted candidates of the same issue
    cand = R["db"]["candidates"]
    pairs = set(zip(cand.issue_id, cand.function_id))
    assert all((i, f) in pairs and (i, g) in pairs for i, f, g in zip(links_tbl.issue_id, links_tbl.function_id, links_tbl.other_function_id))

    if SPEC:   # pipeline mode: the rule build gets the tables; the export is left as notebook 01 wrote it
        tdir = Path(SPEC["out"]) / repo
        tdir.mkdir(parents=True, exist_ok=True)
        rules_tbl.to_parquet(tdir / "rules.parquet", index=False)
        links_tbl.to_parquet(tdir / "rule_links.parquet", index=False)
        kept = [d for d in PROPAGATION_SCORES if d.repo.iloc[0] == repo]
        if kept:
            pd.concat(kept, ignore_index=True).to_parquet(tdir / "rule_propagation_scores.parquet", index=False)
    else:
        rules_tbl.to_parquet(R["dir"] / "db" / "rules.parquet", index=False)
        links_tbl.to_parquet(R["dir"] / "db" / "rule_links.parquet", index=False)
        man = R["manifest"]
        man["tables"]["rules"] = {"pkey": "rule_id", "time_col": None, "fkeys": {}}
        man["tables"]["rule_links"] = {"pkey": None, "time_col": "time",
                                       "fkeys": {"issue_id": "issues", "function_id": "functions", "other_function_id": "functions", "rule_id": "rules"}}
        yaml.safe_dump(man, open(R["dir"] / "manifest.yaml", "w"), sort_keys=False)
    n_iss = len(R["issue_rows"])
    written[repo] = {"rules": len(rules_tbl), "rule_links": len(links_tbl),
                     "issues with a link": links_tbl.issue_id.nunique(), "issues": n_iss,
                     "links per issue (mean)": len(links_tbl) / n_iss,
                     "candidates with a link (share)": links_tbl.groupby("issue_id").function_id.nunique().sum() / len(cand)}
    per_template = links_tbl.merge(rules_tbl[["rule_id", "template"]], on="rule_id").groupby("template").size() / n_iss
    LINKS_PER_TEMPLATE[repo] = per_template
print("leakage check passed: every RuleLink (one link, parallel, and chain through some function) is backed by facts dated at or before its issue")
display(pd.DataFrame(written).T.round(3))
print("RuleLinks per issue, by rule template:")
display(pd.DataFrame(LINKS_PER_TEMPLATE).round(1))
''')

md(r'''
## 10. Validate with RelBench and record provenance

By hand: each export is validated and gets a `provenance.json` entry. Pipeline mode: the rule build gets a `manifest.json` that says which repositories and exports the rules were mined on and which exports the links were written for.
''')

code(r'''
CHOSEN = {"rules": BEST_CFG[0], "maxad": BEST_CFG[1], "min_std_confidence": BEST_TAU, "propagation_lambda": BEST_LAM,
          "tuned_on": "val R@10, pooled over repos"}
if SPEC:
    used = set(FACTS["pooled"].r)
    json.dump({
        "id": SPEC["id"], "pool": SPEC["pool"], "code_commit": GIT_COMMIT,
        "mined_on": {r: {"export": SPEC["repos"][r]["export_id"], "fingerprint": SPEC["repos"][r]["fingerprint"],
                         "train_cutoff": str(DATA[r]["val_ts"].date()),
                         "train_issues": int((DATA[r]["gold"].split == "train").sum()), "facts": len(FACTS[r])} for r in POOL},
        "applied_to": {r: SPEC["repos"][r]["export_id"] for r in REPOS},
        "relations": [r for r in REL_TEXT if r in used],
        "amie": {"version": AMIE_VERSION, "jar_sha256": AMIE_SHA256, "java": JAVA_VERSION, "min_support": MINS,
                 "min_head_coverage": MINHC, "max_len": EXPORT_CFG[1], "confidence": "standard", "commands": COMMANDS},
        "chosen": CHOSEN, "min_confidence_written": WRITE_TAU, "self_support_filter": True,
        "exported": {"rules": EXPORT_CFG[0], "maxad": EXPORT_CFG[1], "min_std_confidence": WRITE_TAU,
                     "chain_min_std_confidence": CHAIN_MIN_CONF, "max_link_rows": EXPORT_MAX_LINK_ROWS},
        "counts": {"rules": written[REPOS[0]]["rules"], "rule_links": {r: written[r]["rule_links"] for r in REPOS}},
    }, open(Path(SPEC["out"]) / "manifest.json", "w"), indent=2)
    print(f"rule build {SPEC['id']}: manifest.json written; mined on {POOL}, applied to {REPOS}")
for repo, R in ({} if SPEC else DATA).items():
    check = subprocess.run([sys.executable, "-m", "relbench.validate", str(R["dir"])], capture_output=True, text=True)
    print(f"{repo}: RelBench validation", "PASSED" if check.returncode == 0 else f"FAILED (exit {check.returncode})\n{check.stdout[-1500:]}{check.stderr[-1500:]}")
    assert check.returncode == 0

    prov_path = R["dir"] / "provenance.json"
    prov = json.load(open(prov_path)) if prov_path.exists() else {"steps": []}
    prov["steps"] = [s for s in prov["steps"] if s.get("notebook") != "03"] + [{
        "notebook": "03", "git_commit": GIT_COMMIT, "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "amie_version": AMIE_VERSION, "amie_jar_sha256": AMIE_SHA256, "java": JAVA_VERSION,
        "repos_pooled": REPOS, "min_support": MINS, "min_head_coverage": MINHC, "confidence": "standard",
        "chosen": CHOSEN,
        "self_support_filter": True,
        "rule_metrics": "recounted from the facts without bindings where the predicted function equals a changed one (AMIE's own numbers: amie_* columns in results/amie/)",
        "commands": COMMANDS,
    }]
    json.dump(prov, open(prov_path, "w"), indent=2)
print("manifest.json written" if SPEC else "provenance.json updated")
''')

md(r'''
## Summary
''')

code(r'''
print("Rules by minimum standard confidence (pooled and per repository, maxad 3 / 4):")
display(rule_counts[rule_counts["rules from"].isin(["pooled", *POOL])].pivot_table(
    index=["rules from", "maxad"], columns="min confidence", values="rules", sort=False))
print(f"\nChosen on validation: {BEST_CFG[0]} rules, maxad {BEST_CFG[1]}, tau {BEST_TAU}, lambda {BEST_LAM}")
display(prop[prop.repos == "pooled"].pivot(index="method", columns="split", values=["R@1", "R@5", "R@10"]).round(3))
display(cov_tbl.loc[["pooled (val+test)"]].round(3).T)
''')


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for i, c in enumerate(nb.cells):
        c.id = f"cell-{i:02d}"  # stable ids, so rebuilding gives a clean diff
    return nb


def sources(nb) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build notebooks/03_amie_rules.ipynb from this file.")
    parser.add_argument("--check", action="store_true", help="only compare the committed notebook with this source")
    parser.add_argument("--out", type=Path, default=NOTEBOOK, help="where to write the notebook")
    args = parser.parse_args()
    nb = build()
    if args.check:
        same = sources(nb) == sources(json.loads(NOTEBOOK.read_text(encoding="utf-8")))
        print("notebooks/03_amie_rules.ipynb is current" if same else
              "notebooks/03_amie_rules.ipynb is out of date: run `python scripts/build_03_amie.py`")
        sys.exit(0 if same else 1)
    nbf.write(nb, args.out)
    print(len(nb.cells), "cells ->", args.out)


if __name__ == "__main__":
    main()
