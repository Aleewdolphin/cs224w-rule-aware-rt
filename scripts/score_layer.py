"""E26 laptop gate: a smoothing layer on saved RT scores, fitted by 2-fold cross-fit on validation.

    final score = RT score + w * (mean RT score of the candidate's linked candidates in the same issue's shortlist)

One weight w for all link types, pooled: calls (either direction), same direct container (class, file, or the
enclosing function of a nested function), and co-change in a commit dated at or before the issue. w = 0 is plain RT.
A candidate with no linked candidate in the shortlist gets a neighbour mean of 0.

Arms (validation only unless --test):
    plain     w = 0
    layer     w fitted on the real links
    rewired   the same layer on links rewired at random inside each shortlist, every candidate keeping its number of links
    swap      neighbours' TF-IDF scores in place of their RT scores (TF-IDF rescaled per issue to RT's mean and spread)

Validation gate (the default; test rows are dropped as soon as the scores are read):

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/score_layer.py --scores <RT per_candidate.parquet> --tfidf <TF-IDF per_candidate.parquet>

One-time test read (fits w on all validation issues, then scores test once):

    python scripts/score_layer.py --scores ... --tfidf ... --test

Links come from the dataset's exports (datasets/<name>.yaml, zips on $CS224W_DRIVE, unpacked into $CS224W_CACHE),
built with notebook 03's own code (scripts/build_03_amie.py: load_repo, build_events, TimeGraph), so they are the
same lineage-level, time-dated facts the AMIE rule links use. Recall is rule_aware_rt.evaluation.issue_recalls and the
paired interval is rule_aware_rt.metrics.paired_comparison, the same code scripts/evaluate.py uses.

E29 (`--links rules`, validation only): the same layer, but the links are the dataset's mined rule links
(`rule_links.parquet` of its rule build), each weighted by its rule's confidence, and the neighbour term is the
confidence-weighted mean. A row (f, g, rule) says "if g is changed, f probably is too", so f receives g's score.

    final score = RT score + w * sum_g c(f, g) * RT(g) / sum_g c(f, g),   c(f, g) = summed confidence of the rules linking f to g

Arms: plain; the rule layer at each `--min-conf`; and, at the lowest threshold, `--shuffles` controls in which
`other_function_id` is permuted within each (issue, rule) group (self-links that this makes are dropped).
The default (`--links graph`) is E26, unchanged.

    python scripts/score_layer.py --scores ... --tfidf ... --links rules [--min-conf 0.05,0.11] [--shuffles 20]
"""

from __future__ import annotations

import argparse
import ast
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import score_fit as fit  # noqa: E402
from rule_aware_rt import runs  # noqa: E402
from rule_aware_rt.evaluation import issue_recalls  # noqa: E402
from rule_aware_rt.metrics import paired_comparison  # noqa: E402

LINK_TYPES = ("calls", "container", "cochange")
# The weights tried when fitting w: -2 to 2 in steps of 0.05 (81 values). RT scores are probabilities, and a
# neighbour mean is on the same scale, so w = 1 gives neighbours as much say as the candidate itself.
W_GRID = tuple(np.round(np.arange(-2.0, 2.0 + 1e-9, 0.05), 2))
FIT_K = fit.FIT_K       # w maximises mean per-issue Recall@10 on the fitting half
REWIRE_SEED = 0
WIN_GAIN = fit.WIN_GAIN # the team's win rule: gain >= 0.05 with the paired 95% interval above 0
ABOUT_ZERO = 0.01       # stop rule: a gain below this counts as "about 0"; a control within this of the layer "does as well"


# =====================================================================================================
# data: one record per issue
# =====================================================================================================

@dataclass
class Issue:
    repo: str
    issue_id: int
    split: str
    tier: str
    function_id: np.ndarray       # one per shortlisted candidate, in a fixed order
    rt: np.ndarray                # RT's score
    tfidf: np.ndarray             # TF-IDF score of the same candidates
    label: np.ndarray             # bool
    n_gold: int
    tiebreak: np.ndarray          # TF-IDF rank, the pipeline's tie-break
    # link type -> symmetric bool matrix over the shortlist (diagonal False). Kept separate per type so that E27
    # (one weight per link type) only has to change `combine` and `choose_w`.
    links: dict[str, np.ndarray] = field(default_factory=dict)
    # E29 only (`--links rules`): the issue's rule links as positions in this shortlist, a DataFrame with columns
    # f, g, rule_id, confidence. None for E26.
    rule_rows: pd.DataFrame | None = None

    @property
    def key(self) -> tuple[str, int]:
        return (self.repo, self.issue_id)

    def pooled(self) -> np.ndarray:
        """Linked by any type (a neighbour linked by two types counts once)."""
        n = len(self.rt)
        out = np.zeros((n, n), bool)
        for t in LINK_TYPES:
            if t in self.links:
                out |= self.links[t]
        return out


def issues_from_frames(scores: pd.DataFrame, tfidf: pd.DataFrame) -> list[Issue]:
    """One Issue per (repo, issue_id) of the RT score table, with the TF-IDF score of the same candidates joined in."""
    cols = ["repo", "issue_id", "function_id"]
    df = scores.merge(tfidf[cols + ["score"]].rename(columns={"score": "tfidf"}), on=cols, how="left", validate="one_to_one")
    if df.tfidf.isna().any():
        missing = df[df.tfidf.isna()][["repo", "issue_id"]].drop_duplicates()
        raise SystemExit(f"STOPPED: {df.tfidf.isna().sum()} RT candidates have no TF-IDF score ({len(missing)} issues)")
    out = []
    for (repo, issue), g in df.groupby(["repo", "issue_id"], sort=True):
        out.append(Issue(repo=repo, issue_id=int(issue), split=g.split.iloc[0], tier=g.tier.iloc[0],
                         function_id=g.function_id.to_numpy(np.int64), rt=g.score.to_numpy(float),
                         tfidf=g.tfidf.to_numpy(float), label=g.label.to_numpy(bool), n_gold=int(g.n_gold.iloc[0]),
                         tiebreak=g.tiebreak.to_numpy(np.int64)))
    return out


# =====================================================================================================
# links, built with notebook 03's code (scripts/build_03_amie.py)
# =====================================================================================================

AMIE_NAMES = ("SPLITS", "TABLES", "lineage_roots", "ids", "load_repo", "SYMMETRIC", "COCHANGE_OFTEN",
              "pair_events", "group_pairs", "build_events", "TimeGraph")


def amie_code(export_dir) -> dict:
    """The functions notebook 03 uses to read an export and date its links, taken from scripts/build_03_amie.py.

    That file holds the notebook's cells as strings, so the named top-level definitions are lifted out of the cells
    and run here (nothing else in the cells runs: no AMIE, no Java, no writes). `export_dir(repo)` is the one global
    they need from us.
    """
    import scipy.sparse as sp
    import yaml

    import build_03_amie

    ns = {"np": np, "pd": pd, "sp": sp, "yaml": yaml, "export_dir": export_dir}
    found = set()
    for cell in build_03_amie.cells:
        if cell.cell_type != "code":
            continue
        for node in ast.parse("".join(cell.source)).body:
            name = node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else (
                node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
            if name in AMIE_NAMES:
                exec(compile(ast.Module([node], type_ignores=[]), "build_03_amie.py", "exec"), ns)
                found.add(name)
    missing = set(AMIE_NAMES) - found
    if missing:
        raise SystemExit(f"STOPPED: scripts/build_03_amie.py no longer defines {sorted(missing)}")
    return ns


def direct_container(R: dict, fn: pd.DataFrame, versions: np.ndarray) -> np.ndarray:
    """A key per function version for the container it sits in directly: the enclosing function for a nested
    function, else its class, else its file. Lineage ids, so versions of the same class or file get the same key."""
    parent = fn.parent_function_id.to_numpy(dtype="float64", na_value=-1).astype(np.int64)[versions]
    cls, fil = R["class_lin"][versions], R["file_lin"][versions]
    key = np.where(parent >= 0, R["flin"][np.maximum(parent, 0)] * 3,
                   np.where(cls >= 0, cls * 3 + 1, np.where(fil >= 0, fil * 3 + 2, -1)))
    return key


def issue_links(tg, R: dict, fn: pd.DataFrame, versions: np.ndarray, t) -> dict[str, np.ndarray]:
    """Links among one issue's shortlisted function versions, from facts dated at or before the issue time t."""
    lin = R["flin"][versions]
    out = {}
    for name in ("calls", "cochange"):
        a = tg.adj(name, t)[lin][:, lin].toarray() > 0
        out[name] = a | a.T                      # calls either way; co-change is stored both ways already
    key = direct_container(R, fn, versions)
    out["container"] = (key[:, None] == key[None, :]) & (key[:, None] >= 0)
    nontest = ~R["is_test"][versions]           # notebook 03 leaves test functions out of every link
    for name, a in out.items():
        a &= nontest[:, None] & nontest[None, :]
        np.fill_diagonal(a, False)
        # two versions of one lineage in a shortlist would otherwise link through the lineage
        a &= lin[:, None] != lin[None, :]
    return out


def attach_links(issues: list[Issue], dataset: str) -> None:
    """Fill `links` of every issue from the dataset's exports (zips checked against datasets/<name>.yaml)."""
    ds = runs.load_dataset(dataset, ROOT)
    drive = runs.drive_root()
    folders = {}
    for repo in sorted({i.repo for i in issues}):
        e = ds["exports"][repo]
        folders[repo] = runs.fetch_build(runs.export_zip(drive, repo, e["id"]), e.get("sha256"))
        fp = (folders[repo] / "fingerprint.txt").read_text().strip()
        if fp != e["fingerprint"]:
            raise SystemExit(f"STOPPED: export {e['id']} has fingerprint {fp[:12]}..., {dataset}.yaml says {e['fingerprint'][:12]}...")
    ns = amie_code(lambda repo: folders[repo])
    for repo in sorted(folders):
        R = ns["load_repo"](repo)
        R["events"] = ns["build_events"](R)
        tg = ns["TimeGraph"](R)
        fn = R["db"]["functions"]
        assert (fn.function_id.to_numpy() == np.arange(len(fn))).all(), f"{repo}: function ids are not row numbers"
        when = R["db"]["issues"].set_index("issue_id").time
        cands = R["db"]["candidates"]
        mine = sorted((i for i in issues if i.repo == repo), key=lambda i: when[i.issue_id])   # TimeGraph caches one time
        for it in mine:
            short = set(cands.function_id[cands.issue_id == it.issue_id].astype(int))
            if short != set(it.function_id.tolist()):
                raise SystemExit(f"STOPPED: {repo} issue {it.issue_id}: the scored candidates are not the export's shortlist")
            it.links = issue_links(tg, R, fn, it.function_id, when[it.issue_id])


# =====================================================================================================
# E29: links from the mined rules (the dataset's rule build), read as RT reads them (runs.apply_view)
# =====================================================================================================

def attach_rule_links(issues: list[Issue], dataset: str, min_conf: float) -> dict:
    """Fill `rule_rows` of every issue from the dataset's rule build (zip and manifest checked as the pipeline does),
    keeping rules with confidence >= min_conf. Returns the rule table (rule_id, template, std_confidence)."""
    import json

    ds = runs.load_dataset(dataset, ROOT)
    if not ds.get("rules"):
        raise SystemExit(f"STOPPED: dataset {dataset} has no rule build")
    folder = runs.fetch_build(runs.rule_zip(runs.drive_root(), ds["rules"]), ds.get("rules_sha256"))
    manifest = json.loads((folder / "manifest.json").read_text())
    runs.check_dataset(ds, manifest)
    view = {"tables": "rules", "rule_min_conf": min_conf}
    table = None
    for repo in sorted({i.repo for i in issues}):
        rules, links = runs.apply_view(pd.read_parquet(folder / repo / "rules.parquet"),
                                       pd.read_parquet(folder / repo / "rule_links.parquet"), view, manifest)
        table = rules[["rule_id", "template", "std_confidence"]] if table is None else table
        if not table.equals(rules[["rule_id", "template", "std_confidence"]]):
            raise SystemExit(f"STOPPED: {repo} has a different rule table from the other repositories")
        mine = [i for i in issues if i.repo == repo]
        links = links[links.issue_id.isin([i.issue_id for i in mine])]
        by_issue = dict(tuple(links.groupby(links.issue_id.astype(int))))
        for it in mine:
            L = by_issue.get(it.issue_id, links.iloc[:0])
            pos = pd.Series(np.arange(len(it.function_id)), index=it.function_id)
            f, g = pos.reindex(L.function_id.astype(np.int64)).values, pos.reindex(L.other_function_id.astype(np.int64)).values
            if np.isnan(f).any() or np.isnan(g).any():
                raise SystemExit(f"STOPPED: {repo} issue {it.issue_id}: a rule link joins a function that is not a scored candidate")
            it.rule_rows = pd.DataFrame({"f": f.astype(np.int64), "g": g.astype(np.int64),
                                         "rule_id": L.rule_id.astype(np.int64).values, "confidence": L.confidence.values})
    return table


def rule_matrix(issue: Issue, min_conf: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """c(f, g): the summed confidence of the rules (confidence >= min_conf) linking f to g, f the row. With `rng`, the
    control: g is permuted within each rule's rows of this issue first. Self-links are dropped."""
    n = len(issue.rt)
    r = issue.rule_rows[issue.rule_rows.confidence >= min_conf]
    f, g = r.f.to_numpy(), r.g.to_numpy().copy()
    if rng is not None:
        for rid in np.unique(r.rule_id.to_numpy()):          # sorted, so the draws do not depend on row order
            m = np.flatnonzero(r.rule_id.to_numpy() == rid)
            g[m] = g[m[rng.permutation(len(m))]]
    keep = f != g
    W = np.zeros((n, n))
    np.add.at(W, (f[keep], g[keep]), r.confidence.to_numpy()[keep])
    return W


def rule_arm_name(conf: float) -> str:
    return f"rules>={conf:g}"


def rule_arm_neighbours(issues: list[Issue], confs, shuffles: int, seed: int = REWIRE_SEED) -> dict[str, dict]:
    """{arm: {issue key: neighbour term}}: plain, the rule layer at each threshold, and `shuffles` permuted controls
    at the lowest threshold (shuffle k uses seed + k, per issue, independent of issue order)."""
    out = {"plain": {i.key: np.zeros(len(i.rt)) for i in issues}}
    for c in confs:
        out[rule_arm_name(c)] = {i.key: neighbour_mean(rule_matrix(i, c), i.rt) for i in issues}
    for k in range(shuffles):
        out[f"shuffled#{k}"] = {i.key: neighbour_mean(rule_matrix(i, min(confs), issue_rng(seed + k, i)), i.rt)
                                for i in issues}
    return out


# =====================================================================================================
# the layer: the two decisions the user may want to change are `combine` and `choose_w`
# =====================================================================================================

def neighbour_mean(adj: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mean of `values` over each candidate's linked candidates; 0 for a candidate with no link."""
    deg = adj.sum(1)
    total = adj.astype(float) @ values
    return np.divide(total, deg, out=np.zeros(len(values)), where=deg > 0)


def combine(rt: np.ndarray, neighbours: np.ndarray, w: float) -> np.ndarray:
    """DECISION 1: how RT's score and the neighbour mean are combined. Now: rt + w * neighbours (w = 0 is plain RT)."""
    return rt + w * neighbours


def choose_w(issues: list[Issue], neighbours: dict, grid=W_GRID, k: int = FIT_K) -> float:
    """DECISION 2: how w is chosen from the fitting issues. Now: the grid value with the highest mean per-issue
    Recall@k over `issues`; ties go to the smallest |w|, then to the positive one (scripts/score_fit.py)."""
    return fit.choose_weight(issues, neighbours, grid, combine, k)


# =====================================================================================================
# controls
# =====================================================================================================

def rewire(adj: np.ndarray, rng: np.random.Generator, swaps_per_link: int = 10) -> np.ndarray:
    """Rewire a symmetric link matrix at random, every candidate keeping its number of links (double-edge swaps:
    a-b, c-d become a-d, c-b when that makes no self-link and no repeated link)."""
    a = adj.copy()
    edges = np.argwhere(np.triu(a, 1))
    m = len(edges)
    if m < 2:
        return a
    for _ in range(swaps_per_link * m):
        x, y = rng.choice(m, 2, replace=False)
        (p, q), (r, s) = edges[x], edges[y]
        if rng.random() < 0.5:
            r, s = s, r
        if len({p, q, r, s}) < 4 or a[p, s] or a[r, q]:
            continue
        a[p, q] = a[q, p] = a[r, s] = a[s, r] = False
        a[p, s] = a[s, p] = a[r, q] = a[q, r] = True
        edges[x], edges[y] = (p, s), (r, q)
    return a


def issue_rng(seed: int, issue: Issue) -> np.random.Generator:
    """A random stream per issue that does not depend on the order issues are processed in."""
    return np.random.default_rng([seed, zlib.crc32(issue.repo.encode()), issue.issue_id])


def scaled_tfidf(issue: Issue) -> np.ndarray:
    """TF-IDF put on RT's scale for one issue: shifted and stretched to RT's mean and standard deviation over the
    same shortlist (if TF-IDF is constant there, every candidate gets RT's mean)."""
    sd = issue.tfidf.std()
    z = (issue.tfidf - issue.tfidf.mean()) / sd if sd > 0 else np.zeros(len(issue.tfidf))
    return issue.rt.mean() + issue.rt.std() * z


def arm_neighbours(issues: list[Issue], seed: int = REWIRE_SEED) -> dict[str, dict]:
    """For each arm, the neighbour term of every issue: {arm: {issue key: array}}."""
    out = {"plain": {}, "layer": {}, "rewired": {}, "swap": {}}
    for i in issues:
        adj = i.pooled()
        out["plain"][i.key] = np.zeros(len(i.rt))
        out["layer"][i.key] = neighbour_mean(adj, i.rt)
        out["rewired"][i.key] = neighbour_mean(rewire(adj, issue_rng(seed, i)), i.rt)
        out["swap"][i.key] = neighbour_mean(adj, scaled_tfidf(i))
    return out


# =====================================================================================================
# cross-fit and scoring
# =====================================================================================================

split_halves = fit.split_halves      # two halves A/B, balanced by repository (scripts/score_fit.py)


def cross_fit(issues: list[Issue], neighbours: dict) -> tuple[dict, dict]:
    """w fitted on half A scores half B and the reverse. Returns ({issue key: w used}, {"A": w fitted on A, "B": ...})."""
    return fit.cross_fit(issues, neighbours, lambda fit_issues, nb: choose_w(fit_issues, nb))


def per_candidate(issues: list[Issue], neighbours: dict, w_of: dict) -> pd.DataFrame:
    """The final scores as a per_candidate table (the pipeline's columns), so recall is the pipeline's own code."""
    parts = [pd.DataFrame({"repo": i.repo, "tier": i.tier, "split": i.split, "issue_id": i.issue_id,
                           "function_id": i.function_id, "score": combine(i.rt, neighbours[i.key], w_of[i.key]),
                           "label": i.label, "n_gold": i.n_gold, "tiebreak": i.tiebreak}) for i in issues]
    return pd.concat(parts, ignore_index=True)


def score_arms(issues: list[Issue], neighbours: dict, fit_on: list[Issue] | None = None) -> tuple[dict, dict]:
    """Per-issue recalls of every arm. With `fit_on`, w is fitted once on those issues and applied to `issues`
    (the --test path); without it, w is cross-fitted inside `issues`. Returns ({arm: per-issue table}, {arm: weights})."""
    recalls, weights = {}, {}
    for arm, nb in neighbours.items():
        if arm == "plain":
            w_of, weights[arm] = {i.key: 0.0 for i in issues}, {"all": 0.0}
        elif fit_on is not None:
            w = choose_w(fit_on, nb)
            w_of, weights[arm] = {i.key: w for i in issues}, {"all": w}
        else:
            w_of, weights[arm] = cross_fit(issues, nb)
        recalls[arm] = issue_recalls(per_candidate(issues, nb, w_of))
    return recalls, weights


# =====================================================================================================
# report
# =====================================================================================================

def report(recalls: dict, weights: dict, split: str) -> str:
    lines = []
    n = len(recalls["plain"])
    lines.append(f"\nRecall@1/5/10 on {split}, mean over {n} issues (micro):")
    tab = pd.DataFrame({arm: r[["R@1", "R@5", "R@10"]].mean() for arm, r in recalls.items()}).T
    lines.append(tab.round(4).to_string())

    lines.append("\nFitted w per arm:")
    for arm in ("layer", "rewired", "swap"):
        w = weights[arm]
        if "A" in w:
            flip = "  SIGN FLIP between halves" if w["A"] * w["B"] < 0 else ""
            lines.append(f"  {arm:8s} fitted on half A: {w['A']:+.2f}   fitted on half B: {w['B']:+.2f}{flip}")
        else:
            lines.append(f"  {arm:8s} fitted on all validation issues: {w['all']:+.2f}")
        edge = [v for v in w.values() if abs(v) >= max(abs(g) for g in W_GRID)]
        if edge:
            lines.append(f"  {'':8s} note: a weight is at the edge of the grid ({min(W_GRID)} to {max(W_GRID)})")

    lines.append("\nPaired per-issue difference in Recall@10 (rule_aware_rt.metrics.paired_comparison: "
                 "bootstrap over issues, 10,000 resamples, seed 0):")
    pairs = {}
    for a, b in (("layer", "plain"), ("layer", "rewired"), ("layer", "swap")):
        x, y = recalls[a], recalls[b]
        assert (x[["repo", "issue_id"]].values == y[["repo", "issue_id"]].values).all()
        pairs[(a, b)] = c = paired_comparison(x["R@10"].values, y["R@10"].values)
        lines.append(f"  {a} - {b:8s} {c['mean_diff']:+.4f}  95% interval [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  "
                     f"wins/ties/losses {c['wins']}/{c['ties']}/{c['losses']}  Wilcoxon p {c['wilcoxon_p']:.3f}  n {c['n']}")

    lines.append("\nRecall@10 per repository:")
    by = pd.DataFrame({arm: recalls[arm].groupby("repo")["R@10"].mean() for arm in ("plain", "layer")})
    by.insert(0, "issues", recalls["plain"].groupby("repo").size())
    by["layer - plain"] = by.layer - by.plain
    lines.append(by.round(4).to_string())

    gain, vs_rew, vs_swap = (pairs[p]["mean_diff"] for p in (("layer", "plain"), ("layer", "rewired"), ("layer", "swap")))
    flips = [arm for arm in ("layer",) if "A" in weights[arm] and weights[arm]["A"] * weights[arm]["B"] < 0]
    reasons = []
    if gain < ABOUT_ZERO:
        reasons.append(f"gain over plain is {gain:+.4f} (about 0 or below: under {ABOUT_ZERO})")
    if vs_rew < ABOUT_ZERO:
        reasons.append(f"rewired links do as well (layer - rewired {vs_rew:+.4f}, under {ABOUT_ZERO})")
    if vs_swap < ABOUT_ZERO:
        reasons.append(f"TF-IDF neighbours do as well (layer - swap {vs_swap:+.4f}, under {ABOUT_ZERO})")
    if flips:
        reasons.append("the layer's w changes sign between the two halves")
    lines.append("\nStop rule (plan E26): " + ("STOP: " + "; ".join(reasons) if reasons else
                                               "go on: gain is not about 0 and both controls do worse than the layer"))
    c = pairs[("layer", "plain")]
    met = c["mean_diff"] >= WIN_GAIN and c["ci_low"] > 0
    lines.append(f"Win rule (gain >= {WIN_GAIN} and paired 95% interval above 0): {'MET' if met else 'not met'} "
                 f"(gain {c['mean_diff']:+.4f}, interval [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]). "
                 f"With {n} issues, gains smaller than about 0.05 cannot be told apart from noise.")
    return "\n".join(lines)


def link_summary(issues: list[Issue]) -> str:
    rows = []
    for t in (*LINK_TYPES, "pooled"):
        deg = np.concatenate([(i.pooled() if t == "pooled" else i.links[t]).sum(1) for i in issues])
        rows.append(f"  {t:9s} mean links per candidate {deg.mean():6.2f}   candidates with none {np.mean(deg == 0):.1%}")
    return "Links inside the shortlists (" + f"{len(issues)} issues, {sum(len(i.rt) for i in issues)} candidates):\n" + "\n".join(rows)


def rule_link_summary(issues: list[Issue], table: pd.DataFrame, confs) -> str:
    rows = [f"Rule links inside the shortlists ({len(issues)} issues, {sum(len(i.rt) for i in issues)} candidates):"]
    for c in confs:
        deg = np.concatenate([(rule_matrix(i, c) > 0).sum(1) for i in issues])
        n = sum(int((i.rule_rows.confidence >= c).sum()) for i in issues)
        rows.append(f"  conf >= {c:<5g} {int((table.std_confidence >= c).sum()):2d} rules, {n} links (f, g, rule); "
                    f"linked candidates per candidate {deg.mean():6.2f}   candidates with none {np.mean(deg == 0):.1%}")
    return "\n".join(rows)


def report_rules(recalls: dict, weights: dict, confs, shuffles: int) -> str:
    """E29's report: the rule layer at each threshold against plain RT and against the shuffled controls."""
    lines = []
    n = len(recalls["plain"])
    shuf = [a for a in recalls if a.startswith("shuffled#")]
    main_arms = ["plain"] + [rule_arm_name(c) for c in confs]
    lines.append(f"\nRecall@1/5/10 on validation (w cross-fitted: each half scored with the w fitted on the other), "
                 f"mean over {n} issues (micro):")
    tab = pd.DataFrame({arm: recalls[arm][["R@1", "R@5", "R@10"]].mean() for arm in main_arms}).T
    if shuf:
        means = pd.DataFrame({a: recalls[a][["R@1", "R@5", "R@10"]].mean() for a in shuf}).T
        tab.loc[f"shuffled (mean of {len(shuf)})"] = means.mean()
        tab.loc[f"shuffled (min of {len(shuf)})"] = means.min()
        tab.loc[f"shuffled (max of {len(shuf)})"] = means.max()
    lines.append(tab.round(4).to_string())

    lines.append("\nFitted w per arm:")
    for arm in main_arms[1:]:
        w = weights[arm]
        flip = "  SIGN FLIP between halves" if w["A"] * w["B"] < 0 else ""
        lines.append(f"  {arm:12s} fitted on half A: {w['A']:+.2f}   fitted on half B: {w['B']:+.2f}{flip}")
    if shuf:
        ws = np.array([[weights[a]["A"], weights[a]["B"]] for a in shuf])
        lines.append(f"  shuffled     half A w from {ws[:, 0].min():+.2f} to {ws[:, 0].max():+.2f}, half B w from "
                     f"{ws[:, 1].min():+.2f} to {ws[:, 1].max():+.2f}; sign flips in {int((ws[:, 0] * ws[:, 1] < 0).sum())} of {len(shuf)}")

    lines.append("\nPaired per-issue difference in Recall@10 (rule_aware_rt.metrics.paired_comparison: "
                 "bootstrap over issues, 10,000 resamples, seed 0):")
    key = recalls["plain"][["repo", "issue_id"]].values
    for arm in recalls.values():
        assert (arm[["repo", "issue_id"]].values == key).all()
    r10 = {a: recalls[a]["R@10"].values for a in recalls}
    if shuf:
        r10["shuffled (per-issue mean)"] = np.mean([r10[a] for a in shuf], axis=0)
    pairs = [(a, "plain") for a in main_arms[1:]]
    if shuf:
        pairs.append((rule_arm_name(min(confs)), "shuffled (per-issue mean)"))
    res = {}
    for a, b in pairs:
        res[(a, b)] = c = paired_comparison(r10[a], r10[b])
        lines.append(f"  {a} - {b}: {c['mean_diff']:+.4f}  95% interval [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  "
                     f"wins/ties/losses {c['wins']}/{c['ties']}/{c['losses']}  Wilcoxon p {c['wilcoxon_p']:.3f}  n {c['n']}")
    if shuf:
        b = rule_arm_name(min(confs))
        d = np.array([r10[b].mean() - r10[a].mean() for a in shuf])
        lines.append(f"  {b} minus each shuffle: from {d.min():+.4f} to {d.max():+.4f}; the rule layer is above "
                     f"{int((d > 0).sum())} of {len(shuf)} shuffles")

    lines.append("\nRecall@10 per repository:")
    by = pd.DataFrame({arm: recalls[arm].groupby("repo")["R@10"].mean() for arm in main_arms})
    by.insert(0, "issues", recalls["plain"].groupby("repo").size())
    lines.append(by.round(4).to_string())

    for arm in main_arms[1:]:
        c = res[(arm, "plain")]
        met = c["mean_diff"] >= WIN_GAIN and c["ci_low"] > 0
        lines.append(f"Win rule for {arm} (gain >= {WIN_GAIN} and paired 95% interval above 0): {'MET' if met else 'not met'} "
                     f"(gain {c['mean_diff']:+.4f}, interval [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]).")
    lines.append(f"With {n} issues, gains smaller than about 0.05 cannot be told apart from noise.")
    return "\n".join(lines)


sha = fit.sha


def main_rules(args) -> None:
    """E29: the layer on rule links, validation only."""
    if args.test:
        raise SystemExit("STOPPED: --links rules is a validation gate only; it has no test read")
    confs = sorted({float(c) for c in args.min_conf.split(",")})
    scores = pd.read_parquet(args.scores)
    tfidf = pd.read_parquet(args.tfidf)
    scores = scores[(scores.tier == "familiar") & (scores.split == "val")]   # test rows dropped here
    print(f"RT scores {args.scores} (sha256 {sha(args.scores)}...)\nTF-IDF scores {args.tfidf} (sha256 {sha(args.tfidf)}...)")
    val = issues_from_frames(scores, tfidf)
    table = attach_rule_links(val, args.dataset, min(confs))
    print("Rules (confidence >= {:g}):\n".format(min(confs)) + table.to_string(index=False))
    print(rule_link_summary(val, table, confs))
    recalls, weights = score_arms(val, rule_arm_neighbours(val, confs, args.shuffles))
    print(report_rules(recalls, weights, confs, args.shuffles))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="E26 laptop gate: smoothing layer on saved RT scores (validation only by default).")
    p.add_argument("--scores", type=Path, required=True, help="RT run's per_candidate.parquet (val + test)")
    p.add_argument("--tfidf", type=Path, required=True, help="TF-IDF baseline run's per_candidate.parquet (same dataset)")
    p.add_argument("--dataset", default="dev6", help="datasets/<name>.yaml naming the exports the links come from")
    p.add_argument("--test", action="store_true",
                   help="ONE-TIME TEST READ: fit w on all validation issues, then score test once. Not for the gate.")
    p.add_argument("--links", choices=("graph", "rules"), default="graph",
                   help="graph: E26's raw graph links (default). rules: E29, the rule build's rule links (validation only)")
    p.add_argument("--min-conf", default="0.05,0.11", help="rules only: confidence thresholds, one layer arm each")
    p.add_argument("--shuffles", type=int, default=20, help="rules only: permuted-link controls at the lowest threshold")
    args = p.parse_args(argv)
    if args.links == "rules":
        return main_rules(args)

    scores = pd.read_parquet(args.scores)
    tfidf = pd.read_parquet(args.tfidf)
    keep = ["val", "test"] if args.test else ["val"]
    scores = scores[(scores.tier == "familiar") & scores.split.isin(keep)]   # test rows dropped here unless --test
    print(f"RT scores {args.scores} (sha256 {sha(args.scores)}...)\nTF-IDF scores {args.tfidf} (sha256 {sha(args.tfidf)}...)")
    issues = issues_from_frames(scores, tfidf)
    attach_links(issues, args.dataset)
    val = [i for i in issues if i.split == "val"]
    print(link_summary(val))

    if not args.test:
        recalls, weights = score_arms(val, arm_neighbours(val))
        print(report(recalls, weights, "validation (w cross-fitted: each half scored with the w fitted on the other)"))
        return

    test = [i for i in issues if i.split == "test"]
    print("ONE-TIME TEST READ: w fitted on all validation issues, applied to test.")
    nb = arm_neighbours(val + test)
    recalls, weights = score_arms(test, nb, fit_on=val)
    print(report(recalls, weights, "test"))


if __name__ == "__main__":
    main()
