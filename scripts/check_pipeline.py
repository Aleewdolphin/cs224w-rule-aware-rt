"""Check the experiment pipeline end to end on a laptop: no GPU, a fake Drive folder, a stub model.

    python scripts/check_pipeline.py             # every check; exit code 0 only if all of them PASS
    python scripts/check_pipeline.py --only A3   # one check (repeatable, or comma-separated)

One line per check: PASS, FAIL or SKIP, with the detail under it. A check that needs local data or the AMIE jar
says SKIP on a machine without them, and names what is missing.

What the checks read from the environment (none of it is in git):
    CS224W_DRIVE       the Drive folder to test against. Use a scratch folder, never the team's real one.
    CS224W_WORK        where builds are made on this machine before they are published
    GREPO_DATA         raw GREPO downloads (one folder per repository)
    AMIE_JAR, JAVA     the AMIE 4.0.0 jar and a Java 11+ binary (default: tools/amie/, `java` on the PATH)
    PIPELINE_REF_ZIP   the four-repository zip of Nov 9 (grepo_relbench_2026-11-09_534b0ca.zip), the reference
                       the rebuilt tables are compared with
    PIPELINE_SCRATCH   a folder for throwaway worktrees and clones (default: a temporary folder)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rule_aware_rt import runs  # noqa: E402

FOUR = ["twine", "jupyter-ai", "dynaconf", "attrs"]
SIX = FOUR + ["flask", "poetry"]
CHECKS: dict[str, tuple[str, callable]] = {}


class Skip(Exception):
    """The check cannot run on this machine; the message says what is missing."""


def check(name: str, title: str):
    def register(fn):
        CHECKS[name] = (title, fn)
        return fn
    return register


def need(cond, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def env_path(name: str, what: str) -> Path:
    value = os.environ.get(name)
    if not value or not Path(value).expanduser().exists():
        raise Skip(f"${name} is not set or does not exist ({what})")
    return Path(value).expanduser()


def sh(*cmd, cwd: Path = ROOT, env: dict | None = None, ok: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    if ok and res.returncode != 0:
        raise AssertionError(f"`{' '.join(str(c) for c in cmd)}` failed (exit {res.returncode}):\n"
                             + "\n".join((res.stdout + res.stderr).strip().splitlines()[-30:]))
    return res


def py(*args, **kw) -> subprocess.CompletedProcess:
    return sh(sys.executable, *args, **kw)


def scratch() -> Path:
    base = Path(os.environ.get("PIPELINE_SCRATCH") or tempfile.gettempdir()) / "check_pipeline"
    base.mkdir(parents=True, exist_ok=True)
    return base


def amie() -> tuple[Path, str]:
    jar = Path(os.environ.get("AMIE_JAR") or ROOT / "tools" / "amie" / "amie4.0.0.jar")
    java = os.environ.get("JAVA") or shutil.which("java")
    if not jar.exists():
        raise Skip(f"AMIE jar not found at {jar.name} (set $AMIE_JAR; see CONTRIBUTING.md)")
    if not java or subprocess.run([java, "-version"], capture_output=True).returncode != 0:
        raise Skip("no working Java (set $JAVA; see CONTRIBUTING.md)")
    return jar, java


def reference() -> Path:
    """The Nov 9 four-repository zip, unpacked once: <folder>/relbench/grepo-<repo>/."""
    ref_zip = env_path("PIPELINE_REF_ZIP", "the Nov 9 four-repository zip, the reference for rebuilt tables")
    dest = scratch() / "reference"
    if not (dest / "relbench").exists():
        with zipfile.ZipFile(ref_zip) as z:
            z.extractall(dest)
    return dest / "relbench"


def drive() -> Path:
    try:
        return runs.drive_root()
    except runs.PipelineError as e:
        raise Skip(str(e).splitlines()[0]) from None


def same_table(a: Path, b: Path) -> bool:
    import pandas as pd
    return pd.read_parquet(a).equals(pd.read_parquet(b))


def built_by_current(notebook: str, commit: str) -> None:
    """A published build stands for the current code only if the notebook that made it has not changed since."""
    commit = commit.removesuffix("-dirty")
    res = sh("git", "diff", "--quiet", commit, "HEAD", "--", notebook, ok=False)
    need(res.returncode == 0, f"{notebook} changed since commit {commit}, which made the build this check reads. "
                              "Rebuild and publish with the current code, then update the dataset file.")


# =====================================================================================================
# A0: preflight
# =====================================================================================================

@check("A0", "preflight: packages, Java and AMIE, local data, the existing tests")
def a0() -> list[str]:
    out = []
    git = runs.git_info(ROOT)
    out.append(f"branch {git['branch']} @ {runs.commit_tag(git)}")
    import nbconvert
    import pandas
    import pyarrow
    import pytest
    import yaml
    out.append(f"python {sys.version.split()[0]}: yaml {yaml.__version__}, pytest {pytest.__version__}, "
               f"nbconvert {nbconvert.__version__}, pyarrow {pyarrow.__version__}, pandas {pandas.__version__}")
    jar, java = amie()
    usage = subprocess.run([java, "-jar", str(jar)], capture_output=True, text=True)
    need("AMIE" in usage.stdout + usage.stderr, "the AMIE jar did not print its usage text")
    version = subprocess.run([java, "-version"], capture_output=True, text=True).stderr.splitlines()[0]
    out.append(f"Java runs ({version}); the AMIE jar runs")
    raw = env_path("GREPO_DATA", "raw GREPO downloads")
    missing = [r for r in FOUR if not (raw / r / "graph" / f"{r}.timed.pt").exists()]
    need(not missing, f"raw data missing for {missing}")
    out.append(f"raw GREPO data for {', '.join(FOUR)}")
    ref = reference()
    need(sorted(p.name for p in ref.iterdir()) == sorted(f"grepo-{r}" for r in FOUR), "the reference zip does not hold the four repositories")
    out.append("reference zip of Nov 9 holds the exports of the four repositories")
    res = py("-m", "pytest", "-q", "-p", "no:cacheprovider", ok=False)
    need(res.returncode == 0, "pytest failed:\n" + "\n".join(res.stdout.strip().splitlines()[-15:]))
    out.append("pytest: " + res.stdout.strip().splitlines()[-1])
    return out


# =====================================================================================================
# A1: notebook 03 from a committed source; pipeline-mode rule tables equal the Nov 9 zip
# =====================================================================================================

@check("A1", "notebook 03 is generated from scripts/build_03_amie.py; its rule tables equal the Nov 9 zip")
def a1() -> list[str]:
    import pandas as pd
    out = []
    res = py("scripts/build_03_amie.py", "--check", ok=False)
    need(res.returncode == 0, res.stdout.strip())
    out.append("generated notebook 03 equals the committed one")
    ref = reference()
    ds = runs.load_dataset("dev4", ROOT)
    exports, rule_folder, manifest = runs.dataset_builds(ds, drive())
    built_by_current("notebooks/03_amie_rules.ipynb", manifest["code_commit"])
    need(manifest["pool"] == "pool-dev4" and list(manifest["mined_on"]) == FOUR, f"unexpected pool: {manifest['pool']}, {list(manifest['mined_on'])}")
    tau = manifest["chosen"]["min_std_confidence"]
    tmp = scratch() / "a1_dev4_rules"
    runs.assemble_dataset(ds, {"tables": "rules"}, tmp, drive())
    for repo in FOUR:
        for table in ("rules", "rule_links"):
            mine, theirs = tmp / "relbench" / f"grepo-{repo}" / "db" / f"{table}.parquet", ref / f"grepo-{repo}" / "db" / f"{table}.parquet"
            need(same_table(mine, theirs), f"{repo}: {table} differs from the Nov 9 zip")
        import yaml
        mine = yaml.safe_load((tmp / "relbench" / f"grepo-{repo}" / "manifest.yaml").read_text())
        theirs = yaml.safe_load((ref / f"grepo-{repo}" / "manifest.yaml").read_text())
        need(mine == theirs, f"{repo}: manifest.yaml differs from the Nov 9 zip")
        n = len(pd.read_parquet(tmp / "relbench" / f"grepo-{repo}" / "db" / "rule_links.parquet"))
        out.append(f"{repo}: rules and rule_links identical to the Nov 9 zip ({n:,} links at confidence >= {tau}); manifest.yaml too")
    shutil.rmtree(tmp)
    out.append(f"rule build {manifest['id']} (pipeline mode, made by commit {manifest['code_commit']})")
    return out


# =====================================================================================================
# A2: exports rebuilt by build_data.py; dev4 against the Nov 9 zip, dev6 against the six-repository numbers
# =====================================================================================================

@check("A2a", "exports of the four repositories rebuilt by build_data.py equal the Nov 9 zip (dataset dev4)")
def a2a() -> list[str]:
    out = []
    ref = reference()
    ds = runs.load_dataset("dev4", ROOT)
    need(list(ds["exports"]) == FOUR and ds["rules"].startswith("pool-dev4_"), "datasets/dev4.yaml should hold the four repositories and a pool-dev4 rule build")
    exports, _, _ = runs.dataset_builds(ds, drive())
    for repo in FOUR:
        prov = json.loads((exports[repo] / "provenance.json").read_text())
        built_by_current("notebooks/01_grepo_pipeline.ipynb", prov["steps"][0]["git_commit"])
        tables = [p.relative_to(ref / f"grepo-{repo}") for p in sorted((ref / f"grepo-{repo}").rglob("*.parquet"))
                  if p.name not in ("rules.parquet", "rule_links.parquet")]
        different = [str(t) for t in tables if not same_table(ref / f"grepo-{repo}" / t, exports[repo] / t)]
        need(not different, f"{repo}: tables differ from the Nov 9 zip: {different}")
        need((exports[repo] / "fingerprint.txt").read_text().strip() == runs.export_fingerprint(exports[repo]) == ds["exports"][repo]["fingerprint"],
             f"{repo}: fingerprint.txt, the recomputed fingerprint and the dataset file disagree")
        out.append(f"{repo}: {len(tables)} tables identical to the Nov 9 zip; export {ds['exports'][repo]['id']}, "
                   f"fingerprint {ds['exports'][repo]['fingerprint'][:12]}, sha256 ok")
    return out


# PR #9's numbers for the two new repositories: issues per split, TF-IDF Recall@10 on validation and test.
PR9 = {"flask": {"issues": (70, 9, 9), "tfidf_r10": (0.196, 0.341)},
       "poetry": {"issues": (322, 40, 41), "tfidf_r10": (0.293, 0.263)}}


def section2_checks(relbench: Path, variant: str, n_repos: int) -> list[str]:
    """Notebook 04's own checks on a zip (its section 2, the old way), on an unpacked copy."""
    repos = sorted(p.name.removeprefix("grepo-") for p in relbench.iterdir() if p.is_dir())
    for r in repos:
        has_rules = (relbench / f"grepo-{r}" / "db" / "rules.parquet").exists()
        need(has_rules == (variant == "rules"), f"{variant} zip {'has' if has_rules else 'lacks'} rule tables for {r}")
        for s in runs.SPLITS:
            need((relbench / f"grepo-{r}" / "tasks" / "candidate-changed" / f"{s}.parquet").exists(), f"{r}: no {s} task")
    need(len(repos) == n_repos, f"{variant} zip holds {len(repos)} repositories, expected {n_repos}")
    return repos


@check("A2b", "flask and poetry built (dataset dev6) match the six-repository numbers; --legacy-zip passes notebook 04's checks")
def a2b() -> list[str]:
    import pandas as pd
    out = []
    ds = runs.load_dataset("dev6", ROOT)
    need(sorted(ds["exports"]) == sorted(SIX) and ds["rules"].startswith("pool-dev6_"), "datasets/dev6.yaml should hold the six repositories and a pool-dev6 rule build")
    exports, _, manifest = runs.dataset_builds(ds, drive())
    need(sorted(manifest["mined_on"]) == sorted(SIX), "pool-dev6 should be mined on the six repositories")
    for repo, want in PR9.items():
        prov = json.loads((exports[repo] / "provenance.json").read_text())
        built_by_current("notebooks/01_grepo_pipeline.ipynb", prov["steps"][0]["git_commit"])
        base = pd.read_csv(exports[repo] / "results" / f"{repo}_baselines.csv")
        tfidf = base[base.method == "TF-IDF text match"].set_index("split")
        issues = tuple(int(tfidf.issues[s]) for s in runs.SPLITS)
        r10 = tuple(round(float(tfidf.loc[s, "R@10"]), 3) for s in ("val", "test"))
        need(issues == want["issues"], f"{repo}: issues per split {issues}, the six-repository build has {want['issues']}")
        need(r10 == want["tfidf_r10"], f"{repo}: TF-IDF Recall@10 (val, test) {r10}, the six-repository build has {want['tfidf_r10']}")
        committed = pd.read_csv(ROOT / "results" / f"{repo}_baselines.csv")
        need(base.round(9).equals(committed.round(9)), f"{repo}: the rebuilt baselines table differs from the committed results/{repo}_baselines.csv")
        out.append(f"{repo}: issues {'/'.join(map(str, issues))}, TF-IDF Recall@10 val {r10[0]} test {r10[1]}; "
                   f"baselines table equals results/{repo}_baselines.csv")
    work = scratch() / "a2b_work"
    shutil.rmtree(work, ignore_errors=True)
    res = py("scripts/build_data.py", "--legacy-zip", "--dataset", "dev6", env={"CS224W_WORK": str(work)})
    for variant in ("plain", "rules"):
        z = work / "legacy" / f"grepo_relbench_dev6_{variant}.zip"
        need(z.exists(), f"--legacy-zip did not write {z.name}:\n{res.stdout}")
        dest = work / f"unzipped_{variant}"
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
        repos = section2_checks(dest / "relbench", variant, 6)
        out.append(f"{z.name}: {len(repos)} repositories, {'with' if variant == 'rules' else 'without'} rule tables, "
                   f"passes notebook 04's section-2 checks and RelBench validation ({z.stat().st_size / 1e6:.0f} MB)")
    shutil.rmtree(work)
    return out


# =====================================================================================================
# A3: rule_aware_rt/runs.py refuses what it must refuse
# =====================================================================================================

def refused(fn, *words: str) -> str:
    """Call fn, which must be refused with a PipelineError that mentions every word; return the first line."""
    try:
        fn()
    except runs.PipelineError as e:
        text = str(e)
        need(all(w in text for w in words), f"refused, but the message does not mention {words}:\n{text}")
        return text.splitlines()[0]
    raise AssertionError("was not refused")


@check("A3", "runs.py refuses a mismatched export, an unseen repository in the pool and an overwrite on Drive")
def a3() -> list[str]:
    out = []
    ds = runs.load_dataset("dev4", ROOT)
    _, _, manifest = runs.dataset_builds(ds, drive())
    wrong = json.loads(json.dumps(ds))
    wrong["exports"]["twine"]["id"] = "twine_2026-01-01_0000000"
    out.append("mismatched export -> " + refused(lambda: runs.check_dataset(wrong, manifest), "twine_2026-01-01_0000000", "row number"))
    wrong = json.loads(json.dumps(ds))
    wrong["exports"]["attrs"]["tier"] = "unseen"
    out.append("unseen repository in the pool -> " + refused(lambda: runs.check_dataset(wrong, manifest), "unseen repository attrs", "never be mined"))
    target = runs.rule_zip(drive(), ds["rules"])
    before = runs.sha256_file(target)
    out.append("write to an existing Drive path -> " + refused(lambda: runs.drive_write(target, b"overwritten"), "refusing to overwrite"))
    need(runs.sha256_file(target) == before, "the file on Drive changed")
    need(not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")], "a temporary file was left on Drive")
    res = py("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_runs.py", ok=False)
    need(res.returncode == 0, "tests/test_runs.py failed:\n" + "\n".join(res.stdout.strip().splitlines()[-15:]))
    out.append("tests/test_runs.py: " + res.stdout.strip().splitlines()[-1])
    return out


# =====================================================================================================
# A5: notebook 04 in experiment mode, with the stub model
# =====================================================================================================

def notebook_text(path: Path) -> str:
    """Everything a saved notebook printed, as one text."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs", []) if "text" in o)


def run_notebook(name: str, env: dict, root: Path = ROOT, tag: str = "") -> str:
    """Execute notebooks/<name> of the checkout at `root` with nbconvert and return what it printed."""
    out = scratch() / "executed" / f"{Path(name).stem}{tag}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    sh(sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", root / "notebooks" / name, "--output", out,
       "--ExecutePreprocessor.timeout=-1", cwd=root / "notebooks", env=env)
    return notebook_text(out)


def throwaway_drive(name: str, builds_from: Path | None = None) -> Path:
    """An empty Drive folder for one check. With `builds_from`, its builds/ is a link to that Drive's builds
    (read-only use), so runs written during the check never land on the Drive being checked."""
    d = scratch() / name
    shutil.rmtree(d, ignore_errors=True)
    for folder in runs.drive_folders():
        (d / folder).mkdir(parents=True)
    if builds_from is not None:
        shutil.rmtree(d / "builds")
        (d / "builds").symlink_to(builds_from / "builds", target_is_directory=True)
    return d


def listing(folder: Path) -> dict[str, str]:
    """sha256 of every file under a folder (links followed), by relative path."""
    return {str(Path(dp, f).relative_to(folder)): runs.sha256_file(Path(dp, f))
            for dp, _, fs in os.walk(folder, followlinks=True) for f in fs if f != ".DS_Store"}


def base_branch() -> str:
    """The branch this work is stacked on: annie-6repo while that pull request is open, else main."""
    for ref in ("origin/annie-6repo", "origin/main", "main"):
        if sh("git", "rev-parse", "--verify", "--quiet", ref, ok=False).returncode == 0:
            return ref
    raise Skip("no origin/annie-6repo, origin/main or main to compare with")


@check("A5", "notebook 04, experiment mode: stub runs are written once, a run left running resumes, the old cells are intact")
def a5() -> list[str]:
    import textwrap
    out = []
    d = throwaway_drive("a5_drive", drive())
    env = {"CS224W_DRIVE": str(d), "CS224W_EXPERIMENT": "stub_smoke"}
    text = run_notebook("04_rt_finetune.ipynb", env, tag="_a5_first")
    folders = sorted(p for p in runs.runs_root(d).iterdir() if p.is_dir() and not p.name.startswith("_"))
    need(len(folders) == 2, f"expected two run folders, found {[p.name for p in folders]}")
    need("2 runs, 0 done" in text and text.count("status done") == 2, "the first execution should start at 0 done and save two runs")
    for f in folders:
        need(sorted(p.name for p in f.iterdir()) == ["log.txt", "per_candidate.parquet", "run.json"], f"{f.name}: unexpected files")
        record = json.loads((f / "run.json").read_text())
        need(record["status"] == "done" and record["stub"] and record["smoke"], f"{f.name}: run.json should say done, stub, smoke")
    out.append(f"first execution: 2 runs, 0 done -> wrote {folders[0].name} and {folders[1].name}")

    record = json.loads((folders[1] / "run.json").read_text())
    (folders[1] / "run.json").write_text(json.dumps({**record, "status": "running", "end": None}))   # as if the session died
    (folders[1] / "per_candidate.parquet").unlink()
    text = run_notebook("04_rt_finetune.ipynb", env, tag="_a5_resume")
    need(f"resuming {folders[1].name}" in text and "2 runs, 1 done" in text, "a run left `running` was not picked up again")
    record = json.loads((folders[1] / "run.json").read_text())
    need(record["status"] == "done" and record["resumed"] == 1 and (folders[1] / "per_candidate.parquet").exists(), "the resumed run did not finish")
    out.append(f"a run left `running` is picked up again: resuming {folders[1].name} -> done")

    before = listing(runs.runs_root(d))
    text = run_notebook("04_rt_finetune.ipynb", env, tag="_a5_again")
    need("2 runs, 2 done: nothing to do" in text, "the last execution should report 2 runs, 2 done")
    need(listing(runs.runs_root(d)) == before, "an execution with nothing to do changed files on Drive")
    out.append("executed again: `2 runs, 2 done: nothing to do`, no file changed")

    res = py("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_colab_sync.py", ok=False)
    need(res.returncode == 0, "tests/test_colab_sync.py failed:\n" + "\n".join(res.stdout.strip().splitlines()[-15:]))
    out.append("tests/test_colab_sync.py: " + res.stdout.strip().splitlines()[-1])

    base = sh("git", "merge-base", "HEAD", base_branch()).stdout.strip()
    old = json.loads(sh("git", "show", f"{base}:notebooks/04_rt_finetune.ipynb").stdout)
    new = json.loads((ROOT / "notebooks" / "04_rt_finetune.ipynb").read_text(encoding="utf-8"))
    src = lambda nb, kind: ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == kind]  # noqa: E731
    new_code = src(new, "code")
    out.append(f"old cells against the base branch ({base[:7]}): the whole difference is the line above each cell (and its indentation)")
    for cell in src(old, "code"):
        same = [n for n in new_code if n == cell]
        guarded = [n for n in new_code if n.startswith("if EXPERIMENT is None") and textwrap.dedent(n.split("\n", 1)[1]) == cell]
        need(len(same) + len(guarded) == 1, f"an old cell is missing or changed: {cell[:60]!r}")
        first = cell.splitlines()[0][:48]
        out.append(f"  + {guarded[0].splitlines()[0]:38s} | {first}" if guarded else f"    {'(unchanged)':38s} | {first}")
    need(all(m in src(new, "markdown") for m in src(old, "markdown")), "an old text cell changed")
    shutil.rmtree(d)
    return out


# =====================================================================================================
# A4: the baselines as runs
# =====================================================================================================

@check("A4", "baselines (TF-IDF, graph smoothing, rule propagation) are saved as runs for dev4 and dev6")
def a4() -> list[str]:
    from rule_aware_rt import evaluation
    out = []
    for name, n_issues in (("dev4", 111), ("dev6", 210)):
        ds = runs.load_dataset(name, ROOT)
        used, _ = evaluation.experiment_runs(f"baselines_{name}", drive(), ROOT)
        arms = {r["arm"]: r for r in used}
        need(sorted(arms) == ["graph_smoothing", "rule_propagation", "tfidf"], f"baselines_{name}: found arms {sorted(arms)}")
        for arm, run in arms.items():
            per = evaluation.load_per_candidate(run)
            need(list(per.columns) == runs.PER_CANDIDATE_COLUMNS, f"{run['run_id']}: unexpected columns {list(per.columns)}")
            need(run["status"] == "done" and not run["stub"] and run["fingerprint"] == ds["fingerprint"], f"{run['run_id']}: run.json is not a finished baseline of {name}")
            issues = per.groupby(["repo", "issue_id"]).ngroups
            need(issues == n_issues and set(per.split) == {"val", "test"}, f"{run['run_id']}: {issues} issues, expected {n_issues} validation + test issues")
            out.append(f"{run['run_id']}: loads, {len(per):,} candidates, {issues} issues")
    return out


# =====================================================================================================
# A6: the evaluator
# =====================================================================================================

@check("A6", "the evaluator reproduces the baseline numbers, writes the record identically twice, refuses stub runs")
def a6() -> list[str]:
    import pandas as pd
    from rule_aware_rt import evaluation
    out = []
    res = py("scripts/build_05_evaluate.py", "--check", ok=False)
    need(res.returncode == 0, res.stdout.strip())
    used, _ = evaluation.experiment_runs("baselines_dev4", drive(), ROOT)
    arms = {r["arm"]: r for r in used}
    issues = {arm: evaluation.per_issue(run) for arm, run in arms.items()}

    # 1. the milestone numbers: Recall@10 over the 111 validation + test issues
    for arm, want in (("tfidf", 0.465), ("graph_smoothing", 0.484), ("rule_propagation", 0.482)):
        got = round(float(issues[arm]["R@10"].mean()), 3)
        need(len(issues[arm]) == 111 and got == want, f"{arm}: Recall@10 {got} over {len(issues[arm])} issues, expected {want} over 111")
    out.append("from the baselines_dev4 runs: Recall@10 over 111 issues = TF-IDF 0.465, graph smoothing 0.484, rule propagation 0.482")

    # 2. every pooled and per-repository number of the committed results/rule_propagation.csv
    committed = pd.read_csv(ROOT / "results" / "rule_propagation.csv")
    method_arm = {m: ("tfidf" if m.startswith("TF-IDF text") else "graph_smoothing" if "smoothing" in m else "rule_propagation") for m in committed.method.unique()}
    compared = 0
    for _, row in committed.iterrows():
        mine = issues[method_arm[row["method"]]]
        mine = mine[(mine.split == row["split"]) & ((mine.repo == row["repos"]) | (row["repos"] == "pooled"))]
        need(len(mine) == row["issues"], f"{row['method']}, {row['split']}, {row['repos']}: {len(mine)} issues, results/ has {row['issues']}")
        for k in (1, 5, 10):
            need(abs(mine[f"R@{k}"].mean() - row[f"R@{k}"]) < 1e-9, f"{row['method']}, {row['split']}, {row['repos']}: Recall@{k} differs from results/rule_propagation.csv")
            compared += 1
    out.append(f"equal to results/rule_propagation.csv: all {compared} numbers (3 methods x val, test x pooled and per repository x Recall@1/5/10)")

    # 3. the guard: branch runs show validation only (this check reads test through the library, on purpose)
    report = evaluation.report("baselines_dev4", drive(), ROOT)
    if not all(r["on_main"] for r in used):
        need(report["banner"].startswith("DEV: val only") and all(set(t.split) == {"val"} for t in report["tables"].values()),
             "runs that are not on main must be shown with validation only")
        out.append(f"guard: `{report['banner']}`; the report shows no test rows")

    # 4. the record: written twice, identical bytes; the command line writes the same
    tmp = scratch() / "a6_results"
    shutil.rmtree(tmp, ignore_errors=True)
    first = evaluation.write_master(used, ROOT, tmp / "a")
    bytes_first = listing(first["folder"])
    second = evaluation.write_master(used, ROOT, tmp / "a")
    need(second["added"] == 0 and second["changed"] == 0 and listing(first["folder"]) == bytes_first, "writing the record a second time changed it")
    cli = py("scripts/evaluate.py", "--experiment", "baselines_dev4", "--write-master", "--results-dir", tmp / "b")
    need(f"results/master/: +{len(used)} files" in cli.stdout and listing(tmp / "b" / "master") == bytes_first, "scripts/evaluate.py wrote a different record")
    master = py("scripts/evaluate.py", "--master", "--results-dir", tmp / "b").stdout
    need(f"{len(used)} runs" in master.splitlines()[0], "--master did not list the record")
    out.append(f"record: {first['line']}; written again: 0 added, 0 changed, identical bytes; scripts/evaluate.py writes the same files")

    # 5. a stub run is refused, and notebook 05 says STUB
    d = throwaway_drive("a6_drive", drive())
    env = {"CS224W_DRIVE": str(d), "CS224W_EXPERIMENT": "stub_smoke"}
    run_notebook("04_rt_finetune.ipynb", env, tag="_a6")
    res = py("scripts/evaluate.py", "--experiment", "stub_smoke", "--write-master", "--results-dir", tmp / "stub", env=env, ok=False)
    need(res.returncode != 0 and "never recorded" in res.stderr and not (tmp / "stub").exists(), "--write-master did not refuse a stub run")
    out.append("stub run refused by --write-master: " + res.stderr.strip().splitlines()[-1].removeprefix("STOPPED: "))
    text = run_notebook("05_evaluate.ipynb", env, tag="_a6")
    need("STUB:" in text and "2 done" in text, "notebook 05 did not show the STUB banner")
    all_runs = py("scripts/evaluate.py", "--all", env=env).stdout
    need("stub_smoke__plain" in all_runs and "stub_smoke__rules" in all_runs, "--all did not list the stub runs")
    out.append("notebook 05 on the stub runs: STUB banner, 2 done; --all lists both runs")
    shutil.rmtree(d)
    shutil.rmtree(tmp)
    return out


# =====================================================================================================
# A7: check_setup
# =====================================================================================================

@check("A7", "check_setup.py prints commit, Drive folders, builds and datasets, and names what is missing")
def a7() -> list[str]:
    out = []
    drive()
    res = py("scripts/check_setup.py", ok=False)
    need(res.returncode == 0, "check_setup.py reports something missing on a complete setup:\n" + res.stdout)
    for word in ("repo: branch", "Drive: $CS224W_DRIVE", "builds/repos/", runs.runs_folder() + "/", "builds on Drive:", "dataset dev4:", "dataset dev6:", "ready"):
        need(word in res.stdout, f"check_setup.py does not print `{word}`")
    out += [line for line in res.stdout.splitlines() if line.startswith(("repo:", "builds on Drive", "  dataset", "runs on Drive"))]
    env = {k: v for k, v in os.environ.items() if k != "CS224W_DRIVE"}
    res = subprocess.run([sys.executable, "scripts/check_setup.py"], cwd=ROOT, env=env, capture_output=True, text=True)
    need(res.returncode == 1 and "$CS224W_DRIVE is not set" in res.stdout and "export CS224W_DRIVE=" in res.stdout,
         "with $CS224W_DRIVE unset it must stop and say how to set it")
    out.append("$CS224W_DRIVE unset -> exit 1, says it is not set and how to set it")
    empty = scratch() / "a7_empty_drive"
    shutil.rmtree(empty, ignore_errors=True)
    empty.mkdir()
    res = py("scripts/check_setup.py", env={"CS224W_DRIVE": str(empty)}, ok=False)
    need(res.returncode == 1 and "Drive folders: builds/repos, builds/rules, runs, cache" in res.stdout and "dataset dev4: 5 build(s) not on Drive" in res.stdout,
         "with an empty Drive folder it must name the missing folders and builds")
    out.append("empty Drive folder -> exit 1, names the missing folders and each dataset's missing builds")
    need(py("scripts/check_setup.py", "--help").returncode == 0, "--help failed")
    text = run_notebook("00_check_setup.ipynb", {}, tag="_a7")
    need("ready" in text and "builds on Drive" in text, "notebooks/00_check_setup.ipynb did not report a ready setup")
    out.append("notebooks/00_check_setup.ipynb runs and reports `ready`")
    empty.rmdir()
    return out


# =====================================================================================================
# A8: three branches at once (J7)
# =====================================================================================================

STUB_EXPERIMENT = """# written by scripts/check_pipeline.py for a throwaway branch
dataset: {dataset}
smoke: true
model: {{init: stub}}
grid:
  arm:
{arms}
  seed: [0]
baseline_arm: plain
"""
TWO_ARMS = "    plain: {view: {tables: plain}}\n    rules: {view: {tables: rules}}"
THREE_ARMS = ("    plain: {view: {tables: plain}}\n    rules: {view: {tables: rules, rule_min_conf: 0.1}}\n"
              "    rules_strict: {view: {tables: rules, rule_min_conf: 0.5}}")


def edit_file(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    need(text.count(old) == 1, f"{path.name}: expected exactly one {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def commit_all(tree: Path, message: str) -> str:
    sh("git", "add", "-A", cwd=tree)
    sh("git", "-c", "user.name=check_pipeline", "-c", "user.email=check_pipeline@example.invalid", "commit", "-q", "-m", message, cwd=tree)
    return sh("git", "rev-parse", "HEAD", cwd=tree).stdout.strip()


def branch_env(base: Path, name: str, shared_drive: Path) -> dict:
    jar, java = amie()
    env = {"CS224W_DRIVE": str(shared_drive), "CS224W_WORK": str(base / f"{name}_work"), "CS224W_CACHE": str(base / f"{name}_cache"),
           "AMIE_JAR": str(jar), "JAVA": java, "GREPO_DATA": str(env_path("GREPO_DATA", "raw GREPO downloads")),
           "GIT_COMMIT": "", "GIT_BRANCH": ""}
    return env


def stub_branch(tree: Path, name: str, env: dict, change: str) -> dict:
    """What one person does on one branch: change something, rebuild what the change touches, run a stub experiment."""
    exp = name.replace("-", "_")
    log = []
    def bd(*args):
        res = py(tree / "scripts" / "build_data.py", *args, cwd=tree, env=env)
        log.append(res.stdout)
        return res.stdout
    if change == "data":       # a notebook 01 setting: the shortlist's largest size, 150 -> 60
        # (150 -> 100 would change nothing here: twine's largest shortlist is 98, so the export, and rightly the
        # fingerprint, would be identical. 60 cuts 64 of twine's 86 shortlists.)
        edit_file(tree / "notebooks" / "01_grepo_pipeline.ipynb", "SHORTLIST_TOP, SHORTLIST_MAX = 50, 150", "SHORTLIST_TOP, SHORTLIST_MAX = 50, 60")
    if change == "amie":       # a notebook 03 setting: relation sameClass dropped
        edit_file(tree / "scripts" / "build_03_amie.py", '    ev["sameClass"] = group_pairs(flin[nt], R["class_lin"][nt], R)\n', "")
        py(tree / "scripts" / "build_03_amie.py", cwd=tree)
    if change in ("data", "amie"):
        with open(tree / "configs" / "pools.yaml", "a") as f:
            f.write(f"pool-{name}: [twine]\n")
        (tree / "experiments" / f"{exp}.yaml").write_text(STUB_EXPERIMENT.format(dataset=exp, arms=TWO_ARMS))
        commit_all(tree, f"{name}: the change, a pool and a stub experiment")
        if change == "data":
            need("twine: ok" in bd("--repo", "twine"), "t-data: the twine export was not built")
        out = bd("--rules", f"pool-{name}", "--dataset", exp, *([] if change == "data" else ["--exports-from", "dev4"]))
        need(f"wrote datasets/{exp}.yaml" in out, f"{name}: the dataset file was not written")
        commit_all(tree, f"{name}: dataset {exp}")
        need("nothing overwritten" in bd("--publish", "--dataset", exp), f"{name}: publish did not finish")
    else:                      # a model-side change: a third arm on the existing dataset dev4
        (tree / "experiments" / f"{exp}.yaml").write_text(STUB_EXPERIMENT.format(dataset="dev4", arms=THREE_ARMS))
        commit_all(tree, f"{name}: an experiment with a third arm")
    head = sh("git", "rev-parse", "HEAD", cwd=tree).stdout.strip()
    n_runs = 3 if change == "model" else 2
    nb_env = {**env, "CS224W_EXPERIMENT": exp}
    first = run_notebook("04_rt_finetune.ipynb", nb_env, root=tree, tag=f"_{name}_1")
    need(f"{n_runs} runs, 0 done" in first and first.count("status done") == n_runs, f"{name}: the stub runs were not written:\n{first[-600:]}")
    return {"name": name, "experiment": exp, "commit": head, "n_runs": n_runs, "env": nb_env, "tree": tree,
            "dataset": yaml_load(tree / "datasets" / f"{exp}.yaml") if change != "model" else None}


def yaml_load(path: Path):
    import yaml
    return yaml.safe_load(path.read_text())


@check("A8", "three branches at once share one Drive: nothing overwritten, runs kept apart, compared only when comparable")
def a8() -> list[str]:
    from concurrent.futures import ThreadPoolExecutor
    from rule_aware_rt import evaluation
    out = []
    need(not runs.git_info(ROOT)["dirty"], "uncommitted changes: the worktrees are made from the last commit, so commit first")
    base = scratch() / "j7"
    names = {"t-data": "data", "t-amie": "amie", "t-model": "model"}

    def cleanup():
        for name in names:
            sh("git", "worktree", "remove", "--force", base / name, ok=False)
            sh("git", "branch", "-D", name, ok=False)
        sh("git", "worktree", "prune", ok=False)
        shutil.rmtree(base, ignore_errors=True)

    cleanup()
    base.mkdir(parents=True)
    try:
        # one shared Drive that already holds dev4
        shared = throwaway_drive("j7/drive")
        ds = runs.load_dataset("dev4", ROOT)
        for repo, e in ds["exports"].items():
            runs.drive_write(runs.export_zip(shared, repo, e["id"]), src=runs.export_zip(drive(), repo, e["id"]))
        runs.drive_write(runs.rule_zip(shared, ds["rules"]), src=runs.rule_zip(drive(), ds["rules"]))
        before = listing(shared)
        for name in names:
            sh("git", "worktree", "add", "-q", "-b", name, base / name, "HEAD")
        with ThreadPoolExecutor(3) as pool:   # the three people work at the same time
            done = list(pool.map(lambda kv: stub_branch(base / kv[0], kv[0], branch_env(base, kv[0], shared), kv[1]), names.items()))
        by_name = {d["name"]: d for d in done}

        # 1. every file that was on Drive before is byte-identical after
        after = listing(shared)
        changed = [f for f, h in before.items() if after.get(f) != h]
        need(not changed, f"files that were on Drive before changed or vanished: {changed}")
        out.append(f"1. all {len(before)} files that were on Drive before are byte-identical after; {len(after) - len(before)} new files")

        # 2. each run names its own branch and commit; no two runs share an id
        all_runs = [r for r in runs.list_runs(shared) if not r["experiment"].startswith("baselines_")]
        ids = [r["run_id"] for r in all_runs]
        need(len(ids) == len(set(ids)) == 7, f"expected 7 different run ids, found {ids}")
        for d in done:
            mine = [r for r in all_runs if r["experiment"] == d["experiment"]]
            need(len(mine) == d["n_runs"] and all(r["branch"] == d["name"] and r["commit"] == d["commit"] for r in mine),
                 f"{d['name']}: its runs do not name its branch and commit")
            out.append(f"2. {d['name']}: {len(mine)} runs, run.json says branch {d['name']}, commit {d['commit'][:7]}")

        # 3. evaluate.py --all, from any of the three worktrees, lists the runs of all three
        for d in done:
            listed = py(d["tree"] / "scripts" / "evaluate.py", "--all", cwd=d["tree"], env=d["env"]).stdout
            need(all(i in listed for i in ids), f"evaluate.py --all in {d['name']} does not list every run")
        out.append(f"3. `evaluate.py --all` from each of the three worktrees lists all {len(ids)} runs")

        # 4. t-data has its own table and is not compared; t-amie and t-model are comparable (same fingerprint as dev4's twine)
        table = evaluation.all_runs_table(shared, ROOT).set_index("run_id")
        plain = {d["name"]: next(i for i in ids if i.startswith(d["experiment"] + "__plain__")) for d in done}
        need(table.table[plain["t-data"]] != table.table[plain["t-model"]], "t-data's runs should be in their own table")
        need(table.table[plain["t-amie"]] == table.table[plain["t-model"]], "t-amie and t-model should be in the same table")
        twine_dev4 = runs.dataset_fingerprint({"twine": ds["exports"]["twine"]["fingerprint"]})
        fp = {r["run_id"]: r["fingerprint"] for r in all_runs}
        need(fp[plain["t-model"]] == fp[plain["t-amie"]] == twine_dev4 != fp[plain["t-data"]], "fingerprints are not as expected")
        env = {"CS224W_DRIVE": str(shared)}
        res = py("scripts/evaluate.py", "--compare", plain["t-data"], plain["t-model"], env=env, ok=False)
        need(res.returncode != 0 and "not compared" in res.stderr and "different fingerprints" in res.stderr, "comparing t-data with t-model was not refused")
        res = py("scripts/evaluate.py", "--compare", plain["t-amie"], plain["t-model"], env=env, ok=False)
        need(res.returncode == 0 and "difference" in res.stdout, "t-amie and t-model could not be compared:\n" + res.stderr)
        new_rules = by_name["t-amie"]["dataset"]["rules"]
        need(by_name["t-amie"]["dataset"]["exports"]["twine"]["id"] == ds["exports"]["twine"]["id"] and new_rules != ds["rules"],
             "t-amie should reuse dev4's twine export with a new rule build")
        need(by_name["t-data"]["dataset"]["exports"]["twine"]["id"] != ds["exports"]["twine"]["id"], "t-data should have a new export")
        out.append(f"4. t-data: own table (fingerprint {fp[plain['t-data']][:8]}), comparison with t-model refused; "
                   f"t-amie and t-model: same table as dev4's twine (fingerprint {twine_dev4[:8]}), compared")
        out.append(f"   new on Drive: t-data export {by_name['t-data']['dataset']['exports']['twine']['id']} + rule build "
                   f"{by_name['t-data']['dataset']['rules']}; t-amie rule build {new_rules}")

        # 5. running any of the three a second time does nothing
        before_again = listing(shared)
        for d in done:
            text = run_notebook("04_rt_finetune.ipynb", d["env"], root=d["tree"], tag=f"_{d['name']}_2")
            need(f"{d['n_runs']} runs, {d['n_runs']} done: nothing to do" in text, f"{d['name']}: a second execution did something")
        need(listing(shared) == before_again, "a second execution changed files on Drive")
        out.append("5. a second execution on each branch: `N runs, N done: nothing to do`, Drive unchanged")
    finally:
        cleanup()
    left = [n for n in names if sh("git", "rev-parse", "--verify", "--quiet", n, ok=False).returncode == 0]
    need(not left, f"throwaway branches were not removed: {left}")
    out.append("worktrees and the three branches removed")
    return out


# =====================================================================================================
# A9: end to end from a fresh clone
# =====================================================================================================

@check("A9", "end to end from a fresh clone and an empty Drive: build, rules, publish, notebook 04 (stub), notebook 05, record")
def a9() -> list[str]:
    out = []
    git = runs.git_info(ROOT)
    need(not git["dirty"], "uncommitted changes: a clone holds only what is committed, so commit first")
    base = scratch() / "a9"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    clone = base / "clone"
    sh("git", "clone", "-q", ROOT, clone)
    need(sh("git", "rev-parse", "HEAD", cwd=clone).stdout.strip() == git["commit"], "the clone is not at the work branch's commit")
    out.append(f"fresh clone of {git['branch']} @ {git['commit7']}: no data, no AMIE jar, nothing uncommitted")
    d = throwaway_drive("a9/drive")
    shutil.rmtree(d)   # start with no Drive folders at all: publish creates them
    d.mkdir()
    env = branch_env(base, "a9", d)

    with open(clone / "configs" / "pools.yaml", "a") as f:
        f.write("pool-a9: [twine]\n")
    text = (clone / "experiments" / "stub_smoke.yaml").read_text()
    need(text.count("dataset: dev4") == 1, "experiments/stub_smoke.yaml should name dataset dev4 once")
    (clone / "experiments" / "a9_stub.yaml").write_text(text.replace("dataset: dev4", "dataset: a9"))
    commit_all(clone, "a9: a pool and the stub experiment on a twine-only dataset")

    def step(label, expect, *args):
        res = py(clone / "scripts" / args[0], *args[1:], cwd=clone, env=env)
        for line in expect:
            need(line in res.stdout, f"{label}: expected `{line}` in the output:\n{res.stdout[-800:]}")
        out.append(f"{label}: " + "; ".join(f"`{e}`" for e in expect))
        return res.stdout

    step("build twine", ["twine: ok"], "build_data.py", "--repo", "twine")
    step("rule build", ["mining on 1 repos (pool-a9), applying to 1", "wrote datasets/a9.yaml"], "build_data.py", "--rules", "pool-a9", "--dataset", "a9")
    commit_all(clone, "a9: dataset")
    step("publish", ["published dataset a9: 1 exports + 1 rule build; nothing overwritten", "saved baselines_a9__tfidf__s0__",
                     "saved baselines_a9__graph_smoothing__s0__", "saved baselines_a9__rule_propagation__s0__"],
         "build_data.py", "--publish", "--dataset", "a9")
    res = py(clone / "scripts" / "check_setup.py", cwd=clone, env=env, ok=False)   # exit 1 here: dev4 and dev6 are not on this Drive
    a9_line = next((line.strip() for line in res.stdout.splitlines() if line.strip().startswith("dataset a9:")), "")
    need(a9_line.endswith("all on Drive") and "dataset dev4: 5 build(s) not on Drive" in res.stdout,
         f"check_setup.py should find dataset a9 on Drive and name dev4's builds as missing:\n{res.stdout[-600:]}")
    out.append(f"check_setup: `{a9_line}`; names the builds of dev4 and dev6 as not on this Drive")
    text = run_notebook("04_rt_finetune.ipynb", {**env, "CS224W_EXPERIMENT": "a9_stub"}, root=clone, tag="_a9")
    need("2 runs, 0 done" in text and text.count("status done") == 2 and "2 runs, 2 done: nothing to do" in text, "notebook 04 did not finish both stub runs:\n" + text[-600:])
    out.append("notebook 04 on the stub experiment: `2 runs, 0 done`, two `saved ..., status done`, `2 runs, 2 done: nothing to do`")
    text = run_notebook("05_evaluate.ipynb", {**env, "CS224W_EXPERIMENT": "a9_stub"}, root=clone, tag="_a9")
    need("STUB:" in text and "2 done" in text, "notebook 05 did not report the stub runs")
    out.append("notebook 05: `STUB` banner, 2 done")
    results = base / "results"
    step("results record", ["DEV: val only", "results/master/: +3 files (3 rows), 0 changed"],
         "evaluate.py", "--experiment", "baselines_a9", "--write-master", "--results-dir", results)
    files = sorted(p.stem for p in (results / "master").glob("*.csv"))
    recorded = sorted(r["run_id"] for r in runs.list_runs(d, "baselines_a9"))
    need(files == recorded and len(files) == 3, f"the record should hold one file per baseline run: {files} vs {recorded}")
    res = py(clone / "scripts" / "evaluate.py", "--experiment", "a9_stub", "--write-master", "--results-dir", results, cwd=clone, env=env, ok=False)
    need(res.returncode != 0 and len(list((results / "master").glob("*.csv"))) == 3, "the stub runs must not be recorded")
    out.append(f"the temporary record has one file per run ({len(files)} files for {len(recorded)} baseline runs); the stub runs are refused")
    stray = sh("git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!notebooks/runs", cwd=clone).stdout.strip()
    need(not stray, f"the pipeline changed tracked files in the clone:\n{stray}")
    shutil.rmtree(base)
    return out


# =====================================================================================================
# A10: the docs
# =====================================================================================================

@check("A10", "every command in notes/pipeline.md exists; no local path, user name or email in a committed file")
def a10() -> list[str]:
    import getpass
    import re
    out = []
    doc = (ROOT / "notes" / "pipeline.md").read_text(encoding="utf-8")
    need("\r" not in doc, "notes/pipeline.md must have LF line endings")
    commands = sorted(set(re.findall(r"python (scripts/[\w./]+\.py)((?: +(?:--?[\w-]+|[\w<>./,\"=-]+))*)", doc)))
    need(len(commands) >= 8, "expected the how-to to quote its commands")
    helps = {}
    for script, args in commands:
        need((ROOT / script).exists(), f"notes/pipeline.md quotes `python {script}`, which does not exist")
        if script not in helps:
            res = py(script, "--help", ok=False)
            need(res.returncode == 0, f"`python {script} --help` failed")
            helps[script] = res.stdout
        for flag in re.findall(r"--[\w-]+", args):
            need(flag in helps[script], f"notes/pipeline.md uses `{script} {flag}`, which --help does not list")
    out.append(f"{len(commands)} commands quoted in notes/pipeline.md ({len(helps)} scripts): each script exists, --help runs, every flag is listed")
    for name in ("CONTRIBUTING.md", "README.md", "TODO.md"):
        need("notes/pipeline.md" in (ROOT / name).read_text(encoding="utf-8"), f"{name} does not point to notes/pipeline.md")
    crlf = {"README.md": True, "requirements.txt": True, "notes/annie_meeting_notes.md": True, "TODO.md": False,
            "CONTRIBUTING.md": None, "notes/pipeline.md": False, "notes/amie_rules.md": False}
    for name, want in crlf.items():
        raw = (ROOT / name).read_bytes()
        if want is not None:
            need((b"\r\n" in raw) == want and (want or b"\r" not in raw), f"{name}: line endings changed (expected {'CRLF' if want else 'LF'})")
    out.append("README.md, CONTRIBUTING.md and TODO.md point to notes/pipeline.md; line endings kept (CRLF: README.md, requirements.txt, annie_meeting_notes.md)")

    emails = set(sh("git", "log", "--format=%ae%n%ce").stdout.split()) | {sh("git", "config", "user.email", ok=False).stdout.strip()}
    emails = {e for e in emails if e and not e.endswith(("noreply@anthropic.com", "users.noreply.github.com", "example.invalid"))}
    words = {"home folder": str(Path.home()), "user name": getpass.getuser(), "checkout path": str(ROOT)}
    words.update({f"email of a committer ({i})": e for i, e in enumerate(sorted(emails))})
    hits = []
    files = sh("git", "ls-files").stdout.splitlines()
    for name in files:
        path = ROOT / name
        if not path.is_file():
            continue
        text = path.read_bytes().decode("utf-8", errors="ignore")
        hits += [f"{name}: {what}" for what, word in words.items() if word and word in text]
    need(not hits, "local paths, user names or emails in committed files:\n" + "\n".join(sorted(set(hits))[:30]))
    out.append(f"{len(files)} committed files: no home folder, user name, checkout path or committer email ({len(emails)} addresses checked)")
    # CONTRIBUTING.md: "Never commit files over ~10 MB to git. Exception: paper PDFs in reading/papers/"
    big = [f"{n} ({(ROOT / n).stat().st_size / 1e6:.0f} MB)" for n in files
           if (ROOT / n).is_file() and (ROOT / n).stat().st_size > 10e6 and not n.startswith("reading/papers/")]
    need(not big, f"files over 10 MB in git: {big}")
    out.append("no committed file is over 10 MB (paper PDFs in reading/papers/ are the exception CONTRIBUTING.md names)")
    return out


# =====================================================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="Check the experiment pipeline on a laptop (fake Drive, stub model).")
    p.add_argument("--only", action="append", default=[], help="run only these checks, e.g. --only A3 (repeatable)")
    p.add_argument("--list", action="store_true", help="list the checks and exit")
    args = p.parse_args()
    if args.list:
        for name, (title, _) in sorted(CHECKS.items(), key=lambda kv: (int("".join(c for c in kv[0] if c.isdigit())), kv[0])):
            print(f"{name:4s} {title}")
        return
    names = {n.upper(): n for n in CHECKS}
    asked = [n.strip().upper() for part in args.only for n in part.split(",") if n.strip()]
    match = {a: [names[a]] if a in names else [n for n in CHECKS if n.upper().startswith(a)] for a in asked}  # A2 = A2a, A2b
    only = [n for found in match.values() for n in found]
    unknown = [a for a, found in match.items() if not found]
    if unknown:
        sys.exit(f"unknown check(s) {unknown}; checks are {', '.join(CHECKS)}")
    results = {}
    in_order = sorted(CHECKS.items(), key=lambda kv: (int("".join(c for c in kv[0] if c.isdigit())), kv[0]))
    for name, (title, fn) in in_order:
        if only and name not in only:
            continue
        try:
            detail, status = fn() or [], "PASS"
        except Skip as e:
            detail, status = [str(e)], "SKIP"
        except AssertionError as e:
            detail, status = str(e).splitlines(), "FAIL"
        except Exception as e:  # noqa: BLE001  a crash in a check is a failed check
            detail, status = (f"{type(e).__name__}: {e}\n" + traceback.format_exc()).splitlines(), "FAIL"
        results[name] = status
        print(f"{name:4s} {status}  {title}", flush=True)
        for line in detail:
            print(f"       {line}")
    passed = sum(s == "PASS" for s in results.values())
    print(f"\n{passed} of {len(results)} checks PASS" + ("" if passed == len(results) else
          "; not passed: " + ", ".join(f"{n} ({s})" for n, s in results.items() if s != "PASS")))
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
