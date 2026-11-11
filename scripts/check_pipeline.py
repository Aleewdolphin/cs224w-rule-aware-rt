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
import hashlib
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
    for folder in runs.DRIVE_FOLDERS:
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
    folders = sorted(p for p in (d / "runs").iterdir())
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

    before = listing(d / "runs")
    text = run_notebook("04_rt_finetune.ipynb", env, tag="_a5_again")
    need("2 runs, 2 done: nothing to do" in text, "the last execution should report 2 runs, 2 done")
    need(listing(d / "runs") == before, "an execution with nothing to do changed files on Drive")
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

def main() -> None:
    p = argparse.ArgumentParser(description="Check the experiment pipeline on a laptop (fake Drive, stub model).")
    p.add_argument("--only", action="append", default=[], help="run only these checks, e.g. --only A3 (repeatable)")
    p.add_argument("--list", action="store_true", help="list the checks and exit")
    args = p.parse_args()
    if args.list:
        for name, (title, _) in CHECKS.items():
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
    for name, (title, fn) in CHECKS.items():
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
