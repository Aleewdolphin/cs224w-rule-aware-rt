"""The generated notebooks match their sources, and every code cell of the pipeline notebooks is valid Python."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["00_check_setup", "01_grepo_pipeline", "03_amie_rules", "04_rt_finetune", "05_evaluate"]


def sources(path: Path) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]]


@pytest.mark.parametrize("script", ["build_03_amie.py", "build_05_evaluate.py"])
def test_generated_notebook_is_current(script):
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stdout + res.stderr


def test_notebook_04_is_current(tmp_path):
    # build_04_finetune.py writes next to itself, so run a copy of it and compare with the committed notebook
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    shutil.copytree(ROOT / "rule_aware_rt", tmp_path / "rule_aware_rt", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "notebooks").mkdir()
    res = subprocess.run([sys.executable, str(tmp_path / "scripts" / "build_04_finetune.py")], capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    assert sources(tmp_path / "notebooks" / "04_rt_finetune.ipynb") == sources(ROOT / "notebooks" / "04_rt_finetune.ipynb"), (
        "notebooks/04_rt_finetune.ipynb is out of date: run `python scripts/build_04_finetune.py`")


def test_notebook_00_is_current():
    spec_path = ROOT / "scripts" / "check_setup.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_setup", spec_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert sources(ROOT / "notebooks" / "00_check_setup.ipynb") == module.NOTEBOOK_CELLS, (
        "notebooks/00_check_setup.ipynb is out of date: run `python scripts/check_setup.py --write-notebook`")


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_every_code_cell_is_valid_python(name):
    transformer = pytest.importorskip("IPython.core.inputtransformer2").TransformerManager()
    for i, (kind, source) in enumerate(sources(ROOT / "notebooks" / f"{name}.ipynb")):
        if kind == "code":
            compile(transformer.transform_cell(source), f"{name}.ipynb cell {i}", "exec")   # raises SyntaxError


def test_old_cells_of_notebook_04_run_only_the_old_way():
    # every cell that reads the old zips or trains the old way sits under the EXPERIMENT guard
    code = [s for kind, s in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb") if kind == "code"]
    for marker in ('ZIP_NAME = {', 'RUN_ID = f"rt-j-{VARIANT}', 'tag = ("" if DATASET == "4repo"'):
        cells = [s for s in code if marker in s]
        assert len(cells) == 1 and cells[0].startswith("if EXPERIMENT is None:\n"), marker
    first = next(s for s in code if s.startswith("EXPERIMENT = "))
    assert first.splitlines()[0].startswith("EXPERIMENT = None"), "the default must stay the old way"


def test_notebook_04_experiment_loop_publishes_checkpoints_on_drive_in_every_run(tmp_path, monkeypatch):
    """Google Drive in Colab refuses hard links, which rt.train uses to publish a checkpoint. The training text swaps
    os.link for a copy; the experiment loop runs that text once per run, so it must put os.link back after each run
    (a second swap on top of the first calls itself forever)."""
    import ast
    import os
    import textwrap

    cell = next(src for kind, src in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb")
                if kind == "code" and src.startswith("if EXPERIMENT is not None:") and "train(" in src)

    # where the pieces sit in the loop: the swap is inside the per-run try, before train(); the try's finally undoes it
    loop = next(n for n in ast.walk(ast.parse(cell)) if isinstance(n, ast.While))
    at = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Try))
    keep, attempt = loop.body[at - 1], loop.body[at]
    assert ast.unparse(keep) == "REAL_LINK = os.link"
    assert [ast.unparse(n) for n in attempt.finalbody] == ["os.link = REAL_LINK"]
    inside = [n.lineno for n in ast.walk(attempt) if isinstance(n, ast.Assign) and ast.unparse(n) == "os.link = _link_or_copy"]
    train_calls = [n.lineno for n in ast.walk(attempt) if isinstance(n, ast.Call) and ast.unparse(n.func) == "train"]
    assert len(inside) == 1 and len(train_calls) == 1 and inside[0] < train_calls[0]

    # the swap's own lines, run twice as the loop does, on a file system that refuses hard links
    lines = cell.splitlines()
    first = next(i for i, line in enumerate(lines) if line.strip() == "import os, shutil")
    last = next(i for i, line in enumerate(lines) if line.strip() == "os.link = _link_or_copy")
    swap = textwrap.dedent("\n".join(lines[first:last + 1]))

    def drive_link(src, dst, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", drive_link)
    (tmp_path / "latest.tmp").write_text("weights")
    scope = {"os": os}
    for run in (1, 2):
        exec(ast.unparse(keep), scope)
        try:
            exec(swap, scope)
            os.link(tmp_path / "latest.tmp", tmp_path / f"latest_{run}.safetensors")   # what rt.train does
        finally:
            exec("\n".join(ast.unparse(n) for n in attempt.finalbody), scope)
        assert (tmp_path / f"latest_{run}.safetensors").read_text() == "weights"
        assert os.link is drive_link


def test_notebook_04_experiment_loop_keeps_training_files_off_drive_unless_asked():
    """A run's training files are about 2 GB and a full Drive fails without an error. By default RT's trainer writes
    to this machine's disk; `resume_on_drive: true` puts it in the run folder. Either way the files go only after
    the run is saved as done, and a kept checkpoint is copied before the run folder is frozen."""
    cell = next(src for kind, src in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb")
                if kind == "code" and src.startswith("if EXPERIMENT is not None:") and "train(" in src)
    assert 'runs.run_dir(DRIVE, RUN_ID) if RESUME_ON_DRIVE else SCRATCH / "rt_ckpts" / RUN_ID' in cell
    space, train = cell.index("runs.drive_space_line(DRIVE)"), cell.index("train(")
    keep, save = cell.index("runs.keep_checkpoint(DRIVE, RUN_ID, best_path)"), cell.index("runs.save_run(DRIVE")
    clear = cell.index('runs.clear_checkpoints(DRIVE, RUN_ID, OUT_ROOT, keep=EXP["keep_checkpoint"])')
    assert space < train < keep < save < clear


def test_notebook_04_trains_on_whole_issues_only_for_arms_with_a_train_block():
    """E01-E03: `train: {loop: issue}` swaps only the training step. Without the block the run calls rt.train with the
    same text as before; with it, issue_training trains on train + val issues only, selects by validation AUROC, and
    leaves best_clf.safetensors where the shared scoring code reads it."""
    import ast

    cell = next(src for kind, src in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb")
                if kind == "code" and src.startswith("if EXPERIMENT is not None:") and "train(" in src)
    branch = next(n for n in ast.walk(ast.parse(cell))
                  if isinstance(n, ast.If) and ast.unparse(n.test) == "RUN.get('train') is None")
    rt_path, issue_path = ast.unparse(ast.Module(branch.body, [])), ast.unparse(ast.Module(branch.orelse, []))
    assert "train(" in rt_path and "train_on_issues" not in rt_path
    assert "it.train_on_issues(" in issue_path and "train(embedder" not in issue_path
    assert "select_metric='val_auroc'" in issue_path and "runs.loss_config(TRAIN_OPT)" in issue_path
    assert "ISSUES = {'train': [], 'val': []}" in issue_path and "'test'" not in issue_path
    assert "RUN_DIR / 'best_clf.safetensors'" in issue_path
    # the scoring after the branch is shared: it loads best_clf.safetensors from RUN_DIR in both paths
    assert cell.index('best_path = RUN_DIR / "best_clf.safetensors"') > cell.index("it.train_on_issues(")
    assert "**ISSUE_EXTRA)" in cell and "ISSUE_EXTRA = 0.0, None, None, {}" in cell   # RT path: nothing extra in run.json
