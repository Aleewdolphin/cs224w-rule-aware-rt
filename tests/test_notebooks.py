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
