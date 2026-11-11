"""The Colab notebooks carry a generated copy of rule_aware_rt; these tests fail when it goes stale."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sync_colab_package", ROOT / "scripts" / "sync_colab_package.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def cell_sources(notebook):
    nb = json.loads(notebook.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("notebook", sync.COLAB_NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_embeds_current_package(notebook):
    marked = [s for s in cell_sources(notebook) if s.startswith(sync.MARKER)]
    assert len(marked) == 1, f"{notebook.name}: expected one generated package cell, found {len(marked)}"
    assert marked[0] == sync.package_cell_source(), (
        f"{notebook.name} embeds an old copy of rule_aware_rt: run `python scripts/sync_colab_package.py`"
    )


def test_build_script_uses_generated_cell():
    # notebook 04 is generated; its build script must take the cell from the sync script, not a pasted copy
    text = (ROOT / "scripts" / "build_04_finetune.py").read_text()
    assert "package_cell_source()" in text
    assert sync.MARKER not in text


def test_check_mode_passes_when_in_sync():
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync_colab_package.py"), "--check"],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stdout + res.stderr


def test_generated_cell_recreates_package_and_imports(tmp_path):
    # run the cell the way Colab would: a fresh interpreter whose working directory is not the project
    script = sync.package_cell_source() + (
        "\nfrom rule_aware_rt import recall_at_ks_from_labels, rule_semantic_loss\n"
        "import torch\n"
        "print(recall_at_ks_from_labels([0.9, 0.1], [False, True], ks=(1, 2), n_gold=2))\n"
        "print(round(rule_semantic_loss(torch.zeros(2), torch.tensor([0]), torch.tensor([1])).item(), 6))\n"
    )
    res = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    assert res.stdout.split("\n")[-3:-1] == ["{'R@1': 0.0, 'R@2': 0.5}", "0.287682"]
    for src in sync.embedded_files():  # pipeline change: the embedded files only (not runs.py, evaluation.py)
        assert (tmp_path / sync.TARGET_DIR / "rule_aware_rt" / src.name).read_text() == src.read_text()
