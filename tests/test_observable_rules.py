"""scripts/observable_rules.py (E07): rule bodies and standard confidence on made-up data, no exports needed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import observable_rules as O  # noqa: E402


def test_text_keys_finds_identifiers_dotted_runs_and_files():
    idents, dotted, files = O.text_keys("Calling `attr._make.fields(cls)` in _make.py is slow; see validators.py")
    assert {"fields", "attr", "_make", "cls"} <= idents
    assert {"attr._make", "_make.fields", "attr._make.fields"} <= dotted
    assert files == {"_make.py", "validators.py"}


def test_module_keys_and_names():
    assert O.module_keys("/src/attr/_make.py") == ("_make.py", ["src.attr._make", "attr._make"])
    assert O.module_keys("/README.rst") == ("README.rst", [])
    assert O.short_name(".Attribute.from_counting_attr") == "from_counting_attr"
    assert O.usable_name("fields") and not O.usable_name("__init__") and not O.usable_name("get")


def test_std_confidence_is_support_over_body_size():
    body = np.array([1, 1, 1, 0, 0, 1], bool)
    head = np.array([1, 0, 0, 1, 0, 1], bool)
    assert O.std_confidence(body, head) == (2, 4, 0.5)
    assert O.std_confidence(np.zeros(3, bool), np.ones(3, bool)) == (0, 0, 0.0)


def test_similar_past_issues_are_strictly_earlier_and_positive():
    sim = np.array([[0.9, 0.0, 0.5, 0.7],
                    [0.9, 0.2, 0.3, 0.95]])
    times_p = np.array([1, 2, 3, 5], "datetime64[D]")
    times_q = np.array([3, 5], "datetime64[D]")
    top = O.top_similar_past(sim, times_q, times_p, k=2)
    assert list(top[0]) == [0]        # past = times 1 and 2; the second has cosine 0, so it never counts
    assert list(top[1]) == [0, 2]     # the issue at time 5 (cosine 0.95) is not strictly earlier than 5
    sim_tie = np.array([[0.4, 0.4, 0.4]])
    assert list(O.top_similar_past(sim_tie, np.array([9], "datetime64[D]"), np.array([1, 2, 3], "datetime64[D]"), 2)[0]) == [0, 1]


def test_bonus_sums_confidence_times_body_weight():
    df = pd.DataFrame({"a": [1.0, 0.0, 1.0], "b": [0.5, 0.0, 0.0]})
    assert np.allclose(O.bonus(df, {"a": 0.2, "b": 0.1}), [0.25, 0.0, 0.2])
    assert np.allclose(O.bonus(df, {}), 0.0)
