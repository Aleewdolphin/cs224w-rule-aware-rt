import numpy as np
import pandas as pd
import pytest
import torch

from rule_aware_rt.metrics import (
    batched_recall_at_k,
    random_recall_at_k,
    rank_by_score,
    recall_at_k,
    recall_at_k_from_labels,
    recall_at_ks,
    recall_at_ks_from_labels,
)


class TestRecallAtK:
    def test_proposal_definition(self):
        # |G ∩ TopK| / |G|
        ranked = [10, 11, 12, 13, 14]
        gold = [11, 14, 99]
        assert recall_at_k(ranked, gold, 1) == 0.0
        assert recall_at_k(ranked, gold, 2) == pytest.approx(1 / 3)
        assert recall_at_k(ranked, gold, 5) == pytest.approx(2 / 3)

    def test_k_larger_than_ranking(self):
        assert recall_at_k([1, 2], [2], 10) == 1.0

    def test_gold_order_and_duplicates_do_not_matter(self):
        assert recall_at_k([3, 1, 2], [2, 1, 1], 2) == pytest.approx(0.5)

    def test_numpy_inputs(self):
        ranked = np.array([5, 4, 3], dtype=np.int64)
        assert recall_at_k(ranked, np.array([4, 3]), 2) == pytest.approx(0.5)

    def test_empty_gold_raises(self):
        with pytest.raises(ValueError):
            recall_at_k([1, 2], [], 1)

    def test_nonpositive_k_raises(self):
        with pytest.raises(ValueError):
            recall_at_k([1, 2], [1], 0)

    def test_duplicate_ranked_ids_raise(self):
        with pytest.raises(ValueError):
            recall_at_k([1, 1, 2], [2], 2)

    def test_recall_at_ks(self):
        out = recall_at_ks([1, 2, 3, 4], [1, 4], ks=(1, 3, 4))
        assert out == {"R@1": 0.5, "R@3": 0.5, "R@4": 1.0}


class TestRankByScore:
    def test_descending_with_id_tiebreak(self):
        ids = np.array([7, 3, 5, 1])
        scores = np.array([0.5, 0.9, 0.5, 0.1])
        # 3 first, then the tie between 5 and 7 broken by smaller id
        assert rank_by_score(ids, scores).tolist() == [3, 5, 7, 1]

    def test_matches_notebook_lexsort(self):
        rng = np.random.default_rng(0)
        ids = rng.permutation(200)
        scores = rng.integers(0, 5, size=200).astype(float)  # many ties
        expected = ids[np.lexsort((ids, -scores))]
        assert rank_by_score(ids, scores).tolist() == expected.tolist()

    def test_custom_tiebreak(self):
        ids = np.array([1, 2, 3])
        scores = np.array([1.0, 1.0, 1.0])
        text_rank = np.array([3, 1, 2])
        assert rank_by_score(ids, scores, tiebreak=text_rank).tolist() == [2, 3, 1]

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            rank_by_score(np.arange(3), np.zeros(4))


class TestRecallFromLabels:
    def test_counts_gold_outside_shortlist(self):
        scores = np.array([0.9, 0.8, 0.1])
        labels = np.array([True, False, True])
        # 2 gold in the shortlist, 2 more the shortlist missed
        assert recall_at_k_from_labels(scores, labels, 1, n_gold=4) == pytest.approx(0.25)
        assert recall_at_k_from_labels(scores, labels, 3, n_gold=4) == pytest.approx(0.5)

    def test_default_n_gold_is_positives_in_list(self):
        assert recall_at_k_from_labels([0.1, 0.9], [True, True], 1) == pytest.approx(0.5)

    def test_tiebreak_matches_notebook_02(self):
        # notebook 02 sorts by prob descending then text_rank ascending
        prob = np.array([0.5, 0.5, 0.2])
        labels = np.array([False, True, False])
        text_rank = np.array([2, 1, 3])
        assert recall_at_k_from_labels(prob, labels, 1, tiebreak=text_rank) == 1.0
        assert recall_at_k_from_labels(prob, labels, 1, tiebreak=-text_rank) == 0.0

    def test_no_gold_in_shortlist(self):
        assert recall_at_k_from_labels([0.3, 0.2], [False, False], 2, n_gold=3) == 0.0

    def test_n_gold_smaller_than_positives_raises(self):
        with pytest.raises(ValueError):
            recall_at_k_from_labels([0.3, 0.2], [True, True], 1, n_gold=1)

    def test_zero_gold_raises(self):
        with pytest.raises(ValueError):
            recall_at_k_from_labels([0.3, 0.2], [False, False], 1)


class TestRecallAtKsFromLabels:
    def test_keys_and_values(self):
        out = recall_at_ks_from_labels([0.9, 0.1, 0.5], [False, True, True], ks=(1, 2, 3), n_gold=4)
        assert out == {"R@1": 0.0, "R@2": 0.25, "R@3": 0.5}

    def test_empty_shortlist_scores_zero(self):
        # an issue whose shortlist is empty still has gold, so its recall is 0, not an error
        assert recall_at_ks_from_labels([], [], n_gold=2) == {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0}

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_rt_notebooks_pandas_logic(self, seed):
        # notebooks 02 and 04 (recall_rows) before they switched to the package:
        # model rows sort by (prob desc, text_rank asc); TF-IDF rows sort by text_rank
        rng = np.random.default_rng(seed)
        n = 60
        g = pd.DataFrame({
            "prob": rng.integers(0, 6, size=n) / 5,  # coarse, so many ties
            "text_rank": rng.permutation(n) + 1,
            "changed": rng.random(n) < 0.15,
        })
        n_gold = int(g.changed.sum()) + 2
        model = g.sort_values(["prob", "text_rank"], ascending=[False, True])
        tfidf = g.sort_values("text_rank")
        for order, scores in ((model, g.prob.values), (tfidf, -g.text_rank.values)):
            expected = {f"R@{k}": order.changed.values[:k].sum() / n_gold for k in (1, 5, 10)}
            got = recall_at_ks_from_labels(scores, g.changed.values, n_gold=n_gold, tiebreak=g.text_rank.values)
            assert got == pytest.approx(expected)


class TestRandomRecall:
    def test_expected_value(self):
        assert random_recall_at_k(100, 10) == pytest.approx(0.1)
        assert random_recall_at_k(5, 10) == 1.0

    def test_matches_simulation(self):
        rng = np.random.default_rng(1)
        n, k, gold = 30, 5, [0, 1, 2]
        sims = [recall_at_k(rng.permutation(n), gold, k) for _ in range(20000)]
        assert np.mean(sims) == pytest.approx(random_recall_at_k(n, k), abs=0.01)


class TestBatchedRecall:
    def test_matches_numpy_version(self):
        g = torch.Generator().manual_seed(0)
        scores = torch.randn(8, 40, generator=g)
        labels = torch.rand(8, 40, generator=g) < 0.1
        labels[:, 0] = True  # every row has gold
        out = batched_recall_at_k(scores, labels, 5)
        for b in range(8):
            ref = recall_at_k_from_labels(scores[b].numpy(), labels[b].numpy(), 5)
            assert out[b].item() == pytest.approx(ref)

    def test_padding_mask_and_n_gold(self):
        scores = torch.tensor([[5.0, 4.0, 3.0, 9.0], [1.0, 2.0, 3.0, 4.0]])
        labels = torch.tensor([[False, True, False, True], [True, False, False, False]])
        mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
        # row 0: padded position 3 (score 9, label True) must be ignored
        out = batched_recall_at_k(scores, labels, 2, mask=mask, n_gold=torch.tensor([2, 1]))
        assert out.tolist() == pytest.approx([0.5, 0.0])

    def test_k_larger_than_width(self):
        scores = torch.zeros(1, 3)
        labels = torch.tensor([[True, False, True]])
        assert batched_recall_at_k(scores, labels, 10).item() == 1.0

    def test_row_without_gold_is_nan(self):
        out = batched_recall_at_k(torch.zeros(1, 3), torch.zeros(1, 3, dtype=torch.bool), 1)
        assert torch.isnan(out).all()


# ---------------------------------------------------------------------------------------------------
# Reporting helpers: the shortlist ceiling and paired comparisons between two methods
# ---------------------------------------------------------------------------------------------------

from rule_aware_rt.metrics import ceiling_recall_at_k, paired_comparison  # noqa: E402


class TestCeiling:
    def test_values(self):
        assert ceiling_recall_at_k(n_gold=4, n_in_shortlist=2, k=1) == 0.25
        assert ceiling_recall_at_k(n_gold=4, n_in_shortlist=2, k=10) == 0.5
        assert ceiling_recall_at_k(n_gold=3, n_in_shortlist=3, k=10) == 1.0

    def test_arrays(self):
        out = ceiling_recall_at_k(np.array([4, 20]), np.array([4, 15]), 10)
        assert out.tolist() == pytest.approx([1.0, 0.5])

    def test_invalid(self):
        with pytest.raises(ValueError):
            ceiling_recall_at_k(2, 3, 10)
        with pytest.raises(ValueError):
            ceiling_recall_at_k(0, 0, 10)


class TestPairedComparison:
    def test_identical_methods(self):
        a = np.array([0.0, 0.5, 1.0, 0.25])
        out = paired_comparison(a, a)
        assert out["mean_diff"] == 0 and out["ci_low"] == 0 and out["ci_high"] == 0
        assert (out["wins"], out["ties"], out["losses"]) == (0, 4, 0)
        assert np.isnan(out["wilcoxon_p"])

    def test_constant_shift(self):
        b = np.linspace(0, 0.8, 30)
        out = paired_comparison(b + 0.1, b)
        assert out["mean_diff"] == pytest.approx(0.1)
        assert out["ci_low"] == pytest.approx(0.1) and out["ci_high"] == pytest.approx(0.1)
        assert out["wins"] == 30 and out["wilcoxon_p"] < 1e-5

    def test_reproducible_and_brackets_the_mean(self):
        rng = np.random.default_rng(3)
        a, b = rng.random(111), rng.random(111)
        x, y = paired_comparison(a, b, seed=0), paired_comparison(a, b, seed=0)
        assert x == y
        assert x["ci_low"] <= x["mean_diff"] <= x["ci_high"]
        assert x["n"] == 111 and x["wins"] + x["ties"] + x["losses"] == 111

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            paired_comparison([0.1, 0.2], [0.1])


from rule_aware_rt.metrics import (  # noqa: E402
    clustered_paired_interval,
    minimum_detectable_effect,
    seed_issue_bootstrap,
)


class TestSeedIssueBootstrap:
    def test_one_seed_matches_paired_comparison(self):
        rng = np.random.default_rng(1)
        a, b = rng.random(104), rng.random(104)
        old, new = paired_comparison(a, b), seed_issue_bootstrap(a, b)
        assert new["ci_low"] == pytest.approx(old["ci_low"], abs=1e-12)
        assert new["ci_high"] == pytest.approx(old["ci_high"], abs=1e-12)
        assert new["mean_diff"] == pytest.approx(old["mean_diff"])

    def test_constant_difference_gives_zero_width(self):
        b = np.linspace(0, 0.8, 30)
        out = seed_issue_bootstrap(np.stack([b + 0.1] * 3), np.stack([b] * 3))
        assert out["ci_low"] == pytest.approx(0.1) and out["ci_high"] == pytest.approx(0.1)
        assert out["se"] == pytest.approx(0, abs=1e-12) and (out["k_a"], out["k_b"]) == (3, 3)

    def test_seed_noise_widens_the_interval(self):
        rng = np.random.default_rng(2)
        b = rng.random(104)
        a = np.stack([b + s for s in (-0.05, 0.0, 0.05)])  # seeds differ by a whole-model shift
        out = seed_issue_bootstrap(a, b)
        assert out["mean_diff"] == pytest.approx(0)
        assert out["ci_high"] - out["ci_low"] > 0.04  # issues alone would give width 0
        assert paired_comparison(a.mean(axis=0), b)["ci_high"] == pytest.approx(0)

    def test_shape_checks(self):
        with pytest.raises(ValueError):
            seed_issue_bootstrap(np.zeros((2, 5)), np.zeros(4))


class TestClusteredInterval:
    def test_known_answer(self):
        # d = 1, 1, 0, 0 in clusters x, x, y, y: mean 0.5, cluster sums +1 and -1, se^2 = 2/1 * 2 / 16
        out = clustered_paired_interval([1, 1, 0, 0], [0, 0, 0, 0], ["x", "x", "y", "y"])
        assert out["se"] == pytest.approx(0.5)
        assert out["se_unclustered"] == pytest.approx(np.sqrt(1 / 3 / 4))
        assert out["n_clusters"] == 2

    def test_clustering_widens_when_differences_are_constant_within_repo(self):
        d = np.repeat([0.2, -0.1, 0.05, 0.15, -0.05, 0.1], 17)
        out = clustered_paired_interval(d, np.zeros_like(d), np.repeat(list("abcdef"), 17))
        assert out["se"] > 3 * out["se_unclustered"]
        assert out["ci_low"] < out["mean_diff"] < out["ci_high"]

    def test_constant_difference_gives_zero_width(self):
        out = clustered_paired_interval(np.full(12, 0.3), np.zeros(12), np.repeat([1, 2, 3], 4))
        assert out["ci_low"] == pytest.approx(0.3) and out["ci_high"] == pytest.approx(0.3)


class TestMinimumDetectableEffect:
    def test_value(self):
        assert minimum_detectable_effect(1.0) == pytest.approx(2.8016, abs=1e-4)
        assert minimum_detectable_effect(0.02) == pytest.approx(0.056, abs=1e-3)


from rule_aware_rt.metrics import pooled_seed_variance, with_borrowed_seed_noise  # noqa: E402


class TestBorrowedSeedNoise:
    def test_pooled_variance_known_answer(self):
        # seed means 0.1, 0.2, 0.3 (var 0.01, 2 df) and 0.5, 0.5 (var 0, 1 df): pooled 0.02 / 3
        a = np.array([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])
        b = np.array([[0.5, 0.5], [0.5, 0.5]])
        assert pooled_seed_variance([a, b, np.zeros(2)]) == pytest.approx(0.02 / 3)

    def test_unchanged_when_both_sides_have_seeds(self):
        r = {"mean_diff": 0.1, "ci_low": 0.0, "ci_high": 0.2, "se": 0.05, "k_a": 3, "k_b": 3}
        out = with_borrowed_seed_noise(r, 0.01)
        assert (out["ci_low"], out["ci_high"], out["seed_noise"]) == (0.0, 0.2, "measured")

    def test_one_seed_sides_add_variance(self):
        r = {"mean_diff": 0.0, "ci_low": -1, "ci_high": 1, "se": 0.03, "k_a": 1, "k_b": 1}
        out = with_borrowed_seed_noise(r, 0.0004)  # 0.03^2 + 2 * 0.02^2 = 0.0017
        assert out["se"] == pytest.approx(np.sqrt(0.0017))
        assert out["ci_high"] == pytest.approx(1.959964 * np.sqrt(0.0017), rel=1e-5)
        assert with_borrowed_seed_noise({**r, "k_b": 3}, 0.0004)["se"] == pytest.approx(np.sqrt(0.0013))
