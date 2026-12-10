import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rule_aware_rt.losses import rule_semantic_loss


def brute_force_log_sat(p, src, dst, conf):
    """Definition 1 of Xu et al. (2018), extended to soft rules, by enumerating every world.

    Each rule r is "a changed => b changed", active with probability c_r. A world x is weighted by
    prod_i p_i^x_i (1 - p_i)^(1 - x_i), times prod_r (1 - c_r) for each rule it violates.
    Returns log P(every active rule is satisfied).
    """
    n = len(p)
    total = 0.0
    for x in itertools.product([0, 1], repeat=n):
        w = 1.0
        for i in range(n):
            w *= p[i] if x[i] else 1 - p[i]
        for a, b, c in zip(src, dst, conf, strict=True):
            if x[a] == 1 and x[b] == 0:
                w *= 1 - c
        total += w
    return math.log(total)


def t(xs, dtype=torch.float64):
    return torch.tensor(xs, dtype=dtype)


def idx(xs):
    return torch.tensor(xs, dtype=torch.long)


class TestEdgeCases:
    def test_no_links_is_zero_and_differentiable(self):
        logits = torch.randn(5, requires_grad=True)
        loss = rule_semantic_loss(logits, idx([]), idx([]))
        assert loss.item() == 0.0
        loss.backward()
        assert torch.equal(logits.grad, torch.zeros(5))

    def test_self_loops_are_ignored(self):
        logits = torch.randn(4)
        loss = rule_semantic_loss(logits, idx([1, 2]), idx([1, 2]))
        assert loss.item() == 0.0

    def test_zero_confidence_is_zero(self):
        logits = t([3.0, -3.0])
        for mode in ("exact", "factorized", "linear"):
            assert rule_semantic_loss(logits, idx([0]), idx([1]), t([0.0]), mode=mode).item() == pytest.approx(0.0)

    @pytest.mark.parametrize("bad", [
        dict(src=idx([0]), dst=idx([5])),                           # out of range
        dict(src=idx([-1]), dst=idx([0])),                          # negative
        dict(src=idx([0, 1]), dst=idx([1])),                        # length mismatch
        dict(src=idx([0]), dst=idx([1]), confidence=t([1.5])),      # confidence > 1
        dict(src=idx([0]), dst=idx([1]), confidence=t([0.5, 0.5])), # confidence length
        dict(src=idx([0]), dst=idx([1]), mode="fuzzy"),
        dict(src=idx([0]), dst=idx([1]), reduction="max"),
    ])
    def test_invalid_inputs_raise(self, bad):
        with pytest.raises(ValueError):
            rule_semantic_loss(torch.zeros(3), **bad)

    def test_logits_must_be_1d(self):
        with pytest.raises(ValueError):
            rule_semantic_loss(torch.zeros(2, 3), idx([0]), idx([1]))


class TestSingleRule:
    @pytest.mark.parametrize("mode", ["exact", "factorized"])
    def test_closed_form(self, mode):
        pa, pb, c = 0.8, 0.3, 0.7
        logits = torch.logit(t([pa, pb]))
        loss = rule_semantic_loss(logits, idx([0]), idx([1]), t([c]), mode=mode)
        assert loss.item() == pytest.approx(-math.log(1 - c * pa * (1 - pb)))

    def test_linear_mode_is_proposal_eq5(self):
        pa, pb, c = 0.8, 0.3, 0.7
        logits = torch.logit(t([pa, pb]))
        loss = rule_semantic_loss(logits, idx([0]), idx([1]), t([c]), mode="linear")
        assert loss.item() == pytest.approx(c * pa * (1 - pb))

    def test_semantic_loss_upper_bounds_linear(self):
        # -log(1 - x) >= x: the semantic loss penalises confident violations harder
        g = torch.Generator().manual_seed(3)
        logits = torch.randn(10, generator=g, dtype=torch.float64) * 3
        src, dst = idx([0, 2, 4, 6, 8]), idx([1, 3, 5, 7, 9])
        conf = torch.rand(5, generator=g, dtype=torch.float64)
        sl = rule_semantic_loss(logits, src, dst, conf, mode="factorized", reduction="sum")
        lin = rule_semantic_loss(logits, src, dst, conf, mode="linear", reduction="sum")
        assert sl.item() >= lin.item()

    def test_satisfied_deterministic_world_has_no_loss(self):
        # Proposition 3 (satisfaction): x |= alpha  =>  L(alpha, x) = 0
        for pa, pb in ((1, 1), (0, 1), (0, 0)):
            logits = t([40.0 if pa else -40.0, 40.0 if pb else -40.0])
            assert rule_semantic_loss(logits, idx([0]), idx([1])).item() == pytest.approx(0.0, abs=1e-12)

    def test_hard_violation_is_large_but_finite_soft_violation_is_bounded(self):
        logits = t([40.0, -40.0])  # a surely changed, b surely not: violates a => b
        hard = rule_semantic_loss(logits, idx([0]), idx([1]), t([1.0]))
        soft = rule_semantic_loss(logits, idx([0]), idx([1]), t([0.6]))
        assert hard.item() > 30
        assert math.isfinite(hard.item())
        assert soft.item() == pytest.approx(-math.log(1 - 0.6), rel=1e-9)

    def test_gradient_pushes_toward_satisfaction(self):
        logits = t([0.5, -0.5]).requires_grad_()
        rule_semantic_loss(logits, idx([0]), idx([1]), t([0.9])).backward()
        assert logits.grad[0] > 0  # lowering p_a reduces the loss
        assert logits.grad[1] < 0  # raising p_b reduces the loss

    def test_label_literal_correspondence(self):
        # Axiom 3: with the antecedent certain, the loss is the cross-entropy of the consequent
        pb = 0.27
        logits = t([60.0, math.log(pb / (1 - pb))])
        loss = rule_semantic_loss(logits, idx([0]), idx([1]))
        assert loss.item() == pytest.approx(-math.log(pb), rel=1e-9)


class TestExactAgainstDefinition1:
    GRAPHS = {
        "chain": ([0, 1, 2], [1, 2, 3]),
        "cycle": ([0, 1, 2], [1, 2, 0]),
        "symmetric_cochange": ([0, 1, 1, 2], [1, 0, 2, 1]),
        "star_in": ([1, 2, 3, 4], [0, 0, 0, 0]),
        "two_components": ([0, 1, 3], [1, 2, 4]),
        "parallel_rules_same_pair": ([0, 0], [1, 1]),
        "with_isolated_nodes": ([2], [5]),
    }

    @pytest.mark.parametrize("name", sorted(GRAPHS))
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_brute_force(self, name, seed):
        src, dst = self.GRAPHS[name]
        rng = np.random.default_rng(seed)
        n = max(src + dst) + 2
        p = rng.uniform(0.02, 0.98, size=n)
        conf = rng.uniform(0.1, 1.0, size=len(src))
        loss = rule_semantic_loss(torch.logit(t(p)), idx(src), idx(dst), t(conf), mode="exact", reduction="sum")
        assert loss.item() == pytest.approx(-brute_force_log_sat(p, src, dst, conf), rel=1e-9)

    def test_random_graphs(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            n = int(rng.integers(2, 9))
            m = int(rng.integers(1, 12))
            src = rng.integers(0, n, size=m).tolist()
            dst = rng.integers(0, n, size=m).tolist()
            p = rng.uniform(0.01, 0.99, size=n)
            conf = rng.uniform(0.0, 1.0, size=m)
            loss = rule_semantic_loss(torch.logit(t(p)), idx(src), idx(dst), t(conf), reduction="sum")
            keep = [i for i in range(m) if src[i] != dst[i]]
            ref = -brute_force_log_sat(p, [src[i] for i in keep], [dst[i] for i in keep], conf[keep])
            assert loss.item() == pytest.approx(ref, rel=1e-9, abs=1e-12)

    def test_exact_equals_factorized_on_disjoint_links(self):
        # Axiom 6 (additive independence): rules on disjoint variables add up
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(8, generator=g, dtype=torch.float64)
        src, dst = idx([0, 2, 4, 6]), idx([1, 3, 5, 7])
        conf = t([0.9, 0.5, 1.0, 0.3])
        exact = rule_semantic_loss(logits, src, dst, conf, mode="exact")
        fact = rule_semantic_loss(logits, src, dst, conf, mode="factorized")
        assert exact.item() == pytest.approx(fact.item(), rel=1e-12)

    def test_exact_differs_from_factorized_on_shared_variables(self):
        logits = t([1.0, 0.0, -1.0])
        src, dst = idx([0, 1]), idx([1, 2])
        exact = rule_semantic_loss(logits, src, dst, mode="exact")
        fact = rule_semantic_loss(logits, src, dst, mode="factorized")
        assert abs(exact.item() - fact.item()) > 1e-3

    def test_large_component_falls_back_to_factorized(self):
        logits = torch.randn(6, dtype=torch.float64)
        src, dst = idx([0, 1, 2, 3, 4]), idx([1, 2, 3, 4, 5])  # one component of 6 variables
        capped = rule_semantic_loss(logits, src, dst, mode="exact", max_exact_vars=5)
        fact = rule_semantic_loss(logits, src, dst, mode="factorized")
        assert capped.item() == pytest.approx(fact.item(), rel=1e-12)

    def test_mixed_exact_and_fallback_components(self):
        # one 6-variable chain (falls back) plus two small components (exact), with distinct confidences
        rng = np.random.default_rng(11)
        p = rng.uniform(0.05, 0.95, size=11)
        big_src, big_dst = [0, 1, 2, 3, 4], [1, 2, 3, 4, 5]
        small_src, small_dst = [6, 7, 9], [7, 8, 10]
        conf = rng.uniform(0.2, 1.0, size=8)
        src, dst = idx(small_src + big_src), idx(small_dst + big_dst)  # small first, so indices differ
        loss = rule_semantic_loss(torch.logit(t(p)), src, dst, t(conf), max_exact_vars=4, reduction="sum")
        exact_small = -brute_force_log_sat(p, small_src, small_dst, conf[:3])
        fact_big = -sum(math.log(1 - c * p[a] * (1 - p[b])) for a, b, c in zip(big_src, big_dst, conf[3:], strict=True))
        assert loss.item() == pytest.approx(exact_small + fact_big, rel=1e-9)

    def test_monotonicity_axiom(self):
        # Axiom 1: a stricter constraint (one more rule) never lowers the loss
        rng = np.random.default_rng(7)
        logits = torch.logit(t(rng.uniform(0.05, 0.95, size=6)))
        src, dst = [0, 1, 2], [1, 2, 3]
        base = rule_semantic_loss(logits, idx(src), idx(dst), reduction="sum")
        stricter = rule_semantic_loss(logits, idx(src + [3]), idx(dst + [0]), reduction="sum")
        assert stricter.item() >= base.item() - 1e-12


class TestReductionAndNumerics:
    def test_mean_divides_by_number_of_links(self):
        logits = torch.randn(5, dtype=torch.float64)
        src, dst = idx([0, 1, 2, 3, 3]), idx([1, 2, 3, 4, 3])  # last one is a self-loop
        s = rule_semantic_loss(logits, src, dst, reduction="sum")
        m = rule_semantic_loss(logits, src, dst, reduction="mean")
        assert m.item() == pytest.approx(s.item() / 4)

    @pytest.mark.parametrize("mode", ["exact", "factorized", "linear"])
    def test_gradients_finite_at_extremes(self, mode):
        logits = t([80.0, -80.0, 80.0, -80.0, 0.0]).requires_grad_()
        src, dst = idx([0, 2, 1, 4]), idx([1, 3, 0, 1])
        loss = rule_semantic_loss(logits, src, dst, t([1.0, 1.0, 0.5, 1.0]), mode=mode)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(logits.grad).all()

    @pytest.mark.parametrize("mode", ["exact", "factorized", "linear"])
    def test_gradcheck(self, mode):
        logits = torch.randn(6, dtype=torch.float64, requires_grad=True)
        src, dst = idx([0, 1, 2, 4, 1]), idx([1, 2, 0, 5, 3])
        conf = t([0.9, 0.6, 1.0, 0.4, 0.8])
        assert torch.autograd.gradcheck(lambda x: rule_semantic_loss(x, src, dst, conf, mode=mode), (logits,))

    def test_bfloat16_logits(self):
        logits = torch.randn(4).to(torch.bfloat16).requires_grad_()
        loss = rule_semantic_loss(logits, idx([0, 1]), idx([1, 2]))
        assert loss.dtype == torch.float32
        loss.backward()
        assert logits.grad.dtype == torch.bfloat16

    def test_python_float_confidence_list_and_default(self):
        logits = torch.zeros(2)
        hard = rule_semantic_loss(logits, idx([0]), idx([1]))
        explicit = rule_semantic_loss(logits, idx([0]), idx([1]), torch.ones(1))
        assert hard.item() == pytest.approx(explicit.item())
        assert hard.item() == pytest.approx(-math.log(0.75))


# ---------------------------------------------------------------------------------------------------
# Rule-free semantic loss (usable in the RT-no-rules setting) and the combined, configurable loss
# ---------------------------------------------------------------------------------------------------

from rule_aware_rt.losses import (  # noqa: E402
    PLAIN_RT,
    RT_NO_RULES,
    RT_WITH_RULES,
    LossConfig,
    count_semantic_loss,
    semantic_loss,
    semantic_loss_over_issues,
)


def brute_force_count_log_sat(p, lo, hi, c):
    """log[(1 - c) + c * P(lo <= number of changed functions <= hi)], by enumerating every world."""
    sat = 0.0
    for x in itertools.product([0, 1], repeat=len(p)):
        w = math.prod(pi if xi else 1 - pi for pi, xi in zip(p, x, strict=True))
        if lo <= sum(x) <= (len(p) if hi is None else hi):
            sat += w
    return math.log((1 - c) + c * sat)


class TestCountSemanticLoss:
    @pytest.mark.parametrize("lo,hi", [(1, None), (1, 1), (1, 3), (2, 4), (0, 2), (3, None), (0, 0)])
    @pytest.mark.parametrize("c", [1.0, 0.87, 0.3])
    def test_matches_brute_force(self, lo, hi, c):
        rng = np.random.default_rng(lo * 10 + (hi or 9))
        p = rng.uniform(0.02, 0.98, size=7)
        loss = count_semantic_loss(torch.logit(t(p)), min_changed=lo, max_changed=hi, confidence=c)
        assert loss.item() == pytest.approx(-brute_force_count_log_sat(p, lo, hi, c), rel=1e-9, abs=1e-12)

    def test_at_least_one_closed_form(self):
        p = np.array([0.1, 0.2, 0.05])
        loss = count_semantic_loss(torch.logit(t(p)), min_changed=1, max_changed=None, confidence=1.0)
        assert loss.item() == pytest.approx(-math.log(1 - np.prod(1 - p)))

    def test_tautology_and_zero_confidence_cost_nothing(self):
        logits = torch.randn(6, dtype=torch.float64)
        assert count_semantic_loss(logits, min_changed=0, max_changed=None).item() == pytest.approx(0.0, abs=1e-12)
        assert count_semantic_loss(logits, confidence=0.0).item() == pytest.approx(0.0, abs=1e-12)

    def test_max_above_shortlist_size_is_no_cap(self):
        logits = torch.randn(4, dtype=torch.float64)
        a = count_semantic_loss(logits, min_changed=1, max_changed=50, confidence=1.0)
        b = count_semantic_loss(logits, min_changed=1, max_changed=None, confidence=1.0)
        assert a.item() == pytest.approx(b.item(), rel=1e-12)

    def test_satisfied_deterministic_world_costs_nothing(self):
        logits = t([40.0, 40.0, -40.0, -40.0])  # exactly 2 changed
        assert count_semantic_loss(logits, min_changed=1, max_changed=3, confidence=1.0).item() == pytest.approx(
            0.0, abs=1e-12)

    def test_gradient_direction(self):
        # nothing predicted changed: the "at least one" constraint should push every logit up
        logits = t([-3.0, -2.0, -4.0]).requires_grad_()
        count_semantic_loss(logits, min_changed=1, max_changed=None, confidence=1.0).backward()
        assert (logits.grad < 0).all()
        # everything predicted changed: "at most 1" should push every logit down
        logits = t([3.0, 2.0, 4.0]).requires_grad_()
        count_semantic_loss(logits, min_changed=0, max_changed=1, confidence=1.0).backward()
        assert (logits.grad > 0).all()

    def test_empty_shortlist_needing_one_is_capped_by_confidence(self):
        loss = count_semantic_loss(torch.zeros(0), min_changed=1, confidence=0.87)
        assert loss.item() == pytest.approx(-math.log(1 - 0.87), rel=1e-6)

    def test_gradcheck_and_extremes(self):
        logits = torch.randn(9, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(lambda x: count_semantic_loss(x, min_changed=1, max_changed=3), (logits,))
        ext = t([90.0, -90.0, 90.0, -90.0]).requires_grad_()
        loss = count_semantic_loss(ext, min_changed=1, max_changed=1, confidence=1.0)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(ext.grad).all()

    def test_bfloat16(self):
        logits = torch.randn(5).to(torch.bfloat16).requires_grad_()
        loss = count_semantic_loss(logits)
        assert loss.dtype == torch.float32
        loss.backward()

    @pytest.mark.parametrize("kw", [dict(min_changed=-1), dict(min_changed=3, max_changed=2),
                                    dict(confidence=1.2), dict(confidence=-0.1)])
    def test_invalid(self, kw):
        with pytest.raises(ValueError):
            count_semantic_loss(torch.zeros(3), **kw)


class TestConfigAndCombinedLoss:
    def test_presets_disclose_rule_use(self):
        assert PLAIN_RT.uses_rules is False and PLAIN_RT.count_weight == 0 and PLAIN_RT.rule_weight == 0
        assert RT_NO_RULES.uses_rules is False and RT_NO_RULES.count_weight > 0
        assert RT_WITH_RULES.uses_rules is True and RT_WITH_RULES.rule_weight > 0

    def test_plain_rt_is_exactly_zero(self):
        logits = torch.randn(5, requires_grad=True)
        loss = semantic_loss(logits, PLAIN_RT)
        assert loss.item() == 0.0
        loss.backward()

    def test_no_rules_preset_needs_no_links(self):
        logits = torch.randn(5, dtype=torch.float64)
        expected = RT_NO_RULES.count_weight * count_semantic_loss(
            logits, RT_NO_RULES.min_changed, RT_NO_RULES.max_changed, RT_NO_RULES.count_confidence)
        assert semantic_loss(logits, RT_NO_RULES).item() == pytest.approx(expected.item())

    def test_no_rules_preset_ignores_links_if_given(self):
        logits = torch.randn(5, dtype=torch.float64)
        links = (idx([0]), idx([1]), t([0.9]))
        assert semantic_loss(logits, RT_NO_RULES, links).item() == pytest.approx(
            semantic_loss(logits, RT_NO_RULES).item())

    def test_with_rules_preset_requires_links(self):
        with pytest.raises(ValueError, match="rule links"):
            semantic_loss(torch.zeros(4), RT_WITH_RULES)

    def test_with_rules_is_weighted_sum(self):
        logits = torch.randn(6, dtype=torch.float64)
        src, dst, conf = idx([0, 1, 3]), idx([1, 2, 4]), t([0.9, 0.5, 0.7])
        cfg = RT_WITH_RULES
        expected = (cfg.count_weight * count_semantic_loss(logits, cfg.min_changed, cfg.max_changed,
                                                           cfg.count_confidence)
                    + cfg.rule_weight * rule_semantic_loss(logits, src, dst, conf, mode=cfg.rule_mode,
                                                           max_exact_vars=cfg.max_exact_vars))
        assert semantic_loss(logits, cfg, (src, dst, conf)).item() == pytest.approx(expected.item())

    def test_easily_adjustable(self):
        cfg = RT_WITH_RULES.replace(rule_weight=0.0)
        assert cfg.uses_rules is False
        assert RT_WITH_RULES.rule_weight > 0  # presets are not mutated

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            LossConfig(count_weight=-1.0)
        with pytest.raises(ValueError):
            LossConfig(rule_mode="fuzzy")

    def test_over_issues_is_mean(self):
        g = torch.Generator().manual_seed(0)
        issues = [torch.randn(n, generator=g, dtype=torch.float64) for n in (4, 7, 3)]
        links = [(idx([0]), idx([1]), t([0.8])), (idx([2, 3]), idx([3, 4]), t([0.5, 0.9])), (idx([]), idx([]), t([]))]
        per = [semantic_loss(x, RT_WITH_RULES, ln) for x, ln in zip(issues, links, strict=True)]
        got = semantic_loss_over_issues(issues, RT_WITH_RULES, links)
        assert got.item() == pytest.approx(torch.stack(per).mean().item())
        assert semantic_loss_over_issues(issues, RT_NO_RULES).item() == pytest.approx(
            torch.stack([semantic_loss(x, RT_NO_RULES) for x in issues]).mean().item())


# ---------------------------------------------------------------------------------------------------
# Glue: notebook 03's `rules` / `rule_links` tables -> per-issue (src, dst, confidence)
# ---------------------------------------------------------------------------------------------------

import pandas as pd  # noqa: E402

from rule_aware_rt.losses import rule_links_by_issue, rule_links_for_issue  # noqa: E402

# Same columns and dtypes as notebook 03 writes (db/rules.parquet, db/rule_links.parquet).
RULES = pd.DataFrame({"rule_id": [0, 1, 2], "template": ["overrides^-1", "calls", "sameClass"],
                      "std_confidence": [0.44, 0.26, 0.11]})


def make_links(rows):
    df = pd.DataFrame(rows, columns=["issue_id", "function_id", "other_function_id", "rule_id"])
    for c in df.columns:
        df[c] = df[c].astype("Int64")
    df["confidence"] = df.rule_id.map(dict(zip(RULES.rule_id, RULES.std_confidence, strict=True))).astype(float)
    df["time"] = pd.Timestamp("2010-03-01").to_datetime64()
    return df


class TestRuleLinksGlue:
    def test_direction_and_positions(self):
        # a rule_links row (f, g) means "g changed => f changed", so src = g and dst = f
        links = make_links([(7, 100, 200, 0)])
        src, dst, conf = rule_links_for_issue(links, RULES, 7, candidate_function_ids=[300, 200, 100],
                                              config=RT_WITH_RULES.replace(rule_exclude_templates=()))
        assert src.tolist() == [1] and dst.tolist() == [2]
        assert conf.tolist() == pytest.approx([0.44])

    def test_other_issues_and_outside_candidates_are_dropped(self):
        links = make_links([(7, 100, 200, 1), (8, 100, 200, 1), (7, 100, 999, 1)])
        src, dst, _ = rule_links_for_issue(links, RULES, 7, [100, 200], RT_WITH_RULES)
        assert list(zip(src.tolist(), dst.tolist(), strict=True)) == [(1, 0)]

    def test_template_and_confidence_filters(self):
        links = make_links([(7, 100, 200, 0), (7, 200, 100, 1), (7, 100, 300, 2)])
        cands = [100, 200, 300]
        default = rule_links_for_issue(links, RULES, 7, cands, RT_WITH_RULES)
        assert "sameClass" in RT_WITH_RULES.rule_exclude_templates
        assert sorted(default[2].tolist()) == pytest.approx([0.26, 0.44])
        everything = rule_links_for_issue(links, RULES, 7, cands, RT_WITH_RULES.replace(rule_exclude_templates=()))
        assert len(everything[0]) == 3
        strong = rule_links_for_issue(links, RULES, 7, cands,
                                      RT_WITH_RULES.replace(rule_exclude_templates=(), rule_min_confidence=0.3))
        assert strong[2].tolist() == pytest.approx([0.44])

    def test_unknown_template_name_raises(self):
        with pytest.raises(ValueError, match="sameclass"):
            rule_links_for_issue(make_links([(7, 100, 200, 0)]), RULES, 7, [100, 200],
                                 RT_WITH_RULES.replace(rule_exclude_templates=("sameclass",)))

    def test_excluded_template_already_removed_by_the_view_is_fine(self):
        # A view at rule_min_conf 0.11 drops sameClass (confidence 0.103) before the loss sees the tables;
        # RT_WITH_RULES still excludes it. That raised "unknown rule templates" on the real dev6 build.
        rules = RULES[RULES.template != "sameClass"]
        links = make_links([(7, 100, 200, 0), (7, 200, 100, 1)])
        by_issue = rule_links_by_issue(links, rules, pd.DataFrame({"candidate_id": [1, 2], "issue_id": [7, 7],
                                                                    "function_id": [100, 200]}), RT_WITH_RULES)
        assert len(by_issue[7][0]) == 2
        with pytest.raises(ValueError, match="sameclass"):
            rule_links_for_issue(links, rules, 7, [100, 200], RT_WITH_RULES.replace(rule_exclude_templates=("sameclass",)))

    def test_duplicate_candidate_ids_raise(self):
        with pytest.raises(ValueError):
            rule_links_for_issue(make_links([(7, 100, 200, 0)]), RULES, 7, [100, 100, 200], RT_WITH_RULES)

    def test_issue_without_links_gives_zero_rule_loss(self):
        src, dst, conf = rule_links_for_issue(make_links([(8, 100, 200, 0)]), RULES, 7, [100, 200], RT_WITH_RULES)
        assert src.numel() == dst.numel() == conf.numel() == 0
        logits = torch.randn(2, dtype=torch.float64)
        assert semantic_loss(logits, RT_WITH_RULES, (src, dst, conf)).item() == pytest.approx(
            semantic_loss(logits, RT_WITH_RULES.replace(rule_weight=0.0)).item())

    def test_by_issue_follows_candidates_table_order(self):
        # candidates table as notebook 01 writes it: one row per (issue, shortlisted function), keyed by candidate_id
        candidates = pd.DataFrame({"candidate_id": [0, 1, 2, 3, 4], "issue_id": [7, 7, 7, 8, 8],
                                   "function_id": [300, 100, 200, 100, 200]})
        links = make_links([(7, 100, 200, 0), (8, 200, 100, 1), (8, 100, 200, 2)])
        out = rule_links_by_issue(links, RULES, candidates, RT_WITH_RULES)
        assert set(out) == {7, 8}
        assert (out[7][0].tolist(), out[7][1].tolist()) == ([2], [1])   # issue 7 order: 300, 100, 200
        assert (out[8][0].tolist(), out[8][1].tolist()) == ([0], [1])   # sameClass link excluded
        assert len(rule_links_by_issue(links, RULES, candidates, PLAIN_RT)[8][0]) == 2  # filters come from config

    def test_end_to_end_with_loss(self):
        candidates = pd.DataFrame({"candidate_id": [0, 1, 2], "issue_id": [7, 7, 7], "function_id": [100, 200, 300]})
        links = make_links([(7, 100, 200, 0), (7, 300, 200, 1)])
        per_issue = rule_links_by_issue(links, RULES, candidates, RT_WITH_RULES)
        logits = torch.tensor([-2.0, 3.0, -2.0], dtype=torch.float64, requires_grad=True)  # g=200 likely, f's not
        loss = semantic_loss_over_issues([logits], RT_WITH_RULES, [per_issue[7]])
        loss.backward()
        assert logits.grad[0] < 0 and logits.grad[2] < 0  # both predicted functions are pushed up


# ---------------------------------------------------------------------------------------------------
# Base (task) losses and the full training objective
# ---------------------------------------------------------------------------------------------------

from rule_aware_rt.losses import (  # noqa: E402
    TASK_LOSSES,
    bce_loss,
    listwise_loss,
    training_loss,
    training_loss_over_issues,
)


class TestBaseLosses:
    def test_bce_matches_torch(self):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(12, generator=g, dtype=torch.float64)
        labels = (torch.rand(12, generator=g) < 0.3)
        ref = F.binary_cross_entropy_with_logits(logits, labels.double())
        assert bce_loss(logits, labels).item() == pytest.approx(ref.item())
        pw = torch.tensor(5.0, dtype=torch.float64)
        ref_w = F.binary_cross_entropy_with_logits(logits, labels.double(), pos_weight=pw)
        assert bce_loss(logits, labels, pos_weight=5.0).item() == pytest.approx(ref_w.item())

    def test_bce_is_the_semantic_loss_of_the_labels(self):
        # Lemma 4 of Xu et al.: the semantic loss of the full label assignment is the summed cross-entropy
        p = np.array([0.2, 0.7, 0.4, 0.9])
        labels = [0, 1, 0, 1]
        log_p_world = sum(math.log(pi if y else 1 - pi) for pi, y in zip(p, labels, strict=True))
        assert (len(p) * bce_loss(torch.logit(t(p)), torch.tensor(labels))).item() == pytest.approx(-log_p_world)

    def test_listwise_closed_form(self):
        logits = t([2.0, 0.5, -1.0, 1.0])
        labels = torch.tensor([False, True, False, True])
        sm = torch.softmax(logits, 0)
        assert listwise_loss(logits, labels).item() == pytest.approx(-math.log(sm[1] + sm[3]))

    def test_listwise_single_gold_is_cross_entropy(self):
        logits = torch.randn(9, dtype=torch.float64)
        labels = torch.zeros(9, dtype=torch.bool)
        labels[4] = True
        ref = F.cross_entropy(logits[None], torch.tensor([4]))
        assert listwise_loss(logits, labels).item() == pytest.approx(ref.item())

    def test_listwise_is_shift_invariant_and_bce_is_not(self):
        logits, labels = torch.randn(6, dtype=torch.float64), torch.tensor([1, 0, 0, 1, 0, 0])
        assert listwise_loss(logits + 7.0, labels).item() == pytest.approx(listwise_loss(logits, labels).item())
        assert bce_loss(logits + 7.0, labels).item() != pytest.approx(bce_loss(logits, labels).item())

    def test_listwise_without_gold_in_shortlist_is_zero(self):
        logits = torch.randn(5, requires_grad=True)
        loss = listwise_loss(logits, torch.zeros(5, dtype=torch.bool))
        assert loss.item() == 0.0
        loss.backward()
        assert torch.equal(logits.grad, torch.zeros(5))

    def test_listwise_gradient_raises_gold_lowers_others(self):
        logits = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        listwise_loss(logits, torch.tensor([0, 1, 0, 0])).backward()
        assert logits.grad[1] < 0 and (logits.grad[[0, 2, 3]] > 0).all()

    def test_label_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            bce_loss(torch.zeros(3), torch.zeros(4))
        with pytest.raises(ValueError):
            listwise_loss(torch.zeros(3), torch.zeros(4))


class TestTrainingLoss:
    def test_all_presets_share_the_baselines_task_loss(self):
        # baseline and rule variants must differ only in rule terms, so they share one task loss
        assert PLAIN_RT.task_loss == RT_NO_RULES.task_loss == RT_WITH_RULES.task_loss == "bce"

    def test_plain_rt_is_bce_only(self):
        logits, labels = torch.randn(7, dtype=torch.float64), torch.tensor([0, 1, 0, 0, 1, 0, 0])
        assert training_loss(logits, labels, PLAIN_RT).item() == pytest.approx(bce_loss(logits, labels).item())

    def test_no_rules_adds_weighted_count_loss(self):
        logits, labels = torch.randn(7, dtype=torch.float64), torch.tensor([0, 1, 0, 0, 1, 0, 0])
        expected = bce_loss(logits, labels) + semantic_loss(logits, RT_NO_RULES)
        assert training_loss(logits, labels, RT_NO_RULES).item() == pytest.approx(expected.item())

    def test_bce_plus_listwise_is_the_sum(self):
        logits, labels = torch.randn(7, dtype=torch.float64), torch.tensor([0, 1, 0, 0, 1, 0, 0])
        cfg = PLAIN_RT.replace(task_loss="bce+listwise")
        expected = bce_loss(logits, labels) + listwise_loss(logits, labels)
        assert training_loss(logits, labels, cfg).item() == pytest.approx(expected.item())

    def test_listwise_alone_cannot_feed_semantic_losses(self):
        # semantic losses read sigmoid(logit) as a probability; only a BCE term calibrates that
        with pytest.raises(ValueError, match="bce"):
            LossConfig(task_loss="listwise", count_weight=0.1)
        assert LossConfig(task_loss="listwise").task_loss == "listwise"

    def test_unknown_task_loss_raises(self):
        assert "bce" in TASK_LOSSES
        with pytest.raises(ValueError):
            LossConfig(task_loss="hinge")

    def test_over_issues_is_mean_and_needs_links_for_rules(self):
        issues = [torch.randn(n, dtype=torch.float64) for n in (4, 6)]
        labels = [torch.tensor([0, 1, 0, 0]), torch.tensor([1, 0, 0, 0, 0, 1])]
        links = [(idx([0]), idx([1]), t([0.4])), (idx([5]), idx([0]), t([0.26]))]
        per = [training_loss(x, y, RT_WITH_RULES, ln) for x, y, ln in zip(issues, labels, links, strict=True)]
        got = training_loss_over_issues(issues, labels, RT_WITH_RULES, links)
        assert got.item() == pytest.approx(torch.stack(per).mean().item())
        with pytest.raises(ValueError, match="rule links"):
            training_loss_over_issues(issues, labels, RT_WITH_RULES)
