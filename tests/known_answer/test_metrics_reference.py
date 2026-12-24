"""
Reference tests for the metric and comparison fixes of 2.5.0, and PR-AUC as average
precision (2.6.0).

Each class states its reference: a value computed by hand, scikit-learn's
``average_precision_score``, or the wealth path written out. The cases are those of the
audit of 2026-12-08 (``docs/audits/2026-12-08/evidence``):
``claims_gemini/g03_g04_financial.py``, ``claims_codex/x06_pr_auc_ties.py`` and
``claims_codex/x02_rank_direction.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from temporalcv.benchmarks import DatasetMetadata, TimeSeriesDataset
from temporalcv.compare import ComparisonResult, ModelResult, run_comparison
from temporalcv.compare.runner import compare_to_baseline
from temporalcv.metrics import (
    compute_calmar_ratio,
    compute_hit_rate,
    compute_max_drawdown,
    compute_pr_auc,
)

SEED = 20261208  # the audit's seed

# =============================================================================
# Hit rate: a zero prediction is not a hit
# =============================================================================


class TestHitRateCountsOnlyMatchingSigns:
    """
    Reference: ``mean(sign(predicted) == sign(actual))``, the formula of the docstring.

    2.4.1 also counted a pair as a hit when either side was zero, so a forecaster that
    always predicted "no change" scored 1.0.
    """

    @pytest.fixture
    def actual(self) -> np.ndarray:
        return np.random.default_rng(SEED).standard_normal(1000)

    def test_all_zero_predictor_scores_zero(self, actual: np.ndarray) -> None:
        """The audit's case: 1.000 in 2.4.1."""
        assert compute_hit_rate(predicted_changes=np.zeros(1000), actual_changes=actual) == 0.0

    def test_three_zero_predictions_by_hand(self) -> None:
        """None of 0, 0, 0 has the sign of 1, -1, 2: 0 of 3 (1.0 in 2.4.1)."""
        assert (
            compute_hit_rate(predicted_changes=[0.0, 0.0, 0.0], actual_changes=[1.0, -1.0, 2.0])
            == 0.0
        )

    def test_zeros_do_not_raise_a_coin_flip(self, actual: np.ndarray) -> None:
        """A coin flip with 30% of its calls withheld: 0.632 in 2.4.1, 0.325 by the formula."""
        rng = np.random.default_rng(SEED)
        rng.standard_normal(1000)  # the audit draws the actuals first
        coin = rng.choice([-1.0, 1.0], size=1000)
        coin[rng.random(1000) < 0.30] = 0.0

        hit_rate = compute_hit_rate(predicted_changes=coin, actual_changes=actual)

        assert hit_rate == float(np.mean(np.sign(coin) == np.sign(actual)))
        assert hit_rate == pytest.approx(0.325, abs=5e-4)

    def test_mixed_case_by_hand(self) -> None:
        """Pairs (+,+) hit, (0,+) miss, (+,0) miss, (0,0) hit, (-,+) miss: 2 of 5."""
        predicted = [0.3, 0.0, 0.2, 0.0, -0.1]
        actual = [0.1, 0.4, 0.0, 0.0, 0.2]

        assert compute_hit_rate(
            predicted_changes=predicted, actual_changes=actual
        ) == pytest.approx(0.4)


# =============================================================================
# Maximum drawdown: the wealth path starts at 1
# =============================================================================


def _wealth_path_drawdown(returns: np.ndarray) -> float:
    """Largest fall from a running peak of the path 1, (1 + r1), (1 + r1)(1 + r2), ..."""
    wealth = [1.0]
    for r in returns:
        wealth.append(wealth[-1] * (1.0 + r))
    worst = 0.0
    peak = wealth[0]
    for w in wealth:
        peak = max(peak, w)
        worst = max(worst, (peak - w) / peak)
    return worst


class TestMaxDrawdownCountsAFirstPeriodLoss:
    """
    Reference: the drawdown of the wealth path that starts at 1, computed by hand.

    2.4.1 started the path at ``1 + r1``, so the first period was the first peak and a
    loss in it was not a decline from anything.
    """

    @pytest.mark.parametrize(
        ("returns", "by_hand", "in_2_4_1"),
        [
            ([-0.20, 0.0, 0.0], 0.20, 0.0),  # 1 -> 0.8
            ([0.0, -0.20, 0.0], 0.20, 0.20),  # the loss is not first: unchanged
            ([-0.50, 0.10], 0.50, 0.0),  # 1 -> 0.5 -> 0.55
            ([-0.10, -0.10], 0.19, 0.10),  # 1 -> 0.9 -> 0.81
            ([0.10, -0.05, 0.15, -0.10, 0.16], 0.10, 0.10),  # peak 1.20175 -> 1.081575
        ],
    )
    def test_returns_by_hand(self, returns: list[float], by_hand: float, in_2_4_1: float) -> None:
        drawdown = compute_max_drawdown(returns=np.array(returns))

        assert drawdown == pytest.approx(by_hand, abs=1e-12)
        assert drawdown == pytest.approx(_wealth_path_drawdown(np.array(returns)), abs=1e-12)

    def test_random_returns_match_the_wealth_path(self) -> None:
        rng = np.random.default_rng(SEED)
        for _ in range(200):
            returns = rng.normal(0.0, 0.03, size=int(rng.integers(1, 40)))
            assert compute_max_drawdown(returns=returns) == pytest.approx(
                _wealth_path_drawdown(returns), abs=1e-12
            )

    def test_a_curve_is_taken_as_given(self) -> None:
        """With ``cumulative_returns`` the first value is the first peak: unchanged."""
        assert compute_max_drawdown(cumulative_returns=[1.0, 0.8, 0.8]) == pytest.approx(0.2)
        assert compute_max_drawdown(cumulative_returns=[0.8, 0.8, 0.8]) == 0.0

    def test_calmar_uses_the_same_drawdown(self) -> None:
        """
        Returns -20%, 0%, 0% over one year of three periods: return -0.2, drawdown 0.2.

        The ratio is -1. In 2.4.1 the drawdown was 0 and the ratio was -inf.
        """
        calmar = compute_calmar_ratio([-0.20, 0.0, 0.0], annualization=3.0)

        assert calmar == pytest.approx(-1.0, abs=1e-12)


# =============================================================================
# PR-AUC: average precision, whatever the order of tied probabilities
# =============================================================================


class TestPrAucWithTies:
    """
    References: scikit-learn's ``average_precision_score``, and sums computed by hand.

    2.4.1 added one point per observation in the order the sort returned, so the same
    (probability, label) pairs gave different areas in different row orders. 2.5.0 fixed
    the order and kept a trapezoid from (recall 0, precision = baseline); 2.6.0 returns
    average precision (#130).
    """

    @pytest.mark.parametrize("labels", [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]])
    def test_all_tied_equals_average_precision(self, labels: list[int]) -> None:
        """The audit's case: 0.875 and 0.291667 in 2.4.1, 0.5 from scikit-learn."""
        probs = np.full(4, 0.5)

        result = compute_pr_auc(pred_probs=probs, actual_binary=np.array(labels))

        assert average_precision_score(labels, probs) == pytest.approx(0.5)
        assert result.pr_auc == pytest.approx(0.5, abs=1e-12)
        assert result.precision_at_50_recall == pytest.approx(0.5, abs=1e-12)

    @pytest.mark.parametrize("labels", [[1, 1, 0, 0], [1, 0, 1, 0]])
    def test_one_tied_pair_by_hand(self, labels: list[int]) -> None:
        """
        Probabilities 0.9, 0.5, 0.5, 0.1 with one positive in the tied pair.

        The threshold 0.9 adds recall 1/2 at precision 1; the threshold 0.5 adds recall 1/2
        at precision 2/3. Average precision: 1/2 + 1/3 = 5/6. 2.5.0's trapezoid gave 19/24,
        and 2.4.1 gave 0.875 or 0.6667 depending on which row came first.
        """
        result = compute_pr_auc(
            pred_probs=np.array([0.9, 0.5, 0.5, 0.1]), actual_binary=np.array(labels)
        )

        assert result.pr_auc == pytest.approx(5 / 6, abs=1e-12)

    @pytest.mark.parametrize("labels", [[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]])
    def test_three_tied_by_hand(self, labels: list[int]) -> None:
        """
        Probabilities 0.8, 0.8, 0.8, 0.2: the run holds two positives and one negative.

        One threshold adds all the recall at precision 2/3, so average precision is 2/3
        (2.5.0's trapezoid: 0.625). ``precision_at_50_recall`` keeps its 2.5.0 curve, whose
        points in the run carry half a false positive and one: (0.5, 1/1.5) and (1, 2/3).
        2.4.1 gave 0.875, 0.6667 or 0.4167 for the three orders.
        """
        result = compute_pr_auc(
            pred_probs=np.array([0.8, 0.8, 0.8, 0.2]), actual_binary=np.array(labels)
        )

        assert result.pr_auc == pytest.approx(2 / 3, abs=1e-12)
        assert result.precision_at_50_recall == pytest.approx(2 / 3, abs=1e-12)

    def test_joint_permutations_give_one_value(self) -> None:
        """
        The audit's design: 289 distinct values from 0.4741 to 0.6080 in 2.4.1, one value
        in 2.5.0 (0.5244), and scikit-learn's 0.5979 now.
        """
        rng = np.random.default_rng(SEED)
        labels = (rng.random(40) < 0.3).astype(int)
        probs = np.clip(np.round(0.3 + 0.3 * labels + rng.normal(scale=0.2, size=40), 1), 0, 1)
        assert np.unique(probs).size == 9

        results = []
        for _ in range(500):
            perm = rng.permutation(40)
            results.append(compute_pr_auc(pred_probs=probs[perm], actual_binary=labels[perm]))

        assert {r.pr_auc for r in results} == {results[0].pr_auc}
        assert {r.precision_at_50_recall for r in results} == {results[0].precision_at_50_recall}
        assert results[0].pr_auc == pytest.approx(average_precision_score(labels, probs), abs=1e-12)
        assert results[0].pr_auc == pytest.approx(0.5979, abs=5e-5)

    def test_a_tie_within_one_class_changes_nothing(self) -> None:
        """
        Three positives ranked above seven negatives, tied among themselves or not.

        Every threshold that adds recall has precision 1, so average precision is 1
        (2.5.0's trapezoid from (0, 0.3): 0.88333).
        """
        labels = np.array([1, 1, 1] + [0] * 7)
        untied = compute_pr_auc(
            pred_probs=np.array([0.9, 0.8, 0.7] + [0.1] * 7), actual_binary=labels
        )
        tied = compute_pr_auc(
            pred_probs=np.array([0.9, 0.9, 0.9] + [0.1] * 7), actual_binary=labels
        )

        assert untied.pr_auc == pytest.approx(1.0, abs=1e-12)
        assert tied.pr_auc == untied.pr_auc

    def test_equals_average_precision_with_and_without_ties(self) -> None:
        """300 cases of 2 to 59 rows, from untied probabilities to two distinct values."""
        rng = np.random.default_rng(SEED)
        checked = 0
        for _ in range(300):
            n = int(rng.integers(2, 60))
            levels = int(rng.choice([2, 5, 20, 1000]))
            probs = rng.integers(0, levels, size=n) / (levels - 1)
            labels = (rng.random(n) < rng.uniform(0.1, 0.9)).astype(float)
            if labels.sum() in (0, n):
                continue
            assert compute_pr_auc(pred_probs=probs, actual_binary=labels).pr_auc == pytest.approx(
                average_precision_score(labels, probs), abs=1e-12
            )
            checked += 1
        assert checked > 250

    def test_labels_must_be_binary(self) -> None:
        with pytest.raises(ValueError, match="actual_binary must contain only 0 and 1"):
            compute_pr_auc(pred_probs=np.array([0.2, 0.8, 0.5]), actual_binary=np.array([0, 2, 1]))


# =============================================================================
# The comparison runner: a higher direction accuracy is the better one
# =============================================================================


class _Fixed:
    """An adapter that returns the predictions it was given (the audit's fixture)."""

    package_name = "fixture"

    def __init__(self, name: str, values: Any) -> None:
        self.model_name = name
        self.values = values

    def fit_predict(self, train: np.ndarray, test_size: int, horizon: int) -> np.ndarray:
        return np.asarray(self.values, dtype=float)

    def get_params(self) -> dict[str, Any]:
        return {}


def _model(name: str, **metrics: float) -> ModelResult:
    return ModelResult(name, "fixture", dict(metrics), np.zeros(1), 0.0)


class TestDirectionAccuracyRanksHigherIsBetter:
    """
    Reference: direction accuracies and percentages computed by hand.

    2.4.1 took the smallest value of any metric as the best, so a forecaster that got
    every direction wrong beat one that got every direction right.
    """

    def test_perfect_direction_beats_reversed_direction(self) -> None:
        """The audit's first case: accuracy 1.0 against 0.0; ``down`` won in 2.4.1."""
        data = TimeSeriesDataset(DatasetMetadata("up", "D", 4, 1, 20, 16), np.arange(20.0))
        models = [_Fixed("up", [16, 17, 18, 19]), _Fixed("down", [19, 18, 17, 16])]

        result = run_comparison(
            data, models, primary_metric="direction_accuracy", include_dm_test=False
        )

        assert {m.model_name: m.metrics["direction_accuracy"] for m in result.models} == {
            "up": 1.0,
            "down": 0.0,
        }
        assert result.best_model == "up"
        assert result.get_ranking() == [("up", 1.0), ("down", 0.0)]

    @pytest.fixture
    def random_walk(self) -> tuple[TimeSeriesDataset, dict[str, np.ndarray]]:
        """The audit's second case: a random walk of 120 points, the last 60 held out."""
        rng = np.random.default_rng(SEED)
        series = np.cumsum(rng.normal(size=120))
        test = series[60:]
        good = test + rng.normal(scale=0.05, size=60)
        bad = 2 * test.mean() - test  # mirrors every move
        noisy = test + rng.normal(scale=1.0, size=60)
        data = TimeSeriesDataset(DatasetMetadata("rw", "D", 1, 1, 120, 60), series)
        return data, {"good": good, "bad": bad, "noisy": noisy}

    def test_the_accurate_model_wins_and_anchors_the_dm_tests(
        self, random_walk: tuple[TimeSeriesDataset, dict[str, np.ndarray]]
    ) -> None:
        """Accuracy 57/59 against 0/59. In 2.4.1 ``bad`` won and the tests compared to it."""
        data, preds = random_walk
        adapters = [_Fixed("good", preds["good"]), _Fixed("bad", preds["bad"])]

        result = run_comparison(data, adapters, primary_metric="direction_accuracy")

        assert result.best_model == "good"
        assert result.get_ranking() == [("good", pytest.approx(57 / 59)), ("bad", 0.0)]
        assert result.statistical_tests is not None
        assert list(result.statistical_tests) == ["bad"]

    def test_compare_to_baseline_reports_a_gain(
        self, random_walk: tuple[TimeSeriesDataset, dict[str, np.ndarray]]
    ) -> None:
        """57/59 against 39/59 is a gain of 18/39 = 46.15%; 2.4.1 said -46.15% and worse."""
        data, preds = random_walk

        out = compare_to_baseline(
            data,
            _Fixed("good", preds["good"]),
            baseline_adapter=_Fixed("noisy", preds["noisy"]),
            primary_metric="direction_accuracy",
        )

        assert out["model_direction_accuracy"] == pytest.approx(57 / 59)
        assert out["baseline_direction_accuracy"] == pytest.approx(39 / 59)
        assert out["improvement_pct"] == pytest.approx(100 * 18 / 39)
        assert out["model_is_better"] is True

    def test_compare_to_baseline_against_a_zero_baseline(
        self, random_walk: tuple[TimeSeriesDataset, dict[str, np.ndarray]]
    ) -> None:
        """Against accuracy 0 the gain is unbounded; 2.4.1 said inf and ``False``."""
        data, preds = random_walk

        out = compare_to_baseline(
            data,
            _Fixed("good", preds["good"]),
            baseline_adapter=_Fixed("bad", preds["bad"]),
            primary_metric="direction_accuracy",
        )
        reverse = compare_to_baseline(
            data,
            _Fixed("bad", preds["bad"]),
            baseline_adapter=_Fixed("good", preds["good"]),
            primary_metric="direction_accuracy",
        )

        assert out["improvement_pct"] == float("inf")
        assert out["model_is_better"] is True
        assert reverse["improvement_pct"] == pytest.approx(-100.0)
        assert reverse["model_is_better"] is False

    def test_error_metrics_still_rank_lower_is_better(
        self, random_walk: tuple[TimeSeriesDataset, dict[str, np.ndarray]]
    ) -> None:
        data, preds = random_walk
        adapters = [_Fixed("good", preds["good"]), _Fixed("bad", preds["bad"])]

        for metric in ("mae", "rmse", "mape"):
            result = run_comparison(data, adapters, primary_metric=metric, include_dm_test=False)
            ranking = result.get_ranking()
            assert result.best_model == "good"
            assert [name for name, _ in ranking] == ["good", "bad"]
            assert ranking[0][1] < ranking[1][1]

    def test_improvement_of_an_error_by_hand(self) -> None:
        """
        A constant series: the naive baseline has MAE 0 and a forecast that is off by 1 has MAE 1.

        The model is infinitely worse: -inf. 2.4.1 reported +inf beside ``model_is_better=False``.
        """
        data = TimeSeriesDataset(DatasetMetadata("flat", "D", 4, 1, 20, 16), np.full(20, 5.0))

        out = compare_to_baseline(data, _Fixed("off_by_one", np.full(4, 6.0)))

        assert out["baseline_mae"] == 0.0
        assert out["model_mae"] == 1.0
        assert out["improvement_pct"] == float("-inf")
        assert out["model_is_better"] is False

    def test_ranking_is_case_insensitive_like_get_metric(self) -> None:
        result = ComparisonResult(
            "d",
            [_model("a", Direction_Accuracy=0.4), _model("b", Direction_Accuracy=0.9)],
            "DIRECTION_ACCURACY",
        )

        assert result.best_model == "b"
        assert result.get_ranking() == [("b", 0.9), ("a", 0.4)]

    def test_ranking_by_a_secondary_metric_uses_its_own_direction(self) -> None:
        result = ComparisonResult(
            "d",
            [
                _model("a", mae=1.0, direction_accuracy=0.4),
                _model("b", mae=2.0, direction_accuracy=0.9),
            ],
            "mae",
        )

        assert result.best_model == "a"
        assert result.get_ranking() == [("a", 1.0), ("b", 2.0)]
        assert result.get_ranking("direction_accuracy") == [("b", 0.9), ("a", 0.4)]

    def test_markdown_report_lists_the_best_model_first(self) -> None:
        from temporalcv.compare import ComparisonReport

        result = ComparisonResult(
            "d",
            [_model("worse", direction_accuracy=0.4), _model("better", direction_accuracy=0.9)],
            "direction_accuracy",
        )

        text = ComparisonReport(results=[result]).to_markdown()

        assert "Best model: **better**" in text
        assert text.index("| better |") < text.index("| worse |")
