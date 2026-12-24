"""
Validation Gates Module.

Three-stage validation framework with HALT/PASS/WARN/SKIP decisions:

1. **External validation**: Signal verification (shuffled target), Synthetic AR(1)
2. **Internal validation**: Suspicious improvement detection
3. **Statistical validation**: Residual diagnostics

The key insight: if a model beats a shuffled-target baseline, it has detected
*signal*. That signal could be a legitimate temporal pattern OR data leakage —
HALT means investigate, not "leakage confirmed". The default test is a
**block-permutation** test (Künsch 1989) which preserves short-range temporal
dependence; an effect-size heuristic is available for fast development checks.

Knowledge Tiers
---------------
[T1] Block-permutation test preserves temporal dependence (Künsch 1989)
[T1] Shuffled target test destroys temporal structure (permutation test principle)
[T1] AR(1) optimal 1-step MAE = σ√(2/π) ≈ 0.798σ (standard statistics result)
[T1] Walk-forward validation framework (Tashman 2000)
[T2] Signal verification via shuffled target (myga-forecasting-v2 validation)
[T2] "External-first" validation ordering (synthetic → shuffled → internal)
[T3] 5% p-value threshold for permutation test (standard but arbitrary)
[T3] 20% improvement threshold for effect-size heuristic (fast dev check only)
[T3] Tolerance factor 1.5 for AR(1) bounds (allows for finite-sample variation)

Example
-------
>>> import numpy as np
>>> from sklearn.linear_model import Ridge
>>> from temporalcv.gates import (
...     run_gates,
...     predictive_signal_test,
...     gate_suspicious_improvement,
...     gate_temporal_boundary,
... )
>>>
>>> # AR(1) series with a lag-1 feature, so the model has genuine signal
>>> rng = np.random.default_rng(0)
>>> series = np.zeros(300)
>>> for t in range(1, 300):
...     series[t] = 0.7 * series[t - 1] + rng.standard_normal()
>>> X = series[:-1].reshape(-1, 1)
>>> y = series[1:]
>>> model = Ridge()
>>>
>>> # Does the model have signal? A model that works has it: read the finding by itself
>>> predictive_signal_test(model, X, y, rng=0).has_signal
True
>>>
>>> # The report to stop on: is the gain over persistence plausible, and the gap long enough?
>>> report = run_gates(gates=[
...     gate_suspicious_improvement(model_metric=0.95, baseline_metric=1.0, actuals=y),
...     gate_temporal_boundary(train_end_idx=99, test_start_idx=101, horizon=1),
... ])
>>> report.status
'PASS'

References
----------
[T1] Hewamalage, H., Bergmeir, C. & Bandara, K. (2023). Forecast evaluation
     for data scientists: Common pitfalls and best practices.
     International Journal of Forecasting, 39(3), 1238-1268.
[T1] Tashman, L.J. (2000). Out-of-sample tests of forecasting accuracy:
     An analysis and review. International Journal of Forecasting, 16(4), 437-450.
[T1] Optimal MAE for N(0,σ) = σ√(2/π): Standard result from order statistics.
     For AR(1) with innovation variance σ², the 1-step forecast error is σ·ε_t,
     hence MAE = E[|σ·ε|] = σ·√(2/π) when ε ~ N(0,1).
[T2] Three-stage validation: External validation first catches gross errors before
     trusting internal metrics. Principle established in myga-forecasting-v2.
"""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Literal, cast

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._renamed import renamed_keywords
from temporalcv._rng import generator, next_stage_seed
from temporalcv._serialization import result_to_dict
from temporalcv._stacklevel import find_stack_level
from temporalcv._typing import ArrayLike
from temporalcv._validation import (
    check_option,
    check_option_or,
    fresh_copy,
    require_finite,
    require_not_nan,
)
from temporalcv.cv import WalkForwardCV
from temporalcv.protocols import SupportsFitPredict

# What a block length may be besides the keyword "auto".
_INTEGER = (int, np.integer)


class GateStatus(str, Enum):
    """
    Validation gate status.

    Each member equals its name, so ``status == "HALT"`` and
    ``status == GateStatus.HALT`` hold together, for a gate and for a report.
    """

    HALT = "HALT"  # Needs an explanation before going on
    WARN = "WARN"  # Caution - continue but verify
    PASS = "PASS"  # The check found nothing; not clearance to deploy
    SKIP = "SKIP"  # Insufficient data to run gate

    def __str__(self) -> str:
        """Print as ``GateStatus.HALT`` on every supported Python version."""
        return f"{type(self).__name__}.{self.name}"


def _aggregate_status(gates: list[GateResult]) -> str:
    """
    Return HALT if any gate HALTed, else WARN if any WARNed, else PASS if any PASSed.

    When every gate was skipped, or there was none, nothing was judged: SKIP, not PASS.
    """
    statuses = {gate.status for gate in gates}
    for status in (GateStatus.HALT, GateStatus.WARN, GateStatus.PASS):
        if status in statuses:
            return status.name
    return GateStatus.SKIP.name


@dataclass(frozen=True, slots=True, eq=False)
class GateResult:
    """
    Result from a validation gate.

    Attributes
    ----------
    name : str
        Gate identifier (e.g., "shuffled_target", "synthetic_ar1")
    status : GateStatus
        HALT, WARN, PASS, or SKIP
    message : str
        Human-readable description of result
    metric_value : float, optional
        Primary metric for this gate (e.g., improvement ratio)
    threshold : float, optional
        Threshold used for decision
    details : dict
        Additional metrics and diagnostics
    recommendation : str
        What to do if not PASS
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    name: str
    status: GateStatus
    message: str
    metric_value: float | None = None
    threshold: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    recommendation: str = ""

    def __str__(self) -> str:
        """Format as [STATUS] name: message."""
        return f"[{self.status.value}] {self.name}: {self.message}"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this gate result."""
        return result_to_dict(self)


@dataclass(frozen=True, slots=True, eq=False)
class ValidationReport:
    """
    Complete validation report across all gates.

    Attributes
    ----------
    gates : list[GateResult]
        Results from all gates run
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    gates: list[GateResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping (nests each gate's to_dict())."""
        return result_to_dict(self)

    @property
    def status(self) -> str:
        """
        Overall status: HALT if any HALT, WARN if any WARN, PASS if any PASS, else SKIP.

        Returns
        -------
        str
            "HALT", "WARN", "PASS", or "SKIP". "SKIP" means that no gate judged
            anything: the report is empty, or every gate was skipped.
        """
        return _aggregate_status(self.gates)

    @property
    def failures(self) -> list[GateResult]:
        """Return gates that HALTed."""
        return [g for g in self.gates if g.status == GateStatus.HALT]

    @property
    def warnings(self) -> list[GateResult]:
        """Return gates that WARNed."""
        return [g for g in self.gates if g.status == GateStatus.WARN]

    def summary(self) -> str:
        """Return human-readable summary."""
        lines = [
            "=" * 60,
            "VALIDATION REPORT",
            "=" * 60,
            "",
        ]

        for gate in self.gates:
            lines.append(f"  {gate}")

        lines.extend(
            [
                "",
                "=" * 60,
                f"OVERALL STATUS: {self.status}",
                "=" * 60,
            ]
        )

        if self.failures:
            lines.append("")
            lines.append("HALTED GATES (require investigation):")
            for gate in self.failures:
                lines.append(f"  - {gate.name}: {gate.recommendation}")

        return "\n".join(lines)


# =============================================================================
# DRY Helper: Centralized CV Metric Computation
# =============================================================================


def _clone_model(model: Any) -> Any:
    """A fresh copy of the model for one fit; the caller's object is never fitted.

    Through 2.4.1 an object that ``sklearn.base.clone`` refused was returned
    itself, so one instance was fitted on the real target and on every shuffle.
    """
    return fresh_copy(model)


def _compute_cv_mae(
    model: SupportsFitPredict,
    X: np.ndarray,
    y: np.ndarray,
    n_cv_splits: int = 3,
    extra_gap: int = 0,
    return_errors: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Compute out-of-sample MAE using walk-forward CV.

    Centralized CV computation to avoid duplication across gate functions.
    Clones model per fold to prevent state contamination from warm-start
    or incremental learning algorithms.

    Parameters
    ----------
    model : SupportsFitPredict
        Model with fit(X, y) and predict(X) methods.
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target array.
    n_cv_splits : int, default=3
        Number of walk-forward splits.
    extra_gap : int, default=0
        Extra gap between train and test (in addition to horizon).
    return_errors : bool, default=False
        If True, return (mae, errors_array) instead of just mae.

    Returns
    -------
    mae : float
        Mean absolute error across all folds.
    errors : np.ndarray, optional
        Raw absolute errors (only if return_errors=True).
    """

    n = len(y)
    cv = WalkForwardCV(
        n_splits=n_cv_splits,
        window_type="expanding",
        extra_gap=extra_gap,
        test_size=max(1, n // (n_cv_splits + 1)),
    )

    all_errors: list[float] = []
    for train_idx, test_idx in cv.split(X, y):
        fold_model = _clone_model(model)
        fold_model.fit(X[train_idx], y[train_idx])
        preds = np.asarray(fold_model.predict(X[test_idx]))
        errors = np.abs(y[test_idx] - preds)
        all_errors.extend(errors.tolist())

    errors_arr = np.array(all_errors) if all_errors else np.array([])
    mae = float(np.mean(errors_arr)) if len(errors_arr) > 0 else 0.0

    if return_errors:
        return mae, errors_arr
    return mae


def _require_finite_mae(mae: float, target: str = "target") -> None:
    """Raise if the model's predictions left no finite error to judge."""
    if not math.isfinite(mae):
        raise ValueError(
            f"The model's out-of-sample MAE is {mae}: it returned non-finite predictions "
            f"on at least one fold of the {target}. Check that the model fits before "
            "running the gate."
        )


# =============================================================================
# The shuffled-target signal test and its result
# =============================================================================

_SIGNAL_PRESENT = (
    "Signal present: the model predicts out of sample better than it does when the target "
    "is shuffled. A model that works does this; by itself it is not evidence of leakage. "
    "Next, check that the signal is plausible: gate_suspicious_improvement against "
    "persistence, and gate_synthetic_ar1."
)
_NO_SIGNAL = (
    "No detectable signal: the model predicts no better than it does when the target is "
    "shuffled. Check the features and the horizon."
)


@dataclass(frozen=True, slots=True, eq=False)
class SignalTestResult:
    """
    Result of the shuffled-target signal test, :func:`predictive_signal_test`.

    The test asks one question: does the model predict out of sample better than it
    does when the target is shuffled? The answer is ``has_signal``. It is a finding
    about the model, not a verdict on it: a model that works has signal, and so does a
    model that sees the future.

    Attributes
    ----------
    has_signal : bool
        True when the test found signal: ``pvalue < alpha`` for
        ``method="permutation"``, ``improvement_ratio > threshold`` for
        ``method="effect_size"``.
    pvalue : float
        Permutation p-value, ``(1 + k) / (1 + n_shuffles)``, where ``k`` counts the
        shuffles on which the model did at least as well as on the real target
        (Phipson & Smyth 2010). Computed for both methods.
    improvement_ratio : float
        ``1 - mae_model / mae_shuffled``.
    mae_model : float
        Out-of-sample MAE on the real target.
    mae_shuffled : float
        Mean out-of-sample MAE over the shuffled targets.
    method : str
        ``"permutation"`` or ``"effect_size"``: the rule that decided ``has_signal``.
    alpha : float
        Significance level of the permutation rule.
    threshold : float
        Improvement the effect-size rule requires.
    n_shuffles : int
        Number of shuffled targets used.
    details : dict
        Every other quantity: the MAE of each shuffle, the block size, the settings,
        and the bootstrap interval when one was asked for.

    See Also
    --------
    predictive_signal_test : Runs the test.

    Notes
    -----
    .. versionadded:: 2.5.0
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    has_signal: bool
    pvalue: float
    improvement_ratio: float
    mae_model: float
    mae_shuffled: float
    method: str
    alpha: float
    threshold: float
    n_shuffles: int
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def interpretation(self) -> str:
        """What the finding means and what to check next, in one or two sentences."""
        return _SIGNAL_PRESENT if self.has_signal else _NO_SIGNAL

    def _evidence(self) -> str:
        """The numbers behind ``has_signal``, for a gate message."""
        if self.method == "permutation":
            relation = "<" if self.has_signal else ">="
            return f"p={self.pvalue:.4f} {relation} α={self.alpha}"
        relation = ">" if self.has_signal else "<="
        return f"improvement {self.improvement_ratio:.1%} {relation} {self.threshold:.1%}"

    def to_gate(self, on_signal: Literal["pass", "halt"] = "pass") -> GateResult:
        """
        Turn the finding into a gate result, for a report.

        Parameters
        ----------
        on_signal : {"pass", "halt"}, default="pass"
            What signal means for the report.

            - ``"pass"``: the gate ``predictive_signal`` is PASS when the model has
              signal and WARN when it has none. A report then says HALT only when a
              gate found something wrong.
            - ``"halt"``: the gate ``signal_verification`` is HALT when the model has
              signal and PASS when it has none, as :func:`gate_signal_verification`
              returns it.

        Returns
        -------
        GateResult
            ``metric_value`` and ``threshold`` hold the p-value and ``alpha`` for the
            permutation rule, the improvement ratio and ``threshold`` otherwise.

        Raises
        ------
        ValueError
            If ``on_signal`` is neither ``"pass"`` nor ``"halt"``.

        Notes
        -----
        No signal is WARN, not HALT, under ``"pass"``: a test with few shuffles or
        little data can miss signal that is there, and a model without signal is of
        no use but leaks nothing.
        """
        check_option("on_signal", on_signal, ("pass", "halt"))
        if self.method == "permutation":
            metric_value, threshold = self.pvalue, self.alpha
        else:
            metric_value, threshold = self.improvement_ratio, self.threshold
        details = dict(self.details)

        if on_signal == "halt":
            return self._to_halting_gate(metric_value, threshold, details)
        return GateResult(
            name="predictive_signal",
            status=GateStatus.PASS if self.has_signal else GateStatus.WARN,
            message=(
                f"Signal present ({self._evidence()})"
                if self.has_signal
                else f"No detectable signal ({self._evidence()})"
            ),
            metric_value=metric_value,
            threshold=threshold,
            details=details,
            recommendation=self.interpretation,
        )

    def _to_halting_gate(
        self, metric_value: float, threshold: float, details: dict[str, Any]
    ) -> GateResult:
        """The gate ``signal_verification``: HALT on signal, PASS without (ADR 0003, decision 6)."""
        if self.method == "permutation":
            message = (
                f"Permutation test: p={self.pvalue:.4f} < α={self.alpha} (model has signal)"
                if self.has_signal
                else f"Permutation test: p={self.pvalue:.4f} >= α={self.alpha} "
                "(no significant signal)"
            )
        else:
            message = (
                f"Model beats shuffled by {self.improvement_ratio:.1%} (has signal)"
                if self.has_signal
                else f"Model improvement {self.improvement_ratio:.1%} shows no significant signal"
            )
        recommendation = (
            "Model has predictive signal. Investigate source: "
            "legitimate temporal patterns (expected for AR models) "
            "OR data leakage (check feature engineering)."
            if self.has_signal
            else "Model shows no predictive signal. Check feature relevance."
        )
        return GateResult(
            name="signal_verification",
            status=GateStatus.HALT if self.has_signal else GateStatus.PASS,
            message=message,
            metric_value=metric_value,
            threshold=threshold,
            details=details,
            recommendation=recommendation,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)


# =============================================================================
# Stage 1: External Validation Gates
# =============================================================================


def _shuffled_target_test(
    model: SupportsFitPredict,
    X: ArrayLike,
    y: ArrayLike,
    *,
    n_shuffles: int | None,
    threshold: float,
    n_cv_splits: int,
    permutation: str,
    block_size: int | str,
    random_state: np.random.Generator | int | None,
    method: str,
    alpha: float,
    strict: bool,
    bootstrap_ci: bool,
    n_bootstrap: int,
    bootstrap_alpha: float,
    bootstrap_block_length: int | Literal["auto", "politis_white"],
    block_name: str,
    seed_name: str,
) -> SignalTestResult:
    """
    Run the shuffled-target test of the two public functions that call it.

    ``block_name`` and ``seed_name`` are the caller's names of ``block_size`` and
    ``random_state``, which the messages show.
    """
    X = np.asarray(X)
    y = np.asarray(y)

    # Validate method parameter
    check_option("method", method, ("effect_size", "permutation"))

    # The gate HALTs when p < alpha, and no p-value is 0 or below
    if method == "permutation" and not alpha > 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    require_not_nan(threshold=threshold)

    require_finite(X=X, y=y)

    # Validate shapes
    if X.shape[0] != len(y):
        raise ValueError(
            f"X and y must have same number of samples. "
            f"Got X.shape[0]={X.shape[0]}, len(y)={len(y)}"
        )

    check_option("permutation", permutation, ("iid", "block"))
    check_option_or(block_name, block_size, ("auto",), "an integer", _INTEGER)
    check_option_or(
        "bootstrap_block_length",
        bootstrap_block_length,
        ("auto", "politis_white"),
        "an integer",
        _INTEGER,
    )

    # Set default n_shuffles based on method
    if n_shuffles is None:
        if method == "effect_size":
            n_shuffles = 5  # Fast heuristic
        else:  # permutation
            n_shuffles = 100  # Statistically rigorous

    # Handle strict mode: override n_shuffles for adequate statistical power
    effective_n_shuffles = n_shuffles
    if strict and method == "permutation":
        effective_n_shuffles = max(n_shuffles, 199)  # p-value resolution of 0.005
    if method == "permutation" and 1 / (effective_n_shuffles + 1) >= alpha:
        # The gate HALTs when p < alpha, and the smallest p-value is 1 / (n_shuffles + 1)
        smallest_n = math.floor(1 / alpha)
        if 1 / (smallest_n + 1) >= alpha:  # 1 / alpha was rounded down
            smallest_n += 1
        warnings.warn(
            f"n_shuffles={effective_n_shuffles} gives the permutation test limited statistical "
            f"power: it can never HALT at alpha={alpha}. The smallest achievable p-value is "
            f"1/{effective_n_shuffles + 1} ≈ {1 / (effective_n_shuffles + 1):.3f}, and HALT needs "
            f"p < alpha. Use n_shuffles >= {smallest_n}. See Phipson & Smyth (2010).",
            UserWarning,
            stacklevel=find_stack_level(),
        )

    n = len(y)
    rng = generator(random_state, seed_name)

    # Compute block size for block permutation
    if permutation == "block":
        if block_size == "auto":
            # The order n^(1/3) of the block bootstrap (Kunsch 1989), with the constant 1
            computed_block_size = max(1, int(round(n ** (1 / 3))))
        else:
            computed_block_size = int(block_size)
            if computed_block_size < 1:
                raise ValueError(f"{block_name} must be >= 1, got {block_size}")
    else:
        computed_block_size = 1  # Not used for IID

    def block_permute(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        Block permutation: shuffle blocks to preserve local autocorrelation.

        [T1] Per Kunsch (1989): dividing data into non-overlapping blocks
        and permuting blocks preserves within-block dependence structure.
        """
        n_arr = len(arr)
        n_blocks = max(1, n_arr // computed_block_size)

        # Create block indices
        block_indices = []
        for i in range(n_blocks):
            start = i * computed_block_size
            end = min((i + 1) * computed_block_size, n_arr)
            block_indices.append(list(range(start, end)))

        # Handle remainder
        remainder_start = n_blocks * computed_block_size
        if remainder_start < n_arr:
            block_indices.append(list(range(remainder_start, n_arr)))

        # Shuffle block order
        rng.shuffle(block_indices)

        # Reconstruct permuted array
        permuted_indices = [idx for block in block_indices for idx in block]
        return arr[permuted_indices]

    # Compute out-of-sample MAE on real target using DRY helper
    result = _compute_cv_mae(model, X, y, n_cv_splits=n_cv_splits, return_errors=True)
    mae_real, errors_real = result  # type: ignore[misc]
    _require_finite_mae(mae_real)

    # Compute out-of-sample MAE on shuffled targets
    shuffled_maes: list[float] = []
    for _ in range(effective_n_shuffles):
        # Apply permutation strategy
        y_shuffled = block_permute(y, rng) if permutation == "block" else rng.permutation(y)

        # Use DRY helper (model cloning happens inside)
        shuffle_model = _clone_model(model)
        mae_shuffled = cast(
            float,
            _compute_cv_mae(shuffle_model, X, y_shuffled, n_cv_splits=n_cv_splits),
        )
        # A NaN compares as "worse than the model", and would count as evidence of signal
        _require_finite_mae(mae_shuffled, "shuffled target")
        shuffled_maes.append(mae_shuffled)

    mae_shuffled_avg = float(np.mean(shuffled_maes))

    # Improvement ratio: positive = model beats shuffled (suspicious)
    if mae_shuffled_avg > 0:
        improvement_ratio = 1 - (mae_real / mae_shuffled_avg)
    else:
        warnings.warn(
            "Shuffled target MAE is zero - model achieves perfect predictions on shuffled data. "
            "This is highly unusual and indicates a degenerate case. "
            "improvement_ratio will be 0.0 (cannot compute meaningful comparison). "
            "Check: (1) constant target values, (2) data preprocessing issues, "
            "(3) model memorization.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        improvement_ratio = 0.0

    # Compute p-value for permutation test mode
    # Per Phipson & Smyth (2010): p = (1 + count(shuffled <= observed)) / (1 + n)
    # A lower model MAE = better, so we count shuffled MAEs that are <= model MAE
    # (i.e., how often shuffled model does at least as well as real model)
    n_shuffled_at_least_as_good = sum(1 for s_mae in shuffled_maes if s_mae <= mae_real)
    pvalue = (1 + n_shuffled_at_least_as_good) / (1 + effective_n_shuffles)

    if method == "permutation":
        has_signal = pvalue < alpha  # the model reliably beats the shuffled targets
    else:
        has_signal = improvement_ratio > threshold

    details = {
        "signal_detected": has_signal,
        "interpretation": _SIGNAL_PRESENT if has_signal else _NO_SIGNAL,
        "mae_real": mae_real,
        "mae_shuffled_avg": mae_shuffled_avg,
        "mae_shuffled_all": shuffled_maes,
        "improvement_ratio": improvement_ratio,
        "pvalue": pvalue,
        "method": method,
        "n_shuffles": n_shuffles,
        "n_shuffles_effective": effective_n_shuffles,
        "strict": strict,
        "min_pvalue": 1 / (effective_n_shuffles + 1),
        "n_cv_splits": n_cv_splits,
        "evaluation_method": "walk_forward_cv",
        "permutation": permutation,
        "block_length": computed_block_size if permutation == "block" else None,
        # The old key beside the canon's, until 3.0.0 (ADR 0003, decision 4)
        "block_size": computed_block_size if permutation == "block" else None,
    }

    # Compute bootstrap CI for MAE if requested
    if bootstrap_ci and len(errors_real) >= 2:
        from temporalcv.inference.block_bootstrap_ci import bootstrap_ci_mae

        ci_result = bootstrap_ci_mae(
            errors_real,
            n_bootstrap=n_bootstrap,
            block_length=bootstrap_block_length,
            alpha=bootstrap_alpha,
            rng=next_stage_seed(random_state, rng),
        )
        details.update(
            {
                "ci_lower": ci_result.ci_lower,
                "ci_upper": ci_result.ci_upper,
                "ci_alpha": ci_result.alpha,
                "bootstrap_std": ci_result.std_error,
                "n_bootstrap": ci_result.n_bootstrap,
                "bootstrap_block_length": ci_result.block_length,
            }
        )

    return SignalTestResult(
        has_signal=has_signal,
        pvalue=pvalue,
        improvement_ratio=improvement_ratio,
        mae_model=mae_real,
        mae_shuffled=mae_shuffled_avg,
        method=method,
        alpha=alpha,
        threshold=threshold,
        n_shuffles=effective_n_shuffles,
        details=details,
    )


def gate_signal_verification(
    model: SupportsFitPredict,
    X: ArrayLike,
    y: ArrayLike,
    n_shuffles: int | None = None,
    threshold: float = 0.05,
    n_cv_splits: int = 3,
    permutation: Literal["iid", "block"] = "block",
    block_size: int | Literal["auto"] = "auto",
    random_state: int | None = None,
    *,
    method: Literal["effect_size", "permutation"] = "permutation",
    alpha: float = 0.05,
    strict: bool = False,
    bootstrap_ci: bool = False,
    n_bootstrap: int = 100,
    bootstrap_alpha: float = 0.05,
    bootstrap_block_length: int | Literal["auto", "politis_white"] = "auto",
) -> GateResult:
    """
    Signal verification test: confirm model has predictive power.

    .. deprecated:: 2.6.0
       ``gate_signal_verification`` is removed in temporalcv 3.0.0 (ADR 0003,
       decision 6). ``predictive_signal_test(model, X, y).to_gate(on_signal="halt")``
       returns the same gate; ``.to_gate()`` returns one that passes when the model
       has signal. Pass the other arguments to :func:`predictive_signal_test` by
       keyword. Until then this function warns with ``FutureWarning``, and its
       results do not change.

    Tests whether a model significantly outperforms a shuffled-target
    baseline. HALT indicates the model has learned signal — this could
    be legitimate temporal patterns OR data leakage.

    Interpretation:
    - HALT: Model has signal → expected of a model that works; find its source
    - PASS: Model has no detectable signal → concerning (learned nothing)

    The gate returns no other status. It cannot tell legitimate signal from leakage:
    compare with persistence (``gate_suspicious_improvement``) for that.

    This gate is a diagnostic, not a stop condition: in a report, its HALT makes the
    report HALT for a model that works. :func:`predictive_signal_test` runs the same
    test and returns the finding as ``has_signal``; its ``to_gate()`` gives a gate
    that is PASS when the model has signal.

    Parameters
    ----------
    model : SupportsFitPredict
        Model with fit(X, y) and predict(X) methods
    X : array-like of shape (n_samples, n_features)
        Feature matrix
    y : array-like of shape (n_samples,)
        Target vector
    n_shuffles : int, optional
        Number of shuffled targets to generate. Defaults depend on ``method``:

        - ``method="effect_size"``: default=5 (fast heuristic)
        - ``method="permutation"``: default=100 (statistically rigorous)

        **Power analysis** [T1]: With n permutations, the minimum achievable
        p-value is 1/(n+1), and the gate HALTs when p < ``alpha``. For alpha = 0.05,
        use n >= 20. For alpha = 0.01, use n >= 100. With fewer, the permutation test
        can never HALT, and the gate warns. See Phipson & Smyth (2010).
    threshold : float, default=0.05
        Maximum allowed improvement ratio over shuffled baseline.
        Only used when ``method="effect_size"``.
    n_cv_splits : int, default=3
        Number of walk-forward CV splits for out-of-sample evaluation.
        Uses expanding window CV to ensure proper temporal evaluation.
    permutation : {"iid", "block"}, default="block"
        Permutation strategy for null hypothesis:

        - "iid": Standard random permutation
        - "block": Block permutation that preserves local autocorrelation, as the
          blocks of the block bootstrap do [T1] (Kunsch 1989, Politis & Romano 1994)
    block_size : int or "auto", default="auto"
        Block size for block permutation. "auto" is ``n ** (1/3)`` rounded: the order of
        the block bootstrap's length (Kunsch 1989), with the constant 1, a convention [T3].
        Ignored if permutation="iid".
    random_state : int, optional
        Random seed for reproducibility
    method : {"effect_size", "permutation"}, default="permutation"
        Statistical method for decision:

        - "effect_size": Compare improvement ratio to threshold (fast, heuristic).
          HALT if model_mae < shuffled_mae * (1 - threshold). Default n_shuffles=5.
        - "permutation": True permutation test with p-value (rigorous).
          HALT if p-value < alpha. Default n_shuffles=100. Per Phipson & Smyth (2010),
          p-value = (1 + count(shuffled_mae <= model_mae)) / (1 + n_shuffles).
    alpha : float, default=0.05
        Significance level for permutation test. Only used when ``method="permutation"``.
    strict : bool, default=False
        If True and method="permutation", override n_shuffles to max(n_shuffles, 199)
        for p-value resolution of 0.005. Recommended for publication.
    bootstrap_ci : bool, default=False
        If True, compute block bootstrap confidence interval for MAE.
        Results added to details dict as ci_lower, ci_upper, etc.
    n_bootstrap : int, default=100
        Number of bootstrap replications for CI.
    bootstrap_alpha : float, default=0.05
        Significance level for CI (1 - alpha CI).
    bootstrap_block_length : int, "auto" or "politis_white", default="auto"
        Block length for bootstrap, as in ``bootstrap_ci_mae``. "auto" is
        ``floor(n ** (1/3))``: the order of the optimal length (Kunsch 1989), with the
        constant 1, a convention [T3] that is too short for persistent errors.
        "politis_white" estimates the length from the absolute errors (Politis & White
        2004).

    Returns
    -------
    GateResult
        HALT if model significantly beats shuffled baseline (has signal).
        ``details["signal_detected"]`` is that finding as a boolean, and
        ``details["interpretation"]`` says what it means and what to check next.

    Notes
    -----
    .. versionchanged:: 2.5.0
       ``details`` gained ``signal_detected`` and ``interpretation``. The statuses,
       the messages and every other key are unchanged.

    **Signal Verification vs Leakage Detection**:

    This gate answers: "Does my model have predictive signal?" A HALT result
    means yes — but signal can come from legitimate temporal patterns OR
    data leakage. Use this as a diagnostic:

    - **HALT → Investigate**: Confirm signal is legitimate (e.g., AR model
      with proper lagged features) or identify leakage source
    - **PASS → Concerning**: Model learned nothing from features

    For legitimate temporal models (e.g., AR with proper lagged features),
    HALT is expected and confirms the gate is working correctly.

    **Method Selection Guide**:

    - Use ``method="permutation"`` (default) for rigorous statistical testing.
      The p-value answers: "What's the probability of seeing this result by chance?"
    - Use ``method="effect_size"`` for quick sanity checks during development.
      The effect size answers: "How much better is the model than shuffled?"

    Uses WalkForwardCV internally to compute out-of-sample MAE, avoiding
    the bias of in-sample evaluation that could mask or exaggerate leakage.

    The block permutation (default) preserves local autocorrelation structure
    per Kunsch (1989). Both schemes are valid on a persistent target, and
    conservative: where the features carry no information about the target,
    neither HALTs more often than ``alpha``. In the 2026-12-08 audit
    (cross-audit synthesis, E6: n = 200, ``Ridge``, an AR(1) target with
    coefficient up to 0.95, 1,000 replications a cell) no such cell exceeded
    the exact level, 0.0495, by more than 1.3 standard errors; under
    persistence the mean p-value was 0.70 to 0.92 and the HALT rate fell to
    1.5%. Persistence of the target is therefore not a source of false
    positives under either scheme. A HALT on honest lagged features is not a
    false positive either: lags carry signal, and the gate reports signal
    (there they HALTed in 91.5% to 100% of runs at a coefficient of 0.5 or
    more).

    Models are cloned for each shuffle to prevent state leakage from
    warm-start or incremental learning algorithms.

    Complexity: O(n_shuffles × n_cv_splits × model_fit_time)

    References
    ----------
    [T1] Kunsch, H.R. (1989). The Jackknife and the Bootstrap for General
         Stationary Observations. Annals of Statistics, 17(3), 1217-1241.
    [T1] Politis, D.N. & Romano, J.P. (1994). The Stationary Bootstrap.
         JASA, 89(428), 1303-1313.
    [T1] Phipson, B. & Smyth, G.K. (2010). Permutation P-values Should Never
         Be Zero: Calculating Exact P-values When Permutations Are Randomly
         Drawn. Statistical Applications in Genetics and Molecular Biology,
         9(1), Article 39. https://doi.org/10.2202/1544-6115.1585

    Examples
    --------
    Build an AR(1) series with a lag-1 feature so the model has genuine signal:

    >>> import warnings
    >>> import numpy as np
    >>> from sklearn.linear_model import Ridge
    >>> rng = np.random.default_rng(0)
    >>> series = np.zeros(300)
    >>> for t in range(1, 300):
    ...     series[t] = 0.7 * series[t - 1] + rng.standard_normal()
    >>> X = series[:-1].reshape(-1, 1)
    >>> y = series[1:]
    >>> model = Ridge()

    The gate warns, and the replacement returns the same gate:

    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     old = gate_signal_verification(model, X, y, n_shuffles=99, random_state=0)
    >>> [w.category.__name__ for w in caught]
    ['FutureWarning']
    >>> new = predictive_signal_test(model, X, y, n_shuffles=99, rng=0)
    >>> new.to_gate(on_signal="halt").to_dict() == old.to_dict()
    True
    >>> old.status.name, new.to_gate().status.name
    ('HALT', 'PASS')

    HALT means that the model has signal, legitimate or leaked; ``to_gate()`` reports
    the same finding as PASS, and WARN when the model has none.

    See Also
    --------
    predictive_signal_test : The same test, returning ``has_signal`` and not a status.
    gate_synthetic_ar1 : Test against theoretical AR(1) bounds.
    gate_suspicious_improvement : Check for implausible improvement ratios.
    WalkForwardCV : The CV strategy used internally.
    """
    warnings.warn(
        "gate_signal_verification is deprecated and will be removed in temporalcv 3.0.0. "
        'predictive_signal_test(model, X, y).to_gate(on_signal="halt") returns the same '
        "gate; .to_gate() returns one that passes when the model has signal.",
        FutureWarning,
        stacklevel=find_stack_level(),
    )
    return _shuffled_target_test(
        model,
        X,
        y,
        n_shuffles=n_shuffles,
        threshold=threshold,
        n_cv_splits=n_cv_splits,
        permutation=permutation,
        block_size=block_size,
        random_state=random_state,
        method=method,
        alpha=alpha,
        strict=strict,
        bootstrap_ci=bootstrap_ci,
        n_bootstrap=n_bootstrap,
        bootstrap_alpha=bootstrap_alpha,
        bootstrap_block_length=bootstrap_block_length,
        block_name="block_size",
        seed_name="random_state",
    ).to_gate(on_signal="halt")


@renamed_keywords(block_size="block_length", random_state="rng")
def predictive_signal_test(
    model: SupportsFitPredict,
    X: ArrayLike,
    y: ArrayLike,
    *,
    n_shuffles: int | None = None,
    threshold: float = 0.05,
    n_cv_splits: int = 3,
    permutation: Literal["iid", "block"] = "block",
    block_length: int | Literal["auto"] = "auto",
    rng: np.random.Generator | int | None = None,
    method: Literal["effect_size", "permutation"] = "permutation",
    alpha: float = 0.05,
    strict: bool = False,
    bootstrap_ci: bool = False,
    n_bootstrap: int = 100,
    bootstrap_alpha: float = 0.05,
    bootstrap_block_length: int | Literal["auto", "politis_white"] = "auto",
) -> SignalTestResult:
    """
    Shuffled-target signal test: does the model predict better than on a shuffled target?

    The model is scored out of sample by walk-forward cross-validation, once on the
    target and once on each of ``n_shuffles`` shuffled copies of it. If it does
    reliably better on the real target, it has signal.

    This is the test inside :func:`gate_signal_verification`, deprecated since 2.6.0,
    with the same arguments and the same numbers. That gate reports signal as HALT;
    this function reports it as ``has_signal`` and leaves the meaning to the caller.
    Signal is expected of a model that works, and a model that sees the future has it
    too: the test cannot tell the two apart. Compare with persistence
    (``gate_suspicious_improvement``) for that.

    Parameters
    ----------
    model : SupportsFitPredict
        Model with ``fit(X, y)`` and ``predict(X)``. Each fit uses a fresh copy; the
        object passed in is not fitted.
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Target vector.
    n_shuffles : int, optional
        Number of shuffled targets. Default 100 for ``method="permutation"`` and 5
        for ``method="effect_size"``. The smallest p-value is ``1 / (n_shuffles + 1)``,
        so ``alpha=0.05`` needs at least 20 shuffles (Phipson & Smyth 2010); with
        fewer, the test warns that it cannot find signal.
    threshold : float, default=0.05
        Improvement over the shuffled targets that ``method="effect_size"`` requires.
    n_cv_splits : int, default=3
        Number of expanding walk-forward splits.
    permutation : {"iid", "block"}, default="block"
        How the target is shuffled. ``"block"`` permutes blocks of consecutive rows,
        which keeps the dependence inside a block (Künsch 1989). ``"iid"`` permutes
        single rows.
    block_length : int or "auto", default="auto"
        Rows per block for ``permutation="block"``; ``"auto"`` is ``n ** (1/3)``,
        rounded.
    rng : numpy.random.Generator, int or None, optional
        Seed of the shuffles and, with ``bootstrap_ci``, of the bootstrap. An int seeds each
        afresh, as ``random_state`` did; a Generator is drawn from by both in turn, and
        advances; None draws new numbers.
    method : {"effect_size", "permutation"}, default="permutation"
        The rule for ``has_signal``: ``pvalue < alpha`` for ``"permutation"``,
        ``improvement_ratio > threshold`` for ``"effect_size"``.
    alpha : float, default=0.05
        Significance level of the permutation rule.
    strict : bool, default=False
        With ``method="permutation"``, use at least 199 shuffles.
    bootstrap_ci : bool, default=False
        Add a block-bootstrap confidence interval for the model's MAE to ``details``.
    n_bootstrap : int, default=100
        Bootstrap replications for that interval.
    bootstrap_alpha : float, default=0.05
        One minus its confidence level.
    bootstrap_block_length : int, "auto" or "politis_white", default="auto"
        Its block length; ``"auto"`` is ``floor(n ** (1/3))``, and ``"politis_white"``
        estimates it from the absolute errors (``bootstrap_ci_mae``).

    Returns
    -------
    SignalTestResult
        ``has_signal``, the p-value, the improvement ratio, both MAEs and the
        details. ``result.to_gate()`` turns it into a gate result for ``run_gates``.

    Raises
    ------
    ValueError
        If an option is not one of its accepted values, if ``X`` and ``y`` differ in
        length or hold non-finite values, if ``alpha`` is not positive, or if the
        model returns non-finite predictions.
    TypeError
        If the model can be neither cloned nor deep-copied.

    See Also
    --------
    SignalTestResult.to_gate : The finding as a gate, for a report.
    gate_suspicious_improvement : Is the gain over a baseline plausible?
    run_gates : Aggregates gate results into a report.

    Notes
    -----
    .. versionadded:: 2.5.0

    References
    ----------
    Künsch, H.R. (1989). The Jackknife and the Bootstrap for General Stationary
    Observations. Annals of Statistics, 17(3), 1217-1241.

    Phipson, B. & Smyth, G.K. (2010). Permutation P-values Should Never Be Zero.
    Statistical Applications in Genetics and Molecular Biology, 9(1), Article 39.

    Examples
    --------
    An AR(1) series and its first lag as the feature, so the model has signal:

    >>> import numpy as np
    >>> from sklearn.linear_model import Ridge
    >>> from temporalcv.gates import predictive_signal_test, run_gates
    >>> rng = np.random.default_rng(0)
    >>> series = np.zeros(300)
    >>> for t in range(1, 300):
    ...     series[t] = 0.7 * series[t - 1] + rng.standard_normal()
    >>> X, y = series[:-1].reshape(-1, 1), series[1:]
    >>> result = predictive_signal_test(Ridge(), X, y, n_shuffles=99, rng=0)
    >>> result.has_signal
    True
    >>> result.pvalue
    0.01

    In a report, signal is a pass:

    >>> run_gates([result.to_gate()]).status
    'PASS'
    >>> result.to_gate(on_signal="halt").status.name
    'HALT'
    """
    return _shuffled_target_test(
        model,
        X,
        y,
        n_shuffles=n_shuffles,
        threshold=threshold,
        n_cv_splits=n_cv_splits,
        permutation=permutation,
        block_size=block_length,
        random_state=rng,
        method=method,
        alpha=alpha,
        strict=strict,
        bootstrap_ci=bootstrap_ci,
        n_bootstrap=n_bootstrap,
        bootstrap_alpha=bootstrap_alpha,
        bootstrap_block_length=bootstrap_block_length,
        block_name="block_length",
        seed_name="rng",
    )


@renamed_keywords(random_state="rng")
@keyword_only_after(1)
def gate_synthetic_ar1(
    model: SupportsFitPredict,
    phi: float = 0.95,
    sigma: float = 1.0,
    n_samples: int = 500,
    n_lags: int = 5,
    tolerance: float = 1.5,
    n_cv_splits: int = 3,
    rng: np.random.Generator | int | None = None,
    *,
    bootstrap_ci: bool = False,
    n_bootstrap: int = 100,
    bootstrap_alpha: float = 0.05,
    bootstrap_block_length: int | Literal["auto", "politis_white"] = "auto",
) -> GateResult:
    """
    Synthetic AR(1) test: theoretical bound verification.

    Test model on synthetic AR(1) process where optimal forecast is
    phi * y_{t-1}. Model MAE should not significantly beat theoretical optimum.

    For AR(1): y_t = phi * y_{t-1} + sigma * epsilon_t

    Theoretical optimal 1-step MAE = sigma * sqrt(2/pi) ≈ 0.798 * sigma

    Parameters
    ----------
    model : SupportsFitPredict
        Model with fit(X, y) and predict(X) methods
    phi : float, default=0.95
        AR(1) coefficient (persistence parameter). Must be in (-1, 1) for
        stationarity.
    sigma : float, default=1.0
        Innovation standard deviation
    n_samples : int, default=500
        Number of samples to generate. Must be > n_lags.
    n_lags : int, default=5
        Number of lagged features to create
    tolerance : float, default=1.5
        How much better model can be than theoretical optimum.
        ratio < 1/tolerance triggers HALT.
    n_cv_splits : int, default=3
        Number of walk-forward CV splits for out-of-sample evaluation.
    rng : numpy.random.Generator, int or None, optional
        Seed of the synthetic series and, with ``bootstrap_ci``, of the bootstrap. An int
        seeds each afresh, as ``random_state`` did; a Generator is drawn from by both in turn,
        and advances; None draws new numbers.
    bootstrap_ci : bool, default=False
        If True, compute block bootstrap confidence interval for MAE.
        Results added to details dict as ci_lower, ci_upper, etc.
    n_bootstrap : int, default=100
        Number of bootstrap replications for CI.
    bootstrap_alpha : float, default=0.05
        Significance level for CI (1 - alpha CI).
    bootstrap_block_length : int, "auto" or "politis_white", default="auto"
        Block length for bootstrap, as in ``bootstrap_ci_mae``. "auto" is
        ``floor(n ** (1/3))``: the order of the optimal length (Kunsch 1989), with the
        constant 1, a convention [T3] that is too short for persistent errors.
        "politis_white" estimates the length from the absolute errors (Politis & White
        2004).

    Returns
    -------
    GateResult
        HALT if model beats theoretical bound by too much

    Raises
    ------
    ValueError
        If phi is not in (-1, 1) (non-stationary) or n_samples <= n_lags.

    Notes
    -----
    If a model significantly beats the theoretical optimum on AR(1) data,
    it's likely exploiting lookahead bias or has implementation bugs.

    Uses WalkForwardCV internally to compute out-of-sample MAE, avoiding
    in-sample evaluation bias.

    Complexity: O(n_cv_splits × model_fit_time)

    See Also
    --------
    predictive_signal_test : Does the model beat a shuffled target?
    gate_theoretical_bounds : Test against an autoregression fitted to real data.
    """
    require_finite(sigma=sigma)
    require_not_nan(tolerance=tolerance)

    # Validate phi for stationarity
    check_option_or(
        "bootstrap_block_length",
        bootstrap_block_length,
        ("auto", "politis_white"),
        "an integer",
        _INTEGER,
    )
    if not (-1 < phi < 1):
        raise ValueError(
            f"phi must be in (-1, 1) for stationarity. Got phi={phi}. "
            f"Values outside this range produce non-stationary or explosive series."
        )

    # Validate n_samples > n_lags
    if n_samples <= n_lags:
        raise ValueError(
            f"n_samples must be > n_lags to have data for prediction. "
            f"Got n_samples={n_samples}, n_lags={n_lags}."
        )

    stream = generator(rng)

    # Generate AR(1) process
    y_full = np.zeros(n_samples + n_lags)
    y_full[0] = stream.normal(0, sigma / np.sqrt(1 - phi**2))  # Stationary initialization

    for t in range(1, len(y_full)):
        y_full[t] = phi * y_full[t - 1] + sigma * stream.normal()

    # Create lagged features (proper temporal alignment)
    y = y_full[n_lags:]  # Target: y_t
    X = np.column_stack([y_full[n_lags - lag : -lag] for lag in range(1, n_lags + 1)])

    len(y)

    # Compute out-of-sample MAE using DRY helper
    result = _compute_cv_mae(model, X, y, n_cv_splits=n_cv_splits, return_errors=True)
    model_mae, errors_arr = result  # type: ignore[misc]
    _require_finite_mae(model_mae)

    # Theoretical optimal MAE for AR(1) 1-step forecast
    # Optimal predictor is phi * y_{t-1}, error is sigma * epsilon
    # MAE of N(0, sigma) = sigma * sqrt(2/pi)
    theoretical_mae = sigma * np.sqrt(2 / np.pi)

    ratio = model_mae / theoretical_mae

    details = {
        "model_mae": model_mae,
        "theoretical_mae": theoretical_mae,
        "phi": phi,
        "sigma": sigma,
        "n_samples": n_samples,
        "n_lags": n_lags,
        "n_cv_splits": n_cv_splits,
        "evaluation_method": "walk_forward_cv",
    }

    # Compute bootstrap CI for MAE if requested
    if bootstrap_ci and len(errors_arr) >= 2:
        from temporalcv.inference.block_bootstrap_ci import bootstrap_ci_mae

        ci_result = bootstrap_ci_mae(
            errors_arr,
            n_bootstrap=n_bootstrap,
            block_length=bootstrap_block_length,
            alpha=bootstrap_alpha,
            rng=next_stage_seed(rng, stream),
        )
        details.update(
            {
                "ci_lower": ci_result.ci_lower,
                "ci_upper": ci_result.ci_upper,
                "ci_alpha": ci_result.alpha,
                "bootstrap_std": ci_result.std_error,
                "n_bootstrap": ci_result.n_bootstrap,
                "bootstrap_block_length": ci_result.block_length,
            }
        )

    if ratio < 1 / tolerance:
        return GateResult(
            name="synthetic_ar1",
            status=GateStatus.HALT,
            message=f"Model MAE {model_mae:.4f} << theoretical {theoretical_mae:.4f} (ratio={ratio:.2f})",
            metric_value=ratio,
            threshold=1 / tolerance,
            details=details,
            recommendation="Model beats theoretical optimum. Check for lookahead bias.",
        )

    return GateResult(
        name="synthetic_ar1",
        status=GateStatus.PASS,
        message=f"Model MAE ratio {ratio:.2f} is within bounds",
        metric_value=ratio,
        threshold=1 / tolerance,
        details=details,
    )


# =============================================================================
# Stage 2: Internal Validation Gates
# =============================================================================


_IMPROVEMENT_METRICS = ("MAE", "RMSE", "MSE")
# Forecast origins that do not overlap, needed to estimate what a series' own past
# predicts: with fewer, a regression fitted to the series describes its sample.
_MIN_ORIGINS = 30


def _median_forecast_errors(residuals: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Return the errors of the forecast of ``target`` that stands in for its conditional median.

    Least squares estimates the conditional mean, and the forecast with the smallest
    absolute error is the conditional median. Two forecasts stand in for it:

    - the fitted values plus the median of their ``residuals``, which is the
      conditional median when the innovations are identically distributed;
    - the median of ``target``, which is the conditional median of a series that
      does not depend on its past. On a series of zeros and ones the first forecast
      moves with every lag the fit picked up, and this one does not.

    The errors of the one with the smaller mean absolute error are returned.

    Examples
    --------
    >>> target = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    >>> fitted = np.array([0.1, 0.1, 0.3, 0.1, 0.3, 0.1])  # a lag that picked up noise
    >>> [float(e) for e in _median_forecast_errors(target - fitted, target)]
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    >>> errors = _median_forecast_errors(np.array([0.1, -0.1, 0.3]), np.arange(3.0))
    >>> [round(float(e), 2) for e in errors]  # the fit is the better forecast here
    [0.0, -0.2, 0.2]
    """
    about_the_fit: np.ndarray = residuals - np.median(residuals)
    about_the_median: np.ndarray = target - np.median(target)
    if np.mean(np.abs(about_the_fit)) <= np.mean(np.abs(about_the_median)):
        return about_the_fit
    return about_the_median


@dataclass(frozen=True)
class _OwnPastReference:
    """
    The forecast from a series' own past, next to persistence, on the same rows.

    ``errors`` are the residuals of the direct autoregression of order ``order`` at
    ``horizon`` (less their median when the metric is MAE), and ``persistence`` the
    errors ``y[t] - y[t - horizon]``, both for rows ``first_row`` to the end and in
    the units of the standardised series. ``adequacy`` is the test of the one-step
    autoregression for the lags it leaves out, with the same ``max_lag`` (``_adequacy``).
    """

    metric: str
    horizon: int
    max_lag: int
    order: int
    first_row: int
    errors: np.ndarray
    persistence: np.ndarray
    adequacy: dict[str, Any]
    lag_autocorrelation: float
    n_actuals: int

    def ratio(self, rows: np.ndarray | None = None) -> float:
        """
        Return the metric of the reference errors as a share of that of persistence.

        Over all rows, or over the rows where ``rows`` is True. NaN when persistence
        has no error on those rows.
        """
        errors = self.errors if rows is None else self.errors[rows]
        persistence = self.persistence if rows is None else self.persistence[rows]
        if not np.any(persistence):
            return math.nan
        if self.metric == "MAE":
            return float(np.mean(np.abs(errors)) / np.mean(np.abs(persistence)))
        ratio = float(np.mean(errors**2) / np.mean(persistence**2))
        return math.sqrt(ratio) if self.metric == "RMSE" else ratio


def _own_past_reference(
    actuals: np.ndarray, horizon: int, metric: str, max_lag: int
) -> _OwnPastReference:
    """
    Fit the forecast that uses only a series' own past, and line it up with persistence.

    An autoregression is fitted to ``actuals``: ``y[t]`` on a constant and
    ``y[t - horizon], ..., y[t - horizon - p + 1]``, the order ``p`` by AIC from 0 to
    ``min(max_lag, (n - horizon) // (10 * horizon))``. It is fitted to the rows it is
    scored on, the ones that have a persistence forecast and every lag. For MAE the
    errors are those of the stand-in for the conditional median, the forecast with
    the smallest absolute error (``_median_forecast_errors``).

    The series is centred and scaled first, so neither units nor level matter.

    Parameters
    ----------
    actuals : np.ndarray
        One-dimensional, finite, at least ``(_MIN_ORIGINS + 1) * horizon`` values.
    horizon : int
        Forecast horizon of the persistence baseline, at least 1.
    metric : str
        ``"MAE"``, ``"RMSE"`` or ``"MSE"``.
    max_lag : int
        Largest autoregressive order tried.

    Examples
    --------
    >>> noise = np.random.default_rng(0).standard_normal(2000)
    >>> reference = _own_past_reference(noise, horizon=1, metric="RMSE", max_lag=10)
    >>> reference.order, round(1 - reference.ratio(), 3)
    (0, 0.296)
    >>> skewed = np.random.default_rng(0).binomial(1, 0.1, 5000).astype(float)
    >>> round(1 - _own_past_reference(skewed, 1, "MAE", 10).ratio(), 2)
    0.45
    """
    n = len(actuals)
    z, _ = _standardise(actuals, centre=True)
    order = _ar_order_by_aic(z, min(max_lag, (n - horizon) // (10 * horizon)), horizon)
    # Persistence needs row horizon; the autoregression needs every lag as well
    first_row = max(order, 1) + horizon - 1
    fit = _fit_autoregression(z, order, horizon, first_row)
    errors = fit.residuals
    if metric == "MAE":
        errors = _median_forecast_errors(errors, z[first_row:])
    # Whether max_lag lags describe the series is asked of the one-step autoregression
    one_step_order = order if horizon == 1 else _ar_order_by_aic(z, min(max_lag, n // 10))
    lags = _diagnostic_lags(max_lag, n - one_step_order)
    centred = z - np.mean(z)
    spread = float(centred @ centred)
    return _OwnPastReference(
        metric=metric,
        horizon=horizon,
        max_lag=max_lag,
        order=order,
        first_row=first_row,
        errors=errors,
        persistence=z[first_row:] - z[first_row - horizon : n - horizon],
        adequacy=_adequacy(z, one_step_order, lags),
        lag_autocorrelation=(
            float(centred[horizon:] @ centred[:-horizon] / spread) if spread > 0 else 0.0
        ),
        n_actuals=n,
    )


def _reference_details(reference: _OwnPastReference, ratio: float) -> dict[str, Any]:
    """
    Return what ``gate_suspicious_improvement`` reports about its reference forecast.

    ``ratio`` is the error of the reference as a share of the persistence error;
    ``expected_improvement`` is ``1 - ratio`` and not below 0.

    Examples
    --------
    >>> noise = np.random.default_rng(0).standard_normal(2000)
    >>> reference = _own_past_reference(noise, 1, "RMSE", 10)
    >>> report = _reference_details(reference, reference.ratio())
    >>> round(report["expected_improvement"], 3), report["ar_order"], report["max_lag"]
    (0.296, 0, 10)
    """
    return {
        "expected_improvement": 1.0 - min(1.0, ratio),
        "reference_ratio": ratio,
        "ar_order": reference.order,
        "max_lag": reference.max_lag,
        "lag_autocorrelation": reference.lag_autocorrelation,
        "n_actuals": reference.n_actuals,
        "horizon": reference.horizon,
        "autoregression_adequate": reference.adequacy["adequate"],
        "adequacy_pvalue": reference.adequacy["p_value"],
        "adequacy_lags": reference.adequacy["lags"],
    }


@keyword_only_after(0)
def gate_suspicious_improvement(
    model_metric: float,
    baseline_metric: float,
    threshold: float = 0.20,
    warn_threshold: float = 0.10,
    metric_name: str = "MAE",
    *,
    actuals: ArrayLike | None = None,
    horizon: int = 1,
    max_lag: int = 10,
) -> GateResult:
    """
    Check for suspiciously large improvement over baseline.

    A model that beats the persistence forecast by much more than the series
    allows may have seen the outcome. How much a series allows depends on its
    persistence. On a random walk persistence is the best forecast from the
    series' own past, and a model 20% better is suspicious. On a series with
    little persistence a correct model beats persistence by a wide margin: the
    conditional mean of a Gaussian AR(1) with coefficient ``phi`` improves on
    it, one step ahead, by ``1 - sqrt((1 + phi) / 2)`` in MAE and RMSE, which
    is 29% at ``phi = 0``, 19% at 0.3, 13% at 0.5 and 3% at 0.9.

    **Pass** ``actuals``. With it, the gate estimates from the series what a
    forecast from its own past gains over persistence, and measures the model
    against that forecast. Without it, the gate compares the improvement with
    ``threshold`` directly: a rule calibrated on one series with lag-1
    autocorrelation above 0.99, which HALTs a correct model of an AR(1)
    whenever the coefficient is below about 0.28. A call without ``actuals``
    warns with ``FutureWarning``; ``actuals`` will be required in 3.0.0.

    Parameters
    ----------
    model_metric : float
        Model's error metric (lower is better)
    baseline_metric : float
        Error metric of the persistence forecast ``y[t - horizon]`` on the same rows
    threshold : float, default=0.20
        HALT above this. Without ``actuals``: the improvement
        ``1 - model_metric / baseline_metric``. With ``actuals``: the improvement
        over the forecast from the series' own past (see Notes).
    warn_threshold : float, default=0.10
        WARN above this, in the same terms as ``threshold``
    metric_name : str, default="MAE"
        Name of metric for messages. With ``actuals`` it also selects how the
        expected improvement is computed, and must be ``"MAE"``, ``"RMSE"`` or
        ``"MSE"`` in any case of letters.
    actuals : ArrayLike, optional
        The observed series, consecutive in time: the test period's outcomes, or
        a longer stretch that includes them. At least ``31 * horizon`` values:
        30 forecast origins that do not overlap. Keyword-only.

        .. versionadded:: 2.6.0
    horizon : int, default=1
        Forecast horizon of the persistence baseline. Used with ``actuals``
        only. Keyword-only.

        .. versionadded:: 2.6.0
    max_lag : int, default=10
        The largest autoregressive order tried, capped at
        ``(n - horizon) // (10 * horizon)``. Used with ``actuals`` only.
        Keyword-only. **Set it to the length of the season or more when the
        series is seasonal** (see Notes).

        .. versionadded:: 2.6.0

    Returns
    -------
    GateResult
        HALT if the improvement exceeds the HALT level, WARN if it exceeds the
        WARN level, SKIP if ``baseline_metric`` is not positive. With
        ``actuals``, WARN also where it would be HALT but the autoregression
        does not describe the series (see Notes).
        ``metric_value`` is the improvement over the baseline. With ``actuals``,
        ``details`` also holds ``expected_improvement``, ``reference_ratio``
        (the error of the forecast from the series' own past as a share of the
        persistence error), ``halt_above`` and ``warn_above`` (the two levels,
        as improvements over the baseline), ``improvement_beyond_expected``,
        ``ar_order``, ``max_lag``, ``lag_autocorrelation``, ``horizon``,
        ``n_actuals``, ``autoregression_adequate``, ``adequacy_pvalue`` and
        ``adequacy_lags``.

    Raises
    ------
    ValueError
        If a metric is not finite, a threshold is NaN, or ``metric_name`` is not
        a string. With ``actuals``: if it holds complex values or a value that
        is not finite, is not one-dimensional, has fewer than ``31 * horizon``
        values, or has no persistence error; if ``horizon`` is not a positive
        integer or ``max_lag`` is not an integer of at least 0; or if
        ``metric_name`` is not MAE, RMSE or MSE. If ``horizon`` or ``max_lag``
        is given without ``actuals``.

    Warns
    -----
    FutureWarning
        If ``actuals`` is not given and the fixed thresholds are applied.

    Notes
    -----
    With ``actuals`` the gate fits an autoregression to the series (order by
    AIC, up to ``max_lag`` lags) and compares the metric of its residuals with
    the metric of the persistence errors ``y[t] - y[t - horizon]`` on the same
    rows: their ratio is ``reference_ratio`` and one minus it, not below 0, is
    ``expected_improvement``, ``E``. The error of the forecast from the series'
    own past is then estimated as ``baseline_metric * (1 - E)``, and the gate
    HALTs when the model's error is more than ``threshold`` below it::

        model_metric < baseline_metric * (1 - E) * (1 - threshold)

    which is an improvement over the baseline above
    ``halt_above = 1 - (1 - E) * (1 - threshold)``. With ``E = 0``, a random
    walk, this is the rule without ``actuals``. A series the autoregression
    fits exactly leaves no error to be below, and no model HALTs on it.

    The improvement is ``1 - model_metric / baseline_metric``, so 0.20 means a
    baseline error more than 1.25 times the model's.

    **MAE.** Least squares estimates the conditional mean, and the forecast
    with the smallest absolute error is the conditional median. For MAE two
    forecasts stand in for it, and the one with the smaller error on the
    series is the reference: the fitted values plus the median of their
    residuals (the conditional median when the innovations are identically
    distributed), and the median of the series (the conditional median when
    the series does not depend on its past). Measured: the forecast 0 of
    independent zeros and ones (ones with probability 0.1, 500 rows) is the
    best there is, and was HALTed in 0.0% of 4,000 series (without
    ``actuals``: 100.0%); so was the conditional median of an AR(1) with
    exponential innovations.

    **A season longer than** ``max_lag``. The autoregression then misses the
    dependence and ``E`` is too low. The one-step autoregression is therefore
    tested for the lags it leaves out: an F test that lags ``p + 1`` to
    ``min(max_lag + 10, m // 4)`` add nothing to an autoregression of order
    ``p`` with ``m`` residuals, at the 1% level (``adequacy_pvalue``,
    ``adequacy_lags``). When it rejects, or cannot be run, the gate gives WARN
    where it would give HALT and names the remedy. Measured on
    ``y[t] = 0.8 * y[t - 12] + e[t]`` with 400 rows, 4,000 series: with the
    default ``max_lag=10`` the best forecast was WARN in 100.0% and HALT in
    0.0% (release 2.5.0: HALT in 100.0%), and so was a forecast with half its
    weight on the outcome, which the gate cannot tell from it; with
    ``max_lag=12`` the best forecast was PASS in 100.0% and that leak HALT in
    99.3%. A series too short for its season is not always seen: of weekly
    series of 62 rows, which leave 6 lags, the best forecast was HALT in 4.8%
    and WARN in 78.8%. For a seasonal series persistence is a weak baseline in
    any case: consider the seasonal naive forecast, ``horizon`` equal to the
    season.

    **Long horizons.** Errors of forecasts made ``horizon`` steps ahead overlap,
    so ``n`` rows hold about ``n / horizon`` separate forecast origins, and a
    regression fitted to few of them describes the sample: it overstates what
    can be gained, and a leak passes. The gate therefore refuses a series
    shorter than ``31 * horizon``. Measured on random walks with exactly that
    many rows, at horizons 5 and 12: persistence itself, which is the best
    forecast and improves on the baseline by nothing, was HALTed in 0.0% of
    4,000 series, and a forecast with half its weight on the outcome in 99.8%
    to 99.9%.

    **How often a correct forecast is HALTed.** The conditional mean of a
    Gaussian AR(1), 4,000 series of 500 rows per coefficient
    (``docs/audits/evidence_2.6.0/gates/suspicious_improvement_oracle.py``):

    ============  ===============  =================
    Coefficient   With ``actuals``  Without (2.5.0)
    ============  ===============  =================
    0.0           0.0%             100.0%
    0.3           0.0%             37.4%
    0.5           0.0%             0.0% (WARN 98.6%)
    0.9           0.0%             0.0%
    ============  ===============  =================

    A forecast with half its weight on the outcome was HALTed in 99.7% to
    99.9% of the same series with ``actuals``, and WARN in the rest: the F
    test above rejects in about 1% of series that are described correctly.

    .. versionchanged:: 2.6.0
       ``actuals``, ``horizon`` and ``max_lag`` are new. A call without
       ``actuals`` gives the results of 2.5.0, and a ``FutureWarning``.

    Examples
    --------
    White noise: the mean forecast is correct and 29% better than persistence.

    >>> import numpy as np
    >>> y = np.random.default_rng(0).standard_normal(500)
    >>> model_mae = float(np.mean(np.abs(y[1:] - 0.0)))
    >>> persistence_mae = float(np.mean(np.abs(y[1:] - y[:-1])))
    >>> informed = gate_suspicious_improvement(
    ...     model_metric=model_mae, baseline_metric=persistence_mae, actuals=y
    ... )
    >>> informed.status.name
    'PASS'
    >>> round(informed.details["expected_improvement"], 2), round(informed.threshold, 2)
    (0.3, 0.44)

    The same numbers without the series are judged as if it were a random walk:

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", FutureWarning)
    ...     gate_suspicious_improvement(
    ...         model_metric=model_mae, baseline_metric=persistence_mae
    ...     ).status.name
    'HALT'

    See Also
    --------
    predictive_signal_test : Tests whether the model has any signal.
    gate_theoretical_bounds : Check against the bound of a fitted autoregression.
    """
    require_finite(model_metric=model_metric, baseline_metric=baseline_metric)
    require_not_nan(threshold=threshold, warn_threshold=warn_threshold)
    if not isinstance(metric_name, str):
        raise ValueError(f"metric_name must be a string, got {metric_name!r}")
    horizon = _require_integer("horizon", horizon)
    max_lag = _require_integer("max_lag", max_lag)
    series = _validated_actuals(actuals, horizon, metric_name, max_lag)

    if baseline_metric <= 0:
        return GateResult(
            name="suspicious_improvement",
            status=GateStatus.SKIP,
            message="Baseline metric is zero or negative",
            details={"model_metric": model_metric, "baseline_metric": baseline_metric},
        )

    details: dict[str, Any] = {
        f"model_{metric_name.lower()}": model_metric,
        f"baseline_{metric_name.lower()}": baseline_metric,
        "improvement_ratio": 1 - (model_metric / baseline_metric),
    }
    if series is None:
        warnings.warn(
            "gate_suspicious_improvement was called without actuals. The fixed thresholds "
            "then assume a series close to a random walk, where persistence is nearly the "
            "best forecast from the series' own past; on a series with less persistence "
            "they HALT a correct model. Pass actuals=...; it will be required in 3.0.0.",
            FutureWarning,
            stacklevel=find_stack_level(),
        )
        return _improvement_against_thresholds(
            model_metric, baseline_metric, threshold, warn_threshold, details
        )
    reference = _own_past_reference(series, horizon, metric_name.upper(), max_lag)
    ratio = reference.ratio()
    if math.isnan(ratio):
        raise ValueError(
            f"actuals does not change over {horizon} row(s) on the rows compared, so "
            "persistence has no error on it and an improvement over persistence is not defined"
        )
    return _improvement_against_own_past(
        model_metric, baseline_metric, threshold, warn_threshold, details, reference, ratio
    )


def _validated_actuals(
    actuals: ArrayLike | None, horizon: int, metric_name: str, max_lag: int = 10
) -> np.ndarray | None:
    """
    Check the series arguments of ``gate_suspicious_improvement``; return the series.

    Returns ``None`` when ``actuals`` is ``None``. Raises ``ValueError`` for a
    ``horizon`` below 1 or a ``max_lag`` below 0, for either given without
    ``actuals``, for a series that is complex, not one-dimensional, not finite or
    shorter than ``31 * horizon``, and for a ``metric_name`` other than MAE, RMSE or
    MSE when a series is given.

    Examples
    --------
    >>> _validated_actuals(None, 1, "MAPE") is None
    True
    >>> _validated_actuals(np.arange(40.0), 1, "mae").shape
    (40,)
    >>> _validated_actuals(np.arange(200.0), 100, "MAE")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: actuals needs at least 31 * horizon = 3100 values, got 200: ...
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")
    if actuals is None:
        for name, value, default in (("horizon", horizon, 1), ("max_lag", max_lag, 10)):
            if value != default:
                raise ValueError(
                    f"{name}={value} has an effect only together with actuals; pass the series"
                )
        return None
    series = _real_series("actuals", actuals)
    needed = (_MIN_ORIGINS + 1) * horizon
    if len(series) < needed:
        reason = (
            f"forecasts made {horizon} steps ahead overlap, and fewer than {_MIN_ORIGINS} "
            "separate forecast origins do not show what the series' own past predicts"
            if horizon > 1
            else "fewer do not show what the series' own past predicts"
        )
        raise ValueError(
            f"actuals needs at least {_MIN_ORIGINS + 1} * horizon = {needed} values, got "
            f"{len(series)}: {reason}"
        )
    if metric_name.upper() not in _IMPROVEMENT_METRICS:
        raise ValueError(
            f"with actuals, metric_name must be one of {_IMPROVEMENT_METRICS} (the expected "
            f"improvement depends on the metric), got {metric_name!r}"
        )
    return series


def _improvement_against_thresholds(
    model_metric: float,
    baseline_metric: float,
    threshold: float,
    warn_threshold: float,
    details: dict[str, Any],
) -> GateResult:
    """
    Judge an improvement over persistence against the two thresholds directly.

    The rule of ``gate_suspicious_improvement`` without ``actuals``: it assumes a
    series close to a random walk. ``run_gates_stratified`` uses it for a series too
    short to estimate anything from.

    Examples
    --------
    >>> _improvement_against_thresholds(0.7, 1.0, 0.20, 0.10, {}).status.name
    'HALT'
    >>> _improvement_against_thresholds(0.95, 1.0, 0.20, 0.10, {}).status.name
    'PASS'
    """
    improvement = 1 - (model_metric / baseline_metric)
    random_walk_note = (
        " The threshold assumes a series close to a random walk, where persistence is "
        "nearly the best forecast from the series' own past. On a series with less "
        "persistence a correct model improves more: pass actuals= to allow for it."
    )
    if improvement > threshold:
        return GateResult(
            name="suspicious_improvement",
            status=GateStatus.HALT,
            message=f"Model {improvement:.1%} better than baseline (max: {threshold:.0%})",
            metric_value=improvement,
            threshold=threshold,
            details=details,
            recommendation=(
                "Check that the baseline is the persistence forecast, then leave features out "
                "one at a time to find one that could not be known when the forecast was made."
                + random_walk_note
            ),
        )

    if improvement > warn_threshold:
        return GateResult(
            name="suspicious_improvement",
            status=GateStatus.WARN,
            message=f"Model {improvement:.1%} better than baseline - verify carefully",
            metric_value=improvement,
            threshold=warn_threshold,
            details=details,
            recommendation="Verify with external validation before trusting." + random_walk_note,
        )

    return GateResult(
        name="suspicious_improvement",
        status=GateStatus.PASS,
        message=f"Improvement {improvement:.1%} is reasonable",
        metric_value=improvement,
        threshold=threshold,
        details=details,
    )


def _improvement_against_own_past(
    model_metric: float,
    baseline_metric: float,
    threshold: float,
    warn_threshold: float,
    details: dict[str, Any],
    reference: _OwnPastReference,
    ratio: float,
) -> GateResult:
    """
    Judge a model's error against the forecast from the series' own past.

    ``ratio`` is the error of that forecast as a share of the persistence error
    (``_OwnPastReference.ratio``), over the whole series or over the rows of one
    regime. The model HALTs when its error is more than ``threshold`` below that
    forecast's, ``baseline_metric * ratio``, and the ratio counts as 1 at most. The
    comparison is made on the errors themselves: an improvement is a difference from
    1 and loses a ratio as small as 1e-17. When the autoregression does not describe
    the series (``reference.adequacy``), a HALT becomes a WARN.

    Examples
    --------
    >>> noise = np.random.default_rng(0).standard_normal(500)
    >>> reference = _own_past_reference(noise, 1, "MAE", 10)
    >>> result = _improvement_against_own_past(
    ...     0.70, 1.0, 0.20, 0.10, {}, reference, reference.ratio()
    ... )
    >>> result.status.name, round(result.details["halt_above"], 2)
    ('PASS', 0.44)
    """
    improvement = 1 - (model_metric / baseline_metric)
    remaining = min(1.0, ratio)
    reference_metric = baseline_metric * remaining
    halt_above = 1.0 - remaining * (1.0 - threshold)
    warn_above = 1.0 - remaining * (1.0 - warn_threshold)
    estimate = _reference_details(reference, ratio)
    expected = estimate["expected_improvement"]
    details = {
        **details,
        **estimate,
        "halt_above": halt_above,
        "warn_above": warn_above,
        # With no error left to improve on, nothing is beyond what is expected
        "improvement_beyond_expected": (
            1.0 - model_metric / reference_metric if reference_metric > 0 else 0.0
        ),
    }
    expectation = (
        f"a forecast from the series' own past is expected to be {expected:.1%} better "
        f"than persistence"
    )
    halts = model_metric < reference_metric * (1.0 - threshold)
    warns = model_metric < reference_metric * (1.0 - warn_threshold)
    check = reference.adequacy
    if halts and not check["adequate"]:
        lags_tried = f"max_lag={reference.max_lag}"
        doubt = (
            f"lags up to {check['lags']} add to the autoregression ({lags_tried}; F test "
            f"p={check['p_value']:.4f}), so the series depends on values further back than "
            "the lags tried and a correct model can gain more than estimated"
            if check["checked"]
            else f"the autoregression ({lags_tried}) could not be tested for the lags it leaves out"
        )
        return GateResult(
            name="suspicious_improvement",
            status=GateStatus.WARN,
            message=(
                f"Model {improvement:.1%} better than baseline (above {halt_above:.1%}; "
                f"{expectation}). But {doubt}"
            ),
            metric_value=improvement,
            threshold=halt_above,
            details=details,
            recommendation=(
                "Set max_lag to the length of the season or more, so that the "
                "autoregression can use it; or compare the model with the seasonal naive "
                "forecast (horizon equal to the season). Check the features for leakage "
                "as well."
            ),
        )
    if halts:
        return GateResult(
            name="suspicious_improvement",
            status=GateStatus.HALT,
            message=(
                f"Model {improvement:.1%} better than baseline (max: {halt_above:.1%}; "
                f"{expectation})"
            ),
            metric_value=improvement,
            threshold=halt_above,
            details=details,
            recommendation=(
                "Check that the baseline is the persistence forecast, then leave features out "
                "one at a time to find one that could not be known when the forecast was made."
            ),
        )
    if warns:
        return GateResult(
            name="suspicious_improvement",
            status=GateStatus.WARN,
            message=(
                f"Model {improvement:.1%} better than baseline - verify carefully "
                f"(WARN above {warn_above:.1%}; {expectation})"
            ),
            metric_value=improvement,
            threshold=warn_above,
            details=details,
            recommendation="Verify with external validation before trusting.",
        )
    return GateResult(
        name="suspicious_improvement",
        status=GateStatus.PASS,
        message=f"Improvement {improvement:.1%} is reasonable ({expectation})",
        metric_value=improvement,
        threshold=halt_above,
        details=details,
    )


def _require_integer(name: str, value: object) -> int:
    """
    Return ``value`` as an ``int``, or raise ``ValueError`` naming ``name``.

    A boolean, a float (NaN and infinity included), a string and ``None`` are refused.
    NumPy integers are accepted, because indices taken from a split have that type.

    Examples
    --------
    >>> _require_integer("horizon", 3)
    3
    >>> _require_integer("horizon", 2.5)
    Traceback (most recent call last):
        ...
    ValueError: horizon must be an integer, got 2.5
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


@keyword_only_after(0)
def gate_temporal_boundary(
    train_end_idx: int,
    test_start_idx: int,
    horizon: int,
    extra_gap: int = 0,
) -> GateResult:
    """
    Verify temporal boundary enforcement.

    Ensures proper separation between training end and test start for h-step forecasts.

    Parameters
    ----------
    train_end_idx : int
        Last index of training data (inclusive)
    test_start_idx : int
        First index of test data
    horizon : int
        Forecast horizon (h)
    extra_gap : int, default=0
        Additional separation beyond horizon requirement

    Returns
    -------
    GateResult
        HALT if temporal boundary is violated

    Raises
    ------
    ValueError
        If any of the four values is not an integer, if ``horizon < 1``, or if
        ``extra_gap < 0``. The splitters refuse the same values. A negative extra
        gap would cancel the horizon, and the gate would pass adjacent folds.

    Notes
    -----
    For h-step ahead forecasting, at least h rows are left out between the last
    training observation and the first test observation.

    Required: test_start_idx - train_end_idx - 1 >= horizon + extra_gap

    A test block that starts at or before ``train_end_idx`` is a HALT, not an
    error: it is the violation that the gate reports.

    Examples
    --------
    >>> gate_temporal_boundary(train_end_idx=99, test_start_idx=105, horizon=5).status.name
    'PASS'
    >>> gate_temporal_boundary(train_end_idx=99, test_start_idx=100, horizon=5).status.name
    'HALT'
    >>> gate_temporal_boundary(train_end_idx=99, test_start_idx=100, horizon=5, extra_gap=-5)
    Traceback (most recent call last):
        ...
    ValueError: extra_gap must be >= 0, got -5

    See Also
    --------
    WalkForwardCV : CV class that enforces separation automatically.
    """
    train_end_idx = _require_integer("train_end_idx", train_end_idx)
    test_start_idx = _require_integer("test_start_idx", test_start_idx)
    horizon = _require_integer("horizon", horizon)
    extra_gap = _require_integer("extra_gap", extra_gap)
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if extra_gap < 0:
        raise ValueError(f"extra_gap must be >= 0, got {extra_gap}")

    required_gap = horizon + extra_gap
    actual_gap = test_start_idx - train_end_idx - 1

    details = {
        "train_end_idx": train_end_idx,
        "test_start_idx": test_start_idx,
        "horizon": horizon,
        "extra_gap": extra_gap,
        "required_gap": required_gap,
        "actual_gap": actual_gap,
    }

    if actual_gap < required_gap:
        return GateResult(
            name="temporal_boundary",
            status=GateStatus.HALT,
            message=f"Gap {actual_gap} < required {required_gap} for h={horizon}",
            metric_value=actual_gap,
            threshold=required_gap,
            details=details,
            recommendation=f"Increase separation between train and test. Need {required_gap - actual_gap} more periods.",
        )

    return GateResult(
        name="temporal_boundary",
        status=GateStatus.PASS,
        message=f"Gap {actual_gap} >= required {required_gap}",
        metric_value=actual_gap,
        threshold=required_gap,
        details=details,
    )


# =============================================================================
# Residual Diagnostics Gate
# =============================================================================


def _compute_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Compute sample autocorrelation function (ACF) for lags 1 to max_lag.

    Parameters
    ----------
    x : np.ndarray
        Time series (residuals), assumed to be centered
    max_lag : int
        Maximum lag to compute

    Returns
    -------
    np.ndarray
        ACF values for lags 1, 2, ..., max_lag

    Knowledge Tier: [T1] Standard ACF formula (Box-Jenkins)
    """
    n = len(x)
    x = x - np.mean(x)  # Center the series
    gamma_0 = np.sum(x**2) / n  # Variance (lag 0 autocovariance)

    if gamma_0 == 0:
        # Constant residuals → no autocorrelation
        return cast(np.ndarray, np.zeros(max_lag))

    acf_values = np.zeros(max_lag)
    for k in range(1, max_lag + 1):
        gamma_k = np.sum(x[k:] * x[:-k]) / n
        acf_values[k - 1] = gamma_k / gamma_0

    return cast(np.ndarray, acf_values)


def _ljung_box_test(residuals: np.ndarray, max_lag: int, model_df: int = 0) -> tuple[float, float]:
    """
    Ljung-Box test for autocorrelation in residuals.

    Implements the Ljung-Box Q statistic [T1]:
        Q = n(n+2) Σ_{k=1}^{m} ρ_k² / (n-k)

    Under H₀ (no autocorrelation), Q ~ χ²(m - model_df).

    Parameters
    ----------
    residuals : np.ndarray
        Model residuals
    max_lag : int
        Number of lags to test
    model_df : int, default=0
        The number of autoregressive coefficients that were fitted to obtain
        ``residuals``. Each takes one degree of freedom from the statistic, as
        ``model_df`` does in ``statsmodels.stats.diagnostic.acorr_ljungbox``.

    Returns
    -------
    tuple[float, float]
        (Q statistic, p-value)

    Raises
    ------
    ValueError
        If ``max_lag`` is not larger than ``model_df``.

    Knowledge Tier: [T1] Ljung & Box (1978). Biometrika 65(2), 297-303.

    Examples
    --------
    >>> noise = np.random.default_rng(0).standard_normal(200)
    >>> statistic, p_value = _ljung_box_test(noise, max_lag=10)
    >>> bool(p_value > 0.05)
    True
    """
    from scipy import stats

    if max_lag <= model_df:
        raise ValueError(
            f"max_lag ({max_lag}) must be larger than model_df ({model_df}): the test has "
            f"max_lag - model_df degrees of freedom"
        )
    n = len(residuals)
    if n <= max_lag:
        # Not enough data for test
        return 0.0, 1.0

    acf = _compute_acf(residuals, max_lag)

    # Ljung-Box Q statistic
    # Q = n(n+2) Σ ρ_k² / (n-k) for k=1 to max_lag
    Q = 0.0
    for k in range(1, max_lag + 1):
        Q += (acf[k - 1] ** 2) / (n - k)
    Q *= n * (n + 2)

    p_value = stats.chi2.sf(Q, df=max_lag - model_df)

    return float(Q), float(p_value)


# -----------------------------------------------------------------------------
# The autoregression that three gates fit to a series
# -----------------------------------------------------------------------------

# A fit is exact when the root mean square of its residuals is below this share of
# the largest absolute value of the standardised series: what is left is rounding.
_EXACT_FIT = 1e-12
# An intercept below this share of the largest absolute residual counts as zero when
# the autoregression fits exactly and leaves no error to measure the intercept against.
_ZERO_INTERCEPT = 1e-9
# The sum of the coefficients of an exact fit at or above which it has a unit root.
_UNIT_SUM = 1.0 - 1e-8
# Level of the tests that ask whether a fitted autoregression describes the series.
# They are there for dependence strong enough to mislead a gate, and each false alarm
# turns a HALT into a WARN, so the level is low.
_ADEQUACY_LEVEL = 0.01
# 5% critical value of the Dickey-Fuller t statistic of a regression with a constant:
# b0 + b1 / T + b2 / T^2 + b3 / T^3 for T rows. The response surface of MacKinnon
# (2010), with the coefficients statsmodels holds in ``adfvalues.tau_c_2010``.
_UNIT_ROOT_5PCT = (-2.86154, -2.8903, -4.234, -40.040)


def _real_series(name: str, values: ArrayLike) -> np.ndarray:
    """
    Return ``values`` as a one-dimensional array of finite ``float64`` numbers.

    Raises ``ValueError`` naming ``name`` for complex values (a cast to ``float64``
    would drop the imaginary parts), for NaN or infinity, and for an array that is
    not one-dimensional.

    Examples
    --------
    >>> _real_series("residuals", [1, 2, 3]).dtype
    dtype('float64')
    >>> _real_series("residuals", [1j, 2j])
    Traceback (most recent call last):
        ...
    ValueError: residuals must hold real numbers, got complex values (dtype complex128)
    """
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must hold real numbers, got complex values (dtype {array.dtype})")
    series = np.asarray(array, dtype=np.float64)
    require_finite(**{name: series})
    if series.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {series.shape}")
    return series


def _standardise(x: np.ndarray, centre: bool) -> tuple[np.ndarray, float]:
    """
    Return ``x`` in units of its largest absolute value, and that value.

    With ``centre`` the median is subtracted first, so the result does not depend on
    the level of the series. A regression fitted to the result gives the same
    decision whatever the units of ``x``: the gates fit nothing to raw values. A
    series without spread gives zeros and a scale of 0.

    Raises ``ValueError`` when the spread of the series is too large for ``float64``.

    Examples
    --------
    >>> values, scale = _standardise(np.array([1e9, 3e9, 2e9]), centre=True)
    >>> values.tolist(), scale
    ([-1.0, 1.0, 0.0], 1000000000.0)
    >>> _standardise(np.array([2.0, 4.0]), centre=False)[0].tolist()
    [0.5, 1.0]
    """
    with np.errstate(over="ignore"):
        shifted = x - np.median(x) if centre else x
        scale = float(np.max(np.abs(shifted))) if len(x) else 0.0
    if not math.isfinite(scale):
        raise ValueError(
            "the series spans a range too large for float64 arithmetic; rescale it first"
        )
    if scale == 0.0:
        return np.zeros(len(x)), 0.0
    return shifted / scale, scale


def _lag_columns(z: np.ndarray, order: int, horizon: int, first_row: int) -> np.ndarray:
    """
    Return the lagged values an autoregression of ``z`` uses, one row per target row.

    Row ``i`` belongs to ``z[first_row + i]`` and column ``j`` holds
    ``z[first_row + i - horizon - j]``: with ``horizon=1`` the ``order`` previous
    values, and with a longer horizon the values a forecast made ``horizon`` steps
    ahead can use. ``first_row`` must be at least ``horizon + order - 1``.

    Examples
    --------
    >>> _lag_columns(np.arange(6.0), order=2, horizon=1, first_row=2).tolist()
    [[1.0, 0.0], [2.0, 1.0], [3.0, 2.0], [4.0, 3.0]]
    >>> _lag_columns(np.arange(6.0), order=1, horizon=3, first_row=3).ravel().tolist()
    [0.0, 1.0, 2.0]
    """
    n = len(z)
    if order == 0:
        return np.empty((n - first_row, 0))
    columns = [z[first_row - horizon - j : n - horizon - j] for j in range(order)]
    return np.column_stack(columns)


@dataclass(frozen=True)
class _Autoregression:
    """
    A least-squares autoregression of a standardised series (``_fit_autoregression``).

    ``coefficients`` holds the intercept, then the coefficient of each lag, nearest
    first. ``residuals`` are in the units of the standardised series, one per row
    from ``first_row``, and are zero when the fit is ``exact``. ``rank`` is the rank
    of ``design`` that least squares found.
    """

    order: int
    first_row: int
    coefficients: np.ndarray
    residuals: np.ndarray
    design: np.ndarray
    rank: int
    exact: bool


def _fit_autoregression(
    z: np.ndarray,
    order: int,
    horizon: int = 1,
    first_row: int | None = None,
    shift: float = 0.0,
) -> _Autoregression:
    """
    Regress ``z[t]`` on a constant and ``order`` earlier values by least squares.

    ``z`` is a standardised series (``_standardise``), so its largest absolute value
    is 1 and the tolerance for an exact fit, ``_EXACT_FIT``, is a share of the data.
    The rows are ``first_row`` to the end; by default the first row that has all its
    lags. ``shift`` is subtracted from the lag columns: a regression on centred lags
    has the same residuals and lag coefficients and a better conditioned design.

    Examples
    --------
    >>> doubling = np.array([1.0, 3.0, 7.0, 15.0]) / 15.0
    >>> fit = _fit_autoregression(doubling, order=1)
    >>> [round(float(c), 6) for c in fit.coefficients], fit.exact, fit.rank
    ([0.066667, 2.0], True, 2)
    >>> _fit_autoregression(np.linspace(0.0, 1.0, 8), order=1, horizon=3).first_row
    3
    """
    if first_row is None:
        first_row = order + horizon - 1
    target = z[first_row:]
    lags = _lag_columns(z, order, horizon, first_row) - shift
    design = np.column_stack([np.ones(len(target)), lags])
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    residuals = target - design @ coefficients
    exact = bool(math.sqrt(float(residuals @ residuals) / len(target)) <= _EXACT_FIT)
    if exact:
        residuals = np.zeros(len(target))
    return _Autoregression(order, first_row, coefficients, residuals, design, int(rank), exact)


def _ar_order_by_aic(x: np.ndarray, max_order: int, horizon: int = 1) -> int:
    """
    Return the autoregressive order from 0 to ``max_order`` with the lowest AIC.

    Every order is fitted to the same rows, ``x[max_order + horizon - 1:]``, so the
    values are comparable; with ``horizon=1`` that is the rule of ``select_lag_aic``,
    which gives the same order. AIC is ``m * log(SSR / m) + 2 * (order + 1)`` for
    ``m`` rows. The lowest order wins a tie, and the lowest order that fits the rows
    exactly (``_EXACT_FIT``) is returned at once. ``horizon`` has the meaning it has
    in ``_lag_columns``.

    The series is centred and scaled first, so the order does not depend on its
    units or its level. One QR decomposition of the design of the largest order
    gives the residual sum of squares of every order.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> shocks = rng.standard_normal(500)
    >>> x = np.zeros(500)
    >>> for t in range(2, 500):
    ...     x[t] = 0.5 * x[t - 1] + 0.3 * x[t - 2] + shocks[t]
    >>> _ar_order_by_aic(x, max_order=6)
    2
    >>> _ar_order_by_aic(1e9 + 1e-6 * x, max_order=6)
    2
    """
    z, scale = _standardise(x, centre=True)
    if max_order <= 0 or scale == 0.0:
        return 0
    start = max_order + horizon - 1
    target = z[start:]
    rows = len(target)
    design = np.column_stack([np.ones(rows), _lag_columns(z, max_order, horizon, start)])
    q, r = np.linalg.qr(design)
    weights = q.T @ target
    pivots = np.abs(np.diag(r))
    dependent = np.flatnonzero(pivots <= pivots.max() * rows * np.finfo(float).eps)
    # A column that depends on the ones before it: from there on, fit directly
    first_dependent = int(dependent[0]) if dependent.size else max_order + 1
    sums = float(target @ target) - np.cumsum(weights**2)

    best_order, best_aic = 0, math.inf
    for order in range(max_order + 1):
        sum_of_squares = float(sums[order])
        if sum_of_squares <= 1e-8 * rows or order >= first_dependent:
            # The subtraction above cancels when a fit is nearly exact
            columns = design[:, : order + 1]
            errors = target - columns @ np.linalg.lstsq(columns, target, rcond=None)[0]
            sum_of_squares = float(errors @ errors)
        if sum_of_squares <= _EXACT_FIT**2 * rows:
            return order
        aic = rows * math.log(sum_of_squares / rows) + 2 * (order + 1)
        if aic < best_aic:
            best_order, best_aic = order, aic
    return best_order


def _form_variance(design: np.ndarray, form: np.ndarray) -> tuple[float, bool]:
    """
    Return ``form (X'X)^+ form'`` for the design ``X``, and whether ``form`` is estimable.

    The variance of the linear combination ``form @ coefficients`` of a least-squares
    fit is this value times the error variance. It is computed from the singular
    value decomposition of the design itself: forming ``X'X`` squares the condition
    number. A combination is estimable when it does not involve a direction in which
    the columns of the design are linearly dependent.

    Examples
    --------
    >>> design = np.column_stack([np.ones(4), np.array([-1.5, -0.5, 0.5, 1.5])])
    >>> _form_variance(design, np.array([1.0, 0.0]))
    (0.25, True)
    >>> _form_variance(np.ones((4, 2)), np.array([1.0, 0.0]))[1]
    False
    """
    _, singular, directions = np.linalg.svd(design, full_matrices=False)
    keep = singular > singular[0] * max(design.shape) * np.finfo(float).eps
    loadings = directions @ form
    estimable = bool(np.linalg.norm(loadings[~keep]) <= 1e-8 * np.linalg.norm(form))
    return float(np.sum((loadings[keep] / singular[keep]) ** 2)), estimable


def _diagnostic_lags(max_lag: int, n_residuals: int) -> int:
    """
    Return the largest lag at which an autoregression is tested for what it left out.

    Ten lags beyond ``max_lag``, so that dependence past the lags that were tried is
    seen (a season of 12 with the default ``max_lag=10``), and at most a quarter of
    the residuals.

    Examples
    --------
    >>> _diagnostic_lags(10, 200), _diagnostic_lags(24, 400), _diagnostic_lags(10, 45)
    (20, 34, 11)
    """
    return min(max_lag + 10, n_residuals // 4)


def _adequacy(
    z: np.ndarray, order: int, lags: int, level: float = _ADEQUACY_LEVEL
) -> dict[str, Any]:
    """
    Test whether an autoregression of ``order`` leaves out lags the series depends on.

    The F test of the hypothesis that lags ``order + 1`` to ``lags`` add nothing: the
    autoregressions of order ``order`` and of order ``lags`` are fitted to the same
    rows of the standardised series ``z``, and their residual sums of squares are
    compared. The lags reach beyond those that were tried (``_diagnostic_lags``).

    ``adequate`` is False when the test rejects at ``level`` and also when it could
    not be run, so that a gate does not treat an unchecked fit as a checked one;
    ``checked`` tells the two apart. A fit that is already exact leaves nothing out.

    This test was chosen over the Ljung-Box test of the residuals with the degrees
    of freedom reduced by the order: at the 5% level that one rejected 24% of
    correctly fitted autoregressions of a season of 12 (4,000 series per case), and
    this one 3% to 4%; at the 1% level the gates use, 7% to 8% against 0.5% to 0.9%
    (``docs/audits/evidence_2.6.0/gates/adequacy_test_candidates.py``).

    Examples
    --------
    >>> noise = np.random.default_rng(0).standard_normal(300)
    >>> z = _standardise(noise, centre=True)[0]
    >>> _adequacy(z, order=0, lags=20)["adequate"]
    True
    >>> seasonal = _standardise(np.sin(np.arange(300) * 2 * np.pi / 12) + 0.1 * noise, True)[0]
    >>> _adequacy(seasonal, order=1, lags=20)["adequate"]
    False
    >>> _adequacy(z, order=5, lags=5)["checked"]
    False
    """
    from scipy import stats

    check: dict[str, Any] = {
        "adequate": True,
        "checked": True,
        "lags": lags,
        "statistic": None,
        "p_value": None,
    }
    rows = len(z) - lags
    if lags <= order or rows - lags - 1 < 1:
        return {**check, "adequate": False, "checked": False}
    target = z[lags:]
    design = np.column_stack([np.ones(rows), _lag_columns(z, lags, 1, lags)])
    fitted = design[:, : order + 1]
    left = target - fitted @ np.linalg.lstsq(fitted, target, rcond=None)[0]
    exact = _EXACT_FIT**2 * rows
    sum_fitted = float(left @ left)
    if sum_fitted <= exact:
        return check
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    errors = target - design @ coefficients
    sum_all = float(errors @ errors)
    extra, dof = int(rank) - (order + 1), rows - int(rank)
    if extra < 1 or dof < 1:
        return {**check, "adequate": False, "checked": False}
    if sum_all <= exact:
        # The further lags fit exactly what the order left over
        return {**check, "adequate": False, "statistic": math.inf, "p_value": 0.0}
    statistic = ((sum_fitted - sum_all) / extra) / (sum_all / dof)
    p_value = float(stats.f.sf(statistic, extra, dof))
    return {
        **check,
        "adequate": bool(p_value >= level),
        "statistic": float(statistic),
        "p_value": p_value,
    }


def _unit_root_critical_value(rows: int) -> float:
    """
    Return the 5% critical value of the Dickey-Fuller t statistic for ``rows`` rows.

    For a regression with a constant and no trend, from the response surface of
    MacKinnon (2010); equal to ``statsmodels.tsa.adfvalues.mackinnoncrit(N=1,
    regression="c", nobs=rows)[1]``.

    Examples
    --------
    >>> round(_unit_root_critical_value(100), 4), round(_unit_root_critical_value(50), 4)
    (-2.8909, -2.9214)
    """
    b0, b1, b2, b3 = _UNIT_ROOT_5PCT
    return b0 + b1 / rows + b2 / rows**2 + b3 / rows**3


def _mean_zero_test(
    residuals: np.ndarray,
    max_order: int,
    diagnostic_lags: int | None = None,
    level: float = _ADEQUACY_LEVEL,
) -> dict[str, Any]:
    """
    Test that the mean of ``residuals`` is zero, allowing for autocorrelation.

    The residuals are regressed on a constant and their first ``p`` lags,
    ``e[t] = c + a_1 e[t-1] + ... + a_p e[t-p] + u[t]``, with ``p`` chosen by AIC
    from 0 to ``max_order`` (``_ar_order_by_aic``). The mean of a stationary
    autoregression is ``c / (1 - a_1 - ... - a_p)``, so the mean is zero exactly
    when ``c`` is zero, and the test is the t test of the intercept. With ``p = 0``
    it is the one-sample t test.

    The test concludes only when what it assumes can be checked:

    1. **A fixed mean.** With a unit root, ``a_1 + ... + a_p = 1``, the intercept is
       a drift and the residuals have no mean. The Dickey-Fuller t statistic of the
       same regression, ``(sum(a) - 1) / se``, must be below its 5% critical value;
       otherwise a unit root is not rejected.
    2. **Enough lags.** The errors ``u`` must not depend on earlier residuals: the F
       test that lags ``p + 1`` to ``diagnostic_lags`` add nothing (``_adequacy``)
       must not reject at ``level``.

    When a check fails, ``conclusive`` is False and ``reason`` says why; the
    statistic and the p-value are still returned, for the record.

    The regression is fitted to the residuals less their median, in units of their
    largest absolute deviation, so the result does not depend on the units, and the
    intercept and its variance are carried back from that fit (the variance from
    the singular values of the design, ``_form_variance``).

    Parameters
    ----------
    residuals : np.ndarray
        One-dimensional, finite.
    max_order : int
        Largest autoregressive order tried.
    diagnostic_lags : int, optional
        Largest lag of the F test. By default ``_diagnostic_lags(max_order, m)``
        for ``m`` errors.
    level : float, default=0.01
        Level of that F test.

    Returns
    -------
    dict
        ``statistic`` (the t statistic of the intercept), ``pvalue`` (two-sided,
        Student's t), ``ar_order`` (the order chosen), ``degrees_of_freedom`` (rows
        less the rank of the design), ``method``, ``conclusive``, ``reason``,
        ``unit_root_statistic``, ``unit_root_critical_value``,
        ``adequacy_pvalue`` and ``adequacy_lags``. Constant residuals have no
        spread to test against: the p-value is 1 when they are all zero and 0
        otherwise. So it is for residuals that the autoregression fits exactly,
        where the intercept is compared with ``_ZERO_INTERCEPT``.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> shocks = rng.standard_normal(400)
    >>> persistent = np.zeros(400)
    >>> for t in range(1, 400):
    ...     persistent[t] = 0.8 * persistent[t - 1] + shocks[t]
    >>> test = _mean_zero_test(persistent, max_order=10)
    >>> test["ar_order"] >= 1, bool(test["pvalue"] > 0.05), test["conclusive"]
    (True, True, True)
    >>> trend = _mean_zero_test(np.arange(50.0) - 24.5, max_order=5)
    >>> trend["conclusive"], trend["reason"][:38]
    (False, 'the fitted autoregression has a unit r')
    """
    from scipy import stats

    n = len(residuals)
    result: dict[str, Any] = {
        "statistic": 0.0,
        "pvalue": 1.0,
        "ar_order": 0,
        "degrees_of_freedom": n - 1,
        "method": "t test of the intercept of an autoregression, order by AIC",
        "conclusive": True,
        "reason": None,
        "unit_root_statistic": None,
        "unit_root_critical_value": None,
        "adequacy_pvalue": None,
        "adequacy_lags": None,
    }
    z, scale = _standardise(residuals, centre=True)
    if scale == 0.0:
        mean = float(residuals[0])
        if mean != 0:
            result.update(statistic=math.copysign(math.inf, mean), pvalue=0.0)
        return result

    order = _ar_order_by_aic(z, max_order)
    fit = _fit_autoregression(z, order)
    rows = len(fit.residuals)
    dof = rows - fit.rank
    coefficient_sum = float(np.sum(fit.coefficients[1:]))
    # residuals = median + scale * z, so in units of the scale the intercept of the
    # regression of the residuals on their own lags is shift * (1 - sum(a)) + b0
    shift = float(np.median(residuals)) / scale
    intercept_form = np.concatenate(([1.0], np.full(order, -shift)))
    intercept = shift + float(intercept_form @ fit.coefficients)
    result.update(ar_order=order, degrees_of_freedom=dof)

    if fit.exact:
        # No error is left to measure the intercept against
        if order and coefficient_sum >= _UNIT_SUM:
            return {
                **result,
                "statistic": math.nan,
                "pvalue": math.nan,
                "conclusive": False,
                "reason": (
                    f"the fitted autoregression has a unit root (its {order} coefficient(s) "
                    f"sum to {coefficient_sum:.6g}), so the residuals have no fixed mean: "
                    "they trend or wander"
                ),
            }
        if abs(intercept) > _ZERO_INTERCEPT:
            result.update(statistic=math.copysign(math.inf, intercept), pvalue=0.0)
        return result

    error_variance = float(fit.residuals @ fit.residuals) / dof
    weight, estimable = _form_variance(fit.design, intercept_form)
    if not estimable or weight <= 0:
        return {
            **result,
            "statistic": math.nan,
            "pvalue": math.nan,
            "conclusive": False,
            "reason": (
                "the intercept of the autoregression is not identified: the lagged "
                "residuals are linearly dependent"
            ),
        }
    statistic = intercept / math.sqrt(error_variance * weight)
    result.update(statistic=float(statistic), pvalue=float(2 * stats.t.sf(abs(statistic), dof)))

    reasons = []
    if order:
        sum_form = np.concatenate(([0.0], np.ones(order)))
        sum_weight = _form_variance(fit.design, sum_form)[0]
        critical = _unit_root_critical_value(rows)
        unit_root = (
            (coefficient_sum - 1.0) / math.sqrt(error_variance * sum_weight)
            if sum_weight > 0
            else math.inf
        )
        result.update(unit_root_statistic=float(unit_root), unit_root_critical_value=critical)
        if unit_root > critical:
            reasons.append(
                f"a unit root is not rejected (Dickey-Fuller statistic {unit_root:.2f}, 5% "
                f"critical value {critical:.2f}), so the residuals may have no fixed mean: "
                "they trend or wander"
            )
    lags = _diagnostic_lags(max_order, rows) if diagnostic_lags is None else diagnostic_lags
    check = _adequacy(z, order, lags, level)
    result.update(adequacy_pvalue=check["p_value"], adequacy_lags=check["lags"])
    if not check["adequate"]:
        reasons.append(
            f"lags {order + 1} to {lags} add to the AR({order}) fit (F test "
            f"p={check['p_value']:.4f}): the residuals depend on values further back than "
            f"the {max_order} lag(s) tried"
            if check["checked"]
            else f"the AR({order}) fit could not be tested for the lags it leaves out"
        )
    if reasons:
        result.update(conclusive=False, reason="; ".join(reasons))
    return result


@renamed_keywords(significance="alpha")
@keyword_only_after(1)
def gate_residual_diagnostics(
    residuals: ArrayLike,
    max_lag: int = 10,
    alpha: float = 0.05,
    halt_on_autocorr: bool = False,
    halt_on_normality: bool = False,
    *,
    halt_on_bias: bool = True,
) -> GateResult:
    """
    Check residual quality via diagnostic tests.

    This gate runs three diagnostic tests on model residuals:

    1. **Ljung-Box test** [T1]: Detects residual autocorrelation
       - H₀: Residuals are white noise
       - Significant autocorrelation suggests model misspecification
       - Custom implementation to avoid statsmodels dependency

    2. **Jarque-Bera test** [T1]: Detects non-normality
       - H₀: Residuals are normally distributed
       - Non-normality may affect confidence intervals
       - Uses scipy.stats.jarque_bera

    3. **Mean-zero t-test** [T1]: Detects systematic bias
       - H₀: Mean(residuals) = 0
       - Non-zero mean indicates biased predictions
       - Allows autocorrelated residuals: the residuals are regressed on a
         constant and their own lags (the order is chosen by AIC, up to
         ``min(max_lag, n // 10)``), and the test is the t test of the
         intercept. When AIC chooses no lag, it is the one-sample t test
         (``scipy.stats.ttest_1samp``).
       - Concludes only when the residuals have a fixed mean and the lags
         describe them (see Notes). Otherwise the test is inconclusive, and
         the gate gives WARN where it would give HALT.

    Parameters
    ----------
    residuals : array-like
        Model residuals (actuals - predictions), consecutive in time
    max_lag : int, default=10
        Maximum lag for Ljung-Box test. Higher values test more lags
        but reduce power. Also the largest autoregressive order tried in the
        test of the mean, where it is capped at ``n // 10``. **Set it to the
        length of the season or more when the residuals may be seasonal.**
        With 0 the test of the mean is the one-sample t test (the Ljung-Box
        test then uses one lag).
    alpha : float, default=0.05
        Significance level of each of the three tests [T3]
    halt_on_autocorr : bool, default=False
        If True, HALT on significant autocorrelation; otherwise WARN
    halt_on_normality : bool, default=False
        If True, HALT on non-normality; otherwise WARN
    halt_on_bias : bool, default=True
        If True, HALT on a mean that differs significantly from zero;
        otherwise WARN. Keyword-only.

        .. versionadded:: 2.6.0

    Returns
    -------
    GateResult
        - PASS: All tests pass
        - WARN: Some tests fail but not configured to HALT, or the test of the
          mean is inconclusive
        - HALT: Tests fail and configured to HALT
        - SKIP: Insufficient data (n < 30)

        ``details["tests"]["mean_zero"]`` holds ``statistic``, ``pvalue``,
        ``mean``, ``std``, ``ar_order`` (the number of lags AIC chose),
        ``degrees_of_freedom``, ``method``, ``conclusive``, ``reason`` (why
        it is not), ``unit_root_statistic``, ``unit_root_critical_value``,
        ``adequacy_pvalue``, ``adequacy_lags`` and ``significant`` (a
        conclusive test that rejects). Each test also holds its p-value under
        ``p_value``, the key of 2.5.0, until 3.0.0. ``details["alpha"]`` is
        the level, also under ``significance`` until 3.0.0.
        ``details["failing_tests"]`` names the tests that reject and
        ``details["inconclusive_tests"]`` those that could not conclude.

    Raises
    ------
    ValueError
        If ``residuals`` holds complex values or a value that is not finite or
        is not one-dimensional, or if ``max_lag`` is not an integer of at least 0.

    Notes
    -----
    **The three tests are not corrected for one another.** Each runs at
    ``alpha``, so the chance that at least one rejects on residuals that
    are fine is larger than ``alpha``: about three times it when each
    test holds its level, and more in a short sample, where they do not.
    Gaussian white noise was WARN or HALT in 14.5% of 20,000 series of 200
    rows and in 17.2% of series of 50 rows (HALT: 5.5% and 6.6%).

    **When the test of the mean is inconclusive.** The t test of the intercept
    is a test of the mean only if the residuals have one, and its standard
    error is right only if the fitted lags leave no autocorrelation. Both are
    checked, and the test of the mean cannot HALT when either fails:

    - *A unit root is not rejected* (the Dickey-Fuller t statistic of the
      fitted autoregression is above its 5% critical value). Residuals that
      trend or wander have no fixed mean: ``np.arange(50.0) - 24.5`` has a
      sample mean of exactly zero and an intercept of exactly 1.
    - *The fit leaves lags out* (an F test that lags ``p + 1`` to
      ``min(max_lag + 10, m // 4)`` add nothing to the autoregression of order
      ``p`` with ``m`` errors, at the 1% level, or a fit too short to test).
      This is how a season longer than ``max_lag`` shows. On zero-mean
      residuals with ``x[t] = 0.8 * x[t - 12] + e[t]`` and 240 rows, the
      default ``max_lag=10`` gave HALT in 0.0% of 20,000 series (release
      2.5.0: 46.3%) and an inconclusive test in 100.0%. With ``max_lag=12``
      the gate was HALT in 4.9%, and the test was still inconclusive in 90.9%
      of series: twenty seasons are too few to reject a unit root. With 480
      rows it was HALT in 6.8%, above the level, and inconclusive in 76.4%.

    **Size of the test of the mean.** At the 5% level, zero-mean AR(1)
    residuals of 200 rows were HALTed in 5.5%, 5.5%, 5.9% and 7.1% of 20,000
    series at coefficients 0, 0.3, 0.6 and 0.9 (release 2.5.0: 4.9%, 14.7%,
    32.5% and 65.7%). **In short samples the test rejects too often**: 6.6%,
    8.8%, 7.7% and 7.5% with 50 rows. A random walk of 200 rows was HALTed in
    4.8% (2.5.0: 94.5%), and the errors of a three-step forecast in 3.2%
    (2.5.0: 25.7%).

    The price is power where residuals are persistent and few. A mean three
    standard errors from zero was found in 84%, 81% and 66% of series of 200
    rows at coefficients 0, 0.6 and 0.9, and in 81%, 65% and 16% of series of
    50 rows, where at coefficient 0.9 the test is inconclusive for 84% of
    zero-mean series.
    The scripts and their outputs are in
    ``docs/audits/evidence_2.6.0/gates/`` (``residual_mean_test.py``).

    .. versionchanged:: 2.6.0
       The test of the mean allows autocorrelated residuals, and is
       inconclusive where its assumptions fail. Through 2.5.0 it was the
       one-sample t test, which assumes independent residuals: on the
       zero-mean AR(1) residuals of 200 rows above it rejected, and the gate
       HALTed, in 32.5% of series at coefficient 0.6 and 65.7% at 0.9.
       Residuals for which AIC chooses no lag get the same statistic and
       p-value as before. Complex residuals and a negative ``max_lag`` raise
       ``ValueError``; ``max_lag=0`` gives the one-sample t test, where it
       gave one lag.

    Knowledge Tiers
    ---------------
    [T1] Ljung-Box: Ljung & Box (1978). Biometrika 65(2), 297-303.
    [T1] Jarque-Bera: Jarque & Bera (1987). International Statistical Review 55(2).
    [T1] t-test: Standard hypothesis testing
    [T3] alpha=0.05 default is conventional but arbitrary

    Example
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y_actual = rng.standard_normal(100)
    >>> y_predicted = y_actual + rng.standard_normal(100) * 0.1
    >>> residuals = y_actual - y_predicted
    >>> result = gate_residual_diagnostics(residuals, max_lag=10)
    >>> result.status.name in {"PASS", "WARN", "HALT", "SKIP"}
    True
    >>> isinstance(result.details["failing_tests"], list)
    True

    Residuals that trend have no mean to test, whatever their average:

    >>> trend = gate_residual_diagnostics(np.arange(50.0) - 24.5)
    >>> trend.status.name, trend.details["inconclusive_tests"]
    ('WARN', ['mean_zero'])

    See Also
    --------
    predictive_signal_test : Run before residual diagnostics for signal check.
    dm_test : Uses similar autocorrelation concepts via HAC variance.
    """
    from scipy import stats

    residuals = _real_series("residuals", residuals)
    max_lag = _require_integer("max_lag", max_lag)
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")

    n = len(residuals)

    # Minimum sample size for reliable tests
    MIN_SAMPLES = 30

    if n < MIN_SAMPLES:
        return GateResult(
            name="residual_diagnostics",
            status=GateStatus.SKIP,
            message=f"Insufficient data: n={n} < {MIN_SAMPLES} required for residual tests",
            details={"n_samples": n, "min_required": MIN_SAMPLES},
            recommendation="Collect more data before running residual diagnostics",
        )

    # The Ljung-Box test needs at least one lag, and no more than n / 3 (rule of thumb)
    ljung_box_lags = max(1, min(max_lag, n // 3))
    mean_order = min(max_lag, n // 10)

    # === Run diagnostic tests ===
    test_results: dict[str, dict[str, Any]] = {}
    failing_tests: list[str] = []
    inconclusive_tests: list[str] = []

    # The three statistics do not depend on the units of the residuals; computing them
    # on residuals of largest absolute value 1 keeps squares from under- or overflowing
    unit_free = _standardise(residuals, centre=False)[0]

    # 1. Ljung-Box test for autocorrelation
    lb_stat, lb_pval = _ljung_box_test(unit_free, ljung_box_lags)
    test_results["ljung_box"] = {
        "statistic": lb_stat,
        "pvalue": lb_pval,
        "max_lag": ljung_box_lags,
        "significant": lb_pval < alpha,
    }
    if lb_pval < alpha:
        failing_tests.append("ljung_box")

    # 2. Jarque-Bera test for normality
    jb_stat, jb_pval = stats.jarque_bera(unit_free)
    test_results["jarque_bera"] = {
        "statistic": float(jb_stat),
        "pvalue": float(jb_pval),
        "skewness": float(stats.skew(unit_free)),
        "kurtosis": float(stats.kurtosis(unit_free)),
        "significant": jb_pval < alpha,
    }
    if jb_pval < alpha:
        failing_tests.append("jarque_bera")

    # 3. Mean-zero t-test, with the residuals' own lags as regressors
    mean_test = _mean_zero_test(
        residuals,
        max_order=mean_order,
        diagnostic_lags=_diagnostic_lags(max_lag, n - mean_order),
    )
    rejects = bool(mean_test["conclusive"] and mean_test["pvalue"] < alpha)
    test_results["mean_zero"] = {
        **mean_test,
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals, ddof=1)),
        "significant": rejects,
    }
    if rejects:
        failing_tests.append("mean_zero")
    if not mean_test["conclusive"]:
        inconclusive_tests.append("mean_zero")

    # === Determine gate status ===
    # The old key beside the canon's, until 3.0.0 (ADR 0003, decision 4)
    for check in test_results.values():
        check["p_value"] = check["pvalue"]
    details = {
        "n_samples": n,
        "alpha": alpha,
        "significance": alpha,
        "tests": test_results,
        "failing_tests": failing_tests,
        "inconclusive_tests": inconclusive_tests,
    }
    inconclusive_note = (
        f"The test of the mean is inconclusive: {mean_test['reason']}."
        if inconclusive_tests
        else ""
    )

    if not failing_tests and not inconclusive_tests:
        return GateResult(
            name="residual_diagnostics",
            status=GateStatus.PASS,
            message="All residual diagnostics passed",
            metric_value=0.0,
            threshold=alpha,
            details=details,
        )

    # Check which failures warrant HALT vs WARN
    halt_reasons = []
    if "ljung_box" in failing_tests and halt_on_autocorr:
        halt_reasons.append("autocorrelation")
    if "jarque_bera" in failing_tests and halt_on_normality:
        halt_reasons.append("non-normality")
    if "mean_zero" in failing_tests and halt_on_bias:
        halt_reasons.append("bias")

    if halt_reasons:
        return GateResult(
            name="residual_diagnostics",
            status=GateStatus.HALT,
            message=f"Residual diagnostics failed: {', '.join(halt_reasons)}",
            metric_value=float(len(failing_tests)),
            threshold=alpha,
            details=details,
            recommendation=(
                "Investigate model specification. "
                + (
                    "Autocorrelation suggests missing temporal structure. "
                    if "autocorrelation" in halt_reasons
                    else ""
                )
                + ("Bias suggests systematic prediction error. " if "bias" in halt_reasons else "")
                + (
                    "Non-normality may affect confidence intervals. "
                    if "non-normality" in halt_reasons
                    else ""
                )
                + inconclusive_note
            ).strip(),
        )

    # WARN for failures without halt flags, and for a test that could not conclude
    parts = []
    if failing_tests:
        parts.append(f"{len(failing_tests)} test(s) failed")
    if inconclusive_tests:
        parts.append("the test of the mean is inconclusive")
    review = (
        f"Review failing tests: {', '.join(failing_tests)}. "
        "These may not be critical but warrant investigation. "
        if failing_tests
        else ""
    )
    remedy = (
        " If the residuals are seasonal, set max_lag to the length of the season or more."
        if inconclusive_tests
        else ""
    )
    return GateResult(
        name="residual_diagnostics",
        status=GateStatus.WARN,
        message=f"Residual diagnostics: {'; '.join(parts)}",
        metric_value=float(len(failing_tests)),
        threshold=alpha,
        details=details,
        recommendation=(review + inconclusive_note + remedy).strip(),
    )


# =============================================================================
# Theoretical Bounds Gate
# =============================================================================


def _tolerance_ratio(tolerance: float) -> float:
    """
    Return ``tolerance`` as a ratio of at least 1, or raise ``ValueError``.

    Through 2.5.0 ``gate_theoretical_bounds`` read ``tolerance`` as a fraction: 0.10
    meant HALT below ``0.90 * bound``. A value below 1 is still read that way, with a
    ``FutureWarning``, and becomes the ratio ``1 / (1 - tolerance)``. The warning
    prints that ratio in full, so that passing it gives the same threshold.

    Examples
    --------
    >>> _tolerance_ratio(1.25)
    1.25
    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", FutureWarning)
    ...     ratio = _tolerance_ratio(0.2)
    >>> round(ratio, 12)
    1.25
    """
    require_not_nan(tolerance=tolerance)
    if tolerance >= 1:
        return float(tolerance)
    if tolerance < 0:
        raise ValueError(
            f"tolerance must be a ratio of at least 1 (HALT below bound / tolerance), "
            f"got {tolerance!r}"
        )
    ratio = 1.0 / (1.0 - float(tolerance))
    warnings.warn(
        f"gate_theoretical_bounds: tolerance={tolerance!r} is below 1, so it is read as the "
        f"fraction it was through 2.5.0 (HALT below {1 - tolerance:g} times the bound). "
        f"tolerance is a ratio now, as in gate_synthetic_ar1 and check_against_ar1_bounds: "
        f"pass tolerance={ratio!r} for the same rule. A value below 1 will raise "
        f"ValueError in 3.0.0.",
        FutureWarning,
        stacklevel=find_stack_level(),
    )
    return ratio


@dataclass(frozen=True)
class _OneStepFit:
    """
    The autoregression a gate fits to a series to learn what its own past predicts.

    ``errors`` are the residuals in the units of the series, zero when the fit is
    ``exact``. ``coefficients`` holds the coefficient of each lag, nearest first.
    ``adequacy`` is the result of ``_adequacy`` on the residuals.
    """

    order: int
    coefficients: list[float]
    errors: np.ndarray
    exact: bool
    adequacy: dict[str, Any]


def _one_step_fit(series: np.ndarray, max_lag: int) -> _OneStepFit:
    """
    Fit an autoregression to ``series``, the order by AIC from 0 to ``min(max_lag, n // 10)``.

    The series is centred on its median and divided by its largest absolute
    deviation first, so neither its units nor its level change the fit. The
    fit is tested for the lags it leaves out (``_adequacy``).

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> shocks = rng.standard_normal(600)
    >>> y = np.zeros(600)
    >>> for t in range(1, 600):
    ...     y[t] = 0.7 * y[t - 1] + shocks[t]
    >>> fit = _one_step_fit(y, max_lag=10)
    >>> fit.order, round(fit.coefficients[0], 1), fit.adequacy["adequate"]
    (1, 0.7, True)
    >>> shifted = _one_step_fit(1e8 + 1e3 * y, max_lag=10)
    >>> shifted.order, bool(np.allclose(shifted.errors, 1e3 * fit.errors, atol=1e-4))
    (1, True)
    """
    n = len(series)
    z, scale = _standardise(series, centre=True)
    order = _ar_order_by_aic(z, min(max_lag, n // 10))
    fit = _fit_autoregression(z, order)
    lags = _diagnostic_lags(max_lag, len(fit.residuals))
    return _OneStepFit(
        order=order,
        coefficients=[float(c) for c in fit.coefficients[1:]],
        errors=fit.residuals * scale,
        exact=fit.exact,
        adequacy=_adequacy(z, order, lags),
    )


@keyword_only_after(0)
def gate_theoretical_bounds(
    model_mae: float,
    y_train: ArrayLike,
    tolerance: float | None = None,
    *,
    n_test: int | None = None,
    alpha: float = 0.05,
    max_lag: int = 10,
) -> GateResult:
    """
    Check whether a model's MAE is below what the series' own past allows.

    The gate fits an autoregression to the training series, its order chosen by
    AIC, and takes the mean absolute residual of that fit as the bound: an
    estimate of the expected absolute error of the best one-step forecast that
    uses only the series' own past values. A model whose out-of-sample MAE is
    clearly below the bound may have seen the outcome. "Clearly" has two parts:
    ``tolerance``, a margin for a model that is honestly a little better than
    the autoregression, and a margin for sampling error, because the bound and
    ``model_mae`` are both estimates.

    HALT when::

        model_mae < bound / tolerance - z * standard_error

    where ``z`` is the standard normal quantile of ``1 - alpha`` and
    ``standard_error = s * sqrt(1 / (m * tolerance**2) + 1 / n_test)``, with
    ``s`` the standard deviation of the absolute residuals and ``m`` their
    number. The first term is the sampling error of ``bound / tolerance`` and
    the second that of ``model_mae``.

    The value is a bound only for a one-step forecast that uses the series'
    own past. A forecast can honestly fall below it when the model uses
    another regressor, or when the test period is calmer than the training
    period: the correct model of ``y = 0.8 x + 0.6 e`` that uses ``x`` was
    HALTed in 98.6% of 20,000 series. Do not run this gate on such a model,
    and read a HALT as a reason to look, not as proof of leakage.

    Knowledge Tier: [T1] - an autoregression fitted by least squares, and a
    one-sided test of a difference of two means.

    Parameters
    ----------
    model_mae : float
        Model's out-of-sample MAE of one-step forecasts (must be computed on
        held-out data). Not negative.
    y_train : ArrayLike
        Training target series the autoregression is fitted to, consecutive in
        time. Requires n >= 30 samples.
    tolerance : float, default=1.1
        A ratio of at least 1: the gate can HALT only below ``bound / tolerance``.
        The same meaning as in ``gate_synthetic_ar1`` and
        ``check_against_ar1_bounds``. ``float("inf")`` switches the HALT off.

        .. versionchanged:: 2.6.0
           Through 2.5.0 this was a fraction with default 0.10 (HALT below
           ``0.90 * bound``). A value below 1 is still read as that fraction,
           with a ``FutureWarning``; it will raise in 3.0.0. The fraction ``f``
           is the ratio ``1 / (1 - f)``. A value of 1 or more could not HALT
           through 2.5.0 and can now: when it is passed and the result is HALT
           or WARN, a ``FutureWarning`` says so.
    n_test : int, optional
        The number of forecasts that ``model_mae`` is the mean of. Keyword-only.
        Without it the margin leaves out the sampling error of ``model_mae``:
        the gate warns with ``FutureWarning`` and HALTs too often when the test
        period is short (the best forecast of Gaussian white noise in 17.7% of
        series with 30 test rows, and in 37.3% with 5). It will be required in
        3.0.0.

        .. versionadded:: 2.6.0
    alpha : float, default=0.05
        The one-sided level of the sampling margin, in (0, 0.5]. Keyword-only.
        A nominal level: the margin is a normal approximation to the sampling
        error of two means (see Notes).

        .. versionadded:: 2.6.0
    max_lag : int, default=10
        The largest autoregressive order tried, capped at ``n // 10``.
        Keyword-only. **Set it to the length of the season or more when the
        series is seasonal**: a season the lags do not reach makes the bound too
        high (see Notes).

        .. versionadded:: 2.6.0

    Returns
    -------
    GateResult
        - PASS: ``model_mae`` is not below the threshold
        - HALT: ``model_mae`` is below the threshold
        - WARN: ``model_mae`` is below the threshold, but one of the three
          checks in the Notes fails: the bound or its margin may not apply
        - SKIP: insufficient data (n < 30); or ``model_mae`` is below
          ``bound / tolerance`` while the threshold is not positive, because the
          sampling margin is at least ``bound / tolerance``: no MAE could HALT,
          so the gate cannot tell

        ``threshold`` is the value below which the gate HALTs. ``details`` holds
        ``theoretical_mae`` (the bound), ``threshold``, ``tolerance`` (the
        ratio), ``standard_error``, ``margin`` (``z * standard_error``),
        ``alpha``, ``n_test``, ``n_residuals``, ``ar_order``, ``max_lag``,
        ``ar_coefficients`` (lag 1 first), ``sigma_innovation``,
        ``phi_estimate`` (the lag-1 autocorrelation of ``y_train``),
        ``n_samples``, ``ar1_assumption_warning`` (True when the autoregression
        leaves lags out or could not be tested for it; the key keeps its name
        from the AR(1) of earlier releases), ``adequacy_pvalue``,
        ``adequacy_lags``, ``margin_assumption_warning`` (True when the absolute
        residuals are autocorrelated), ``margin_pvalue`` and
        ``few_forecasts_warning`` (True when ``n_test`` is below 30).

    Raises
    ------
    ValueError
        If ``model_mae`` is negative or not finite, if ``y_train`` holds complex
        values or a value that is not finite or is not one-dimensional, if
        ``tolerance`` is NaN or negative, if ``n_test`` is not a positive
        integer, if ``alpha`` is not in (0, 0.5], or if ``max_lag`` is not an
        integer of at least 0.

    Warns
    -----
    FutureWarning
        If ``n_test`` is not given; if ``tolerance`` is below 1; if a
        ``tolerance`` of 1 or more is passed and the result is HALT or WARN.

    Notes
    -----
    1. The order ``p`` is chosen by AIC from 0 to ``min(max_lag, n // 10)``,
       every order fitted to the same rows. The series is centred and scaled
       first: the result does not depend on its units or its level.
    2. Least squares estimates the conditional mean, and the forecast with the
       smallest expected absolute error is the conditional median. Two
       forecasts stand in for it, and ``e`` are the errors of the one with the
       smaller mean absolute error: the fitted values of the regression of
       ``y[t]`` on a constant and ``y[t-1], ..., y[t-p]`` plus the median of
       their residuals (the conditional median when the innovations are
       identically distributed), and the median of the series (the conditional
       median when the series does not depend on its past). Measured with 500
       training and 500 test rows: the forecast 0 of independent zeros and
       ones (ones with probability 0.375), the best there is, was HALTed in
       0.2% of 20,000 series (release 2.5.0: 10.2%), and the conditional
       median of an AR(1) with exponential innovations in 0.1% (2.5.0: 65.2%).
    3. The bound is ``mean(|e|)``. It needs no assumption about the shape of
       the innovations; ``details["sigma_innovation"]`` is their standard
       deviation. A series the autoregression fits exactly has a bound of 0,
       which no MAE is below: PASS.
    4. ``standard_error`` treats the absolute errors as independent with the
       spread of the training residuals. The residuals of a fitted
       autoregression are a little smaller than the errors of a forecast, so
       the bound is a little low and the gate HALTs less often, not more.

    **Three things are checked, and the gate gives WARN where it would give
    HALT when one of them fails.** Rates are over 20,000 series per case
    (``docs/audits/evidence_2.6.0/gates/theoretical_bounds_oracle.py``); "the
    leak" is a forecast with half its weight on the outcome.

    - *The lags describe the series*: an F test that lags ``p + 1`` to
      ``min(max_lag + 10, m // 4)`` add nothing to the autoregression, at the
      1% level (``adequacy_pvalue``, ``adequacy_lags``). A season longer than
      ``max_lag`` fails it. On ``y[t] = 0.8 * y[t - 12] + e[t]`` with 150
      training and 100 test rows and the default ``max_lag=10``, the best
      forecast was HALT in 0.0% and WARN in 67.7% (release 2.5.0: HALT in
      99.7%), and the leak WARN in 100.0%: the gate cannot tell them apart.
      With ``max_lag=12`` the best forecast was HALT in 0.1% and the leak in
      97.3%. A series too short for its season is not always seen: with 60
      training rows of a weekly series, which leave 6 lags, the best forecast
      was HALT in 1.6% and WARN in 27.7%.
    - *The absolute errors are independent*: the Ljung-Box test of the
      absolute residuals at the same number of lags, at the 1% level
      (``margin_pvalue``). Volatility that clusters fails it, and the margin
      is then too small. On noise whose standard deviation switches between 1
      and 3, and on an AR(1) with GARCH(1,1) innovations (500 + 500 rows), the
      best forecast was HALT in 0.5% and 0.1% and WARN in 16.6% and 10.5%. The
      leak was WARN in 97.4% and 94.2%: on such series the gate seldom HALTs.
    - *There are at least 30 forecasts*: the margin is a normal approximation
      to a mean of ``n_test`` absolute errors. With innovations of -1, 0 and 1
      (probabilities 0.45, 0.10 and 0.45), 1,000 training rows and one
      forecast, whose error is exactly 0 in a tenth of the series, the best
      forecast was WARN in 10.2% of 20,000 series (release 2.5.0: HALT in
      10.3%). With 5 forecasts it was WARN in 4.3% (2.5.0: HALT in 8.4%),
      and with 30 it was HALT in 0.4%
      (``theoretical_bounds_short_test.py``).

    **The level** ``alpha`` **is nominal**: the margin is a normal
    approximation, with a spread estimated from the training residuals. For
    the forecast whose errors are the innovations, and ``tolerance=1`` so that
    only the margin separates it from the bound, the gate was not PASS in 2.2%
    to 4.6% of series across Gaussian, Laplace and Student t(3) AR(1) series
    of 100 + 100 to 2,000 + 2,000 rows, against a level of 5%; with the
    default tolerance it was HALT in at most 0.6%. A level shift in the middle
    of the training rows (3 standard deviations of the innovations) raised the
    first number to 17.1% and left the second at 0.1%.

    .. versionchanged:: 2.6.0
       The threshold has a sampling margin; the bound is the mean absolute
       error, about a median, of an autoregression whose order is chosen by
       AIC; ``max_lag`` is new; and a failed check gives WARN where there was
       HALT.
       Through 2.5.0 the bound was ``sigma * sqrt(2 / pi)`` from an AR(1),
       which is right for Gaussian innovations and one lag only, and the
       threshold was ``0.90 * bound`` whatever the sample sizes. The forecast
       whose errors are the innovations was HALTed in 13% to 14% of Gaussian
       AR(1) series with 100 training and 100 test rows, in 50% to 67% of
       series with Laplace innovations, in 56% to 94% with Student t(3)
       innovations, and in 61% to 76% of series from an AR(2) with
       coefficients 1.2 and -0.5. A negative ``model_mae`` and complex
       ``y_train`` raise ``ValueError``.

    Example
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y_train = np.zeros(300)
    >>> for t in range(1, 300):
    ...     y_train[t] = 0.7 * y_train[t - 1] + rng.standard_normal()
    >>> plausible = gate_theoretical_bounds(model_mae=0.85, y_train=y_train, n_test=100)
    >>> plausible.status.name
    'PASS'
    >>> too_good = gate_theoretical_bounds(model_mae=0.40, y_train=y_train, n_test=100)
    >>> too_good.status.name
    'HALT'
    >>> bool(too_good.threshold < too_good.details["theoretical_mae"] / 1.1)
    True

    See Also
    --------
    gate_synthetic_ar1 : Test on synthetic AR(1) with known parameters.
    gate_suspicious_improvement : Complementary improvement check.
    """
    from scipy import stats

    y = _real_series("y_train", y_train)
    require_finite(model_mae=model_mae)
    if model_mae < 0:
        raise ValueError(f"model_mae must be >= 0 (a mean absolute error), got {model_mae}")
    n = len(y)
    ratio = _tolerance_ratio(1.1 if tolerance is None else tolerance)
    if n_test is not None:
        n_test = _require_integer("n_test", n_test)
        if n_test < 1:
            raise ValueError(f"n_test must be >= 1, got {n_test}")
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not 0 < alpha <= 0.5:
        raise ValueError(f"alpha must be a number in (0, 0.5], got {alpha!r}")
    max_lag = _require_integer("max_lag", max_lag)
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")

    # Minimum sample size for reliable ACF estimation
    if n < 30:
        return GateResult(
            name="theoretical_bounds",
            status=GateStatus.SKIP,
            message=f"Insufficient data for AR(1) estimation (n={n}, need 30)",
            metric_value=model_mae,
            threshold=np.nan,
            details={"n_samples": n, "min_required": 30},
            recommendation="Collect more training data for theoretical bounds check.",
        )

    if n_test is None:
        warnings.warn(
            "gate_theoretical_bounds was called without n_test, the number of forecasts "
            "behind model_mae. The margin then leaves out the sampling error of model_mae, "
            "and the gate HALTs too often when the test period is short. Pass n_test=...; "
            "it will be required in 3.0.0.",
            FutureWarning,
            stacklevel=find_stack_level(),
        )

    # The residuals of an autoregression, its order by AIC, stand for the innovations
    acf = _compute_acf(y, max_lag=1)
    phi = acf[0] if len(acf) > 0 else 0.0
    fit = _one_step_fit(y, max_lag)
    order = fit.order
    # The forecast with the smallest absolute error is the median, not the mean
    absolute = np.abs(_median_forecast_errors(fit.errors, y[order:]))
    n_residuals = len(absolute)

    sigma_innovation = float(np.std(fit.errors, ddof=1))
    theoretical_mae = float(np.mean(absolute))
    limit = theoretical_mae / ratio

    # Sampling error of bound / tolerance (first term) and of the model's MAE (second)
    variance_terms = 1.0 / (n_residuals * ratio**2) + (1.0 / n_test if n_test else 0.0)
    standard_error = float(np.std(absolute, ddof=1)) * math.sqrt(variance_terms)
    margin = float(stats.norm.isf(float(alpha))) * standard_error
    threshold = limit - margin

    # Do the lags describe the series, and are the absolute errors independent?
    lags_fail = not fit.adequacy["adequate"]
    margin_lags = fit.adequacy["lags"]
    margin_p_value = None
    if 1 <= margin_lags < n_residuals and np.ptp(absolute) > 0:
        # In units of the largest one, so that the squares neither under- nor overflow
        margin_p_value = _ljung_box_test(absolute / np.max(absolute), margin_lags)[1]
    margin_fails = margin_p_value is not None and margin_p_value < _ADEQUACY_LEVEL
    doubts = []
    if lags_fail:
        doubts.append(
            f"lags {order + 1} to {fit.adequacy['lags']} add to the AR({order}) fit (F test "
            f"p={fit.adequacy['p_value']:.4f}), so the series has dynamics that "
            f"{min(max_lag, n // 10)} lag(s) do not describe"
            if fit.adequacy["checked"]
            else f"the AR({order}) fit could not be tested for the lags it leaves out"
        )
    if margin_fails:
        doubts.append(
            f"the absolute residuals are autocorrelated (Ljung-Box p={margin_p_value:.4f}), "
            "so their mean varies more from sample to sample than the margin allows"
        )
    # The margin is a normal approximation to a mean of n_test absolute errors
    few_forecasts = n_test is not None and n_test < _MIN_ORIGINS
    if few_forecasts:
        doubts.append(
            f"model_mae is the mean of {n_test} forecast error(s), fewer than {_MIN_ORIGINS}, "
            "so the normal approximation behind the margin is not reliable"
        )

    details = {
        "phi_estimate": float(phi),
        "ar_order": order,
        "max_lag": max_lag,
        "ar_coefficients": fit.coefficients,
        "sigma_innovation": sigma_innovation,
        "theoretical_mae": theoretical_mae,
        "threshold": threshold,
        "tolerance": ratio,
        "standard_error": standard_error,
        "margin": margin,
        "alpha": float(alpha),
        "n_test": n_test,
        "n_residuals": n_residuals,
        "n_samples": n,
        "ar1_assumption_warning": lags_fail,
        "adequacy_pvalue": fit.adequacy["p_value"],
        "adequacy_lags": fit.adequacy["lags"],
        "margin_assumption_warning": margin_fails,
        "margin_pvalue": margin_p_value,
        "few_forecasts_warning": few_forecasts,
    }
    if lags_fail:
        details["ar1_assumption_message"] = (
            f"{doubts[0][0].upper()}{doubts[0][1:]}; the bound may not apply."
        )

    below = (
        f"Model MAE ({model_mae:.4g}) is below the threshold ({threshold:.4g}): the bound "
        f"of an AR({order}) fit, {theoretical_mae:.4g}, divided by the tolerance {ratio:g}, "
        f"less a sampling margin of {margin:.4g}"
    )
    result: GateResult
    if threshold <= 0 < limit and model_mae < limit:
        result = GateResult(
            name="theoretical_bounds",
            status=GateStatus.SKIP,
            message=(
                f"Model MAE ({model_mae:.4g}) is below the bound over the tolerance "
                f"({limit:.4g}), but the sampling margin ({margin:.4g}) is at least as large: "
                f"with {n_residuals} training residuals and n_test={n_test} no MAE could "
                f"HALT, so the gate cannot tell"
            ),
            metric_value=model_mae,
            threshold=threshold,
            details=details,
            recommendation=(
                "Evaluate the model on more forecasts and pass their number as n_test."
            ),
        )
    elif model_mae < threshold and doubts:
        advice = []
        if lags_fail or margin_fails:
            advice.append(
                "A model that uses dynamics the autoregression misses (a long lag, a season) "
                "can honestly fall below this bound: set max_lag to the length of the season "
                "or more, or compare the model with a time-series model that has those terms."
            )
        if few_forecasts:
            advice.append(
                f"Evaluate the model on at least {_MIN_ORIGINS} forecasts and pass their "
                "number as n_test."
            )
        tail = "the bound may not apply" if lags_fail or margin_fails else "this is no HALT"
        result = GateResult(
            name="theoretical_bounds",
            status=GateStatus.WARN,
            message=f"{below}. But {'; and '.join(doubts)}: {tail}",
            metric_value=model_mae,
            threshold=threshold,
            details=details,
            recommendation=" ".join([*advice, "Check the features for leakage as well."]),
        )
    elif model_mae < threshold:
        result = GateResult(
            name="theoretical_bounds",
            status=GateStatus.HALT,
            message=below,
            metric_value=model_mae,
            threshold=threshold,
            details=details,
            recommendation=(
                "The model is more accurate than a forecast from the series' own past can "
                "be expected to be. Investigate for: (1) data leakage in features, "
                "(2) evaluation on rows the model was fitted to, (3) target encoding. "
                "A model with another regressor can honestly fall below this bound."
            ),
        )
    else:
        # PASS - model MAE is plausible
        status_msg = "Model MAE is within theoretical bounds"
        if lags_fail:
            status_msg += " (note: the series depends on lags the autoregression leaves out)"
        if margin_fails:
            status_msg += " (note: the absolute residuals are autocorrelated)"
        result = GateResult(
            name="theoretical_bounds",
            status=GateStatus.PASS,
            message=status_msg,
            metric_value=model_mae,
            threshold=threshold,
            details=details,
            recommendation="",
        )

    if (
        tolerance is not None
        and math.isfinite(ratio)
        and tolerance >= 1
        and result.status in (GateStatus.HALT, GateStatus.WARN)
    ):
        warnings.warn(
            f"gate_theoretical_bounds: tolerance={tolerance!r} is read as a ratio (the gate "
            f"can HALT below bound / tolerance, less the sampling margin), and this result "
            f"is {result.status.name}. Through 2.5.0 a tolerance of 1 or more could not "
            f"HALT; pass tolerance=float('inf') to switch the HALT off. This notice is "
            f"given until 3.0.0.",
            FutureWarning,
            stacklevel=find_stack_level(),
        )
    return result


# =============================================================================
# Gate Runner
# =============================================================================


GateFunction = Callable[..., GateResult]


def run_gates(
    gates: list[GateResult],
) -> ValidationReport:
    """
    Aggregate gate results into a validation report.

    Parameters
    ----------
    gates : list[GateResult]
        Pre-computed gate results

    Returns
    -------
    ValidationReport
        Aggregated validation report

    Example
    -------
    >>> actuals = np.cumsum(np.random.default_rng(0).standard_normal(200))
    >>> results = [
    ...     gate_suspicious_improvement(model_metric=0.8, baseline_metric=1.0, actuals=actuals),
    ...     gate_temporal_boundary(train_end_idx=99, test_start_idx=105, horizon=5),
    ... ]
    >>> report = run_gates(results)
    >>> report.status in {"HALT", "WARN", "PASS"}
    True
    >>> len(report.gates)
    2
    """
    return ValidationReport(gates=gates)


# =============================================================================
# Regime-Stratified Validation
# =============================================================================


@dataclass(frozen=True, slots=True, eq=False)
class StratifiedValidationReport:
    """
    Validation report with regime stratification.

    Provides both overall gate results and per-regime breakdowns,
    exposing issues that aggregate metrics might hide.

    Attributes
    ----------
    overall : ValidationReport
        Gate results on full dataset
    by_regime : Dict[str, ValidationReport]
        Gate results per regime
    regime_counts : Dict[str, int]
        Sample counts per regime
    masked_regimes : List[str]
        Regimes with n < min_n (excluded from stratification)

    Knowledge Tier: [T2] - Regime-conditional evaluation from myga-forecasting-v4

    Notes
    -----
    Only numeric gates (gate_suspicious_improvement, gate_theoretical_bounds)
    are run per-regime. Gates requiring model fitting (shuffled_target,
    synthetic_ar1) are only run overall.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    overall: ValidationReport
    by_regime: dict[str, ValidationReport]
    regime_counts: dict[str, int]
    masked_regimes: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping (nests overall + per-regime reports)."""
        return result_to_dict(self)

    @property
    def status(self) -> str:
        """
        Overall status: HALT if any HALT, WARN if any WARN, PASS if any PASS, else SKIP.

        Checks both overall and per-regime results.
        """
        gates = list(self.overall.gates)
        for report in self.by_regime.values():
            gates.extend(report.gates)
        return _aggregate_status(gates)

    def summary(self) -> str:
        """Return human-readable summary with regime breakdown."""
        lines = [
            "=" * 60,
            "STRATIFIED VALIDATION REPORT",
            "=" * 60,
            "",
            "OVERALL RESULTS:",
        ]

        for gate in self.overall.gates:
            lines.append(f"  {gate}")

        if self.by_regime:
            lines.append("")
            lines.append("-" * 60)
            lines.append("PER-REGIME RESULTS:")

            for regime, report in sorted(self.by_regime.items()):
                n = self.regime_counts.get(regime, 0)
                lines.append(f"  [{regime}] (n={n}):")
                for gate in report.gates:
                    lines.append(f"    {gate}")

        if self.masked_regimes:
            lines.append("")
            lines.append(f"MASKED REGIMES (insufficient data): {self.masked_regimes}")

        lines.extend(
            [
                "",
                "=" * 60,
                f"OVERALL STATUS: {self.status}",
                "=" * 60,
            ]
        )

        return "\n".join(lines)


@keyword_only_after(0)
def run_gates_stratified(
    overall_gates: list[GateResult],
    actuals: ArrayLike,
    predictions: ArrayLike,
    regimes: np.ndarray | Literal["auto"] | None = None,
    min_n_per_regime: int = 10,
    volatility_window: int = 13,
    improvement_threshold: float = 0.20,
    warning_threshold: float = 0.10,
    *,
    max_lag: int = 10,
) -> StratifiedValidationReport:
    """
    Run validation gates overall + stratified by regime.

    Provides regime-conditional validation to expose issues hidden
    by aggregate metrics. One gate is run per regime:
    ``gate_suspicious_improvement``, on the model's errors and the errors of
    the persistence forecast ``actuals[t - 1]`` over the rows of that regime.

    Knowledge Tier: [T2] - Regime-conditional evaluation from myga-forecasting-v4

    Parameters
    ----------
    overall_gates : List[GateResult]
        Pre-computed gate results for overall dataset
    actuals : ArrayLike
        Actual values, consecutive in time (for regime classification and
        per-regime metrics). The persistence forecast of row ``t`` is
        ``actuals[t - 1]``, so row 0 enters no per-regime metric.
    predictions : ArrayLike
        Model predictions (for per-regime metrics)
    regimes : array | "auto" | None, default=None
        Regime labels:
        - None: No stratification (returns overall only)
        - "auto": the volatility regime of each row, from the
          ``volatility_window`` changes that end one row earlier. The cut-offs
          between LOW, MED and HIGH are percentiles of that rolling volatility
          over the whole series, as in :func:`classify_volatility_regime`.
        - array: one label per row. Labels chosen with a row's own outcome
          make the per-regime comparison conditional on that outcome.
    min_n_per_regime : int, default=10
        Minimum samples per regime. Below this, regime is masked.
    volatility_window : int, default=13
        Window for auto volatility classification (13 weeks ~ 1 quarter)
    improvement_threshold : float, default=0.20
        ``threshold`` of the per-regime ``gate_suspicious_improvement`` (HALT)
    warning_threshold : float, default=0.10
        ``warn_threshold`` of the per-regime ``gate_suspicious_improvement`` (WARN)
    max_lag : int, default=10
        Largest autoregression order to try for the shared reference forecast.
        Set it to the length of the season or more for seasonal series.
        The order is also capped at ``len(actuals) // 10``.

    Returns
    -------
    StratifiedValidationReport
        Overall + per-regime gate results

    Raises
    ------
    ValueError
        If ``max_lag`` is not a non-negative integer.

    Notes
    -----
    Regime stratification exposes issues that aggregate metrics hide:
    - Model may pass overall but fail in HIGH volatility regime
    - FLAT direction regime may have artificially good metrics
    - Per-regime sample sizes affect reliability

    **What a regime is judged against.** An autoregression (order by AIC, at
    most ``max_lag`` lags) is fitted once to the whole of ``actuals``, and each regime's
    improvement is compared with what that forecast from the series' own past
    gains over persistence *on the rows of that regime*, by the rule of
    ``gate_suspicious_improvement``. One expectation for the whole series
    would be wrong in both directions: a correct forecast gains more in one
    regime than in another, and a leak confined to a regime where little can
    be gained would pass. ``details["expectation_from"]`` is ``"regime"``;
    ``"series"`` when persistence has no error on the regime's scored rows;
    or ``"thresholds"`` when the series has 31 rows or fewer and the regime is
    judged against the two thresholds directly. ``details["expectation_rows"]``
    is the number of rows the expectation rests on.

    Measured over 4,000 series per case
    (``docs/audits/evidence_2.6.0/gates/suspicious_improvement_oracle.py``).
    For the exact conditional mean of an AR(1) with coefficient 0, 0.3, 0.5 or
    0.9 and 200 or 500 rows the report was HALT in 0.0% of series and WARN in
    0.0%, and for a forecast with half its weight on the outcome it was HALT
    in 99.7% to 99.9%. With regimes that depend on the previous value (white
    noise of 5,000 rows, regimes by the size of the previous value) the
    forecast 0 was HALT in 0.0%, and a leak in one regime only in 99.7%.

    With the default ``max_lag=10``, a series with a longer season can get WARN
    because the autoregression misses that season. Increase ``max_lag`` to
    include it. A series too short for its season is not always seen: of
    weekly series of 62 rows, which leave 6 lags, the best forecast was HALT
    in 15.1% and WARN in 81.4%.

    .. versionchanged:: 2.6.0
       Each regime is judged against what the series' own past predicts on its
       rows, and the per-regime ``details`` gain ``expectation_from`` and
       ``expectation_rows``. The keyword-only ``max_lag`` controls the largest
       order tried by the shared reference forecast. In 2.5.0 each regime's improvement was compared
       with 20% directly: the report was HALT for the conditional mean above
       in 100.0% of series at coefficient 0, in 85.2% to 86.6% at coefficient
       0.3, and in 100.0% of the white-noise series with regimes by the
       previous value.

    .. versionchanged:: 2.5.0
       Three corrections. The persistence error of a regime is
       ``|actuals[t] - actuals[t - 1]|`` over its rows; it was the mean absolute
       difference between consecutive rows of the regime, which can be many
       periods apart. With ``regimes="auto"`` a row's regime comes from the
       changes before it; the window used to include the row's own change, so
       the regime selected on the persistence error it was compared with.
       ``gate_theoretical_bounds`` is no longer run per regime: it fitted an
       AR(1) to the scattered rows of a regime. Through 2.4.1 the report was
       HALT for the exact conditional mean in 32 of those 50 series of 600 rows.

    Example
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> actuals = rng.standard_normal(200)
    >>> predictions = actuals + rng.standard_normal(200) * 0.3
    >>> overall = [
    ...     gate_suspicious_improvement(model_metric=0.8, baseline_metric=1.0, actuals=actuals),
    ... ]
    >>> report = run_gates_stratified(
    ...     overall_gates=overall, actuals=actuals, predictions=predictions, regimes="auto"
    ... )
    >>> report.status in {"HALT", "WARN", "PASS"}
    True

    """
    from temporalcv.regimes import (
        classify_volatility_regime,
        get_regime_counts,
        mask_low_n_regimes,
    )

    check_option_or("regimes", regimes, ("auto",), "an array with one label per row (or None)")
    max_lag = _require_integer("max_lag", max_lag)
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")
    actuals = np.asarray(actuals)
    predictions = np.asarray(predictions)

    # Create overall report
    overall_report = ValidationReport(gates=overall_gates)

    # If no stratification, return overall only
    if regimes is None:
        return StratifiedValidationReport(
            overall=overall_report,
            by_regime={},
            regime_counts={},
            masked_regimes=[],
        )

    require_finite(actuals=actuals, predictions=predictions)

    if actuals.ndim != 1 or predictions.shape != actuals.shape:
        raise ValueError(
            f"actuals and predictions must be 1-D arrays of one length; got shapes "
            f"{actuals.shape} and {predictions.shape}."
        )

    # Get regime labels
    if isinstance(regimes, str):
        # classify_volatility_regime labels row t from a window that ends with the
        # change into row t, which is the persistence error of row t. Moving the
        # labels one row forward makes the regime of a row a fact known before it.
        same_row = classify_volatility_regime(actuals, window=volatility_window, basis="changes")
        regime_labels = np.concatenate((["MED"], same_row[:-1])) if len(same_row) else same_row
    else:
        regime_labels = np.asarray(regimes)
        if regime_labels.shape != actuals.shape:
            raise ValueError(
                f"regimes must hold one label per row of actuals; got shape "
                f"{regime_labels.shape} for {actuals.shape}."
            )

    # Row 0 has no persistence forecast. Both error series start at row 1, so the
    # model and the baseline are compared on the same rows.
    model_errors = np.abs(actuals[1:] - predictions[1:])
    persistence_errors = np.abs(np.diff(actuals))

    # Get counts and mask low-n regimes
    regime_counts = get_regime_counts(regime_labels)
    masked_labels = mask_low_n_regimes(regime_labels, min_n=min_n_per_regime, mask_value="MASKED")

    # Identify masked regimes
    masked_regimes = [r for r, c in regime_counts.items() if c < min_n_per_regime]

    # What the series' own past predicts, fitted once to the consecutive series. A
    # series too short for it is judged against the two thresholds.
    reference = (
        _own_past_reference(_real_series("actuals", actuals), 1, "MAE", max_lag)
        if len(actuals) > _MIN_ORIGINS
        else None
    )

    # Run numeric gates per-regime
    by_regime: dict[str, ValidationReport] = {}
    unique_regimes = [r for r in np.unique(masked_labels) if r != "MASKED"]

    for regime in unique_regimes:
        regime_rows = (masked_labels == regime)[1:]
        if not regime_rows.any():
            by_regime[str(regime)] = ValidationReport(gates=[])
            continue

        # Compute per-regime metrics
        regime_model_mae = float(np.mean(model_errors[regime_rows]))
        regime_persistence_mae = float(np.mean(persistence_errors[regime_rows]))

        # Run numeric gates
        regime_gates: list[GateResult] = []

        # The rule of gate_suspicious_improvement, against the forecast from the series'
        # own past on the rows of this regime when the series is long enough for one
        if regime_persistence_mae > 0:
            regime_details: dict[str, Any] = {
                "model_mae": regime_model_mae,
                "baseline_mae": regime_persistence_mae,
                "improvement_ratio": 1 - regime_model_mae / regime_persistence_mae,
                "regime": str(regime),
                "n_rows": int(regime_rows.sum()),
            }
            ratio, source, rows_used = math.nan, "thresholds", 0
            if reference is not None:
                # The reference has no error for the first rows, which serve as lags
                scored = regime_rows[reference.first_row - 1 :]
                ratio, source, rows_used = reference.ratio(scored), "regime", int(scored.sum())
                if math.isnan(ratio):
                    ratio, source = reference.ratio(), "series"
                    rows_used = len(reference.errors)
            if reference is None or math.isnan(ratio):
                improvement_result = _improvement_against_thresholds(
                    regime_model_mae,
                    regime_persistence_mae,
                    improvement_threshold,
                    warning_threshold,
                    {**regime_details, "expectation_from": "thresholds"},
                )
            else:
                improvement_result = _improvement_against_own_past(
                    regime_model_mae,
                    regime_persistence_mae,
                    improvement_threshold,
                    warning_threshold,
                    {**regime_details, "expectation_from": source, "expectation_rows": rows_used},
                    reference,
                    ratio,
                )
            # Add regime context to message
            improvement_result = GateResult(
                name=improvement_result.name,
                status=improvement_result.status,
                message=f"[{regime}] {improvement_result.message}",
                metric_value=improvement_result.metric_value,
                threshold=improvement_result.threshold,
                details=improvement_result.details,
                recommendation=improvement_result.recommendation,
            )
            regime_gates.append(improvement_result)

        by_regime[str(regime)] = ValidationReport(gates=regime_gates)

    return StratifiedValidationReport(
        overall=overall_report,
        by_regime=by_regime,
        regime_counts=regime_counts,
        masked_regimes=masked_regimes,
    )


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Enums and dataclasses
    "GateStatus",
    "GateResult",
    "ValidationReport",
    "StratifiedValidationReport",
    "SignalTestResult",
    # The shuffled-target test, as a finding and as a gate
    "predictive_signal_test",
    # Gate functions
    "gate_signal_verification",
    "gate_synthetic_ar1",
    "gate_suspicious_improvement",
    "gate_temporal_boundary",
    "gate_residual_diagnostics",
    "gate_theoretical_bounds",
    # Runners
    "run_gates",
    "run_gates_stratified",
    # Internal helpers (exposed for testing)
]
