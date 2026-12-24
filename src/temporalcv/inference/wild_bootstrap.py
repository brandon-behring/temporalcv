"""
Wild Cluster Bootstrap for CV Fold Inference.

Inference for the mean of a test statistic across CV folds when the folds are
few. The p-value comes from a wild (sign-flip) bootstrap over folds; the
standard error and the confidence interval are the Student t ones over folds.

Knowledge Tiers
---------------
[T1] Wild bootstrap theory (Wu 1986, Liu 1988, Mammen 1993)
[T1] Webb 6-point distribution for few clusters: +/-sqrt(3/2), +/-1,
     +/-sqrt(1/2), each with probability 1/6 (Webb 2014, eq. 4; Webb 2023)
[T2] Application to CV folds assumes approximate independence
[T2] Few, unequal, skewed clusters over-reject whatever the method
     (simulation; see the Notes of ``wild_cluster_bootstrap``)
[T3] Threshold of 13 clusters for Rademacher vs Webb (empirical heuristic)

References
----------
[T1] Cameron, A.C., Gelbach, J.B. & Miller, D.L. (2008). Bootstrap-based
     improvements for inference with clustered errors. Review of Economics
     and Statistics, 90(3), 414-427.
[T1] Webb, M.D. (2014). Reworking wild bootstrap based inference for
     clustered errors. Queen's Economics Department Working Paper 1315
     (the six-point distribution is its eq. 4). Published as Webb (2023),
     Canadian Journal of Economics, 56(3), 839-867.
[T1] MacKinnon, J.G. & Webb, M.D. (2017). Wild bootstrap inference for
     wildly different cluster sizes. Journal of Applied Econometrics,
     32(2), 233-254.

Example
-------
>>> import numpy as np
>>> from temporalcv.inference import wild_cluster_bootstrap
>>>
>>> # Per-fold DM test statistics
>>> fold_statistics = np.array([0.15, 0.22, -0.05, 0.18, 0.12])
>>> result = wild_cluster_bootstrap(fold_statistics, n_bootstrap=999, rng=0)
>>> round(result.estimate, 3)  # mean of the fold statistics
0.124
>>> bool(0.0 <= result.pvalue <= 1.0)
True
>>> bool(result.ci_lower < result.estimate < result.ci_upper)
True
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from scipy import stats

from temporalcv._keyword_only import keyword_only_after
from temporalcv._renamed import renamed_fields, renamed_keywords
from temporalcv._rng import generator
from temporalcv._serialization import result_to_dict
from temporalcv._stacklevel import find_stack_level
from temporalcv._typing import ArrayLike
from temporalcv._validation import check_option


@renamed_fields(p_value="pvalue")
@dataclass(frozen=True, slots=True, eq=False)
class WildBootstrapResult:
    """
    Result of wild cluster bootstrap inference.

    Attributes
    ----------
    estimate : float
        Original test statistic (mean of fold_statistics)
    se : float
        Standard error of the estimate: the standard deviation of the fold
        statistics (ddof=1) divided by sqrt(n_clusters)
    ci_lower : float
        Lower bound of the Student t interval over folds,
        ``estimate - t * se`` with ``t`` the 1 - alpha/2 quantile of the
        t distribution with n_clusters - 1 degrees of freedom
    ci_upper : float
        Upper bound of the same interval, ``estimate + t * se``
    pvalue : float
        Two-sided wild bootstrap p-value for H0: true statistic = 0
    n_bootstrap : int
        Number of bootstrap replications performed
    n_clusters : int
        Number of folds/clusters
    weight_type : str
        Weight distribution used ("rademacher" or "webb")
    bootstrap_distribution : np.ndarray
        The bootstrap draws ``mean(w * fold_statistics)``. They are the null
        distribution of the p-value, so they are centred at 0 whatever the
        estimate is; they are not draws of the estimate, and neither ``se``
        nor the interval is computed from them.

    Notes
    -----
    The p-value is two-sided: the share of bootstrap draws at least as far
    from their mean as the estimate is from 0. Halving it gives a one-sided
    p-value only when the sign of the estimate agrees with the alternative;
    otherwise the one-sided p-value is about ``1 - pvalue / 2``.

    The interval and the p-value come from different procedures, so in a
    borderline case the interval can exclude 0 while the p-value exceeds
    alpha, or the reverse.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    estimate: float
    se: float
    ci_lower: float
    ci_upper: float
    pvalue: float
    n_bootstrap: int
    n_clusters: int
    weight_type: str
    bootstrap_distribution: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this bootstrap result."""
        return result_to_dict(self)


# Webb (2014, eq. 4): six points, each with probability 1/6, mean 0, variance 1.
_WEBB_POINTS = np.array(
    [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=np.float64
)


def _rademacher_weights(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate Rademacher weights: {-1, +1} with p=0.5 each.

    Standard choice for many clusters (n >= 13).

    Parameters
    ----------
    n : int
        Number of weights to generate
    rng : np.random.Generator
        Random number generator

    Returns
    -------
    np.ndarray
        Array of {-1, +1} values
    """
    return rng.choice([-1, 1], size=n).astype(np.float64)


def _webb_weights(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate Webb 6-point weights: +/-sqrt(3/2), +/-1, +/-sqrt(1/2).

    Each value has probability 1/6, so the weights have mean 0 and
    variance (3/2 + 1 + 1/2) / 3 = 1. This distribution provides more
    bootstrap samples than Rademacher when clusters are few (n < 13),
    since 6^n > 2^n gives more unique combinations.

    Parameters
    ----------
    n : int
        Number of weights to generate
    rng : np.random.Generator
        Random number generator

    Returns
    -------
    np.ndarray
        Array of Webb 6-point weights

    References
    ----------
    Webb, M.D. (2014). Reworking wild bootstrap based inference for
    clustered errors. Queen's Economics Department Working Paper 1315,
    eq. (4). Published as Webb (2023), Canadian Journal of Economics,
    56(3), 839-867.
    """
    return rng.choice(_WEBB_POINTS, size=n)


@renamed_keywords(random_state="rng")
@keyword_only_after(1)
def wild_cluster_bootstrap(
    fold_statistics: ArrayLike,
    n_bootstrap: int = 999,
    weight_type: Literal["auto", "rademacher", "webb"] = "auto",
    alpha: float = 0.05,
    rng: np.random.Generator | int | None = None,
) -> WildBootstrapResult:
    """
    Wild cluster bootstrap for CV fold-level inference.

    Tests whether the mean of a statistic computed on each CV fold is zero,
    with a wild (sign-flip) bootstrap over folds, and reports the Student t
    standard error and confidence interval of that mean. Useful when the
    number of folds is small (typical: 5-10) and standard asymptotic
    inference is unreliable.

    Knowledge Tier: [T2] - Wild bootstrap well-established, but CV fold
    independence assumption is domain-specific.

    Parameters
    ----------
    fold_statistics : ArrayLike
        Test statistic value for each fold (e.g., per-fold DM statistic,
        mean squared error, or any fold-level metric). Shape: (n_folds,)
    n_bootstrap : int, default=999
        Number of bootstrap replications for the p-value. The standard
        error and the interval do not depend on it.
    weight_type : {"auto", "rademacher", "webb"}, default="auto"
        Weight distribution:
        - "auto": Webb if n_folds < 13, Rademacher otherwise
        - "rademacher": {-1, +1} with p=0.5 each
        - "webb": +/-sqrt(3/2), +/-1, +/-sqrt(1/2) with p=1/6 each
          (Webb 2014, eq. 4; variance 1)
    alpha : float, default=0.05
        Significance level for confidence interval (1 - alpha CI)
    rng : numpy.random.Generator, int or None, optional
        Seed of the bootstrap weights: an int gives the same p-value at every call, a
        Generator is drawn from and advances, and None draws new weights.

    Returns
    -------
    WildBootstrapResult
        The estimate, its standard error and Student t interval, and the
        wild bootstrap p-value

    Raises
    ------
    ValueError
        If fold_statistics has fewer than 2 elements
        If n_bootstrap < 1
        If alpha not in (0, 1)
        If weight_type not in {"auto", "rademacher", "webb"}

    Notes
    -----
    **Algorithm**:
    1. Compute original estimate as mean of fold_statistics
    2. For b = 1 to n_bootstrap:
       - Generate cluster-level weights (one weight per fold)
       - Compute weighted mean: sum(w_k * d_k) / n_folds
       - Store bootstrap sample
    3. P-value: proportion of |bootstrap - mean(bootstrap)| >= |original|
    4. SE = s / sqrt(n_folds), with s the standard deviation of
       fold_statistics (ddof=1)
    5. CI = estimate +/- t * SE, with t the 1 - alpha/2 quantile of the
       Student t distribution with n_folds - 1 degrees of freedom

    The interval is the Student t interval over folds and not a percentile
    of the bootstrap draws: those draws are centred at 0, so their
    percentiles bracket 0 and not the estimate. In a simulation with equal,
    independent, normal clusters (10,000 samples per cell), the Student t
    interval covered 0.948-0.952 at 5 to 50 clusters, and the p-value
    rejected a true null at the 5% level in 0.044-0.052 of samples at 5 to
    12 clusters.

    **Few, unequal, skewed clusters over-reject.** In the same simulation
    with unequal cluster sizes, a 44-fold range of cluster variances and
    skewed cluster effects, every procedure tried rejected a true null too
    often at 8 to 20 clusters, at a nominal 0.05: this p-value in
    0.088-0.091 of samples, and the Student t interval excluded the true
    mean in 0.082-0.086. Neither weight distribution repaired it. Read a
    borderline result from such folds as weaker than its nominal level.
    MacKinnon & Webb (2017) study wild bootstrap inference when cluster
    sizes differ widely.

    **⚠️ CAVEAT**: CV folds with overlapping training windows are NOT
    fully independent clusters. This method assumes approximate independence
    which holds better for:
    - Sliding window CV (non-overlapping training)
    - Large datasets where overlap is small relative to fold size
    - Weak temporal dependence in the data

    For expanding window CV with strong dependence, results may be
    anti-conservative. Consider fold-residual bootstrap as alternative
    [Cameron et al. 2008].

    Example
    -------
    >>> import numpy as np
    >>> # Per-fold error differences from DM test
    >>> fold_diffs = np.array([0.15, 0.22, -0.05, 0.18, 0.12])
    >>> result = wild_cluster_bootstrap(fold_diffs, rng=0)
    >>> result.n_clusters
    5
    >>> bool(result.se > 0)
    True

    References
    ----------
    Cameron, A.C., Gelbach, J.B. & Miller, D.L. (2008). Bootstrap-based
    improvements for inference with clustered errors.
    Webb, M.D. (2014). Reworking wild bootstrap based inference for
    clustered errors. Queen's Economics Department Working Paper 1315
    (published 2023, Canadian Journal of Economics, 56(3), 839-867).
    MacKinnon, J.G. & Webb, M.D. (2017). Wild bootstrap inference for
    wildly different cluster sizes.

    Complexity: O(n_bootstrap × n_folds)

    See Also
    --------
    dm_test : Test that produces fold-level statistics.
    BootstrapUncertainty : Alternative bootstrap for prediction intervals.
    WalkForwardCV : CV strategy that produces fold-level results.
    """
    # Input validation
    fold_statistics = np.asarray(fold_statistics, dtype=np.float64)

    if fold_statistics.ndim != 1:
        raise ValueError(
            f"fold_statistics must be 1-dimensional, got shape {fold_statistics.shape}"
        )

    n_folds = len(fold_statistics)

    if n_folds < 2:
        raise ValueError(f"fold_statistics must have at least 2 elements, got {n_folds}")

    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")

    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    check_option("weight_type", weight_type, ("auto", "rademacher", "webb"))

    # Initialize RNG
    rng = generator(rng)

    # Select weight distribution
    if weight_type == "auto":
        # Webb for few clusters, Rademacher for many
        # Threshold of 13: 6^13 ≈ 13 billion vs 2^13 = 8192
        actual_weight_type = "webb" if n_folds < 13 else "rademacher"
    else:
        actual_weight_type = weight_type

    weight_fn = _webb_weights if actual_weight_type == "webb" else _rademacher_weights

    # Warn for very few clusters
    if n_folds < 6:
        import warnings

        warnings.warn(
            f"Only {n_folds} folds/clusters. Wild bootstrap inference may be "
            f"unreliable. Consider using more folds or reporting results with caution.",
            UserWarning,
            stacklevel=find_stack_level(),
        )

    # Original estimate
    original_estimate = float(np.mean(fold_statistics))

    # Bootstrap loop
    bootstrap_samples = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        # Generate weights (one per fold)
        weights = weight_fn(n_folds, rng)

        # Compute weighted mean
        # This is the wild bootstrap analog of resampling the fold statistics
        bootstrap_samples[b] = np.mean(weights * fold_statistics)

    # Standard error and interval: Student t over the folds. The bootstrap
    # draws above are centred at 0 (E[w] = 0), so their spread and their
    # percentiles describe the null distribution, not the estimate.
    se = float(np.std(fold_statistics, ddof=1) / np.sqrt(n_folds))
    half_width = float(stats.t.ppf(1 - alpha / 2, n_folds - 1)) * se
    ci_lower = original_estimate - half_width
    ci_upper = original_estimate + half_width

    # Compute p-value (two-tailed)
    # How often does the bootstrap distribution exceed the original estimate
    # in absolute value? This tests H0: true statistic = 0
    centered_bootstrap = bootstrap_samples - np.mean(bootstrap_samples)
    p_value = float(np.mean(np.abs(centered_bootstrap) >= np.abs(original_estimate)))

    # Handle edge case: if original is exactly 0
    if np.abs(original_estimate) < 1e-15:
        p_value = 1.0

    return WildBootstrapResult(
        estimate=original_estimate,
        se=se,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        pvalue=p_value,
        n_bootstrap=n_bootstrap,
        n_clusters=n_folds,
        weight_type=actual_weight_type,
        bootstrap_distribution=bootstrap_samples,
    )


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    "WildBootstrapResult",
    "wild_cluster_bootstrap",
]
