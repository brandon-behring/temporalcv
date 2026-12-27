# Changelog

All notable changes to temporalcv will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Numbers change in this release. Each entry gives the old and the new value on a stated case.
For the three tests delegated to arch, the scripts and their outputs are in
`docs/audits/evidence_2.6.0/arch_delegation/`.

### Added

- **CI tests what the package claims to support, and a page says what that is**
  ([#155](https://github.com/brandon-behring/temporalcv/issues/155); audit of 2026-12-08, 07 CI-04,
  CI-05 and CI-08). The test matrix ran Python 3.10 to 3.12 on Linux and Windows, while the README
  listed macOS. It now runs Python 3.10 to 3.15 on Linux, 3.11 and 3.12 on Windows, and 3.12 and
  3.15 on macOS (Apple silicon). `docs/support.md` states the matrix, the lowest dependency
  versions that the `floors` job installs, which extra each cell leaves out for want of a wheel
  (ruptures on 3.14 and 3.15, statsforecast on 3.15), and that Python 3.10, past its end of life
  since 2026-10-01, is supported until 3.0.0 (decision D4). The classifiers list 3.13 to 3.15,
  and `[project.urls]` gains `Changelog`. The `arch` extra already serves
  `compute_local_volatility(method="garch")`, whose error names it.
- **The `arch` extra: `pip install "temporalcv[arch]"`** (audit of 2026-12-08, C11 EXT-03, option A).
  It brings arch 9.0 or later, below 10. `spa_test`, `reality_check_test` and `pp_test` are
  computed by arch from this release and need it; `compute_local_volatility(method="garch")` uses
  it as before. The `all` extra includes it. The three tests are checked against arch 9: with an
  arch whose major version is below 9 they raise `ImportError` naming the installed version. arch 8.0.0 returns
  the same SPA p-values with and without studentization (0.004, 0.004 and 0.448 on one data
  set, where arch 9.0.0 returns 0.006, 0.006 and 0.008 with it).
- **`SPATestResult.pvalue_upper`**, Hansen's upper p-value: every model is recentred at zero in
  the bootstrap. The three p-values are ordered, `pvalue_lower <= pvalue_consistent <= pvalue_upper`.
  `SPATestResult.SCHEMA_VERSION` is 2, and `to_dict()` has the new key. It is the last field of the
  dataclass, so that the ten fields of 2.5.0 keep their positions. A result pickled by 2.5.0
  loads without the new field: reading it, or printing the result, raises `AttributeError`.
- **`pp_test(bandwidth=...)`**, the number of lags of the long-run variance. The default is arch's,
  `12 · (n / 100)^(1/4)` rounded up. `StationarityTestResult.lags_used` reports it (it was 0).
- **`gw_test(horizon=...)` and `GWTestResult.horizon`**, for the errors of forecasts made `h`
  periods ahead ([#124](https://github.com/brandon-behring/temporalcv/issues/124)). The
  instruments are the loss differentials known when the forecast was made,
  `d_{t−h}, …, d_{t−h−n_lags+1}`. The covariance of the products of instruments and loss
  differential adds their autocovariances up to lag `h − 1`, each with weight one: equation (8)
  of Giacomini and White's working paper of April 2003. Where that matrix is not positive
  definite, the function warns and uses Bartlett weights `1 − j/h` for that call. That choice,
  and the statistic to within `2⁻³⁰` of its size, are those of exact arithmetic on the loss
  differentials as the test forms them, along the directions of the products that floating
  point keeps: where a bound on the rounding of the floating-point computation does not show
  them, they are computed in exact arithmetic, on integers formed from the significands and
  powers of two of the loss differentials. Where a direction is left out, floating point
  chooses the directions in coordinates that every exact change of the unit of the errors
  shares, so that the errors times 2, 3 or 7 give the same statistic. A statistic below
  `2⁻¹⁰²²` is the float nearest to it, and one beyond the largest float is infinity, with a
  warning. `horizon` is
  keyword-only, as ADR 0003 asks of new parameters; its default of 1 gives the numbers of
  2.5.0. `GWTestResult.SCHEMA_VERSION` is 2, and `to_dict()` has the new key. It is the last
  field of the dataclass, with the default 1. A result pickled by 2.5.0 loads without the new
  field: reading it, printing or comparing the result, or calling `to_dict()` raises
  `AttributeError`.

- **`block_length="politis_white"` in `moving_block_bootstrap`, `bootstrap_ci_mean` and
  `bootstrap_ci_mae`, and `bootstrap_block_length="politis_white"` in `gate_signal_verification`,
  `predictive_signal_test` and `gate_synthetic_ar1`** (#135; audit of 2026-12-08, 04 STAT-21 and
  12 LIT-06). The block length is estimated from the data by the rule of Politis and White (2004),
  as Patton, Politis and White (2009) correct it, for the variance of a mean; for the MAE, on the
  absolute errors. It agrees with the authors' R code to a relative 1.5e-14 on 14 series. For the
  mean of an AR(1) series of 200 rows the 95% interval covers 79.3% at coefficient 0.9, against
  61.4% with the default block length of 5 rows; 85.1% against 71.0% with 800 rows; and as the
  default does at 0 and 0.5 (1,000 series each, `docs/audits/evidence_2.6.0/block_length/`). The
  interval of `bootstrap_ci_mae`, which the gates use, covers the MAE of the same series at 0.9 in
  81.8% against 74.0% with 200 rows, and in 89.5% against 84.0% with 800. The
  default stays `"auto"`, `floor(n ** (1/3))`, until a major version.

- **`cw_test(variance_method="clark_west")`**, the variance that Clark and West (2007) used, for
  replicating their results ([#175](https://github.com/brandon-behring/temporalcv/issues/175)). At `h = 1` the variance of the mean is the sum of squares over
  `n (n - 1)`, which makes the statistic the t-statistic of a regression on a constant (their
  section 2). At `h > 1` Newey and West (1987) with `L = floor(1.5h)` lags (at most `n - 1`), lag
  `j` weighted `1 - j/(L + 1)`, without the small-sample factor:
  `long_run_covariance(d, bandwidth=L)[0, 0] / n`.
  At an odd horizon `1.5h` is not a whole number, and the integer part keeps the estimate from going
  negative. On their DGP 2 (80 observations in each regression, `h = 4`, 10,000 samples) it rejects
  at nominal 0.10 in 0.150, 0.110, 0.103 and 0.096 of samples with P = 40, 80, 120 and 160 (37, 77,
  117 and 157 forecasts), where their Table 6 reports 0.156, 0.118, 0.106 and 0.105. Like theirs,
  it rejects too often with few forecasts: in 0.075 of samples at 5% on the design of #175 with 100
  forecasts at `h = 4`.

- **Tests of a mean or a coefficient that hold their level better on persistent data**
  ([#56](https://github.com/brandon-behring/temporalcv/issues/56); audit of 2026-12-08, C04
  STAT-19). The two recommendations of Lazarus, Lewis, Stock and Watson (2018), as options; no
  default changes:
  - Newey-West with `bandwidth="llsw"`, `ceil(1.3 * sqrt(n)) - 1` (their truncation
    `S = ceil(1.3 * sqrt(n))`), in `newey_west_se`, `newey_west_covariance`,
    `long_run_covariance` and `optimal_bandwidth(method="llsw")`, with fixed-b critical
    values: `HACResult.fixed_b_critical_value(alpha, alternative)` and
    `temporalcv.hac.fixed_b_critical_value(b, alpha=, alternative=)`. They come from Table I
    of Kiefer and Vogelsang (2005), the Bartlett kernel at `b = 0.02, ..., 1.0`, interpolated
    linearly in `b` from the normal value at `b = 0`.
  - `temporalcv.hac.ewc_se(residuals, X=None, *, nu="llsw")`, the equal-weighted cosine
    estimator (their equation 10), with `nu = floor(0.4 * n ** (2/3))` cosines. Its
    `EWCResult` gives the critical values and p-values of Student's t with `nu` degrees of
    freedom.

  On the design of the Known issues row (a test at a nominal 0.05 of the mean of an AR(1)
  series with coefficient 0.6, 10,000 series), the default rejects in 0.1473, 0.0951 and 0.0788
  of samples with 100, 500 and 1,000 rows; fixed-b in 0.0811, 0.0599 and 0.0543; EWC in 0.0605,
  0.0546 and 0.0513. With coefficient 0.9 and 500 rows they reject in 0.2712, 0.1043 and 0.1131:
  the rules were designed for coefficients up to 0.7. Both replicate rows 2 and 3 of the paper's Table
  1 within 1.64 standard errors, and a simulation with the library's estimator reproduces
  Kiefer and Vogelsang's table (`docs/audits/evidence_2.6.0/har/`).

  `"llsw"` is for the Bartlett kernel on the series itself: another kernel, or
  `prewhiten=True`, raises `ValueError`, as does `fixed_b_critical_value` on such a result. The
  critical values assume stationary scores; a deterministic trend among the regressors changes
  the limit. In regression mode `ewc_se` computes the sandwich from a QR decomposition of `X`,
  never forming `X'X`, and a constant series has standard error 0.

- **`__all__` in the seven modules that had none**
  ([#161](https://github.com/brandon-behring/temporalcv/issues/161); ADR 0003, decision 1): the
  supported modules `temporalcv.cv_financial`, `temporalcv.lag_selection`,
  `temporalcv.stationarity` and `temporalcv.changepoint`, and the submodules
  `temporalcv.diagnostics.influence`, `temporalcv.diagnostics.sensitivity` and
  `temporalcv.bagging.strategies.residual_bootstrap`. Each lists the module's public names. The
  `__all__` of each of the 24 supported modules is its contract, and `tests/test_public_api.py`
  keeps a snapshot of each. The `__all__` of `temporalcv.gates` no longer lists the private
  `_ljung_box_test`, which can still be imported by name.
- **The `viz` extra**, `pip install "temporalcv[viz]"`, with matplotlib (#161). matplotlib is
  still a core dependency; 3.0.0 makes the extra the way to get it (#169), and an install that
  names the extra now keeps the plots then.

### Changed

- **`dm_test`: what happens when the variance is not positive, and a limit on `h`.**
  - With unit weights the sum of autocovariances can be zero or negative at `h > 1` (in up to
    1.3% of samples of 50 observations at `h = 8`, in none of 200). The function then warns
    and uses Bartlett weights for that call, and its result equals R's
    `dm.test(varestimator = "bartlett")`. R's default repeats the test at `h = 1` instead.
    Release 2.5.0 returned a statistic of `nan` and a p-value of 1.0 when its own estimate
    was not positive; that remains only for a loss differential that does not vary.
  - "Not positive" includes a sum too close to zero to be told from it at the precision of
    the losses: one that a change of one unit in the last place of every error could carry
    to zero. The same data in another unit, or in reversed time, therefore get the same
    weights. Where the sum computed in floating point is within its rounding error of that
    threshold, it is computed again in exact integer arithmetic, so that the rounding of the
    function's own arithmetic does not decide. So it is where that rounding error is more
    than 2**-20 of the sum, so that a variance that is used is known to six digits. Over
    the 660,000 samples of the size study below, the threshold sent no positive sum to
    Bartlett weights, no sum came within the rounding error of it, and the exact arithmetic
    was never needed (`docs/audits/evidence_2.6.0/dm_multistep/threshold_margin.py`). It
    is needed where a long-run variance is a small remainder of large sums, as for a series
    that alternates or is differenced once too often: for 100,000 values it took about 40
    and 140 ms, where release 2.5.0 took under 1 ms.
  - Errors that differ only in their last digits give a loss differential within the
    precision of the losses: `dm_test` warns and returns `nan` with a p-value of 1.0, at
    every horizon and with both variance methods. Release 2.5.0 returned a statistic: 60
    standard normal errors against the same errors moved by up to two units in their last
    place gave −0.358 (p = 0.72) at `h = 1` and −0.953 (p = 0.80) with
    `variance_method="self_normalized"`.
  - `h` at or above the number of observations raises `ValueError`. Release 2.5.0 returned
    a statistic of −0.0 with a p-value of 1.0 at `h = n`, and `nan` above it.
  - The warning about a long horizon is now worded for the horizon: it fires, as before,
    when `h − 1` exceeds a quarter of the observations.
  - `h` must be a whole number. `2.0` and NumPy integers are accepted and become an `int`
    (`np.int8(100)` with 300 observations raised `OverflowError`); `2.5`, `nan` and `inf`
    raise `ValueError`; a string, `True` or `False` raises `TypeError` naming `h` (`h=True`
    was taken for 1). Release 2.5.0 returned a statistic of `nan` for `h=nan`, and with
    `variance_method="self_normalized"` accepted any of them.
  - Errors whose loss is not finite raise `ValueError` (squares overflow above about 1e154),
    and so do errors that are `nan` or infinite, naming the series. Release 2.5.0 returned
    `nan` for the statistic and for the p-value.
- **`compute_dm_influence` divides its observation scores by the variance of `dm_test`.** Through
  2.5.0 it used Bartlett weights, and at `h = 1` lags up to `4·(n/100)^(2/9)`, which `dm_test` never
  used. The scores of one call all change by the same factor, so the same observations are flagged,
  except where the old variance was zero and nothing was flagged (and where the losses agree in most
  digits, under "Fixed"): for a differential of 1.5, −0.5, 1.5, … (30 values) at `h = 2` every score
  was 0, and is now ±5.477. Without the Harvey adjustment, score *i* is `(d_i − mean) · DM / (mean ·
  sqrt(n))`. The flags are set on the loss differences themselves (more than `influence_threshold`
  standard deviations from their mean), which is the same rule and does not depend on the variance.
  `h` must be a whole number, as in `dm_test` (`np.int8(3)` overflowed inside the variance, and
  `3.0` raised `TypeError`), and must be below the number of observations (`h = 30` with 30 errors
  was accepted). Errors whose loss is not finite raise `ValueError`: one error of 1e200 among 40
  gave scores of zero, block scores of `nan` and no flag. So do `nan` and infinite errors in either
  series: a `nan` in `errors2` gave scores of zero at `h = 1` and `h = 3`.
  - The block scores are computed on the differential divided by a power of two, as in
    `dm_test`. Each is formed from its own centred block sum and returned in the unit of the
    losses, so a score that the unit of the losses can hold does not vanish on the way, and
    their spread is taken relative to the largest. It was taken in the unit of the losses,
    where its square overflowed: for errors of 0 and then 29 of 1e105, against zeros, no
    block was flagged, and at 1e154 the block scores were `nan`. The first block is now
    flagged at both sizes, as it is for errors of 0 and then 29 of 1.
- **`gw_test`: `n_lags` must be a whole number, and a loss that is not finite raises.**
  `2.0` and NumPy integers are accepted and become an `int` (2.5.0 raised `TypeError` for
  `2.0`, and `OverflowError` for `np.int8(2)` with 200 observations). `2.5` raises
  `ValueError`; a string, `True` or `False` raises `TypeError` naming `n_lags` (2.5.0 took
  `True` for 1). Errors that are infinite, or whose squares overflow, raise `ValueError`;
  2.5.0 returned `nan` with a p-value of 1.0 and a warning about a singular instrument matrix.
- **`gw_test`: a decomposition that fails raises `numpy.linalg.LinAlgError`.** Release 2.5.0
  caught that error of its least-squares routine, which does not fail on singular matrices,
  and returned a p-value of 1.0 with a warning of a singular instrument matrix.
- **`gw_test`: losses that differ only in their last digits are equal losses.** A period
  whose loss differential is within the precision of the losses of zero (each error taken as
  known to one unit in its last place, as in `dm_test`) counts as zero, as a response, as an
  instrument and in the mean. Where every period tested is such a period, the result is that of
  identical errors, a statistic of 0 and a p-value of 1.0, with a warning. Release 2.5.0
  computed the statistic from the rounding: of 2,000 pairs of 200 standard normal errors,
  the second moved by up to two units in its last place, 23 were rejected at the 5% level.
  A constant differential that is not zero is unchanged: its statistic is the number of
  observations, written with rounding in its last digits or not.

- **`spa_test`, `reality_check_test` and `pp_test` raise `ImportError` without arch.** The message
  names the extra. They have no in-house fallback: a fallback would be a second implementation
  with other numbers. Through 2.5.0 they ran without arch and returned the numbers under "Fixed".
- **`spa_test` and `reality_check_test`: the default block length is `max(floor(√n), h)`**; it was
  `floor(n^(1/3))`. `floor(√n)` is arch's default. With five models on the null and AR(1) errors of
  coefficient 0, 0.5, 0.8 and 0.9, at 100 and at 500 observations, the SPA's consistent p-value
  rejected at a nominal 5% in 6.0% to 7.0% of 2,000 data sets with `floor(√n)`, and in 5.6% to
  13.3% with `floor(n^(1/3))` (the 13.3% at coefficient 0.9 with 100 observations;
  `docs/audits/evidence_2.6.0/arch_delegation/block_length_rule.py`).
- **`spa_test` and `reality_check_test`: `horizon` sets the smallest block length** and no longer a
  HAC bandwidth. The loss differential of an `h`-step forecast is autocorrelated up to lag `h − 1`,
  so `block_length` must be an integer from `horizon` to the number of observations; anything else raises
  `ValueError`. The variance that studentizes the SPA statistic is the one the stationary
  bootstrap implies at that block length.
- **`spa_test` and `reality_check_test` refuse six inputs with `ValueError`** where 2.5.0 returned
  a number:
  - a model whose loss differential is constant up to the rounding error of the losses, such
    as a copy of the benchmark (its standard error was set to 1e-10 without a warning);
  - a model named `"benchmark"` (it overwrote the benchmark's entry of `mean_losses`);
  - errors that hold NaN (2.5.0 returned a p-value of 0.000 with a NaN statistic and no warning)
    or an infinity;
  - errors in two columns (they were flattened into one series);
  - `n_bootstrap=0` (the p-value was NaN);
  - `h` below 1 or above the number of observations (`h=0` was accepted; `h=61` on 60
    observations returned a statistic of −1.66e10).

  A `model_errors_dict` that is not a mapping raises `TypeError` naming the argument; it raised
  `AttributeError`. Two more refusals concern sizes that the arithmetic cannot hold:
  - errors whose largest absolute value is above 1e150, or below 1e-140 with squared loss
    (1e-280 with absolute loss): the message asks for another unit, since a mean loss could not
    be returned with all its digits;
  - a model whose loss differential varies by less than 1e-100 of the largest loss in the data.
    The spread is measured by the mean absolute deviation. Either another model's losses are
    that many times larger, or one observation's are; the message names which, and says to test
    such models apart.
- **`spa_test`, `reality_check_test` and `pp_test` do not depend on the units of the data.**
  The errors are divided by a power of two before the loss is taken, the loss differentials and
  the series of `pp_test` by another before they reach arch; such a division is exact. arch
  alone compares standard errors with machine epsilon: with errors of the
  order of 1e-9 its SPA statistic on one data set is 0.0013 where it is 3.159 on the unit scale,
  and with a random walk of the order of 1e-16 its Phillips–Perron statistic is −2.8e32 where
  it is −1.064.
- **`spa_test` and `reality_check_test` warn when bootstrap draws can tie with the statistic**:
  when a loss differential takes fewer than 20 distinct values, as with 0/1 losses, or is one
  value in at least 90% of the periods. arch counts a tie as not exceeding the statistic, so the
  p-value leaves the ties out and can change with the rounding of the data. With a differential
  of −1, 0 or 1 whose mean is 0, multiplying the errors by 0.1 (which breaks the ties by
  rounding) moves the p-value by 0.14 when 10 of 500 observations are not zero, and by 0.03 when
  250 are (`units_and_ties.py`). The two conditions are a heuristic and do not find every data
  set with ties.
- **`best_model` is the model with the lowest mean loss**, as the result types document. `spa_test`
  returned the model with the largest studentized statistic, which can be another one. Two
  models are compared by the sum of their loss differences period by period, so that neither a
  large loss which they share nor a benchmark with enormous losses decides the ranking by
  rounding. `mean_losses` is plain arithmetic on the errors as given.
- **`pp_test` on a series it cannot test.** NaN or an infinity raises `ValueError` naming `series`
  (it raised statsmodels' `MissingDataError`). A series that is exactly the trend `regression`
  removes raises `ValueError`; with `regression="ct"` a straight line returned a statistic of
  −2.3e14 and a p-value of 0.
- **Results for a given seed differ from 2.5.0** in `spa_test` and `reality_check_test`:
  the draws are arch's.
- **`tolerance` of `gate_theoretical_bounds` is a ratio, as in the two other AR(1) checks**
  ([#128](https://github.com/brandon-behring/temporalcv/issues/128); audit of 2026-12-08, C03
  CODE-04). It was a fraction here (`0.10`: HALT below `0.90 * bound`) and a ratio in
  `gate_synthetic_ar1` and `check_against_ar1_bounds` (`1.5`: HALT below `bound / 1.5`). The
  default is now `1.1`, where it was `0.10`: `bound / 1.1` is `0.909 * bound`. The signature shows
  `tolerance=None`, which means that default, so that the gate can tell a value that was passed.
  - A value below 1 is read as the fraction it was, with a `FutureWarning` that prints the equal
    ratio, `1 / (1 - fraction)`, in full (`0.1` is `1.1111111111111112`); it will raise
    `ValueError` in 3.0.0. A negative value raises now.
  - **A value of 1 or more could not HALT through 2.5.0** (the threshold was zero or negative)
    **and can now**: `tolerance=1.0` is the strictest rule. When such a value is passed and the
    result is HALT or WARN, a `FutureWarning` says so. `float("inf")` switches the HALT off.

- **`gate_temporal_boundary` raises `ValueError` for a horizon below 1 or a negative `extra_gap`**
  ([#134](https://github.com/brandon-behring/temporalcv/issues/134); audit of 2026-12-08, C05
  CVG-26). The gate added the two numbers and compared. In 2.5.0, for adjacent folds
  (`train_end_idx=99, test_start_idx=100`), `horizon=5, extra_gap=-5`, `horizon=0` and `horizon=-3`
  all returned PASS, and `test_start_idx=50, horizon=-100` returned PASS for a test block that
  starts inside the training rows. They raise now, with the messages the splitters use
  (`horizon must be >= 1, got 0`; `extra_gap must be >= 0, got -5`).
  - A value that is not an integer raises as well: `horizon=2.5`, a string, a boolean, `None`.
    NumPy integers are accepted. For NaN and infinity the message changes from
    `horizon must be a finite number, got nan.` to `horizon must be an integer, got nan`.
  - Valid input is judged as before. A test block that starts at or before `train_end_idx` is
    still a HALT, not an error.
- **`CrossFitCV.split` raises `ValueError` when the folds do not fit**
  ([#131](https://github.com/brandon-behring/temporalcv/issues/131); audit of 2026-12-08, C05
  CVG-04). It yields exactly `n_splits - 1` folds otherwise, the number `get_n_splits()` returns.
  - `CrossFitCV(n_splits=5, test_size=30)` on 100 rows yielded the test rows 30–59, 60–89 and
    90–119, where rows 100 to 119 do not exist, and `fit_predict` failed with `IndexError`. It
    raises now: `n_splits` folds of `test_size` rows must fit (`Need at least 150 samples`).
    With `test_size=24` it yielded a last fold of 4 rows; that raises too (120 rows needed).
  - `CrossFitCV(n_splits=5, extra_gap=25)` on 100 rows skipped fold 1, whose training rows the
    gap had used up, and yielded 3 folds while `get_n_splits()` said 4. It raises now, naming
    the fold and the 130 rows needed. A gap of 19 rows, one less than the fold, still fits.
  - `get_n_splits(X)` and `get_fold_indices(X)` raise for the same configurations;
    `get_n_splits(X, strict=False)` returns 0.
  - Unchanged: fold 0 gets no prediction, so `n_splits=5` gives 4 folds; and the last fold takes
    the rows that remain (`test_size=10` on 100 rows gives folds of 10, 10, 10 and 60 rows).

- **`moving_block_bootstrap`, `bootstrap_ci_mean` and `bootstrap_ci_mae` raise `ValueError` for
  every `block_length` that is neither an integer nor a known keyword**, naming the keywords, as the
  other options of the library do (#94). Release 2.5.0 raised `TypeError` for `5.5` or `"optimal"`:
  the error is also a `TypeError`, so that code catching either goes on working. It took `True`
  for a block length of 1 and refused a NumPy integer such as `np.int64(10)`, which is now a block
  length; a NumPy duration, which NumPy counts among its integers, raises.
- **`moving_block_bootstrap`, `bootstrap_ci_mean` and `bootstrap_ci_mae` raise `TypeError` for
  data of complex numbers, durations or dates.** Release 2.5.0 cast them to floats: a complex
  number lost its imaginary part, with only a `ComplexWarning`; a duration became a count of its
  unit, and a date a count of its unit since 1970.
- **Every warning of the library names the line of the caller's code**, also when one public
  function calls another (part of [#162](https://github.com/brandon-behring/temporalcv/issues/162),
  which needs it: the keyword-only calls of ADR 0003, decision 2, put a wrapper's frame between
  the caller and each function). Each warning counted a fixed number of frames from the function
  that warns; it now takes the first frame outside the package, as pandas does. The warnings
  of `dm_test` called by `compare_horizons` or `compare_multiple_models`, of
  `SplitConformalPredictor.calibrate` called by `walk_forward_conformal`, of the deprecated
  `TimeSeriesCrossValidator` split by `check_temporal_splitter` or `get_split_info`, and of a
  checkpoint without a key read by `run_benchmark_suite` named a line of temporalcv: 310
  warnings in the test suite, and none now. A filter that selects
  these warnings by the module they are shown in (`warnings.filterwarnings(..., module=...)`)
  now sees the caller's module, as for the library's other warnings.

- **`import temporalcv` no longer loads statsmodels**
  ([#140](https://github.com/brandon-behring/temporalcv/issues/140); ADR 0003, decision 1). The
  twelve modules that no top-level name of 3.0.0 needs (`bagging`, `changepoint`, `diagnostics`,
  `guardrails`, `inference`, `lag_selection`, `metrics`, `persistence`, `regimes`, `simulators`,
  `stationarity` and `validators`) load when they are first used, as `temporalcv.metrics` or
  through an import; `dir(temporalcv)` still lists them. `import temporalcv` now loads 15 of the
  package's modules where 2.5.0 loaded 43, without statsmodels and patsy; on the machine where it
  was measured it took 0.97 s where 2.5.0 took 1.24 s (median of five runs of
  `python -X importtime`, with the bytecode cached).

### Deprecated

- **`compute_move_conditional_metrics` and `mc_skill_score` warn when called without `threshold`,
  which 3.0.0 requires; `threshold_percentile` warns and will be removed in 3.0.0**
  ([#153](https://github.com/brandon-behring/temporalcv/issues/153); audit of 2026-12-08, 05
  CVG-11). Without a threshold, both took it from the actuals they score, the 70th percentile of
  their absolute values, so which rows count as moves depended on the outcomes being evaluated:
  the largest 30% of them, however volatile the test period. A `FutureWarning` now names the fix,
  `threshold=compute_move_threshold(train_actuals)`, and points at the caller's line; the results
  are those of 2.5.0. `threshold_percentile`, given at all, warns too: beside a `threshold` it has
  no effect, as in 2.5.0. The library, its examples, notebooks and documentation pages pass a
  threshold.
  ADR 0003 is amended to list both changes for 3.0.0.
- **`BootstrapUncertainty(n_bootstrap=...)` and `BootstrapUncertainty(random_state=...)` warn with
  `FutureWarning` and will be removed in 3.0.0** ([#129](https://github.com/brandon-behring/temporalcv/issues/129)). The bounds are ranks of the calibration
  residuals (see Fixed), so neither argument has an effect. Any value passed warns, `None` included,
  also positionally as 2.5.0 allowed; when not given, both are stored as `None`. `n_bootstrap` below
  1 still raises `ValueError`. ADR 0003 is amended: the class leaves decision 3 and gains no `rng`,
  so `random_state` becomes `rng` in 16 callables and appendix C lists 44 parameters.
- **`TimeSeriesCrossValidator` warns with `FutureWarning` and will be removed in 3.0.0; use
  `WalkForwardCV`** ([#165](https://github.com/brandon-behring/temporalcv/issues/165); ADR 0003,
  decision 5). The warning names the `WalkForwardCV` call that yields the same folds:
  `gap + purge_length` becomes `extra_gap`, `expanding=False` becomes `window_type="sliding"`,
  `min_train_size` becomes `window_size`, and an unset `test_size` is `n_samples // (n_splits + 1)`.
  When the call depends on the number of rows, the warning comes at the first `split`, with the
  numbers for those rows. Over 1,728 settings (60, 97 and 200 rows; 1 to 5 splits; four test
  sizes, gaps, purges and minimum sizes; both window types) the named call yields the same folds
  in all 1,532 where the old class yields any. Where only the old class raises (30 settings), its
  extra size check for `min_train_size=None` refused folds that exist.
- **`WalkForwardCV` warns when `test_size` is not given** (#165; ADR 0003, decision 5). The
  default is still one row per test fold, where R² is not defined, so `cross_val_score` with a
  regressor's default score returned NaN for every fold (05 CVG-07). From 3.0.0 the default is
  `n_samples // (n_splits + 1)`, the folds of scikit-learn's `TimeSeriesSplit`. `test_size=None`
  gives them now and does not warn; `test_size=1` keeps one-row folds without the warning. The
  documentation's examples pass `test_size`; three of them scored R² on one-row folds.
- **`gate_signal_verification` warns with `FutureWarning` and will be removed in 3.0.0; use
  `predictive_signal_test`** ([#166](https://github.com/brandon-behring/temporalcv/issues/166);
  ADR 0003, decision 6; audit of 2026-12-08, 09 CLAR-02). The gate returns HALT when the model has
  signal, which every model that works has, so a pipeline that stops on HALT stopped on every
  working model. The warning names the replacement:
  `predictive_signal_test(model, X, y).to_gate(on_signal="halt")` returns the same gate, and
  `.to_gate()` one that passes when the model has signal and warns when it has none. Each call
  warns once, at the caller's line; the results are those of 2.5.0, and the gate's tests run the
  replacement beside it and compare the two. The docstrings, examples, notebooks and
  documentation pages use `predictive_signal_test`, whose model card replaces the gate's.
  `SPECIFICATION.md` is amended in §1.2 and §9.3.
- **140 names warn when they are imported from the top level; import them from their modules**
  ([#161](https://github.com/brandon-behring/temporalcv/issues/161); ADR 0003, decision 1 and
  appendix A). The top level keeps 48 names: the splitters, walk-forward evaluation and
  cross-fitting, and their results; the gates, their reports and the signal test; the tests DM,
  CW, GW and PT and their results; split, adaptive and walk-forward conformal prediction and the
  interval type; the HAC entry points; the splitter protocols with `TemporalTags` and
  `check_temporal_splitter`; and `__version__`. The other 140 come from their modules, one level
  down: `from temporalcv.metrics import compute_mae`. The remaining three names of the top level,
  `TimeSeriesCrossValidator`, `gate_signal_verification` and `compute_hac_variance`, already warn
  when used and leave in 3.0.0.
  Until 3.0.0 the top level still gives the 140, with a `FutureWarning` that names the import;
  Python shows it once for each name at each line that imports it, and
  `from temporalcv import *` warns once for each of the 140.
  They stay in `temporalcv.__all__` and `dir(temporalcv)`, so `help(temporalcv)`, which reads each
  name, shows all 140 warnings; type checkers still find them, and a name the package does not
  have is still an error for a type checker.
  The documentation, the examples, the notebooks and the tests import them from their modules,
  and the documentation scan (`scripts/check_doc_signatures.py`) reports a star import from the
  top level, and an import or attribute of one of the 140 there.

- **A call that passes by position more than a callable's leading data warns; pass the rest by
  keyword** ([#162](https://github.com/brandon-behring/temporalcv/issues/162); ADR 0003,
  decision 2 and appendices B and B2). From 3.0.0 a public function, constructor or method takes
  by position only what it acts on: its data, a dataset, a model, a splitter or an `Axes`. Paired
  arrays and every option are keyword-only. 174 callables change: the 135 of the top level
  (appendix B) and 39 that are public through their module only (appendix B2, added to the ADR
  in this release, each row read by hand). Until 3.0.0 such a call keeps its result and warns
  with `FutureWarning`, which shows the call to write: `dm_test(e1, e2, horizon=2)` warns "Passing
  errors_1, errors_2 to dm_test by position is deprecated and will raise TypeError in temporalcv
  3.0.0. Pass them by keyword: dm_test(errors_1=..., errors_2=...)." A call with more positional
  arguments than the signature takes raises `TypeError` as before, without the warning.
  The signatures do not change, so `help()`, `inspect.signature` and scikit-learn's
  `get_params` and `clone` read the parameters as before. The package's own calls, the
  documentation, the examples, the notebooks and the tests pass by keyword. The documentation
  scan reports an argument passed by position past the prefix, in a code block or in a call
  quoted inline, and now reads the code cells of the notebooks too.
  A record of every public signature (`tests/fixtures/public_signatures.json`, 411 of them)
  makes a renamed, reordered or re-defaulted parameter a reviewable diff.

- **Fifteen spellings give way to one name per concept, and the old ones warn until 3.0.0**
  ([#164](https://github.com/brandon-behring/temporalcv/issues/164); ADR 0003, decision 4 and
  appendix C). 44 parameters are renamed: `h` becomes `horizon` in 12 callables; `random_state`
  and `seed` become `rng` in 17 (next entry); `block_size` becomes `block_length` in
  `predictive_signal_test`, `reality_check_test` and `spa_test`; `max_lags` becomes `max_lag` in
  `adf_test`; `nlags` becomes `bandwidth` in `kpss_test`; `significance` becomes `alpha` in
  `gate_residual_diagnostics`; `n_boot` becomes `n_bootstrap` in `check_bootstrap_strategy`;
  `actual` and `predicted` become `actuals` and `predictions` in `pt_test` and the two
  encompassing tests, as `initial_predictions` and `initial_actuals` do in
  `AdaptiveConformalPredictor.initialize`; and `errors1` and `errors2` become `errors_1` and
  `errors_2` in `compute_dm_influence`. An old keyword gives the result of the new one and warns
  with `FutureWarning` at the caller's line: "dm_test(h=...) is deprecated and will be removed in
  temporalcv 3.0.0. The parameter is named horizon: pass horizon=...". Both names in one call
  raise `TypeError`. The signatures, and so `help()`, show the new names only.
  - Type checkers read the signatures, so they report an old keyword or field as an error while
    it still runs with the warning. For the same reason `inspect.signature` refuses a
    `functools.partial` that binds an old keyword; calling it works, with the warning.
  - Six result fields are renamed where they stand: `DMTestResult.h`, `CWTestResult.h` and
    `EncompassingTestResult.h` become `horizon`, `RealityCheckResult.block_size` and
    `SPATestResult.block_size` become `block_length`, and `WildBootstrapResult.p_value` becomes
    `pvalue`. The old name reads the new field with a warning, and the constructor and
    `dataclasses.replace(result, h=3)` take it with a warning. `to_dict()` writes both keys, the
    old one right after the new, until 3.0.0, and the constructor takes such a mapping back
    without a warning when both keys hold one value. `dataclasses.asdict` and
    `dataclasses.fields` give the new names only. Each field keeps its position, so a result
    pickled by 2.5.0 loads into it.
  - In the `details` of `gate_residual_diagnostics` each test's p-value is under `"pvalue"` and
    the level under `"alpha"`; the keys of 2.5.0, `"p_value"` and `"significance"`, stay beside
    them until 3.0.0. The two shuffled-target gates report `"block_length"` beside
    `"block_size"`. The keys new in this release take the canon's names: `adequacy_pvalue` and
    `margin_pvalue`.
  - `kpss_test` checks `bandwidth` itself: a value other than `"auto"`, `"legacy"`, `None` or an
    integer from 0 to `n - 1` raises `ValueError` naming `bandwidth`. statsmodels' error named
    `nlags`, and it took a negative count for 0. The docstring said that `"auto"` was `sqrt(n)`;
    it is the data-dependent choice of Hobijn et al. (1998).
  - Kept on purpose: `BlockedTimeSeriesCV(block_size=)`, the size of a fold's block;
    `expected_block_length`, a mean; the scalar `actual` of the conformal predictors' `update`;
    and `block_size` and `random_state` of `gate_signal_verification`, which leaves in 3.0.0.
  - `STYLE.md` holds the canon. `tests/test_naming_canon.py` fails on a public parameter or field
    that carries a retired spelling, and the documentation scan reports an old keyword or field
    in the pages. The package's own calls, the documentation, the examples, the notebooks and the
    tests use the new names.

- **The seed is `rng`, and it also takes a `numpy.random.Generator`**
  ([#163](https://github.com/brandon-behring/temporalcv/issues/163); ADR 0003, decision 3).
  `random_state` becomes `rng` in 16 callables, among them `TimeSeriesBagger`,
  `NestedWalkForwardCV`, the four bagger factories, `spa_test`, `reality_check_test`,
  `predictive_signal_test`, `gate_synthetic_ar1`, `wild_cluster_bootstrap`, the block bootstraps
  and the AR simulators, and `create_synthetic_dataset(seed=42)` becomes `rng=42`, the same
  default. An integer gives the same numbers under either name: where a callable draws in two
  stages, as `gate_synthetic_ar1` and `predictive_signal_test` with `bootstrap_ci=True` do, the
  integer seeds each stage as before, and a Generator is drawn from by both in turn. A sequence
  of integers still seeds a bagger as in 2.5.0. `True` and `False` raise `TypeError`: NumPy
  took them for the seeds 1 and 0. `TimeSeriesBagger` and `NestedWalkForwardCV` store `rng` as
  given and build the generator when they fit; their attribute `random_state` warns, and reads,
  sets and deletes `rng`. One pickled by 2.5.0 loads with its seed under `rng`.
  - **A `numpy.random.RandomState` warns, and 3.0.0 refuses it.** Where it worked, it works as in
    2.5.0 and warns "A numpy.random.RandomState seed is deprecated and will raise TypeError in
    temporalcv 3.0.0: pass the int seed, or numpy.random.default_rng(seed)". Where NumPy itself
    refused it, in `default_rng` of NumPy 1.22 and in every `fit` of `TimeSeriesBagger`, the
    `TypeError` now names that fix; `TimeSeriesBagger` also refuses it when it is built. Where a
    callable draws in two stages, it warns once.

### Fixed

- **`NestedWalkForwardCV` counts inner folds with Python integers**
  ([#189](https://github.com/brandon-behring/temporalcv/issues/189)). With
  `horizon=np.uint8(120)`, a 377-row training fold raised `OverflowError`, and a
  120-row sliding window tried to score folds that did not fit. The search now
  converts whole values of `horizon`, `extra_gap` and `window_size` to Python
  integers and rejects booleans and fractional counts by name.
- **`forecast_encompassing_test` checks `horizon` as `dm_test` does.** `True` ran as 1, and
  `1.5` and `nan` failed inside the statistic with "'float' object cannot be interpreted as an
  integer". `2.0` and NumPy integers become an `int`; `1.5` and `nan` raise `ValueError` and a
  bool raises `TypeError`, each naming `horizon`.
- **`AdaptiveConformalPredictor` moves its level, as Gibbs and Candès do, and its coverage no longer depends on the units of y** ([#55](https://github.com/brandon-behring/temporalcv/issues/55)).
  Each interval is now the prediction ± the ⌈(n+1)(1−α_t)⌉-th smallest of the latest n absolute
  errors, the cutoff of `SplitConformalPredictor`, and the level moves after each step by their
  equation 2, `α_{t+1} = α_t + γ(α − err_t)`. Their equation 1 takes the rank ⌈n(1−α_t)⌉, at
  most one lower; the (n+1) rank is split conformal's finite-sample correction, which this library
  takes. Release 2.5.0 added `γ(err_t − α)` to the cutoff itself, in the units of y. On the design
  of the audit's comparison S16 (200 calibration errors N(0, 1), then 1,000 steps whose variance
  rises ninefold at step 500; α = 0.1; 300 paths), coverage in the 100 steps after the shift was
  0.895, 0.678 and 0.433 with the errors in units of 0.01, 1 and 100, and 0.900, 0.892 and 0.467
  in the last 200 steps; in units of 100 no path recovered. It is now 0.774 at every unit with the
  default step, and 0.889 with `gamma=0.05`, where 26.7% of those intervals are unbounded (none
  with the default); 0.917 and 0.901 in the last 200 steps. No path differs between the units.
  The script and both outputs are in `docs/audits/evidence_2.6.0/aci/`.
  - **`gamma` is now the step of α_t, with the default 0.005**, the step of the paper's
    experiments. It was a step of the cutoff, in the units of y, with the default 0.1, so a value
    chosen for 2.5.0 has no counterpart. A larger step follows a change faster, with intervals that
    vary more and are more often unbounded: from α_t = α = 0.1 with 200 errors in the window, 3
    misses in a row make the interval unbounded at `gamma=0.05`, and 22 at the default.
  - When the rank exceeds the number of errors, which includes every α_t ≤ 0, the interval is
    unbounded, `(-inf, inf)`, and the step cannot be a miss. When α_t ≥ 1 the interval is empty:
    `(inf, -inf)`, whose lower bound is above its upper, so that no value lies in it, and the step
    counts as a miss; `quantile_history` records `-inf`. A step is a miss when the actual value
    lies outside the interval `predict_interval` returns, its bounds included, so a value on a
    bound is a hit even where its error, rounded, exceeds the half-width. Over T steps the share of
    misses is within `(max(α, 1 − α) + γ)/(γT)` of α, whatever the data (their Proposition 4.1).
    Property tests check that bound with the misses counted on the intervals returned, that
    `update` counts the same misses, that α_t stays within `[−γ, 1 + γ]`, that a power of two
    scales the intervals and nothing else, and that a constant added to the stream moves the
    intervals by it.
  - The same series in units that differ by a power of two gives the same path, exactly. In other
    units the errors and the bounds round differently, so a value on a bound in one unit can fall
    outside it in another, and the paths part there.
  - New keyword-only `window`: how many of the latest absolute errors the quantile is taken over.
    `None`, the default, keeps as many as `initialize` was given, as MAPIE and the paper's
    experiments do; an int from 1 to `sys.maxsize` keeps that many; `"all"` keeps every error, as
    conformalForecast does by default.
  - The paths agree bit for bit with R's `conformalForecast::acp(symmetric = TRUE)` 0.2.1 on eight
    runs, among them rolling and expanding windows, unbounded steps, errors equal to the cutoff,
    and steps at α_t ≥ 1 where the error is 0, the window's smallest. They differ only where
    α_t ≥ 1, where `acp` gives the interval of the smallest error and counts a miss all the same
    (`tests/cross_validation/test_aci_vs_r_conformalforecast.py`). No run comes near a tie in the
    rank of its quantile, where R's rounding can take the next rank and the paths can part.
  - The first interval is split conformal's. Release 2.5.0 took the cutoff of #76: one rank higher
    where split conformal's rank k is below n (the 91st smallest of 99 errors at α = 0.1, where
    split conformal takes the 90th), the same at k = n, and the largest error where k > n, where
    the interval is now unbounded, with a warning. So a first interval that was finite can be
    unbounded after the upgrade: with fewer than (1 − α)/α errors in the window.
  - New attributes `alpha_history` and `current_alpha`; `quantile_history` holds the half-widths,
    `inf` and `-inf` included, as a record: the predictor no longer reads it. `alpha` and `gamma`
    must be real numbers, kept as Python floats: a boolean, an array, a string, a `Decimal` or a
    duration raises `TypeError`, and a `gamma` with `gamma * min(alpha, 1 - alpha)` below 2⁻⁵⁰, a
    step that could round away, raises `ValueError`, as does a `window` above `sys.maxsize`.
    `initialize` warns when the first interval is unbounded. It rejects NaN, infinities, complex
    numbers, arrays of different lengths, one of length 1 included, which release 2.5.0
    broadcast, and errors that overflow. `update` and `predict_interval` take one finite number,
    or an array that holds one. A call that raises, or a warning of `initialize` made an error,
    leaves the predictor as it was.
  - Each update inserts the new error into a sorted list of the window's errors and takes out the
    oldest: O(log n) comparisons and a move of up to n references, n the size of the window.
  - Examples 05 and 15, notebook 11 and the docs use the new meaning. Example 15 takes
    `gamma=0.02` to follow its 30-day crash; the others take the default. Example 15 printed that
    coverage was maintained in every regime, whatever it was; it now names the regimes outside
    80–95%, and counts unbounded and empty intervals apart from its widths. Where it printed that
    the quantile grows during crashes and shrinks in calm, it prints each regime's median (0.0385
    calm, 0.1978 crash, 0.1315 recovery). Notebook 11 read the
    private `_current_quantile`, which is gone, and its shift fell inside the calibration; it now
    falls after 98 updates, and the notebook reports the coverage before and after it.

- **`pt_test` with `move_threshold` (three classes) is the test of Pesaran and Timmermann (1992,
  section 2)** ([#125](https://github.com/brandon-behring/temporalcv/issues/125); audit of
  2026-12-08, 04 STAT-02). Release 2.5.0 divided by an ad hoc variance, `5 P*(1 - P*) / n`: on
  the paper's Table 1 (the INSEE survey, n = 1628) it gave s_n = 7.68, where Table 2 prints
  s_n² = 285.6, and under independence it rejected in at most 0.03% of samples at a nominal 5%.
  The statistic is now section 2's, `s_n = sqrt(n) S_n / sqrt(V)`, with
  `S_n = sum_i (P_ii - P_i. P_.i)` over the 3-by-3 table of actual against predicted classes and
  `V` its delta-method variance, computed from the counts in integers. Every three-class
  statistic and p-value changes.
  - By default `V` is taken at the shares that independence implies, as section 1 takes the
    two-class variances; on a table without flat values the three-class statistic is then the
    two-class one times `sqrt((n - 1)/n)`. `V/(n - 1)` is then exactly the variance of `S_n`
    over the permutations of the predicted classes with the counts of each class held fixed, so
    the default is `sqrt(n/(n - 1))` times the number of correct forecasts standardized by its
    permutation mean and standard deviation: a normal approximation to the exact conditional
    test. The new option `variance_method="observed"` takes `V` at the observed shares, as the
    paper did: Table 1 gives s_n² = 284.68 (s_n = 16.87), and
    the default 336.90 (s_n = 18.35). Pearson's chi-square of the printed table, 409.5 against
    the 410.7 printed beside it, is off by the same 0.3%, so the printed counts are not exactly
    those the figures came from; no change of one cell by up to 60, and no permutation of one
    cell's digits, reproduces either figure.
  - The default is the variance with the better size, and the paper's is the option, as with
    `cw_test` (#175). At the observed shares the variance is zero on tables that hold evidence:
    ten periods in each class, all forecast right, have an exact conditional p-value of 1.8e-13
    but no finite statistic, and so has `[[20, 0, 0], [0, 0, 5], [0, 5, 0]]` (exact p 0.020; by
    default s_n = 2.449, p = 0.0072). Near such tables the variance is small, the statistic
    large, and nothing warns: `[[19, 1, 0], [0, 0, 5], [0, 5, 0]]` gives p = 4.4e-20 at the
    observed shares, against an exact 0.036 and 0.016 by default. With
    opposed class shares and no flat values (80/0/20 against 20/0/80) it rejected in 20.5% of
    samples at n = 30, where the default rejects in 2.0%.
  - Size at 5% under independence, n from 30 to 1,000, 20,000 draws a cell: by default 0.048
    to 0.057 with the same moderate class shares in both series, 0.049 to 0.056 with different
    shares that include flat values, 0.020 to 0.049 with opposed shares and no flat values, and
    0.076 at n = 30 falling to 0.056 with very skewed shares (85/10/5); with `"observed"`, in the
    same order, 0.041 to 0.049, 0.047 to 0.066, 0.058 to 0.205, and 0.008 to 0.036. With 90/10
    shares of up and down in both series and no flat values, the default rejects in 0.055 to
    0.088, the two-class test in 0.055 to 0.089, and `"observed"` in 0.002 to 0.029. The
    two-class statistic is larger by `sqrt(n/(n - 1))`, so near the level the two can decide
    differently: `[[11, 31], [0, 8]]` gives p = 0.0489 with two classes and 0.0506 with three.
    The script and both outputs are in `docs/audits/evidence_2.6.0/pt_three_class/`.
  - Where one class dominates either series, the number of correct forecasts takes few values
    over the permutations, and the normal p-value can be far from the exact one in either
    direction: `[[24, 3, 1], [1, 0, 0], [0, 0, 1]]` gives 0.033 by default against an exact 1/6.
    That number moves in steps of 2 where the two series use two classes between them, as with
    two classes always, and of 1 otherwise. Where its permutation standard deviation is above 0
    and below one step, the test warns, with two classes or three and with either variance, and
    names an exact conditional test of that number (Fisher's, with two classes). That test is exact where, given the counts, every order of the predicted classes is equally likely, as under independence with class probabilities that do not change over time; where both series trend, neither its p-value nor the normal one holds. The
    threshold is a heuristic: `[[1, 0, 0], [0, 1, 0], [9, 9, 10]]`, with a standard deviation of
    1.14, gives 0.038 by default against an exact 0.115, without a warning (#200). In the
    simulations the default rejected in 0 to 9.8% of the draws so warned (where those were at
    least 1% of a cell; at most 13% in any cell) and in 0 to 7.2% of the others, and
    `"observed"` in up to 28.8% of the draws so warned.
  - Where the variance is zero the statistic is undefined, and the test warns. Under
    independence that happens only where a class never changes, and the p-value is 1. With
    `"observed"` it happens also on tables where both series change class, which can hold
    strong evidence either way, such as every forecast right with the classes equally frequent:
    the p-value is then `nan` too, not 1, and the warning gives the default's statistic and
    p-value.
  - `PTTestResult` has a field `variance_method`, the variance used, as `DMTestResult` and
    `CWTestResult` have; its `SCHEMA_VERSION` is 2. `_pt_general_statistic` refuses a masked
    table and a `timedelta64` one, and adds counts beyond the range of their integer type
    exactly.
  - `move_threshold`, and the thresholds of `classify_moves`, `compute_move_conditional_metrics`,
    `compute_direction_accuracy`, `compute_move_only_mae` and `compute_persistence_mae`, must be
    real numbers, finite and at least 0: `TypeError` for a boolean, a `numpy.timedelta64` or a
    non-number, `ValueError` otherwise. The sign and the range are checked on the value itself,
    so an integer or a fraction beyond the largest float is refused, even when it would round
    down to it, and so is a negative value that rounds to -0.0. In 2.5.0 a NaN or infinite threshold labelled every value flat without an error,
    and `pt_test` and `compute_persistence_mae` accepted a negative one.
  - The module docstring said that the test needs 20 observations and that the three-class mode
    was unpublished. Both are corrected, and its tag moves from [T3] to [T1].

- **`pt_test` with two classes leaves out the periods whose actual or predicted value is zero,
  and needs 30 of the rest** ([#196](https://github.com/brandon-behring/temporalcv/issues/196);
  audit of 2026-12-08, 04 STAT-24). A behaviour change wherever a value is zero; without zeros
  the statistic is unchanged and still gives the paper's 5.44 on its CBI example. Section 1
  assumes that neither series is zero. Release 2.5.0 left out zero actual values but kept zero
  predictions, counted as wrong in `P̂` but as "not up" in `P*`, so `P*` overstated the accuracy
  that independence implies: at n = 200 it rejected in 1.0% of samples with 5% zero predictions,
  0.1% with 10%, and none of 20,000 with 30%. It now rejects in 0.047 to 0.053, with balanced
  signs and zero predictions drawn independently. The test warns when it leaves periods out, and
  the result's `n` counts those kept. Below 30 remaining periods the test raises `ValueError`: on the audit's case, 30 periods with 25 zero
  actual values, release 2.5.0 tested 5 observations (z = 1.52, p = 0.064) without a warning,
  and when every actual value was zero it warned and returned `nan`. A forecast that never
  changes class, such as persistence, gives the test no evidence; compare its losses with
  `dm_test`.

- **`cw_test` holds its level at a horizon above 1 on the design of #175** ([#175](https://github.com/brandon-behring/temporalcv/issues/175)). Its default variance is now that
  of `dm_test`: the autocovariances up to lag `h - 1`, each with weight one and divisor `n`
  (Bartlett weights `1 - k/h`, with a warning, where that sum is not positive), and the factor of
  Harvey, Leybourne and Newbold. Release 2.5.0 weighted them `1 - k/h` with divisors `n - k`. When
  the larger model's extra predictor is irrelevant (the design of #175; 2,000 samples, one-sided,
  5%), it rejected in 0.080 and 0.073 of samples at `h = 4` with 100 and 400 forecasts, and in 0.068
  and 0.065 at `h = 8`; it now rejects in 0.049, 0.042, 0.049 and 0.036. At `h = 1` nothing changes
  (0.033 and 0.036). With few forecasts it still rejects too often: on DGP 2 of Clark and West with
  P = 40 (37 forecasts at `h = 4`), in 0.072 of samples at 5% and 0.123 at 10%. The script and both
  outputs are in `docs/audits/evidence_2.6.0/cw_test/`.
  - `h` must be a whole number below the number of observations, as in `dm_test`. For `h = n`
    release 2.5.0 returned -0.0 with p = 1, and for `h = 2.5` NumPy's `TypeError`.
  - The function warns when the variance needs more autocovariances than a quarter of the
    observations, as `dm_test` does.

- **`cw_test` forms the adjusted differential in a unit of its own** ([#179](https://github.com/brandon-behring/temporalcv/issues/179)). The errors and
  forecasts are divided by one power of two before any square, the mean is removed in two passes,
  and a differential that does not vary beyond the precision of its inputs has zero variance, the
  convention of `dm_test`. On release 2.5.0:
  - A constant adjusted differential of -0.18 (restricted errors of 0.3, unrestricted errors of 0,
    forecasts the negatives of the errors) gave -3.55e16 with p = 0 (HAC) and -1.10e16 with
    p = 0.001 (self-normalized). Both now warn of a zero variance and return `nan` with p = 1.
  - Restricted errors of 1e-100 and 2e-100 gave `nan` with a warning of zero variance, and raised
    `FloatingPointError` under `np.errstate(under="raise")`. Errors of `2**-538` lost their squares
    (`nan`, where the statistic is 0). Restricted errors of `[1, 2] * 2**510` gave the statistic
    `nan` and the means `-inf`. Each now gives the statistic of its rescaled copy, and the means are
    finite where they are floats.
  - Errors of `1 + k * eps` against zeros, whose squared losses differ only in their last digits,
    gave 4.91e15 with p = 0 (HAC, in either order) and the self-normalized statistic 1.04e16,
    6.15e15 in reverse order. They are now taken as equal, as `dm_test` takes them.
  - Integer forecasts beyond `2**53` that round to one double while the errors show that they
    differ (forecasts of `2**54 - 1` and `2**54 + 1`, errors of 1 and -1): 2.5.0 took them as
    equal and returned 6.32 with p = 2.5e-10, where the exact adjusted differential is -4 and 4 in
    turn. Two equal forecasts are now exact only where the errors are equal too, and two equal
    errors of the same sign only where the forecasts are, since errors of the same actual values
    satisfy `e_u - e_r = yhat_r - yhat_u`. Otherwise they keep the uncertainty of their last
    place, and here the test warns and returns `nan`.
  - An infinite error or forecast raises `ValueError` (2.5.0 returned `nan` with p = 1), and so
    does a gap between the forecasts beyond the largest float, or a long double whose conversion
    to double overflows, under any error setting (2.5.0 raised `FloatingPointError` under
    `np.errstate(over="raise")`). The warning of a zero variance now
    reads "CW test variance is zero, or too small to be told from zero at the precision of the
    errors and forecasts".

- **`BootstrapUncertainty` covers its target**
  ([#129](https://github.com/brandon-behring/temporalcv/issues/129); audit of 2026-12-08, 16 G6, design E9a). Release
  2.5.0 took the `alpha / 2` and `1 - alpha / 2` percentiles of residuals drawn with replacement,
  10,000 for each prediction. Percentiles carry no finite-sample correction: with 100 calibration
  residuals, 100 test points, i.i.d. N(0, 1) errors and a 95% target, the intervals covered 94.14%
  over 2,000 replications. The bounds are now the prediction plus the residuals of ranks
  `a = (n + 1 - k) // 2` and `b = a + k`, with `k = ceil((n + 1)(1 - alpha))`, the rank
  `SplitConformalPredictor` uses: a new exchangeable residual falls between them, bounds
  included, with probability at least `k / (n + 1)`. On the same draws they cover 95.13%
  (`k / (n + 1)` = 95.05%); at 39 residuals 95.08% (93.45% before), and at 50 residuals for a
  90% target 90.39% (88.36%). The script and both outputs are in
  `docs/audits/evidence_2.6.0/bootstrap_uncertainty/`.
  - Nearly every interval changes. The intervals no longer depend on a seed, and a call no longer
    takes time in proportion to `n_bootstrap`; the block-wise draws of 2.5.0 are gone with them.
  - Below `2 / alpha - 1` residuals (39 at `alpha=0.05`) a bound is infinite, as the ranks require,
    and `fit` issues a `UserWarning`: the lower bound from 19 to 38 residuals, where the symmetric
    bounds of `SplitConformalPredictor` are still finite, and both below 19. With 10 residuals at
    `alpha=0.05`, 2.5.0 returned their smallest and largest, which cover 9/11 = 81.8%; the
    interval is now `(-inf, inf)`, as `SplitConformalPredictor` gives.
  - `fit` and `predict_interval` raise `TypeError` for complex numbers, durations and dates, and
    `ValueError` for arrays that are not one-dimensional and for NaN or infinite values; `fit` also
    for no residuals and for residuals that overflow. Release 2.5.0 returned NaN bounds for one NaN
    residual among 100, kept an infinite one and returned finite bounds without a word, and
    raised NumPy's error at `predict_interval` for none and for two-dimensional arrays.
  - The split conformal rank is computed in double precision when `alpha` is a NumPy float16 or
    float32, for `SplitConformalPredictor` too: in float16, `(n + 1) * (1 - alpha)` gave the rank
    2052 for 2050 scores at `alpha=0.0001`, and `BootstrapUncertainty` a lower rank of -1.
  - `PredictionInterval.method` is still `"bootstrap"`, and the class keeps its name.

- **Sliding nested cross-validation tunes the model in each outer window**
  ([#171](https://github.com/brandon-behring/temporalcv/issues/171)).
  With a 120-row sliding window and three requested inner folds, `NestedWalkForwardCV`
  previously scored zero folds and selected the first candidate. It now scores all three
  by expanding the inner training set within the outer window, keeping the forecast gap.
  Every sliding fit with more than one candidate can therefore select another candidate, so
  `best_params_`, the outer scores and the refitted model can differ from 2.5.0. The
  docstring and `SPECIFICATION.md` §5.3 no longer say that `window_type` sets the window of
  both loops, and the warning for an inner search on fewer folds than requested names the
  minimum inner training rows instead of `window_size`.

- **`NestedWalkForwardCV` refuses `scoring="r2"`, and a score that is not finite no longer wins
  the search** ([#187](https://github.com/brandon-behring/temporalcv/issues/187)). Every inner
  validation fold and every outer test fold holds one row, where R² is not defined:
  `r2_score` returned NaN for every candidate, `np.argmax` ranks NaN first, and the search
  returned the first candidate of the grid in every outer fold. On 500 rows with
  `param_grid={"alpha": [1000.0, 0.01, 1.0]}`, release 2.5.0 picked alpha 1000, the worst,
  in every fold; the mean squared error picks 0.01 or 1.0. `scoring="r2"` now raises
  `ValueError`: over the pooled validation rows, R² ranks the candidates as
  `"neg_mean_squared_error"` does, for targets that are not all equal. It raises when the
  search is constructed, as does `sklearn.metrics.r2_score` given as the callable, and so
  does an unknown string, which raised only in `fit` before. A candidate whose mean inner
  score is not finite, from a callable scorer, is not selected, and a `UserWarning` names it
  and its outer fold; if none is finite, `fit` raises `ValueError`. Means are compared in the
  type the scorer returns. An outer score that is not finite warns, as does an outer mean that
  overflows. An empty grid raises `ValueError`. The API page's example of
  `GridSearchCV` with `WalkForwardCV` passed no `scoring` and so selected the first candidate in
  the same way; it now passes one, and says why.

- **`NestedWalkForwardCV` copies each parameter value before each fit**
  ([#188](https://github.com/brandon-behring/temporalcv/issues/188)). An estimator given as a
  grid value, such as `param_grid={"model": [SGDRegressor(warm_start=True)]}` for a pipeline
  step, was one object that every inner fit, outer fit and the refit fitted in turn, and that
  `best_params_` returned fitted. With `warm_start=True` an inner validation score then
  depended on targets of later rows: on 500 rows, adding 5 to `y[495]` changed the score of row
  494, fitted on rows up to 492, from -0.4185917396 to -0.4184888409; it is now -0.4507776933
  either way, as for any fit on the same rows. Each value is now copied with
  `sklearn.base.clone(value, safe=False)`, as scikit-learn's searches do. Plain values such as
  numbers and strings give the same results. A value that can be neither cloned nor
  deep-copied, such as an object holding a lock, now raises `TypeError` naming the parameter,
  as it fails in scikit-learn's searches. The outer folds' vote hashed every value, so a list
  or an array as a value failed after every fit; such a combination now votes by its index in
  the grid. The class docstring said that a tie went to the "lowest-valued" combination; it
  goes to the one an earlier outer fold selected, as it always did.

- **`compare_horizons` and `compare_models_horizons` test each horizon on its own errors**
  ([#118](https://github.com/brandon-behring/temporalcv/issues/118); audit of 2026-12-08, 04
  STAT-08). Release 2.5.0 took one pair of error series, or one array per model, and ran the test
  on it at every horizon. Only the HAC bandwidth and the small-sample factor changed with `h`, so
  that a "degrading" pattern or a first insignificant horizon came from one series alone: in the
  audit's case, p-values from 0.0212 at h = 1 to 0.0796 at h = 12 from identical data, and a first
  insignificant horizon above 1 in 47 of 400 seeds. The errors of each model now map each horizon
  to its errors, `{1: errors_h1, 4: errors_h4}`, and the result at `h` is
  `dm_test(errors_1[h], errors_2[h], h=h)`, or `compare_multiple_models` on the errors of `h`.
  - `horizons` defaults to the horizons of the mappings, in increasing order; given, it selects
    and orders them. The default `(1, 2, 3, 4)` is gone with the call it served.
  - One array each with several horizons, or with none, raises `ValueError`, which names the
    mapping to pass. One array each with one horizon is the test at that horizon, as before.
  - The mappings must hold the same horizons; a horizon must be a whole number, at least 1, and
    `horizons` must not name one twice or one the mappings lack.
  - `MultiHorizonResult.to_markdown()` labels the first horizon where the test does not reject
    "First horizon not significant", not "Predictability horizon": a test that does not reject is
    not evidence that an advantage is gone.

- **The regime indicators of a row used later rows, and nothing said so**
  ([#133](https://github.com/brandon-behring/temporalcv/issues/133); audit of 2026-12-08,
  05 CVG-14). Both changepoint detectors find a changepoint with the rows after it, and
  `classify_regimes_from_changepoints` labels each segment by statistics of all its rows,
  against thresholds taken across all segments. On 200 series of 120 rows with a level shift
  at row 60, `periods_since_change` from a detection on the whole series differed from the
  value known at each row on 7.25 of 101 rows on average (10.99 with PELT), and PELT's labels
  on 7.18. Changepoints from the training rows did not suffice: replacing the rows after the
  first 70 changed the labels of 68.6 of the 70 training rows on average. The new keyword
  `train_size` of `create_regime_indicators` and `classify_regimes_from_changepoints` takes
  the labels from the training rows alone and gives every later row the last training label;
  a changepoint at or after `train_size` raises `ValueError`. With it no indicator of any row
  changed. The default is unchanged, and the docstrings now say that detection is offline
  (`docs/audits/evidence_2.6.0/regime_indicators/`).

- **The default block length of the block bootstrap was called optimal** (#135; 04 STAT-21, 12
  LIT-06). `n ** (1/3)` is the order at which the block length that minimizes the mean squared
  error of a bootstrap variance grows (Kunsch 1989; Hall, Horowitz and Jing 1995); the constant
  that makes it optimal grows with the persistence of the data. `compute_block_length`, the
  module of `moving_block_bootstrap`, the gates, `MovingBlockBootstrap` and `SPECIFICATION.md`
  tagged `floor(n ** (1/3))` "[T1] optimal" and credited it to Politis and Romano (1994), who did
  not give it. The order is now [T1] and its constant 1 [T3], and the documentation says that the
  default is too short for persistent data. The numbers do not change.

- **`compute_pr_auc` returns average precision**
  ([#130](https://github.com/brandon-behring/temporalcv/issues/130); found in the 2.5.0 work on
  #111). Release 2.5.0 integrated the precision–recall curve by trapezoids from the point
  (recall 0, precision = baseline), which is below average precision in general and scores a
  perfect ranking below 1: 0.5244 against scikit-learn's 0.5979 on the audit's case of 40 rows
  with 9 distinct probabilities, 0.933 for three positives ranked above two negatives, and 19/24
  for 0.9, 0.5, 0.5, 0.1 with one positive in the tied pair. `pr_auc` is now the sum, over the
  distinct probabilities, of the recall each adds times the precision of everything at or above
  it: `sklearn.metrics.average_precision_score`, to within 1e-12 in the tests. Those three cases
  give 0.5979, 1.0 and 5/6, and `lift_over_baseline` follows. `precision_at_50_recall` is
  unchanged.

- **The quadratic spectral kernel weighs every lag**
  ([#89](https://github.com/brandon-behring/temporalcv/issues/89); audit of 2026-12-08).
  `long_run_covariance`, `newey_west_se` and `newey_west_covariance` with
  `kernel="quadratic_spectral"` stopped the sum at the bandwidth. The QS kernel is not zero
  beyond it, and the truncated weights are not of positive type, so the estimate could be
  negative and differed from R's. At a bandwidth above 0, each lag `j` of the sample now has
  the weight `QS(j / (bandwidth + 1))`, as in R's `sandwich::kernHAC(bw = bandwidth + 1)` up to
  its last weight above `1e-7` (R leaves out the weights after it), and the estimate is
  positive semi-definite. At bandwidth 0 every kernel weighs no lag, as before. The sum is
  formed by a fast Fourier transform, in `O(k n log n + k² n)` operations. The weight
  `3 (sin x / x - cos x) / x²` is taken from its series below `x = 1` (lags below about a
  quarter of `bandwidth + 1`), where the difference lost about `2 log2(1 / x)` bits:
  `quadratic_spectral_kernel(1, 100_000)` was 1.000000388 and is now 0.9999999998579. Against
  sandwich 3.1.3 (`docs/audits/evidence_2.6.0/hac_qs/`):
  - On the audit's series (n = 200) at bandwidth 4, `Omega` moves from 2.394359714445 to
    2.405144665459, R's value. Every QS value compared, 45 of them, is within 1.7e-13 of R's.
  - On the series 1, −1, … of 40 values at bandwidth 1 it moves from −0.3395 (which raised)
    to 0.0155. Of 10,000 series of an AR(1) with φ = −0.7, n = 40, at bandwidth 3, 1,101
    (11.01%) gave a negative estimate, and none do now.
  - `newey_west_se` on the reference inputs of the tests moves from 0.144220, 0.143751 and
    0.127516 to 0.144003, 0.143182 and 0.125144 at bandwidths 3, 4 and 8. The values
    captured from dml_ts, which also truncated the sum, are no longer reference values for
    QS above bandwidth 0.

  Bartlett and Parzen weights are zero beyond the bandwidth, and their results do not change.
  A bandwidth of 0 still gives weight 0 to every nonzero lag (R's QS at `bw = 1` does not).
- **`dm_test` at a horizon above 1 rejected a true hypothesis too often**
  ([#123](https://github.com/brandon-behring/temporalcv/issues/123); audit of 2026-12-08, C04
  STAT-07, 16 E1). The variance weighted the autocovariances of the loss differential by
  Bartlett's `1 − k/h`. It now gives each autocovariance up to lag `h − 1` the weight one and
  the divisor `n`, which is the default of R's `forecast::dm.test`. Results at `h = 1` do not
  change. Rejection rates at the 5% level under the hypothesis (20,000 samples per cell):

  | | 2.5.0 | Now |
  |---|---|---|
  | n = 50, 100, 200 and h = 2, 4, 8 (27 cells) | 0.067 to 0.139 | 0.048 to 0.121 |
  | n = 1,000 (6 cells) | 0.072 to 0.108 | 0.049 to 0.053 |

  On the audit's four data sets with `h > 1` the statistic moves from 1.495914 to 1.361261,
  from −1.600552 to −1.506784, from 0.397471 to 0.373711 and from −1.058412 to −0.938788.
  With few observations for each step of the horizon the test is still too liberal (0.105 to
  0.121 at n = 50 and h = 8); the docstring carries the table.
  `variance_method="self_normalized"` does not repair that (0.066 to 0.101 in the same cells,
  10,000 samples each, and 0.39 against 0.16 at n = 30 and h = 29), and the texts that
  recommended it for long horizons no longer do.
- **`dm_test` on a loss differential that is constant and not zero** returned a statistic of
  the order of 1e16 with a p-value of 0 when the constant was not a binary fraction (errors
  of 0.1 against 0: 1.94e16 at `h = 1`). The mean, once rounded, differed from the values in
  the last bit, and that passed for variation. It now warns and returns `nan` with a p-value
  of 1.0, as it did for a differential of zero. Both variance methods.
- **`dm_test` in very small or very large units.** The statistic does not depend on the
  unit of the errors, and now neither does the result: the errors are divided by a power of
  two before the losses are taken. With squared loss, errors of 1 and 2 against 1 at
  `h = 2`, multiplied by 1e-81, gave `nan` with a p-value of 1.0, and multiplied by 1e77
  gave `nan` for both. A power of two as the factor now changes no bit of the statistic,
  unless errors are below 2**-1022 (about 2.2e-308) before or after. Such floats are known
  only to 2**-1074, whatever their size, so a variation that they leave unresolved (`nan`)
  can be resolved in a larger unit.
  `mean_loss_diff` is returned in the unit of the errors; squared errors of 1e154 and 0 in
  turn gave a mean of `inf` and now give 5e307. A loss differential far smaller than the
  errors is divided by its own size as well: errors of 1 with differences of a few times
  2**-660 gave `nan`. Under `np.errstate(under="raise")` the function, and
  `compute_dm_influence`, return what they return under NumPy's default settings: for 60
  errors of the order of 1e-200 at `h = 2`, release 2.5.0 raised `FloatingPointError`
  there and returned `nan` without it. It raised as well for errors in extended precision
  (`np.longdouble`) that round to a float below 2**-1022 when converted.
- **`dm_test(variance_method="self_normalized")` and `compute_self_normalized_variance` on values
  that agree in most digits.** The partial sums were those of the values less a mean computed in one
  pass, whose rounding is of the order of the variation of such values and decided the result. The
  mean is now removed in two passes, the second removing what the first left. For 40 absolute errors
  of 1 and 1 + 9·2**-52 in turn, against zeros, the statistic was 1.295e16, and 1.771e16 for the
  same errors in reverse order; it is 5.661e16 for both, the value of exact arithmetic.
  `compute_self_normalized_variance` of `[1, 1 + 9·2**-52] * 2` was 9.24e-32 and is 1.248e-31, its
  value for the same series less 1. It also computes in double precision at least, keeping the
  digits of a wider type such as `np.longdouble`, on the values divided by a power of two near the
  largest: four float32 values of ±1e-23 gave 0.0, and give 1.25e-47, and `[1e154, -1e154] * 2` gave
  `inf`, and gives 1.25e307. A result beyond the range of floats overflows or underflows as NumPy's
  settings say: `[1e200, -1e200] * 2` in `np.longdouble` gave `inf` without a warning, and
  `np.errstate(over="raise")` now turns it into an error, as for doubles. Values that vanish on the
  way to a result that does not are ignored under any setting.
  `cw_test(variance_method="self_normalized")` calls it: for 40 errors of 1 + k·2**-52 (k from 0 to
  9) against zeros, with equal predictions, its statistic was 1.042e16, and 6.145e15 in reverse
  order; it is 1.871e16 for both, the value of exact arithmetic. For an adjusted differential that
  does not vary (30 restricted errors of 0.3, unrestricted errors of 0, each model's predictions the
  negatives of its errors) it was −1.096e16 with a p-value of 0.001, from the rounding of the mean:
  the self-normalizer is now 0, and the test warns of a zero variance and returns `nan` with a
  p-value of 1.0. The HAC variance of `cw_test` still removes the mean in one pass
  ([#179](https://github.com/brandon-behring/temporalcv/issues/179)).
- **`compute_dm_influence` on loss differences that agree in most digits.** Its scores and flags are
  computed from the differences less their mean removed in two passes, as in `dm_test`. For 43
  absolute errors of 1, the first nine raised by 9·2**-52, against zeros, release 2.5.0 flagged
  those nine at 2.185 standard deviations from the mean, and flagged all 43 blocks. The nine lie
  √(34/9) = 1.944 standard deviations from the mean, and nothing is flagged. A block's score is now
  the sum of its centred values over the number of the other values, times √n: the difference of the
  two means that it was, without their cancellation. The sum is compensated (the rounding of each
  addition is added back), and where it is within the error of the mean of two passes, the values
  are centred again on a mean computed to twice the precision of a float, the rounding of each
  subtraction kept, so that a value far larger than the mean does not absorb it. Where one mean is
  within the precision of every block's sum (the uncertainty of its losses, each error taken as
  known to one unit in its last place as in `dm_test`, and the rounding of the sum), the blocks'
  losses are equal up to their precision, and every score is zero.
- **The R reference of `dm_test` was not R's output**
  ([#87](https://github.com/brandon-behring/temporalcv/issues/87); C06 TEST-01, 16 E13). The
  committed CSV held rounded numbers that R does not return for the script's data, and the
  tests compared signs only. `tests/cross_validation/r_reference` now holds twelve pairs of
  error series as hexadecimal floats, R's own output for them (R 4.5.2, forecast 9.1.0; 288
  rows at h = 1, 2, 4 and 8) and the script that wrote both. The tests assert the statistic
  to 1e-10 and the p-value to an absolute 1e-15 on the 270 rows where R's variance estimate
  is positive. Release 2.5.0 met that at `h = 1` only: at `h = 8` it differed from R by up
  to 3.46 in the statistic and 0.11 in the p-value.
- **`gw_test` on the errors of multi-step forecasts rejected a true hypothesis in most samples**
  ([#124](https://github.com/brandon-behring/temporalcv/issues/124); audit of 2026-12-08, C04
  STAT-03, 16 E3). Release 2.5.0 had no horizon. It took every error for a one-step error,
  used as instrument the loss differential one period back, which is not known when an
  `h`-step forecast is made, and ignored the correlation of the products up to lag `h − 1`.
  Rejection rates at the 5% level when the hypothesis holds, on the audit's design (two
  independent moving averages of order 3 in two designs, squared loss, `n_lags=1`; 10,000
  samples per cell):

  | n | 2.5.0 | `horizon=4` |
  |---|---|---|
  | 100 | 0.876 to 0.933 | 0.020 to 0.023 |
  | 250 | 0.999 to 1.000 | 0.032 to 0.034 |
  | 500 | 1.000 | 0.039 to 0.043 |
  | 2,000 | 1.000 | 0.048 to 0.049 |

  The test is conservative where there are few observations for each step of the horizon
  (0.012 at `h = 8` and 0.015 at `h = 12` with 100 observations), and it has less power than
  at one step. Called without `horizon`, the function returns the statistic and p-value of
  2.5.0, except in the cases of the entries below. `n_lags` needs ten periods for each
  coefficient among the `n − (horizon − 1)` periods that the horizon leaves (the rule of
  2.5.0 at `h = 1`), and `horizon` must be below the number of periods tested.
- **`gw_test`: products that vary in fewer directions than there are instruments.** Where a
  product of instruments and loss differential is a combination of the others in the sample
  (the instruments are collinear, or a lagged differential is zero in every period where the
  differential is not), it is left out, the statistic has one degree of freedom fewer, and
  the function warns; `GWTestResult.q` is the number of products that vary (0 where the loss
  differential is zero in every period tested, where 2.5.0 gave `1 + n_lags`). Release 2.5.0
  compared the statistic with χ²(1 + `n_lags`) in every case: for the differential
  `[0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, -1]` repeated five times, whose lagged product is zero in
  every period, the statistic 5 had a p-value of 0.0821 and now has 0.0253; for a constant
  differential over 80 periods, 7.0e-18 and now 6.2e-19.
- **`gw_test`: the mean and the direction are those of the periods tested.** The first
  `n_lags` periods (at a horizon above 1, `horizon + n_lags − 1`) are instruments only.
  Release 2.5.0 took `mean_loss_diff`, and the direction of the `"less"` and `"greater"`
  alternatives, from every period: for four differentials of 100 and then 100 of −1, with
  `n_lags=4`, it reported a mean of 2.88 and gave `"greater"` a p-value of 2.6e-20, though
  every period tested favours model 1. The mean is now −1.0, and `"less"` has that p-value.
  `mean_loss_diff` changes for any data, by the first `n_lags` periods, and a period whose
  differential is within the precision of the losses of zero counts as zero in it. A mean
  within its own precision of zero (the mean of the uncertainties of the differentials that
  count, and its rounding) has no direction, and both one-sided alternatives return 1.0.
  With squared loss, for errors of −0.891, −0.455 and −0.992 twenty times against −0.992,
  −0.891 and −0.455, after a first period that is an instrument only, the mean of the periods
  tested is exactly zero, and computed it is a rounding, −2.8e-17. Release 2.5.0 gave
  `"greater"` a p-value of 3.4e-13, from the mean of all periods, 0.0031; both alternatives
  now return 1.0.
- **`gw_test` in small or large units.** For one data set 2.5.0 returned a statistic of
  12.757033 in the unit of the errors, and 12.121949 with the errors multiplied by 1e-8: the
  products of the second instrument, of the order of 1e-32, fell below the cutoff of its
  least-squares routine, and the statistic was that of the constant alone. With the errors
  multiplied by 1e-170 it returned 0.0 with a p-value of 1.0 (their squares vanish), and at
  1e80 `nan`. The loss differential of each period is now formed from that period's errors
  divided by the power of two above the larger of them, and kept with that power, so that a
  period of large errors sets no unit in which the others vanish or lose their precision.
  Each column of products is formed relative to its largest product, from the values of its
  factors and their powers of two, and the mean relative to the largest differential. The statistic
  is 12.757033 in each of these units, and a power of two as the factor changes no bit of it.
  Where the mean may be below `2⁻¹⁰²¹`, `mean_loss_diff` is the exact mean of the loss
  differentials as the test forms them (each rounded in the unit of its period) rounded once,
  below the smallest normal float a subnormal float or a zero of its sign, and the one-sided
  alternatives take the sign of the mean before that rounding: for 61 squared errors of 2⁻⁵³⁸
  against zeros, 2.5.0 returned a statistic of 0.0 with p-values of 1.0, and `"greater"` now
  has 4.7e-15.
- **`gate_suspicious_improvement` allows for the persistence of the series when it is given the
  series, and `run_gates_stratified` does so in each regime**
  ([#113](https://github.com/brandon-behring/temporalcv/issues/113); audit of 2026-12-08, C05 CVG-09). The gate HALTs a model more than 20% better
  than persistence. One step ahead, the conditional mean of a Gaussian AR(1) with coefficient φ, the
  best forecast there is, improves on persistence by `1 - sqrt((1 + φ) / 2)` in MAE: 29.3% at φ = 0
  and 19.4% at 0.3.
  - New keyword-only arguments `actuals`, `horizon` and `max_lag`. With `actuals` the gate fits an
    autoregression to the series (order by AIC, up to `max_lag` lags, default 10), takes the
    expected improvement `E` of a forecast from the series' own past over persistence, and HALTs
    when `model_metric < baseline_metric * (1 - E) * (1 - threshold)`. On a random walk `E` is 0 and
    the rule is the old one. `details` gains `expected_improvement`, `reference_ratio`,
    `halt_above`, `warn_above`, `improvement_beyond_expected`, `ar_order`, `max_lag`,
    `lag_autocorrelation`, `horizon`, `n_actuals`, `autoregression_adequate`, `adequacy_pvalue`
    and `adequacy_lags`.
  - **A call without `actuals` gives the results of 2.5.0 and a `FutureWarning`.** The fixed
    thresholds assume a series close to a random walk. `actuals` will be required in 3.0.0. The
    library does not call the gate without it. The examples, the notebooks and the documentation
    pass it, except two pages that show the call of 2.5.0 beside the new one (the API page of the
    gates, and episode 03 of the leakage knowledge base). Where an example compared with another
    baseline, the gate now gets persistence on the same rows. Five results change:
    `12_iot_sensor.py` HALT → PASS; `14_energy_load.py` HALT → WARN; the leaky threshold of
    `17_failure_threshold_leak.py` WARN → PASS; the φ = 0.3 series of
    `03_persistence_baseline.ipynb`, in two cells, WARN → PASS.
  - HALT rates, 4,000 series per case
    (`docs/audits/evidence_2.6.0/gates/suspicious_improvement_oracle.py`):

    | Series and forecast | 2.5.0, and now without `actuals` | Now, with `actuals` |
    |---|---|---|
    | Best forecast of an AR(1), 500 rows, φ = 0, 0.3, 0.5, 0.9 | 100.0%, 37.4%, 0.0%, 0.0% | 0.0% |
    | The same two steps ahead, φ = 0.5 | 68.3% | 0.0% |
    | Best forecast of an AR(2), 500 rows | 17.5% | 0.0% |
    | Forecast 0 of independent zeros and ones (10% ones), 500 rows | 100.0% | 0.0% |
    | Best forecast of a season of 12 (coefficient 0.8), 400 rows | 100.0% | 0.0%, WARN 100.0% |
    | The same with `max_lag=12` | 100.0% | 0.0%, WARN 0.0% |
    | Half the weight on the outcome, AR(1) | 100.0% | 99.7% to 99.9%, WARN the rest |
    | Half the weight on the outcome, season of 12, `max_lag=12` | 100.0% | 99.3% |

  - **A season longer than `max_lag`.** The autoregression misses it and `E` is too low. The gate
    tests the one-step autoregression for the lags it leaves out (an F test that the lags up to
    `max_lag + 10` add nothing, at the 1% level) and gives WARN where it would give HALT when the
    test rejects, for the best forecast and for a leak alike. Set `max_lag` to the season. A series
    too short for its season is not always seen: of weekly series of 62 rows, which leave 6 lags,
    the best forecast is HALT in 4.8% and WARN in 78.8% (2.5.0: HALT in 100.0%).
  - **MAE.** The forecast with the smallest absolute error is the conditional median, and least
    squares estimates the mean. For MAE the reference is the better of the fitted values plus the
    median of their residuals and the median of the series.
  - **Long horizons.** Forecast errors `horizon` steps ahead overlap, so a regression fitted to few
    separate forecast origins overstates what can be gained. Fewer than `31 * horizon` values raise
    `ValueError`. With exactly that many rows of a random walk, at horizons 5 and 12, persistence
    itself is HALTed in 0.0% of series and a leak in 99.8% to 99.9%.
  - The result does not depend on the units or the level of the series.
  - `run_gates_stratified` judges each regime against what the series' own past predicts on the
    rows of that regime, and its per-regime `details` gain `expectation_from` and
    `expectation_rows`. For the conditional mean the report was HALT in 100.0% of series at φ = 0,
    in 85.2% to 86.6% at 0.3 and in 2.9% to 19.0% at 0.5; it is now HALT in 0.0% and WARN in 0.0%.
    With regimes that depend on the previous value (white noise of 5,000 rows) the forecast 0 was
    HALT in 100.0% and is now in 0.0%, and a forecast that leaks in one regime only is HALT in
    99.7%.
  - With `actuals`, `metric_name` must be `MAE`, `RMSE` or `MSE`, because the expected improvement
    depends on the metric. These raise `ValueError`: fewer than `31 * horizon` values, complex
    values, a series on which persistence has no error, `horizon` or `max_lag` given without
    `actuals`, and a `metric_name` that is not a string (it was `AttributeError`).
  - Not changed: `guardrails.check_suspicious_improvement` has the fixed 20% rule and its own WARN
    rule (15%, against the gate's 10%).
- **`gate_theoretical_bounds` has a sampling margin and no longer HALTs the best forecast**
  ([#128](https://github.com/brandon-behring/temporalcv/issues/128); audit of 2026-12-08, C05
  CVG-08 and C16 E7). The gate HALTed below `0.90 * sigma * sqrt(2 / pi)`, with `sigma` from an
  AR(1) fitted to `y_train`. That rule had no margin for the sampling error of the bound or of
  `model_mae`, was right for Gaussian innovations only, and fitted one lag whatever the series.
  - The rule now: HALT when
    `model_mae < bound / tolerance - z * s * sqrt(1 / (m * tolerance**2) + 1 / n_test)`. `bound`
    is the mean absolute error, on `y_train`, of an autoregression with its order by AIC up to
    `min(max_lag, n // 10)`; `s` is the standard deviation of those absolute errors and `m` their
    number; `z` is the normal quantile of `1 - alpha`. The series is centred and scaled before the
    fit, so the result does not depend on its units or its level.
  - **The bound is about a median.** The forecast with the smallest absolute error is the
    conditional median, and least squares estimates the mean. The errors are those of the better
    of two forecasts: the fitted values plus the median of their residuals, and the median of the
    series.
  - How often the best forecast is HALTed, 20,000 series per case
    (`docs/audits/evidence_2.6.0/gates/theoretical_bounds_oracle.py`):

    | Series (training + test rows) | 2.5.0 | Now, with `n_test` |
    |---|---|---|
    | Gaussian AR(1), 100 + 100 | 13.3% to 14.2% | 0.2% to 0.3% |
    | Laplace AR(1), 100 + 100 | 50.3% to 50.7% | 0.4% to 0.6% |
    | Laplace AR(1), 2,000 + 2,000 | 66.4% to 67.2% | 0.0% |
    | Student t(3) AR(1), 2,000 + 2,000 | 93.5% to 93.7% | 0.0% |
    | AR(2), coefficients 1.2 and −0.5, 500 + 500 | 76.2% | 0.0% |
    | Gaussian AR(1), 1,000 + 50 | 17.1% | 0.4% |
    | AR(1) with exponential innovations, 500 + 500 | 65.2% | 0.1% |
    | Independent zeros and ones (37.5% ones), 500 + 500 | 10.2% | 0.2% |
    | Season of 12 (coefficient 0.8), 150 + 100 | 99.7% | 0.0%, WARN 67.7% |
    | The same with `max_lag=12` | 99.7% | 0.1% |
    | Noise with a switching standard deviation, 500 + 500 | 49.5% | 0.5%, WARN 16.6% |
    | AR(1) with GARCH(1,1) innovations, 500 + 500 | 33.1% | 0.1%, WARN 10.5% |
    | AR(1) with a level shift in training, 500 + 500 | 46.7% | 0.1% |

    With `tolerance=1`, which leaves the sampling margin alone, the Gaussian, Laplace and
    Student t(3) rates are 2.2% to 4.6% against a level of 5%.
  - A forecast with half its weight on the outcome is HALTed in 97.3% to 98.7% of the AR(1) and
    AR(2) series and WARN in the rest (2.5.0: 100%), and in 97.3% of the seasonal series with
    `max_lag=12`.
  - **Three checks, and WARN where there would be HALT when one fails.** The lags describe the
    series (an F test that the lags up to `max_lag + 10` add nothing to the autoregression, at
    the 1% level); the absolute errors are independent (Ljung–Box on the absolute residuals at
    the 1% level; volatility that clusters makes the margin too small); and there are at least
    30 forecasts (the margin is a normal approximation). In 2.5.0 an AR(1) that did not fit was
    recorded in `details` and the gate HALTed. With a season longer than `max_lag` or with
    clustered volatility the best forecast and a leak are both WARN (the leak in 100.0% and
    97.4% of series): the gate says that it cannot tell them apart.
  - New keyword `n_test`, the number of forecasts behind `model_mae`. A call without it warns
    with `FutureWarning` and leaves the sampling error of `model_mae` out of the margin: the best
    forecast is then HALTed in 1.0% to 1.3% of Gaussian series of 100 + 100 rows, and in 11.1%
    with 1,000 + 50 rows. `n_test` will be required in 3.0.0. **With a short test period the call
    without `n_test` can be worse than 2.5.0**: with 1,000 training rows and 5 test rows of
    innovations of −1, 0 and 1 the best forecast is HALTed in 29.7% of series (2.5.0: 8.4%),
    because the Gaussian formula of 2.5.0 put the bound of that series too low; for Gaussian
    series it is 37.3% (2.5.0: 41.3%).
  - New keyword `alpha` (default 0.05), the one-sided level of the margin. A nominal level.
  - New keyword `max_lag` (default 10), the largest order tried: set it to the length of the
    season or more.
  - **SKIP when no MAE could HALT**: `model_mae` is below `bound / tolerance` and the margin is at
    least that large. With one forecast from 1,000 training rows this is 53.4% of Gaussian
    series; release 2.5.0 HALTed 53.0% of them
    (`docs/audits/evidence_2.6.0/gates/theoretical_bounds_short_test.py`). With fewer than 30
    forecasts whose errors are often exactly zero (innovations of −1, 0 and 1), the best forecast
    is WARN in 10.2% of series with one forecast and in 4.3% with five, where 2.5.0 HALTed 10.3%
    and 8.4%.
  - A negative `model_mae` raises `ValueError` (it was a HALT), and so do complex values in
    `y_train` (the imaginary part was dropped with a warning).
  - A series the autoregression fits exactly has a bound of 0 and is PASS. An exact fit is judged
    with a tolerance scaled to the data, so `[0, 1, 0, 1, ...]` and a noiseless seasonal series
    are exact fits and a series with noise of relative size 1e-9 is not.
  - `details` gains `ar_order`, `ar_coefficients`, `max_lag`, `standard_error`, `margin`, `alpha`,
    `n_test`, `n_residuals`, `adequacy_pvalue`, `adequacy_lags`, `margin_assumption_warning`,
    `margin_pvalue` and `few_forecasts_warning`. `theoretical_mae` is the bound, and
    `phi_estimate` is still the lag-1 autocorrelation.
  - Not changed: the bound is for a forecast from the series' own past. A correct model that uses
    another regressor is HALTed as before (98.6% of series when the regressor explains 64% of the
    variance; 100% in 2.5.0). The docstring says not to run the gate on such a model.
- **`gate_residual_diagnostics` no longer HALTs autocorrelated residuals whose mean is zero**
  ([#132](https://github.com/brandon-behring/temporalcv/issues/132); audit of 2026-12-08, C05 CVG-10). Its test of a zero mean was the one-sample
  t test, which assumes independent residuals, and a rejection is a HALT with the default flags.
  The residuals are now regressed on a constant and their own lags (the order by AIC, at most
  `min(max_lag, n // 10)`), and the test is the t test of the intercept. When AIC chooses no lag it
  is the one-sample t test, with the same statistic and p-value as before.
  - **The test of the mean can be inconclusive, and then it cannot HALT.** The gate gives WARN,
    names the reason, and lists the test in the new `details["inconclusive_tests"]`. Two things are
    checked: that a unit root is rejected (Dickey–Fuller statistic of the fitted autoregression
    against its 5% critical value), because residuals that trend or wander have no mean to test;
    and that the fit leaves no lags out (an F test that the lags up to `max_lag + 10` add nothing,
    at the 1% level), which is how a season longer than `max_lag` shows.
  - HALT rate on residuals whose mean is zero, 20,000 series per case, level 5%
    (`docs/audits/evidence_2.6.0/gates/residual_mean_test.py`):

    | Residuals | 2.5.0 | Now | Inconclusive now |
    |---|---|---|---|
    | AR(1), 200 rows, coefficient 0, 0.3, 0.6, 0.9 | 4.9%, 14.7%, 32.5%, 65.7% | 5.5%, 5.5%, 5.9%, 7.1% | 0.2%, 0.2%, 0.3%, 16.6% |
    | AR(1), 500 rows | 4.8%, 14.8%, 32.8%, 65.5% | 5.0%, 5.1%, 5.3%, 6.0% | 0.2%, 0.2%, 0.2%, 0.3% |
    | AR(1), 50 rows | 5.0%, 15.0%, 32.8%, 68.4% | 6.6%, 8.8%, 7.7%, 7.5% | 2.1%, 4.6%, 16.2%, 83.9% |
    | Random walk, 200 rows | 94.5% | 4.8% | 94.3% |
    | Season of 12 (coefficient 0.8), 240 rows | 46.3% | 0.0% | 100.0% |
    | The same with `max_lag=12` | 47.0% | 4.9% | 90.9% |
    | Weekly season (coefficient 0.9), 50 rows | 44.4% | 3.9% | 95.0% |
    | Errors of a three-step forecast, 200 rows | 25.7% | 3.2% | 32.9% |

  - **Still oversized in short samples**: 6.6% to 8.8% with 50 rows, against a level of 5%.
  - **Power.** A mean 3 standard errors from zero is HALTed in 84%, 81% and 66% of series of 200
    rows at coefficients 0, 0.6 and 0.9, and in 81%, 65% and 16% of series of 50 rows: persistent
    residuals of a short sample are mostly inconclusive.
  - Four other tests of the mean were measured on the same design (`mean_test_candidates.py`). At
    coefficient 0.9 with 200 rows, `newey_west_se` rejected in 34.7% of series,
    `newey_west_se(prewhiten=True)` in 10.4%, the self-normalized statistic in 9.4%, and the test
    adopted in 7.4%.
  - The result does not depend on the units of the residuals. The regression is fitted to the
    scaled series and the intercept's variance comes from a decomposition of the design.
  - A fit that is exact is judged with a tolerance scaled to the data: `[-1, 1, -1, ...]` has a
    mean of zero and is not a bias HALT, and `[0, 1, 0, ...]` is.
  - `max_lag=0` gives the one-sample t test (the Ljung–Box test still uses one lag). Complex
    residuals, and a `max_lag` that is negative or not an integer, raise `ValueError`.
  - New keyword `halt_on_bias` (default `True`): with `False` a rejected mean is a WARN, as
    `halt_on_autocorr` and `halt_on_normality` do for the other two tests.
  - `details["tests"]["mean_zero"]` gains `ar_order`, `degrees_of_freedom`, `method`, `conclusive`,
    `reason`, `unit_root_statistic`, `unit_root_critical_value`, `adequacy_pvalue` and
    `adequacy_lags`.
  - Constant residuals: all zeros give a p-value of 1 (it was NaN); another constant gives 0, as
    before. Residuals in two columns raise `ValueError` naming `residuals` (they raised
    `TypeError` from a conversion).
  - The three tests are not corrected for one another, and the docstring says so: Gaussian white
    noise is WARN or HALT in 14.5% of series of 200 rows (14.0% in 2.5.0) and in 17.2% of series of
    50 rows.

- **`spa_test`: the main p-value could not reject, and the statistic was √n too large**
  ([#81](https://github.com/brandon-behring/temporalcv/issues/81); audit of 2026-12-08, C04 STAT-04
  and STAT-09, 16 E5). The p-value added each model's observed statistic to its bootstrap draws.
  The function now returns the p-values of `arch.bootstrap.SPA`; `pvalue` is the consistent one.
  On the audit's three designs (500 observations, mean block length 10, 10,000 draws):

  | Design | `pvalue` 2.5.0 | `pvalue` now | `statistic` 2.5.0 | `statistic` now |
  |---|---|---|---|---|
  | One better model, four equal | 0.5038 | 0.0023 | 87.803 | 3.871 |
  | One slightly better model, 40 poor | 0.6923 | 0.0468 | 43.769 | 2.051 |
  | Ten equal models | 0.8339 | 0.4592 | 32.665 | 1.431 |

  At the 5% level it rejected in 0 of 600 data sets with five models on the null, and in 0 of 200
  with one better model; now in 6.0% and in 70.0%.
  - `pvalue_consistent` was Hansen's upper p-value with another standard error, and
    `pvalue_lower` matched none of Hansen's (1.0000 on the second design; now 0.0193).
  - Two conventions are arch's and differ from Hansen (2005): the standard error is estimated
    again in each draw, and the statistic is not floored at zero.
- **`reality_check_test` is White's test** (#81). It was studentized, and studentized again in each
  draw, with a statistic √n too large. It is now `arch.bootstrap.SPA(studentize=False)`, upper
  p-value, and the statistic is `max_k √n · mean(d_k)` in the units of the loss. On the second
  design above: p-value 0.6695, now 0.8650; on the first: statistic 87.803, now 5.662.
- **`pp_test` is the Phillips–Perron test**
  ([#93](https://github.com/brandon-behring/temporalcv/issues/93); C04 STAT-20). It was a
  Dickey–Fuller regression with zero lags and no correction. It is now
  `arch.unitroot.PhillipsPerron` (Z-tau). On 1,000 unit-root series of 200 values whose differences
  are AR(1) with coefficient 0.8, it rejected the true unit root in 10.4% of series at 5%; now in
  2.9%. On one such series: statistic 3.2649 with `lags_used` 0, now 1.2148 with `lags_used` 15.
- **`GARCHVolatility`: the `ImportError` names the extra** (`pip install 'temporalcv[arch]'`).
- **The conformance checks check under `python -O`**
  ([#137](https://github.com/brandon-behring/temporalcv/issues/137); audit of 2026-12-08, C03
  CODE-08). `check_temporal_splitter`, `check_temporal_estimator`, `check_bootstrap_strategy` and
  `check_forecast_adapter` were written with 44 `assert` statements, which `python -O` (and
  `PYTHONOPTIMIZE=1`) removes. In 2.5.0, under `-O`,
  `check_temporal_splitter(KFold(3, shuffle=True, random_state=0))` returned `None`; in a normal
  run it raised `AssertionError` for the lookahead. Each check is now an `if` test that raises
  `AssertionError` with the same message, so the two runs agree. Nothing changes in a normal run.
- **`run_benchmark_suite(checkpoint_dir=...)` returns a stored result only for the same run**
  ([#136](https://github.com/brandon-behring/temporalcv/issues/136); audit of 2026-12-08, C03
  CODE-16). A checkpoint was found by the dataset's name alone.
  - Three synthetic datasets (seeds 0, 1, 2), all named `synthetic_ar1`, with `NaiveAdapter` and a
    new checkpoint directory: 2.5.0 returned the MAE of the first for all three (0.417391,
    0.417391, 0.417391); the values are 0.417391, 0.318401 and 0.142642, as without checkpoints.
  - A second run in the same directory that asked for `SeasonalNaiveAdapter(season_length=4)`
    received the stored result of `Naive` (MAE 0.417391, where the model asked for has 0.237808).
    Another `primary_metric`, `aggregation_mode`, `include_dm_test` or adapter parameter did not
    cause a new computation either.
  - A checkpoint now carries a key: a SHA-256 hash of the dataset's name, horizon and train and
    test values, of each adapter's class, names and parameters, of the three settings, and of
    the version of temporalcv. The file is named `<dataset>-<first 16 characters of the key>.json`
    and stores the whole key, which is compared on load. A run that differs in any of these
    computes its result and writes its own file; the same run resumes as before.
  - A checkpoint file written by 2.5.0 has no key and is not used. A `UserWarning` names the file
    each time until it is deleted.
  - `save_checkpoint` and `load_checkpoint` gain an optional keyword `key`. Without it they read
    and write as before. `load_checkpoint(path, key=...)` warns and returns `None` for a file with
    another key or none. `list_checkpoints` names each dataset once, in sorted order.
- **CI steps that could not fail now report what they find**
  ([#151](https://github.com/brandon-behring/temporalcv/issues/151),
  [#152](https://github.com/brandon-behring/temporalcv/issues/152); audit of 2026-12-08, 07 CI-02
  and CI-03).
  - The nightly job runs the whole suite, with the benchmarks, on the latest release of every
    dependency, and fails on pytest's exit code. It ran the `monte_carlo` and `slow` markers only,
    which the pull-request job runs too, piped pytest through `tee` without `pipefail`, and failed
    only where the output said `FAILED`, so an error passed. It now uploads the installed
    versions with the results.
  - The notebook checks, on pull requests and nightly, read the copies that nbconvert has just
    executed (`scripts/check_executed_notebooks.py`). They read the saved notebooks, whose outputs
    are whatever was last saved, so they could not see the run. Every notebook runs, and the
    step names each one that stops.
  - The Codecov upload failed on every run of 2.5.0 ("Token required - not valid tokenless
    upload") and the step passed. It now passes the token `CODECOV_TOKEN`, shows as a failed step
    when the upload fails, and leaves the job to the tests, whose coverage floor is 80%. The
    coverage table is in the job summary.
  - The link check reported nothing (`|| true`). Each broken or timed-out external link is now a
    warning on its page and line (`scripts/report_broken_links.py`), and the step fails when the
    check itself does not run. A link that the site refuses to automated requests (401 or 403),
    as the publishers behind most DOIs do, is listed in the job summary without a warning: the
    first run found 8 such DOIs and no other broken link. The HTML build already fails on a
    broken internal link or anchor.

### Documentation

- **The README claims what was checked**
  ([#146](https://github.com/brandon-behring/temporalcv/issues/146); audit of 2026-12-08, 08 DOC-14
  and DOC-05, 09 CLAR-03, 11 EXT-01). The comparison table credited sktime with partial DM and PT
  tests, which it lacks, called the horizon handling of sktime and Darts manual, although both take
  the horizon as an argument, and gave sktime's splitters a mark for sklearn, inside whose
  `cross_validate` they fail. It is replaced by the external audit's table, with the versions
  compared, the date and a link to the source of each cell, and adds statsmodels, arch and MAPIE.
  The platform line named macOS, which CI did not test, and the dependency line gave numpy 1.21
  and statsmodels 0.13, below the declared floors; both now state what CI tests. The DM size row
  gave "5% ± 2%" beside a test that accepts 2% to 10%; it now gives the measured rate, 24 of 500
  (4.8%), and the test's band. 18 example headers said "Real-World"; the 17 whose data are
  synthetic say "on Synthetic Data", and example 02 says when it loads M3.
- **Example 09 forecasts each horizon**
  ([#118](https://github.com/brandon-behring/temporalcv/issues/118)). It trains one model per
  horizon on features known at the origin, every horizon forecasting the same test periods, and
  passes the errors of each horizon to `compare_horizons` and `compare_models_horizons`; it passed
  one-step errors before. Its series had an AR coefficient of 0.8 and a seasonal one of 0.3, which
  sum to more than 1, so that the series grew without bound; the seasonal coefficient is 0.15.
  `docs/api/statistical_tests.md`, the multi-horizon and lag-selection tutorials and
  `SPECIFICATION.md` §3.7 show the new input. Their tables of patterns said that "consistent"
  includes "all insignificant", which the code calls "none".

- **Examples 14 and 19 lag their features by the forecast horizon**
  ([#177](https://github.com/brandon-behring/temporalcv/issues/177)). Both said that the gap of
  `WalkForwardCV` removes the leak of lagged features in a forecast made several steps ahead, and
  both kept features that are not known at the forecast origin. The gap separates training rows
  from test rows and changes no feature of a test row: the features must be lagged by at least
  the horizon. The examples, `docs/tutorials/failure_cases.md` and
  `docs/tutorials/examples_index.md` now say so.
  - `14_energy_load.py` forecasts a day ahead (`horizon=24`) and used `load_lag1`, the previous
    hour, and a 24-hour mean and standard deviation that ended at the previous hour. It drops
    `load_lag1` and ends both windows at the origin (`shift(24)`), and its 14-day holdout leaves
    24 hours out between training and test rows, as the walk-forward folds do. Best walk-forward
    MAE: 47.89 MW, now 46.82 MW; the noise of the series is independent from hour to hour, so the
    previous hour told the models little. The gate still gives WARN (31.7% better than
    persistence a day back, was 30.1%). The example no longer explains the WARN by `load_lag1`; it
    prints the gain on Saturdays and Mondays, where persistence a day back crosses the weekend
    (48.4%), and on other days (19.2%).
  - `19_failure_missing_gap.py` forecasts 4 steps ahead. Its correct approach set `horizon=4` and
    kept `y_lag1` to `y_lag4`; it now uses `y_lag4` to `y_lag7`. Its MAE: 0.3893, now 0.6588. The
    wrong approach (lags 1 to 4, `horizon=1`) has 0.3880, was 0.3887: lags up to 7 leave 493 rows,
    where lags up to 4 left 496. The example now also runs the two backtests with one leak each:
    lags 1 to 4 with the gap, 0.3887; lags 4 to 7 without it, 0.6591. `gate_suspicious_improvement`
    HALTed both approaches; it HALTs lags 1 to 4, with the gap or without it, and passes lags 4 to
    7. `gate_temporal_boundary` HALTs the folds of `horizon=1`. The baseline `y[t-4]` is measured
    on the test rows, as the gate's `baseline_metric` requires: 0.7949, was 0.7694 on every row.
- **`newey_west_se`, `newey_west_covariance`, `long_run_covariance` and `optimal_bandwidth` refuse
  masked arrays, dates, durations and strings** (review of
  [#56](https://github.com/brandon-behring/temporalcv/issues/56)). They converted a masked array
  with the values under its mask: `newey_west_se` gave 0.7483 and 173.6087 for two arrays that
  both print as `[-- 2.0 3.0 4.0 5.0]`. A missing date (`NaT`) in a design became a finite
  number (a standard error of 5.4e-20 on four rows), and strings of digits were parsed. Each
  now raises `ValueError` naming the argument, as does a complex number held in an object array,
  whose imaginary part was dropped with only a warning. Arrays of booleans, integers and floats
  are taken as before; an object array must hold real numbers.

## [2.5.0] - 2026-12-21

Numbers change in this release. Each entry gives the old and the new value on a stated case, and
the reference the new value is tested against. Rejection rates are at the 5% level; the scripts are
in `docs/audits/2026-12-08/evidence/`.

The [Known issues](https://brandon-behring.github.io/temporalcv/known_issues.html) page listed 29
entries for this release and they are fixed here, three of them in part; the page now lists what is
open. Three deprecations warn with `FutureWarning` ahead of 3.0.0 (see "Deprecated").

### Added

- **`predictive_signal_test` and `SignalTestResult`: the shuffled-target test as a finding**
  (audit of 2026-12-08, C09 CLAR-02, option B). `gate_signal_verification` reports signal as HALT,
  so a report that contains it is HALT for every model that works. The new function runs the same
  computation with the same arguments and returns `has_signal`, the p-value, the improvement ratio
  and both MAEs. `result.to_gate()` gives the gate `predictive_signal`: PASS when the model has
  signal, WARN when it has none; `to_gate(on_signal="halt")` gives exactly the gate of
  `gate_signal_verification`.
  - On an AR(1) series with coefficient 0.95, a regression on two lags and the same regression with
    a leaking feature both have signal (p = 0.01). With `to_gate()` and
    `gate_suspicious_improvement` against persistence, the first report is PASS and the second
    HALT. With `gate_signal_verification` in the report, both are HALT.
  - `gate_signal_verification` is unchanged in its statuses, messages and numbers. Its `details`
    gain two keys: `signal_detected` (a boolean) and `interpretation` (what the finding means and
    what to check next).
  - Everything after `y` is keyword-only in the new function.

### Deprecated

- **`compute_hac_variance` warns with `FutureWarning` and will be removed in 3.0.0** (C03 CODE-07;
  decision D2: two minor releases of warning before a removal). Use
  `long_run_covariance(d, bandwidth=m)[0, 0] / len(d)`.
  - The two are not equal. The old function divides the lag-`j` autocovariance by `n − j` and can
    be negative (621 of 24,000 white-noise series of 8 to 40 rows with 2 to 6 lags); the
    replacement divides by `n` and cannot. On one MA(1) series of 200 rows with 3 lags:
    0.012220 against 0.012187. Their default numbers of lags differ.
  - `dm_test`, `cw_test`, `reality_check_test`, `spa_test` and `compute_dm_influence` still use the
    old estimator internally and raise no warning; their numbers do not change in this release.
- **`PurgedKFold(shuffle=True)` warns with `FutureWarning`** (C03 CODE-19). Since 2.2.0 it warned
  with `DeprecationWarning`, which Python shows only for code run in `__main__`: a library or a
  notebook helper that built the splitter saw nothing. The removal stays planned for 3.0.0.

### Changed

- **A misspelled option raises `ValueError`**
  ([#94](https://github.com/brandon-behring/temporalcv/issues/94)). `dm_test`, `cw_test`, `gw_test`,
  `forecast_encompassing_test`, `compare_multiple_models`, `compare_horizons`,
  `compare_models_horizons`, `reality_check_test` and `spa_test` check `alternative`, `loss` and
  `variance_method` before computing. In 2.4.1 any unknown string took the last branch:
  `dm_test(e1, e2, alternative="two_sided")` returned the one-sided p-value for `"greater"`. The
  message now reads `alternative must be one of 'two-sided', 'less', 'greater'; got 'two_sided'.`
  Messages that began `Unknown loss function` or `Unknown variance_method` have this form too.
  `TimeSeriesBagger(aggregation=...)`, `wild_cluster_bootstrap(weight_type=...)`, and `WalkForwardCV`
  and `walk_forward_evaluate` (`window_type`) raised already; their messages have this form now.
  `NestedWalkForwardCV` accepted an unknown `window_type` until `fit`; it raises at construction.
- **`compare_multiple_models` tests each pair two-sided and applies Holm's step-down procedure**
  ([#96](https://github.com/brandon-behring/temporalcv/issues/96)). It tested one-sided, in the
  direction it had read from the same data, at the Bonferroni level. With 2, 3 and 5 equally good
  models (n = 100, 2,000 replications) it declared a difference in 11.3%, 7.5% and 7.2% of samples;
  now 5.0%, 3.6% and 3.6% (`resolve/r7_compare_multiple.py`). Each pairwise p-value is twice what it
  was, and its `alternative` is `"two-sided"`. `bonferroni_alpha` keeps its name and value: it is the
  threshold Holm's procedure applies to the smallest p-value.
- **`cw_test(loss="absolute")` raises `ValueError`**
  ([#97](https://github.com/brandon-behring/temporalcv/issues/97)). The Clark–West adjustment is
  derived for squared error. With absolute loss the statistic depended on the units of y: +60.05 at
  one scale and −18.48 when the same data were multiplied by 100
  (`claims_codex/x01_cw_absolute_scale.py`). This change does not touch squared loss; the
  self-normalized variant and the tail p-values of `cw_test` change under "Fixed" below.
- **`pt_test` warns and returns a p-value of 1 when the predicted or the actual direction never
  changes.** The sample then holds no evidence about directional skill. A constant prediction
  returned p = 0.5 without a warning.
- **`forecast_encompassing_test` checks its inputs.** NaN or infinite values raise `ValueError`
  naming the argument (a NaN raised numpy's `LinAlgError`), `h` must be less than the number of
  observations, and integer arrays are converted to float before any arithmetic.
- **The point metrics of `temporalcv.metrics.core` refuse inputs that are not one-dimensional, are
  empty, or contain NaN** (#103, contributed by devoleve; part of
  [#98](https://github.com/brandon-behring/temporalcv/issues/98)). A column vector against a flat
  vector used to broadcast to an n × n matrix and return a number, and `compute_r_squared` of two
  empty arrays returned 1.0. Both now raise `ValueError`.
- **`wild_cluster_bootstrap` reports the Student t interval over folds, and its Webb weights have
  variance 1** (#83). The interval was the 2.5% and 97.5% percentiles of the bootstrap draws
  `mean(w·d)`, which are centred at 0 and not at the estimate, and `se` was the spread of those draws.
  Now `se = s/√G` and the interval is `estimate ± t(1−α/2, G−1)·se`; neither depends on the draws.
  For the folds `[0.3, 0.32, 0.29, 0.31, 0.33, 0.3, 0.28]` (mean 0.3043) with `random_state=0`, `se`
  goes from 0.1179 to 0.0065, the interval from [−0.241, 0.221] to [0.288, 0.320], and the p-value
  from 0.004 to 0.002. The Webb points were ±1.5, ±1, ±0.5 (variance 7/6); they are ±√(3/2), ±1,
  ±√(1/2) (variance 1; Webb 2014, eq. 4). The p-value's statistic is the same, with the corrected
  weights. On the audit's design with equal, independent, normal clusters (10,000 samples per cell),
  at 5 / 8 / 12 clusters the size of the p-value at the 5% level goes from 0.009 / 0.025 / 0.031 to
  0.044 / 0.047 / 0.052, and the coverage of the 95% interval for a mean one fold standard deviation
  from zero goes from 0.730 / 0.507 / 0.147 to 0.948 / 0.952 / 0.948. The docstring no longer says to
  halve the p-value for a one-sided test, and it now says that few, unequal, skewed clusters
  over-reject whatever the method: 0.088–0.091 for this p-value at 8 to 20 such clusters, at a
  nominal 0.05.
- **`SplitConformalPredictor` takes the ⌈(n+1)(1−α)⌉-th smallest calibration residual, and returns an
  unbounded interval when that rank exceeds n** (#76). The cutoff was one rank higher when the rank was
  below n, and the largest residual when the rank exceeded n. With residuals 1, 2, ..., n, `quantile_` goes from 19 to 18 at
  n = 19, α = 0.1; from 91 to 90 at n = 99, α = 0.1; and from 39 to 38 at n = 39, α = 0.05. At
  n = 10, α = 0.05 the rank is 11: `quantile_` goes from 10 to `inf`, `predict_interval` returns
  (−inf, inf), and `calibrate` warns that a finite interval at this α needs at least 19 calibration
  samples. Coverage of a new point, by simulation with exchangeable residuals (20,000 samples): from
  0.952 to 0.906 at n = 20, α = 0.1 (theory 20/21 and 19/21), and from 0.908, below the 0.95 target,
  to 1 at n = 10, α = 0.05. `walk_forward_conformal` calibrates with this class and changes with it.
  `evaluate_interval_quality` gives an unbounded interval an infinite `interval_score`.
  `AdaptiveConformalPredictor` and `BellmanConformalPredictor` still start from the old cutoff.
- **`BootstrapUncertainty` draws 10,000 residuals for each prediction by default, not 100, and holds
  at most 20,000,000 draws at once.** Each bound is a percentile of the draws, and 100 draws made the
  interval noisy and too narrow. With 100 calibration residuals and 100 test points, i.i.d. N(0, 1),
  and a 95% target (2,000 replications), coverage goes from 92.45% to 94.14%, which is also what the
  residuals' own percentiles cover: the 1.69 points that 100 draws cost are recovered, and the 0.86
  points still missing come from the method. Time grows with the draws: at the default a call takes
  0.4 seconds for 1,000 predictions and 33 seconds for 100,000, against 0.01 and 0.4 seconds with 100
  draws. Memory does not: `predict_interval` holds at most 20,000,000 draws (160 MB), and measured
  80 MB for 1,000 predictions and 162 MB for 100,000 at the default. A call with
  `n_bootstrap × n_predictions` up to 20,000,000 is computed in one array, as before, and for the
  same `n_bootstrap` and `random_state` gives the intervals of 2.4.1 exactly: with `n_bootstrap=100`,
  the old default, that holds up to 200,000 predictions. A larger call (more than 2,000 predictions
  at the default) takes the predictions in consecutive blocks of `20,000,000 // n_bootstrap`, drawn
  in order from one generator. Its intervals are fixed by `random_state`, but they are not the
  intervals one array would give, because the random values reach the predictions in another order;
  on the design above the two cover alike (93.74% and 93.68% at 400 draws, 300 replications, paired
  standard error 0.07 points).
- **`WalkForwardCV` yields `n_splits` folds or raises `ValueError`**
  ([#62](https://github.com/brandon-behring/temporalcv/issues/62)). It yielded the folds that
  fitted, and since 2.4.0 warned. The message names the fold, the rows it would train on, and the
  number of samples needed: `n_samples >= w + horizon + extra_gap + n_splits * test_size`, where
  `w` is `window_size`, or 1 for an expanding window without one.
  - Fewer folds than `n_splits`: `WalkForwardCV(n_splits=10, window_type="sliding", window_size=50,
    test_size=10)` on 100 samples yielded 5 folds; it raises, and 150 samples give the 10.
  - An expanding first fold shorter than `window_size`: `WalkForwardCV(n_splits=5, window_size=80,
    test_size=10)` on 100 samples trained on 50, 60, 70, 80 and 90 rows; it raises, and 130 samples
    give 80, 90, 100, 110 and 120.
  - `get_n_splits(X)` returned the number of folds that fitted (5 in the first example). It raises
    in the same cases, and `get_n_splits(X, strict=False)` returns 0 for them.
  - Over the 13,230 configurations of the audit's grid (`splitters/e15_walkforward.py`), 828
    yielded fewer folds than `n_splits` and 293 an expanding fold below `window_size`; none does
    now, and 998 more configurations raise (7,840 → 8,838). Expanding folds without a `window_size`
    equal those of scikit-learn's `TimeSeriesSplit(n_splits, test_size=..., gap=...)`, which
    raises on the same configurations.
  - Two callers inside the package used the folds that fitted, and behave as follows now.
    `NestedWalkForwardCV` asks its inner `WalkForwardCV` for the folds an outer training fold
    holds and warns with the count ("Inner CV uses 4 of the 5 folds requested"); it used them
    without saying so. With an expanding `window_size` the inner folds no longer train on fewer
    rows than that: 107 samples with `window_size=100` gave five inner folds per outer fold, and
    give 2, 3 and 4. `gap_sensitivity_analysis` returns NaN for a gap that holds fewer than
    `n_splits` folds, where it scored the folds that fitted: with 60 samples and 5 folds, a gap
    of 56 held 3 folds and scored an MAE of 1.0096 on them.
- **`TimeSeriesCrossValidator` raises `ValueError` when its first fold would train on fewer than
  `min_train_size` rows** ([#62](https://github.com/brandon-behring/temporalcv/issues/62)), in both
  window modes. `TimeSeriesCrossValidator(n_splits=5, min_train_size=30)` on 120 samples trained on
  20, 40, 60, 80 and 100 rows, with a warning since 2.4.0; it raises. With `test_size=20` stated,
  the message asks for 130 samples; with the automatic test size, which grows with the sample
  count, it names that size and asks for a `test_size`. A `min_train_size` below 1 raises at
  construction.
- **Every metric refuses an input it cannot score**
  ([#98](https://github.com/brandon-behring/temporalcv/issues/98)). The functions of
  `temporalcv.metrics` and `temporalcv.persistence`, and `compute_comparison_metrics`, convert their
  arrays with one shared check and raise `ValueError`, naming the argument, when an array is not
  one-dimensional, is empty, or contains NaN. `temporalcv.metrics.core` did so already (#103); the
  other modules checked the length at most. `tests/test_metric_input_validation.py` applies five
  bad inputs (empty, NaN, two columns, a column against a flat array, unequal lengths) to 56 public
  calls, 256 cases in all. Before this change 115 of them returned a value or raised another error;
  6 still return, each a documented value (below). What some of them returned in 2.4.1:
  - A column against a flat array broadcast to an n × n matrix.
    `compute_hit_rate([[1], [-1]], [1, -1])` gave 0.5 for two correct calls,
    `compute_huber_loss([[0], [2]], [0, 2])` gave 0.75 for a forecast without error,
    `compute_pinball_loss([0, 2], [[0], [2]], tau=0.5)` gave 0.5, and
    `mc_skill_score([1, -1], [[1], [-1]], threshold=0.5)` gave 0.0 for a perfect forecast.
  - A NaN compared as false. `compute_hit_rate([nan, 1], [1, 1])` and
    `compute_direction_accuracy([nan, 1], [1, 1])` gave 0.5,
    `compute_directional_loss([nan, 1], [1, 1])` gave 0.0, `classify_moves([nan, 1], 0.5)` labelled
    the NaN `flat`, and `compute_max_drawdown(returns=[0.1, nan, -0.5])` gave 0.0 beside a loss of
    50%. The other functions returned NaN.
  - An empty input gave a value: `compute_direction_accuracy([], [])` 0.0,
    `compute_persistence_mae([])` NaN, and `compute_move_conditional_metrics`,
    `compute_direction_brier` and `compute_calibrated_direction_brier` results whose fields were
    NaN. `compute_pr_auc([], [])` gave 0.0 with a warning.
  - Functions that return one value per element still return an empty array for an empty input:
    `compute_local_volatility`, `RollingVolatility.estimate`, `EWMAVolatility.estimate`,
    `classify_moves` and `convert_predictions_to_direction_probs`. The last still returns NaN at
    the position of a NaN prediction (#105). All five refuse an input that is not
    one-dimensional, and the first four refuse NaN.
  - `compute_crps` refuses NaN and infinite values; a NaN gave a NaN score.
  - `run_comparison` raises `ValueError` naming the model whose predictions cannot be scored. A
    NaN prediction gave that model a NaN `mae` and `rmse`, and a `mape` and a direction accuracy
    computed from the other rows.
  - `compute_pr_auc` refuses labels other than 0 and 1; `[0, 2, 1]` gave 1.0.
  - `dm_test`, `gw_test`, `cw_test`, `pt_test`, `compare_horizons` and
    `forecast_encompassing_test` refuse arrays that are not one-dimensional. With two 50 × 2
    arrays `dm_test` returned a statistic and `pt_test` reported n = 100. Their other checks are
    unchanged.
- **A misspelled option raises `ValueError` in the metrics, the persistence metrics and the
  comparison runner** ([#94](https://github.com/brandon-behring/temporalcv/issues/94)), with the
  message of the forecast tests above. What an unknown value did in 2.4.1:
  - `compute_move_threshold(..., target_mode="levels")` and `compute_move_conditional_metrics`
    computed as for `"change"`: only the exact string `"level"` reached the refusal of level data.
  - `run_comparison(..., aggregation_mode="per_series_avg")` and `run_benchmark_suite` took the
    median over series, the last branch.
  - `compute_direction_brier(..., n_classes=4)` scored three classes and reported
    `n_classes=4`.
  - `compute_naive_error`, `compute_forecast_correlation`, `compute_local_volatility`,
    `compute_volatility_weighted_mae` and `StatsforecastAdapter` raised already; their messages
    have the common form now. `StatsforecastAdapter` checks the model name before it looks for
    statsforecast, so a misspelled name is reported as one when the package is absent.
  - `compute_volatility_stratified_metrics` passes `method` to `compute_local_volatility`, which
    accepts `"garch"`; its signature and documentation now list `"garch"` too.
- **`select_lag_aic` and `select_lag_bic` search from lag 0** (audit of 2026-12-08, 16 E14). They
  fitted AR(p) for p = 1, ..., `max_lag`, so a series with no autoregressive structure was given a
  lag of at least 1. Lag 0 is now a candidate: the intercept-only model, fitted on the same
  `n - max_lag` rows as the others. The scores of lags 1 and above are unchanged, and
  `all_lags_tested` and `criterion_values` gain the entry for 0. The reference is each criterion
  computed by least squares from its definition (`tests/known_answer/test_lag_zero_reference.py`).
  - `select_lag_bic(np.random.default_rng(0).standard_normal(300))` goes from lag 1 to lag 0 (BIC
    811.31 at lag 0 against 816.82 at lag 1), and so does `select_lag_aic`.
  - On Gaussian white noise, over the 2,000 series per sample size of `gates/e14_lag_zero.py`: BIC
    gives lag 0 to 95.4% of series at n = 100 and 97.7% at n = 300, and AIC to 69.8% and 71.9%;
    both gave it to none.
  - `suggest_cv_gap` is `max(horizon, lag)`, so it falls where the old lag exceeded the horizon.
    `suggest_cv_gap(np.random.default_rng(8).standard_normal(300), horizon=1, method="aic")` goes
    from 5 to 1, and from 5 to 3 at `horizon=3`; with seed 47 and the default `"bic"` it goes from
    2 to 1. On the white noise above, at horizon 1 the gap changes for 4.4% and 1.8% of series
    (n = 100 and 300) with `"bic"` and for 10.3% and 11.4% with `"aic"`; at horizon 3, for 0.05%
    with `"bic"` and for 2.7% and 4.1% with `"aic"`. The largest fall is 22 rows. The gap never
    rises.
  - On AR(1), AR(2) and AR(3) series from the same script the gap is unchanged for at least
    99.95% of series in every cell, and for all of them at n = 300. Lag 0 is selected for 1.3% of
    AR(1) series with coefficient 0.5 at n = 100 under BIC.
  - `max_lag=0` returns lag 0; it raised "no finite information criterion for any candidate". A
    negative `max_lag` raised that message too and now raises `max_lag must be >= 0`.
- **A misspelled option raises `ValueError` in lag selection, the FRED and M3/M4 loaders and the HAC
  estimators** ([#94](https://github.com/brandon-behring/temporalcv/issues/94)), with the message
  of the forecast tests above. What an unknown value did in 2.4.1:
  - `load_fred_rates(..., frequency="Q")` returned the daily observations, labelled `"Q"`, with
    horizon 1: any string other than `"W"` and `"M"` was read as `"D"`.
  - `optimal_bandwidth([1.0], method="plugin")` returned 0: a series of fewer than two observations
    returned before the name was read. It raises for every input now.
  - `load_m4(subset="other")` downloaded datasetsforecast's M4 group `Other` and then failed with
    `KeyError: 'other'`; another unknown name raised datasetsforecast's `Exception: Unknown group`.
  - The three loaders check the name before they look for `fredapi` or `datasetsforecast`, so a
    misspelled name is reported as one when the package is absent.
  - `auto_select_lag` and `suggest_cv_gap` (`method`), and the `kernel` and `method` of
    `optimal_bandwidth`, `long_run_covariance`, `newey_west_se` and `newey_west_covariance` raised
    already; their messages have the common form now. A `bandwidth` string outside `"auto"`,
    `"newey_west"`, `"andrews"` is reported under the name `bandwidth`, where the message named a
    "bandwidth method". No HAC number changes.

- **A model is never fitted in place: each fit gets a fresh copy** (audit of 2026-12-08, 16 X3;
  C03 CODE-06; C05 CVG-23). `gap_sensitivity_analysis`, `gate_signal_verification`,
  `gate_synthetic_ar1`, `walk_forward_evaluate` and `NestedWalkForwardCV` copy the model with
  `sklearn.base.clone`, or with `copy.deepcopy` when it has no `get_params`. They fitted the
  caller's own object, fold after fold, whenever `clone` refused it.
  - A model that predicts its number of fits, on a target of 0 (`claims_codex/x03_gap_order.py`):
    `gap_range=[0, 2]` scored MAE 2.0 and 5.0, and `[2, 0]` scored 2.0 and 5.0 again, for the other
    gaps. Both orders give 1.0 and 1.0.
  - The caller's object after `gate_signal_verification` with 10 shuffles on 160 rows: fitted 33
    times, on 2,640 rows in all. It is not fitted.
  - `walk_forward_evaluate` with that model and 3 folds predicted 1, 2 and 3; it predicts 1 in
    every fold.
  - A model that can be neither cloned nor deep-copied raises `TypeError` naming its class.
  - In `gap_sensitivity_analysis` only a gap too large for the data gives `NaN`. A `ValueError`
    raised by the model was reported as `NaN` for that gap; it is raised.
- **`classify_direction_regime` raises `ValueError` for a NaN** (16 X7). `[nan, 0.1, -0.1, 0.0]`
  with a threshold of 0.05 gave `DOWN, UP, DOWN, FLAT`: a missing value is neither within the
  threshold nor positive. A NaN threshold raises too.
- **The stationarity tests take one series** (#98; C03 CODE-05). `adf_test`, `kpss_test`, `pp_test`,
  `check_stationarity` and `difference_until_stationary` raise `ValueError` for an array that is
  not one-dimensional. A 60 × 2 array was flattened into one series of 120 values.
- **A misspelled option raises `ValueError` in the gates, the regimes, the changepoints, the
  diagnostics and the stationarity tests**
  ([#94](https://github.com/brandon-behring/temporalcv/issues/94)): 19 parameters in six modules.
  With these, every `Literal` parameter of the public API is checked.
  - `classify_volatility_regime(basis="level")` was computed as `"levels"`. It raises.
  - `run_gates_stratified(regimes="volatility")` returned the overall report with no regime at
    all. It raises: `regimes must be 'auto' or an array with one label per row (or None)`.
  - `gap_sensitivity_analysis(metric="MAE")` returned the MSE, and
    `compute_dm_influence(loss="abs")` used the absolute loss. Both raise.
  - `detect_changepoints(method="variance", penalty="BIC")` used a penalty of 3.0. It raises.
  - `block_size` and `bootstrap_block_length` take `"auto"` or an integer.
    `gate_signal_verification(block_size=2.7)` used 2; it raises, as do `None` and `True`.
  - Options that already raised keep doing so, with the common message that names the accepted
    values: the `method` and `permutation` of `gate_signal_verification`, the `regression` of the
    stationarity tests, the `method` of `detect_changepoints` and of
    `classify_regimes_from_changepoints`, the `cost_model` of `detect_changepoints_pelt`.

### Fixed

- **Self-normalized `dm_test` and `cw_test`**
  ([#78](https://github.com/brandon-behring/temporalcv/issues/78)). The statistic is now
  `sqrt(n) * mean(d) / sqrt(V)`; it lacked the factor √n. The two-sided critical values at 10%, 5%
  and 1% are 5.321, 6.738 and 9.988, from Lobato (2001, Table 1), in place of 1.82, 2.22 and 3.24;
  the one-sided values are 3.876, 5.331 and 8.572, in place of 1.60, 1.95 and 2.70.
  - Under the null the test rejected 0 of 4,000 samples at n = 100 and at n = 400. It now rejects
    5.2% and 5.0%.
  - With error standard deviations of 1.3 against 1, power was 0.5% at n = 100 and 0.1% at n = 400.
    It is now 51% and 94% (the HAC test: 72% and 100%).
  - With AR(1) errors (coefficient 0.5, n = 200) it rejects 4.6% under the null; the HAC test at
    `h=1` rejects 12.1%.
  - A one-sided p-value is 0.5 at a statistic of zero, and one minus the tail for a statistic of the
    opposite sign. Both were 1.0.
  - `cw_test` no longer applies the Harvey factor to the self-normalized statistic at `h > 1`.
  - The p-value is interpolated between tabulated points of one tail for both alternatives, so a
    one-sided p-value is half the two-sided one (to within 0.7%). It is exact at the critical
    values above and an upper bound elsewhere. The table now ends at a two-sided level of 0.001
    (points 11.42, 13.25 and 14.62 at 0.5%, 0.2% and 0.1%, from a simulation of 4,000,000 paths).
    It ended at 0.01, so `pvalue < 0.01` and `significant_at_01` were False whatever the
    statistic.
- **`pt_test` with two classes** ([#79](https://github.com/brandon-behring/temporalcv/issues/79)).
  The statistic is `(P̂ − P*) / sqrt(V(P̂) − V(P*))`, as in Pesaran and Timmermann (1992). The code
  added `V(P*)`, and divided its third term by n where the paper has n².
  - One sample of n = 120: z = 1.634 (p = 0.051) becomes z = 2.373 (p = 0.009).
    `statsmodels.stats.diagnostic.pesaran_timmermann`, which drops the n⁻² term, gives 2.363.
  - Size at n = 100: 1.1% becomes 5.1% with balanced signs, and 0.2% becomes 6.4% when 79% of
    signs are positive.
  - Power against a forecast with slope 0.25: 22% becomes 47%.
- **`gw_test`** ([#80](https://github.com/brandon-behring/temporalcv/issues/80)). The loss
  differential is no longer demeaned before it is multiplied by the instruments. Demeaning removed
  the moment E[d] = 0 from the test.
  - Size at n = 100, 250 and 500: 0.9%, 1.1% and 1.4% become 4.1%, 4.7% and 4.5%.
  - A difference in average loss alone (standard deviations 0.85 against 1) was rejected in 1.2% to
    1.3% of samples. It is now rejected in 24%, 61% and 92%.
  - The test remains valid for one-step forecasts only. At `h > 1` it over-rejects; that is fixed
    in 2.6.0.
- **`forecast_encompassing_test`** ([#82](https://github.com/brandon-behring/temporalcv/issues/82)).
  The statistic is now MHLN of Harvey, Leybourne and Newbold (1998) at every horizon, compared with
  t(n − 1). It tests E[e_A (ŷ_B − ŷ_A)] = 0, the regression of A's errors on the forecast
  differential without a constant, and `lambda_coef` is that regression's coefficient,
  Σ e_A (ŷ_B − ŷ_A) / Σ (ŷ_B − ŷ_A)².
  - At `h > 1` the old sandwich variance was a fourth-moment quantity, so the result depended on the
    units of the data. One sample (n = 200, h = 4): t = −7975.25, −6.24 and −0.0007 when y was
    multiplied by 0.01, 1 and 100. It is now −0.871116 at every scale.
  - At `h > 1`, two-sided rejection under the null over 12 designs (h = 2 and 4, n = 50 to 200,
    Gaussian and t₅ errors): 59% to 80% becomes 4.4% to 7.4% (`multistep/e4_enc_size.py`).
  - At `h = 1` the statistic was the t-statistic of an OLS regression with a constant, compared with
    t(n − 2); its standard error assumed errors of constant conditional variance. It is now the
    one-sample t-statistic of e_A (e_A − e_B). One sample (seed 21, n = 120): t = 9.5268 becomes
    6.1145, and `lambda_coef` 0.5163 becomes 0.5259. With Gaussian errors both reject a true null in
    about 5% of samples. With a volatility common to both forecasts' errors the old test rejected
    32%, 36% and 40% at n = 50, 100 and 200; the new one rejects 2.6%, 2.6% and 3.8%.
  - The null has no constant, because the combination (1 − λ)ŷ_A + λŷ_B has none. A biased A is
    therefore not encompassing when B offsets part of the bias: with e_A and ŷ_B − ŷ_A independent
    and each of mean 0.5 (n = 200, h = 2), the test rejects in 64% of samples. Remove a known bias
    first if that is not the question.
  - A product e_A (e_A − e_B) that is constant and not zero gives an infinite statistic and p = 0,
    with a warning. Identical forecasts give p = 1 with a warning at every horizon.
  - `forecast_encompassing_bidirectional` inherits the changes, so its recommendation no longer
    depends on units.
- **`TimeSeriesCrossValidator(expanding=False)` slides**
  ([#62](https://github.com/brandon-behring/temporalcv/issues/62)). Its training start never moved,
  and the window grew by `test_size` per fold: of the 1,858 valid configurations of the audit's
  grid, the start moved in none (`resolve/r6b_sliding_grid.py`). Every fold now trains on the same
  number of rows, and the start moves by `test_size`.
  - With `n = 300`, `n_splits=5`, `test_size=20`, `min_train_size=10`, the training rows
    (first, last, count) were (190, 199, 10), (190, 219, 30), (190, 239, 50), (190, 259, 70),
    (190, 279, 90). They are (190, 199, 10), (210, 219, 10), (230, 239, 10), (250, 259, 10),
    (270, 279, 10).
  - The length is `min_train_size`. Without one it is `n // (n_splits + 1)`, or the rows before
    the first test window's gap if those are fewer. With 120 samples and `n_splits=5` the folds
    started at row 0 and held 20, 40, 60, 80 and 100 rows; each now holds 20 rows, starting at 0,
    20, 40, 60 and 80.
  - The first fold, every test window and the last training row of each fold are unchanged, and
    so is `expanding=True`. The constructor no longer warns.
  - On the same grid 1,616 configurations now yield folds, all with a fixed length and a moving
    start; the other 242 raise, because their first fold is shorter than a stated `min_train_size`
    (under "Changed" above).
  - Code that selects the sliding window through another package (the `"sliding"` strategy of
    double_ml_time_series maps to this class) gets different training sets for every fold after
    the first.
- **`PurgedKFold` and `CombinatorialPurgedCV`: the embargo follows the purge band and has an exact
  size** ([#62](https://github.com/brandon-behring/temporalcv/issues/62)).
  - Placement. The embargo began at the row after the test block, inside the purge band, so the
    rows excluded after a block numbered max(`purge_gap`, embargo). They number `purge_gap` +
    embargo: López de Prado applies the embargo to the test labels before purging ("The 10 Reasons
    Most Machine Learning Funds Fail", Solution #8). With `PurgedKFold(n_splits=5, purge_gap=5,
    embargo_pct=0.01)` on 200 samples, the fold that tests rows 40–79 resumed training at row 85
    and now resumes at row 87; `split_detailed` reported `n_purged=8, n_embargoed=2` and reports
    `n_purged=10, n_embargoed=2`.
  - Size. `math.ceil(embargo_pct * n)` in floating point is one row too many where the product
    overshoots an integer: `0.07 * 100` is 7.000000000000001, and 8 rows were embargoed. The
    ceiling is now taken exactly, reading `embargo_pct` as the decimal it was written as: 7 rows.
    This affected 141 of the 99,000 pairs with `embargo_pct` from 0.01 to 0.99 and `n` from 1 to
    1,000.
  - The two bands together can leave no training row where their overlap left some. Such a fold
    raises `ValueError`, as an emptied fold already did: `PurgedKFold(n_splits=2, purge_gap=3,
    embargo_pct=0.2)` on 10 samples trained its first fold on rows 8 and 9, and now raises.
  - Configurations with `purge_gap = 0` or `embargo_pct = 0` are unchanged apart from the size.
    Of the 20 golden digests in `tests/test_purged_base_class_parity.py`, 4 moved (old and new
    values are in that file). `PurgedWalkForward` is unchanged: no training row follows its test
    window.
- **`PurgedWalkForward` sizes its test windows with `purge_gap` in view**
  ([#62](https://github.com/brandon-behring/temporalcv/issues/62)). With `test_size=None` it
  reserved the training window and `extra_gap` but not `purge_gap`, and then raised for a
  configuration that a smaller window fits: `PurgedWalkForward(n_splits=5, train_size=50,
  purge_gap=5)` on 100 samples chose 10 rows and raised "fixed train_size=50 does not fit". It now
  chooses 9 rows and yields 5 folds. Where the earlier size fits, it is still the size: of the
  7,560 automatic configurations compared, the 2,169 that yielded folds in 2.4.1 yield the same
  folds, and 1,650 more yield folds. In the audit's grid (`splitters/e15_purged_walkforward.py`)
  467 configurations raised although an explicit `test_size` fits; none does now.
- `BlockedTimeSeriesCV`'s docstring says that the newest `n_samples % block_size` rows are in no
  fold. The folds are unchanged.
- **Small p-values are no longer rounded to zero.** `dm_test`, `cw_test`, `pt_test`, `gw_test` and
  `forecast_encompassing_test` take upper tails from the survival function, not from `1 − cdf`.
  Against R's `forecast::dm.test` on identical data, two p-values that were returned as 0 are now
  2.916612e-38 and 1.651466e-18, and all 36 one-step comparisons agree to a relative 7e-14
  (`tooling/e13_dm_vs_r.py`; 33 of 36 agreed to 1e-10 before).
- **`convert_predictions_to_direction_probs`** (#105, contributed by devoleve). The event is a
  strict exceedance of the threshold, and a spread below 1e-10 is no longer raised to 1e-10. With a
  threshold of zero: a forecast of exactly 0 with zero spread gives 0, not 0.5; a mean and spread of
  1e-12 give 0.841345, not 0.503989, so the probability no longer depends on the units; and a mean
  nine standard deviations below the threshold gives 1.12859e-19, not 0.
- `compute_crps` now returns mean empirical CRPS. For a standard normal forecast at zero,
  the score changes from about 0.684 to 0.2337. The previous energy distance could favor
  forecasts with too little spread. Recompute stored scores before comparing models across
  versions ([#84](https://github.com/brandon-behring/temporalcv/issues/84)).
- **Fitting a second `TimeSeriesBagger` with the same `FeatureBagging` object no longer changes the
  first.** `predict` read the feature subsets from the strategy object, and each fit replaced them. With
  one `FeatureBagging(0.5)` shared by two baggers (`random_state` 1 and 2, three estimators, four
  features), the first bagger's predictions moved by up to 15.19 after the second fit; they now do
  not move. A bagger keeps its own copy of the strategy from its fit, as the new attribute
  `strategy_`, and predicts with the copy. A strategy that cannot be deep-copied makes `fit` raise
  `TypeError`.
- **`TimeSeriesBagger` uses the per-estimator seeds it draws.** It spawned one child seed for each
  estimator and passed none of them on, so with a stochastic base model whose own `random_state` was
  `None`, two fits with the same bagger `random_state` gave different predictions: by up to 0.042 in
  one pair of fits of a random forest on 200 observations. Each cloned base model now has every
  `random_state` parameter that is `None` set from its child seed (scikit-learn parameter protocol,
  nested parameters included), and the two fits agree exactly. A `random_state` set on the base
  model is kept, and results with a deterministic base model are unchanged.
- **The comparison runner ranks direction accuracy higher-is-better.** `ComparisonResult.best_model`,
  `get_ranking`, the model the Diebold-Mariano tests are compared against, and
  `compare_to_baseline` took the smallest value of any metric as the best. With
  `primary_metric="direction_accuracy"` (`claims_codex/x02_rank_direction.py`):
  - Predictions with accuracy 1.0 and 0.0: `best_model` goes from the model with 0.0 to the one
    with 1.0.
  - A random walk with 60 held-out points, accuracies 57/59 and 0/59: `best_model` goes from `bad`
    to `good`, `get_ranking()` from `[bad, good]` to `[good, bad]` (the best model is first for
    every metric), and the DM tests are anchored on `good`.
  - `compare_to_baseline` for 57/59 against a baseline of 39/59: `improvement_pct` goes from −46.15
    to +46.15 and `model_is_better` from `False` to `True`. Against the baseline of 0/59 the pair
    was `inf` and `False`; it is `inf` and `True`.
  - `improvement_pct` is now positive exactly when `model_is_better` is true. For an error metric
    that changes one case: a baseline error of 0 with a model error above 0 gives `-inf`, not
    `inf`.
  - `mae`, `rmse`, `mape` and any metric the runner does not know are ranked lower-is-better, as
    before.
- **`compute_pr_auc` does not depend on the order of tied probabilities.** The curve had one point
  per row in the order the sort returned, so equal probabilities gave different areas in different
  row orders. Rows with equal probabilities now enter together: a run of ties with k positives adds
  k points, with the run's false positives spread evenly over them
  (`claims_codex/x06_pr_auc_ties.py`).
  - Four probabilities of 0.5: labels `[1, 1, 0, 0]` gave 0.875 and `[0, 0, 1, 1]` gave 0.2917;
    both give 0.5, which is scikit-learn's `average_precision_score`. `precision_at_50_recall`
    was 1 and 1/3; it is 0.5.
  - 40 rows with 9 distinct probabilities, permuted jointly 500 times: 289 values from 0.4741 to
    0.6080 become one value, 0.5244.
  - Probabilities without ties, and ties within one class, give the values of 2.4.1. The area is
    still the trapezoidal integral from (recall 0, precision = baseline), so it still differs from
    average precision in general: 0.5244 against 0.5979 on the 40 rows.
- **`compute_hit_rate` counts a zero prediction as a hit only when the actual change is zero.** It
  counted a pair as a hit when either side was zero, which the docstring called conservative
  (`claims_gemini/g03_g04_financial.py`). On 1,000 standard normal changes: a forecaster that always
  predicts 0 goes from 1.000 to 0.000, and a coin flip with 30% of its calls set to 0 from 0.632
  to 0.325; a coin flip without zeros stays at 0.468. A prediction with a sign for a period that
  did not move is a miss too; it was a hit. The value is now `mean(sign(predicted) == sign(actual))`,
  the formula the docstring gave.
- **`compute_max_drawdown(returns=...)` counts a loss in the first period.** The wealth path started
  at `1 + r₁`, so the first period was the first peak. It starts at 1. Returns `[-0.2, 0, 0]` go
  from 0.0 to 0.2, `[-0.5, 0.1]` from 0.0 to 0.5, and `[-0.1, -0.1]` from 0.1 to 0.19; a series
  whose worst decline starts later is unchanged, and so is `cumulative_returns=`.
  `compute_calmar_ratio` divides by this drawdown: for `[-0.2, 0, 0]` with `annualization=3` it
  goes from `-inf` to −1.
- **`load_fred_rates` returns several series as `(n_series, n_obs)`, stacked by date** (audit of
  2026-12-08, 16 X13). It stacked them as columns, `(n_obs, n_series)`, while `TimeSeriesDataset`
  reads the last axis as time, and it discarded the dates before stacking. Tested with `fredapi`
  replaced at `Fred.get_series` (`tests/test_loaders_offline.py`), and by hand against fredapi 0.5.2
  with its HTTP call replaced; FRED itself was not queried.
  - Two daily series of 20 days (`claims_codex/x13_fred_mock.py`) raised `train_end_idx (16) leaves
    only -14 test observations`. They load: `values.shape` is (2, 20), and the split gives (2, 16)
    and (2, 4).
  - 60 series of 40 monthly values (`claims_gemini/g11_fred_mock.py`) loaded as (40, 60) and were
    split along the series, into (40, 32) and (40, 28), with `n_obs` 60 and `total_observations`
    40. They load as (60, 40), split into (60, 32) and (60, 8), with `n_obs` 40 and
    `total_observations` 2,400.
  - Series whose dates differ raise `ValueError` naming the two series, their date ranges and the
    number of dates that differ. Two series of equal length, the second starting two days later,
    were paired row by row: the first on 1 January with the second on 3 January.
  - A date on which any series has no value is dropped from all of them, as before, and
    `timestamps` holds the dates that remain; it was `None`, for one series too.
  - `frequency="M"` loads on every supported pandas. On pandas older than 2.2 it raised `Invalid
    frequency: ME` (measured on 2.0.3). The weekly and monthly values are unchanged where they
    loaded.
- **`load_m3` passes datasetsforecast the group name it expects** (audit of 2026-12-08, 16 G12).
  It passed `subset` in lower case, and datasetsforecast 1.1.0 looks the name up case-sensitively
  among `Yearly`, `Quarterly`, `Monthly`, `Other`: all four subsets raised `Exception: Unknown group
  monthly` (`claims_gemini/g12_monash_case.py`). All four load. Tested with `datasetsforecast`
  replaced at `M3.load`, and by hand against datasetsforecast 1.1.0 reading fabricated `.tsf` files
  from its cache directory; the M3 data themselves were not downloaded.

- **`run_gates_stratified` does not HALT the best possible forecast**
  ([#85](https://github.com/brandon-behring/temporalcv/issues/85); C05 CVG-02). Three corrections:
  the persistence error of a regime is `|actuals[t] - actuals[t - 1]|` over its rows (it was the
  mean absolute difference between consecutive rows *of the regime*, which can be many periods
  apart); with `regimes="auto"` a row's regime comes from the changes before it (the window
  included the row's own change, so each regime was selected on the persistence error it was then
  compared with); and `gate_theoretical_bounds` is no longer run per regime (it fitted an AR(1) to
  the scattered rows of a regime).
  - The conditional mean of an AR(1) with coefficient 0.5, 600 rows, 50 seeds
    (`phase2_verify/blockers2.py`): HALT in 32 of 50 → 0 of 50.
  - The audit's grid of 300 series per cell (`refuter/c9_strat.py`), share of HALT: coefficient
    0.5, 75.7% → 18.0% at 200 rows and 57.7% → 4.0% at 500; coefficients 0.7 to 0.99, 88.0–100%
    → 0.0% at both sizes.
  - Unchanged: at coefficients 0.0 and 0.3 the report is HALT in 84–100% of series. There the
    conditional mean improves on persistence by 29% and 19% of the MAE, at or above the 20%
    threshold of `gate_suspicious_improvement`, and that gate halts it without any stratification
    (99–100% and 34–43% of series).
  - A forecast with half its weight on the outcome is HALT in 50 of 50 series, before and after.
- **`check_against_ar1_bounds` passes a model at the theoretical minimum** (16 G9). WARN meant an
  MSE below 1.2 times the minimum, a band that contains the minimum itself. It means below the
  minimum by a margin: `1 / warn_tolerance` of it, 80% by default, down to the HALT line at 66.7%.
  - `check_against_ar1_bounds(model_mse=1.0, phi=0.9, sigma_sq=1.0)`: WARN → PASS.
  - The exact conditional mean, 200 forecasts, 2,000 runs (`claims_gemini/g08_g09_gates_nonfinite.py`):
    WARN in 97.0% → 1.7% with the true parameters, 94.3% → 3.1% with estimated ones.
  - `warn_tolerance` is new; `warn_tolerance=1/1.2` gives the band of 2.4.1.
- **`compute_dm_influence` puts every row in a block** (16 X4). There were `n // h` blocks, so the
  last `n mod h` rows were in none, and an outlier among them moved every block's influence by the
  same amount. The last block now holds the remaining rows.
  - A spike in row 49 of 50 with `h=4` (`claims_codex/x04_block_influence.py`): all 12 blocks
    flagged → the block of rows 48 and 49, alone. A spike in row 10 flags its block, as before.
  - Ten errors of 0 and one of 100, `h=3`: blocks `(0, 3), (3, 6), (6, 9)` → those and `(9, 11)`,
    with influence 3015.1 against −1130.7 for the others.
- **`create_regime_indicators` flags no row when there is no changepoint** (16 X7). The rows after
  the start of the series were treated as rows after a change.
  - `create_regime_indicators(np.arange(10.0), [], recent_window=2)["is_regime_change"]`: rows 1
    and 2 → no row. With a changepoint, the rows before it are no longer flagged either.
- **`classify_regimes_from_changepoints` gives a series and its mirror image the same classes**
  (G02 G2). With fewer than three segments the thresholds were 0.5 and 1.5 times the mean of the
  segment values, which are in the wrong order when that mean is negative. They are the mean
  minus and plus half its absolute value (`claims_gemini/g01_g02_changepoint.py`).
  - One segment at −10: `LOW` → `MEDIUM`, as at +10. Segments at −8 and −12: `LOW, LOW` →
    `MEDIUM, MEDIUM`, as at +8 and +12. A falling trend: `LOW` → `MEDIUM`, as a rising one.
- **`detect_changepoints_pelt`: `"bic"` and `"aic"` are in the units of the series, and the search
  is exact** (G02 G1; R1 row 36). The keyword penalties were `log(n)` and `2` on a cost in the
  squared units of the series, and `ruptures`' default `jump=5` allowed a changepoint only at a
  multiple of 5.
  - For `cost_model="l2"` the penalty is `2 · log(n) · σ̂²`, and for `"l1"` `2 · log(n) · σ̂`:
    `log(n)` (or 2 for `"aic"`) for each of the two parameters a changepoint adds, its position
    and the level of the segment it opens. `σ̂` is estimated from the first differences of the
    series. For `"rbf"`, whose cost never depended on the units, the penalty is unchanged.
  - White noise of standard deviation 100, 200 rows, mean number of changepoints over 200 series:
    38.30 → 0.12. At a standard deviation of 0.01: 0.00 → 0.12. A shift of three standard
    deviations at a scale of 0.01: 0.00 changepoints → 1.08; at a scale of 100: 38.27 → 1.08.
  - At a standard deviation of 1 the count on white noise goes from 0.59 to 0.12, and on the shift
    from 1.66 to 1.08.
  - `jump` is a new parameter, default 1. Six seeded series with shifts away from multiples of 5
    give the changepoints of a search over every segmentation.
  - `"aic"` does not grow with `n`: with `"l2"` it finds 6.1 changepoints per 200 rows of white
    noise. The docstring says so.
  - A constant series has no changepoint, whatever the penalty.
- **The PELT tests run in CI.** The test job did not install `ruptures`, so every PELT test was
  skipped. It installs the `changepoint` extra.

### Documentation

No function computes anything differently because of these entries. They are part of
[#88](https://github.com/brandon-behring/temporalcv/issues/88); running every code block is planned
for 2.6.0. "The audit" is the [cross-audit synthesis of 2026-12-08](https://github.com/brandon-behring/temporalcv/blob/main/docs/audits/2026-12-08/16_cross_audit_synthesis.md).

- **The documentation's code is checked against the package's signatures in CI.**
  `scripts/check_doc_signatures.py` reads every Python code block of the README and of the pages
  Sphinx builds, and the docstring examples the doctests skip, and fails on an import that does not
  exist, a call the signature does not accept, an attribute a result does not have, and a signature
  stub or dataclass listing that differs from the code. It runs none of the code. On `main` before
  this change it reported 57 findings in 48 blocks, among them all 18 blocks that the audit's own
  scan (E12) still flagged; it now reports none, over 459 blocks, 507 calls, 326 imports and 87
  signature stubs. A block that shows a wrong call on purpose carries
  `<!-- signature-scan: skip (reason) -->` on the line before it; one block does.
- **The pages call the package as it is.** The corrected calls include
  `compare_to_baseline(dataset, adapter)` (shown with `predictions=`, `actuals=`, `baseline_preds=`),
  `compute_direction_accuracy(predictions, actuals, move_threshold=...)` (shown with a third
  positional `previous_values`), `load_m5(path=...)` (shown as `data_dir=`), `PurgedKFold.split(X)`
  (shown with `times=`, an argument it does not have), the default `alpha=0.05` of
  `TimeSeriesBagger.predict_interval` (shown as 0.10), and the statsforecast model names of
  `docs/api/compare.md`, which raised `ValueError` as shown.
  `docs/guide/algorithm_decision_tree.md` and `docs/tutorials/multi_horizon.md` are rewritten against
  the current API. `docs/troubleshooting.md` said that `load_fred_rates()` "falls back gracefully"
  without a key: it raises, `ImportError` without `fredapi` and `DatasetNotFoundError` without a key.
  `docs/tutorials/high_persistence.md` computed predicted changes as `np.diff` of the predictions;
  a predicted change is the prediction minus the last known value.
- **MC-SS is not a proper score** (audit E8). `compute_move_conditional_metrics`,
  `MoveConditionalResult`, `mc_skill_score`, the README and the pages say so, and say to report it
  beside MAE or MASE and not to select a model on it. It scores only the rows where the actual moved,
  so a forecast scaled up beyond its best fit scores higher while its MAE gets worse: with changes
  `0.5 * signal + noise`, doubling the best forecast raises MC-SS from 0.191 to 0.319 and the MAE
  from 0.809 to 0.900 (`docs/api/persistence.md`, "MC-SS Is Not a Proper Score", which prints the
  run). The README's call already passed a threshold from the training data.
- **`gate_signal_verification` no longer says that iid shuffling "may produce false positives on
  persistent series"** (audit E6). Both shuffles are conservative there: under persistence the mean
  p-value was 0.70 to 0.92 and the HALT rate fell to 1.5%.
- **`gate_theoretical_bounds` no longer calls its bound the minimum "achievable by any predictor"**
  (audit E7). It is the expected absolute error of the best forecast of a Gaussian AR(1) fitted to
  the training data, without a sampling margin. The docstring states the assumption and the audit's
  HALT rates for a forecast that cannot be improved: 13–15% at n = 200 on Gaussian AR(1) data, and
  47–94% with Laplace or t(3) innovations.
- **`simulate_arma` and `simulate_ar` state the size of the zero-start effect** (audit X8). The
  default burn-in of 100 does not depend on the coefficients. For an AR(1) the first returned point
  has `1 - phi**(2 * (burn_in + 1))` of the stationary variance: 100% at 0.9, 86.87% at 0.99, 18.30%
  at 0.999 and 2.00% at 0.9999 (100.00 against 5,000.25; 99.5 in a simulation of 200,000 paths).
  The docstring and `docs/api/simulators.md` give the burn-in that reaches a chosen share.
- **The Murphy components of `BrierScoreResult` are labelled approximate** (audit X9).
  `reliability` and `resolution` come from ten probability bins and the score does not, so
  `reliability - resolution + uncertainty` equals `brier_score` only when all forecasts in a bin are
  equal: 0.4525 against 0.4141 for probabilities `[0.01, 0.09]` and outcomes `[0, 1]`, now a doctest.
- **The docstring examples that need statsforecast are skipped where it is absent** (audit G13).
  `pytest --doctest-modules src/temporalcv` failed on five examples without the `compare` extra
  (199 passed, 5 failed); it now reports 199 passed and those five skipped with the reason. With
  statsforecast all 204 run, and CI's doctest step fails if statsforecast cannot be imported.
- **Notebook 09 names Holm's step-down procedure** where it printed "Bonferroni-corrected alpha".
  `bonferroni_alpha` is the threshold the smallest p-value meets.
- **`SPECIFICATION.md` states its amendment process.** It referred to `AI_CONTEXT.md`, a file the
  repository no longer has.
- **`examples/05_conformal_prediction.py` uses the default 10,000 bootstrap draws.** It passed
  `n_bootstrap=100`, too few for a 90% interval's quantiles.
- **The Known issues page and the README's section list what is open after this release.** The 29
  entries fixed here are gone from the page. Four entries are new:
  - `gate_suspicious_improvement` HALTs the best possible forecast of a series with little
    persistence, and `run_gates_stratified` applies it within each regime
    ([#113](https://github.com/brandon-behring/temporalcv/issues/113));
  - `compare_horizons` tests one pair of error series at every horizon
    ([#118](https://github.com/brandon-behring/temporalcv/issues/118));
  - `BootstrapUncertainty` covers 94.14% for a 95% target with 100 calibration residuals;
  - `compute_pr_auc` is a trapezoidal area, not average precision.

  The rows of `AdaptiveConformalPredictor` and `BellmanConformalPredictor` say that both still start
  from the cutoff that `SplitConformalPredictor` used before this release.

  Nine more rows come from a check of every audit finding against the releases
  ([#119](https://github.com/brandon-behring/temporalcv/issues/119)). Each was open and missing from
  the page, is in 2.4.1 and earlier as well, and was measured again on this release:
  - HAC tests with the automatic bandwidth over-reject on persistent series (15.0% at a nominal 5%
    for an AR(1) with coefficient 0.6 and 100 rows;
    [#56](https://github.com/brandon-behring/temporalcv/issues/56));
  - `moving_block_bootstrap` with its default block length covers 57.0% for a 95% target at
    coefficient 0.9;
  - `gate_residual_diagnostics` HALTs zero-mean autocorrelated residuals (68.5% of runs at
    coefficient 0.9);
  - `gate_temporal_boundary` returns PASS for a negative `horizon` or `extra_gap`;
  - `CrossFitCV` with a large `test_size` yields test rows beyond the data;
  - `WalkForwardCV()` gives NaN for R² under `cross_val_score`, having one test row in each fold;
  - `create_regime_indicators` on changepoints detected on the whole series uses later rows;
  - `check_temporal_splitter` passes a shuffled `KFold` under `python -O`;
  - `run_benchmark_suite` finds a checkpoint by the dataset's name alone.

  The rows of `gw_test` at h > 1 and of the 3-class `pt_test` no longer link #80 and #79, which this
  release closed for another defect of each function. The rows of `spa_test` and of the M4 table name
  two more defects each.
- **The lag-selection tutorial had the lag rule the wrong way round.** It gave
  `feature_lags <= horizon` and called lags older than the horizon risky. A forecast of `y[t]` made
  `h` steps ahead can use `y[t - h]` and older values; a lag shorter than `h` is not known at the
  forecast origin, and using it leaks. The rule is `feature_lag >= horizon`.
- **`docs/api/statistical_tests.md` and `examples/09_multi_horizon.py` say what `compare_horizons`
  does** (#118). The page recommended it for "consistent comparison" across horizons and said that it
  "accounts for sample size differences"; it runs the DM test on the one pair of series it is given.
- **`docs/troubleshooting.md` names what exists.** The heading "compute_mase returns inf" described a
  value the function never returns: it raises `ValueError: naive_mae must be positive`. The heading
  "compute_mc_ss gives negative values" named a function the package does not have; the skill score
  is `compute_move_conditional_metrics(...).skill_score`.
- **`docs/api/cv_financial.md` states that `PurgedKFold(shuffle=True)` is deprecated.**
- **Notebook 04 no longer prints "The naive test is anti-conservative (p-value too small)" under two
  p-values of one sample**, where the naive p-value can be the larger one (0.0488 against 0.0185 in
  the notebook's own run). The claim is about rejection rates over repeated samples, which the
  notebook's simulation shows.

---

## [2.4.1] - 2026-12-21

No statistic changes. This release says which functions still return wrong numbers and what to do
until they are fixed, and it corrects documentation that misstated what the code does. Lag selection
now refuses a constant series instead of returning an arbitrary lag.

### Added

- **A Known issues page** (`docs/known_issues.md`, and a section of the README) names every public
  function that returns a wrong number in this release: what is wrong, what to do until it is fixed,
  and the release that fixes it: 29 entries for 2.5.0 and 11 for 2.6.0. Each workaround was run
  against the code. The list comes from the audit of 2026-12-08.
- **A Provenance page** says what the `myga-forecasting` citations refer to: the maintainer's earlier
  forecasting projects, which are not public, and which claims rest on them alone.
- **A CI job at the dependency floors** installs the lowest version that each requirement allows, on
  Python 3.10, and runs the test suite.

### Changed

- **Lag selection refuses a series that is constant to numerical precision** (#52).
  `select_lag_aic`, `select_lag_bic` and `select_lag_pacf`, and through them `auto_select_lag` and
  `suggest_cv_gap`, raise `ValueError` when the series' standard deviation is at most √ε ≈ 1.5e-8
  times its largest absolute value. 2.4.0 raised only when no lag had a finite score, which caught
  the all-zero series. Constant series of 1, 5 and 1e6 still returned lags 6, 3 and 4 under BIC, and
  5 plus noise of size 1e-12 returned lag 3. A varying series at any scale is unaffected.
- **Dependency floors** are raised to what the code needs: `numpy>=1.22` (at 1.21, 32 of 78 conformal
  tests fail) and `statsmodels>=0.14` (0.13 does not import with pandas 2). The test dependencies move
  to a `test` extra, which `dev` includes, with `hypothesis>=6.16`, the first release with `DrawFn`.
- The source distribution ships `CHANGELOG.md`, and takes `README.md` and `LICENSE` from the
  repository root only. Its tests pass when unpacked; the four that compare version strings with files
  the sdist does not ship skip.
- Development: mypy is no longer pinned to Python 3.10 (CI passes each matrix version), and the dev
  requirement allows mypy `<3.0` (#6). The GARCH weighting passes `vol="garch"`, the spelling arch
  documents; the fitted volatilities are identical.

### Fixed

- **`NestedCVResult.to_dict()` returns Python types.** It returned numpy integers inside
  `inner_cv_results`, so `json.dumps` raised on the result of `NestedWalkForwardCV.fit`.
- **The PDF documentation builds** (#73). Sphinx used pdfLaTeX, which cannot set the Greek letters,
  mathematical symbols, box drawing and emoji the pages use: 803 errors per pass. It now uses XeLaTeX
  with GNU FreeFont and Noto Emoji, and the build has no errors and no missing characters.
- **The documentation's EPUB build passes.** `docs/conf.py` set `release` and left `version` empty,
  and Sphinx's EPUB3 builder warns about an empty `version`. Read the Docs builds EPUB with warnings
  as errors, and its build of 2026-09-08 failed on that warning alone. `version` is now derived from
  `release`, and CI builds the EPUB as well as the HTML. Read the Docs publishes again once its
  project is linked to this repository and a build succeeds. The installed package is unchanged.
- **`CITATION.cff` validates** with `cffconvert --validate`. Its reference to conformalized quantile
  regression had an invalid `conference` field, and temporalcv does not implement that method. It now
  cites Lei et al. (2018), the source of split conformal, and gives Pesaran and Timmermann's DOI.
- **Citations corrected.** Split conformal is cited to Lei et al. (2018) in `conformal.py`, the
  mathematical foundations, example 15 and notebook 11, not to "Romano, Sesia, Candès (2019)", which
  named a wrong co-author and a different method. Bellman conformal inference's first author is
  Zitong Yang, not "R. Yang".
- **`4(T/100)^(2/9)` is named for what it is** (#90): Newey and West's (1994) pilot lag, which
  temporalcv, like statsmodels, uses directly as the lag count. The documentation called it a bandwidth
  rule and attributed it to Andrews (1991).
- **`CrossFitCV` and `cross_fit_residualize` no longer claim to remove regularization bias** (#58).
  Forward-only cross-fitting removes own-observation (overfitting) bias. Regularization bias is
  handled in Double ML by a Neyman-orthogonal score, which these functions do not provide.
- `docs/api/lag_selection.md` and `docs/api/stationarity.md` documented functions that do not exist
  (`select_lag_order`, `run_adf_test`), and none of their code blocks ran. Both pages are rewritten
  around the real functions, and their code blocks run.
- `select_lag_pacf`'s docstring states its rule: the last lag of the run of significant partial
  autocorrelations that starts at lag 1, or 0 if lag 1 is not significant.
- `cv_financial` notes that eval-toolkit's copy of its purged splitter predates #38 and still
  truncates the embargo.
- `benchmarks/scripts/benchmark_comparison.py` runs again, and `SPECIFICATION.md` §8, which listed the
  exit codes of a command-line interface that does not exist, is removed.
- The documentation links in the README, `CITATION.cff` and the package metadata point to GitHub
  Pages, https://brandon-behring.github.io/temporalcv/. Codecov receives its report through `files:`,
  the input that replaced `file:`.

---

## [2.4.0] - 2026-12-17

Checks that passed when they had checked nothing now say so, and the documentation says what the
signal gate means. No fold changes. The only statistics that change are those whose automatic bandwidth or
block length is a cube root (#59, #61).

### Changed

- **A report with nothing judged has the status `"SKIP"`, not `"PASS"`.** This holds for
  `ValidationReport.status` and `StratifiedValidationReport.status` when every gate was skipped or
  there was no gate. Code that tests `report.status == "PASS"` now refuses such a report; code that
  tests only for `"HALT"` behaves as before.
- **Gates raise `ValueError` on NaN or infinite input**, naming the argument. NaN makes every
  comparison false, so a gate given NaN returned PASS. A model whose predictions are not finite raises
  too, also when it diverges only on the shuffled targets of `gate_signal_verification`.
  `check_suspicious_improvement` and `check_against_ar1_bounds` do the same. An infinite threshold or
  tolerance still switches a check off.
- **`GateStatus` members equal their names**: `result.status == "HALT"` is now true when the gate
  HALTs. It was always false, so a check written that way never fired. `str(result.status)` is
  unchanged (`"GateStatus.HALT"`).
- **`gate_signal_verification` warns when it can never HALT**, naming the smallest `n_shuffles` that
  can: 20 at `alpha=0.05`, 100 at `alpha=0.01`. The earlier text said 19. The permutation test raises
  when `alpha <= 0`.
- **The splitters warn when they do less than they were asked.** `WalkForwardCV.split` warns when it
  yields fewer than `n_splits` folds and when the first expanding fold is shorter than `window_size`.
  `TimeSeriesCrossValidator` warns that `expanding=False` does not slide (#62), and when the first
  fold is shorter than a given `min_train_size`. The folds are the same as before.
- The recommendation of `gate_suspicious_improvement` and `check_suspicious_improvement` no longer sends
  you to the shuffled target test. It says to check the baseline and to leave features out one at a time.

### Fixed

- **The quickstart runs as printed** (#68). It raised at its second step, and compared the model with a
  forecast of zeros under the name of persistence. The README's `mase` call had the wrong arguments.
  Both pages, and the leakage tutorial, are now run by the test suite, which also compares the outputs
  they show.
- **The documentation no longer calls `gate_signal_verification` a leakage detector.** It HALTs on
  every model that has signal, honest or leaked. The pages, examples and notebooks now say so, read
  that gate by itself, and use `gate_suspicious_improvement` against persistence to question a result.
  Several pages described gates that do not exist (`gate_regime_leakage`, `gate_feature_correlation`);
  those passages are gone.
- Notebook 06 presented as safe two sets of features that contained the target, and explained the leak
  of an unshifted rolling window wrongly. The notebook, example 16 and the failure guides now say that the
  window leaks because it contains the value being forecast, and that no gate finds this reliably.
- `examples/10_end_to_end_pipeline.py` trained on targets from inside its test period while reporting that
  its gates had passed, and its "last week" baseline was the load eight days earlier. Both are corrected.
- The documented rule of `gate_temporal_boundary` was one row short of the rule the code applies:
  `test_start_idx - train_end_idx - 1 >= horizon + extra_gap`.
- AIC and BIC lag selection now compare only finite scores and raise `ValueError`
  when no candidate has a finite score. Previously, an all-zero series could
  silently select lag 1 and suggest a misleading cross-validation gap (#52).
- Automatic Newey–West bandwidth and moving-block bootstrap length now use the
  exact floor of the sample size's cube root, so a perfect cube such as 64
  selects four lags or observations per block, not three (#59).
- The same exact floor cube root now sets the automatic block size of
  `reality_check_test` and `spa_test` and the automatic block length of the
  `MovingBlockBootstrap` and `ResidualBootstrap` bagging strategies, which had
  the same off-by-one at perfect cubes (follow-up to #59/#60). Seeded results
  change only when the sample size is a perfect cube of at least 64.
- `floor_cuberoot` (private helper) now raises `ValueError` on negative input
  instead of returning 0; no caller passes a negative.

---

## [2.3.0] - 2026-06-14

### Fixed

- **`lag_selection.select_lag_aic` / `select_lag_bic` biased toward larger lags** (#49).
  Each candidate lag was fit with a fresh `AutoReg(arr, lags=lag)`, and `AutoReg` drops the
  first `lag` rows, so the information criteria were compared across different sample sizes
  (`nobs` shrank as `lag` grew) — biasing selection toward larger lags (AIC catastrophically:
  it pinned `max_lag` on every AR(1) seed tested; BIC mildly). Every candidate is now fit on a
  common sample via `hold_back=max_lag` (`nobs = n - max_lag`), matching
  `statsmodels.tsa.ar_model.ar_select_order`. **The lags returned by `select_lag_aic`,
  `select_lag_bic`, `auto_select_lag`, and `suggest_cv_gap` change** (they are now correct).

---

## [2.2.1] - 2026-06-14

Documentation-hardening release. Every docstring example across the package is now
self-contained and runnable, and CI gates them globally with `--doctest-modules`
(replacing the cv_financial-only scope from #40). Running the examples against live
objects surfaced — and fixed — real latent bugs.

### Fixed

- **`viz.GateResultDisplay` / `GateComparisonDisplay` referenced non-existent fields.**
  The viz code read `GateResult.gate_name` and `ValidationReport.results`, but the real
  fields are `.name` and `.gates`; it would `AttributeError` on any real gate object. The
  mock-based unit tests masked it by encoding the wrong field names. Fixed to the real
  fields (and the mocks corrected so the tests now enforce the actual contract).
- **`metrics.compute_pr_auc` broke on NumPy < 2.0.** It used `np.trapezoid` (NumPy ≥ 2.0)
  while the package supports `numpy>=1.21`; now falls back to `np.trapz` on NumPy 1.x.
- A stale module example used the removed `WalkForwardCV(gap=/window_type=/window_size=)`
  signature; corrected to `extra_gap`/`horizon`.

### Changed

- All docstring examples are runnable (no illustrative pseudo-code with undefined names);
  numpy-2 scalar reprs are wrapped, viz examples run headless (`MPLBACKEND=Agg`), and the
  CI doctest step runs last so the `[compare]` extra's platform-specific numpy pin cannot
  affect type-check/lint. Genuinely network/data/key-bound benchmark examples
  (fred/gluonts/monash/m5) and the `ruptures`-gated changepoint example carry an inline
  `# doctest: +SKIP`.

### Known issues

- `lag_selection.select_lag_aic`/`select_lag_bic` compare information criteria across
  inconsistent sample sizes (biasing toward larger lags) — tracked as #49. (Fixed after
  2.2.1 — see the `[Unreleased]` entry above.)

---

## [2.2.0] - 2026-06-13

Purged-family hardening round 3, closing the embargo/doctest ledger surfaced by the
2.1.0 review. **Behavior change:** the embargo is now one-sided per contiguous test run
(canonical De Prado) instead of symmetric off a single global `test_max`, so embargo
output moves for any `embargo_pct > 0` config — see Migration. `PurgedKFold(shuffle=True)`
is deprecated. The #38 embargo-leakage fix received a full 4-agent adversarial review;
#40 a single-pass review.

### Fixed

- **Interior test-block boundaries are no longer silently un-embargoed** (#38, CRITICAL
  leakage): `_apply_purge_and_embargo` computed the embargo span from the global
  `test_min`/`test_max`, assuming one contiguous test block. `CombinatorialPurgedCV`
  builds multi-block test sets, so for `n=100, n_splits=5, n_test_splits=2,
  embargo_pct=0.10` path `(g0,g2)` (test `[0..19] ∪ [40..59]`) left rows `20–29`
  (immediately after the first test block) fully in train; only `60–69` were embargoed.
  9 of 10 CPCV paths under-embargoed; `PurgedKFold(shuffle=True)` broke the same way.
  Embargo is now applied **per contiguous test run, one-sided after each run**, with
  `math.ceil` so a small nonzero `embargo_pct` can never truncate to zero rows (the old
  `int()` silently dropped e.g. `embargo_pct=0.009, n=100` to no embargo).
- **`estimate_purge_gap` no longer under-shoots** (#40): it used `int(horizon *
  decay_factor)`, rounding a conservative purge-gap knob DOWN — `estimate_purge_gap(5,
  1.5)` returned `7` while its own docstring claimed `8`. Now uses `math.ceil`.

### Changed

- **Embargo is one-sided (after each contiguous test run), not symmetric** (#38): the
  pre-test embargo is dropped — `purge_gap` already guards a run's leading edge (label
  overlap), while the embargo addresses serial correlation *after* the test period. In
  forward-only `PurgedWalkForward` the embargo is now a principled no-op.
- **Input validation replaces silent clamps** (#40): `estimate_purge_gap` raises on
  `horizon < 1` / `decay_factor <= 0` (was a silent `max(1, ...)` clamp);
  `compute_label_overlap` raises on `horizon < 1` / `n_samples < 0` (`n_samples == 0`
  remains legal → `0×0` matrix).
- **Doctests now run in CI**, scoped to `cv_financial.py` (#40): a global
  `--doctest-modules` surfaces 154 unrelated viz/matplotlib failures, so the new step is
  scoped and clears `addopts`. The module was made doctest-clean.

### Deprecated

- **`PurgedKFold(shuffle=True)`** (#39, removal in 3.0): it consumed the unseedable
  global RNG, so two `split()` calls disagreed and `split()` described different folds
  than `split_detailed()`. It now warns at construction and, during the deprecation
  window, seeds a local `np.random.default_rng(0)` so the two methods agree and runs are
  reproducible. De Prado's `PurgedKFold` has no shuffle.

### Migration

- Embargo output changes for any `embargo_pct > 0` configuration: `CombinatorialPurgedCV`
  and `PurgedKFold(shuffle=True)` now embargo every interior run boundary (correct);
  `PurgedWalkForward`'s embargo becomes a no-op (it shaved pre-test rows before — that was
  non-canonical; `purge_gap`/`extra_gap` are unchanged). Configs with `embargo_pct=0` are
  byte-identical. Downstream `dml_ts` uses `embargo_pct=0` throughout and is unaffected
  (golden parity verified before this release).

---

## [2.1.0] - 2026-06-12

Clears the open `cv_financial`/validator/serialization ledger, completing the v2.0
fold-drop hardening across the purged family. **Behavior change:** under-provisioned
`PurgedKFold`/`CombinatorialPurgedCV`/`PurgedWalkForward` configurations that previously
degraded folds silently (or crashed opaquely mid-iteration) now raise `ValueError` at
`split()` call time (#35, #36) — see Fixed. The serialized shape of
`MultiModelComparisonResult.to_dict()` changes (schema v2, #21). Every PR received
independent review before merge (a full 4-agent adversarial pass on the #35/#36 CV
hardening, single-pass on the rest).

### Added

- **`validators.psd` is scale-aware** (#33): new `rtol` parameter (default `1e-12`)
  for the symmetry check (`allclose(cov, cov.T, atol=tol, rtol=rtol)`) and the
  eigenvalue floor (`-(tol + rtol * max|eigenvalue|)`). Healthy sandwich covariances
  at `|cov| ~ 1e10` no longer false-positive on float roundoff (~1e-19 relative
  asymmetry); `rtol=0` restores the previous strictly absolute behavior. The
  `coverage_in_unit` violation message now uses repr formatting, so p = 1.0000001 is
  no longer reported as the self-contradictory "outside [0, 1]: min = 1, max = 1".

### Changed

- **`MultiModelComparisonResult.to_dict()` schema v2** (#21): `pairwise_results` is now
  a list of records `{"models": [model_a, model_b], "result": {...}}` instead of a
  comma-joined-key object — the old flat keys collided (`("AR","RW")` vs `("AR,RW",)`,
  silently overwriting a comparison) and could not round-trip model names containing
  commas (`ARIMA(1,1,0)`). `jsonify_key` now refuses tuple keys outright (`TypeError`),
  so no silent-lossy tuple-key path survives; future tuple-keyed result dicts must emit
  an explicit lossless form.
- **Purged splitters subclass `BaseCrossValidator`** (#25): `PurgedKFold`,
  `CombinatorialPurgedCV`, and `PurgedWalkForward` now inherit from sklearn's
  `BaseCrossValidator` like the `cv.py` forward-only family — first-class
  `cross_val_score`/`Pipeline` interop and sklearn's param-aware `repr`. Split
  geometry is golden-parity-gated: every `split()` index is bit-identical across the
  realign (`tests/test_purged_base_class_parity.py`). The `cv_financial` module
  docstring now documents the eval-toolkit boundary (#17): the classification-eval
  purged K-fold stays a deliberate, attributed adaptation per the hub's
  universal-vs-unique pattern.

### Fixed

- **Purged-family hardening round 2** (#35, #36), completing the #32 contract across
  `cv_financial`. **Behavior change:** misconfigurations that previously degraded
  folds silently (or crashed opaquely mid-iteration) now raise `ValueError` at
  `split()` call time —
  - `PurgedWalkForward`: a fixed `train_size` that cannot fit is no longer silently
    truncated at the left edge, and the auto-`test_size` branch no longer clamps a
    non-positive sample budget to a 1-sample test window (#35).
  - `PurgedKFold` / `CombinatorialPurgedCV`: folds/paths whose train sets are emptied
    by purge/embargo removal now raise instead of yielding empty trains, as does
    `n_samples < n_splits` (previously an opaque mid-iteration numpy crash:
    "zero-size array to reduction operation minimum") (#36). `PurgedKFold.split`
    now delegates to `split_detailed` (one geometry).
  - `_apply_purge_and_embargo` pins `dtype=np.intp`, so an empty purged train can
    never surface as a float64 array masquerading as indices (#36).

---

## [2.0.1] - 2026-06-12

### Fixed

- **`PurgedWalkForward` fails loud** (#32): under-provisioned configurations now raise
  `ValueError` instead of silently dropping folds. **Behavior change:** any fold whose
  train window is empty — geometrically, or after purge/embargo removal — aborts at
  `split()`/`split_detailed()` call time (both now return materialized iterators, so
  validation does not wait for the first `next()`), and `split` always yields exactly
  `get_n_splits()` folds. This completes the 2.0.0 fold-drop hardening that fixed the
  same silent pattern in `BlockedTimeSeriesCV`/`TimeSeriesCrossValidator` (#7); the
  conformance suite's KNOWN-LIMITATION pin flips to assert the raise. `split()` now
  delegates to `split_detailed()`, removing the duplicated geometry logic that let the
  two paths carry the same bug.

---

## [2.0.0] - 2026-06-10

Breaking modernization into a durable universal time-series toolkit (ADR 0001/0002,
`docs/plans/v2_roadmap.md`). `dml_ts` is the sole known consumer and migrates in lockstep
(Track B), so breaking changes land here in one release. Every PR in this line received
independent adversarial review before merge: three escalating independent review rounds for the
pilot (#18), and a full 4-agent review for each of #20, #24, #26, #27, #28, #29, #30.

### Breaking

- **Result objects** (#13): all 40 result dataclasses library-wide are now
  `frozen=True, slots=True` with `SCHEMA_VERSION`, a JSON-able `to_dict()`, and **identity
  equality** (`eq=False`) on array-bearing results — code that mutated results or compared
  them by value must adapt. Registry-enforced (`tests/test_result_objects.py`).
- **`CVFold`/`get_fold_info` removed** (#22): reconciled to `SplitInfo` /
  `get_split_info()` (zero known consumers).
- **`BlockedTimeSeriesCV` fails loud** (#7): under-provisioned configs now raise instead of
  silently dropping folds (a carried-over silent leakage-fold path was also hardened in
  `TimeSeriesCrossValidator`).
- **`generate_ar1_series` / `generate_ar2_series` seed-exact streams changed** (#11): they
  now delegate to `simulate_ar` with a persistence-aware burn-in (statistical properties
  preserved; the AR(2) initial-condition scale was previously wrong and is now correct).
- **`theoretical_ar1_mse_bound(phi=0, h>1)` value fix**: the white-noise bound returned the
  random-walk formula `sigma_sq*h`; it now correctly returns `sigma_sq` at every horizon.
  Multi-step leakage HALT gates against white-noise (`phi=0` exactly) series were inflated by
  factor `h`.
- **`Splitter.get_n_splits` may return `None`** (lazy splitter seam): consumers must handle it.
- **Package identity**: canonical repository is `brandon-behring/temporalcv`.

### Added

- **Typed seam vocabulary** (#12): `@runtime_checkable` Protocols `Splitter`, `CrossFitter`,
  `SupportsFitPredict`, `SupportsBootstrap`, `SupportsForecast`; ABCs retained as owned
  shared-implementation bases.
- **Executable conformance suite** (#14): `check_temporal_splitter`, `check_temporal_estimator`,
  `check_bootstrap_strategy`, `check_forecast_adapter`; every shipped splitter is classified
  and gated (`tests/test_conformance_all.py`), with bidirectional purged K-folds asserted as
  designed exclusions from the forward-only contract.
- **Capability tags** (#14): frozen `TemporalTags` via `temporal_tags()` on the forward-only
  splitters, cross-validated against observed behavior by the conformance suite.
- **Ported splitters** (#22, #7): `TimeSeriesCrossValidator` (expanding/sliding, gap, purge)
  and `BlockedTimeSeriesCV`, golden-parity-verified bit-exact against the live dml_ts
  implementations at port time.
- **Cross-fitting seam** (#8): `cross_fit_residualize(model_a, model_b, X, A, B, cv)` —
  dual-variable out-of-fold residualization with a shared fold-0 NaN mask, validated to
  1e-10 against the dml_ts consumer.
- **HAC module** (#9): `hac.py` — Bartlett/Parzen/QS kernels, automatic bandwidth
  (`T^(1/3)` heuristic + Andrews 1991 plug-in with kernel-correct constants),
  matrix-accepting `long_run_covariance` (panel-ready), `newey_west_se` /
  `newey_west_covariance` returning a frozen `HACResult` that explicitly separates
  `long_run_variance` (Omega) from `variance` (Omega/n), and working, demeaned AR(1)
  prewhitening/recoloring (Andrews-Monahan). Fail-loud on singular designs, negative or
  non-finite variance estimates, and overflow.
- **Numeric output validators** (#10): `finite_se`, `psd`, `ci_ordered`, `coverage_in_unit` —
  validate-and-return guards raising `ValueError` on impossible arithmetic.
- **Generic simulators** (#11): `simulate_arma` / `simulate_ar` — seeded Gaussian ARMA path
  generators, matrix-out `(n_paths, n)`, fail-loud on non-stationary AR and overflow.
- **`ArrayLike` public input contract** (#15): ~100 public input parameters widened
  (returns and stored fields stay concrete `np.ndarray`); `temporalcv._typing` reserves the
  future array-API/narwhals backend seam.
- **Public-API stability gate** (#16): `tests/test_public_api.py` snapshots the top-level
  `__all__` (189 names at this release) — any surface change is a deliberate, reviewable diff.
  ADR 0002 records the public-contract and layout decisions.

### Fixed

- `BlockedTimeSeriesCV` / `TimeSeriesCrossValidator` degenerate-fold silent paths now raise.
- `theoretical_ar1_mse_bound` white-noise horizon scaling (see Breaking).
- `ci_ordered` reports the correct flat index for inverted bounds in n-D input.
- Complex statistical inputs are refused loudly across new guards, simulators, and HAC
  (previously `np.asarray(..., dtype=float)` silently discarded imaginary parts).

---

## [1.0.1] - 2026-04-29

Trust-repair patch. No API or behavioral changes — pure documentation, configuration, and metadata corrections from the 2026-04-29 audit (`docs/audits/claude-audit-2026-04-29.md`). See `docs/plans/archive/remediation_2026-04-29.md` Phase 1 for per-task evidence.

### Fixed

- **B1** — Reconciled gate semantics across `README.md`, `gates.py`, `quickstart.md`, `SPECIFICATION.md`, `docs/troubleshooting.md`, `docs/index.rst`, and `docs/model_cards/gate_signal_verification.md`: HALT now consistently means "signal detected — investigate (legitimate or leakage?)", matching the function-level docstring at `gates.py:305-315`.
- **B2** — Replaced invalid `run_gates(model, X, y)` quickstart in `README.md` with the correct `run_gates([gate_signal_verification(...)])` idiom.
- **H2** — Reframed sklearn comparison row in `README.md`: sklearn `TimeSeriesSplit(gap=N)` (since v0.24) acknowledged via footnote; temporalcv differentiator is *horizon-derived* gap.
- **H3** — Synced `README.md` core dependency table to `pyproject.toml` (numpy>=1.21, scipy>=1.7, scikit-learn>=1.0, statsmodels>=0.13, matplotlib>=3.5; pandas>=1.3 optional).
- **H4** — Replaced broken Lobato (2001) DOI `10.1198/016214501750333073` (404) with the correct `10.1198/016214501753208726` and corrected the citation metadata to *JASA* 96(455), 1066-1076 across `docs/api/statistical_tests.md`, `SPECIFICATION.md`, and `src/temporalcv/statistical_tests.py`.
- **M2** — Refreshed `docs/validation_evidence.md` footer: 1,943 tests passing / 15 skipped, 86% coverage, 2026-04-29; replaced bogus `--run-slow` flag with `-m monte_carlo` per `tests/conftest.py`.
- **M3** — Replaced static `coverage-83%` shield with the dynamic Codecov badge already wired up in CI.
- **M5** — Fixed invalid `gate_signal_verification(y_train, y_test, ...)` calls in `docs/guide/common_pitfalls.md`; rewrote both call sites to use the `(model, X, y, n_shuffles=100)` signature.
- **L1** — Removed placeholder ORCID `0000-0000-0000-0000` from `CITATION.cff`; updated `date-released` to `2026-01-08` (PyPI publication date).
- **M8** — Two parts:
  - `.gitignore`: tightened `.venv` → `.venv*` so sibling envs (`.venv-fresh`, `.venv-test`) are also ignored.
  - `src/temporalcv/benchmarks/monash.py`: replaced `M3.load(directory=None, ...)` and `M4.load(directory=None, ...)` (which `datasetsforecast` stringified into a literal `"None/"` directory consuming 661 MB) with a `_default_cache_dir()` helper resolving to `$XDG_CACHE_HOME/datasetsforecast` or `~/.cache/datasetsforecast`.

---

## [1.1.0] - 2026-01-01

Statistical extensions and enhanced features (implemented, documented retroactively).

### Added

#### Statistical Tests
- `variance_method="self_normalized"` for `dm_test()` — bandwidth-free DM test (Shao 2010)
- `gw_test()` — Giacomini-White conditional predictive ability test (GW 2006)
- `cw_test()` — Clark-West nested model comparison test (CW 2007)

#### Multi-Horizon Analysis
- `compare_horizons()` — two-model comparison across forecast horizons
- `compare_models_horizons()` — multi-model comparison with best-per-horizon
- `MultiHorizonResult` dataclass with `degradation_pattern`, `significant_horizons`

#### Nested Cross-Validation
- `NestedWalkForwardCV` — unbiased hyperparameter selection (Bergmeir 2012)
- Voting-based parameter selection with `params_stability` metric
- Both grid search and randomized search modes

#### Block Bootstrap CI
- `bootstrap_ci=True` parameter for `gate_signal_verification()` and `gate_synthetic_ar1()`
- Returns `ci_lower`, `ci_upper`, `bootstrap_std` in gate details
- Moving block bootstrap preserving temporal dependence (Kunsch 1989)

#### Conformal Diagnostics
- `CoverageDiagnostics` dataclass for coverage analysis
- `compute_coverage_diagnostics()` — by time window and regime

#### Documentation
- Model cards for `WalkForwardCV` and `gate_signal_verification` (docs/model_cards/)

### Technical Notes

**Test Count**: 1,698 tests (up from 1,453)

**Note**: These features were implemented during v1.0.0-rc1 development but not documented in CHANGELOG until this retroactive update.

---

## [1.2.0] - 2026-01-01

Advanced statistical tests and conformal prediction methods.

### Added

#### Multiple Comparison Tests
- `reality_check_test()` — White's Reality Check for data snooping (White 2000)
- `spa_test()` — Hansen's Superior Predictive Ability test with 3 p-values (Hansen 2005)
- `RealityCheckResult`, `SPATestResult` dataclasses

#### Forecast Encompassing
- `forecast_encompassing_test()` — pairwise encompassing test (Harvey et al. 1998)
- `forecast_encompassing_bidirectional()` — returns recommendation: use_a/use_b/combine/equivalent
- `EncompassingTestResult`, `BidirectionalEncompassingResult` dataclasses

#### Bellman Conformal Inference
- `BellmanConformalPredictor` — DP-based optimal prediction intervals (Yang, Candès & Lei 2024)
- Multi-step forecast handling with bounded interval widths
- `initialize()`, `predict_interval()`, `predict_intervals_batch()` methods

#### Research-kb Integration
- MCP-based integration hooks documented in AI_CONTEXT.md
- Example usage for querying methodological background

### Technical Notes

**Test Count**: 1,741 tests (up from 1,698)

**Note**: v1.2.0 features implemented 2025-12-31, documented retroactively.

---

## [1.0.0-rc1] - 2025-12-26

Release candidate 1 for v1.0.0 - statistical rigor improvements and API stabilization.

### Breaking Changes

#### `gate_signal_verification()` - New Default Behavior
- **Default method changed from heuristic to true permutation test**
- Old behavior: `method="effect_size"` (fast, n_shuffles=5, improvement ratio)
- New behavior: `method="permutation"` (rigorous, n_shuffles=100, p-value)
- **Migration**: Add `method="effect_size"` to preserve old behavior

#### `get_n_splits()` - Strict by Default
- Now raises `ValueError` on insufficient data instead of silently returning 0
- **Migration**: Use `get_n_splits(X, strict=False)` for old behavior

### Added

#### Two-Mode Shuffled Target Gate
- `method="permutation"`: True permutation test with p-value (Phipson & Smyth 2010)
  - Default `n_shuffles=100` for statistical power
  - `alpha=0.05` significance level
  - `strict=True` uses n_shuffles=199 for p-value resolution of 0.005
- `method="effect_size"`: Fast heuristic (original behavior)
  - Default `n_shuffles=5` for quick iteration
  - `threshold=0.05` improvement ratio threshold
- Statistical power warnings when n_shuffles too low for target alpha

#### Strict Mode for CV Methods
- `get_n_splits(strict=True)`: Raises on insufficient data (default)
- `get_n_splits(strict=False)`: Returns 0 on failure (backward compatible)
- Clear error messages with suggested fixes

### Changed

- Development Status: Alpha → Beta
- SPECIFICATION.md Section 1.2: Documented both shuffled target methods

### Technical Notes

**Test Count**: 1,453+ tests

**Breaking Change Impact**: Low - most users use default thresholds

---

## [0.4.0] - 2025-12-24

Hardening release with robustness testing and cross-platform CI.

### Added

#### Performance Benchmarks
- pytest-benchmark infrastructure for critical path testing
- `tests/benchmarks/test_cv_benchmarks.py` - CV splitting performance
- `tests/benchmarks/test_gate_benchmarks.py` - gate evaluation timing
- `tests/benchmarks/test_metric_benchmarks.py` - metric computation benchmarks

#### Cross-Platform CI
- Windows CI job in GitHub Actions matrix
- `os: [ubuntu-latest, windows-latest]` matrix support
- Python 3.10, 3.11, 3.12 on both platforms

#### Seed-Sweep Reproducibility Tests
- `tests/reproducibility/test_seed_determinism.py` - 20-seed sweeps
- Determinism tests for gates, bootstrap, conformal prediction
- Bootstrap strategy reproducibility (MovingBlock, Stationary, Residual)
- TimeSeriesBagger prediction determinism

#### Expanded Property-Based Tests
- `tests/property/test_stationarity_invariants.py` - ADF, KPSS, PP invariants
- `tests/property/test_financial_cv_invariants.py` - PurgedKFold, CPCV, PurgedWalkForward
- `tests/property/test_metric_invariants.py` - MAE, MSE, RMSE, MAPE, pinball, Huber, LinEx

### Technical Notes

**Test Count**: 1,428 tests (up from 1,243)

**Coverage**: Maintained 85%+

---

## [0.3.0] - 2025-12-24

Capability gaps release with comprehensive time-series analysis toolkit.

### Added

#### Stationarity Testing
- `adf_test()` - Augmented Dickey-Fuller test
- `kpss_test()` - KPSS stationarity test
- `pp_test()` - Phillips-Perron test
- `check_stationarity()` - unified stationarity assessment
- `difference_until_stationary()` - automatic differencing
- `StationarityConclusion` enum for conclusions

#### Lag Selection
- `select_lag_pacf()` - PACF-based lag selection
- `select_lag_aic()` - AIC minimization
- `select_lag_bic()` - BIC minimization

#### Changepoint Detection
- `detect_variance_changepoints()` - variance-based detection
- `detect_changepoints_pelt()` - PELT algorithm (ruptures optional)

#### Residual Bootstrap
- `ResidualBootstrap` class with STL decomposition support
- `seasonal_period` parameter for seasonal adjustment
- Integration with `TimeSeriesBagger`

#### Financial Cross-Validation
- `PurgedKFold` - K-fold with purge gap and embargo
- `CombinatorialPurgedCV` (CPCV) - combinatorial path testing
- `PurgedWalkForward` - walk-forward with purge gap
- `compute_label_overlap()` - label overlap matrix
- `estimate_purge_gap()` - gap estimation from horizon

#### Guardrails Module
- `check_suspicious_improvement()` - >20% improvement trigger
- `check_minimum_sample_size()` - statistical power validation
- `check_stratified_sample_size()` - per-regime minimum n
- `check_forecast_horizon_consistency()` - horizon alignment
- `check_residual_autocorrelation()` - Ljung-Box check
- `run_all_guardrails()` - unified validation suite

#### Validators Module
- `validate_predictions()` - prediction array validation
- `validate_actuals()` - actuals array validation
- `validate_prediction_pair()` - paired validation
- `validate_positive()` - positivity constraint

### Technical Notes

**Test Count**: 1,243 tests (up from 1,042)

**Coverage**: 85%+

---

## [0.2.0] - 2025-12-24

Major metrics expansion release with comprehensive evaluation toolkit.

### Added

#### Core Metrics
- `compute_mae()` - mean absolute error
- `compute_mse()` - mean squared error
- `compute_rmse()` - root mean squared error
- `compute_mape()` - mean absolute percentage error
- `compute_smape()` - symmetric MAPE (bounded 0-200%)
- `compute_bias()` - mean error (systematic bias detection)
- `compute_naive_error()` - naive forecast MAE for MASE denominator
- `compute_mase()` - mean absolute scaled error (Hyndman & Koehler 2006)
- `compute_mrae()` - mean relative absolute error
- `compute_theils_u()` - Theil's U statistic (Theil 1966)
- `compute_forecast_correlation()` - Pearson/Spearman correlation
- `compute_r_squared()` - coefficient of determination

#### Event & Direction Metrics
- `compute_calibrated_direction_brier()` - Brier score with calibration adjustment
- `convert_predictions_to_direction_probs()` - point predictions to direction probabilities

#### Quantile & Interval Metrics
- `compute_pinball_loss()` - quantile regression loss (Koenker & Bassett 1978)
- `compute_crps()` - Continuous Ranked Probability Score with scipy auto-detect (Gneiting & Raftery 2007)
- `compute_interval_score()` - proper scoring rule for intervals (Gneiting & Raftery 2007)
- `compute_quantile_coverage()` - empirical coverage of prediction intervals
- `compute_winkler_score()` - alias for interval score (Winkler 1972)

#### Financial & Trading Metrics
- `compute_sharpe_ratio()` - annualized risk-adjusted return (Sharpe 1966)
- `compute_max_drawdown()` - peak-to-trough decline
- `compute_cumulative_return()` - geometric/arithmetic total return
- `compute_information_ratio()` - active return vs tracking error (Goodwin 1998)
- `compute_hit_rate()` - directional accuracy (sign matching)
- `compute_profit_factor()` - gross profit / gross loss
- `compute_calmar_ratio()` - return / max drawdown

#### Asymmetric Loss Functions
- `compute_linex_loss()` - linear-exponential asymmetric loss (Varian 1975, Zellner 1986)
- `compute_asymmetric_mape()` - weighted over/under MAPE
- `compute_directional_loss()` - custom UP miss vs DOWN miss penalties
- `compute_squared_log_error()` - mean squared log error (MSLE)
- `compute_huber_loss()` - robust quadratic/linear loss

#### Volatility-Weighted Metrics
- `VolatilityEstimator` Protocol - extensibility interface for custom estimators
- `RollingVolatility` class - rolling standard deviation estimator
- `EWMAVolatility` class - exponentially weighted estimator (RiskMetrics 1996)
- `compute_local_volatility()` - unified estimation with rolling_std/ewm/garch methods
- `compute_volatility_normalized_mae()` - scale-invariant MAE across regimes
- `compute_volatility_weighted_mae()` - inverse/importance weighting schemes
- `VolatilityStratifiedResult` dataclass - tercile breakdown with interpretation
- `compute_volatility_stratified_metrics()` - MAE/RMSE by volatility regime

#### Multi-Model Comparison
- `MultiModelComparisonResult` dataclass - pairwise comparison results
- `compare_multiple_models()` - Bonferroni-corrected pairwise DM tests

#### Regime-Stratified Analysis
- `StratifiedMetricsResult` dataclass - per-regime breakdown
- `compute_stratified_metrics()` - MAE/RMSE by custom regimes

#### Cross-Validation
- `SplitResult` dataclass - single split results with predictions/actuals
- `WalkForwardResults` dataclass - aggregated CV results with lazy metrics
- `walk_forward_evaluate()` - unified evaluation function with date support

#### Guardrails & Validation
- `GuardrailResult` dataclass - unified check results
- `check_suspicious_improvement()` - >20% improvement trigger
- `check_minimum_sample_size()` - statistical power validation
- `check_stratified_sample_size()` - per-regime minimum n
- `check_forecast_horizon_consistency()` - horizon alignment check
- `check_residual_autocorrelation()` - Ljung-Box based check
- `run_all_guardrails()` - unified validation suite

#### Theoretical Bounds
- `theoretical_ar1_mse_bound()` - minimum MSE for AR(1) process
- `theoretical_ar1_mae_bound()` - minimum MAE for AR(1) process
- `theoretical_ar2_mse_bound()` - minimum MSE for AR(2) process
- `check_against_ar1_bounds()` - leakage detection via bounds
- `generate_ar1_series()` - synthetic AR(1) for testing
- `generate_ar2_series()` - synthetic AR(2) for testing

#### Diagnostics & Inference
- `gate_residual_diagnostics()` - autocorrelation, normality, bias checks
- `gate_theoretical_bounds()` - AR(1) theoretical minimum validation
- `compute_dm_influence()` - observation and block influence diagnostics
- `gap_sensitivity_analysis()` - gap parameter sensitivity analysis
- `wild_cluster_bootstrap()` - few-fold inference with auto weight selection

#### Testing Infrastructure
- 6-tier test architecture: known-answer, Monte Carlo, golden reference, adversarial
- Nightly CI workflow for Monte Carlo validation
- Golden reference JSON with R-validated DM test cases
- Monte Carlo calibration tests for DM, wild bootstrap, conformal coverage
- 1042 tests total (1041 passing, 1 skipped)

#### Documentation
- Sphinx infrastructure with napoleon, autodoc, intersphinx
- Comprehensive metrics API reference (`docs/api/metrics.md`)
- Knowledge Tier glossary (T1/T2/T3)
- ReadTheDocs deployment configuration

### Changed
- Enhanced Suspicious Results Protocol with concrete thresholds
- `SplitInfo` dataclass now frozen (immutable)
- Expanded `__init__.py` exports (70+ public symbols)

### Fixed
- DM test uses t-distribution when `harvey_correction=True` (was normal)
- Gates use WalkForwardCV internally for out-of-sample evaluation (was in-sample)
- Conformal quantile uses `method="higher"` for conservative coverage
- PT test minimum samples increased to 30 (was 20)
- phi validation (-1 < phi < 1) added to `gate_synthetic_ar1`
- SPECIFICATION.md synced with code parameters

## [0.1.0-alpha] - 2025-12-23

### Added

#### Phase 5: Benchmarks and Event Metrics
- Benchmark dataset loaders: FRED, M5, Monash (M3/M4), GluonTS
- Model comparison framework with adapter pattern
- Event metrics: Brier score, PR-AUC, direction probability
- `create_synthetic_ar1()` for controlled testing
- 115 new tests (366 total)

#### Phase 4: Uncertainty and Ensemble Methods
- Split conformal prediction with coverage guarantee
- Adaptive conformal inference for distribution shift (Gibbs & Candès 2021)
- Bootstrap uncertainty estimation
- Time-series bagging: block bootstrap, stationary bootstrap, feature bagging
- `walk_forward_conformal()` for online prediction intervals
- `evaluate_interval_quality()` metrics
- 89 new tests (251 total)

#### Phase 3: High-Persistence Handling
- Move-Conditional Skill Score (MC-SS) for sticky series
- `compute_move_threshold()` with training-only enforcement
- `classify_moves()` for UP/DOWN/FLAT classification
- `compute_move_only_mae()` excluding flat periods
- `compute_direction_accuracy()` with 2-class and 3-class modes
- Regime classification: volatility and direction regimes
- `mask_low_n_regimes()` for small-sample protection
- 58 new tests (162 total)

#### Phase 2: Walk-Forward CV Infrastructure
- `WalkForwardCV` with sliding and expanding windows
- Gap parameter enforcement (`gap >= horizon`)
- `SplitInfo` dataclass for split metadata
- sklearn-compatible splitter API
- 40 new tests (104 total)

#### Phase 1: Validation Gates and Statistical Tests
- `gate_signal_verification()` - definitive leakage detection
- `gate_synthetic_ar1()` - theoretical bounds validation
- `gate_suspicious_improvement()` - >20% improvement trigger
- `gate_temporal_boundary()` - gap enforcement validation
- `run_gates()` - aggregation with HALT > WARN > PASS priority
- `dm_test()` - Diebold-Mariano with HAC variance
- `pt_test()` - Pesaran-Timmermann direction test
- `compute_hac_variance()` - Bartlett kernel estimator
- `GateStatus`, `GateResult`, `ValidationReport` types
- 64 tests with 97% coverage

#### Phase 0: Repository Setup
- Package structure with `src/` layout
- PEP 561 type markers (`py.typed`)
- pyproject.toml with hatchling build
- Pre-commit hooks (ruff, mypy)
- GitHub Actions CI (Python 3.9-3.12)
- AI_CONTEXT.md with project principles
- Knowledge tier system documentation

### Technical Notes

**Dependencies**:
- Core: numpy>=1.21, scipy>=1.7, scikit-learn>=1.0
- Optional: pandas, fredapi, gluonts, statsforecast

**Coverage**: 86% overall, 95%+ on core modules

**Test Count**: 628 tests (627 passing, 1 skipped)

---

## Version History

| Version | Date | Highlights |
|---------|------|------------|
| 1.2.0 | 2026-01-01 | RC/SPA tests, Encompassing, Bellman Conformal, research-kb hooks |
| 1.1.0 | 2026-01-01 | Statistical extensions (GW, CW, self-normalized DM), NestedCV, bootstrap CI |
| 1.0.0-rc1 | 2025-12-26 | Release candidate (two-mode shuffled target, strict get_n_splits) |
| 0.4.0 | 2025-12-24 | Hardening (benchmarks, Windows CI, reproducibility, property tests) |
| 0.3.0 | 2025-12-24 | Capability gaps (stationarity, financial CV, guardrails) |
| 0.2.0 | 2025-12-24 | Major metrics expansion (40+ new functions) |
| 0.1.0-alpha | 2025-12-23 | Complete feature set (gates, CV, conformal, bagging) |

---

## Migration Notes

### From Unreleased to 0.1.0

No breaking changes. New features are additive.

### Future Breaking Changes (v1.0)

The following may change before v1.0:
- Default threshold values (currently [T3])
- CLI exit codes
- Minimum n requirements for tests

See SPECIFICATION.md for current frozen values.
