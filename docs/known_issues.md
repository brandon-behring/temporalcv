# Known issues

The functions below return a number or a decision that is wrong for some inputs, and most of them do so
without an error or a warning. The audits of 2026-12-08 found and measured most of them; the
[audit records](https://github.com/brandon-behring/temporalcv/tree/main/docs/audits/2026-12-08) hold the
evidence scripts. This page shrinks as the fixes ship.

- **2.5.0** fixed the 29 entries that this page listed for it: in the forecast-comparison tests,
  conformal prediction and the bootstrap, the metrics, the splitters, the gates, the diagnostics and lag
  selection. The [changelog](https://github.com/brandon-behring/temporalcv/blob/main/CHANGELOG.md) gives
  the old and the new value of each on a stated case, and the reference the new value is tested against.
  Results computed with 2.4.1 or earlier can differ. Three entries were fixed in part, and what remains
  of them is in the table below: `BootstrapUncertainty`, the starting cutoff of the two adaptive
  conformal predictors, and `run_gates_stratified` on series with little persistence.
- **2.6.0 and 2.7.0** carry the rows below. Most are methods to be rewritten from their papers or
  delegated to `arch`. Which of the two releases takes a row is not fixed yet; a row that has an issue
  shows its release there.
- **The last nine rows were added on 2026-12-21.** A check of every audit finding against the releases
  ([#119](https://github.com/brandon-behring/temporalcv/issues/119)) found them open and missing from
  this page. They are in 2.4.1 and earlier as well. Their numbers were measured again on 2.5.0.

The column "Until then" says how to avoid the defect with the current release. Issue numbers link to the
tracker; rows without one are tracked in the [release plan](https://github.com/brandon-behring/temporalcv/blob/main/docs/plans/active/2026-12-21_program_to_3.0.0.md).

## Open

| Function | What is wrong | Until then | Issue |
|---|---|---|---|
| `spa_test`, `reality_check_test` | The SPA p-value recentres in the wrong direction and its labels are swapped: a clearly better model is never found significant (0 of 300 runs). `statistic` and `individual_statistics` are also √n too large: 20.65 on a case of 200 rows whose t statistic with an i.i.d. standard error is 1.67 | Use `arch.bootstrap.SPA` | [#81](https://github.com/brandon-behring/temporalcv/issues/81) |
| `pp_test` | It is a Dickey–Fuller regression with zero lags, not Phillips–Perron: size 0.091 at 5% with persistent errors, where arch's test has 0.025 | Use `arch.unitroot.PhillipsPerron`, or `adf_test` | [#93](https://github.com/brandon-behring/temporalcv/issues/93) |
| `dm_test` (h > 1) | The Bartlett weights over-reject: size 0.067–0.144 at 5% for n ≤ 200, and still 0.072–0.108 at n = 1,000 | Expect over-rejection at h > 1 | — |
| `cw_test` | It forms its losses in the unit of the errors, and its HAC variance removes the mean in one pass. A constant adjusted differential at an ordinary scale (30 restricted errors of 0.3, unrestricted errors of 0, each model's predictions the negatives of its errors) gives −3.6e16 with p = 0 (HAC) and −1.1e16 with p = 0.001 (self-normalized), from the rounding of the mean. Errors near 1e-100 give `nan` (−10.54 and −94.28 at 1), and errors whose squares are subnormal or overflow lose the statistic | Read a statistic beyond about 1e15 as an adjusted differential that varies only in its last digits, whose variance the rounding decides; scale errors and predictions to a unit near 1 before the call | [#179](https://github.com/brandon-behring/temporalcv/issues/179) |
| `gw_test` (h > 1) | It rejects 87–100% of the time under the null at h = 4 | Do not use it at h > 1 | — |
| `pt_test` with `move_threshold` (3 classes) | The variance formula is ad hoc, not the published one | Use the 2-class test | — |
| `AdaptiveConformalPredictor` | It adapts in the units of y, so its coverage depends on them (0.90, 0.84 and 0.54 across three scales after a variance shift). It also starts from a cutoff one rank too high: 19 where split conformal takes 18, for residuals 1 to 19 at α = 0.1 | Standardise y before fitting | [#55](https://github.com/brandon-behring/temporalcv/issues/55) |
| `BellmanConformalPredictor` | It does not recover after a break: late coverage 0.518 for a 0.90 target. It starts from the same cutoff, one rank too high | Do not use it on data with breaks | — |
| `ResidualBootstrap` | It attenuates the autoregressive slope (mean ratio 0.611 with lagged y, 0.325 with exogenous X) | Use `MovingBlockBootstrap` | — |
| `gate_theoretical_bounds` | Its bound has no sampling margin: the Gaussian oracle HALTs 13–15% of the time at n = 200, and far more under non-Gaussian or AR(2) data | Read a HALT as a prompt to investigate, not as proof | — |
| HAC with `kernel="quadratic_spectral"` | The kernel's sum stops at the bandwidth, so the covariance can fail to be positive semi-definite | Use `kernel="bartlett"` | [#89](https://github.com/brandon-behring/temporalcv/issues/89) |
| The M4 benchmark table | 94.7% of its series are scored before M4's official forecast origin. The run also pooled all series before the DM test, and used a seasonal period of 12 for every frequency (hourly seasonal-naive MAE 1,452.53 at period 12 and 353.86 at 24, in the audit's run) | Read the table as historical | [#99](https://github.com/brandon-behring/temporalcv/issues/99) |
| `gate_suspicious_improvement`, and `run_gates_stratified`, which applies it within each regime | It HALTs the best possible forecast of a series with little persistence, because that forecast improves on persistence by more than the 20% threshold. The conditional mean of an AR(1) is HALTed in 99–100% of series at coefficient 0.0 and in 34–43% at 0.3; with `regimes="auto"`, in 18% of series at coefficient 0.5 with 200 rows, and 4% with 500 | On a series with low autocorrelation, read a HALT as "better than persistence by more than 20%", not as leakage, or raise `threshold` | [#113](https://github.com/brandon-behring/temporalcv/issues/113) |
| `compare_horizons`, `compare_models_horizons` | They test one pair of error series at every horizon; only the bandwidth and the small-sample factor change with h. A "degrading" pattern or a first insignificant horizon can come from one series alone (47 of 400 seeds in the audit's case) | Compute the errors of each horizon and call `dm_test(..., horizon=h)` for each | [#118](https://github.com/brandon-behring/temporalcv/issues/118) |
| `BootstrapUncertainty` | With the 10,000 draws of 2.5.0 it covers 94.14% for a 95% target with 100 calibration residuals: the interval is the percentiles of the residuals, with no finite-sample correction | Use `SplitConformalPredictor` where the coverage must hold | — |
| `compute_pr_auc` | The area is a trapezoidal integral of the precision–recall curve, not average precision: 0.5244 against 0.5979 on one case of 40 rows | Use `sklearn.metrics.average_precision_score` where average precision is meant | — |
| `newey_west_se` and the tests built on a HAC variance, with the automatic bandwidth | With persistent data and normal critical values they over-reject. A z-test of the mean of an AR(1) series with coefficient 0.6 rejects in 15.0%, 8.6% and 7.6% of 2,000 runs at a nominal 5%, for 100, 500 and 1,000 rows | Expect over-rejection on persistent series, most with few rows | [#56](https://github.com/brandon-behring/temporalcv/issues/56) |
| `moving_block_bootstrap` with its default block length | The default length, 5 for 200 rows, is too short for persistent data. The 95% interval for the mean of an AR(1) series covers 92.3% at coefficient 0, 87.3% at 0.5 and 57.0% at 0.9 (200 rows, 300 runs) | Pass a longer `block_length`. It helps and does not restore the level: 73.3% with 20 at coefficient 0.9 | — |
| `gate_residual_diagnostics` | Its test of a zero mean assumes independent residuals, and a rejection is a HALT with the default flags. Zero-mean AR(1) residuals are HALTed in 6.0% of runs at coefficient 0, 33.5% at 0.6 and 68.5% at 0.9 (200 rows, 200 runs) | When `details["failing_tests"]` names the mean test and the residuals are autocorrelated, test the mean with `newey_west_se` | — |
| `gate_temporal_boundary` | It returns PASS for `horizon=-3` and for `horizon=0`, and for `horizon=5, extra_gap=-5` with adjacent folds: a negative value lowers the required gap and raises no error | Pass a positive `horizon` and an `extra_gap` of 0 or more | — |
| `CrossFitCV` with `test_size` | A `test_size` larger than a fold yields test rows beyond the data: rows 90 to 119 of 100 for `CrossFitCV(n_splits=5, test_size=30)`. It yields 3 folds there, and 3 with `extra_gap=25`, where `get_n_splits()` says 4 | Leave `test_size` unset, or check that every test index is below `len(X)` | — |
| `WalkForwardCV()` with its default `test_size=1` | Each fold has one test row, so R², the default score of scikit-learn's regressors, is undefined: `cross_val_score(Ridge(), X, y, cv=WalkForwardCV())` returns NaN for every fold | Pass `test_size`, or a `scoring` that is defined on one row, such as `"neg_mean_absolute_error"` | — |
| `create_regime_indicators` with changepoints detected on the whole series | A row's flags then depend on later rows. On 120 rows with a level shift at row 60, detection on all rows returns one changepoint (60); detection on rows 0 to 63 returns three (41, 50, 60). Used as features, the flags leak the future | Detect the changepoints on the training rows of each fold | — |
| `check_temporal_splitter` under `python -O` | The conformance checks are `assert` statements, which `-O` removes: a shuffled `KFold` passes | Do not run the checks with `-O` or with `PYTHONOPTIMIZE` set | — |
| `run_benchmark_suite(checkpoint_dir=...)` | A stored result is found by the dataset's name alone, so a run with other models or settings returns the earlier result | Use a new `checkpoint_dir` for each set of models and settings | — |
