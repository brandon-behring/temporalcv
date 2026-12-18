# Changelog

All notable changes to temporalcv will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **The documentation's EPUB build passes.** `docs/conf.py` set `release` and left `version` empty,
  and Sphinx's EPUB3 builder warns about an empty `version`. Read the Docs builds EPUB with warnings
  as errors, and its build of 2026-09-08 failed on that warning alone. `version` is now derived from
  `release`, and CI builds the EPUB as well as the HTML. Read the Docs publishes again once its
  project is linked to this repository and a build succeeds. The installed package is unchanged.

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

Trust-repair patch. No API or behavioral changes — pure documentation, configuration, and metadata corrections from the 2026-04-29 audit (`docs/audits/claude-audit-2026-04-29.md`). See `docs/plans/active/remediation_2026-04-29.md` Phase 1 for per-task evidence.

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
