# temporalcv — Style & Design

Operational **design** contract. Code style (ruff, mypy strict, NumPy docstrings, conventional
commits) lives in [CONTRIBUTING.md](CONTRIBUTING.md). This file references the canonical hub patterns
rather than restating them.

## Hub patterns (source of truth — link, don't copy)
- `~/Claude/lever_of_archimedes/patterns/library-design-playbook.md` — seams, result objects, typing,
  evolution (the durability playbook).
- `~/Claude/lever_of_archimedes/patterns/universal-vs-unique.md` — temporalcv is the **universal**
  side: domain-general time-series machinery only, never a consumer's estimand/interpretation.

## temporalcv design contract (v2.0 target)

This is the **target** contract for the v2.0 modernization (the package is `1.0.0` until the A5
release). Status markers: **✅ in place** on the v2 seam/pilot surface · **◷ planned** (tracked in
[`docs/plans/v2_roadmap.md`](docs/plans/v2_roadmap.md), issue noted). The roadmap is the source of truth
for what is built; items below say so explicitly so this contract never overclaims.

1. **Seams = static Protocols + ecosystem base + tags.** Public extension points (`Splitter`,
   `CrossFitter`, `SupportsFitPredict` ✅; `ForecastAdapter`, `BootstrapStrategy`, gate `GateFunction`)
   are `@runtime_checkable` Protocols for typed consumers — a *static aid only* (presence-check; never a
   validator or hot path). Splitters also subclass sklearn `BaseCrossValidator` for
   `cross_val_score`/`Pipeline` interop. Shared implementation lives in mixins/ABCs we own.
   Capabilities will be exposed as **tags (data)**, not subclass levels — **◷ planned (#14)**, not yet
   implemented. (Unifying the legacy `BootstrapStrategy`/`ForecastAdapter` ABCs to this pattern is
   **◷ planned (#12)**.)
2. **Results = frozen value objects.** `@dataclass(frozen=True, slots=True)` + `__post_init__` +
   explicit `to_dict()` + a version-stamped, `json.dumps`-able dict: each result declares
   `SCHEMA_VERSION: ClassVar[int]`, surfaced in `to_dict()` as `schema_version` (arrays → lists, dates →
   ISO strings). **✅ across every result object** — cv, statistical_tests, gates, conformal, metrics,
   regimes, persistence, compare, diagnostics, inference, lag_selection, guardrails, stationarity, and
   changepoint — most delegating to a shared `result_to_dict` reflective helper (#13).
   `tests/test_result_objects.py` enforces the contract **and** the registry's exhaustiveness (it fails if
   any `SCHEMA_VERSION` dataclass is unregistered). Sole exclusion: the benchmarks dataset *holders*
   (`TimeSeriesDataset`/`DatasetMetadata`) — inputs, not results.
   "Point estimate = degenerate case of a distributional/interval result" is design intent, not yet a
   property of these objects. (Caveat: on CPython `frozen+slots` raises `TypeError`, not
   `FrozenInstanceError`, when assigning an *undeclared* attribute — declared-field immutability is
   unaffected and is the guarantee we rely on.)
3. **Contract is backend-agnostic.** Public params typed `ArrayLike` (not `np.ndarray`) **✅ on the v2
   seam surface** (splitters, `cross_fit_residualize`, conformance); the exported bagging/compare APIs
   still take `np.ndarray` and migrate under the same rule (**◷ #15**). An internal `xp` array-namespace
   seam and a narwhals dataframe boundary are **reserved** (not built). The splitter seam permits a
   **lazy** `get_n_splits()` that returns `None` — the `Splitter` Protocol types it `int | None` and the
   conformance suite accepts it ✅; current concrete splitters are eager and return an `int`.
4. **Conformance suite is the contract.** `check_temporal_splitter` / `check_temporal_estimator`
   enforce seams behaviorally; exported for consumers and run in CI. **✅**
5. **Evolution.** Small frozen core Protocols + additive sub-Protocols; a named frozen Tier-2 set
   gated by a public-API stability test (**◷ planned #16**); ~2-cycle user / ~1-cycle dev deprecation.
   Stdlib exceptions only; `__all__` per module; domain suffixes; **language-neutral** seam names
   (planned TemporalCV.jl).

## Naming canon
One name per concept (ADR 0003, decision 4). `tests/test_naming_canon.py` fails when a public
parameter or result field carries a spelling the table retires. A retired spelling warns in 2.6.0 and
2.7.0 and is gone in 3.0.0.

| Concept | Name | Not |
|---|---|---|
| Forecast horizon | `horizon` | `h` |
| Seed: `None`, an int or a `numpy.random.Generator` | `rng` | `random_state`, `seed` |
| Rows in a bootstrap or permutation block | `block_length` | `block_size` |
| Largest lag searched | `max_lag` | `max_lags` |
| Lags of a long-run variance | `bandwidth` | `nlags` |
| Significance level | `alpha` | `significance` |
| Bootstrap replicates | `n_bootstrap` | `n_boot` |
| p-value | `pvalue` | `p_value` |
| Forecasts and outcomes, as arrays | `predictions`, `actuals` | `predicted`, `actual`, `initial_*` |
| Two error series | `errors_1`, `errors_2` | `errors1`, `errors2` |

Also `X` and `y` for features and target, and `n_splits` for the number of folds. Kept on purpose:
`BlockedTimeSeriesCV(block_size=)`, the size of a fold's block; `expected_block_length`, a mean; and
`update(prediction, actual)` of the conformal predictors, one outcome beside one prediction. Any other
deviation needs a reason in its PR: `cross_fit_residualize(…, A, B, …)` uses `A`/`B` for its two
symmetric targets, neither being "y". Suffixes: `*CV`/`*Splitter`, `*Result`, `*Gate`/`GateFunction`,
`*Adapter`, `*Strategy`.

## Consumers
`dml_ts` (causal inference) is the live second-consumer pressure test — if a real consumer can't sit
on a seam, the seam is wrong. `eval-toolkit` is a sibling in a *different* domain
(classification-evaluation); shared-named concepts (e.g. a purged splitter) stay separate unless
genuinely identical (see hub `universal-vs-unique.md`).
