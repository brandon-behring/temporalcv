<p align="center">
  <img src="docs/images/logo.svg" alt="temporalcv" width="320">
</p>

<p align="center">
  <strong>Rigorous cross-validation for time series with leakage checks and gap enforcement.</strong>
</p>

<p align="center">
  <a href="https://github.com/brandon-behring/temporalcv/actions/workflows/ci.yml"><img src="https://github.com/brandon-behring/temporalcv/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/temporalcv/"><img src="https://img.shields.io/pypi/v/temporalcv.svg" alt="PyPI"></a>
  <a href="https://brandon-behring.github.io/temporalcv/"><img src="https://github.com/brandon-behring/temporalcv/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://pypi.org/project/temporalcv/"><img src="https://img.shields.io/pypi/pyversions/temporalcv.svg" alt="Python"></a>
  <a href="https://codecov.io/gh/brandon-behring/temporalcv"><img src="https://codecov.io/gh/brandon-behring/temporalcv/branch/main/graph/badge.svg" alt="Coverage"></a>
  <a href="https://colab.research.google.com/github/brandon-behring/temporalcv/blob/main/notebooks/demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

<p align="center">
  <a href="https://brandon-behring.github.io/temporalcv/">Documentation</a> •
  <a href="https://brandon-behring.github.io/temporalcv/auto_examples/">Examples</a> •
  <a href="https://brandon-behring.github.io/temporalcv/tutorials/leakage_detection.html">Leakage Tutorial</a>
</p>

---

## Installation

```bash
pip install temporalcv
```

## Quick Start

Does the model beat the naive forecast, and is the result too good to be true?

```python
import numpy as np
from sklearn.linear_model import Ridge

from temporalcv import WalkForwardCV
from temporalcv.gates import gate_suspicious_improvement, predictive_signal_test

# A persistent series: forecast s[t]. The naive (persistence) forecast is s[t-1].
rng = np.random.default_rng(0)
s = np.zeros(400)
for t in range(1, 400):
    s[t] = 0.95 * s[t - 1] + rng.standard_normal()
y, naive = s[2:], s[1:-1]

lags = np.column_stack([s[1:-1], s[:-2]])           # s[t-1], s[t-2]: known in time
centred = np.convolve(s, np.ones(5) / 5, "same")    # averages s[t-2] ... s[t+2]: a leak
leaky = np.column_stack([lags, centred[2:]])


def walk_forward_mae(X):
    """Out-of-sample MAE of the model and of the naive forecast, on the same rows."""
    model_errors, naive_errors = [], []
    for train, test in WalkForwardCV(n_splits=5, horizon=1, test_size=40).split(X):
        predicted = Ridge().fit(X[train], y[train]).predict(X[test])
        model_errors.extend(np.abs(y[test] - predicted))
        naive_errors.extend(np.abs(y[test] - naive[test]))
    return np.mean(model_errors), np.mean(naive_errors)


signal_lags = predictive_signal_test(Ridge(), lags, y, rng=0).to_gate()
signal_leaky = predictive_signal_test(Ridge(), leaky, y, rng=0).to_gate()
model_lags, naive_lags = walk_forward_mae(lags)
model_leaky, naive_leaky = walk_forward_mae(leaky)
# actuals=y lets the gate estimate what the series' own past predicts
improvement_lags = gate_suspicious_improvement(
    model_metric=model_lags, baseline_metric=naive_lags, actuals=y
)
improvement_leaky = gate_suspicious_improvement(
    model_metric=model_leaky, baseline_metric=naive_leaky, actuals=y
)

for result in (signal_lags, signal_leaky, improvement_lags, improvement_leaky):
    print(result)
```

```text
[PASS] predictive_signal: Signal present (p=0.0099 < α=0.05)
[PASS] predictive_signal: Signal present (p=0.0099 < α=0.05)
[PASS] suspicious_improvement: Improvement 1.5% is reasonable (a forecast from the series' own past is expected to be 1.4% better than persistence)
[HALT] suspicious_improvement: Model 38.1% better than baseline (max: 21.1%; a forecast from the series' own past is expected to be 1.4% better than persistence)
```

Both models carry signal, so the signal test passes both: it cannot tell a useful lag from a
leak. The comparison with the naive forecast can.

| Gate | HALT means | PASS means |
|------|------------|------------|
| `predictive_signal_test(...).to_gate()` | Never HALTs; no detectable signal is a WARN: check the features | The model predicts better than it does on shuffled targets. Expected of a model that works; find out where the signal comes from |
| `gate_suspicious_improvement` | An error more than 20% below that of a forecast from the series' own past (which `actuals` lets the gate estimate): look for a leak | The improvement is plausible |
| `gate_temporal_boundary` | The gap between training and test is shorter than the horizon | The gap is long enough |

---

## Known Issues

Some functions return a wrong number or decision for some inputs, most of them silently. The
[Known issues](https://brandon-behring.github.io/temporalcv/known_issues.html) page says what is
wrong, how to avoid it until it is fixed, and links the evidence.

- **Fixed in 2.5.0:** the 29 entries listed for it (three of them in part), in the
  forecast-comparison tests, conformal prediction and the bootstrap, the metrics, the splitters, the
  gates, the diagnostics and lag selection. The
  [changelog](https://github.com/brandon-behring/temporalcv/blob/main/CHANGELOG.md) gives the old
  and the new value of each. Results computed with 2.4.1 or earlier can differ.
- **Open, scheduled for 2.6.0 and 2.7.0:** `spa_test` and `reality_check_test`, `pp_test`, `dm_test`
  and `gw_test` at h > 1, `cw_test`, `pt_test` with 3 classes, `compare_horizons`,
  `AdaptiveConformalPredictor`, `BellmanConformalPredictor`, `ResidualBootstrap`,
  `BootstrapUncertainty`, `gate_theoretical_bounds`, `gate_suspicious_improvement` on series with
  little persistence, `compute_pr_auc`, the quadratic-spectral HAC kernel, and the M4 benchmark table.
- **Open, found on 2026-12-21 and not yet scheduled:** HAC tests with the automatic bandwidth on
  persistent series, `moving_block_bootstrap` with its default block length,
  `gate_residual_diagnostics` on autocorrelated residuals, `gate_temporal_boundary` with negative
  arguments, `CrossFitCV` with `test_size`, `WalkForwardCV()` with R², `create_regime_indicators` on
  whole-series changepoints, `check_temporal_splitter` under `python -O`, and the checkpoints of
  `run_benchmark_suite`.

---

## Why temporalcv?

Standard cross-validation shuffles data randomly. For time series, this means training on future data to predict the past — a form of data leakage that inflates metrics.

temporalcv provides:
- **Leakage checks** via validation gates (implausible improvement, train/test gap, AR(1) bounds), and a shuffled-target test for signal
- **Gap enforcement** for h-step forecasting (no lag-feature contamination)
- **High-persistence metrics**: MASE, which measures skill against the naive forecast, and MC-SS, which is read beside it
- **Conformal coverage** with caveats: marginal under exchangeability; time-series autocorrelation can invalidate the guarantee — use `AdaptiveConformalPredictor` (Gibbs & Candès 2021) for distribution-shift handling

---

## Feature Comparison

| | temporalcv | scikit-learn | sktime | Darts | statsmodels / arch | MAPIE |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Forecast horizon is a split parameter | ✓ `horizon` | `gap` (you compute it) | ✓ `fh` | ✓ `forecast_horizon` | n/a | n/a |
| Splitters work in `cross_validate` / `GridSearchCV` | ✓ | ✓ | ✗ | n/a (own API) | n/a | n/a |
| Purging / embargo for overlapping labels | ✓ (fixed horizon) | ✗ | ✗ | ✗ | n/a | n/a |
| Shuffled-target test of a CV score | ✓ block or iid | ✓ `permutation_test_score` (iid) | ✗ | ✗ | ✗ | ~ exchangeability tests |
| Pre-flight leakage-suspicion gates | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Conformal intervals | ✓ (ACI from 2.6.0) | ✗ | ✓ | ✓ | ✗ | ✓ (incl. ACI) |
| DM / PT tests | ✓ | ✗ | ✗ | ✗ | ✓ statsmodels ≥ 0.15 | ✗ |
| SPA / MCS | SPA, computed by arch; no MCS | ✗ | ✗ | ✗ | ✓ arch | ✗ |
| Persistence-aware skill (MC-SS) | ✓ | ✗ | MASE only | MASE only | ✗ | ✗ |

Versions compared: scikit-learn 1.9.1, sktime 1.3.0, Darts 0.48.1, statsmodels 0.15.0, arch 9.0.0
and MAPIE 1.6.0, checked on 2026-12-08 by the
[external audit](https://github.com/brandon-behring/temporalcv/blob/main/docs/audits/2026-12-08/11_external_landscape.md#2-refreshed-feature-comparison-table),
which gives the source of each cell. For purged CV with label horizons that vary, see also
skfolio and purgedcv.

---

## Core Features

The blocks below continue from the Quick Start.

### Walk-Forward CV with Gap

```python
cv = WalkForwardCV(
    window_type="sliding",
    window_size=104,    # 2 years of weekly data
    horizon=2,          # 2-step ahead forecast
    test_size=1
)

for train, test in cv.split(lags):
    model = Ridge().fit(lags[train], y[train])
    predicted = model.predict(lags[test])
```

The `horizon` parameter sets the gap between the training and the test set, so a training target never reaches into the test period.

### Validation Gates

```python
from temporalcv import run_gates
from temporalcv.gates import gate_temporal_boundary

report = run_gates([
    gate_suspicious_improvement(model_metric=model_lags, baseline_metric=naive_lags, actuals=y),
    gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=2),
])
if report.status == "HALT":
    raise ValueError(report.summary())
```

A report HALTs when any of its gates does. The signal test can join it as `to_gate()`, which passes on signal. `gate_signal_verification`, which HALTs on signal and so would stop every model that works, is deprecated since 2.6.0 and is removed in 3.0.0.

### High-Persistence Metrics

When your series is "sticky" (ACF(1) > 0.9), standard MAE lies — predicting "same as yesterday" looks great but adds no value.

```python
from temporalcv.persistence import compute_move_threshold
from temporalcv.metrics import compute_naive_error, mase, mc_skill_score

train, test = np.arange(300), np.arange(301, 398)
predicted = Ridge().fit(lags[train], y[train]).predict(lags[test])

# Scale by the naive error of the training data
naive_mae = compute_naive_error(y[train])
print(f"MASE: {mase(predictions=predicted, actuals=y[test], naive_mae=naive_mae):.3f}")

# Skill on moves: pass changes, not levels, and a threshold from the training data
threshold = compute_move_threshold(np.diff(y[train]))
score = mc_skill_score(
    actuals=y[test] - naive[test], predictions=predicted - naive[test], threshold=threshold
)
print(f"MC-SS: {score:.3f}")
```

| Metric | What It Measures |
|--------|------------------|
| **MASE** | Error relative to naive forecast (scale-free) |
| **MC-SS** | Skill only when target moved |

MC-SS is not a proper score: a forecast scaled up beyond its best fit scores higher on it while its MAE gets worse. Report it beside MASE or MAE, never in their place, and do not select a model on it ([why, with an example](https://brandon-behring.github.io/temporalcv/api/persistence.html#mc-ss-is-not-a-proper-score)).

---

## Validation Pipeline

```mermaid
flowchart TD
    A[Data + Model] --> B[Walk-Forward CV, gap from the horizon]
    B --> C[Signal test: does the model carry signal?]
    C -->|no signal| D[Check features and horizon]
    C -->|signal| E[Improvement and boundary gates]
    E -->|HALT| F[Stop: look for a leak]
    E -->|WARN or PASS| G[Statistical tests against the naive forecast]
```

No status is clearance to deploy: a PASS says that one check found nothing.

---

## Common Leakage Patterns

Learn from these failure modes:

| Pattern | Example | Why It's Bad |
|---------|---------|--------------|
| Rolling stats on full series | `.rolling().mean()` without `.shift()` | Features encode future |
| No gap for h-step forecast | `horizon=0` when predicting 2 steps ahead | Lag features leak target |
| Threshold on full data | Regime boundary uses all data | Classification cheats |

See the [failure examples gallery](examples/) for detailed walkthroughs:
- [16: Rolling Stats Leak](examples/16_failure_rolling_stats.py)
- [17: Threshold Leak](examples/17_failure_threshold_leak.py)
- [19: Missing Gap](examples/19_failure_missing_gap.py)
- [20: KFold Trap](examples/20_failure_kfold.py) — walk-forward MAE is 47.8% higher than the KFold MAE for the same model

---

## Optional Dependencies

```bash
pip install temporalcv[benchmarks]   # M4/M5 benchmarks
pip install temporalcv[changepoint]  # PELT algorithm
pip install temporalcv[arch]         # spa_test, reality_check_test, pp_test, GARCH volatility
pip install temporalcv[dev]          # Testing, linting
pip install temporalcv[all]          # Everything
```

**Core**: numpy >= 1.22, scipy >= 1.7, scikit-learn >= 1.0, statsmodels >= 0.14, matplotlib >= 3.5  •  **Optional**: pandas >= 1.3 (`pip install temporalcv[pandas]`)

**Tested in CI**: Python 3.10 to 3.15 on Linux, 3.11 and 3.12 on Windows, 3.12 and 3.15 on macOS (Apple silicon), and the lowest declared dependency versions on Python 3.10; see the [support policy](https://brandon-behring.github.io/temporalcv/support.html)

---

## Documentation

| Resource | Description |
|----------|-------------|
| [Quickstart](https://brandon-behring.github.io/temporalcv/quickstart.html) | Get running in 5 minutes |
| [Leakage Tutorial](https://brandon-behring.github.io/temporalcv/tutorials/leakage_detection.html) | Deep dive on detection |
| [API Guides](https://brandon-behring.github.io/temporalcv/api/cv.html) | One page per module, starting with cross-validation |
| [Examples Gallery](https://brandon-behring.github.io/temporalcv/auto_examples/) | 21 examples, on synthetic data |

---

## Validation Evidence

| Test | Reference | Result |
|------|-----------|--------|
| DM statistic | R `forecast::dm.test()`, same data ([reference files](https://github.com/brandon-behring/temporalcv/tree/main/tests/cross_validation/r_reference)) | Release 2.5.0: agrees at h = 1 to 1e-14; for h > 1 the variance estimator differs, and so do the numbers. From 2.6.0: agrees to 1e-10 at h = 1, 2, 4 and 8 (the 270 rows of 288 where R's variance estimate is positive; `forecast` 9.1.0) |
| DM test size | 500 simulations of two equally accurate forecasts (n = 100, h = 1) | 24 of 500 rejected at the 5% level (4.8%); the test fails outside 2% to 10% ([test](https://github.com/brandon-behring/temporalcv/blob/main/tests/monte_carlo/test_dm_coverage.py)) |
| Conformal coverage | Synthetic AR(1) | 95% nominal |
| Benchmark | M4 Competition (4,773 series) | Historical: 94.7% of the series were scored before M4's official forecast origin ([record](https://github.com/brandon-behring/temporalcv/blob/main/docs/audits/2026-12-08/evidence/resolve/r4_m4_origins.out)). To be rerun |

See [Testing Strategy](https://brandon-behring.github.io/temporalcv/testing_strategy.html) for details.

---

## Citation

```bibtex
@software{temporalcv2025,
  author    = {Behring, Brandon},
  title     = {temporalcv: Temporal cross-validation with leakage protection},
  year      = {2025},
  publisher = {GitHub},
  url       = {https://github.com/brandon-behring/temporalcv}
}
```

---

## Ecosystem

Part of the **Rigorous AI Engineering** ecosystem:

| Project | Description |
|---------|-------------|
| **temporalcv** (this repo) | Temporal cross-validation with leakage checks |
| [ir-eval](https://github.com/brandon-behring/ir-eval) | Statistical retrieval evaluation with drift detection |
| [research-kb](https://github.com/brandon-behring/research-kb) | Graph-boosted semantic search for research literature |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

## License

MIT License — see [LICENSE](LICENSE)
