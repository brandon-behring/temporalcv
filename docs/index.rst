temporalcv Documentation
========================

**Temporal cross-validation with leakage protection for time-series ML.**

temporalcv provides rigorous validation tools for time-series forecasting, including:

- **Validation gates** for implausible results, short gaps and models without signal
- **Walk-forward cross-validation** with gap enforcement
- **Statistical tests** (Diebold-Mariano, Pesaran-Timmermann)
- **High-persistence handling** (MC-SS, move thresholds)
- **Regime classification** (volatility, direction)
- **Conformal prediction** intervals with coverage guarantees
- **Time-series-aware bagging** with bootstrap strategies

Quick Example
-------------

.. code-block:: python

   from temporalcv import run_gates
   from temporalcv.gates import gate_suspicious_improvement, gate_temporal_boundary

   # Stop when the result is too good to be true, or the gap is too short
   report = run_gates([
       gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y),
       gate_temporal_boundary(train_end_idx=train_end_idx, test_start_idx=test_start_idx, horizon=1),
   ])
   if report.status == "HALT":
       raise ValueError(report.summary())

   # Move-conditional metrics for high-persistence series
   from temporalcv.persistence import compute_move_threshold, compute_move_conditional_metrics
   threshold = compute_move_threshold(train_actuals)  # From training only!
   mc = compute_move_conditional_metrics(predictions=predictions, actuals=actuals, threshold=threshold)
   print(f"MC-SS: {mc.skill_score:.3f}")

Installation
------------

.. code-block:: bash

   pip install temporalcv

   # With the plots of temporalcv.viz (matplotlib leaves the core dependencies in 3.0.0)
   pip install temporalcv[viz]

   # With all optional dependencies
   pip install temporalcv[all]

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   quickstart
   known_issues
   support
   guide/why_time_series_is_different
   guide/common_pitfalls
   guide/algorithm_decision_tree

.. toctree::
   :maxdepth: 2
   :caption: Examples Gallery

   auto_examples/index

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: API Guides

   api/gates
   api/guardrails
   api/cv
   api/cv_financial
   api/statistical_tests
   api/stationarity
   api/lag_selection
   api/conformal
   api/persistence
   api/regimes
   api/bagging
   api/diagnostics
   api/changepoint
   api/inference
   api/hac
   api/validators
   api/simulators
   api/metrics
   api/benchmarks
   api/compare
   api/viz

.. toctree::
   :maxdepth: 1
   :caption: Reference

   glossary
   knowledge/mathematical_foundations
   knowledge/assumptions
   knowledge/notation
   testing_strategy
   validation_evidence
   provenance

.. toctree::
   :maxdepth: 1
   :caption: Model Cards

   model_cards/README
   model_cards/walk_forward_cv
   model_cards/predictive_signal_test

.. toctree::
   :maxdepth: 1
   :caption: Benchmarks

   benchmarks
   benchmarks/methodology
   benchmarks/reproduce

.. toctree::
   :maxdepth: 1
   :caption: Help

   troubleshooting

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
