Glossary
========

This glossary defines key terms used throughout the temporalcv documentation,
including the Knowledge Tier system used to tag confidence levels in claims.

Knowledge Tiers
---------------

.. glossary::

   T1
      **Academically Validated** |---| Claims with full academic citations and
      peer-reviewed support. Apply directly; these are established statistical methods.

      *Examples*:

      - Diebold-Mariano test (Diebold & Mariano, 1995)
      - Harvey small-sample correction (Harvey et al., 1997)
      - HAC variance estimation (Newey & West, 1987)
      - Cross-fitting removes own-observation overfitting bias (Chernozhukov et al., 2018)

      *Action*: Trust and apply. These methods have strong theoretical foundations.

   T2
      **Empirical Finding** |---| Results validated through prior project work
      but lacking formal publication. May need adjustment for different domains.

      *Examples*:

      - 70th percentile threshold from prior forecasting work
      - 20% improvement suspicion threshold
      - Webb weights for < 13 clusters

      *Action*: Apply but monitor. Verify in your specific context.

   T3
      **Assumption Needing Justification** |---| Domain-specific choices that
      require explicit justification for your data. Document why the assumption
      holds.

      *Examples*:

      - 13-week volatility window
      - AR(1) process assumption for residuals
      - Minimum 30 samples for DM test

      *Action*: Question first. Run sensitivity analysis when possible.

.. |---| unicode:: U+2014
   :trim:

Statistical Terms
-----------------

.. glossary::

   HAC
      **Heteroskedasticity and Autocorrelation Consistent** variance estimation.
      Used in the DM test to account for serial correlation in forecast errors.
      The DM test uses the autocovariances up to lag ``h - 1``, each with weight one.
      When their sum is not positive it warns and uses Bartlett weights for that call.
      See :func:`temporalcv.long_run_covariance` and :func:`temporalcv.newey_west_se`.

   DM test
      **Diebold-Mariano test** for comparing predictive accuracy of two forecasts.
      Tests null hypothesis of equal predictive accuracy.
      See :func:`temporalcv.dm_test`. :term:`T1`

   PT test
      **Pesaran-Timmermann test** for directional forecast accuracy.
      Tests whether directional predictions are better than random.
      See :func:`temporalcv.pt_test`. :term:`T1`

   MC-SS
      **Move-Conditional Skill Score**. Measures forecast skill only during
      periods when the target variable moves beyond a threshold. Essential for
      high-persistence series where persistence baselines inflate apparent skill.
      See :func:`temporalcv.persistence.compute_move_conditional_metrics`. :term:`T2`

Cross-Validation Terms
----------------------

.. glossary::

   walk-forward CV
      Time-series cross-validation where training data always precedes test data.
      Can use expanding (all prior data) or sliding (fixed window) approach.
      See :class:`temporalcv.WalkForwardCV`.

   cross-fitting
      Double ML-style folds in which each observation is predicted by a model that
      did not see it. This removes own-observation (overfitting) bias; it does not
      remove regularization bias, which Double ML handles with a Neyman-orthogonal
      score. temporalcv's folds are forward-only, so fold 0 receives no prediction.
      See :class:`temporalcv.CrossFitCV`. :term:`T1` for random folds of i.i.d.
      data; :term:`T2` for the forward-only adaptation.

   gap
      Number of samples skipped between training end and test start.
      Should be ``>= horizon`` to prevent information leakage in forecasting.

   leakage
      Information from the test period improperly entering the training process.
      Examples: future values in features, full-series normalization,
      threshold computation using test data.

Validation Terms
----------------

.. glossary::

   gate
      A validation check that returns PASS, WARN, HALT, or SKIP status.
      A gate judges one thing; no gate shows that a pipeline is free of leakage.
      See :mod:`temporalcv.gates`.

   HALT
      Gate status that asks for an explanation before proceeding: a limit was
      broken. From ``gate_signal_verification``, deprecated since 2.6.0, it
      means that the model has signal, which is expected of a model that works.

   WARN
      Gate status indicating potential issue. Pipeline may continue but
      results should be interpreted with caution.

   PASS
      Gate status indicating that the check found nothing. From
      ``predictive_signal_test(...).to_gate()`` it means that the model has
      signal; from the deprecated ``gate_signal_verification``, that it has none.

   SKIP
      Gate status indicating check was skipped due to insufficient data
      or inapplicable conditions.

Uncertainty Quantification
--------------------------

.. glossary::

   conformal prediction
      Distribution-free prediction intervals with finite-sample coverage
      guarantees. Uses calibration residuals to quantify uncertainty.
      See :class:`temporalcv.SplitConformalPredictor`. :term:`T1`

   wild bootstrap
      Bootstrap method for clustered data that preserves within-cluster
      correlation structure. Uses random weight multipliers.
      See :func:`temporalcv.inference.wild_cluster_bootstrap`. :term:`T1`

   coverage
      Proportion of test observations falling within prediction intervals.
      Target is typically 1 - alpha (e.g., 95% for alpha=0.05).

Regime Terms
------------

.. glossary::

   volatility regime
      Classification of periods as HIGH or LOW volatility based on
      rolling standard deviation relative to median. :term:`T3`
      See :func:`temporalcv.regimes.classify_volatility_regime`.

   direction regime
      Classification of periods as UP, DOWN, or FLAT based on
      returns exceeding threshold. :term:`T3`
      See :func:`temporalcv.regimes.classify_direction_regime`.
