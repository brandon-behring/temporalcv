.. _examples_gallery:

Examples Gallery
================

21 examples of temporalcv across domains and use cases. Each runs on synthetic
data shaped like its domain.

Core Concepts (00-05)
---------------------
Foundational examples introducing validation gates, walk-forward CV,
statistical tests, persistence metrics, and conformal prediction.

Production Workflows (06-10)
----------------------------
Complete pipelines: financial CV with purging,
nested CV for hyperparameter tuning, regime stratification, multi-horizon
comparison, and end-to-end deployment.

Domain-Specific (11-15)
-----------------------
Industry-tailored examples: web traffic with seasonality, IoT sensors
with anomalies, macro GDP forecasting, energy load prediction, and
cryptocurrency with regime shifts.

Failure Cases (16-20)
---------------------
Learn from common mistakes: each shows what goes wrong and how the
validation gates catch the issue before it corrupts your results.

.. note::

   All examples use synthetic data and require no external datasets. Example 02
   loads a monthly series of the M3 competition instead when the ``monash`` extra
   is installed and the data can be downloaded; this gallery is built without it. Run any example with
   ``python examples/XX_name.py``.
