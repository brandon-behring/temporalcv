# Provenance of the `myga-forecasting` citations

Several docstrings and pages cite `myga-forecasting` (versions v1 to v4) as the source of a threshold, a
principle or a bug pattern. These are the maintainer's earlier forecasting projects, from 2023 and 2024.
Their code, data, postmortems and analyses are **not public**, so no reader can inspect the evidence behind
these citations.

Read each such citation as a record of experience, not as evidence you can check. Where a claim also has a
public source or a test in this repository, that source is what supports it. The 2026-12-08 audits flagged
these citations (findings ECO-07 and LIT-11); each will be replaced by a public source or a script in this
repository, or removed.

## What is cited

| Claim | Where it is cited | Kind of evidence cited | Independent support |
|---|---|---|---|
| The 20% and 10% thresholds of the suspicious-improvement gate | `SPECIFICATION.md` §1.1 | A v2 postmortem | None; tagged [T3], a heuristic |
| The move threshold and MC-SS, the skill score on moves only (about 30% moves, 70% flat periods) | `persistence.py`; `SPECIFICATION.md`; `knowledge/mathematical_foundations.md` | A v2 phase analysis | None for the 30/70 split |
| Thresholds must come from training data only | `persistence.py` (BUG-003) | A v2 bug report | Holds by the definition of leakage; the gates test it |
| Volatility regimes are computed on changes, not levels | `regimes.py` (BUG-005) | A v2 bug report | None given |
| Signal verification by a shuffled target | `gates.py` | v2 validation | A permutation test; see the model card of `predictive_signal_test` for what signal means |
| External validation before internal metrics | `gates.py`; the model card of `predictive_signal_test` | v2 practice | None given |
| Regime-conditional evaluation | `gates.py` (`run_gates_stratified`); `tests/test_stratified_reports.py` | v4 | None given; see the Known issues page for `regimes="auto"` |
| Guardrail thresholds and horizon consistency | `guardrails.py` | Validation across the projects | None given |
| A two-week standard horizon for rates | `benchmarks/fred.py` | Research notes | None given |
| The leakage episodes and bug categories | `knowledge/episodes/`; `knowledge/leakage_audit_trail.md` | Postmortems of v1 to v3 | The patterns are standard; the episodes themselves cannot be checked |
| The episode documentation pattern | `HUB_RELATIONSHIP.md` | v4 | Not a claim about data |

The list covers the citations in the package and its user-facing documentation as of 2.4.1. Planning
records under `docs/plans/` cite the same projects for history; they make no claim about results.
