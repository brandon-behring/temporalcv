# Supported versions and platforms

This page states what temporalcv is tested on, and when support for a version ends. CI runs
the test suite on every pull request (`.github/workflows/ci.yml`); this page claims nothing that
CI does not run.

## Python and operating systems

| Python | Linux | Windows | macOS | Support ends |
|---|:-:|:-:|:-:|---|
| 3.10 | ✓ | | | at temporalcv 3.0.0 |
| 3.11 | ✓ | ✓ | | |
| 3.12 | ✓ | ✓ | ✓ | |
| 3.13 | ✓ | | | |
| 3.14 | ✓ | | | |
| 3.15 | ✓ | | ✓ | |

- Python 3.10 reached its end of life on 2026-10-01. The 2.x releases support it; 3.0.0 will
  require Python 3.11 (decision D4 of the 2026-12-08 audits), and pip on Python 3.10 then keeps
  installing the last 2.x release.
- A Python version joins the matrix once the dependencies publish wheels for it, and leaves it
  only at a major release of temporalcv.
- The macOS runner is Apple silicon (arm64). Intel macOS is not tested.

## Dependencies

| Package | Lowest version declared | Installed by the `floors` job |
|---|---|---|
| numpy | 1.22 | 1.22.0 |
| scipy | 1.7 | 1.7.2 |
| scikit-learn | 1.0 | 1.0.2 |
| statsmodels | 0.14 | 0.14.0 |
| matplotlib | 3.5 | 3.5.0 |

The `floors` job installs each dependency at the lowest version that its lower bound allows and
that has a wheel for Python 3.10, and runs the test suite there (pandas 2.0.3 comes in with
statsmodels). The other cells install the latest release of each that supports their Python
version. A nightly job installs the latest releases again and runs the suite on Python 3.11 and
3.12, and the notebooks on 3.11.

## Optional extras

| Extra | Brings | Needed by | Tested on |
|---|---|---|---|
| `arch` | arch 9.x | `spa_test`, `reality_check_test`, `pp_test`, and the GARCH fit of `compute_local_volatility(method="garch")` | every cell |
| `changepoint` | ruptures | `detect_changepoints_pelt` | Python 3.10 to 3.13: ruptures 1.1.10 has no wheel for 3.14 or 3.15, so those cells skip the PELT tests |
| `compare` | statsforecast | the adapters of `temporalcv.compare` | the doctest step, Python 3.10 to 3.14: statsforecast 2.1.1 has no wheel for 3.15, so that cell skips the adapter examples |

The wheel gaps above were checked on PyPI on 2026-12-24. A gap closes when the package publishes
the wheel, and the cell then installs the extra.
