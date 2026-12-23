# Tests on persistent data: fixed-b critical values and the EWC estimator (#56)

Evidence for the change that adds the two recommendations of Lazarus, Lewis, Stock and Watson
(2018) to `temporalcv.hac`, as options. The audit of 2026-12-08 recorded the problem as C04
STAT-19 and decided in 16 D8 to change no default in 2.x.

## What changed

- **Release 2.5.0:** Newey-West with the bandwidth `floor(n ** (1/3))` (`"auto"`) or Andrews's
  plug-in, and normal critical values. On persistent data the estimate of the long-run variance
  is biased down, and the test rejects too often.
- **This branch:**
  - `bandwidth="llsw"`: `ceil(1.3 * sqrt(n)) - 1`, which is their truncation
    `S = ceil(1.3 * n ** (1/2))` (rule (3), rounded up as their footnote 3 says) in this
    library's convention, where lag `j` has weight `1 - j / (bandwidth + 1)`. It is computed in
    integers.
  - `HACResult.fixed_b_critical_value(alpha, alternative)` and
    `fixed_b_critical_value(b, alpha=, alternative=)`. They read Table I of Kiefer and
    Vogelsang (2005) at `b = (bandwidth + 1) / n` and interpolate linearly, as the paper
    recommends. The table holds the Bartlett kernel at b = 0.02, 0.04, ..., 1.0 and the 90,
    95, 97.5 and 99% points. Below b = 0.02 the interpolation starts from the normal value at
    b = 0.
  - `ewc_se(residuals, X=None, *, nu="llsw")` is their equation (10), with
    `nu = floor(0.4 * n ** (2/3))` (rule (4), rounded down). `EWCResult` gives the critical
    values and p-values of Student's t with `nu` degrees of freedom.

The table was copied from the text of the working paper (Cornell CAE 05-08, January 2005,
p. 24): `pdftotext -layout` of the PDF, parsed by a script, not retyped. Its notes say the
values at b = 1 are analytical (Abadir and Paruolo 2002). The others come from 50,000
replications with Brownian motions approximated by partial sums of 1,000 normal draws.

Each script prints, on its first line, the start of the SHA-256 of the `hac.py` it imported.
The outputs here come from the final `hac.py` of this change, after its review: the QR form
of the EWC sandwich and the review's other fixes left every figure unchanged to four decimals.
Run each from this folder, with the source tree on `PYTHONPATH`:

```bash
PYTHONPATH=<source tree> python fixed_b_table.py
PYTHONPATH=<source tree> python llsw_table1.py
PYTHONPATH=<source tree> python har_size.py
```

## 1. Kiefer and Vogelsang's table, reproduced with this library's estimator

`fixed_b_table.py` draws the t-statistic as the paper did: T = 1,000 i.i.d. N(0, 1) values,
100,000 draws, seed 56. The long-run variance is that of `newey_west_se` at the bandwidth
`bT - 1`. For speed the autocovariances come from an FFT, and for the first 200 draws at every
b they equal `newey_west_se`'s to a relative 2.5e-14.

For each b and each of the four points, the script prints:

- the simulated quantile (of |t|, by symmetry);
- the value `fixed_b_critical_value` returns;
- their difference over the two Monte Carlo errors combined. At b = 1 the table's values are
  analytical, and the difference is divided by the simulation's error alone.

| Grid | Cells | Largest \|z\| | \|z\| > 2 | Mean z |
|---|---|---|---|---|
| b = 0.02, ..., 1.0 (the table) | 200 | 2.02 | 1 | −0.66 |
| b = 0.01, 0.03, ..., 0.99 (the interpolation) | 200 | 1.94 | 0 | −0.55 |

At b = 1 the simulation gives 2.739, 3.772, 4.775 and 6.099, where the analytical values are
2.740, 3.764, 4.771 and 6.090. The table's simulated values have standard errors of 0.0086 to
0.0179 at the smallest b, and at most 0.0212, 0.0273, 0.0424 and 0.0685 at the four points
(the first grid's figures). The simulation lies below them by 0.6 standard errors on average.
The same offset appears in the second grid, whose draws are independent of the first's. It
does not appear at b = 1, where the table has no simulation error. The paper's 50,000 draws are
presumably shared by all b, so one error of theirs moves a whole column. The library keeps the
published values, as #56 asks.

## 2. Rows 1 to 3 of Table 1 of Lazarus et al. (2018)

`llsw_table1.py` uses the paper's regression design. It has T = 200, an intercept and one
stochastic regressor, with the regressor and the error independent Gaussian AR(1) series with
coefficient `sqrt(rho)`. The test is of the slope, with the unrestricted estimator, 50,000
replications and seed 56:

| Test | rho = 0.3 here / paper | rho = 0.5 | rho = 0.7 |
|---|---|---|---|
| 2: `bandwidth="llsw"` (18), fixed-b (2.221) | 0.0662 / 0.067 | 0.0794 / 0.079 | 0.1083 / 0.108 |
| 3: `ewc_se` (nu = 13), t(13) (2.160) | 0.0616 / 0.062 | 0.0720 / 0.071 | 0.0940 / 0.097 |
| 1, bandwidth 5 (the library's default at T = 200), normal | 0.0884 / 0.088 | 0.1163 / 0.114 | 0.1782 / 0.180 |
| 1, bandwidth 4 (S = ceil(0.75 T^(1/3)) = 5), normal | 0.0896 / 0.088 | 0.1226 / 0.114 | 0.1926 / 0.180 |

Rows 2 and 3, the methods of this change, are within 1.64 standard errors of the published
rates. Row 1 is the paper's baseline. It is matched at bandwidth 5 (|z| ≤ 1.12) and not at the
bandwidth 4 that the paper's stated rule gives (z = +4.21 and +5.11). Which rounding the paper's
code used is not settled here, and row 1 is not a method of this change.

## 3. The size of a test of a mean

`har_size.py` uses the design of the Known issues row: a two-sided test at a nominal 5% of the
mean of a stationary Gaussian AR(1) series. It runs 10,000 series per cell with seed 56; the
standard error at 0.05 is 0.0022.

| rho | n | A: default, normal | B: `"llsw"`, normal | C: `"llsw"`, fixed-b | D: EWC, t(nu) |
|---|---|---|---|---|---|
| 0.0 | 100 | 0.0610 | 0.0873 | 0.0451 | 0.0465 |
| 0.0 | 500 | 0.0516 | 0.0646 | 0.0465 | 0.0467 |
| 0.0 | 1,000 | 0.0536 | 0.0623 | 0.0501 | 0.0492 |
| 0.6 | 100 | 0.1473 | 0.1303 | 0.0811 | 0.0605 |
| 0.6 | 500 | 0.0951 | 0.0797 | 0.0599 | 0.0546 |
| 0.6 | 1,000 | 0.0788 | 0.0684 | 0.0543 | 0.0513 |
| 0.9 | 100 | 0.4141 | 0.2869 | 0.2132 | 0.1787 |
| 0.9 | 500 | 0.2712 | 0.1337 | 0.1043 | 0.1131 |
| 0.9 | 1,000 | 0.2247 | 0.1076 | 0.0881 | 0.0970 |

- Column A is the Known issues row. On 2,000 series it read 15.0%, 8.6% and 7.6% at rho = 0.6.
- Column B shows that the larger bandwidth alone over-rejects even on independent data. The
  fixed-b critical value is half of the method.
- **The acceptance line of the roadmap (14_roadmap.md, the #56 row) is not met.** It asks for
  "size within 2 s.e. of nominal at ρ = 0.9, n = 500 on G04 §2.7's design". Both tests reject
  in 10–11% of samples there. G04 §2.7's own prototypes reported "10% and 9%" at that point
  (16_cross_audit_synthesis.md, §6). Lazarus et al. designed their rules for persistence up to
  rho = 0.7, and within that range both tests come close to the nominal level: at rho = 0.6
  with 500 rows, 0.0599 and 0.0546. The owner decides whether the acceptance line changes or
  the work continues.

`dm_test` does not use these estimators yet. STAT-19 recommends offering EWC as one of its
`variance_method` options as a second step: #204.
