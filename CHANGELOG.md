# Changelog

All notable changes to EISFitpython are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/).

## [0.6.0] - 2026-11-29

### Fixed
- **Uncertainty of the effective capacitance.** `C_eff` added the relative
  standard errors of `Q`, `n` and `R`. This ignores how strongly each parameter
  acts on `C` and that the three are correlated, and it overestimated the
  uncertainty many times over. `C_eff` now offers three methods, selected with
  `error`: `"bootstrap"` (refits passed as `boot=`), `"covariance"` (covariance
  matrices passed as `cov=`) and `"standard"` (first-order propagation for
  independent parameters). Without a method, no error is reported.
- **R-squared.** The residual sum of squares was weighted but the total sum of
  squares was not, so R-squared and adjusted R-squared were 1.000000 for any
  weighted fit. Both sums now use the same weights.
- **Arrhenius analysis.** The error of the pre-exponential factor was printed
  as `exp(intercept_stderr)`, a factor near 1, in place of the standard error
  `a0 * intercept_stderr`. Celsius is now converted to Kelvin with 273.15
  (was 273) and room temperature is 298.15 K (was 298), which shifts the
  activation energies by about +0.0005 eV.
- **Electric modulus plot.** The real and imaginary parts were exchanged: the
  curve labelled `-M''` was `M'` and the curve labelled `M'` was `M''`.
  `modulus_plot` now uses `M* = j*omega*C0*Z*` and labels the imaginary part
  `M''`. The magnitude was already correct.
- **Nested circuits.** The circuit parser split a circuit string at every `+`
  before it looked at the parentheses. A series branch inside a parallel group,
  for example `R1|(R2+R3)` or the Randles circuit `R0+(Q1|(R1+W1))`, was
  evaluated as a different circuit without any error. The parser now splits
  only at operators outside parentheses. Circuits without a `+` inside
  parentheses, such as `(R1|Q1)+(R2|Q2)+Q3`, are unchanged. Unbalanced
  parentheses and unknown elements raise a `ValueError`.
- **Errors in the global-local fit are no longer hidden.** `Single_chi`
  returned an array of zeros when the impedance calculation failed, so the
  optimizer finished and the fit looked successful. `Single_chi_report` caught
  every exception and returned `None` values. Both now raise the error.
- **Length of local parameter lists.** A list whose length was not the number
  of datasets was silently used as a global parameter with its first value. A
  list must now hold one value per dataset or a single value; any other length
  raises a `ValueError`.
- **Legend of the stacked Nyquist plot.** `Nyq_stack_plot` wrote the supplied
  Celsius values with the unit K (`140K` for 140 °C). It now takes Celsius,
  like `Batch_fit`, and labels the curves in Kelvin (`413K`). Scripts that
  passed Kelvin values to this function must pass Celsius now.

### Added
- The Arrhenius report gives the standard error of the room-temperature
  conductivity, taken from the regression line.
- **AICc.** `EISFit` returns the corrected Akaike information criterion as
  `fit_stats["AICc"]`, and the fit reports print it.
- `EISFit_main.bootstrap_fit`, `EIS_Batchfit.Batch_bootstrap` and
  `singlechi.Single_chi_bootstrap`: refits of synthetic spectra that return the
  distribution of the fitted parameters.
- The covariance matrix of a fit is available as `fit_stats["pcov"]` from
  `EISFit`, and through `return_cov=True` in `fit_report`, `Batch_fit` and
  `Single_chi_report`.

### Changed
- The test suite has one file per module (`test_circuit_main.py`,
  `test_data_extraction.py`, `test_EISFit_main.py`, `test_EIS_Batchfit.py`,
  `test_singlechi.py`) and `test_examples.py`, which repeats the fits of
  Examples 2 to 4 and compares them with the stored reports. Run it with
  `python -m pytest tests`.
- The README is shorter and the documentation is rewritten in short, plain
  sentences. The theoretical background is now a page of the documentation.
- Examples 3 and 4 select the method for the capacitance uncertainty with one
  variable (`error_method`); the default is 1000 bootstrap refits.

## [0.5.0] - 2026-06-13

Backward-compatible minor release. Two correctness fixes for the global-local
(single chi-square) workflow, plus a proper installable package definition.

### Fixed
- **`split_array` is now robust.** The previous implementation split a stacked
  multi-temperature spectrum using exact float equality (`freq == split_freq`)
  and assumed every dataset started at the global maximum frequency. Datasets
  with slightly different maximum frequencies, floating-point noise, or unequal
  lengths were silently mis-split (often merged into one). It now detects each
  dataset by sweep-reset (the frequency reversing direction), which is robust to
  float noise and to datasets that do not share an identical maximum frequency.
- **W/F/G/H parameters are now labeled correctly in the global-local report.**
  `format_circuit_output` and the validation loop in `flatten_params` previously
  only handled R/L/C and Q. Warburg/Gerischer elements fell through without
  advancing the parameter index, so every parameter printed *after* them was
  misaligned in the report table. A single `ELEMENT_PARAM_COUNT` table now drives
  both parameter counting and labeling for all element types.

### Added
- `split_array(..., lengths=...)`: opt-in exact split by explicit per-dataset
  point counts; bypasses all heuristics and raises `ValueError` on a mismatch.
- `stack_NEISYS_files(..., return_lengths=True)`: also returns per-file point
  counts, which can be passed straight to `split_array(..., lengths=...)` for an
  exact, heuristic-free split.
- `pyproject.toml`: the project is once again pip-installable (sdist + wheel).
  The importable package `EISFitpython` is built from the `modules/` directory.
- `tests/test_eisfit_patches.py`: regression tests locking in the golden split
  (new == old partition on clean data) and the new behavior.

### Changed
- `split_freq` in `split_array` is now a fallback (matched with `np.isclose`)
  used only when no sweep reset is detected; it emits a `RuntimeWarning`
  suggesting `lengths=`. Existing calls keep working unchanged.

### Compatibility notes
- All public signatures only **gained optional keyword arguments**; every
  existing call site keeps working.
- R/C/L/Q report labels are byte-identical to before.
- For well-formed descending sweeps that reset at the same maximum frequency,
  `split_array` returns the **same partition** as previous releases.
- **Honest behavior change:** `split_array` now produces *different* (now-correct)
  results for inputs the old code mishandled — datasets with different maximum
  frequencies, and ascending sweeps. Pinned users on older releases are
  unaffected; this only matters on upgrade.
- **Known caveat (preserved):** the length "validation" inside `flatten_params`
  remains lenient by original design — an iterable whose length differs from
  `N_sub` is treated as a global parameter rather than rejected. Only the W/F/G/H
  index desync was fixed here.
