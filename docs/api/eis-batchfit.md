# `EISFitpython.EIS_Batchfit`

Sequential fitting and derived analysis for multiple spectra.

```python
from EISFitpython import EIS_Batchfit as batch
```

These functions create plots and reports in the current working directory.

## `Batch_fit`

```python
Batch_fit(
    files,
    params,
    circuit,
    Temp,
    UB,
    LB,
    weight_mtd,
    method,
    single_chi="No",
    min_value=None,
    max_value=None,
    return_cov=False,
)
```

Fit each file sequentially with one circuit. The optimized parameters for a file
become the initial parameters for the next file.

| Parameter | Description |
|---|---|
| `files` | Ordered paths. `.txt` and `.csv` are supported. |
| `params` | Initial parameter vector for the first fit. |
| `circuit` | Equivalent-circuit string. |
| `Temp` | Temperatures in Celsius for generated `Data_<K>K` labels. |
| `UB`, `LB` | Upper and lower parameter bounds. |
| `weight_mtd` | `"M"`, `"P"`, or `"U"`. |
| `method` | SciPy curve-fit method. |
| `single_chi` | Forwarded to `fit_report`; normal batch use requires `"No"`. |
| `min_value`, `max_value` | Inclusive frequency bounds for the fitting interval. |

Returns `(all_params, all_fit_perror)` as NumPy arrays with one row per completed
file. Supply one temperature value for each file. With `return_cov=True` a third
array holds the covariance matrix of every fit, with shape
`(n_files, n_params, n_params)`.

For each `.txt` file the function supports both NEISYS and general three-column
text formats.

Outputs include a combined report, one fitted-data file and Nyquist SVG per dataset,
one stacked Bode SVG, printed results, and displayed figures.

## `Batch_bootstrap`

```python
Batch_bootstrap(
    files,
    fit_params,
    circuit,
    UB,
    LB,
    weight_mtd,
    method,
    n_boot=1000,
    seed=0,
    noise="gaussian",
    min_value=None,
    max_value=None,
)
```

Run `EISFit_main.bootstrap_fit` for every file, starting from the parameters that
`Batch_fit` returned for it. Use the same circuit, bounds, weighting, method and
frequency limits as in the `Batch_fit` call.

Returns an array of shape `(n_boot, n_files, n_params)`. `samples[:, i, j]` is the
distribution of parameter `j` for file `i`. A refit that does not converge is
stored as NaN. File `i` uses the random seed `seed + i`.

## `Nyq_stack_plot`

```python
Nyq_stack_plot(files, Temp)
```

Read multiple spectra and draw them on one consistently scaled Nyquist plot.
`Temp` holds the temperatures in Celsius, as in `Batch_fit`; the legend labels
show them in Kelvin (`<value + 273>K`).

Returns the Matplotlib axes, writes `Nyq_stackplot.svg`, and displays the figure.

## `plot_arrhenius`

```python
plot_arrhenius(
    R_values,
    R_err=None,
    temp=None,
    diameter=None,
    thickness=None,
    labels=None,
)
```

Convert resistance series to conductivity, run activation-energy analysis with
`EISFit_main.EA`, and save a plot and text report.

| Parameter | Description |
|---|---|
| `R_values` | One resistance array or a list of component arrays, in ohms. |
| `R_err` | Matching error array or list. For multiple components, pass a list with the same length. |
| `temp` | Measurement temperatures in Celsius; the function adds 273.15. |
| `diameter` | Sample diameter in centimetres. |
| `thickness` | Sample thickness in centimetres. |
| `labels` | One label or a list of component labels. |

Returns `(conductivities, conductivity_errors)`, both lists of NumPy-compatible
arrays. Writes `Arrhenius_plot.svg` and `Arrhenius_Analysis_Report.txt`, displays
the figure, and prints the captured report.

## `C_eff`

```python
C_eff(
    R_arrays,
    R_err_arrays,
    Q_arrays,
    Q_err_arrays,
    n_arrays,
    n_err_arrays,
    T,
    labels=None,
    error=None,
    boot=None,
    cov=None,
)
```

Calculate the effective capacitance `C = (Q * R**(1 - n))**(1 / n)` and its
uncertainty for multiple `R|Q` components.

Supply aligned component collections for resistance, CPE coefficient, exponent,
and their uncertainties. `T` is interpreted as Celsius for report labels.

The fitted `R`, `Q` and `n` of one branch are strongly correlated, so the
uncertainty of `C` depends on how this correlation is treated. Select one of
three methods with `error`:

| `error` | Needs | Reported error |
|---|---|---|
| `"bootstrap"` | `boot`: one `(R_samples, Q_samples, n_samples)` tuple per component, from `Batch_bootstrap` or `singlechi.Single_chi_bootstrap`. Arrays have shape `(n_boot, n_temperatures)`, or `(n_boot,)` for a parameter shared by all temperatures. | Standard deviation of `C` over the refits, plus the 2.5 to 97.5 percentile interval. |
| `"covariance"` | `cov`: one covariance array per component, ordered `(R, Q, n)`, with shape `(n_temperatures, 3, 3)` or `(3, 3)`. | First-order propagation `sqrt(g^T cov g)`, where `g` is the gradient of `C`. |
| `"standard"` | Only `R_err_arrays`, `Q_err_arrays` and `n_err_arrays`. | Standard first-order propagation for independent parameters: `C * sqrt((Q_err/(n*Q))**2 + ((1-n)*R_err/(n*R))**2 + (ln(Q*R)*n_err/n**2)**2)`. |

The standard method neglects the covariance terms. It overestimates the
uncertainty when `Q` and `n` are strongly correlated, which is the usual case
for a fitted CPE.

The report contains the selected method only. If `error` is not given,
`"bootstrap"` is used when `boot` is passed, else `"covariance"` when `cov` is
passed; otherwise no error is calculated and `C_err` is NaN.

Returns a list of `(C, C_err)` array tuples, writes
`Effective_Capacitance_Values.txt`, and prints the report.
