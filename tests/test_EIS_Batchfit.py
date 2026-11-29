"""
Tests for EIS_Batchfit: batch fit, bootstrap of a batch, conductivity and
Arrhenius report, effective capacitance and the stacked Nyquist plot.

The effective capacitance of an R|Q branch, C = (Q R^(1-n))^(1/n), depends on
three fitted parameters whose errors are strongly correlated. C_eff offers
three error methods (bootstrap, covariance, standard); each is checked here.
"""

import glob
import os
import re

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from EISFitpython import EISFit_main as fit
from EISFitpython import EIS_Batchfit as ebf
from EISFitpython import circuit_main as Eqc


RQ = "(R1|Q1)"
RQ_TRUE = np.array([1.0e5, 2.0e-10, 0.85])
CIRCUIT = "(R1|Q1)+(R2|Q2)+Q3"
START = [1.8e6, 1.3e-11, 0.9, 8.2e6, 1.3e-9, 0.9, 5.7e-7, 0.6]
KB = 8.617333e-5      # eV/K


def _capacitance(R, Q, n):
    return (Q * R ** (1 - n)) ** (1 / n)


# ------------------------------------------------------------------- batch fit

@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    """Batch fit of the first two measured spectra of the example series."""
    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "EIS_Data")
    files = sorted(glob.glob(os.path.join(data, "Example-3-4", "*.txt")))[:2]
    old = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("batch"))
    try:
        params, errors, cov = ebf.Batch_fit(files, START, CIRCUIT, np.array([140, 150]), [], [],
                                            "M", "lm", return_cov=True)
        boot = ebf.Batch_bootstrap(files, params, CIRCUIT, [], [], "M", "lm", n_boot=6, seed=0)
        again = ebf.Batch_bootstrap(files, params, CIRCUIT, [], [], "M", "lm", n_boot=6, seed=0)
        plt.close("all")
    finally:
        os.chdir(old)
    return files, params, errors, cov, boot, again


def test_batch_fit_returns_one_row_per_file(batch):
    files, params, errors, cov, boot, again = batch
    assert params.shape == (2, 8) and errors.shape == (2, 8)
    assert cov.shape == (2, 8, 8)
    for i in range(2):
        assert np.allclose(np.sqrt(np.diag(cov[i])), errors[i])
    assert np.all(params > 0)
    # the bulk and grain-boundary resistances fall from 140 to 150 degrees Celsius
    assert params[1, 0] < params[0, 0] and params[1, 3] < params[0, 3]


def test_batch_fit_matches_a_single_fit(batch):
    files, params, errors, cov, boot, again = batch
    from EISFitpython import data_extraction as dt
    f, Z = dt.readNEISYS(files[0])
    _, popt, perror, _ = fit.EISFit(f, Z, START, CIRCUIT, [], [], "M", "lm")
    assert np.allclose(params[0], popt, rtol=1e-8)
    assert np.allclose(errors[0], perror, rtol=1e-6)


def test_batch_bootstrap_shape_and_reproducibility(batch):
    files, params, errors, cov, boot, again = batch
    assert boot.shape == (6, 2, 8)
    assert np.array_equal(boot, again)
    assert np.allclose(np.nanmean(boot[:, :, 0], axis=0), params[:, 0], rtol=0.2)


# ----------------------------------------------- conductivity and Arrhenius plot

def _sigma(T, a0, Ea):
    return a0 / T * np.exp(-Ea / (KB * T))


def test_conductivity_and_kelvin_conversion(in_tmp, capsys):
    """Exact Arrhenius data must return the activation energy it was built with."""
    temp_c = np.arange(140.0, 201.0, 10.0)
    diameter, thickness = 0.8, 0.21
    area = np.pi * (diameter / 2) ** 2
    sigma_true = _sigma(temp_c + 273.15, 5.0e6, 0.85)
    R = thickness / (area * sigma_true)

    conductivities, errors = ebf.plot_arrhenius([R], [0.01 * R], temp_c, diameter, thickness,
                                                labels=["Total"])
    plt.close("all")
    capsys.readouterr()
    assert np.allclose(conductivities[0], sigma_true, rtol=1e-12)     # sigma = l / (R A)
    assert np.all(errors[0] > 0)

    report = open("Arrhenius_Analysis_Report.txt", encoding="utf-8").read()
    line = next(l for l in report.splitlines() if l.startswith("Activation Energy"))
    Ea = float(re.findall(r"\d+\.\d+", line)[0])
    assert Ea == pytest.approx(0.85, abs=5e-5)
    assert "413.15" in report


# -------------------------------------------------------- effective capacitance

def test_covariance_estimate_equals_analytical_formula(in_tmp):
    R, Q, n = 2.0e4, 1.5e-10, 0.8
    sd = np.array([2.0e3, 8.0e-11, 0.035])
    corr = np.array([[1.0, 0.93, -0.93],
                     [0.93, 1.0, -0.999],
                     [-0.93, -0.999, 1.0]])
    cov = corr * np.outer(sd, sd)

    # numerical gradient of C with respect to (R, Q, n)
    p = np.array([R, Q, n])
    grad = np.empty(3)
    for i in range(3):
        h = 1e-6 * p[i]
        up, dn = p.copy(), p.copy()
        up[i] += h
        dn[i] -= h
        grad[i] = (_capacitance(*up) - _capacitance(*dn)) / (2 * h)
    expected = np.sqrt(grad @ cov @ grad)

    (C, C_err), = ebf.C_eff([R], [sd[0]], [Q], [sd[1]], [n], [sd[2]], [200],
                            labels=["Bulk"], cov=[cov])
    assert np.isclose(C[0], _capacitance(R, Q, n))
    assert np.isclose(C_err[0], expected, rtol=1e-5)

    # the correlated estimate is far below a plain sum of relative errors
    linear_sum = C[0] * np.sum(sd / p)
    assert C_err[0] < 0.2 * linear_sum


def test_bootstrap_and_covariance_estimates_agree(rq_spectrum, in_tmp):
    f, Z = rq_spectrum
    fit_stats, popt, perror, _ = fit.EISFit(f, Z, RQ_TRUE, RQ, [], [], "M", "lm")
    s = fit.bootstrap_fit(f, Z, popt, RQ, [], [], "M", "lm", n_boot=400, seed=2)

    args = ([popt[0]], [perror[0]], [popt[1]], [perror[1]], [popt[2]], [perror[2]], [25])
    (_, err_boot), = ebf.C_eff(*args, boot=[(s[:, 0], s[:, 1], s[:, 2])])
    (_, err_cov), = ebf.C_eff(*args, cov=[fit_stats["pcov"]])

    assert np.isfinite(err_boot[0]) and np.isfinite(err_cov[0])
    assert 0.6 < err_boot[0] / err_cov[0] < 1.6


def test_no_error_without_a_method(in_tmp):
    (C, C_err), = ebf.C_eff([2.0e4], [2.0e3], [1.5e-10], [8.0e-11], [0.8], [0.035], [200])
    assert np.isfinite(C[0])
    assert np.isnan(C_err[0])


def test_standard_estimate(in_tmp):
    """First-order propagation with the parameters treated as independent."""
    R, Q, n = 22461.417, 1.4910809e-10, 0.79481669
    sR, sQ, sn = 2180.46, 8.48384e-11, 0.0354349
    C = _capacitance(R, Q, n)
    expected = C * np.sqrt((sQ / (n * Q)) ** 2
                           + ((1 - n) * sR / (n * R)) ** 2
                           + (np.log(Q * R) * sn / n ** 2) ** 2)

    (C_out, C_err), = ebf.C_eff([R], [sR], [Q], [sQ], [n], [sn], [200], error='standard')
    assert np.isclose(C_out[0], C)
    assert np.isclose(C_err[0], expected, rtol=1e-12)
    assert np.isclose(100 * C_err[0] / C, 100.65, atol=0.01)


def test_error_method_selection(in_tmp):
    """The error argument selects one method, whatever else is passed."""
    R, Q, n = 2.0e4, 1.5e-10, 0.8
    # small errors, so that normally distributed samples stay in the linear range
    sd = np.array([2.0e2, 8.0e-12, 0.0035])
    corr = np.array([[1.0, 0.93, -0.93],
                     [0.93, 1.0, -0.999],
                     [-0.93, -0.999, 1.0]])
    cov = corr * np.outer(sd, sd)
    rng = np.random.default_rng(1)
    samples = rng.multivariate_normal([R, Q, n], cov, size=500)
    boot = [(samples[:, 0], samples[:, 1], samples[:, 2])]
    args = ([R], [sd[0]], [Q], [sd[1]], [n], [sd[2]], [200])

    (_, standard), = ebf.C_eff(*args, error='standard')
    (_, covariance), = ebf.C_eff(*args, error='covariance', cov=[cov])
    (_, bootstrap), = ebf.C_eff(*args, error='bootstrap', boot=boot)
    assert covariance[0] < 0.2 * standard[0]
    assert bootstrap[0] < 0.3 * standard[0]
    assert 0.5 < bootstrap[0] / covariance[0] < 2.0

    # with everything passed, error alone decides
    everything = dict(boot=boot, cov=[cov])
    assert ebf.C_eff(*args, error='standard', **everything)[0][1][0] == standard[0]
    assert ebf.C_eff(*args, error='covariance', **everything)[0][1][0] == covariance[0]
    assert ebf.C_eff(*args, error='bootstrap', **everything)[0][1][0] == bootstrap[0]

    # without error: bootstrap if refits are given, else covariance
    assert ebf.C_eff(*args, **everything)[0][1][0] == bootstrap[0]
    assert ebf.C_eff(*args, cov=[cov])[0][1][0] == covariance[0]

    # only the selected method appears in the report
    ebf.C_eff(*args, error='covariance', **everything)
    report = open('Effective_Capacitance_Values.txt', encoding='utf-8').read()
    assert 'covariance matrix' in report
    assert 'bootstrap' not in report and '95 % interval' not in report


def test_error_method_needs_its_input(in_tmp):
    args = ([2.0e4], [2.0e3], [1.5e-10], [8.0e-11], [0.8], [0.035], [200])
    with pytest.raises(ValueError):
        ebf.C_eff(*args, error='bootstrap')
    with pytest.raises(ValueError):
        ebf.C_eff(*args, error='covariance')
    with pytest.raises(ValueError):
        ebf.C_eff(*args, error='something else')


def test_global_parameters_broadcast_over_temperatures(in_tmp):
    """A shared (Q, n) pair combined with one resistance per temperature."""
    rng = np.random.default_rng(0)
    R = np.array([2.0e5, 1.0e5, 5.0e4])
    Q, n = 7.0e-11, 0.84
    Rs = R * (1 + 0.02 * rng.standard_normal((300, 3)))
    ns = n + 0.004 * rng.standard_normal(300)
    Qs = Q * np.exp(-16.0 * (ns - n))          # Q and n move in opposite directions
    (C, C_err), = ebf.C_eff([R], [0.02 * R], [Q], [0.07 * Q], [n], [0.004], [140, 150, 160],
                            boot=[(Rs, Qs, ns)])
    assert C.shape == (3,) and C_err.shape == (3,)
    assert np.all(np.isfinite(C_err)) and np.all(C_err / C < 0.05)


# --------------------------------------------------------- stacked Nyquist plot

def test_stacked_plot_labels_celsius_input_in_kelvin(data_dir, in_tmp, capsys):
    files = sorted(glob.glob(os.path.join(data_dir, "Example-3-4", "*.txt")))[:2]
    assert len(files) == 2
    ax = ebf.Nyq_stack_plot(files, np.array([140, 150]))
    labels = [line.get_label() for line in ax.lines]
    plt.close("all")
    capsys.readouterr()
    assert labels == ["413K", "423K"]
