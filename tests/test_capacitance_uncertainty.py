"""
Tests for the uncertainty of the effective capacitance.

Run from the repository root (with EISFitpython importable) via:

    pytest tests/test_capacitance_uncertainty.py -v

The effective capacitance of an R|Q branch, C = (Q R^(1-n))^(1/n), depends on
three fitted parameters whose errors are strongly correlated. The tests check
that

  1. EISFit exposes the covariance matrix of the fit,
  2. bootstrap_fit is reproducible and returns one parameter set per refit,
  3. the first-order (covariance) estimate in C_eff equals the analytical
     propagation formula,
  4. the bootstrap and the covariance estimate agree with each other, and
  5. C_eff reports no error at all when neither estimate is requested.
"""

import os

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

from EISFitpython import EISFit_main as fit
from EISFitpython import EIS_Batchfit as ebf
from EISFitpython import circuit_main as Eqc


CIRCUIT = "(R1|Q1)"
TRUE = np.array([1.0e5, 2.0e-10, 0.85])


@pytest.fixture()
def spectrum():
    """Synthetic R|Q arc with 0.5 % modulus-proportional noise."""
    rng = np.random.default_rng(12345)
    f = np.logspace(6, 1, 41)
    Z = Eqc.compute_impedance(TRUE, CIRCUIT, f)
    noise = 0.005 * np.abs(Z)
    Z = Z + noise * rng.standard_normal(f.size) + 1j * noise * rng.standard_normal(f.size)
    return f, Z


@pytest.fixture()
def in_tmp(tmp_path):
    """C_eff writes a report into the working directory; keep it out of the repo."""
    old = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(old)


def _capacitance(R, Q, n):
    return (Q * R ** (1 - n)) ** (1 / n)


def test_eisfit_exposes_covariance(spectrum):
    f, Z = spectrum
    fit_stats, popt, perror, corr = fit.EISFit(f, Z, TRUE, CIRCUIT, [], [], "M", "lm")
    pcov = fit_stats["pcov"]
    assert pcov.shape == (3, 3)
    assert np.allclose(np.sqrt(np.diag(pcov)), perror)
    assert np.allclose(pcov / np.outer(perror, perror), corr)


def test_bootstrap_shape_and_reproducibility(spectrum):
    f, Z = spectrum
    _, popt, _, _ = fit.EISFit(f, Z, TRUE, CIRCUIT, [], [], "M", "lm")
    a = fit.bootstrap_fit(f, Z, popt, CIRCUIT, [], [], "M", "lm", n_boot=40, seed=3)
    b = fit.bootstrap_fit(f, Z, popt, CIRCUIT, [], [], "M", "lm", n_boot=40, seed=3)
    c = fit.bootstrap_fit(f, Z, popt, CIRCUIT, [], [], "M", "lm", n_boot=40, seed=4)
    assert a.shape == (40, 3)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    # refits scatter around the fitted values
    assert np.allclose(np.nanmean(a, axis=0), popt, rtol=0.05)


@pytest.mark.parametrize("noise", ["gaussian", "residual"])
def test_bootstrap_matches_fit_standard_errors(spectrum, noise):
    f, Z = spectrum
    _, popt, perror, _ = fit.EISFit(f, Z, TRUE, CIRCUIT, [], [], "M", "lm")
    s = fit.bootstrap_fit(f, Z, popt, CIRCUIT, [], [], "M", "lm",
                          n_boot=400, seed=1, noise=noise)
    ratio = np.nanstd(s, axis=0, ddof=1) / perror
    assert np.all((ratio > 0.6) & (ratio < 1.6)), ratio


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


def test_bootstrap_and_covariance_estimates_agree(spectrum, in_tmp):
    f, Z = spectrum
    fit_stats, popt, perror, _ = fit.EISFit(f, Z, TRUE, CIRCUIT, [], [], "M", "lm")
    s = fit.bootstrap_fit(f, Z, popt, CIRCUIT, [], [], "M", "lm", n_boot=400, seed=2)

    args = ([popt[0]], [perror[0]], [popt[1]], [perror[1]], [popt[2]], [perror[2]], [25])
    (_, err_boot), = ebf.C_eff(*args, boot=[(s[:, 0], s[:, 1], s[:, 2])])
    (_, err_cov), = ebf.C_eff(*args, cov=[fit_stats["pcov"]])

    assert np.isfinite(err_boot[0]) and np.isfinite(err_cov[0])
    assert 0.6 < err_boot[0] / err_cov[0] < 1.6


def test_no_error_without_boot_or_cov(in_tmp):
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
