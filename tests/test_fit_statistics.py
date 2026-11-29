"""
Tests for the goodness-of-fit statistics returned by EISFit.

Run from the repository root (with EISFitpython importable) via:

    pytest tests/test_fit_statistics.py -v

R-squared must be built from sums that carry the same weights, so that it
falls when the model is wrong. AICc must follow its definition and rank a
correct circuit above a wrong one.
"""

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

from EISFitpython import EISFit_main as fit
from EISFitpython import circuit_main as Eqc


GOOD = "(R1|Q1)+(R2|Q2)"
TRUE = np.array([5.0e4, 2.0e-10, 0.85, 2.0e5, 1.0e-8, 0.80])
WRONG = "(R1|C1)"                 # one ideal arc for a two-arc spectrum
WRONG_START = np.array([2.5e5, 1.0e-9])


@pytest.fixture()
def spectrum():
    rng = np.random.default_rng(7)
    f = np.logspace(6, -1, 57)
    Z = Eqc.compute_impedance(TRUE, GOOD, f)
    noise = 0.005 * np.abs(Z)
    Z = Z + noise * rng.standard_normal(f.size) + 1j * noise * rng.standard_normal(f.size)
    return f, Z


def _weighted_r_squared(f, Z, popt, circuit):
    y = np.hstack([Z.real, Z.imag])
    w = np.hstack([np.abs(Z), np.abs(Z)])
    model = Eqc.Z_curve_fit(circuit)(f, *popt)
    y_mean = np.sum(y / w**2) / np.sum(1 / w**2)
    return 1 - np.sum(((y - model) / w)**2) / np.sum(((y - y_mean) / w)**2)


def test_r_squared_uses_consistent_weights(spectrum):
    f, Z = spectrum
    stats, popt, _, _ = fit.EISFit(f, Z, TRUE, GOOD, [], [], "M", "lm")
    assert np.isclose(stats["R_squared"], _weighted_r_squared(f, Z, popt, GOOD), rtol=1e-12)
    assert 0.999 < stats["R_squared"] < 1.0


def test_r_squared_falls_for_a_wrong_model(spectrum):
    f, Z = spectrum
    good, _, _, _ = fit.EISFit(f, Z, TRUE, GOOD, [], [], "M", "lm")
    wrong, _, _, _ = fit.EISFit(f, Z, WRONG_START, WRONG, [], [], "M", "lm")
    assert wrong["chi2"] > 100 * good["chi2"]
    assert wrong["R_squared"] < 0.99
    assert wrong["adj_R_squared"] < good["adj_R_squared"]


def test_r_squared_without_weights_is_the_classical_value(spectrum):
    f, Z = spectrum
    stats, popt, _, _ = fit.EISFit(f, Z, TRUE, GOOD, [], [], "U", "lm")
    y = np.hstack([Z.real, Z.imag])
    model = Eqc.Z_curve_fit(GOOD)(f, *popt)
    expected = 1 - np.sum((y - model)**2) / np.sum((y - y.mean())**2)
    assert np.isclose(stats["R_squared"], expected, rtol=1e-12)


def test_aicc_follows_its_definition(spectrum):
    f, Z = spectrum
    stats, popt, _, _ = fit.EISFit(f, Z, TRUE, GOOD, [], [], "M", "lm")
    N, k = 2 * f.size, len(popt)
    expected = N * np.log(stats["chi2"] / N) + 2 * k + 2 * k * (k + 1) / (N - k - 1)
    assert np.isclose(stats["AICc"], expected, rtol=1e-12)


def test_aicc_prefers_the_correct_circuit(spectrum):
    f, Z = spectrum
    good, _, _, _ = fit.EISFit(f, Z, TRUE, GOOD, [], [], "M", "lm")
    wrong, _, _, _ = fit.EISFit(f, Z, WRONG_START, WRONG, [], [], "M", "lm")
    assert good["AICc"] < wrong["AICc"] - 10


def test_fit_report_prints_aicc(spectrum, capsys):
    f, Z = spectrum
    fit.fit_report(f, Z, TRUE, GOOD, [], [], "M", "lm", "No")
    out = capsys.readouterr().out
    assert "AICc:" in out
    assert "R-squared:" in out
