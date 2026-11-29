"""
Tests for EISFit_main: simulation, single-spectrum fit, fit statistics,
bootstrap refits, Arrhenius analysis and the electric modulus.
"""

import re

import numpy as np
import pytest
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from EISFitpython import EISFit_main as fit
from EISFitpython import circuit_main as Eqc


RQ = "(R1|Q1)"
RQ_TRUE = np.array([1.0e5, 2.0e-10, 0.85])
TWO_ARCS = "(R1|Q1)+(R2|Q2)"
TWO_ARCS_TRUE = np.array([5.0e4, 2.0e-10, 0.85, 2.0e5, 1.0e-8, 0.80])
WRONG = "(R1|C1)"                 # one ideal arc for a two-arc spectrum
WRONG_START = np.array([2.5e5, 1.0e-9])


# ------------------------------------------------------------------ simulation

def test_logf_gen_spans_the_range():
    f = fit.logf_gen(1.0e6, 1.0e-2, 9)
    assert len(f) == 9
    assert f[0] == pytest.approx(1.0e6) and f[-1] == pytest.approx(1.0e-2)
    assert np.allclose(np.diff(np.log10(f)), -1.0)


def test_predict_Z_returns_the_circuit_impedance(in_tmp, capsys):
    f, Z = fit.predict_Z(1.0e6, 1.0e-2, 50, [100.0, 1.0e-6], "(R1|C1)")
    capsys.readouterr()
    assert len(f) == len(Z) == 50
    assert np.allclose(Z, Eqc.compute_impedance([100.0, 1.0e-6], "(R1|C1)", f), rtol=1e-12)


# ------------------------------------------------------------------------- fit

def test_fit_recovers_known_parameters():
    f = np.logspace(6, -1, 57)
    Z = Eqc.compute_impedance(TWO_ARCS_TRUE, TWO_ARCS, f)       # no noise
    start = TWO_ARCS_TRUE * np.array([1.3, 0.7, 1.05, 0.8, 1.4, 0.95])
    stats_, popt, perror, corr = fit.EISFit(f, Z, start, TWO_ARCS, [], [], "M", "lm")
    assert np.allclose(popt, TWO_ARCS_TRUE, rtol=1e-5)
    assert stats_["chi2"] < 1e-12
    assert corr.shape == (6, 6) and np.allclose(np.diag(corr), 1.0)


def test_unknown_weighting_raises(rq_spectrum):
    f, Z = rq_spectrum
    with pytest.raises(ValueError):
        fit.EISFit(f, Z, RQ_TRUE, RQ, [], [], "X", "lm")


def test_eisfit_exposes_covariance(rq_spectrum):
    f, Z = rq_spectrum
    fit_stats, popt, perror, corr = fit.EISFit(f, Z, RQ_TRUE, RQ, [], [], "M", "lm")
    pcov = fit_stats["pcov"]
    assert pcov.shape == (3, 3)
    assert np.allclose(np.sqrt(np.diag(pcov)), perror)
    assert np.allclose(pcov / np.outer(perror, perror), corr)


# -------------------------------------------------------------- fit statistics

def _weighted_r_squared(f, Z, popt, circuit):
    y = np.hstack([Z.real, Z.imag])
    w = np.hstack([np.abs(Z), np.abs(Z)])
    model = Eqc.Z_curve_fit(circuit)(f, *popt)
    y_mean = np.sum(y / w**2) / np.sum(1 / w**2)
    return 1 - np.sum(((y - model) / w)**2) / np.sum(((y - y_mean) / w)**2)


def test_r_squared_uses_consistent_weights(two_arc_spectrum):
    f, Z = two_arc_spectrum
    stats_, popt, _, _ = fit.EISFit(f, Z, TWO_ARCS_TRUE, TWO_ARCS, [], [], "M", "lm")
    assert np.isclose(stats_["R_squared"], _weighted_r_squared(f, Z, popt, TWO_ARCS), rtol=1e-12)
    assert 0.999 < stats_["R_squared"] < 1.0


def test_r_squared_falls_for_a_wrong_model(two_arc_spectrum):
    f, Z = two_arc_spectrum
    good, _, _, _ = fit.EISFit(f, Z, TWO_ARCS_TRUE, TWO_ARCS, [], [], "M", "lm")
    wrong, _, _, _ = fit.EISFit(f, Z, WRONG_START, WRONG, [], [], "M", "lm")
    assert wrong["chi2"] > 100 * good["chi2"]
    assert wrong["R_squared"] < 0.99
    assert wrong["adj_R_squared"] < good["adj_R_squared"]


def test_r_squared_without_weights_is_the_classical_value(two_arc_spectrum):
    f, Z = two_arc_spectrum
    stats_, popt, _, _ = fit.EISFit(f, Z, TWO_ARCS_TRUE, TWO_ARCS, [], [], "U", "lm")
    y = np.hstack([Z.real, Z.imag])
    model = Eqc.Z_curve_fit(TWO_ARCS)(f, *popt)
    expected = 1 - np.sum((y - model)**2) / np.sum((y - y.mean())**2)
    assert np.isclose(stats_["R_squared"], expected, rtol=1e-12)


def test_aicc_follows_its_definition(two_arc_spectrum):
    f, Z = two_arc_spectrum
    stats_, popt, _, _ = fit.EISFit(f, Z, TWO_ARCS_TRUE, TWO_ARCS, [], [], "M", "lm")
    N, k = 2 * f.size, len(popt)
    expected = N * np.log(stats_["chi2"] / N) + 2 * k + 2 * k * (k + 1) / (N - k - 1)
    assert np.isclose(stats_["AICc"], expected, rtol=1e-12)


def test_aicc_prefers_the_correct_circuit(two_arc_spectrum):
    f, Z = two_arc_spectrum
    good, _, _, _ = fit.EISFit(f, Z, TWO_ARCS_TRUE, TWO_ARCS, [], [], "M", "lm")
    wrong, _, _, _ = fit.EISFit(f, Z, WRONG_START, WRONG, [], [], "M", "lm")
    assert good["AICc"] < wrong["AICc"] - 10


def test_fit_report_prints_the_statistics(two_arc_spectrum, capsys):
    f, Z = two_arc_spectrum
    popt, perror = fit.fit_report(f, Z, TWO_ARCS_TRUE, TWO_ARCS, [], [], "M", "lm", "No")
    out = capsys.readouterr().out
    assert "AICc:" in out
    assert "R-squared:" in out
    assert len(popt) == len(perror) == 6


def test_fit_report_can_return_the_covariance(two_arc_spectrum, capsys):
    f, Z = two_arc_spectrum
    popt, perror, pcov = fit.fit_report(f, Z, TWO_ARCS_TRUE, TWO_ARCS, [], [], "M", "lm", "No",
                                        return_cov=True)
    capsys.readouterr()
    assert pcov.shape == (6, 6)
    assert np.allclose(np.sqrt(np.diag(pcov)), perror)


# ------------------------------------------------------------ bootstrap refits

def test_bootstrap_shape_and_reproducibility(rq_spectrum):
    f, Z = rq_spectrum
    _, popt, _, _ = fit.EISFit(f, Z, RQ_TRUE, RQ, [], [], "M", "lm")
    a = fit.bootstrap_fit(f, Z, popt, RQ, [], [], "M", "lm", n_boot=40, seed=3)
    b = fit.bootstrap_fit(f, Z, popt, RQ, [], [], "M", "lm", n_boot=40, seed=3)
    c = fit.bootstrap_fit(f, Z, popt, RQ, [], [], "M", "lm", n_boot=40, seed=4)
    assert a.shape == (40, 3)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    # refits scatter around the fitted values
    assert np.allclose(np.nanmean(a, axis=0), popt, rtol=0.05)


@pytest.mark.parametrize("noise", ["gaussian", "residual"])
def test_bootstrap_matches_fit_standard_errors(rq_spectrum, noise):
    f, Z = rq_spectrum
    _, popt, perror, _ = fit.EISFit(f, Z, RQ_TRUE, RQ, [], [], "M", "lm")
    s = fit.bootstrap_fit(f, Z, popt, RQ, [], [], "M", "lm", n_boot=400, seed=1, noise=noise)
    ratio = np.nanstd(s, axis=0, ddof=1) / perror
    assert np.all((ratio > 0.6) & (ratio < 1.6)), ratio


def test_bootstrap_rejects_unknown_noise_model(rq_spectrum):
    f, Z = rq_spectrum
    with pytest.raises(ValueError):
        fit.bootstrap_fit(f, Z, RQ_TRUE, RQ, [], [], "M", "lm", n_boot=2, noise="other")


# ---------------------------------------------------------- Arrhenius analysis
#
# The regression is ln(sigma*T) = ln(a0) - Ea/(kB*T).

KB = 8.617333e-5      # eV/K
T_ROOM = 298.15       # K
FLOAT = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"


def _sigma(T, a0, Ea):
    return a0 / T * np.exp(-Ea / (KB * T))


def _values(text, start):
    line = next(line for line in text.splitlines() if line.startswith(start))
    return [float(x) for x in re.findall(FLOAT, line.split(":", 1)[1])]


@pytest.fixture()
def conductivities():
    """Seven conductivities between 413.15 and 473.15 K with 3 % scatter."""
    rng = np.random.default_rng(11)
    T = np.arange(140.0, 201.0, 10.0) + 273.15
    sigma = _sigma(T, 2.0e4, 0.60) * np.exp(0.03 * rng.standard_normal(T.size))
    return T, sigma


def _run_EA(T, sigma, capsys):
    fig, ax = plt.subplots()
    fit.EA(ax, T, sigma, {"marker": "o", "color": "k", "ls": "", "label": "test"})
    plt.close(fig)
    return capsys.readouterr().out


def test_activation_energy_of_exact_data(capsys):
    T = np.arange(140.0, 201.0, 10.0) + 273.15
    out = _run_EA(T, _sigma(T, 2.0e4, 0.60), capsys)
    assert _values(out, "Activation Energy")[0] == pytest.approx(0.60, abs=5e-5)
    assert _values(out, "Pre-exponential")[0] == pytest.approx(2.0e4, rel=1e-4)


def test_a0_error_is_absolute(conductivities, capsys):
    T, sigma = conductivities
    reg = stats.linregress(1000 / T, np.log(sigma * T))
    a0, a0_err = _values(_run_EA(T, sigma, capsys), "Pre-exponential")
    assert np.isclose(a0, np.exp(reg.intercept), rtol=1e-6)
    assert np.isclose(a0_err, np.exp(reg.intercept) * reg.intercept_stderr, rtol=1e-6)
    assert a0_err > 0.05 * a0     # an error of a few units on 20000 would be wrong


def test_room_temperature_conductivity_and_error(conductivities, capsys):
    T, sigma = conductivities
    x, y = 1000 / T, np.log(sigma * T)
    reg = stats.linregress(x, y)
    x0 = 1000 / T_ROOM
    expected = np.exp(reg.intercept + reg.slope * x0) / T_ROOM
    s = np.sqrt(np.sum((y - (reg.intercept + reg.slope * x)) ** 2) / (x.size - 2))
    rel_err = s * np.sqrt(1 / x.size + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))

    values = _values(_run_EA(T, sigma, capsys), "RT Conductivity")
    assert len(values) == 2, "the report must give the conductivity and its error"
    assert np.isclose(values[0], expected, rtol=1e-5)
    assert np.isclose(values[1], expected * rel_err, rtol=1e-2)


# ------------------------------------------------------------ electric modulus
#
# M* = j*omega*C0*Z*. For a resistor in parallel with a capacitor, M'' has a
# Debye peak at f = 1/(2*pi*R*C) with height C0/(2*C), and M' rises in a step
# from 0 to C0/C.

R_M, C_M = 1.0e6, 1.0e-11
DIAMETER, THICKNESS = 0.8, 0.21
C0 = 8.854e-14 * np.pi * (DIAMETER / 2) ** 2 / THICKNESS


@pytest.fixture()
def modulus_curves():
    f = np.logspace(1, 8, 701)
    Z = R_M / (1 + 1j * 2 * np.pi * f * R_M * C_M)
    names = ["real", "imaginary", "magnitude"]
    fig, axes = plt.subplots(3)
    fit.modulus_plot(list(axes), f, Z, {"marker": "", "color": "k"}, DIAMETER, THICKNESS,
                     plot_types=names)
    data = {name: ax.lines[0].get_ydata() for name, ax in zip(names, axes)}
    labels = {name: ax.get_ylabel() for name, ax in zip(names, axes)}
    plt.close(fig)
    return f, Z, data, labels


def test_imaginary_modulus_has_the_debye_peak(modulus_curves):
    f, Z, data, labels = modulus_curves
    peak = np.argmax(data["imaginary"])
    assert f[peak] == pytest.approx(1 / (2 * np.pi * R_M * C_M), rel=0.02)
    assert data["imaginary"][peak] == pytest.approx(C0 / (2 * C_M), rel=1e-3)
    assert np.all(data["imaginary"] > 0)
    assert r"M^{\prime\prime}" in labels["imaginary"]
    assert "-" not in labels["imaginary"]


def test_real_modulus_is_a_step(modulus_curves):
    f, Z, data, labels = modulus_curves
    assert np.all(np.diff(data["real"]) > 0)
    assert data["real"][-1] == pytest.approx(C0 / C_M, rel=1e-3)
    assert data["real"][0] < 1e-4 * C0 / C_M
    assert r"M^{\prime}" in labels["real"] and r"\prime\prime" not in labels["real"]


def test_modulus_equals_j_omega_c0_z(modulus_curves):
    f, Z, data, labels = modulus_curves
    M = 1j * 2 * np.pi * f * C0 * Z
    assert np.allclose(data["real"], M.real, rtol=1e-12)
    assert np.allclose(data["imaginary"], M.imag, rtol=1e-12)
    assert np.allclose(data["magnitude"], np.abs(M), rtol=1e-12)
