"""
Tests for the electric modulus plot.

Run from the repository root (with EISFitpython importable) via:

    pytest tests/test_modulus.py -v

The complex modulus is M* = j*omega*C0*Z*. For a resistor in parallel with a
capacitor, M'' has a Debye peak at f = 1/(2*pi*R*C) with height C0/(2*C),
and M' rises in a step from 0 to C0/C.
"""

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from EISFitpython import EISFit_main as fit


R, C = 1.0e6, 1.0e-11
DIAMETER, THICKNESS = 0.8, 0.21
C0 = 8.854e-14 * np.pi * (DIAMETER / 2) ** 2 / THICKNESS


@pytest.fixture()
def curves():
    f = np.logspace(1, 8, 701)
    Z = R / (1 + 1j * 2 * np.pi * f * R * C)
    fig, axes = plt.subplots(3)
    fit.modulus_plot(list(axes), f, Z, {"marker": "", "color": "k"}, DIAMETER, THICKNESS,
                     plot_types=["real", "imaginary", "magnitude"])
    data = {name: ax.lines[0].get_ydata() for name, ax in zip(["real", "imaginary", "magnitude"], axes)}
    labels = {name: ax.get_ylabel() for name, ax in zip(["real", "imaginary", "magnitude"], axes)}
    plt.close(fig)
    return f, Z, data, labels


def test_imaginary_part_has_the_debye_peak(curves):
    f, Z, data, labels = curves
    peak = np.argmax(data["imaginary"])
    assert f[peak] == pytest.approx(1 / (2 * np.pi * R * C), rel=0.02)
    assert data["imaginary"][peak] == pytest.approx(C0 / (2 * C), rel=1e-3)
    assert np.all(data["imaginary"] > 0)
    assert r"M^{\prime\prime}" in labels["imaginary"]
    assert "-" not in labels["imaginary"]


def test_real_part_is_a_step(curves):
    f, Z, data, labels = curves
    assert np.all(np.diff(data["real"]) > 0)
    assert data["real"][-1] == pytest.approx(C0 / C, rel=1e-3)
    assert data["real"][0] < 1e-4 * C0 / C
    assert r"M^{\prime}" in labels["real"] and r"\prime\prime" not in labels["real"]


def test_modulus_equals_j_omega_c0_z(curves):
    f, Z, data, labels = curves
    M = 1j * 2 * np.pi * f * C0 * Z
    assert np.allclose(data["real"], M.real, rtol=1e-12)
    assert np.allclose(data["imaginary"], M.imag, rtol=1e-12)
    assert np.allclose(data["magnitude"], np.abs(M), rtol=1e-12)
