"""
Tests for the Arrhenius analysis (EA and plot_arrhenius).

Run from the repository root (with EISFitpython importable) via:

    pytest tests/test_arrhenius.py -v

The regression is ln(sigma*T) = ln(a0) - Ea/(kB*T). The tests check the
error of a0, the room-temperature conductivity with its error, and the
conversion from Celsius to Kelvin.
"""

import os
import re

import numpy as np
import pytest
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from EISFitpython import EISFit_main as fit
from EISFitpython import EIS_Batchfit as ebf


KB = 8.617333e-5      # eV/K
T_ROOM = 298.15       # K
FLOAT = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"


def _sigma(T, a0, Ea):
    return a0 / T * np.exp(-Ea / (KB * T))


def _line(text, start):
    return next(line for line in text.splitlines() if line.startswith(start))


def _values(line):
    return [float(x) for x in re.findall(FLOAT, line.split(":", 1)[1])]


@pytest.fixture()
def noisy():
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


def test_a0_error_is_absolute(noisy, capsys):
    T, sigma = noisy
    reg = stats.linregress(1000 / T, np.log(sigma * T))
    a0, a0_err = _values(_line(_run_EA(T, sigma, capsys), "Pre-exponential"))
    assert np.isclose(a0, np.exp(reg.intercept), rtol=1e-6)
    assert np.isclose(a0_err, np.exp(reg.intercept) * reg.intercept_stderr, rtol=1e-6)
    assert a0_err > 0.05 * a0     # an error of a few units on 20000 would be wrong


def test_room_temperature_conductivity_and_error(noisy, capsys):
    T, sigma = noisy
    x, y = 1000 / T, np.log(sigma * T)
    reg = stats.linregress(x, y)
    x0 = 1000 / T_ROOM
    expected = np.exp(reg.intercept + reg.slope * x0) / T_ROOM
    s = np.sqrt(np.sum((y - (reg.intercept + reg.slope * x)) ** 2) / (x.size - 2))
    rel_err = s * np.sqrt(1 / x.size + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))

    values = _values(_line(_run_EA(T, sigma, capsys), "RT Conductivity"))
    assert len(values) == 2, "the report must give the conductivity and its error"
    assert np.isclose(values[0], expected, rtol=1e-5)
    assert np.isclose(values[1], expected * rel_err, rtol=1e-2)


def test_celsius_is_converted_with_273_15(tmp_path, capsys):
    """Exact Arrhenius data must return the activation energy it was built with."""
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        temp_c = np.arange(140.0, 201.0, 10.0)
        diameter, thickness = 0.8, 0.21
        area = np.pi * (diameter / 2) ** 2
        R = thickness / (area * _sigma(temp_c + 273.15, 5.0e6, 0.85))
        ebf.plot_arrhenius([R], [0.01 * R], temp_c, diameter, thickness, labels=["Total"])
        plt.close("all")
        report = open("Arrhenius_Analysis_Report.txt", encoding="utf-8").read()
    finally:
        os.chdir(old)
    capsys.readouterr()
    Ea = _values(_line(report, "Activation Energy"))[0]
    assert Ea == pytest.approx(0.85, abs=5e-5)
    assert "413.15" in report
