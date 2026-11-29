"""
Shared helpers for the EISFitpython test suite.

The suite has one test file per module of the package:

    test_circuit_main.py      circuit strings and element impedances
    test_data_extraction.py   file readers, stacking, splitting, trimming
    test_EISFit_main.py       single-spectrum fit, statistics, bootstrap,
                              Arrhenius analysis, electric modulus
    test_EIS_Batchfit.py      batch fit, conductivity, effective capacitance
    test_singlechi.py         global-local fit of a series of spectra
    test_examples.py          the fits of Examples 2 to 4 against stored values

Run all tests from the repository root with

    python -m pytest tests
"""

import os

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

from EISFitpython import circuit_main as Eqc


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "EIS_Data")

# One R|Q arc and a two-arc circuit, used by several test files
RQ_CIRCUIT = "(R1|Q1)"
RQ_TRUE = np.array([1.0e5, 2.0e-10, 0.85])
TWO_ARC_CIRCUIT = "(R1|Q1)+(R2|Q2)"
TWO_ARC_TRUE = np.array([5.0e4, 2.0e-10, 0.85, 2.0e5, 1.0e-8, 0.80])


def add_noise(Z, level, seed):
    """Add normally distributed noise proportional to the modulus of Z."""
    rng = np.random.default_rng(seed)
    sigma = level * np.abs(Z)
    return Z + sigma * rng.standard_normal(Z.size) + 1j * sigma * rng.standard_normal(Z.size)


@pytest.fixture()
def data_dir():
    """Folder with the measured example spectra."""
    return DATA


@pytest.fixture()
def in_tmp(tmp_path):
    """Run a test in an empty folder; report functions write their files there."""
    old = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(old)


@pytest.fixture()
def rq_spectrum():
    """R|Q arc with 0.5 % modulus-proportional noise."""
    f = np.logspace(6, 1, 41)
    Z = Eqc.compute_impedance(RQ_TRUE, RQ_CIRCUIT, f)
    return f, add_noise(Z, 0.005, seed=12345)


@pytest.fixture()
def two_arc_spectrum():
    """Two R|Q arcs in series with 0.5 % modulus-proportional noise."""
    f = np.logspace(6, -1, 57)
    Z = Eqc.compute_impedance(TWO_ARC_TRUE, TWO_ARC_CIRCUIT, f)
    return f, add_noise(Z, 0.005, seed=7)
