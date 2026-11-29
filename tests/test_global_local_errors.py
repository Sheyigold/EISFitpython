"""
Tests for error handling in the global-local (single chi-square) fit.

Run from the repository root (with EISFitpython importable) via:

    pytest tests/test_global_local_errors.py -v

A failed model evaluation must stop the fit with an error, and a local
parameter list whose length does not match the number of datasets must be
rejected. Neither may pass silently.
"""

import os

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

from EISFitpython import circuit_main as Eqc
from EISFitpython import singlechi as sc


CIRCUIT = "(R1|Q1)"
N_SETS = 3


@pytest.fixture()
def stacked():
    """Three spectra of an R|Q arc with different resistances, stacked."""
    f_one = np.logspace(6, 1, 26)
    resistances = [2.0e5, 1.0e5, 5.0e4]
    f = np.hstack([f_one] * N_SETS)
    Z = np.hstack([Eqc.compute_impedance([R, 2.0e-10, 0.85], CIRCUIT, f_one) for R in resistances])
    return f, Z, resistances


@pytest.fixture()
def in_tmp(tmp_path):
    old = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(old)


# ------------------------------------------------------ failures are not hidden

def test_model_error_is_raised_not_replaced_by_zeros(stacked):
    f, Z, resistances = stacked
    with pytest.raises(Exception):
        # the exponent of Q1 is missing
        sc.Single_chi(f, resistances, 2.0e-10, circuit_str=CIRCUIT, circuit_type="fit")


def test_invalid_circuit_type_is_raised(stacked):
    f, Z, resistances = stacked
    with pytest.raises(ValueError):
        sc.Single_chi(f, resistances, 2.0e-10, 0.85, circuit_str=CIRCUIT, circuit_type="other")


def test_report_raises_when_the_fit_cannot_run(stacked, in_tmp, capsys):
    f, Z, resistances = stacked
    with pytest.raises(ValueError):
        sc.Single_chi_report(f, Z, (resistances, 2.0e-10, 0.85), [25, 50, 75], "(R1|X1)")
    capsys.readouterr()


# ------------------------------------------- length of local parameter lists

def test_local_list_of_wrong_length_is_rejected():
    with pytest.raises(ValueError):
        sc.flatten_params(([1.0, 2.0, 3.0], 5.0), "R1+R2", N_sub=4)
    with pytest.raises(ValueError):
        sc.flatten_params(([1.0e5, 2.0e5], 2.0e-10, 0.85), CIRCUIT, N_sub=3)


def test_global_and_local_parameters_are_still_accepted():
    assert sc.flatten_params(([1.0, 2.0, 3.0], 5.0), "R1+R2", N_sub=3) == [1.0, 2.0, 3.0, 5.0]
    # a list with one value is a global parameter
    assert sc.flatten_params(([1.0, 2.0, 3.0], [5.0]), "R1+R2", N_sub=3) == [1.0, 2.0, 3.0, 5.0]


def test_report_rejects_a_local_list_of_wrong_length(stacked, in_tmp, capsys):
    f, Z, resistances = stacked
    with pytest.raises(ValueError):
        sc.Single_chi_report(f, Z, (resistances[:2], 2.0e-10, 0.85), [25, 50, 75], CIRCUIT)
    capsys.readouterr()
