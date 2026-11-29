"""
Tests for singlechi: the global-local fit of a series of spectra.

A scalar parameter is global (shared by all spectra); a list with one value
per spectrum is local. The tests cover the parameter handling, the joint fit
on data with known parameters, the bootstrap, the report labels and the
error handling.
"""

import os

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from EISFitpython import circuit_main as Eqc
from EISFitpython import singlechi as sc


CIRCUIT = "(R1|Q1)"
RESISTANCES = [2.0e5, 1.0e5, 5.0e4]
Q_TRUE, N_TRUE = 2.0e-10, 0.85
TEMPS = [25, 50, 75]


@pytest.fixture()
def stacked():
    """Three spectra of an R|Q arc with different resistances, stacked."""
    f_one = np.logspace(6, 1, 26)
    f = np.hstack([f_one] * 3)
    Z = np.hstack([Eqc.compute_impedance([R, Q_TRUE, N_TRUE], CIRCUIT, f_one) for R in RESISTANCES])
    return f, Z


# ----------------------------------------------------------- flatten_params

def test_flatten_params_handles_warburg():
    # (R1|Q1)+W1 : slots = R1, Q1, n1, W1 ; N_sub = 2
    params = ([10.0, 20.0], 1e-9, 0.8, [5.0, 6.0])
    flat = sc.flatten_params(params, circuit_str="(R1|Q1)+W1", N_sub=2)
    assert flat == [10.0, 20.0, 1e-9, 0.8, 5.0, 6.0]


def test_flatten_params_W_does_not_desync_following_elements():
    # W appears BEFORE other elements. Before the fix, W was not counted in the
    # validation loop, so the per-element index desynced for everything after it.
    # W1 local, R1 local, Q1/n1 global ; N_sub = 2
    params = ([5.0, 6.0], [10.0, 20.0], 1e-9, 0.8)
    flat = sc.flatten_params(params, circuit_str="W1+(R1|Q1)", N_sub=2)
    assert flat == [5.0, 6.0, 10.0, 20.0, 1e-9, 0.8]


def test_global_and_local_parameters_are_accepted():
    assert sc.flatten_params(([1.0, 2.0, 3.0], 5.0), "R1+R2", N_sub=3) == [1.0, 2.0, 3.0, 5.0]
    # a list with one value is a global parameter
    assert sc.flatten_params(([1.0, 2.0, 3.0], [5.0]), "R1+R2", N_sub=3) == [1.0, 2.0, 3.0, 5.0]


def test_local_list_of_wrong_length_is_rejected():
    with pytest.raises(ValueError):
        sc.flatten_params(([1.0, 2.0, 3.0], 5.0), "R1+R2", N_sub=4)
    with pytest.raises(ValueError):
        sc.flatten_params(([1.0e5, 2.0e5], 2.0e-10, 0.85), CIRCUIT, N_sub=3)


# --------------------------------------------------------------- Single_chi

def test_single_chi_evaluates_each_spectrum_with_its_own_parameters(stacked):
    f, Z = stacked
    predicted = sc.Single_chi(f, RESISTANCES, Q_TRUE, N_TRUE, circuit_str=CIRCUIT, circuit_type="predict")
    assert np.allclose(predicted, Z, rtol=1e-12)
    stacked_parts = sc.Single_chi(f, RESISTANCES, Q_TRUE, N_TRUE, circuit_str=CIRCUIT, circuit_type="fit")
    assert np.allclose(stacked_parts, np.hstack([Z.real, Z.imag]), rtol=1e-12)


def test_model_error_is_raised_not_replaced_by_zeros(stacked):
    f, Z = stacked
    with pytest.raises(Exception):
        # the exponent of Q1 is missing
        sc.Single_chi(f, RESISTANCES, Q_TRUE, circuit_str=CIRCUIT, circuit_type="fit")


def test_invalid_circuit_type_is_raised(stacked):
    f, Z = stacked
    with pytest.raises(ValueError):
        sc.Single_chi(f, RESISTANCES, Q_TRUE, N_TRUE, circuit_str=CIRCUIT, circuit_type="other")


# ------------------------------------------------------------ the joint fit

def test_joint_fit_recovers_global_and_local_parameters(stacked, in_tmp, capsys):
    f, Z = stacked
    start = ([1.5e5, 1.3e5, 7.0e4], 3.0e-10, 0.80)       # R1 local, Q1 and n1 global
    popt, perror, Z_fit, pcov = sc.Single_chi_report(f, Z, start, TEMPS, CIRCUIT, return_cov=True)
    plt.close("all")
    capsys.readouterr()

    assert len(popt) == 5                                 # three resistances, one Q, one n
    assert np.allclose(popt[:3], RESISTANCES, rtol=1e-5)
    assert popt[3] == pytest.approx(Q_TRUE, rel=1e-5)
    assert popt[4] == pytest.approx(N_TRUE, rel=1e-5)
    assert np.allclose(Z_fit, Z, rtol=1e-5)
    assert pcov.shape == (5, 5)
    assert np.allclose(np.sqrt(np.diag(pcov)), perror)
    assert os.path.isfile("Single-chi_Report.txt")


def test_joint_bootstrap_follows_the_order_of_the_fit(stacked, in_tmp, capsys):
    f, Z = stacked
    Z = Z * (1 + 0.003 * np.random.default_rng(5).standard_normal(Z.size))
    start = (RESISTANCES, Q_TRUE, N_TRUE)
    popt, perror, Z_fit = sc.Single_chi_report(f, Z, start, TEMPS, CIRCUIT)
    plt.close("all")
    boot = sc.Single_chi_bootstrap(f, Z, start, popt, CIRCUIT, n_boot=30, seed=0)
    again = sc.Single_chi_bootstrap(f, Z, start, popt, CIRCUIT, n_boot=30, seed=0)
    capsys.readouterr()

    assert boot.shape == (30, 5)
    assert np.array_equal(boot, again)
    assert np.allclose(np.nanmean(boot, axis=0), popt, rtol=0.05)


def test_report_raises_when_the_fit_cannot_run(stacked, in_tmp, capsys):
    f, Z = stacked
    with pytest.raises(ValueError):
        sc.Single_chi_report(f, Z, (RESISTANCES, Q_TRUE, N_TRUE), TEMPS, "(R1|X1)")
    capsys.readouterr()


def test_report_rejects_a_local_list_of_wrong_length(stacked, in_tmp, capsys):
    f, Z = stacked
    with pytest.raises(ValueError):
        sc.Single_chi_report(f, Z, (RESISTANCES[:2], Q_TRUE, N_TRUE), TEMPS, CIRCUIT)
    capsys.readouterr()


# ------------------------------------------------------------ report labels
#
# Unchanged for R/C/L/Q, correct for W/F.

def test_label_alignment_RQ_circuit_unchanged():
    circuit = "(R1|Q1)+(R2|Q2)"
    N_sub, Temp = 3, [140, 150, 160]
    # R1 local, Q1/n1 global, R2 local, Q2/n2 global -> 3+1+1+3+1+1 = 10
    template = [True, False, False, True, False, False]
    popt = np.arange(10, dtype=float) + 1.0
    perror = popt * 0.01
    CorrM = np.eye(10)

    df, _ = sc.format_circuit_output(popt, perror, CorrM, circuit, N_sub, Temp, template)

    labels = [s.replace(" = ", "") for s in df["Fit_Params"]]
    assert labels == [
        "R1_140°C", "R1_150°C", "R1_160°C", "Q1", "n1",
        "R2_140°C", "R2_150°C", "R2_160°C", "Q2", "n2",
    ]
    np.testing.assert_array_equal(df["Value"].to_numpy(dtype=float), popt)


def test_label_alignment_with_warburg():
    circuit = "(R1|Q1)+W1"
    N_sub, Temp = 2, [25, 50]
    # R1 local, Q1 global, n1 global, W1 local -> 2+1+1+2 = 6
    template = [True, False, False, True]
    popt = np.arange(6, dtype=float) + 1.0
    perror = popt * 0.01
    CorrM = np.eye(6)

    df, _ = sc.format_circuit_output(popt, perror, CorrM, circuit, N_sub, Temp, template)

    labels = [s.replace(" = ", "") for s in df["Fit_Params"]]
    assert labels == ["R1_25°C", "R1_50°C", "Q1", "n1", "W1_25°C", "W1_50°C"]
    # Every parameter is accounted for and stays aligned with its value.
    assert len(df) == len(popt)
    np.testing.assert_array_equal(df["Value"].to_numpy(dtype=float), popt)


def test_label_alignment_with_finite_warburg():
    circuit = "(R1|Q1)+F1"
    N_sub, Temp = 2, [25, 50]
    # R1 local, Q1 global, n1 global, F1 global, F1_n global -> 2+1+1+1+1 = 6
    template = [True, False, False, False, False]
    popt = np.arange(6, dtype=float) + 1.0
    perror = popt * 0.01
    CorrM = np.eye(6)

    df, _ = sc.format_circuit_output(popt, perror, CorrM, circuit, N_sub, Temp, template)

    labels = [s.replace(" = ", "") for s in df["Fit_Params"]]
    assert labels == ["R1_25°C", "R1_50°C", "Q1", "n1", "F1", "F1_n"]
    np.testing.assert_array_equal(df["Value"].to_numpy(dtype=float), popt)
