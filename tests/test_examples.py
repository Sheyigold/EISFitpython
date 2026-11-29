"""
The fits of Examples 2, 3 and 4 against stored reference values.

Each test repeats the fit of one example script on the measured spectra in
EIS_Data and compares the main results with the numbers in the reports stored
in Example_scripts. The bootstrap of Examples 3 and 4 is not repeated here;
the capacitance error is checked with the covariance method instead.
"""

import glob
import os
import re

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from EISFitpython import EISFit_main as em
from EISFitpython import EIS_Batchfit as ebf
from EISFitpython import data_extraction as dt
from EISFitpython import singlechi as sc


DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "EIS_Data")
CIRCUIT = "(R1|Q1)+(R2|Q2)+Q3"
TEMP = np.array([140, 150, 160, 170, 180, 190, 200])
DIAMETER, THICKNESS = 0.8, 0.21          # pellet dimensions in cm


def _series_files():
    return sorted(glob.glob(os.path.join(DATA, "Example-3-4", "*.txt")))


def _activation_energies(report_file):
    text = open(report_file, encoding="utf-8").read()
    return [float(x) for x in re.findall(r"Activation Energy \(EA\): (\d+\.\d+)", text)]


def _capacitance(R, Q, n):
    return (Q * R ** (1 - n)) ** (1 / n)


# -------------------------------------------------------------------- Example 2

def test_example_2_single_spectrum_fit():
    files = sorted(glob.glob(os.path.join(DATA, "Example-2", "*.txt")))
    f, Z = dt.readNEISYS(files[1])
    f, Z = dt.trim_data(f, Z, fmin=5, fmax=None)
    start = [4.8e4, 1.3e-10, 0.8, 9.2e4, 1.3e-9, 0.9, 5.7e-7, 0.6]
    stats, popt, perror, _ = em.EISFit(f, Z, start, CIRCUIT, [], [], "M", "lm")

    assert stats["dof"] == 80
    assert stats["chi2"] == pytest.approx(4.311136e-03, rel=1e-4)
    assert stats["R_squared"] == pytest.approx(0.999901, abs=2e-6)
    assert stats["AICc"] == pytest.approx(-855.48, abs=0.02)
    reference = [4.471e+04, 1.727e-10, 8.501e-01, 4.712e+04, 1.244e-08, 8.189e-01, 4.405e-07, 8.824e-01]
    assert np.allclose(popt, reference, rtol=1e-3)
    assert perror[0] / popt[0] * 100 == pytest.approx(0.609, abs=0.002)


# -------------------------------------------------------------------- Example 3

@pytest.fixture(scope="module")
def example_3(tmp_path_factory):
    """Individual fits of the seven spectra, as in Example3-Batchfit.py."""
    old = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("example3"))
    try:
        start = [1.8e6, 1.3e-11, 0.9, 8.2e6, 1.3e-9, 0.9, 5.7e-7, 0.6]
        params, errors, cov = ebf.Batch_fit(_series_files(), start, CIRCUIT, TEMP, [], [], "M", "lm",
                                            return_cov=True)
        Rb, Rgb = params[:, 0], params[:, 3]
        Rb_err, Rgb_err = errors[:, 0], errors[:, 3]
        ebf.plot_arrhenius([Rb, Rgb, Rb + Rgb], [Rb_err, Rgb_err, np.hypot(Rb_err, Rgb_err)],
                           TEMP, DIAMETER, THICKNESS, labels=["Bulk", "Gb", "Total"])
        Ea = _activation_energies("Arrhenius_Analysis_Report.txt")
        (C, C_err), = ebf.C_eff([Rb], [Rb_err], [params[:, 1]], [errors[:, 1]],
                                [params[:, 2]], [errors[:, 2]], TEMP, labels=["Bulk"],
                                error="covariance", cov=[cov[:, 0:3, 0:3]])
        plt.close("all")
    finally:
        os.chdir(old)
    return params, errors, Ea, C, C_err


def test_example_3_fitted_parameters(example_3):
    params, errors, Ea, C, C_err = example_3
    assert params.shape == (7, 8)
    assert np.all(params > 0)
    # bulk branch at 200 degrees Celsius
    assert params[6, 0] == pytest.approx(22461.417, rel=1e-4)
    assert params[6, 1] == pytest.approx(1.4910809e-10, rel=1e-4)
    assert params[6, 2] == pytest.approx(0.79481669, rel=1e-5)
    assert errors[6, 1] / params[6, 1] * 100 == pytest.approx(56.90, abs=0.05)


def test_example_3_activation_energies(example_3):
    params, errors, Ea, C, C_err = example_3
    assert Ea == pytest.approx([0.5873, 0.8925, 0.8560], abs=1.5e-4)   # bulk, grain boundary, total


def test_example_3_bulk_capacitance(example_3):
    params, errors, Ea, C, C_err = example_3
    assert C[6] == pytest.approx(5.756e-12, rel=1e-3)
    percent = C_err / C * 100
    assert percent == pytest.approx([2.88, 2.31, 1.82, 1.51, 1.78, 2.01, 3.69], abs=0.02)


# -------------------------------------------------------------------- Example 4

@pytest.fixture(scope="module")
def example_4(tmp_path_factory):
    """Global-local fit of the seven spectra, as in Example4-Singlechi.py."""
    old = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("example4"))
    try:
        f, Z, lengths = dt.stack_NEISYS_files(_series_files(), return_lengths=True)
        n_sets = len(lengths)
        R1 = [178808.66948441, 134937.40033909, 98229.05551748, 71382.87890687,
              53085.29295227, 31963.07882123, 19634.78343412]
        R2 = [2181790.13666849, 1231143.00488342, 711584.00646881, 421614.55472459,
              252776.26680737, 159093.45155081, 102970.19913917]
        start = (R1, 1.3e-11, 0.9, R2, [1.48e-10] * n_sets, [0.9] * n_sets,
                 [1.27389324e-06] * n_sets, [0.5] * n_sets)
        popt, perror, Z_fit, pcov = sc.Single_chi_report(f, Z, start, TEMP, CIRCUIT,
                                                         weight_mtd="M", return_cov=True)
        report = open("Single-chi_Report.txt", encoding="utf-8").read()

        Rb, Rgb = np.abs(popt[0:7]), np.abs(popt[9:16])
        Rb_err, Rgb_err = np.abs(perror[0:7]), np.abs(perror[9:16])
        ebf.plot_arrhenius([Rb, Rgb, Rb + Rgb], [Rb_err, Rgb_err, np.hypot(Rb_err, Rgb_err)],
                           TEMP, DIAMETER, THICKNESS, labels=["Bulk", "Gb", "Total"])
        Ea = _activation_energies("Arrhenius_Analysis_Report.txt")

        cov_bulk = np.array([pcov[np.ix_([i, 7, 8], [i, 7, 8])] for i in range(7)])
        (C, C_err), = ebf.C_eff([Rb], [Rb_err], [popt[7]], [perror[7]], [popt[8]], [perror[8]],
                                TEMP, labels=["Bulk"], error="covariance", cov=[cov_bulk])
        plt.close("all")
    finally:
        os.chdir(old)
    return popt, perror, report, Ea, C, C_err


def test_example_4_fitted_parameters(example_4):
    popt, perror, report, Ea, C, C_err = example_4
    assert len(popt) == 44                      # 6 local parameters x 7 spectra + 2 global
    assert np.all(popt > 0)
    assert popt[6] == pytest.approx(20069.25, rel=1e-4)            # bulk resistance at 200 degrees Celsius
    assert popt[7] == pytest.approx(7.1624633e-11, rel=1e-4)       # global Q1
    assert popt[8] == pytest.approx(0.83730012, rel=1e-5)          # global n1
    assert perror[8] / popt[8] * 100 == pytest.approx(0.53, abs=0.01)


def test_example_4_fit_statistics(example_4):
    popt, perror, report, Ea, C, C_err = example_4
    assert "Number of Parameters: 44" in report
    assert "Degrees of Freedom: 534" in report
    assert float(re.search(r"AICc: (-?\d+\.\d+)", report).group(1)) == pytest.approx(-5752.60, abs=0.05)
    assert float(re.search(r"\nR-squared: (\d\.\d+)", report).group(1)) == pytest.approx(0.999918, abs=2e-6)


def test_example_4_activation_energies(example_4):
    popt, perror, report, Ea, C, C_err = example_4
    assert Ea == pytest.approx([0.5698, 0.8913, 0.8572], abs=1.5e-4)   # bulk, grain boundary, total


def test_example_4_bulk_capacitance(example_4):
    popt, perror, report, Ea, C, C_err = example_4
    assert C[6] == pytest.approx(5.246e-12, rel=1e-3)
    percent = C_err / C * 100
    assert percent == pytest.approx([1.11, 0.95, 0.85, 0.83, 0.90, 1.06, 1.25], abs=0.02)


def test_joint_fit_gives_smaller_bulk_errors_than_individual_fits(example_3, example_4):
    """The reason for the global-local fit, checked on the example series."""
    individual_n1 = example_3[1][:, 2] / example_3[0][:, 2]          # relative error of n1, 7 fits
    joint_n1 = example_4[1][8] / example_4[0][8]                      # one shared n1
    assert np.all(joint_n1 < individual_n1)
    assert np.all(example_4[5] / example_4[4] < example_3[4] / example_3[3])   # bulk capacitance
