"""
Test for the legend of the stacked Nyquist plot.

Run from the repository root (with EISFitpython importable) via:

    pytest tests/test_stack_plot_labels.py -v

Nyq_stack_plot takes temperatures in Celsius, like Batch_fit, and labels
the curves in Kelvin.
"""

import glob
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from EISFitpython import EIS_Batchfit as ebf


DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EIS_Data", "Example-3-4")


def test_celsius_input_is_labelled_in_kelvin(tmp_path, capsys):
    files = sorted(glob.glob(os.path.join(DATA, "*.txt")))[:2]
    assert len(files) == 2
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        ax = ebf.Nyq_stack_plot(files, np.array([140, 150]))
        labels = [line.get_label() for line in ax.lines]
        plt.close("all")
    finally:
        os.chdir(old)
    capsys.readouterr()
    assert labels == ["413K", "423K"]
