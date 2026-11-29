"""
Tests for data_extraction: file readers, stacking, splitting and trimming.

The reader tests use the measured spectra in EIS_Data. The split_array tests
lock in two guarantees:
  1. On well-formed descending sweeps, split_array returns exactly the same
     partition as the original implementation (no breakage for existing users).
  2. split_array handles cases the original code got wrong: unequal-length
     datasets and datasets with different maximum frequencies.
"""

import os

import numpy as np
import pytest

from EISFitpython import data_extraction as dt


# --------------------------------------------------------------------------- #
# Reference: the ORIGINAL split_array implementation (exact float equality).
# Used only to prove the new code reproduces it on well-formed data.
# --------------------------------------------------------------------------- #
def legacy_split(f, Z=None, split_freq=None):
    if split_freq is None:
        split_freq = np.max(f)
    sublists_f, sublists_Z = [], []
    current_freqs, current_Zs = [], []
    for i, freq in enumerate(f):
        if freq == split_freq and i != 0:
            sublists_f.append(np.array(current_freqs))
            if Z is not None:
                sublists_Z.append(np.array(current_Zs))
            current_freqs, current_Zs = [], []
        current_freqs.append(freq)
        if Z is not None:
            current_Zs.append(Z[i])
    if current_freqs:
        sublists_f.append(np.array(current_freqs))
        if Z is not None and current_Zs:
            sublists_Z.append(np.array(current_Zs))
    return sublists_f, sublists_Z


def descending_sweep(fmax=1e6, fmin=1e-1, n=20):
    return np.logspace(np.log10(fmax), np.log10(fmin), n)


# --------------------------------------------------------------------------- #
# 1. Readers
# --------------------------------------------------------------------------- #
def test_get_eis_files_lists_the_series(data_dir, capsys):
    files = dt.get_eis_files(base_path=data_dir, subfolder="Example-3-4")
    capsys.readouterr()
    assert len(files) == 7
    assert [os.path.basename(p) for p in files][0] == "s04147-140deg.txt"
    assert all(os.path.isfile(p) for p in files)


def test_read_neisys_file(data_dir):
    f, Z = dt.readNEISYS(os.path.join(data_dir, "Example-3-4", "s04147-140deg.txt"))
    assert len(f) == len(Z) == 42
    assert f[0] == pytest.approx(1.0e6) and f[-1] == pytest.approx(0.03)
    assert np.all(np.diff(f) < 0)                      # one descending sweep
    assert np.iscomplexobj(Z)
    assert Z[0] == pytest.approx(22142.3 - 54311.5j)


def test_read_text_file_without_header(data_dir):
    f, Z = dt.readTXT(os.path.join(data_dir, "Example_noheader.txt"))
    assert len(f) == len(Z) == 42
    assert f[0] == pytest.approx(1.0e6)
    assert Z[0] == pytest.approx(17362.7 - 68814.5j)


def test_read_text_file_with_header(data_dir):
    f, Z = dt.readTXT(os.path.join(data_dir, "Example_header.txt"))
    assert len(f) == len(Z) == 50
    assert f[0] == pytest.approx(1.0e7)


def test_read_csv_file(data_dir):
    f, Z = dt.readCSV(os.path.join(data_dir, "CSV_Example.csv"))
    assert len(f) == len(Z) == 50
    assert f[0] == pytest.approx(1.0e6)
    assert Z[0] == pytest.approx(2369.7656 - 6737.6167j)


def test_stack_neisys_files_returns_point_counts(data_dir, capsys):
    files = dt.get_eis_files(base_path=data_dir, subfolder="Example-3-4")
    capsys.readouterr()
    f, Z, lengths = dt.stack_NEISYS_files(files, return_lengths=True)
    assert list(lengths) == [42, 42, 42, 41, 41, 41, 40]
    assert len(f) == len(Z) == 289

    # the stacked data split back into the seven spectra
    sub_f, sub_Z = dt.split_array(f, Z, lengths=lengths)
    assert [len(s) for s in sub_f] == [42, 42, 42, 41, 41, 41, 40]
    first_f, first_Z = dt.readNEISYS(files[0])
    np.testing.assert_array_equal(sub_f[0], first_f)
    np.testing.assert_array_equal(sub_Z[0], first_Z)


# --------------------------------------------------------------------------- #
# 2. trim_data
# --------------------------------------------------------------------------- #
def test_trim_data_keeps_the_inclusive_range():
    f = np.array([1.0e3, 1.0e2, 10.0, 1.0, 0.1])
    Z = f * (1 - 1j)
    f_trim, Z_trim = dt.trim_data(f, Z, fmin=1, fmax=100)
    np.testing.assert_array_equal(f_trim, [100.0, 10.0, 1.0])
    np.testing.assert_array_equal(Z_trim, Z[1:4])


def test_trim_data_with_one_bound():
    f = np.array([1.0e3, 1.0e2, 10.0, 1.0, 0.1])
    Z = f * (1 - 1j)
    f_trim, _ = dt.trim_data(f, Z, fmin=5, fmax=None)
    np.testing.assert_array_equal(f_trim, [1.0e3, 1.0e2, 10.0])


# --------------------------------------------------------------------------- #
# 3. split_array: identical output to the legacy code on clean data.
# --------------------------------------------------------------------------- #
def test_golden_split_matches_legacy():
    sweep = descending_sweep()
    f = np.concatenate([sweep, sweep, sweep])          # 3 identical datasets
    Z = (f + 1j * (-f)).astype(complex)

    new_f, new_Z = dt.split_array(f, Z, split_freq=np.max(f))
    old_f, old_Z = legacy_split(f, Z, split_freq=np.max(f))

    assert len(new_f) == len(old_f) == 3
    for a, b in zip(new_f, old_f):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(new_Z, old_Z):
        np.testing.assert_array_equal(a, b)


def test_single_dataset_not_split():
    f = descending_sweep()
    sub_f, _ = dt.split_array(f, split_freq=np.max(f))
    assert len(sub_f) == 1
    np.testing.assert_array_equal(sub_f[0], f)


# --------------------------------------------------------------------------- #
# 4. split_array: hard cases the old code got wrong.
# --------------------------------------------------------------------------- #
def test_unequal_lengths_and_different_max():
    # Dataset 2 has fewer points AND a different maximum frequency.
    d1 = descending_sweep(fmax=1e6, fmin=1e-1, n=20)
    d2 = descending_sweep(fmax=9e5, fmin=1e-2, n=14)   # different max, shorter
    f = np.concatenate([d1, d2])

    # Reset detection splits correctly...
    sub_f, _ = dt.split_array(f)
    assert [len(s) for s in sub_f] == [20, 14]

    # ...whereas the legacy code (global max appears only once) failed to split.
    old_f, _ = legacy_split(f, split_freq=np.max(f))
    assert len(old_f) == 1  # documents the original bug


def test_explicit_lengths_path():
    d1 = descending_sweep(n=20)
    d2 = descending_sweep(n=14)
    f = np.concatenate([d1, d2])
    Z = (f - 1j * f).astype(complex)

    sub_f, sub_Z = dt.split_array(f, Z, lengths=[20, 14])
    assert [len(s) for s in sub_f] == [20, 14]
    assert [len(s) for s in sub_Z] == [20, 14]


def test_explicit_lengths_mismatch_raises():
    f = np.concatenate([descending_sweep(n=20), descending_sweep(n=14)])
    with pytest.raises(ValueError):
        dt.split_array(f, lengths=[20, 10])  # 30 != 34


def test_float_noise_does_not_break_split():
    # Each dataset starts at a *slightly* different max -> exact == would fail.
    sweep = descending_sweep()
    f = np.concatenate([sweep, sweep * (1 + 1e-9), sweep * (1 - 1e-9)])
    sub_f, _ = dt.split_array(f)
    assert len(sub_f) == 3
