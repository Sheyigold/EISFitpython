"""
Tests for circuit_main: element impedances and the circuit-string parser.

'+' is a series connection, '|' a parallel connection, and parentheses group
a sub-circuit. A '+' or '|' inside parentheses belongs to that group only.
Every result is compared with the impedance written out by hand.
"""

import numpy as np
import pytest

from EISFitpython import circuit_main as Eqc


F = np.array([1.0e5, 1.0e3, 10.0, 0.1, 1.0e-3])
W = 2 * np.pi * F


def par(*branches):
    return 1 / sum(1 / z for z in branches)


def cpe(Q, n):
    return 1 / (Q * (1j * W) ** n)


def cap(C):
    return 1 / (1j * W * C)


def warburg(sigma):
    return sigma * (1 - 1j) / np.sqrt(W)


# ------------------------------------------------------------ element formulas

def test_resistor():
    assert Eqc.compute_impedance([250.0], "R1", F) == pytest.approx(250.0)


def test_capacitor():
    assert np.allclose(Eqc.compute_impedance([1.0e-6], "C1", F), 1 / (1j * W * 1.0e-6), rtol=1e-12)


def test_inductor():
    assert np.allclose(Eqc.compute_impedance([1.0e-5], "L1", F), 1j * W * 1.0e-5, rtol=1e-12)


def test_constant_phase_element():
    Q, n = 2.0e-6, 0.8
    expected = (1 / Q) * W ** (-n) * np.exp(-1j * np.pi * n / 2)
    assert np.allclose(Eqc.compute_impedance([Q, n], "Q1", F), expected, rtol=1e-12)
    # with n = 1 the element is a capacitor
    assert np.allclose(Eqc.compute_impedance([Q, 1.0], "Q1", F), 1 / (1j * W * Q), rtol=1e-12)


def test_semi_infinite_warburg():
    Z = Eqc.compute_impedance([50.0], "W1", F)
    assert np.allclose(Z, 50.0 * (1 - 1j) / np.sqrt(W), rtol=1e-12)
    assert np.allclose(Z.real, -Z.imag, rtol=1e-12)        # phase angle of -45 degrees


def test_finite_length_warburg():
    R, tau = 100.0, 2.0
    s = np.sqrt(1j * W * tau)
    with np.errstate(over="ignore", invalid="ignore"):
        Z = Eqc.compute_impedance([R, tau], "F1", F)
        expected = R * np.tanh(s) / s
    assert np.allclose(Z, expected, rtol=1e-12)
    assert Z[-1].real == pytest.approx(R, rel=1e-3)          # low-frequency limit


def test_gerischer():
    R, tau = 100.0, 0.5
    Z = Eqc.compute_impedance([R, tau], "G1", F)
    assert np.allclose(Z, R / np.sqrt(1 + 1j * W * tau), rtol=1e-12)
    assert Z[-1].real == pytest.approx(R, rel=1e-3)          # low-frequency limit


def test_finite_length_gerischer():
    R, tau, phi = 100.0, 0.5, 1.3
    s = np.sqrt(1 + 1j * W * tau)
    with np.errstate(over="ignore", invalid="ignore"):
        Z = Eqc.compute_impedance([R, tau, phi], "H1", F)
        expected = R / (s * np.tanh(phi * s))
    assert np.allclose(Z, expected, rtol=1e-12)
    assert Z[-1].real == pytest.approx(R / np.tanh(phi), rel=1e-3)   # low-frequency limit


# ---------------------------------------------------------------- flat circuits

def test_series_and_parallel_of_resistors():
    assert Eqc.compute_impedance([1, 2, 3], "R1+R2+R3", F) == pytest.approx(6.0)
    assert Eqc.compute_impedance([1, 2], "R1|R2", F) == pytest.approx(2 / 3)


def test_two_arcs_and_electrode():
    p = [5.0e4, 2.0e-10, 0.85, 2.0e5, 1.0e-8, 0.80, 4.0e-7, 0.88]
    expected = par(p[0], cpe(p[1], p[2])) + par(p[3], cpe(p[4], p[5])) + cpe(p[6], p[7])
    assert np.allclose(Eqc.compute_impedance(p, "(R1|Q1)+(R2|Q2)+Q3", F), expected, rtol=1e-12)


def test_three_parallel_elements_and_electrode():
    p = [9.0e6, 2.0e-11, 0.85, 3.0e-12, 4.0e-8, 0.75]
    expected = par(p[0], cpe(p[1], p[2]), cap(p[3])) + cpe(p[4], p[5])
    assert np.allclose(Eqc.compute_impedance(p, "(R1|Q1|C1)+Q2", F), expected, rtol=1e-12)


# -------------------------------------------------------------- nested circuits

def test_series_branch_inside_a_parallel_group():
    # R1 parallel to (R2 + R3): 1 * 5 / 6
    assert Eqc.compute_impedance([1, 2, 3], "R1|(R2+R3)", F) == pytest.approx(5 / 6)
    # (R1 + R2) parallel to R3: 3 * 3 / 6
    assert Eqc.compute_impedance([1, 2, 3], "(R1+R2)|R3", F) == pytest.approx(1.5)


def test_two_levels_of_nesting():
    # R1 + (R2 parallel to (R3 + R4)) = 1 + 2 * 7 / 9
    assert Eqc.compute_impedance([1, 2, 3, 4], "R1+(R2|(R3+R4))", F) == pytest.approx(1 + 14 / 9)


def test_randles_circuit():
    R0, Q, n, Rct, sigma = 10.0, 2.0e-5, 0.9, 100.0, 50.0
    expected = R0 + par(cpe(Q, n), Rct + warburg(sigma))
    result = Eqc.compute_impedance([R0, Q, n, Rct, sigma], "R0+(Q1|(R1+W1))", F)
    assert np.allclose(result, expected, rtol=1e-12)
    # and it differs from the circuit with the Warburg element moved outside
    outside = R0 + par(cpe(Q, n), Rct) + warburg(sigma)
    assert not np.allclose(result, outside, rtol=1e-3)


def test_series_rc_parallel_to_a_resistor():
    R1, R2, C1 = 1.0e3, 2.0e3, 1.0e-6
    expected = par(R1, R2 + cap(C1))
    assert np.allclose(Eqc.compute_impedance([R1, R2, C1], "R1|(R2+C1)", F), expected, rtol=1e-12)


def test_redundant_parentheses():
    assert Eqc.compute_impedance([1, 2], "((R1|R2))", F) == pytest.approx(2 / 3)
    assert Eqc.compute_impedance([1, 2, 3], "((R1|R2)+R3)", F) == pytest.approx(2 / 3 + 3)
    assert Eqc.compute_impedance([1, 2, 3], "((R1|R2)|R3)", F) == pytest.approx(1 / (1 + 1 / 2 + 1 / 3))


def test_parameters_are_used_from_left_to_right():
    # (R1 + C1) parallel to (R2 + Q1): parameters R1, C1, R2, Q1, n1
    p = [1.0e3, 1.0e-6, 5.0e3, 2.0e-6, 0.8]
    expected = par(p[0] + cap(p[1]), p[2] + cpe(p[3], p[4]))
    assert np.allclose(Eqc.compute_impedance(p, "(R1+C1)|(R2+Q1)", F), expected, rtol=1e-12)


# ------------------------------------------------------------------ bad strings

@pytest.mark.parametrize("circuit", ["(R1|R2", "R1|R2)", "R1+(R2|(R3+R4)", ")R1("])
def test_unbalanced_parentheses_raise(circuit):
    with pytest.raises(ValueError):
        Eqc.compute_impedance([1, 2, 3, 4], circuit, F)


@pytest.mark.parametrize("circuit", ["X1", "R1+", "R1||R2"])
def test_unknown_or_missing_element_raises(circuit):
    with pytest.raises(ValueError):
        Eqc.compute_impedance([1, 2, 3], circuit, F)


# -------------------------------------------------------------- fit functions

def test_fit_functions_return_the_circuit_impedance():
    circuit, p = "(R1|Q1)+R2", [1.0e5, 1.0e-9, 0.8, 50.0]
    Z = Eqc.compute_impedance(p, circuit, F)

    stacked = Eqc.Z_curve_fit(circuit)(F, *p)
    assert np.allclose(stacked, np.hstack([Z.real, Z.imag]), rtol=1e-12)

    assert np.allclose(Eqc.Z_gen(circuit, "concatenated")(F, *p), np.hstack([Z.real, Z.imag]), rtol=1e-12)
    assert np.allclose(Eqc.Z_gen(circuit, "complex")(F, *p), Z, rtol=1e-12)
    with pytest.raises(ValueError):
        Eqc.Z_gen(circuit, "other")
