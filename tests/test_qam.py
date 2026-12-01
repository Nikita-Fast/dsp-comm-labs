import pytest
from dsp_lab.qam import *


@pytest.mark.parametrize(
    ("qam_order", "expected_levels"),
    [
        (4, [-1, 1]),
        (16, [-3, -1, 1, 3]),
        (64, [-7, -5, -3, -1, 1, 3, 5, 7]),
    ]
)
def test_qam_levels(qam_order: int, expected_levels):
    levels = qam_levels(qam_order)
    assert np.array_equal(levels, expected_levels)


@pytest.mark.parametrize(
    ("M", "expected_E_s"),
    [
        (4, 2),
        (16, 10),
        (64, 42),
    ]
)
def test_qam_avg_symbol_energy(M, expected_E_s):
    E_s = qam_avg_symbol_energy(M)
    assert E_s == expected_E_s



@pytest.mark.parametrize(
    ("bits", "M"),
    [
        (np.array([0,0,0,1,1,0,1,1]), 4),
    ]
)
def test_qam_modulate(bits, M):
    qam_modulate(bits, M)