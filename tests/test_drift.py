
import numpy as np
import pytest

from scripts.check_drift import (
    calculate_psi,
    get_drift_status,
)


def test_identical_distributions():

    reference = np.arange(1000)

    psi = calculate_psi(
        reference,
        reference.copy(),
    )

    assert psi == pytest.approx(0.0)


def test_shifted_distribution():

    reference = np.arange(1000)

    current = reference + 500

    psi = calculate_psi(
        reference,
        current,
    )

    assert psi >= 0.25


def test_categorical_drift():

    reference = [0] * 90 + [1] * 10

    current = [0] * 10 + [1] * 90

    psi = calculate_psi(
        reference,
        current,
    )

    assert psi >= 0.25


def test_missing_values_drift():

    reference = [1.0] * 100

    current = [1.0] * 50 + [np.nan] * 50

    psi = calculate_psi(
        reference,
        current,
    )

    assert psi >= 0.25


@pytest.mark.parametrize(
    "psi, expected",
    [
        (0.0, "ok"),
        (0.05, "ok"),
        (0.1, "warning"),
        (0.2, "warning"),
        (0.25, "critical"),
        (0.5, "critical"),
    ],
)
def test_drift_status(psi, expected):

    assert get_drift_status(psi) == expected
