"""Basic checks for Question 1."""

import numpy as np

from main import (
    prediction_matrices,
    system_matrices,
    unconstrained_optimal_control,
)


def test_prediction_matrices_match_dynamics() -> None:
    T = 5
    A, C = prediction_matrices(T)
    M, B = system_matrices()

    z_current = np.array([1.0, -2.0, 0.3, 0.25])
    controls = np.arange(2 * T, dtype=float) / 10.0

    predicted_from_matrices = A @ controls + C @ z_current

    state = z_current.copy()
    predicted_by_recurrence = []
    for t in range(T):
        control = controls[2 * t : 2 * (t + 1)]
        state = M @ state + B @ control
        predicted_by_recurrence.extend(state)

    assert np.allclose(predicted_from_matrices, predicted_by_recurrence)


def test_prediction_matrix_shapes() -> None:
    for T in (1, 2, 10):
        A, C = prediction_matrices(T)
        assert A.shape == (4 * T, 2 * T)
        assert C.shape == (4 * T, 4)


def test_unconstrained_control_satisfies_normal_equations() -> None:
    z_current = np.array([1.0, 0.0, 0.0, 0.25])
    A, C = prediction_matrices(10)
    control = unconstrained_optimal_control(z_current, 10)

    assert np.allclose(A.T @ (A @ control + C @ z_current), 0.0)
