
from pathlib import Path
import numpy as np

#Question 1: construct the stacked prediction matrices for the robot dynamics.

def system_matrices():
    """Return the one-step state-space matrices M and B."""
    identity = np.eye(2)
    zeros = np.zeros((2, 2))

    M = np.block([[identity, identity], [zeros, identity]])
    B = np.block([[zeros], [identity]])
    return M, B


def prediction_matrices(T):
    """Construct the stacked prediction matrices A and C for T time steps."""
    if not isinstance(T, (int, np.integer)) or T < 1:
        raise ValueError("T must be a positive integer")

    M, B = system_matrices()
    A = np.zeros((4 * T, 2 * T))
    C = np.zeros((4 * T, 4))

    for k in range(1, T + 1):
        state_rows = slice(4 * (k - 1), 4 * k)
        C[state_rows, :] = np.linalg.matrix_power(M, k)

        for j in range(k):
            control_columns = slice(2 * j, 2 * (j + 1))
            A[state_rows, control_columns] = (
                np.linalg.matrix_power(M, k - 1 - j) @ B
            )

    return A, C


def unconstrained_optimal_control(z_current, T):
    """Return the optimal stacked control for the unconstrained problem."""
    A, C = prediction_matrices(T)
    target = -(C @ np.asarray(z_current))

    # This solves min ||A u - target||^2 without explicitly forming an inverse.
    control, _, _, _ = np.linalg.lstsq(A, target, rcond=None)
    return control


def mpcfree(z_current, T):
    """Return the first two entries of the optimal control sequence."""
    return unconstrained_optimal_control(z_current, T)[:2]


def simulate_mpcfree(steps=200, T=10, sigma=0.01, seed=329):
    """Simulate the noisy robot, recomputing its control at every step."""
    M, B = system_matrices()
    rng = np.random.default_rng(seed)
    states = np.zeros((steps + 1, 4))
    controls = np.zeros((steps, 2))
    states[0] = [1.0, 0.0, 0.0, 0.25]

    for t in range(steps):
        controls[t] = mpcfree(states[t], T)
        states[t + 1] = (
            M @ states[t] + B @ controls[t] + sigma * rng.standard_normal(4)
        )

    return states, controls


def plot_mpcfree_simulation(states, controls, output_path):
    """Save the trajectory, state norm, velocities, and controls in one figure."""
    import matplotlib.pyplot as plt

    times = np.arange(len(states))
    control_times = np.arange(len(controls))
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)

    axes[0, 0].plot(states[:, 0], states[:, 1], lw=1)
    axes[0, 0].scatter([1], [0], label="start", zorder=3)
    axes[0, 0].scatter([0], [0], marker="x", color="black", label="origin", zorder=3)
    axes[0, 0].scatter(states[-1, 0], states[-1, 1], label="end", zorder=3)
    axes[0, 0].set(xlabel="$x_1$", ylabel="$x_2$", title="Position on the rink")
    axes[0, 0].set_aspect("equal", adjustable="box")
    axes[0, 0].legend()

    axes[0, 1].plot(times, np.linalg.norm(states, axis=1))
    axes[0, 1].set(xlabel="Time step", ylabel="$\\|z_t\\|$", title="Distance from rest at origin")

    axes[1, 0].plot(times, states[:, 2], label="$v_1$")
    axes[1, 0].plot(times, states[:, 3], label="$v_2$")
    axes[1, 0].set(xlabel="Time step", ylabel="Velocity", title="Velocity")
    axes[1, 0].legend()

    axes[1, 1].plot(control_times, controls[:, 0], label="$u_1$")
    axes[1, 1].plot(control_times, controls[:, 1], label="$u_2$")
    axes[1, 1].set(xlabel="Time step", ylabel="Control", title="Applied controls")
    axes[1, 1].legend()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    states, controls = simulate_mpcfree()
    plot_mpcfree_simulation(
        states, controls, Path(__file__).resolve().parent.parent / "results" / "mpcfree_simulation.png"
    )
    norms = np.linalg.norm(states, axis=1)
    print("Final state:", states[-1])
    print("Mean state norm over steps 100-200:", norms[100:].mean())
    print("Largest absolute control:", np.abs(controls).max())
