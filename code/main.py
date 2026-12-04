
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

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from functools import lru_cache


# ==========================================
# Question 7: Projected gradient descent
# ==========================================

@lru_cache(maxsize=None)
def pgd_matrices(T):
    A, C = prediction_matrices(T)

    H = A.T @ A
    D = A.T @ C

    eigenvalues = np.linalg.eigvalsh(H)

    mu = eigenvalues[0]
    L = eigenvalues[-1]
    alpha = 1.0 / L

    return H, D, alpha, mu, L


def projection(u, umax=0.01):
    """Euclidean projection onto the feasible box."""
    return np.clip(u, -umax, umax)


def projected_gradient_descent(z_current, T,
                               umax=0.01,
                               tol=1e-6,
                               max_iter=20000):

    H, D, alpha, mu, L = pgd_matrices(T)

    q = D @ z_current

    # Initial feasible control sequence
    u = np.zeros(2 * T)

    for k in range(max_iter):

        # Compute the gradient
        grad = H @ u + q

        # Gradient step and projection
        u_next = projection(u - alpha * grad, umax)

        # Projected gradient residual
        residual = np.linalg.norm(
            (u - u_next) / alpha,
            ord=np.inf
        )

        # Stopping criterion
        if residual <= tol:
            return u, k + 1, residual

        u = u_next

    residual = np.linalg.norm(
        (u - projection(u - alpha * (H @ u + q), umax))
        / alpha,
        ord=np.inf
    )

    return u, max_iter, residual


# ==========================================
# Question 8: Constrained MPC controller
# ==========================================

def mpcpgd(z_current, T, umax=0.01):

    u, iterations, residual = projected_gradient_descent(
        z_current, T, umax
    )

    # Return only the first control
    return u[:2]


# ==========================================
# Question 9: Constrained simulation
# ==========================================

def simulate_pgd(T=10, sigma=0.01,
                 umax=0.01, steps=200, seed=329):

    I = np.eye(2)
    O = np.zeros((2, 2))

    M = np.block([
        [I, I],
        [O, I]
    ])

    B = np.vstack([O, I])

    rng = np.random.default_rng(seed)

    Z = np.zeros((steps + 1, 4))
    U = np.zeros((steps, 2))

    iterations = np.zeros(steps, dtype=int)
    residuals = np.zeros(steps)

    Z[0] = [1.0, 0.0, 0.0, 0.25]

    for t in range(steps):

        # Solve the constrained optimization problem
        u, iterations[t], residuals[t] = (
            projected_gradient_descent(Z[t], T, umax)
        )

        # Apply only the first control
        U[t] = u[:2]

        # Generate independent Gaussian noise
        e = rng.standard_normal(4)

        # Update the state
        Z[t + 1] = M @ Z[t] + B @ U[t] + sigma * e

    return Z, U, iterations, residuals


def simulate_free_comparison(T=10, sigma=0.01,
                             steps=200, seed=329):

    I = np.eye(2)
    O = np.zeros((2, 2))

    M = np.block([
        [I, I],
        [O, I]
    ])

    B = np.vstack([O, I])

    rng = np.random.default_rng(seed)

    Z = np.zeros((steps + 1, 4))
    U = np.zeros((steps, 2))

    Z[0] = [1.0, 0.0, 0.0, 0.25]

    for t in range(steps):

        U[t] = mpcfree(Z[t], T)

        e = rng.standard_normal(4)

        Z[t + 1] = M @ Z[t] + B @ U[t] + sigma * e

    return Z, U


# ==========================================
# Question 9: Generate comparison plots
# ==========================================

def plot_pgd_results(Z_free, U_free, Z_pgd, U_pgd,
                     umax=0.01):

    results_dir = (
        Path(__file__).resolve().parent.parent / "results"
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    t = np.arange(len(Z_pgd))
    t_controls = np.arange(len(U_pgd))

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Plot 1: Position trajectories
    ax = axes[0, 0]

    ax.plot(
        Z_free[:, 0], Z_free[:, 1],
        label="Unconstrained MPC"
    )

    ax.plot(
        Z_pgd[:, 0], Z_pgd[:, 1],
        label="Constrained MPC"
    )

    ax.scatter(
        Z_pgd[0, 0], Z_pgd[0, 1],
        label="Start", marker="o"
    )

    ax.scatter(
        0, 0, marker="x",
        color="black", label="Origin"
    )

    ax.set_title("Position trajectories")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.axis("equal")
    ax.legend()
    ax.grid(alpha=0.3)

    # Plot 2: Full state norm
    ax = axes[0, 1]

    ax.plot(
        t, np.linalg.norm(Z_free, axis=1),
        label="Unconstrained MPC"
    )

    ax.plot(
        t, np.linalg.norm(Z_pgd, axis=1),
        label="Constrained MPC"
    )

    ax.set_title("Distance from rest at origin")
    ax.set_xlabel("Time step")
    ax.set_ylabel(r"$\|z_t\|$")
    ax.legend()
    ax.grid(alpha=0.3)

    # Plot 3: Constrained velocity components
    ax = axes[1, 0]

    ax.plot(t, Z_pgd[:, 2], label="$v_1$")
    ax.plot(t, Z_pgd[:, 3], label="$v_2$")

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_title("Constrained MPC velocities")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Velocity")
    ax.legend()
    ax.grid(alpha=0.3)

    # Plot 4: Constrained control components
    ax = axes[1, 1]

    ax.plot(t_controls, U_pgd[:, 0], label="$u_1$")
    ax.plot(t_controls, U_pgd[:, 1], label="$u_2$")

    ax.axhline(
        umax, color="red", linestyle="--",
        label="Control bounds"
    )

    ax.axhline(-umax, color="red", linestyle="--")

    ax.set_title("Constrained MPC controls")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Control")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        results_dir / "hw3_mpc_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ==========================================
# Question 9: Run experiments and statistics
# ==========================================

def run_constrained_experiment():

    T = 10
    sigma = 0.01
    umax = 0.01
    steps = 200
    seed = 329

    Z_free, U_free = simulate_free_comparison(
        T, sigma, steps, seed
    )

    Z_pgd, U_pgd, iterations, residuals = simulate_pgd(
        T, sigma, umax, steps, seed
    )

    norm_free = np.linalg.norm(Z_free, axis=1)
    norm_pgd = np.linalg.norm(Z_pgd, axis=1)

    H, D, alpha, mu, L = pgd_matrices(T)

    print("\nQUESTION 7: PGD parameters")
    print(f"Smallest eigenvalue: {mu:.6f}")
    print(f"Largest eigenvalue: {L:.6f}")
    print(f"Step size: {alpha:.8f}")
    print(f"Condition number: {L / mu:.2f}")

    print("\nQUESTION 9: Simulation results")

    print("\nUnconstrained MPC")
    print(f"Maximum control: {np.max(np.abs(U_free)):.6f}")
    print(f"Mean state norm: {np.mean(norm_free[100:]):.6f}")
    print(f"Maximum state norm: {np.max(norm_free):.6f}")
    print(f"Final state norm: {norm_free[-1]:.6f}")

    print("\nConstrained MPC")
    print(f"Maximum control: {np.max(np.abs(U_pgd)):.6f}")
    print(f"Mean state norm: {np.mean(norm_pgd[100:]):.6f}")
    print(f"Maximum state norm: {np.max(norm_pgd):.6f}")
    print(f"Final state norm: {norm_pgd[-1]:.6f}")

    print("\nPGD convergence")
    print(f"Minimum iterations: {np.min(iterations)}")
    print(f"Mean iterations: {np.mean(iterations):.2f}")
    print(f"Maximum iterations: {np.max(iterations)}")
    print(f"Maximum residual: {np.max(residuals):.8e}")
    print(f"Solves above tolerance: {np.sum(residuals > 1e-6)}")

    assert np.all(np.abs(U_pgd) <= umax + 1e-12)

    plot_pgd_results(
        Z_free, U_free, Z_pgd, U_pgd, umax
    )


if __name__ == "__main__":
    run_constrained_experiment()
