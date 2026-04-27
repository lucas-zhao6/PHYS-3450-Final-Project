"""Run experiments and produce figures for the MPS report.

All figures are written to /home/claude/mps_report/figures as PDFs.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/claude/mps_report/code")
import mps as M

FIG_DIR = "/home/claude/mps_report/figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Plot styling for a physics report
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})


# -----------------------------------------------------------------------------
# Helper: build a brick-wall circuit as a list of (k, U) gates.
# -----------------------------------------------------------------------------
def brickwall(n, depth, gate_factory, rng):
    gates = []
    for d in range(depth):
        offset = d % 2
        for k in range(offset, n - 1, 2):
            gates.append((k, gate_factory(rng)))
    return gates


def run_circuit_mps(n, gates, chi_max):
    psi = M.zero_mps(n)
    err = 0.0
    for k, U in gates:
        err += M.apply_two_site(psi, U, k, chi_max=chi_max)
    return psi, err


def run_circuit_exact(n, gates):
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    for k, U in gates:
        psi = M.exact_apply_two_site(psi, U, k, n)
    return psi


# =============================================================================
# Experiment A:  Fidelity vs bond dimension at different entanglement levels
# =============================================================================
def experiment_A():
    n = 8
    depth = 6
    chis = [1, 2, 4, 8, 16]
    thetas = [0.10, 0.30, 0.60, np.pi / 4]
    theta_labels = [r"$\theta=0.10$", r"$\theta=0.30$",
                    r"$\theta=0.60$", r"$\theta=\pi/4$"]
    seed = 42

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    markers = ["o", "s", "^", "D"]

    for theta, lbl, mk in zip(thetas, theta_labels, markers):
        rng = np.random.default_rng(seed)

        # Build a fixed circuit at angle theta with random single-qubit
        # rotations sandwiched between entanglers.
        gates = []
        for d in range(depth):
            offset = d % 2
            for k in range(offset, n - 1, 2):
                # Random local rotations to scramble basis
                a1, a2 = rng.uniform(0, 2 * np.pi, size=2)
                R1 = M.single_qubit_rotation("y", a1)
                R2 = M.single_qubit_rotation("y", a2)
                local = np.kron(R1, R2)
                ent = M.parametrised_entangler(theta)
                gates.append((k, ent @ local))

        psi_exact = run_circuit_exact(n, gates)
        psi_exact /= np.linalg.norm(psi_exact)

        infids = []
        for chi in chis:
            psi_mps, _ = run_circuit_mps(n, gates, chi_max=chi)
            v = M.mps_to_statevector(psi_mps)
            v /= np.linalg.norm(v)
            F = M.fidelity(v, psi_exact)
            infids.append(max(1.0 - F, 1e-16))

        ax.semilogy(chis, infids, marker=mk, label=lbl, linewidth=1.5)

    ax.set_xlabel(r"bond dimension $\chi$")
    ax.set_ylabel(r"infidelity $1-F$")
    ax.set_title(r"$n=8$ qubits, depth $D=6$ brick-wall")
    ax.set_xticks(chis)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="entangler strength", frameon=False)
    fig.savefig(os.path.join(FIG_DIR, "fidelity_vs_chi.pdf"))
    plt.close(fig)
    print("[A] fidelity_vs_chi.pdf")


# =============================================================================
# Experiment B:  Entanglement-entropy growth with depth
# =============================================================================
def experiment_B():
    n = 10
    cut = n // 2
    max_depth = 24
    n_avg = 5  # average over circuit realisations

    depths = np.arange(0, max_depth + 1)
    avg_S = np.zeros(len(depths))

    rng_seed = 11
    for trial in range(n_avg):
        rng = np.random.default_rng(rng_seed + trial)
        psi_mps = M.zero_mps(n)

        # Record at depth 0
        S = np.zeros(len(depths))
        S[0] = M.entanglement_entropy(psi_mps, cut)

        for d in range(1, max_depth + 1):
            offset = (d - 1) % 2
            for k in range(offset, n - 1, 2):
                U = M.haar_two_qubit(rng)
                M.apply_two_site(psi_mps, U, k, chi_max=2 ** (n // 2))
            S[d] = M.entanglement_entropy(psi_mps, cut)

        avg_S += S
    avg_S /= n_avg

    page_value = (n / 2) * np.log(2) - 0.5  # Page entropy (approximate)
    half_chain_max = (n / 2) * np.log(2)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(depths, avg_S, marker="o", linewidth=1.5,
            label="brick-wall Haar (mean over 5 seeds)")
    ax.axhline(half_chain_max, color="k", linestyle=":", linewidth=1,
               label=r"max entropy $\frac{n}{2}\ln 2$")
    ax.axhline(page_value, color="gray", linestyle="--", linewidth=1,
               label=r"Page value $\approx \frac{n}{2}\ln 2 - \frac{1}{2}$")
    ax.set_xlabel(r"circuit depth $D$")
    ax.set_ylabel(r"half-chain entanglement entropy $S$ [nats]")
    ax.set_title(r"$n=10$ qubits, half-chain cut")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(FIG_DIR, "entropy_growth.pdf"))
    plt.close(fig)
    print("[B] entropy_growth.pdf")


# =============================================================================
# Experiment C:  Truncation error vs measured infidelity
# =============================================================================
def experiment_C():
    """Show that the cumulative truncation weight upper-bounds the true
    infidelity, validating the error formula."""
    n = 8
    depth = 8
    chis = [1, 2, 3, 4, 6, 8]
    rng_seed = 7

    measured_infid = []
    bound = []

    for chi in chis:
        rng = np.random.default_rng(rng_seed)
        gates = []
        # Strong-entangling random circuit with parametrised entangler at pi/4
        for d in range(depth):
            offset = d % 2
            for k in range(offset, n - 1, 2):
                a1, a2 = rng.uniform(0, 2 * np.pi, size=2)
                R = np.kron(M.single_qubit_rotation("y", a1),
                            M.single_qubit_rotation("z", a2))
                gates.append((k, M.parametrised_entangler(np.pi / 4) @ R))

        psi_exact = run_circuit_exact(n, gates)
        psi_exact /= np.linalg.norm(psi_exact)

        psi_mps = M.zero_mps(n)
        cumulative_eps = 0.0
        for k, U in gates:
            cumulative_eps += M.apply_two_site(psi_mps, U, k, chi_max=chi)

        v = M.mps_to_statevector(psi_mps)
        norm_v = np.linalg.norm(v)
        F = float(np.abs(np.vdot(v, psi_exact)) ** 2)  # |<phi_trunc|phi_exact>|^2
        # F here is for the un-renormalised truncated state; bound is on
        # 1-F where F is squared overlap with truth; the discarded weight
        # gives an upper bound on per-step error which sums.
        measured_infid.append(max(1.0 - F, 1e-16))
        bound.append(max(cumulative_eps, 1e-16))

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.semilogy(chis, measured_infid, marker="o", linewidth=1.5,
                label=r"measured $1 - |\langle\psi|\widetilde\psi\rangle|^2$")
    ax.semilogy(chis, bound, marker="s", linewidth=1.5,
                label=r"cumulative discarded weight $\sum_g \varepsilon_g$")
    ax.set_xlabel(r"bond dimension $\chi$")
    ax.set_ylabel(r"error")
    ax.set_xticks(chis)
    ax.set_title(r"truncation-weight bound vs. true infidelity ($n=8$, $D=8$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(os.path.join(FIG_DIR, "error_bound.pdf"))
    plt.close(fig)
    print("[C] error_bound.pdf")


# =============================================================================
# Experiment D:  Output-distribution comparison (TVD vs chi)
# =============================================================================
def experiment_D():
    n = 8
    depth = 6
    chis = [1, 2, 4, 8, 16]
    rng_seed = 2026

    rng = np.random.default_rng(rng_seed)
    gates = []
    for d in range(depth):
        offset = d % 2
        for k in range(offset, n - 1, 2):
            a1, a2 = rng.uniform(0, 2 * np.pi, size=2)
            R = np.kron(M.single_qubit_rotation("y", a1),
                        M.single_qubit_rotation("z", a2))
            gates.append((k, M.parametrised_entangler(np.pi / 4) @ R))

    psi_exact = run_circuit_exact(n, gates)
    psi_exact /= np.linalg.norm(psi_exact)
    p_exact = np.abs(psi_exact) ** 2

    tvds = []
    for chi in chis:
        psi_mps, _ = run_circuit_mps(n, gates, chi_max=chi)
        v = M.mps_to_statevector(psi_mps)
        v /= np.linalg.norm(v)
        p = np.abs(v) ** 2
        tvd = 0.5 * np.sum(np.abs(p - p_exact))
        tvds.append(tvd)

    # Two panels: TVD curve and a histogram for chi=2 vs exact
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))

    ax = axes[0]
    ax.semilogy(chis, np.maximum(tvds, 1e-16), marker="o", linewidth=1.5)
    ax.set_xlabel(r"bond dimension $\chi$")
    ax.set_ylabel(r"total variation distance to exact")
    ax.set_xticks(chis)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title(r"(a) TVD vs. $\chi$")

    # Histogram comparison at chi=2
    ax = axes[1]
    chi_show = 2
    psi_mps, _ = run_circuit_mps(n, gates, chi_max=chi_show)
    v = M.mps_to_statevector(psi_mps)
    v /= np.linalg.norm(v)
    p_chi = np.abs(v) ** 2

    idxs = np.arange(2 ** n)
    width = 0.4
    ax.bar(idxs - width / 2, p_exact, width=width, label="exact",
           color="tab:blue", alpha=0.85)
    ax.bar(idxs + width / 2, p_chi, width=width,
           label=fr"MPS $\chi={chi_show}$",
           color="tab:orange", alpha=0.85)
    ax.set_xlabel(r"bitstring $x$ (decimal)")
    ax.set_ylabel(r"probability $|\langle x|\psi\rangle|^2$")
    ax.set_title(r"(b) measurement distribution")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)

    fig.savefig(os.path.join(FIG_DIR, "tvd_hist.pdf"))
    plt.close(fig)
    print("[D] tvd_hist.pdf")


if __name__ == "__main__":
    experiment_A()
    experiment_B()
    experiment_C()
    experiment_D()
    print("All figures written to", FIG_DIR)
