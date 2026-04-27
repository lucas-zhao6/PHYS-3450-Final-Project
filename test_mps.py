"""Quick sanity tests for the MPS simulator."""
import numpy as np
import sys
sys.path.insert(0, "/home/claude/mps_report/code")
import mps as M

rng = np.random.default_rng(0)

# ----- Test 1: Bell state -----
n = 2
psi_mps = M.zero_mps(n)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
M.apply_one_site(psi_mps, H, 0)
M.apply_two_site(psi_mps, M.cnot(), 0, chi_max=2)
v = M.mps_to_statevector(psi_mps)
print("Bell state amplitudes:", np.round(v, 4))
expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
print("Match expected:", np.allclose(v, expected))

# ----- Test 2: Random circuit, compare to exact -----
n = 6
np.random.seed(0)
rng = np.random.default_rng(0)
psi_mps = M.zero_mps(n)
psi_exact = np.zeros(2 ** n, dtype=complex)
psi_exact[0] = 1.0

# Apply a brick-wall layer of Haar 2-qubit gates
gates = []
for _ in range(8):
    k = int(rng.integers(0, n - 1))
    U = M.haar_two_qubit(rng)
    gates.append((k, U))

for k, U in gates:
    M.apply_two_site(psi_mps, U, k, chi_max=2 ** (n // 2))  # full-rank
    psi_exact = M.exact_apply_two_site(psi_exact, U, k, n)

v_mps = M.mps_to_statevector(psi_mps)
print("Full-rank fidelity (should be 1):", M.fidelity(v_mps, psi_exact))

# ----- Test 3: Truncation actually reduces fidelity -----
psi_mps2 = M.zero_mps(n)
for k, U in gates:
    M.apply_two_site(psi_mps2, U, k, chi_max=1)
v2 = M.mps_to_statevector(psi_mps2)
print("Chi=1 fidelity (should be < 1):", M.fidelity(v2, psi_exact))

# ----- Test 4: Schmidt entropy of |00..0> is 0 -----
psi_mps = M.zero_mps(4)
print("Entropy of |0000> at cut=2:", M.entanglement_entropy(psi_mps, 2))

# ----- Test 5: Entropy of Bell state is ln 2 -----
psi_mps = M.zero_mps(2)
M.apply_one_site(psi_mps, H, 0)
M.apply_two_site(psi_mps, M.cnot(), 0, chi_max=2)
print("Entropy of Bell at cut=1 (should be ln 2 = 0.693):",
      M.entanglement_entropy(psi_mps, 1))
