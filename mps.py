"""
Matrix Product State simulator for qubit circuits.

Conventions
-----------
An MPS on n qubits is stored as a list of n rank-3 tensors A^{(k)}
with index ordering (physical, virtual_left, virtual_right):

    A^{(k)}[s_k, a_{k-1}, a_k]

with boundary virtual indices a_{-1} = a_{n-1} = 1.  The full state is

    |psi> = sum_{s_1,...,s_n} (A^{(1)} A^{(2)} ... A^{(n)})_{s_1,...,s_n} |s_1...s_n>.

All routines operate on right-canonical / mixed-canonical MPS where needed.
"""
from __future__ import annotations

import numpy as np
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def product_mps(bits: str) -> List[np.ndarray]:
    """Return an MPS for a computational-basis product state."""
    tensors = []
    for b in bits:
        T = np.zeros((2, 1, 1))
        T[int(b), 0, 0] = 1.0
        tensors.append(T)
    return tensors


def zero_mps(n: int) -> List[np.ndarray]:
    return product_mps("0" * n)


# ---------------------------------------------------------------------------
# Gate application
# ---------------------------------------------------------------------------

def apply_one_site(mps: List[np.ndarray], U: np.ndarray, k: int) -> None:
    """In-place: apply 2x2 single-qubit gate U on site k."""
    # U[s_out, s_in], A[s_in, a, b] -> [s_out, a, b]
    mps[k] = np.einsum("ij,jab->iab", U, mps[k])


def apply_two_site(
    mps: List[np.ndarray],
    U: np.ndarray,
    k: int,
    chi_max: int,
) -> float:
    """In-place: apply two-qubit gate U (shape 4x4) on sites k, k+1 and
    truncate the resulting bond to bond dimension chi_max.

    Returns the squared truncation error sum_{alpha>chi_max} lambda_alpha^2.
    """
    A = mps[k]      # (2, chi_l, chi_m)
    B = mps[k + 1]  # (2, chi_m, chi_r)
    chi_l, chi_m = A.shape[1], A.shape[2]
    chi_r = B.shape[2]

    # Reshape U from (4,4) -> (2,2,2,2): U[s'_k, s'_{k+1}, s_k, s_{k+1}]
    U4 = U.reshape(2, 2, 2, 2)

    # theta[s'_k, s'_{k+1}, a, c] = sum_{s_k, s_{k+1}, b}
    #     U[s'_k, s'_{k+1}, s_k, s_{k+1}] A[s_k, a, b] B[s_{k+1}, b, c]
    M = np.einsum("iab,jbc->ijac", A, B)
    theta = np.einsum("klij,ijac->klac", U4, M)

    # Reshape to a matrix (s'_k, a) x (s'_{k+1}, c) of size (2*chi_l, 2*chi_r)
    mat = theta.transpose(0, 2, 1, 3).reshape(2 * chi_l, 2 * chi_r)

    # SVD
    Uu, S, Vh = np.linalg.svd(mat, full_matrices=False)

    # Truncate to chi_max singular values
    chi_new = min(chi_max, len(S))
    discarded = float(np.sum(S[chi_new:] ** 2))
    Uu = Uu[:, :chi_new]
    S = S[:chi_new]
    Vh = Vh[:chi_new, :]

    # Reshape back into MPS tensors.  We absorb S into the right tensor so
    # that the left tensor is left-isometric (column-orthogonal).
    new_A = Uu.reshape(2, chi_l, chi_new)
    SVh = (S[:, None] * Vh)  # (chi_new, 2*chi_r)
    new_B = SVh.reshape(chi_new, 2, chi_r).transpose(1, 0, 2)

    mps[k] = new_A
    mps[k + 1] = new_B
    return discarded


# ---------------------------------------------------------------------------
# Conversion / observables
# ---------------------------------------------------------------------------

def mps_to_statevector(mps: List[np.ndarray]) -> np.ndarray:
    """Contract an MPS into the full 2^n statevector (small systems only)."""
    n = len(mps)
    # Start with the first tensor: (s_1, 1, chi_1) -> drop left dim
    psi = mps[0].reshape(2, mps[0].shape[2])  # (s_1, chi_1)
    for k in range(1, n):
        # psi has shape (2^k, chi_k); next tensor (s_{k+1}, chi_k, chi_{k+1})
        nxt = mps[k]  # (s, chi_k, chi_{k+1})
        # Contract over chi_k
        psi = np.einsum("Ab,jbc->Ajc", psi, nxt)
        # merge (A, j) -> 2A
        psi = psi.reshape(psi.shape[0] * 2, psi.shape[2])
    return psi.reshape(-1)


def fidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    """|<a|b>|^2 / (||a||^2 ||b||^2)."""
    overlap = np.vdot(psi_a, psi_b)
    return float(np.abs(overlap) ** 2 / (np.vdot(psi_a, psi_a).real *
                                         np.vdot(psi_b, psi_b).real))


def mps_norm(mps: List[np.ndarray]) -> float:
    psi = mps_to_statevector(mps)
    return float(np.linalg.norm(psi))


# ---------------------------------------------------------------------------
# Canonicalisation and entanglement entropy
# ---------------------------------------------------------------------------

def left_canonicalise(mps: List[np.ndarray]) -> None:
    """Bring the MPS into left-canonical form by sweeping QR from left to right."""
    n = len(mps)
    for k in range(n - 1):
        A = mps[k]                      # (d, chi_l, chi_r)
        d, chi_l, chi_r = A.shape
        Q, R = np.linalg.qr(A.reshape(d * chi_l, chi_r))
        chi_new = Q.shape[1]
        mps[k] = Q.reshape(d, chi_l, chi_new)
        mps[k + 1] = np.einsum("ab,ibc->iac", R, mps[k + 1])


def schmidt_spectrum(mps: List[np.ndarray], cut: int) -> np.ndarray:
    """Return Schmidt singular values across the bond between sites cut-1 and cut.

    Method: contract the MPS into a statevector and SVD across the bipartition.
    Cheap for n <= ~20.
    """
    n = len(mps)
    psi = mps_to_statevector(mps)
    psi /= np.linalg.norm(psi)
    M = psi.reshape(2 ** cut, 2 ** (n - cut))
    s = np.linalg.svd(M, compute_uv=False)
    return s


def entanglement_entropy(mps: List[np.ndarray], cut: int) -> float:
    s = schmidt_spectrum(mps, cut)
    s2 = s ** 2
    s2 = s2[s2 > 1e-15]
    return float(-np.sum(s2 * np.log(s2)))


# ---------------------------------------------------------------------------
# Exact dense simulator (ground truth)
# ---------------------------------------------------------------------------

def exact_apply_one_site(psi: np.ndarray, U: np.ndarray, k: int, n: int) -> np.ndarray:
    psi = psi.reshape([2] * n)
    psi = np.tensordot(U, psi, axes=([1], [k]))
    # tensordot puts the contracted result axis 0 at the front; move back.
    psi = np.moveaxis(psi, 0, k)
    return psi.reshape(-1)


def exact_apply_two_site(psi: np.ndarray, U: np.ndarray, k: int, n: int) -> np.ndarray:
    """Apply 4x4 two-qubit gate on sites k, k+1 to dense statevector."""
    psi = psi.reshape([2] * n)
    U4 = U.reshape(2, 2, 2, 2)
    # Contract physical legs k and k+1
    psi = np.tensordot(U4, psi, axes=([2, 3], [k, k + 1]))
    # tensordot result has new axes (s'_k, s'_{k+1}) at the front; move back.
    psi = np.moveaxis(psi, [0, 1], [k, k + 1])
    return psi.reshape(-1)


# ---------------------------------------------------------------------------
# Standard 2-qubit gates
# ---------------------------------------------------------------------------

def cnot() -> np.ndarray:
    return np.array([[1, 0, 0, 0],
                     [0, 1, 0, 0],
                     [0, 0, 0, 1],
                     [0, 0, 1, 0]], dtype=complex)


def haar_two_qubit(rng: np.random.Generator) -> np.ndarray:
    """A Haar-random 4x4 unitary."""
    Z = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    D = np.diag(R) / np.abs(np.diag(R))
    return Q * D


def parametrised_entangler(theta: float) -> np.ndarray:
    """A two-qubit gate that interpolates from identity (theta=0) to a maximally
    entangling gate (theta=pi/2): exp(-i theta (XX+YY+ZZ)/2 ).

    At theta=pi/2 this is locally equivalent to SWAP; at theta=pi/4 to iSWAP^{1/2}
    which is maximally entangling for typical product inputs.
    """
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    H = (np.kron(X, X) + np.kron(Y, Y) + np.kron(Z, Z)) / 2
    # exp(-i theta H)
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * theta * w)) @ V.conj().T


def single_qubit_rotation(axis: str, angle: float) -> np.ndarray:
    pauli = {
        "x": np.array([[0, 1], [1, 0]], dtype=complex),
        "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "z": np.array([[1, 0], [0, -1]], dtype=complex),
    }[axis]
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return c * np.eye(2) - 1j * s * pauli
