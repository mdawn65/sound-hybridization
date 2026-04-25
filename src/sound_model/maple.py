"""
Phase 2 — MAPLE: Matching Pursuit Linear Expansion.
Decomposes a target signal as a sparse linear combination of dictionary atoms.

Reference: Matching Pursuit with Time-Frequency Dictionaries (Mallat & Zhang, 1993)
MAPLE = Matching Pursuit Linear Expansion (as used in sound hybridization research)

Core idea:
  Given signal x and dictionary D = {d_1, ..., d_K},
  iteratively find the atom d_i most correlated with the residual,
  subtract its contribution, repeat for n_atoms iterations.
  Result: x ≈ sum_i(c_i * d_i)

For hybridization: decompose SOURCE in terms of TARGET dictionary.
  → coefficients c_i come from source structure
  → atoms d_i come from target timbre
  → reconstruction uses target atoms weighted by source coefficients
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple
import pickle


def normalize_atom(atom: np.ndarray) -> np.ndarray:
    """L2-normalize a dictionary atom."""
    norm = np.linalg.norm(atom)
    return atom / norm if norm > 1e-8 else atom


def build_dictionary(atom_paths: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Load and normalize dictionary atoms from .npy files.
    Returns:
        D: (K, atom_len) array of normalized atoms
        names: list of atom file names
    """
    atoms = []
    names = []
    for p in atom_paths:
        atom = np.load(p).astype(np.float64)
        atoms.append(normalize_atom(atom))
        names.append(Path(p).stem)
    D = np.stack(atoms, axis=0)  # (K, atom_len)
    return D, names


def matching_pursuit(
    signal: np.ndarray,
    dictionary: np.ndarray,
    n_atoms: int = 50,
    n_iterations: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run matching pursuit to decompose `signal` using `dictionary`.

    Args:
        signal: 1D array of length N
        dictionary: (K, atom_len) array — atoms must be normalized
        n_atoms: max number of atoms in the decomposition
        n_iterations: max iterations (early stop if residual < 1e-6)

    Returns:
        coefficients: (n_atoms,) selected coefficients
        atom_indices: (n_atoms,) indices into dictionary
        positions:    (n_atoms,) start sample of each atom in the signal
        residual:     final residual signal
    """
    N = len(signal)
    K, atom_len = dictionary.shape
    stride = max(1, atom_len // 4)
    win_starts = np.arange(0, N - atom_len + 1, stride)  # all valid positions

    residual = signal.copy().astype(np.float64)
    coefficients = []
    atom_indices = []
    positions = []

    for _ in range(min(n_atoms, n_iterations)):
        if N == atom_len:
            correlations = dictionary @ residual  # (K,)
            best_atom_idx = int(np.argmax(np.abs(correlations)))
            best_coef = float(correlations[best_atom_idx])
            best_pos = 0
            residual -= best_coef * dictionary[best_atom_idx]
        else:
            # Build all sliding windows as a view (no copy): shape (P, atom_len)
            windows = np.lib.stride_tricks.sliding_window_view(residual, atom_len)[::stride]
            # All inner products in one BLAS call: (K, atom_len) @ (atom_len, P) → (K, P)
            correlations = dictionary @ windows.T
            flat_idx = int(np.argmax(np.abs(correlations)))
            best_atom_idx, best_pos_idx = np.unravel_index(flat_idx, correlations.shape)
            best_atom_idx = int(best_atom_idx)
            best_pos = int(win_starts[best_pos_idx])
            best_coef = float(correlations[best_atom_idx, best_pos_idx])
            residual[best_pos : best_pos + atom_len] -= best_coef * dictionary[best_atom_idx]

        coefficients.append(best_coef)
        atom_indices.append(best_atom_idx)
        positions.append(best_pos)

        if np.linalg.norm(residual) < 1e-6:
            break

    return np.array(coefficients), np.array(atom_indices), np.array(positions), residual


def reconstruct_from_decomposition(
    coefficients: np.ndarray,
    atom_indices: np.ndarray,
    dictionary: np.ndarray,
    signal_length: int,
    positions: np.ndarray = None,
    use_abs_coef: bool = True,
) -> np.ndarray:
    """
    Reconstruct a signal from MP decomposition.
    Atoms are windowed with a Hann envelope to eliminate click artifacts at boundaries.
    use_abs_coef=True treats coefficients as energy weights (always additive),
    avoiding cancellation from negative coefficients.
    """
    output = np.zeros(signal_length, dtype=np.float64)
    atom_len = dictionary.shape[1]
    window = np.hanning(atom_len)

    for i, (coef, idx) in enumerate(zip(coefficients, atom_indices)):
        idx = int(idx) % len(dictionary)
        if positions is not None:
            pos = int(positions[i])
        elif signal_length == atom_len:
            pos = 0
        else:
            pos = int((idx / len(dictionary)) * (signal_length - atom_len))
        weight = abs(float(coef)) if use_abs_coef else float(coef)
        output[pos : pos + atom_len] += weight * window * dictionary[idx]

    return output


def hybridize(
    source_signal: np.ndarray,
    source_dictionary: np.ndarray,
    target_dictionary: np.ndarray,
    n_atoms: int = 50,
) -> np.ndarray:
    """
    Full MAPLE hybridization:
    1. Decompose source using source dictionary
    2. Reconstruct using target dictionary atoms with source coefficients
    """
    coefs, indices, positions, residual = matching_pursuit(source_signal, source_dictionary, n_atoms)
    hybrid = reconstruct_from_decomposition(coefs, indices, target_dictionary, len(source_signal))
    # Add a fraction of residual to preserve some source character
    hybrid += 0.1 * residual
    # Normalize output
    peak = np.max(np.abs(hybrid))
    if peak > 1e-8:
        hybrid /= peak
    return hybrid.astype(np.float32)


def save_decomposition(path: str, coefs: np.ndarray, indices: np.ndarray, residual: np.ndarray):
    """Cache decomposition results to avoid recomputation."""
    with open(path, "wb") as f:
        pickle.dump({"coefs": coefs, "indices": indices, "residual": residual}, f)


def load_decomposition(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["coefs"], d["indices"], d["residual"]
