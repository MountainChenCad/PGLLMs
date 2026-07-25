# pgllms/utils.py
"""
Shared Signal Processing Utilities

Shared utility functions for both ISTA and LISTA:
- Measurement matrix construction
- Frequency domain observation preparation
- 1D Non-Maximum Suppression (NMS)

This module eliminates code duplication between ISTA and LISTA.
"""

import numpy as np

NNZ_THRESHOLD = 1e-3        # Threshold for treating a sparse element as non-zero
DIVISION_EPSILON = 1e-10    # Numerical-stability epsilon (avoids division by zero)


def _check_frequency_continuity(freq_indices):
    """
    Check whether frequency indices are continuous and format a description.

    Args:
        freq_indices: Frequency index array

    Returns:
        tuple: (is_continuous, description)
            - is_continuous: bool, whether the indices are continuous
            - description: formatted frequency-range description string
    """
    is_continuous = (len(freq_indices) > 1 and
                     np.all(np.diff(freq_indices) == 1))

    if is_continuous:
        description = f"[{freq_indices[0]}, {freq_indices[-1]}] (continuous)"
    else:
        description = f"discontinuous, {len(freq_indices)} frequency points"

    return is_continuous, description


def build_measurement_matrix(freq_indices, n_aligned, verbose=True):
    """
    Construct partial Fourier measurement matrix A

    Principle:
        Full DFT matrix F (n_alignedxn_aligned) -> fftshift -> select frequency indices -> convert to real form
        A = [[Re(F), -Im(F)]]  (2*mx2*n_aligned)
            [[Im(F),  Re(F)]]
        Normalization: A = A / sqrt(L), where L = ||A^T A||_2 (Lipschitz constant)

    Args:
        freq_indices: Frequency index array (can be discontinuous), must be provided
        n_aligned: Number of aligned points (simulated=1000, measured=500), must be provided
        verbose: Whether to print detailed information

    Returns:
        np.ndarray: Measurement matrix A, shape (2*len(freq_indices), 2*n_aligned)
    """
    freq_indices = np.asarray(freq_indices)

    # Full (unnormalized) DFT matrix, fftshifted to center zero frequency
    F_full = np.fft.fft(np.eye(n_aligned))
    F_shifted = np.fft.fftshift(F_full, axes=0)

    # Select frequency rows by index (supports discontinuous indices)
    F_selected = F_shifted[freq_indices, :]

    # Real-valued form of the (unnormalized) measurement matrix
    A = np.block([
        [F_selected.real, -F_selected.imag],
        [F_selected.imag,  F_selected.real]
    ])

    # Lipschitz constant L = ||A^T A||_2, used to normalize A so that ||A||_2 = 1
    AtA = A.T @ A
    L = np.linalg.norm(AtA, 2)
    A = A / np.sqrt(L)

    freq_size = len(freq_indices)

    # Verify spectral norm after normalization
    spectral_norm = np.linalg.norm(A, 2)

    if verbose:
        print(f"Measurement matrix A constructed:")
        is_continuous, freq_desc = _check_frequency_continuity(freq_indices)
        print(f"  Selected frequency range: {freq_desc}")
        if not is_continuous:
            if len(freq_indices) > 10:
                print(f"    Example: {freq_indices[:5]}...{freq_indices[-5:]}")
            else:
                print(f"    Indices: {freq_indices}")
        print(f"  Number of frequency points: {freq_size}")
        print(f"  HRRP length (n_aligned): {n_aligned}")
        print(f"  A matrix shape: {A.shape}")
        print(f"  Lipschitz constant L = ||A^T A||_2: {L:.6f}")
        print(f"  Normalization factor sqrt(L): {np.sqrt(L):.6f}")
        print(f"  Spectral norm after normalization ||A||_2: {spectral_norm:.6f}")
        print(f"  System type: underdetermined (observation/unknown = {A.shape[0]/A.shape[1]:.4f}, {A.shape[0]/A.shape[1]*100:.1f}%)")

    return A


def prepare_frequency_observation(hrrp_aligned, freq_indices, verbose=True):
    """
    Prepare frequency domain observation vector y

    Pipeline:
        Aligned HRRP -> FFT -> fftshift -> select frequency indices -> convert to real -> normalize

    Args:
        hrrp_aligned: Aligned HRRP (complex), length depends on dataset (simulated=1000, measured=500)
        freq_indices: Frequency index array (can be discontinuous), must be provided
        verbose: Whether to print detailed information

    Returns:
        tuple: (y_real, freq_selected)
            - y_real: Real observation vector, shape (2*len(freq_indices),) **normalized by max(abs(y))**
            - freq_selected: Selected frequency spectrum (complex)
    """
    freq_indices = np.asarray(freq_indices)

    # FFT -> fftshift -> select frequency bins -> real-valued observation
    freq_spectrum = np.fft.fft(hrrp_aligned)
    freq_spectrum_shifted = np.fft.fftshift(freq_spectrum)
    freq_selected = freq_spectrum_shifted[freq_indices]
    y_real = np.concatenate([freq_selected.real, freq_selected.imag])

    # Normalize by max absolute value (critical for stable ISTA/LISTA input scale)
    max_val = np.max(np.abs(y_real))
    if max_val > DIVISION_EPSILON:
        y_real = y_real / max_val

    # Energy retained by the selected frequency bins
    energy_full = np.sum(np.abs(freq_spectrum_shifted)**2)
    energy_selected = np.sum(np.abs(freq_selected)**2)
    energy_ratio = energy_selected / energy_full * 100

    if verbose:
        print(f"Frequency observation vector prepared:")
        is_continuous, freq_desc = _check_frequency_continuity(freq_indices)
        print(f"  Selected frequency range: {freq_desc}")
        print(f"  Number of frequency points: {len(freq_selected)}")
        print(f"  Observation vector y shape: {y_real.shape}")
        print(f"  Energy retention: {energy_ratio:.2f}%")
        print(f"  Max value before normalization: {max_val:.6f}")
        print(f"  Range after normalization: [{np.min(y_real):.6f}, {np.max(y_real):.6f}]")
        print(f"  L2 norm of y: {np.linalg.norm(y_real):.6f}")

    return y_real, freq_selected


def nms_1d(x, window=None):
    """
    1D Non-Maximum Suppression

    Suppresses local non-maxima, keeping only peak positions.

    Args:
        x: 1D signal array (e.g., HRRP magnitude)
        window: Window size for NMS (default from config: 5)

    Returns:
        x_nms: Signal with non-maximum values suppressed to zero
    """
    from configs import POST_PROCESSING

    if window is None:
        window = POST_PROCESSING["nms_window"]

    x_nms = np.zeros_like(x)
    half_win = window // 2
    for i in range(len(x)):
        start = max(0, i - half_win)
        end = min(len(x), i + half_win + 1)
        if x[i] == np.max(x[start:end]):
            x_nms[i] = x[i]
    return x_nms
