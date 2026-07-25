"""ISTA and LISTA models: L1-regularized sparse reconstruction solvers."""

import numpy as np
import time
from pgllms.utils import NNZ_THRESHOLD, DIVISION_EPSILON


def _compute_nnz_count(x, n, n_aligned):
    """
    Count non-zero elements of an HRRP or a generic sparse vector.

    Args:
        x: Real-valued vector (HRRP: length 2*n_aligned, generic: length n)
        n: Total dimension of x
        n_aligned: Aligned HRRP length (used in the HRRP case)

    Returns:
        tuple: (nnz_count, x_complex)
            - nnz_count: number of non-zero elements
            - x_complex: complex representation (HRRP) or the original vector (generic)
    """
    if n == 2 * n_aligned:
        # HRRP case: x is the real representation of a complex signal
        x_complex = x[:n_aligned] + 1j * x[n_aligned:]
        nnz_count = np.sum(np.abs(x_complex) > NNZ_THRESHOLD)
    else:
        # Generic case: x is a real-valued vector
        x_complex = x
        nnz_count = np.sum(np.abs(x) > NNZ_THRESHOLD)

    return nnz_count, x_complex


class ISTAResult:
    """Container for ISTA solver results."""
    def __init__(self):
        self.x_real = None       # Real-valued solution vector
        self.x_complex = None    # Complex solution vector
        self.converged = False   # Whether the solver converged
        self.iterations = 0      # Actual number of iterations run
        self.obj_value = 0.0     # Final objective value
        self.recon_error = 0.0   # Reconstruction error (percent)
        self.nnz_count = 0       # Number of non-zero elements
        self.elapsed_time = 0.0  # Runtime in seconds
        self.history = None      # Per-iteration history


def ista_solve(A, y, lambda_param=0.15, max_iter=1000,
               tol=1e-6, n_aligned=None, verbose=True):
    """
    Solve a sparse reconstruction problem with ISTA.

    Objective:
        min  (1/2)||y - Ax||^2 + lambda*||x||_1
         x

    Algorithm (per iteration):
        1. Gradient descent: x_temp = x - step_size * grad f(x)
        2. Soft thresholding: x_new = S_lambda(x_temp)

    Args:
        A: Measurement matrix, shape (m, n)
        y: Observation vector, shape (m,)
        lambda_param: Sparsity regularization parameter (larger = sparser), default 0.15
        max_iter: Maximum number of iterations, default 1000
        tol: Convergence tolerance, default 1e-6
        n_aligned: Aligned HRRP length (for complex conversion); inferred from
                   A.shape if None. For HRRP sparse reconstruction, A.shape[1] = 2*n_aligned
        verbose: Whether to print detailed information

    Returns:
        ISTAResult: solver result object
    """
    m, n = A.shape
    x = np.zeros(n)

    if n_aligned is None:
        n_aligned = n // 2  # For HRRP: n = 2*n_aligned (real+imag)
        if verbose:
            print(f"  Inferred n_aligned = {n_aligned} (from A.shape[1]={n})")

    # Lipschitz constant and step size
    L = np.linalg.norm(A.T @ A, ord=2)
    step_size = 1.0 / L
    threshold = lambda_param * step_size

    if verbose:
        print("ISTA solver started:")
        print(f"  lambda (sparsity param): {lambda_param}")
        print(f"  max iterations: {max_iter}")
        print(f"  tolerance: {tol}")
        print(f"  n_aligned: {n_aligned}")
        print(f"  Lipschitz constant L: {L:.6f}")
        print(f"  step size: {step_size:.6f}")
        print(f"  soft threshold: {threshold:.6f}")

    history = {
        'obj_values': [],
        'nnz_counts': []
    }

    start_time = time.time()
    converged = False

    for iteration in range(1, max_iter + 1):
        # Gradient descent step
        gradient = A.T @ (A @ x - y)
        x_temp = x - step_size * gradient

        # Soft thresholding (L1 proximal operator)
        x_new = np.sign(x_temp) * np.maximum(np.abs(x_temp) - threshold, 0)

        residual = y - A @ x_new
        data_term = 0.5 * np.sum(residual**2)
        sparse_term = lambda_param * np.sum(np.abs(x_new))
        obj_value = data_term + sparse_term

        # Non-zero count (handles HRRP and generic cases)
        nnz_count, _ = _compute_nnz_count(x_new, n, n_aligned)

        history['obj_values'].append(obj_value)
        history['nnz_counts'].append(nnz_count)

        # Convergence check
        rel_change = np.linalg.norm(x_new - x) / (np.linalg.norm(x) + DIVISION_EPSILON)

        if rel_change < tol:
            converged = True
            x = x_new
            if verbose:
                print(f"  -> Converged at iteration {iteration}, relative change = {rel_change:.6e}")
            break

        x = x_new

        if verbose and iteration % 10 == 0:
            print(f"  iter {iteration:4d}: obj={obj_value:.6e}, nnz={nnz_count:3d}")

    elapsed_time = time.time() - start_time

    # Final metrics (handles HRRP and generic cases)
    nnz_count, x_complex = _compute_nnz_count(x, n, n_aligned)
    recon_error = np.linalg.norm(residual) / np.linalg.norm(y) * 100

    result = ISTAResult()
    result.x_real = x
    result.x_complex = x_complex
    result.converged = converged
    result.iterations = iteration
    result.obj_value = obj_value
    result.recon_error = recon_error
    result.nnz_count = nnz_count
    result.elapsed_time = elapsed_time
    result.history = {k: np.array(v) for k, v in history.items()}

    if verbose:
        print("\nISTA solve finished:")
        print(f"  Converged: {'yes' if converged else 'no (max iterations reached)'}")
        print(f"  Iterations: {iteration}/{max_iter}")
        print(f"  Elapsed time: {elapsed_time*1000:.2f}ms")
        print(f"  Non-zeros: {nnz_count}/{n_aligned}")
        print(f"  Sparsity: {nnz_count/n_aligned*100:.2f}%")
        print(f"  Reconstruction error: {recon_error:.4f}%")
        print(f"  Objective value: {obj_value:.6e}")

    return result


import torch
import torch.nn as nn
import torch.nn.functional as F


class LISTA(nn.Module):
    """
    LISTA: Learned Iterative Shrinkage-Thresholding Algorithm

    Unrolls ISTA iterations into neural network layers; each layer performs
    one ISTA iteration:
    1. Gradient descent step: x_temp = x - alpha * W_e @ (A @ x - y)
    2. Soft thresholding step: x_new = soft_threshold(x_temp, theta)
    """

    def __init__(self, num_layers=10, obs_dim=None, hidden_dim=None,
                 A_matrix=None, theta_init=0.15, alpha_init=0.01):
        """
        Args:
            num_layers: Number of unrolled layers
            obs_dim: Observation dimension
            hidden_dim: Sparse signal dimension
            A_matrix: Measurement matrix, np.ndarray (obs_dim, hidden_dim)
            theta_init: Initial soft-threshold value (default 0.15)
            alpha_init: Initial step-size value (default 0.01)
        """
        super(LISTA, self).__init__()

        self.num_layers = num_layers
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.theta_init = theta_init
        self.alpha_init = alpha_init

        self._init_parameters(A_matrix)

    def _init_parameters(self, A_matrix):
        """
        Initialize learnable parameters (independent per layer):
        - W_e: encoding matrix (hidden_dim, obs_dim)
        - theta: soft threshold
        - alpha: step size
        """
        # Initialize W_e with A^T (transpose of the measurement matrix)
        if A_matrix is not None:
            A_transpose = torch.FloatTensor(A_matrix.T)  # (hidden_dim, obs_dim)
            self.W_e = nn.ParameterList([
                nn.Parameter(A_transpose.clone())
                for _ in range(self.num_layers)
            ])
        else:
            # Fallback: random initialization when A_matrix is None
            self.W_e = nn.ParameterList([
                nn.Parameter(torch.randn(self.hidden_dim, self.obs_dim))
                for _ in range(self.num_layers)
            ])

        # Per-layer soft threshold; log-space parameterization ensures theta = exp(theta_log) > 0
        self.theta_log = nn.Parameter(torch.ones(self.num_layers) * np.log(self.theta_init))

        # Per-layer step size; log-space parameterization ensures alpha = exp(alpha_log) > 0
        self.alpha_log = nn.Parameter(torch.ones(self.num_layers) * np.log(self.alpha_init))

    @property
    def theta(self):
        """Constrained theta (always positive)."""
        return self.theta_log.exp()

    @property
    def alpha(self):
        """Constrained alpha (always positive)."""
        return self.alpha_log.exp()

    def soft_threshold(self, x, threshold):
        """
        Element-wise soft thresholding.

        soft_threshold(x, theta) = sign(x) * max(|x| - theta, 0)

        Args:
            x: Input tensor (batch, hidden_dim)
            threshold: Threshold (scalar)

        Returns:
            Shrunk tensor (batch, hidden_dim)
        """
        return torch.sign(x) * F.relu(torch.abs(x) - threshold)

    def forward(self, y, A):
        """
        Forward pass.

        Args:
            y: Frequency-domain observation (batch, obs_dim=700)
            A: Measurement matrix (obs_dim=700, hidden_dim=2000)

        Returns:
            x: Sparsely reconstructed signal (batch, hidden_dim=2000)
        """
        batch_size = y.size(0)

        # Initialize: x0 = W_e[0] @ y
        x = torch.mm(y, self.W_e[0].T)  # (batch, 700) @ (700, 2000) = (batch, 2000)

        # Unrolled iterations (one per layer)
        for k in range(self.num_layers):
            # Step 1: residual r = A @ x - y
            residual = torch.mm(x, A.T) - y  # (batch, 700)

            # Step 2: gradient descent x_temp = x - alpha_k * W_e[k] @ r
            gradient = torch.mm(residual, self.W_e[k].T)  # (batch, 2000)
            x_temp = x - self.alpha[k] * gradient

            # Step 3: soft thresholding x = shrink(x_temp, theta_k)
            x = self.soft_threshold(x_temp, self.theta[k])

        return x

    def get_params_summary(self):
        """
        Return a summary of the model parameters.

        Returns:
            dict: parameter statistics
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'num_layers': self.num_layers,
            'theta_values': self.theta.detach().cpu().numpy(),
            'alpha_values': self.alpha.detach().cpu().numpy(),
        }
