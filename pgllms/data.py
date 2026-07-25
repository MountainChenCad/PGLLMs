"""Unified data loading and scattering center feature extraction module."""

import os
import sys

# Standardized project path setup
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import glob
import pickle
import random
from abc import ABC, abstractmethod

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# PyTorch imports for LISTA
import torch
import torch.nn as nn

import configs
from pgllms.prompt import encode_single_sc_set_to_text, encode_all_sc_sets_to_text

# Updated imports for new structure
try:
    from pgllms.models import ista_solve
    from pgllms.utils import build_measurement_matrix, prepare_frequency_observation, nms_1d
except ImportError as e:
    print(f"Warning: Failed to import ISTA modules: {e}")
    ista_solve = None
    build_measurement_matrix = None
    prepare_frequency_observation = None
    nms_1d = None

try:
    from pgllms.models import LISTA
except ImportError as e:
    print(f"Warning: Failed to import LISTA module: {e}")
    LISTA = None


# ---- Helper functions ----

def _normalize_hrrp_internal(hrrp_sample, norm_type="max"):
    """
    Internal HRRP normalization.

    Args:
        hrrp_sample: Complex or real HRRP vector.
        norm_type: "max" (divide by maximum) or "energy" (divide by energy).

    Returns:
        Normalized HRRP.
    """
    # Calculate magnitude for normalization factor
    if np.iscomplexobj(hrrp_sample):
        mag = np.abs(hrrp_sample)
    else:
        mag = hrrp_sample

    if norm_type == "max":
        max_val = np.max(mag)
        if max_val > 1e-9:
            return hrrp_sample / max_val
        else:
            return hrrp_sample
    elif norm_type == "energy":
        energy = np.sqrt(np.sum(mag**2))
        if energy > 1e-9:
            return hrrp_sample / energy
        else:
            return hrrp_sample
    else:
        raise ValueError(f"Unknown normalization type: {norm_type}")


# Global cache for A matrices (dataset-specific)
_CACHED_A_MATRICES = {}


# ---- Abstract base class ----

class BaseFeatureExtractor(ABC):
    """
    Abstract base class for all feature extractors.

    Defines a unified interface and shared functionality:
    - Dataset configuration loading
    - Target HRRP length and frequency indices
    """

    def __init__(self, dataset_key='simulated', verbose=False):
        """
        Args:
            dataset_key: 'simulated' or 'measured'
            verbose: Whether to print debug info
        """
        self.dataset_key = dataset_key
        self.verbose = verbose
        self._load_dataset_config()

    def _load_dataset_config(self):
        """Load dataset-specific configuration from configs.py."""
        from configs import AVAILABLE_DATASETS

        if self.dataset_key not in AVAILABLE_DATASETS:
            raise ValueError(
                f"Unknown dataset: '{self.dataset_key}'. "
                f"Available: {list(AVAILABLE_DATASETS.keys())}"
            )

        self.ds_config = AVAILABLE_DATASETS[self.dataset_key]
        self.freq_indices = self.ds_config['freq_indices']
        self.target_hrrp_len = self.ds_config['target_hrrp_len']

        if self.verbose:
            print(f"[{self.__class__.__name__}] Loaded config for '{self.dataset_key}':")
            print(f"  Target HRRP length: {self.target_hrrp_len}")
            print(f"  Frequency points: {len(self.freq_indices)}")

    @abstractmethod
    def extract_scattering_centers(
        self,
        hrrp_sample,
        max_centers_to_keep=10,
        **kwargs
    ):
        """
        Extract scattering centers (abstract, implemented by subclasses).

        Args:
            hrrp_sample: Complex HRRP vector.
            max_centers_to_keep: Maximum number of centers to keep.
            **kwargs: Method-specific parameters.

        Returns:
            list: Scattering centers as [(position_index, amplitude), ...].
        """
        pass


# ---- Peak Search feature extractor (baseline) ----

class PeakSearchFeatureExtractor(BaseFeatureExtractor):
    """
    Direct spectral peak-search feature extractor (baseline).

    - Finds local maxima directly on the HRRP magnitude spectrum
    - No sparse reconstruction or super-resolution
    - Only normalization and NMS
    """

    def extract_scattering_centers(
        self,
        hrrp_sample,
        max_centers_to_keep=10,
        normalize_hrrp_before_extraction=True,
        normalization_type_for_hrrp="max",
        **kwargs
    ):
        if hrrp_sample is None or len(hrrp_sample) == 0:
            return []

        if normalize_hrrp_before_extraction:
            hrrp_sample = _normalize_hrrp_internal(hrrp_sample, normalization_type_for_hrrp)

        # Adjust to target length (truncate or zero-pad)
        if len(hrrp_sample) != self.target_hrrp_len:
            if len(hrrp_sample) < self.target_hrrp_len:
                hrrp_sample = np.concatenate([
                    hrrp_sample,
                    np.zeros(self.target_hrrp_len - len(hrrp_sample))
                ])
            else:
                hrrp_sample = hrrp_sample[:self.target_hrrp_len]

        mag = np.abs(hrrp_sample)

        threshold_percent = kwargs.get('threshold_percent', 0.15)
        threshold = np.max(mag) * threshold_percent

        # Local maximum search (NMS)
        nms_window = kwargs.get('nms_window', 3)
        if nms_1d is not None:
            mag_nms = nms_1d(mag, window=nms_window)
        else:
            # Fallback simple NMS if module import fails
            mag_nms = mag.copy() # No NMS fallback

        nonzero_indices = np.where(mag_nms > threshold)[0]
        centers = [(int(idx), float(mag_nms[idx])) for idx in nonzero_indices]

        # Sort by amplitude and keep top-K
        centers.sort(key=lambda x: x[1], reverse=True)
        if len(centers) > max_centers_to_keep:
            centers = centers[:max_centers_to_keep]

        return centers


# ---- ISTA feature extractor ----

class ISTAFeatureExtractor(BaseFeatureExtractor):
    """
    ISTA feature extractor (classic iterative sparse optimization).

    - Uses ista_solve from pgllms.models for sparse reconstruction
    - Distance-based NMS (min_distance parameter)
    - Configurable amplitude threshold (amplitude_threshold parameter)
    - Output amplitudes are not normalized
    - Measurement matrix A is cached globally
    """

    def __init__(self, dataset_key='simulated', verbose=False):
        """
        Args:
            dataset_key: 'simulated' or 'measured'
            verbose: Print detailed info
        """
        super().__init__(dataset_key, verbose)

        # Load dataset-specific ISTA hyperparameters as defaults
        self.default_hyperparams = self.ds_config.get('ista_hyperparams', {})

        if self.verbose:
            print(f"  Default ISTA hyperparameters: {self.default_hyperparams}")

    def extract_scattering_centers(
        self,
        hrrp_sample,
        max_centers_to_keep=10,
        normalize_hrrp_before_extraction=True,
        normalization_type_for_hrrp="max",
        **kwargs
    ):
        """
        Extract scattering centers using ISTA.

        Args:
            hrrp_sample: Complex HRRP vector (length should be target_hrrp_len).
            max_centers_to_keep: Maximum number of centers to keep.
            normalize_hrrp_before_extraction: Whether to normalize the HRRP.
            normalization_type_for_hrrp: 'max' or 'energy'.
            **kwargs: Overridable parameters:
                - lambda_param: ISTA L1 regularization coefficient
                - max_iter: Maximum iterations
                - tol: Convergence tolerance
                - amplitude_threshold: Amplitude threshold percentage
                - min_distance: Minimum NMS distance

        Returns:
            list: Scattering centers as [(position_index, amplitude), ...].
        """
        global _CACHED_A_MATRICES

        if hrrp_sample is None or len(hrrp_sample) == 0:
            return []

        if ista_solve is None:
            print("Error: ISTA module not available.")
            return []

        # 1. Normalize (optional)
        if normalize_hrrp_before_extraction:
            hrrp_sample = _normalize_hrrp_internal(hrrp_sample, normalization_type_for_hrrp)

        # 2. Adjust to target length
        if len(hrrp_sample) != self.target_hrrp_len:
            if self.verbose:
                print(f"  Warning: HRRP length mismatch ({len(hrrp_sample)} vs {self.target_hrrp_len}), adjusting...")
            # Pad or truncate
            if len(hrrp_sample) < self.target_hrrp_len:
                hrrp_aligned = np.concatenate([
                    hrrp_sample,
                    np.zeros(self.target_hrrp_len - len(hrrp_sample))
                ])
            else:
                hrrp_aligned = hrrp_sample[:self.target_hrrp_len]
        else:
            hrrp_aligned = hrrp_sample

        # 3. Build frequency observation (dataset-specific freq_indices)
        y_real, _ = prepare_frequency_observation(
            hrrp_aligned,
            freq_indices=self.freq_indices,
            verbose=self.verbose
        )

        # 4. Build/fetch measurement matrix A (cached per dataset)
        cache_key = self.dataset_key
        if cache_key not in _CACHED_A_MATRICES:
            if self.verbose:
                print(f"  Building measurement matrix for dataset '{self.dataset_key}'...")
            _CACHED_A_MATRICES[cache_key] = build_measurement_matrix(
                freq_indices=self.freq_indices,
                n_aligned=self.target_hrrp_len,
                verbose=self.verbose
            )

        A_matrix = _CACHED_A_MATRICES[cache_key]

        # 5. Solve with ISTA; dataset defaults can be overridden via kwargs
        lambda_param = kwargs.get("lambda_param",
                                  self.default_hyperparams.get("lambda_param", 0.15))
        max_iter = kwargs.get("max_iter",
                             self.default_hyperparams.get("max_iter", 100))
        tol = kwargs.get("tol",
                        self.default_hyperparams.get("tol", 1e-6))

        result = ista_solve(
            A_matrix, y_real,
            lambda_param=lambda_param,
            max_iter=max_iter,
            tol=tol,
            n_aligned=self.target_hrrp_len,
            verbose=self.verbose
        )

        # 6. Post-process: thresholding
        x_complex = result.x_complex
        omega_mag = np.abs(x_complex)
        max_val_sc = np.max(omega_mag)

        if max_val_sc < 1e-9:
            return []

        # Amplitude threshold with dataset-specific default
        amplitude_threshold_pct = kwargs.get("amplitude_threshold",
                                            self.default_hyperparams.get("amplitude_threshold", 0.2))
        threshold_val = max_val_sc * amplitude_threshold_pct
        indices = np.where(omega_mag > threshold_val)[0]

        if len(indices) == 0:
            return []

        values = omega_mag[indices]

        # Pair and sort by descending amplitude
        centers = sorted(list(zip(indices, values)), key=lambda x: x[1], reverse=True)

        # 7. Post-process: distance-based NMS
        min_distance = kwargs.get("min_distance",
                                  self.default_hyperparams.get("min_distance", 5))
        if min_distance > 0:
            nms_centers = []
            used_positions = set()
            for pos, amp in centers:
                # Skip if too close to an already selected position
                if any(abs(pos - used_pos) < min_distance for used_pos in used_positions):
                    continue
                nms_centers.append((pos, amp))
                used_positions.add(pos)
            centers = nms_centers

        # 8. Limit number of centers
        if len(centers) > max_centers_to_keep:
            centers = centers[:max_centers_to_keep]

        return centers


# ---- LISTA feature extractor ----

class LISTAFeatureExtractor(BaseFeatureExtractor):
    """
    LISTA feature extractor (learned deep-unrolled network).

    - Uses the LISTA neural network from pgllms.models
    - Window-based NMS (nms_window parameter)
    - Fixed amplitude threshold (threshold_percent parameter)
    - Per-sample normalized output amplitudes
    - Lazy model loading (loaded only once)
    - Supports SNR-specific model loading
    """

    def __init__(self, dataset_key='simulated', snr_db=None, verbose=False):
        """
        Args:
            dataset_key: 'simulated' or 'measured'
            snr_db: SNR in dB; None for the noise-free model
            verbose: Print detailed info
        """
        super().__init__(dataset_key, verbose)
        self.snr_db = snr_db

        if LISTA is None:
            raise ImportError("LISTA module not available. Cannot create LISTAFeatureExtractor.")

        # Load LISTA config (avoids hardcoding)
        self.lista_config = self.ds_config.get('lista_config', {})
        self.obs_dim = self.lista_config.get('obs_dim')
        self.hidden_dim = self.lista_config.get('hidden_dim')
        self.num_layers = self.lista_config.get('num_layers', 10)

        if self.obs_dim is None or self.hidden_dim is None:
            raise ValueError(
                f"LISTA config missing obs_dim or hidden_dim for dataset '{dataset_key}'. "
                f"Check configs.py AVAILABLE_DATASETS['{dataset_key}']['lista_config']"
            )

        # Lazy-load model
        self._model = None
        self._A_tensor = None
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.verbose:
            print(f"  LISTA config: obs_dim={self.obs_dim}, hidden_dim={self.hidden_dim}, layers={self.num_layers}")
            print(f"  SNR: {snr_db}dB" if snr_db is not None else "  SNR: None (clean)")
            print(f"  Device: {self._device}")

    def _load_model(self):
        """Lazy-load the LISTA model (loaded only once)."""
        if self._model is not None:
            return  # already loaded

        # Determine paths from SNR
        suffix = f"_snr{self.snr_db}" if self.snr_db is not None else ""

        # Checkpoint path: generated dynamically from SNR
        if self.snr_db is not None:
            checkpoint_path = f'checkpoints/lista/checkpoint_{self.dataset_key}_snr{self.snr_db}_best.pth'
        else:
            checkpoint_path = f'checkpoints/lista/checkpoint_{self.dataset_key}_best.pth'

        # Measurement matrix path: from the SNR-specific lista_training directory
        matrix_path = f'data_processed/lista_training/{self.dataset_key}{suffix}/measurement_matrix_A.pkl'

        # Fall back to config defaults only when no SNR and dynamic paths do not exist
        if self.snr_db is None and not os.path.exists(matrix_path):
            matrix_path = self.lista_config.get('measurement_matrix_path', matrix_path)
        if self.snr_db is None and not os.path.exists(checkpoint_path):
            checkpoint_path = self.lista_config.get('checkpoint_path', checkpoint_path)

        if self.verbose:
            print(f"  Loading LISTA model from: {checkpoint_path}")
            print(f"  Loading measurement matrix from: {matrix_path}")

        # Load measurement matrix
        if not os.path.exists(matrix_path):
            raise FileNotFoundError(f"Measurement matrix not found: {matrix_path}")

        with open(matrix_path, 'rb') as f:
            A_np = pickle.load(f)
        self._A_tensor = torch.FloatTensor(A_np).to(self._device)

        # Load LISTA model
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"LISTA checkpoint not found: {checkpoint_path}\n"
                f"Please train LISTA first: python pgllms/training.py --dataset_key {self.dataset_key}"
            )

        self._model = LISTA(
            num_layers=self.num_layers,
            obs_dim=self.obs_dim,
            hidden_dim=self.hidden_dim,
            A_matrix=A_np
        ).to(self._device)

        checkpoint = torch.load(checkpoint_path, map_location=self._device)
        self._model.load_state_dict(checkpoint['model_state_dict'])
        self._model.eval()

        if self.verbose:
            print(f"  LISTA model loaded successfully")

    def _generate_frequency_observation(self, hrrp_sample):
        """
        Generate frequency observation (supports non-contiguous frequencies).

        Args:
            hrrp_sample: Time-domain HRRP (complex vector).

        Returns:
            y_real: Observation vector with real and imaginary parts concatenated.
        """
        # FFT + fftshift (must be consistent with build_measurement_matrix)
        Y_freq = np.fft.fft(hrrp_sample)
        Y_freq_shifted = np.fft.fftshift(Y_freq)

        # Select frequencies via freq_indices (supports non-contiguous)
        Y_selected = Y_freq_shifted[self.freq_indices]

        # Concatenate real and imaginary parts
        y_real = np.concatenate([Y_selected.real, Y_selected.imag])

        # Normalize
        max_val = np.max(np.abs(y_real))
        if max_val > 1e-8:
            y_real = y_real / max_val

        return y_real

    def extract_scattering_centers(
        self,
        hrrp_sample,
        max_centers_to_keep=10,
        **kwargs
    ):
        """
        Extract scattering centers using LISTA.

        Args:
            hrrp_sample: Complex HRRP vector (length should be target_hrrp_len).
            max_centers_to_keep: Maximum number of centers to keep.
            **kwargs: Configurable parameters:
                - threshold_percent: Amplitude threshold percentage (default: 0.20)
                - nms_window: NMS window size (default: 5)
                - return_reconstruction: Also return the LISTA-reconstructed sparse signal (default: False)

        Returns:
            If return_reconstruction=False (default):
                list: [(position_index, normalized_amplitude), ...]
                      Note: LISTA outputs are normalized per sample; max amplitude = 1.0
            If return_reconstruction=True:
                tuple: (centers_list, x_reconstructed)
                      - centers_list: Scattering center list
                      - x_reconstructed: LISTA-reconstructed complex signal (length = target_hrrp_len)
        """
        if hrrp_sample is None or len(hrrp_sample) == 0:
            return []

        # Lazy-load model
        self._load_model()

        # Adjust to target length
        if len(hrrp_sample) != self.target_hrrp_len:
            if self.verbose:
                print(f"  Warning: HRRP length mismatch ({len(hrrp_sample)} vs {self.target_hrrp_len}), adjusting...")
            if len(hrrp_sample) < self.target_hrrp_len:
                hrrp_sample = np.concatenate([
                    hrrp_sample,
                    np.zeros(self.target_hrrp_len - len(hrrp_sample))
                ])
            else:
                hrrp_sample = hrrp_sample[:self.target_hrrp_len]

        # Generate frequency observation
        y_real = self._generate_frequency_observation(hrrp_sample)
        y_tensor = torch.FloatTensor(y_real).unsqueeze(0).to(self._device)  # (1, obs_dim)

        # LISTA inference
        with torch.no_grad():
            x_pred = self._model(y_tensor, self._A_tensor)

        x_pred_np = x_pred.cpu().numpy()[0]  # (hidden_dim,)

        # Reconstruct complex signal (first half real, second half imaginary)
        x_complex = x_pred_np[:self.target_hrrp_len] + 1j * x_pred_np[self.target_hrrp_len:]

        # Post-process: thresholding
        threshold_percent = kwargs.get('threshold_percent', 0.20)
        max_amp = np.max(np.abs(x_complex))
        threshold = max_amp * threshold_percent

        # Post-process: window-based NMS
        nms_window = kwargs.get('nms_window', 5)
        amplitudes = np.abs(x_complex)
        suppressed = np.zeros_like(x_complex)
        n = len(x_complex)
        half_window = nms_window // 2

        for i in range(n):
            start = max(0, i - half_window)
            end = min(n, i + half_window + 1)
            # Keep only the local maximum within the window
            if amplitudes[i] == np.max(amplitudes[start:end]) and amplitudes[i] > threshold:
                suppressed[i] = x_complex[i]

        # Extract scattering centers
        nonzero_indices = np.where(np.abs(suppressed) > 1e-10)[0]
        centers = [(int(idx), float(np.abs(suppressed[idx]))) for idx in nonzero_indices]

        # Sort by descending amplitude
        centers.sort(key=lambda x: x[1], reverse=True)

        # Limit number of centers
        centers = centers[:max_centers_to_keep]

        # Per-sample normalization (LISTA-specific)
        if centers:
            max_amp_in_centers = max(c[1] for c in centers)
            if max_amp_in_centers > 1e-10:
                centers = [(idx, amp / max_amp_in_centers) for idx, amp in centers]

        # Return according to return_reconstruction
        return_reconstruction = kwargs.get('return_reconstruction', False)
        if return_reconstruction:
            return centers, x_complex
        else:
            return centers


# ---- Factory function and backward-compatible interface ----

def create_feature_extractor(method, dataset_key='simulated', snr_db=None, verbose=False):
    """
    Factory function: create a feature extractor instance.

    Args:
        method: 'ista', 'lista', or 'peak'
        dataset_key: 'simulated' or 'measured'
        snr_db: SNR in dB; None for the noise-free model (LISTA only)
        verbose: Whether to print debug info

    Returns:
        An instance of a BaseFeatureExtractor subclass.

    Raises:
        ValueError: Unknown method name.
    """
    if method == 'ista':
        return ISTAFeatureExtractor(dataset_key=dataset_key, verbose=verbose)
    elif method == 'lista':
        return LISTAFeatureExtractor(dataset_key=dataset_key, snr_db=snr_db, verbose=verbose)
    elif method == 'peak':
        return PeakSearchFeatureExtractor(dataset_key=dataset_key, verbose=verbose)
    else:
        raise ValueError(f"Unknown method: '{method}'. Choose 'ista', 'lista', or 'peak'.")


def extract_scattering_centers(hrrp_sample, method='ista', dataset_key='simulated', **kwargs):
    """
    Backward-compatible functional interface.

    Args:
        hrrp_sample: Complex HRRP vector.
        method: 'ista' or 'lista'
        dataset_key: 'simulated' or 'measured'
        **kwargs: Parameters passed to the extractor.

    Returns:
        list: Scattering centers as [(position_index, amplitude), ...].
    """
    extractor = create_feature_extractor(method, dataset_key)
    return extractor.extract_scattering_centers(hrrp_sample, **kwargs)


def get_target_label_from_filename(filename, prefix_len=None):
    base = os.path.basename(filename);
    return base[:prefix_len] if prefix_len else base.split('_')[0]


def add_noise(signal, snr_db):
    """
    Add complex white Gaussian noise to the signal.
    SNR = 10 * log10(P_signal / P_noise)
    """
    if snr_db is None:
        return signal

    P_signal = np.mean(np.abs(signal) ** 2)
    P_noise = P_signal / (10 ** (snr_db / 10.0))

    # Complex noise: P_noise split equally between real and imaginary parts
    noise_std = np.sqrt(P_noise / 2)
    noise = noise_std * (np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape))

    return signal + noise


def load_and_preprocess_mat_files(dataset_config, target_hrrp_length, max_samples_per_dataset=None, snr_db=None):
    dataset_path = dataset_config["path"];
    data_var = dataset_config["data_var"]
    label_prefix_len = dataset_config.get("label_prefix_len")
    hrrp_vectors, labels = [], []
    mat_files_all = glob.glob(os.path.join(dataset_path, "*.mat"))
    if not mat_files_all: print(f"Warning: No .mat files in {dataset_path}."); return np.array([]), np.array([])

    mat_files_to_process = mat_files_all
    if max_samples_per_dataset and len(mat_files_all) > max_samples_per_dataset:
        current_random_state = getattr(configs, 'RANDOM_STATE', None)
        if current_random_state is not None: random.seed(current_random_state)
        mat_files_to_process = random.sample(mat_files_all, max_samples_per_dataset)

    for filepath in tqdm(mat_files_to_process, desc=f"Loading .mat ({os.path.basename(dataset_path)})", leave=False,
                         unit="file"):
        try:
            raw_mat_data = loadmat(filepath)[data_var].flatten()
            # Detect dB magnitude data (real-valued float) vs complex I/Q data
            if not np.iscomplexobj(raw_mat_data) and np.issubdtype(raw_mat_data.dtype, np.floating):
                raw_mat_data = 10 ** (raw_mat_data / 20.0)
            hrrp_vector_complex = raw_mat_data.astype(complex)
            hrrp_vector = hrrp_vector_complex

            if len(hrrp_vector) < 10: continue

            if len(hrrp_vector) < target_hrrp_length:
                # Concatenate supports complex + float (zeros), results in complex
                hrrp_vector = np.concatenate((hrrp_vector, np.zeros(target_hrrp_length - len(hrrp_vector))))
            elif len(hrrp_vector) > target_hrrp_length:
                hrrp_vector = hrrp_vector[:target_hrrp_length]

            # Apply noise if snr_db is specified
            if snr_db is not None:
                hrrp_vector = add_noise(hrrp_vector, snr_db)

            hrrp_vectors.append(hrrp_vector)
            labels.append(get_target_label_from_filename(filepath, label_prefix_len))
        except Exception as e:
            print(f"Warning: Failed to process file {filepath}: {e}; skipped.")

    if not hrrp_vectors: print(f"Error: No valid HRRP loaded from {dataset_path}.")
    return np.array(hrrp_vectors), np.array(labels)


def prepare_npy_data_and_scattering_centers(config):  # config here is the CurrentRunConfig object
    # Only process the dataset specified in config.dataset_key
    current_dataset_key = getattr(config, 'dataset_key', None)

    if current_dataset_key:
        # Process only the specified dataset
        datasets_to_process = {current_dataset_key: config.AVAILABLE_DATASETS[current_dataset_key]}
        print(f"Processing only dataset: {current_dataset_key}")
    else:
        # Fallback: process all datasets (backward compatibility)
        datasets_to_process = config.AVAILABLE_DATASETS
        print("Warning: No dataset_key specified, processing all datasets")

    for dataset_key, dataset_conf in datasets_to_process.items():

        # Handle SNR-specific processing path
        snr_suffix = ""
        snr_db = getattr(config, 'snr_db', None)
        if snr_db is not None:
            snr_suffix = f"_snr{snr_db}"

        # MODIFIED: Access SC config from config.sc_extraction_config
        current_sc_extraction_config = config.sc_extraction_config
        sc_method = current_sc_extraction_config.get("method", "ista")
        
        # Append method to SC filenames to separate caches
        sc_train_filename = f"X_train_scatter_centers_{sc_method}.pkl"
        sc_test_filename = f"X_test_scatter_centers_{sc_method}.pkl"

        processed_path = os.path.join(config.PROCESSED_DATA_DIR, "fsl_data", dataset_key)
        os.makedirs(processed_path, exist_ok=True)

        # Use subdirectory structure to organize files by dataset
        paths = {}
        paths["X_train"] = os.path.join(processed_path, "train_hrrp.npy")
        paths["y_train"] = os.path.join(processed_path, "train_labels.npy")
        paths["X_test"] = os.path.join(processed_path, "test_hrrp.npy")
        paths["y_test"] = os.path.join(processed_path, "test_labels.npy")
        paths["label_encoder"] = os.path.join(processed_path, "label_encoder.pkl")
        paths["test_filenames"] = os.path.join(processed_path, "test_filenames.pkl")

        # Add SC paths with method suffix for ISTA/LISTA separation
        # Use folder structure: .../{dataset}/{method}/train_sc.pkl
        paths["X_train_scatter_centers"] = os.path.join(processed_path, sc_method, "train_sc.pkl")
        paths["X_test_scatter_centers"] = os.path.join(processed_path, sc_method, "test_sc.pkl")

        hrrp_files_exist = all(os.path.exists(p) for p in
                               [paths["X_train"], paths["y_train"], paths["X_test"], paths["y_test"],
                                paths["label_encoder"]])

        sc_files_exist = current_sc_extraction_config["enabled"] and \
                         all(os.path.exists(paths[p_sc]) for p_sc in
                             ["X_train_scatter_centers", "X_test_scatter_centers"])

        regenerate_hrrp = config.PREPROCESS_MAT_TO_NPY or not hrrp_files_exist
        # If SNR is set, we almost certainly want to regenerate unless explicitly sure,
        # but the path uniqueness handles the "freshness".
        # If the file exists in the SNR-specific folder, we assume it's correct.

        regenerate_sc = current_sc_extraction_config["enabled"] and (regenerate_hrrp or not sc_files_exist)

        if regenerate_hrrp:
            print(f"Generating/regenerating .npy files for dataset '{dataset_key}' (SNR={snr_db})...")
            max_samples = dataset_conf.get("max_samples_to_load", None)  # Use dataset specific max_samples

            # Use dataset-specific target_hrrp_len (simulated=1000, measured=500)
            target_hrrp_len = dataset_conf.get('target_hrrp_len', config.TARGET_HRRP_LENGTH)
            print(f"  Dataset '{dataset_key}' target HRRP length: {target_hrrp_len}")

            all_X_h, all_y_o = load_and_preprocess_mat_files(dataset_conf, target_hrrp_len, max_samples, snr_db=snr_db)
            if all_X_h.size == 0: print(f"Failed to load data for dataset '{dataset_key}'."); continue

            le = LabelEncoder().fit(all_y_o);
            all_y_e = le.transform(all_y_o)
            with open(paths["label_encoder"], 'wb') as f:
                pickle.dump(le, f)

            # Collect processed file list (used to match pkl files)
            dataset_path = dataset_conf["path"]
            mat_files_all = glob.glob(os.path.join(dataset_path, "*.mat"))
            mat_files_all.sort()  # keep ordering consistent

            # Dynamic split
            print(f"  Using dynamic split mode (random_state={config.RANDOM_STATE})")

            indices = np.arange(len(all_X_h));
            test_s = config.TEST_SPLIT_SIZE
            unique_labels, counts = np.unique(all_y_e, return_counts=True)
            can_stratify = len(unique_labels) > 1 and not np.any(counts < 2)

            if len(all_X_h) > 0 and len(all_X_h) * test_s < 1: test_s = 1.0 / len(all_X_h) if len(all_X_h) > 0 else 0

            if len(all_X_h) > 1:
                tr_idx, te_idx = train_test_split(indices, test_size=test_s, random_state=config.RANDOM_STATE,
                                                  stratify=all_y_e if can_stratify else None)
            elif len(all_X_h) == 1:
                tr_idx, te_idx = indices, np.array([], dtype=int)
            else:  # len(all_X_h) == 0
                tr_idx, te_idx = np.array([], dtype=int), np.array([], dtype=int)

            X_tr_h, y_tr_e = all_X_h[tr_idx], all_y_e[tr_idx]
            X_te_h, y_te_e = all_X_h[te_idx], all_y_e[te_idx]

            # Save test-set filename mapping (dynamic split mode)
            if len(te_idx) > 0 and len(mat_files_all) > 0:
                test_filenames_path = os.path.join(processed_path, "test_filenames.pkl")
                test_filenames_list = [mat_files_all[i] for i in te_idx if i < len(mat_files_all)]
                with open(test_filenames_path, 'wb') as f:
                    pickle.dump({
                        'test_filenames': test_filenames_list,
                        'source': 'dynamic_split',
                        'count': len(test_filenames_list)
                    }, f)

            np.save(paths["X_train"], X_tr_h);
            np.save(paths["y_train"], y_tr_e)
            np.save(paths["X_test"], X_te_h);
            np.save(paths["y_test"], y_te_e)
            print(f"HRRP .npy saved (meta-train/support pool: {X_tr_h.shape[0]}, meta-test/query set: {X_te_h.shape[0]})")

        if regenerate_sc:
            if not regenerate_hrrp:
                X_tr_h = np.load(paths["X_train"], allow_pickle=True) if os.path.exists(paths["X_train"]) else np.array(
                    [])
                X_te_h = np.load(paths["X_test"], allow_pickle=True) if os.path.exists(paths["X_test"]) else np.array(
                    [])

            # MODIFIED: sc_cfg is now current_sc_extraction_config
            sc_cfg = current_sc_extraction_config
            sc_method = sc_cfg.get("method", "ista")
            print(f"Extracting/re-extracting scattering centers for '{dataset_key}' (method: {sc_method})...")

            # Get dataset-specific ISTA hyperparameters as defaults
            if sc_method == "ista":
                from configs import get_ista_hyperparams
                ista_hyperparams = get_ista_hyperparams(dataset_key)

                # Merge: dataset defaults + user overrides
                sc_params = {
                    "method": "ista",
                    "dataset_key": dataset_key,
                    **ista_hyperparams,  # dataset-specific defaults
                    **{k: v for k, v in sc_cfg.items() if v is not None and k != 'method'}  # user overrides
                }
                print(f"  Using ISTA parameters (from dataset config): lambda={ista_hyperparams.get('lambda_param')}, "
                      f"threshold={ista_hyperparams.get('amplitude_threshold')}, "
                      f"min_distance={ista_hyperparams.get('min_distance')}")
            else:
                # LISTA or other methods
                sc_params = {
                    "method": sc_method,
                    "dataset_key": dataset_key,
                    **{k: v for k, v in sc_cfg.items() if v is not None}
                }

            print(f"  Max scattering centers: {sc_params.get('max_centers_to_keep', 10)}")

            # Use dataset-specific extractor for ISTA method
            if sc_method == "ista":
                # Create dataset-specific ISTA extractor
                ista_extractor = ISTAFeatureExtractor(dataset_key=dataset_key, verbose=False)
                print(f"  Using ISTAFeatureExtractor for dataset '{dataset_key}'")
                print(f"    Target HRRP length: {ista_extractor.target_hrrp_len}")
                print(f"    Frequency points: {len(ista_extractor.freq_indices)}")

                def extract_wrapper(h_sample):
                    # Remove 'method' and 'dataset_key' from sc_params since extractor already has them
                    params_copy = {k: v for k, v in sc_params.items() if k not in ['method', 'dataset_key']}
                    return ista_extractor.extract_scattering_centers(h_sample, **params_copy)
            else:
                # Fallback to old interface for LISTA or other methods
                def extract_wrapper(h_sample):
                    return extract_scattering_centers(h_sample, **sc_params)

            if X_tr_h.size > 0:
                X_tr_sc = [extract_wrapper(h) for h in
                           tqdm(X_tr_h, desc=f"Extracting train SCs ({dataset_key})", leave=False, unit="samp")]
                os.makedirs(os.path.dirname(paths["X_train_scatter_centers"]), exist_ok=True)
                with open(paths["X_train_scatter_centers"], 'wb') as f:
                    pickle.dump(X_tr_sc, f)
                print(f"Train SCs .pkl updated (count: {len(X_tr_sc)})")
            else:
                os.makedirs(os.path.dirname(paths["X_train_scatter_centers"]), exist_ok=True)
                with open(paths["X_train_scatter_centers"], 'wb') as f:
                    pickle.dump([], f)

            if X_te_h.size > 0:
                X_te_sc = [extract_wrapper(h) for h in
                           tqdm(X_te_h, desc=f"Extracting test SCs ({dataset_key})", leave=False, unit="samp")]
                os.makedirs(os.path.dirname(paths["X_test_scatter_centers"]), exist_ok=True)
                with open(paths["X_test_scatter_centers"], 'wb') as f:
                    pickle.dump(X_te_sc, f)
                print(f"Test SCs .pkl updated (count: {len(X_te_sc)})")
            else:
                os.makedirs(os.path.dirname(paths["X_test_scatter_centers"]), exist_ok=True)
                with open(paths["X_test_scatter_centers"], 'wb') as f:
                    pickle.dump([], f)

        elif current_sc_extraction_config["enabled"]:
            print(f"Dataset '{dataset_key}': skipping SC extraction (files exist, no regeneration needed).")
        else:
            print(f"Dataset '{dataset_key}': skipping SC extraction (disabled).")

        if not regenerate_hrrp and not regenerate_sc and current_sc_extraction_config["enabled"]:
            print(f"Dataset '{dataset_key}': HRRP and SC files already exist; no update needed.")
        elif not regenerate_hrrp and not current_sc_extraction_config["enabled"]:
            print(f"Dataset '{dataset_key}': HRRP files exist; SC extraction disabled.")

    print("Data preparation completed.")


def load_npy_data_internal(dataset_name_key, config,
                           paths_dict):  # config not directly used here, but kept for signature
    try:
        # Load test data (required)
        X_test = np.load(paths_dict["X_test"], allow_pickle=True)
        y_test_encoded = np.load(paths_dict["y_test"], allow_pickle=True)

        # Load train data (optional)
        X_train = None
        y_train_encoded = None
        if os.path.exists(paths_dict["X_train"]) and os.path.exists(paths_dict["y_train"]):
            X_train = np.load(paths_dict["X_train"], allow_pickle=True)
            y_train_encoded = np.load(paths_dict["y_train"], allow_pickle=True)

        # Check if labels are already strings (original) or integers (encoded)
        # If first element is string, labels are already in original form
        is_already_string = isinstance(y_test_encoded[0], str) if len(y_test_encoded) > 0 else False

        if is_already_string:
            # Labels are already strings, no need to decode
            y_test_original = y_test_encoded
            y_train_original = y_train_encoded if y_train_encoded is not None else np.array([])

            # Handle mixed format: train labels may be encoded integers while test are strings
            if (y_train_original is not None and len(y_train_original) > 0
                    and not isinstance(y_train_original.flat[0], str)):
                if os.path.exists(paths_dict["label_encoder"]):
                    with open(paths_dict["label_encoder"], 'rb') as f:
                        existing_le = pickle.load(f)
                    y_train_original = existing_le.inverse_transform(y_train_original.astype(int))

            # Create label encoder from string labels
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            label_encoder.fit(y_test_encoded)
            class_names = list(label_encoder.classes_)
            print(f"  Labels are already strings; created LabelEncoder: {len(class_names)} classes {class_names}")
        else:
            # Labels are encoded integers, need label encoder to decode
            if os.path.exists(paths_dict["label_encoder"]):
                with open(paths_dict["label_encoder"], 'rb') as f:
                    label_encoder = pickle.load(f)
            else:
                # Cannot decode without label encoder
                raise ValueError("Labels are encoded but label_encoder.pkl is missing")

            class_names = list(label_encoder.classes_)
            y_train_original = label_encoder.inverse_transform(y_train_encoded) if y_train_encoded is not None and y_train_encoded.size > 0 else np.array([])
            y_test_original = label_encoder.inverse_transform(y_test_encoded) if y_test_encoded.size > 0 else np.array([])

        return X_train, y_train_original, X_test, y_test_original, label_encoder, class_names
    except Exception as e:
        print(f"Error loading HRRP .npy or LabelEncoder for '{dataset_name_key}': {e}")
        import traceback
        traceback.print_exc()
        return (None,) * 6


def load_processed_data(dataset_name_key, config, load_scattering_centers=True):  # config is CurrentRunConfig
    # Handle SNR-specific processing path
    snr_suffix = ""
    snr_db = getattr(config, 'snr_db', None)
    if snr_db is not None:
        snr_suffix = f"_snr{snr_db}"

    # Get method for SC filename
    current_sc_extraction_config = config.sc_extraction_config
    sc_method = current_sc_extraction_config.get("method", "ista")

    # Use subdirectory structure to match prepare_npy_data_and_scattering_centers
    processed_path = os.path.join(config.PROCESSED_DATA_DIR, "fsl_data", dataset_name_key + snr_suffix)

    # Update paths to match new naming convention
    paths = {}
    paths["X_train"] = os.path.join(processed_path, "train_hrrp.npy")
    paths["y_train"] = os.path.join(processed_path, "train_labels.npy")
    paths["X_test"] = os.path.join(processed_path, "test_hrrp.npy")
    paths["y_test"] = os.path.join(processed_path, "test_labels.npy")
    paths["label_encoder"] = os.path.join(processed_path, "label_encoder.pkl")

    # Add SC paths with method suffix for ISTA/LISTA separation
    # New structure: .../{method}/test_sc.pkl
    paths["X_train_scatter_centers"] = os.path.join(processed_path, sc_method, "train_sc.pkl")
    paths["X_test_scatter_centers"] = os.path.join(processed_path, sc_method, "test_sc.pkl")

    # Check which files exist
    test_files = [paths["X_test"], paths["y_test"]]
    train_files = [paths["X_train"], paths["y_train"]]

    test_files_exist = all(os.path.exists(p) for p in test_files)
    train_files_exist = all(os.path.exists(p) for p in train_files)
    label_encoder_exists = os.path.exists(paths["label_encoder"])

    # For inference, we only need test files
    if not test_files_exist:
        print(f"Error: Incomplete test files for {dataset_name_key} in {processed_path}")
        print(f"  Missing files: {[p for p in test_files if not os.path.exists(p)]}")
        return (None,) * 8

    # Label encoder is required (can be created from test data if needed)
    if not label_encoder_exists:
        print(f"Warning: {dataset_name_key} is missing label_encoder.pkl; it will be created from the test set")

    if not train_files_exist:
        print(f"Note: {dataset_name_key} is missing train files; loading test set only (inference mode)")

    X_tr_h, y_tr_o, X_te_h, y_te_o, le, c_names = load_npy_data_internal(dataset_name_key, config, paths)
    if X_tr_h is None and X_te_h is None: return (None,) * 8

    X_tr_sc, X_te_sc = [], []
    # MODIFIED: Access SC config from config.sc_extraction_config
    if load_scattering_centers and config.sc_extraction_config["enabled"]:
        try:
            if os.path.exists(paths["X_train_scatter_centers"]):
                with open(paths["X_train_scatter_centers"], 'rb') as f: X_tr_sc = pickle.load(f)
            # Add similar check for X_tr_h as below for X_te_h if needed

            if os.path.exists(paths["X_test_scatter_centers"]):
                with open(paths["X_test_scatter_centers"], 'rb') as f: X_te_sc = pickle.load(f)
            if X_te_h is not None and X_te_h.size > 0 and not X_te_sc:
                print(f"Warning: Test scattering center data for {dataset_name_key} is empty or not loaded, but HRRP test data exists.")

        except Exception as e:
            print(f"Error loading SC files for '{dataset_name_key}': {e}");
            X_tr_sc, X_te_sc = [], []

    return X_tr_h, y_tr_o, X_te_h, y_te_o, X_tr_sc, X_te_sc, le, c_names


def build_fsl_tasks(
        X_data_pool_hrrp, y_data_pool_original, X_data_pool_sc_list,
        label_encoder, fsl_config, sc_encoding_config, sc_extraction_config,
        random_state,
        data_pool_filenames=None
):
    np.random.seed(random_state)
    random.seed(random_state)

    n_way = fsl_config["n_way"]
    k_shot_support = fsl_config["k_shot_support"]
    q_shot_query = fsl_config["q_shot_query"]
    num_tasks = fsl_config["num_fsl_tasks"]

    tasks = []

    if X_data_pool_hrrp is None or X_data_pool_hrrp.size == 0:
        print("Warning (build_fsl_tasks): Provided data pool is empty. Cannot create tasks.")
        return []

    if sc_extraction_config["enabled"] and X_data_pool_sc_list is None:
        X_data_pool_sc_list = [[] for _ in range(len(X_data_pool_hrrp))]

    if sc_extraction_config["enabled"] and X_data_pool_sc_list is not None and len(X_data_pool_hrrp) != len(
            X_data_pool_sc_list):
        print(
            f"Warning (build_fsl_tasks): HRRP data pool ({len(X_data_pool_hrrp)}) and SC list ({len(X_data_pool_sc_list)}) length mismatch.")
        if len(X_data_pool_sc_list) < len(X_data_pool_hrrp):
            X_data_pool_sc_list.extend([[] for _ in range(len(X_data_pool_hrrp) - len(X_data_pool_sc_list))])
        else:
            X_data_pool_sc_list = X_data_pool_sc_list[:len(X_data_pool_hrrp)]

    unique_pool_classes = np.unique(y_data_pool_original)
    pool_class_indices = {cls: np.where(y_data_pool_original == cls)[0] for cls in unique_pool_classes}
    valid_classes_for_task_sampling = [
        cls for cls in unique_pool_classes if len(pool_class_indices[cls]) >= (k_shot_support + q_shot_query)
    ]

    if len(valid_classes_for_task_sampling) < n_way:
        print(
            f"Warning (build_fsl_tasks): Classes with at least K+Q ({k_shot_support + q_shot_query}) samples "
            f"({len(valid_classes_for_task_sampling)}) are fewer than N-way ({n_way}).")
        return []

    for task_idx in tqdm(range(num_tasks), desc="Building FSL tasks", leave=False, unit="task"):
        task_support_hrrp_actual_samples, task_support_sc_list_actual_samples, task_support_labels_actual_samples = [], [], []
        task_query_hrrp_list, task_query_sc_list_list, task_query_labels_list = [], [], []
        task_support_sc_texts_for_prompt = []
        task_support_labels_for_prompt = []

        if len(valid_classes_for_task_sampling) < n_way: break
        selected_classes_for_task = np.random.choice(valid_classes_for_task_sampling, size=n_way, replace=False)

        current_task_fully_valid = True
        task_query_filenames = []
        for cls_name in selected_classes_for_task:
            class_specific_pool_indices = pool_class_indices[cls_name]

            if len(class_specific_pool_indices) < (k_shot_support + q_shot_query):
                current_task_fully_valid = False;
                break

            selected_indices_for_class_in_pool = np.random.choice(
                class_specific_pool_indices, size=(k_shot_support + q_shot_query), replace=False
            )

            np.random.shuffle(selected_indices_for_class_in_pool)
            current_class_support_indices = selected_indices_for_class_in_pool[:k_shot_support]
            current_class_query_indices = selected_indices_for_class_in_pool[k_shot_support:]

            task_support_hrrp_actual_samples.extend(X_data_pool_hrrp[current_class_support_indices])
            task_support_labels_actual_samples.extend(y_data_pool_original[current_class_support_indices])
            if X_data_pool_sc_list and sc_extraction_config["enabled"]:
                task_support_sc_list_actual_samples.extend(
                    [X_data_pool_sc_list[i] for i in current_class_support_indices])
            else:
                task_support_sc_list_actual_samples.extend([[] for _ in current_class_support_indices])

            task_query_hrrp_list.extend(X_data_pool_hrrp[current_class_query_indices])
            task_query_labels_list.extend(y_data_pool_original[current_class_query_indices])
            if X_data_pool_sc_list and sc_extraction_config["enabled"]:
                task_query_sc_list_list.extend([X_data_pool_sc_list[i] for i in current_class_query_indices])
            else:
                task_query_sc_list_list.extend([[] for _ in current_class_query_indices])

            if k_shot_support == 1 and sc_extraction_config["enabled"]:  # single sample: encode directly to text
                class_k_support_sc_texts = []
                for idx in current_class_support_indices:
                    sc_list = X_data_pool_sc_list[idx] if X_data_pool_sc_list else []
                    sc_text = encode_single_sc_set_to_text(sc_list, sc_encoding_config)
                    class_k_support_sc_texts.append(sc_text)

                task_support_sc_texts_for_prompt.append(class_k_support_sc_texts)
                task_support_labels_for_prompt.append(cls_name)
            elif k_shot_support > 1 and sc_extraction_config["enabled"]:  # multiple samples: use all directly
                class_k_support_sc_texts = []

                # Collect all support samples of the current class
                for idx in current_class_support_indices:
                    sc_list = X_data_pool_sc_list[idx] if X_data_pool_sc_list else []
                    sc_text = encode_single_sc_set_to_text(sc_list, sc_encoding_config)
                    class_k_support_sc_texts.append(sc_text)

                # Use all samples directly (no clustering)
                task_support_sc_texts_for_prompt.append(class_k_support_sc_texts)
                task_support_labels_for_prompt.append(cls_name)
            elif not sc_extraction_config["enabled"] and k_shot_support > 0:
                task_support_sc_texts_for_prompt.append("Scattering center information unavailable (extraction disabled)")
                task_support_labels_for_prompt.append(cls_name)
            if data_pool_filenames is not None:
                cls_query_filenames = [data_pool_filenames[i] for i in current_class_query_indices]
                task_query_filenames.extend(cls_query_filenames)
        if not current_task_fully_valid: continue

        task_query_sc_texts = encode_all_sc_sets_to_text(task_query_sc_list_list, sc_encoding_config) if \
        sc_extraction_config["enabled"] else ["Scattering center information unavailable"] * len(task_query_hrrp_list)

        expected_S_size = n_way * k_shot_support
        expected_Q_size = n_way * q_shot_query
        if len(task_support_labels_actual_samples) != expected_S_size or len(task_query_labels_list) != expected_Q_size:
            continue

        tasks.append({
            "support_hrrp_actual": np.array(task_support_hrrp_actual_samples),
            "support_sc_list_actual": task_support_sc_list_actual_samples,
            "support_labels_actual": np.array(task_support_labels_actual_samples),
            "support_sc_texts": task_support_sc_texts_for_prompt,
            "support_labels": task_support_labels_for_prompt,
            "query_hrrp": np.array(task_query_hrrp_list),
            "query_sc_list": task_query_sc_list_list,
            "query_labels": np.array(task_query_labels_list),
            "query_sc_texts": task_query_sc_texts,
            "task_classes": selected_classes_for_task,
            "query_filenames": task_query_filenames  # query sample filenames
        })

    if not tasks:
        print(f"Warning (build_fsl_tasks): Failed to build any FSL task.")
    elif len(tasks) < num_tasks:
        print(f"Warning (build_fsl_tasks): Built {len(tasks)} FSL tasks, fewer than the requested {num_tasks}.")
    return tasks
