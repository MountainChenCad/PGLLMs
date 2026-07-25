# configs.py
"""
Base configuration for all datasets

This is the single source of truth for dataset-specific configurations.
All modules should import from this file instead of using hardcoded values.
"""

import os
import numpy as np

AVAILABLE_DATASETS = {
    "simulated": {
        "path": "dataset/simulated",
        "data_var": "CoHH",
        "original_len": 1000,
        "target_hrrp_len": 1000,  # Keep 1000 points (no change)
        "freq_indices": np.arange(650, 1000),  # Continuous range [650:999], 350 freq points

        "global_alignment": {
            "global_min_dist": -24.237686,  # Global minimum distance (m)
            "dr_global": 0.050059,          # Global range resolution (m)
            "method": "global"              # Real-distance alignment
        },

        # ISTA hyperparameters
        "ista_hyperparams": {
            "lambda_param": 0.15,         # Simulated data is more sparse, use larger lambda
            "max_iter": 100,              # Fewer iterations needed for convergence
            "tol": 1e-6,
            "amplitude_threshold": 0.25,  # Stricter threshold
            "min_distance": 8,            # Scatterers are sparse, larger distance
            "nms_window": 5
        },

        # LISTA configuration
        "lista_config": {
            "obs_dim": 700,               # 350 freq points x 2 (real+imag)
            "hidden_dim": 2000,           # 1000 points x 2 (real+imag)
            "num_layers": 10,
            "theta_init": 0.15,
            "alpha_init": 0.01,
            "threshold_percent": 0.20,
            "nms_window": 5,
            "use_topk": 10,
            "checkpoint_path": "checkpoints/lista/checkpoint_simulated_best.pth",
            "measurement_matrix_path": "data_processed/lista_training/simulated/measurement_matrix_A.pkl",

            # LISTA training hyperparameters
            "training": {
                "epochs": 80,
                "batch_size": 16,
                "learning_rate": 1e-4,
                "early_stop_patience": 15,
                "val_interval": 5,
                "alpha_recon": 1.0,    # Reconstruction loss weight
                "beta_sparse": 0.01,   # L1 sparsity weight
                "gamma_support": 0.0,  # L0 support weight
            }
        },

        "max_samples_to_load": None
    },

    "measured": {
        "path": "dataset/measured",
        "data_var": "hrrp",
        "original_len": 500,
        "target_hrrp_len": 500,  # Keep 500 points (NO zero-padding to 1000)
        "freq_indices": np.concatenate([
            np.arange(0, 200),    # Far negative frequencies [0:199], 200 points
            np.arange(300, 500)   # Far positive frequencies [300:499], 200 points
        ]),  # Discontinuous range, 400 freq points total, discard DC-near [200:299] (100 points)

        "global_alignment": {
            "global_min_dist": 0.0,       # Index-based alignment (already aligned)
            "dr_global": 1.0,             # Index step
            "method": "index"             # Index alignment (already aligned data)
        },

        # ISTA hyperparameters
        "ista_hyperparams": {
            "lambda_param": 0.10,         # Measured data has more noise, use smaller lambda
            "max_iter": 150,              # More iterations needed
            "tol": 1e-5,
            "amplitude_threshold": 0.30,  # More relaxed threshold
            "min_distance": 5,            # Scatterers are dense, smaller distance
            "nms_window": 3
        },

        # LISTA configuration
        "lista_config": {
            "obs_dim": 800,               # 400 freq points x 2 (real+imag)
            "hidden_dim": 1000,           # 500 points x 2 (real+imag)
            "num_layers": 10,
            "theta_init": 0.15,
            "alpha_init": 0.01,
            "threshold_percent": 0.2,     # Same as simulated
            "nms_window": 5,              # Same as simulated
            "use_topk": 10,
            "checkpoint_path": "checkpoints/lista/checkpoint_measured_best.pth",
            "measurement_matrix_path": "data_processed/lista_training/measured/measurement_matrix_A.pkl",

            # LISTA training hyperparameters
            "training": {
                "epochs": 80,
                "batch_size": 16,
                "learning_rate": 1e-4,
                "early_stop_patience": 15,
                "val_interval": 5,
                "alpha_recon": 1.0,
                "beta_sparse": 0.01,
                "gamma_support": 0.0,
            }
        },

        "max_samples_to_load": None
    },

    "car_measured": {
        "path": "dataset/car_measured",
        "data_var": "hrrp",
        "original_len": 128,
        "target_hrrp_len": 128,
        "label_prefix_len": 4,
        "freq_indices": np.arange(64, 128),  # 64 independent bins (DC+all positive freqs), no redundancy

        "global_alignment": {
            "global_min_dist": 0.0,
            "dr_global": 1.0,
            "method": "index"
        },

        # ISTA hyperparameters
        "ista_hyperparams": {
            "lambda_param": 0.10,
            "max_iter": 100,
            "tol": 1e-5,
            "amplitude_threshold": 0.15,
            "min_distance": 5,
            "nms_window": 3
        },

        # LISTA configuration
        "lista_config": {
            "obs_dim": 128,               # 64 freq points x 2 (real+imag)
            "hidden_dim": 256,            # 128 points x 2 (real+imag)
            "num_layers": 10,
            "theta_init": 0.05,
            "alpha_init": 0.01,
            "threshold_percent": 0.20,
            "nms_window": 3,
            "use_topk": 10,
            "checkpoint_path": "checkpoints/lista/checkpoint_car_measured_best.pth",
            "measurement_matrix_path": "data_processed/lista_training/car_measured/measurement_matrix_A.pkl",

            "training": {
                "epochs": 80,
                "batch_size": 16,
                "learning_rate": 5e-4,
                "early_stop_patience": 15,
                "val_interval": 5,
                "alpha_recon": 1.0,
                "beta_sparse": 0.5,
                "gamma_support": 0.0,
            }
        },

        "max_samples_to_load": None
    },
}

# Global settings
DEFAULT_DATASET_KEY = "measured"
PROCESSED_DATA_DIR = "data_processed"
TEST_SPLIT_SIZE = 0.3
RANDOM_STATE = 42
PREPROCESS_MAT_TO_NPY = False  # Default: use cached preprocessed data

# Shared constants for scattering center extraction and signal post-processing
POST_PROCESSING = {
    "max_centers": 10,           # Maximum number of scattering centers to extract
    "nms_window": 3,             # NMS window size (default for signal_utils.nms_1d)
    "threshold_percent": 0.15,   # Amplitude threshold as percentage of max (LISTA default)
    "amplitude_threshold": 0.20, # Amplitude threshold as percentage of max (ISTA default)
    "min_distance": 5,           # Minimum distance between scattering centers (ISTA NMS)
}

def get_dataset_config(dataset_key):
    """
    Get complete configuration for a specific dataset

    Parameters:
    -----------
    dataset_key : str
        Dataset identifier ('simulated', 'measured', 'car_measured', 
        or SNR-variant like 'car_measured_snr10.0')

    Returns:
    --------
    dict : Complete dataset configuration

    Raises:
    -------
    ValueError : If dataset_key is not found
    """
    if dataset_key in AVAILABLE_DATASETS:
        return AVAILABLE_DATASETS[dataset_key]
    
    # Handle SNR-variant dataset keys (e.g., car_measured_snr10.0)
    if '_snr' in dataset_key:
        base_key = dataset_key.split('_snr')[0]
        if base_key in AVAILABLE_DATASETS:
            return AVAILABLE_DATASETS[base_key]
    
    raise ValueError(
        f"Unknown dataset: '{dataset_key}'. "
        f"Available datasets: {list(AVAILABLE_DATASETS.keys())}"
    )


def get_ista_hyperparams(dataset_key):
    """
    Get ISTA hyperparameters for a specific dataset

    Parameters:
    -----------
    dataset_key : str
        Dataset identifier (see AVAILABLE_DATASETS)

    Returns:
    --------
    dict : ISTA hyperparameters for the dataset
    """
    dataset_config = get_dataset_config(dataset_key)
    return dataset_config.get("ista_hyperparams", {})


def get_lista_config_dict(dataset_key):
    """
    Get LISTA configuration for a specific dataset

    Parameters:
    -----------
    dataset_key : str
        Dataset identifier (see AVAILABLE_DATASETS)

    Returns:
    --------
    dict : LISTA configuration for the dataset
    """
    dataset_config = get_dataset_config(dataset_key)
    return dataset_config.get("lista_config", {})


# Scattering center extraction
SCATTERING_CENTER_EXTRACTION = {
    "enabled": True,
    "method": "lista",  # Default extraction method
    "max_centers_to_keep": 10,  # Maximum number of scattering centers to keep
    "normalize_hrrp_before_extraction": True,  # Normalize HRRP for fairness
    "normalization_type_for_hrrp": "max"
    # Note: Hyperparameters (lambda, threshold, etc.) are dataset-specific
    # and defined in configs.base_config.AVAILABLE_DATASETS
}

# Scattering center text encoding
SCATTERING_CENTER_ENCODING = {
    "format": "list_of_dicts",
    "precision_pos": 0,
    "precision_amp": 3,
    "pos_amp_separator": ":",
}

# Few-shot learning (FSL) task setup
DEFAULT_FSL_TASK_SETUP = {
    "enabled": True,
    "n_way": 3,
    "k_shot_support": 1,
    "q_shot_query": 1,
    "num_fsl_tasks": 250,
    "sc_feature_type_for_prototype": "pos_amp_flat"
}

# LLM API and prompt configuration
DEFAULT_LLM_CALLER_PARAMS = {
    "temperature": 0.10,         # Base temperature
    "top_p": 1.0,
    "max_tokens_completion": 5000,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "api_retry_delay": 10,
    "max_retries": 5
}

DEFAULT_NUM_CONSISTENCY_PATHS = 3     # Ensemble voting paths (1 = no ensemble)
DEFAULT_CONSISTENCY_TEMPERATURE = 1.0  # Temperature when using ensemble

DEFAULT_API_KEY = "YOUR_DEFAULT_API_KEY_HERE"
DEFAULT_BASE_URL = "YOUR_DEFAULT_BASE_URL_HERE"
DEFAULT_API_PROVIDER = "openai"

DEFAULT_LIMIT_TEST_SAMPLES = None

RESULTS_BASE_DIR = "results"


import torch

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Shared training hyperparameters (fallback defaults)
SHARED_TRAINING_DEFAULTS = {
    "epochs": 80,
    "batch_size": 16,
    "learning_rate": 1e-4,
    "betas": (0.9, 0.999),
    "weight_decay": 0.0,
    "early_stop_patience": 15,
    "val_interval": 5,

    # Loss weights
    "alpha_recon": 1.0,    # Reconstruction loss weight
    "beta_sparse": 0.01,   # L1 sparsity weight
    "gamma_support": 0.0,  # L0 support weight

    # Curriculum learning
    "use_curriculum": False,
}

# Data loading
NUM_WORKERS = 2
PIN_MEMORY = True

# Logging and checkpoints
CHECKPOINT_DIR = 'checkpoints/lista'
SAVE_FREQ = 10
LOG_DIR = 'logs'
LOG_INTERVAL = 50
RESULTS_DIR = 'results'

# Learning rate scheduler
LR_SCHEDULER = 'fixed'  # 'fixed', 'cosine', 'step', 'plateau'

RANDOM_SEED = 42
