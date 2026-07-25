"""
Unified data preprocessing script.
Preprocesses all datasets (simulated and measured) and saves them as standalone
files for LISTA training and FSL inference.

Usage:
    python pgllms/preprocess.py --datasets simulated measured --random_state 42 --force
"""

import os
import numpy as np
import pickle
import json
import datetime
from collections import Counter
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# Standardized project path setup
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import configs as config
from pgllms.data import load_and_preprocess_mat_files, add_noise


def check_preprocessed_exists(dataset_key, snr_db=None):
    """Check whether preprocessed files already exist."""
    suffix = f"_snr{snr_db}" if snr_db is not None else ""
    fsl_dir = f'data_processed/fsl_data/{dataset_key}{suffix}'
    lista_dir = f'data_processed/lista_training/{dataset_key}{suffix}'

    fsl_files = [
        f'{fsl_dir}/test_hrrp.npy',
        f'{fsl_dir}/test_labels.npy',
        f'{fsl_dir}/split_info.json'
    ]

    lista_files = [
        f'{lista_dir}/train_hrrp_freq.npy',
        f'{lista_dir}/test_hrrp_freq.npy',
        f'{lista_dir}/measurement_matrix_A.pkl'
    ]

    return all(os.path.exists(f) for f in fsl_files + lista_files)


def load_all_mat_files(dataset_key):
    """
    Load all .mat files (always loads clean data).

    Returns:
        all_hrrp: list of complex HRRP vectors
        all_labels: list of class names
        all_filenames: list of file paths
    """
    print(f"  Loading .mat files (Clean)...")

    dataset_cfg = config.get_dataset_config(dataset_key)

    # Always load noise-free data
    all_hrrp, all_labels = load_and_preprocess_mat_files(
        dataset_config=dataset_cfg,
        target_hrrp_length=dataset_cfg['target_hrrp_len'],
        max_samples_per_dataset=dataset_cfg.get('max_samples_to_load'),
        snr_db=None
    )

    # Build filename list from all .mat files in the dataset path
    import glob
    dataset_path = dataset_cfg['path']
    all_filenames = sorted(glob.glob(os.path.join(dataset_path, "*.mat")))

    # With a max_samples limit, match the same file subset
    if dataset_cfg.get('max_samples_to_load') and len(all_filenames) > dataset_cfg['max_samples_to_load']:
        all_filenames = all_filenames[:len(all_hrrp)]  # truncate to the same count

    print(f"  Loaded {len(all_hrrp)} samples from {len(set(all_labels))} classes")
    print(f"  Class distribution: {dict(Counter(all_labels))}")

    return all_hrrp, all_labels, all_filenames


def stratified_split_70_30(hrrp_list, labels, filenames, random_state=42):
    """
    Stratified 70/30 split.

    Returns:
        train_data: dict with keys ['hrrp', 'labels', 'filenames']
        test_data: dict with keys ['hrrp', 'labels', 'filenames']
    """
    print(f"  Stratified 70/30 split (random_state={random_state})...")

    train_hrrp, test_hrrp, train_labels, test_labels, train_files, test_files = train_test_split(
        hrrp_list, labels, filenames,
        test_size=0.3,
        random_state=random_state,
        stratify=labels
    )

    train_data = {
        'hrrp': np.array(train_hrrp),
        'labels': np.array(train_labels),
        'filenames': train_files
    }

    test_data = {
        'hrrp': np.array(test_hrrp),
        'labels': np.array(test_labels),
        'filenames': test_files
    }

    print(f"  Train: {len(train_data['hrrp'])} samples")
    print(f"  Test: {len(test_data['hrrp'])} samples")
    print(f"  Train classes: {dict(Counter(train_data['labels']))}")
    print(f"  Test classes: {dict(Counter(test_data['labels']))}")

    return train_data, test_data


def save_fsl_data(dataset_key, test_data, snr_db=None):
    """Save FSL data (30% test split only)."""
    suffix = f"_snr{snr_db}" if snr_db is not None else ""
    fsl_dir = f'data_processed/fsl_data/{dataset_key}{suffix}'
    os.makedirs(fsl_dir, exist_ok=True)

    print(f"  Saving FSL data to {fsl_dir}/...")

    # Add noise if requested
    hrrp_to_save = test_data['hrrp']
    if snr_db is not None:
        print(f"  Adding {snr_db}dB noise to FSL test data...")
        # add_noise processes one sample at a time
        noisy_hrrp = []
        for h in hrrp_to_save:
            noisy_hrrp.append(add_noise(h, snr_db))
        hrrp_to_save = np.array(noisy_hrrp)

    # Save test HRRP (time-domain complex)
    np.save(f'{fsl_dir}/test_hrrp.npy', hrrp_to_save)
    np.save(f'{fsl_dir}/test_labels.npy', test_data['labels'])

    # Save filename mapping
    with open(f'{fsl_dir}/test_filenames.pkl', 'wb') as f:
        pickle.dump(test_data['filenames'], f)

    print(f"  ✓ Saved {len(hrrp_to_save)} test samples")


def save_lista_training_data(dataset_key, train_data, test_data, snr_db=None):
    """Save LISTA training data (frequency domain, 70% train + 30% test)."""
    from pgllms.utils import build_measurement_matrix, prepare_frequency_observation

    suffix = f"_snr{snr_db}" if snr_db is not None else ""
    lista_dir = f'data_processed/lista_training/{dataset_key}{suffix}'
    os.makedirs(lista_dir, exist_ok=True)

    print(f"  Saving LISTA training data to {lista_dir}/...")

    ds_config = config.AVAILABLE_DATASETS[dataset_key]
    freq_indices = ds_config['freq_indices']
    n_aligned = ds_config['target_hrrp_len']

    A_matrix = build_measurement_matrix(freq_indices, n_aligned, verbose=False)
    with open(f'{lista_dir}/measurement_matrix_A.pkl', 'wb') as f:
        pickle.dump(A_matrix, f)

    # Helper: convert HRRP to frequency domain
    def convert_to_freq(hrrp_list, desc):
        freq_list = []
        for hrrp in tqdm(hrrp_list, desc=desc):
            y_real, _ = prepare_frequency_observation(hrrp, freq_indices, verbose=False)
            freq_list.append(y_real)
        return np.array(freq_list)

    # 1. Save clean data (targets)
    print(f"  Processing Clean Targets...")
    train_freq_clean = convert_to_freq(train_data['hrrp'], "  Train Clean")
    test_freq_clean = convert_to_freq(test_data['hrrp'], "  Test Clean")

    np.save(f'{lista_dir}/train_hrrp_freq_clean.npy', train_freq_clean)
    np.save(f'{lista_dir}/test_hrrp_freq_clean.npy', test_freq_clean)

    # 2. Save input data (noisy or clean)
    if snr_db is not None:
        print(f"  Processing Noisy Inputs (SNR={snr_db}dB)...")
        train_hrrp_noisy = [add_noise(h, snr_db) for h in train_data['hrrp']]
        test_hrrp_noisy = [add_noise(h, snr_db) for h in test_data['hrrp']]

        train_freq = convert_to_freq(train_hrrp_noisy, "  Train Noisy")
        test_freq = convert_to_freq(test_hrrp_noisy, "  Test Noisy")
    else:
        # Without noise, input equals clean
        print(f"  Input is Clean (No noise added).")
        train_freq = train_freq_clean
        test_freq = test_freq_clean

    np.save(f'{lista_dir}/train_hrrp_freq.npy', train_freq)
    np.save(f'{lista_dir}/test_hrrp_freq.npy', test_freq)

    np.save(f'{lista_dir}/train_labels.npy', train_data['labels'])
    np.save(f'{lista_dir}/test_labels.npy', test_data['labels'])

    print(f"  ✓ Saved LISTA training data")
    print(f"    Train Input: {train_freq.shape}")
    print(f"    Train Target: {train_freq_clean.shape}")


def save_split_info(dataset_key, train_data, test_data, random_state, snr_db=None):
    """Save split metadata."""
    suffix = f"_snr{snr_db}" if snr_db is not None else ""
    fsl_dir = f'data_processed/fsl_data/{dataset_key}{suffix}'

    info = {
        "dataset": dataset_key,
        "snr_db": snr_db,
        "random_state": random_state,
        "train_ratio": 0.7,
        "test_ratio": 0.3,
        "total_samples": len(train_data['labels']) + len(test_data['labels']),
        "note": "Supervised Denoising: _clean.npy used as targets"
    }

    with open(f'{fsl_dir}/split_info.json', 'w') as f:
        json.dump(info, f, indent=2)


def preprocess_dataset(dataset_key, random_state=42, force_regenerate=False, snr_db=None):
    """Preprocess a single dataset."""
    print(f"\n{'='*80}")
    print(f"Preprocessing dataset: {dataset_key.upper()} (SNR={snr_db}dB)")
    print(f"{'='*80}")

    if not force_regenerate and check_preprocessed_exists(dataset_key, snr_db):
        print(f"[{dataset_key}] Preprocessed data already exists.")
        return

    # 1. Always load raw clean data
    all_hrrp, all_labels, all_filenames = load_all_mat_files(dataset_key)

    # 2. Split
    train_data, test_data = stratified_split_70_30(all_hrrp, all_labels, all_filenames, random_state)

    # 3. Save FSL data (with noise)
    save_fsl_data(dataset_key, test_data, snr_db)

    # 4. Save LISTA training data (clean targets + noisy inputs)
    save_lista_training_data(dataset_key, train_data, test_data, snr_db)

    # 5. Save split info
    save_split_info(dataset_key, train_data, test_data, random_state, snr_db)
    print(f"\n[Done] {dataset_key} (SNR={snr_db})")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Preprocess all datasets for LISTA training and FSL tasks'
    )

    parser.add_argument('--datasets', nargs='+', default=['simulated', 'measured'],
                        choices=['simulated', 'measured', 'car_measured'])
    parser.add_argument('--random_state', type=int, default=42)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--snr_db', type=float, default=None)

    args = parser.parse_args()

    for dataset_key in args.datasets:
        preprocess_dataset(
            dataset_key=dataset_key,
            random_state=args.random_state,
            force_regenerate=args.force,
            snr_db=args.snr_db
        )

if __name__ == '__main__':
    main()
