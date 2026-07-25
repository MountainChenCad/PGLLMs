"""
Unified scattering center extraction script.
Extracts scattering centers from the preprocessed test dataset and saves them
as a pkl file for LLM inference.

Supports:
- simulated/measured datasets
- ISTA/LISTA extraction methods
- SNR noise scenarios (including noise-free)

Usage:
    # Noise-free ISTA
    python pgllms/extract.py --dataset_key measured --method ista

    # SNR=10dB LISTA
    python pgllms/extract.py --dataset_key simulated --method lista --snr_db 10

    # Custom max_centers
    python pgllms/extract.py --dataset_key measured --method lista --max_centers 15
"""

import os
import argparse
import numpy as np
import pickle
from tqdm import tqdm

# Standardized project path setup
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from configs import POST_PROCESSING, PROCESSED_DATA_DIR
from pgllms.data import create_feature_extractor

# Default values from config
DEFAULT_MAX_CENTERS = POST_PROCESSING["max_centers"]


def run_extraction(
    dataset_key: str,
    method: str,
    snr_db: float = None,
    max_centers: int = None,
    force: bool = False
):
    """
    Extract scattering centers and save them as a pkl file.

    Args:
        dataset_key: 'simulated' or 'measured'
        method: 'ista', 'lista', or 'peak'
        snr_db: SNR in dB; None for noise-free data
        max_centers: Maximum number of scattering centers
        force: Whether to force re-extraction
    """
    # Use config default if not specified
    if max_centers is None:
        max_centers = DEFAULT_MAX_CENTERS

    # Resolve paths (same directory convention as pgllms.data.load_processed_data)
    suffix = f"_snr{snr_db}" if snr_db is not None else ""
    fsl_dir = os.path.join(PROCESSED_DATA_DIR, 'fsl_data', f'{dataset_key}{suffix}')
    hrrp_path = f'{fsl_dir}/test_hrrp.npy'
    
    # Save to method-specific folder to avoid overwriting
    method_dir = os.path.join(fsl_dir, method)
    os.makedirs(method_dir, exist_ok=True)
    output_path = os.path.join(method_dir, 'test_sc.pkl')

    print(f"\n{'='*80}")
    print(f"Scattering Center Extraction")
    print(f"{'='*80}")
    print(f"  Dataset: {dataset_key}")
    print(f"  Method: {method.upper()}")
    print(f"  SNR: {snr_db}dB" if snr_db is not None else "  SNR: None (clean)")
    print(f"  Max centers: {max_centers}")
    print(f"  Input: {hrrp_path}")
    print(f"  Output: {output_path}")
    print(f"{'='*80}")

    # Skip if output already exists
    if os.path.exists(output_path) and not force:
        print(f"\n✓ Output file already exists: {output_path}")
        print(f"  Use --force to re-extract")
        return

    # Check input file
    if not os.path.exists(hrrp_path):
        raise FileNotFoundError(
            f"Test HRRP data not found: {hrrp_path}\n"
            f"Please run: python pgllms/preprocess.py "
            f"--datasets {dataset_key}" + (f" --snr_db {snr_db}" if snr_db else "")
        )

    test_hrrp = np.load(hrrp_path)
    print(f"\nLoaded {len(test_hrrp)} test samples")

    # Create extractor (reuses the pgllms.data factory)
    extractor = create_feature_extractor(
        method,
        dataset_key=dataset_key,
        snr_db=snr_db,
        verbose=(method == 'lista')
    )

    sc_list = []
    for hrrp in tqdm(test_hrrp, desc=f"Extracting {method.upper()} centers"):
        centers = extractor.extract_scattering_centers(
            hrrp,
            max_centers_to_keep=max_centers
        )
        # Unified output format: [{'pos': int, 'amp': float}, ...]
        centers_dict = [{'pos': int(pos), 'amp': float(amp)} for pos, amp in centers]
        sc_list.append(centers_dict)

    avg_centers = np.mean([len(sc) for sc in sc_list])
    print(f"\nExtraction completed:")
    print(f"  Total samples: {len(sc_list)}")
    print(f"  Average centers per sample: {avg_centers:.2f}")

    os.makedirs(fsl_dir, exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(sc_list, f)

    print(f"\n{'='*80}")
    print(f"✓ Scattering centers saved to: {output_path}")
    print(f"{'='*80}")
    print(f"\nNext step (LLM inference):")
    print(f"  python pgllms/experiment.py --dataset_key {dataset_key} "
          f"--sc_method {method}" + (f" --snr_db {snr_db}" if snr_db else ""))
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Extract scattering centers from test dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Clean data with ISTA
  python pgllms/extract.py --dataset_key measured --method ista

  # SNR=10dB with LISTA
  python pgllms/extract.py --dataset_key simulated --method lista --snr_db 10

  # Clean data with Peak Search
  python pgllms/extract.py --dataset_key measured --method peak

  # Force re-extraction
  python pgllms/extract.py --dataset_key measured --method ista --force
        """
    )

    parser.add_argument('--dataset_key', type=str, required=True,
                        choices=['simulated', 'measured', 'car_measured'],
                        help='Dataset to process')
    parser.add_argument('--method', type=str, required=True,
                        choices=['ista', 'lista', 'peak'],
                        help='Extraction method')
    parser.add_argument('--snr_db', type=float, default=None,
                        help='SNR in dB (None for clean data)')
    parser.add_argument('--max_centers', type=int, default=None,
                        help=f'Maximum scattering centers (default: {DEFAULT_MAX_CENTERS})')
    parser.add_argument('--force', action='store_true',
                        help='Force re-extraction even if output exists')

    args = parser.parse_args()

    run_extraction(
        dataset_key=args.dataset_key,
        method=args.method,
        snr_db=args.snr_db,
        max_centers=args.max_centers,
        force=args.force
    )


if __name__ == '__main__':
    main()
