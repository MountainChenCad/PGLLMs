"""LISTA training module: training loop, validation, checkpointing, logging, and curve plotting."""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime


def set_random_seed(seed=42):
    """
    Set all random seeds for reproducibility.

    Args:
        seed: Random seed.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # Ensure deterministic CUDA behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed set: {seed}")


def save_checkpoint(model, optimizer, epoch, val_loss, best_loss, checkpoint_dir='checkpoints/lista'):
    """
    Save a model checkpoint.

    Args:
        model: Model.
        optimizer: Optimizer.
        epoch: Current epoch.
        val_loss: Validation loss.
        best_loss: Best validation loss so far.
        checkpoint_dir: Output directory.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'best_loss': best_loss,
        'config': {
            'num_layers': model.num_layers,
            'obs_dim': model.obs_dim,
            'hidden_dim': model.hidden_dim,
        }
    }

    # Save latest checkpoint
    latest_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, latest_path)

    # Save best checkpoint
    if val_loss <= best_loss:
        best_path = os.path.join(checkpoint_dir, 'checkpoint_best.pth')
        torch.save(checkpoint, best_path)
        print(f"Best model saved: epoch={epoch}, val_loss={val_loss:.6f}")

    # Periodic save (every 10 epochs)
    save_freq = 10
    if (epoch + 1) % save_freq == 0:
        epoch_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
        torch.save(checkpoint, epoch_path)


def load_checkpoint(checkpoint_path, model, optimizer=None):
    """
    Load a model checkpoint.

    Args:
        checkpoint_path: Checkpoint file path.
        model: Model.
        optimizer: Optimizer (optional).

    Returns:
        start_epoch, best_loss
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    best_loss = checkpoint.get('best_loss', float('inf'))

    print(f"Checkpoint loaded: {checkpoint_path}")
    print(f"  Resuming training from epoch {start_epoch}")
    print(f"  Best validation loss: {best_loss:.6f}")

    return start_epoch, best_loss


class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Logger:
    """Training logger."""
    def __init__(self, log_dir='logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # Create log file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = os.path.join(log_dir, f'train_{timestamp}.log')

        self.log("="*80)
        self.log("Training Log")
        self.log(f"Time: {timestamp}")
        self.log("="*80)

    def log(self, message):
        """Log a message to console and file."""
        print(message)
        with open(self.log_file, 'a') as f:
            f.write(message + '\n')


def plot_training_curves(train_losses, val_losses, save_path=None, val_interval=1):
    """
    Plot training curves.

    Args:
        train_losses: Training loss list.
        val_losses: Validation loss list.
        save_path: Output path.
        val_interval: Validation interval (for x-axis alignment).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    ax.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)

    # Validation loss is recorded every val_interval epochs
    if len(val_losses) > 0:
        val_epochs = range(val_interval, len(train_losses) + 1, val_interval)
        # Ensure lengths match
        val_epochs = list(val_epochs)[:len(val_losses)]
        ax.plot(val_epochs, val_losses, 'r-o', label='Validation Loss', linewidth=2, markersize=5)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Training curves saved: {save_path}")

    plt.close()


import os
import argparse
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import time
import numpy as np
from torch.utils.data import Dataset, DataLoader

# Standardized project path setup
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from configs import get_dataset_config
import configs
from pgllms.models import LISTA


class LISTADataset(Dataset):
    """
    LISTA training dataset.
    Loads preprocessed frequency-domain observations.
    Supports supervised denoising training.
    """
    def __init__(self, data_dir, split='train'):
        """
        Args:
            data_dir: Data directory (e.g., 'data_processed/lista_training/simulated/')
            split: 'train' or 'test'
        """
        self.data_dir = data_dir
        self.split = split

        # 1. Load input data (may be noisy)
        freq_path = os.path.join(data_dir, f'{split}_hrrp_freq.npy')
        label_path = os.path.join(data_dir, f'{split}_labels.npy')

        self.freq_data_input = np.load(freq_path)  # Shape: (N, obs_dim)
        self.labels = np.load(label_path)    # Shape: (N,)

        # 2. Try loading target data (always clean)
        clean_path = os.path.join(data_dir, f'{split}_hrrp_freq_clean.npy')
        
        if os.path.exists(clean_path):
            self.freq_data_target = np.load(clean_path)
            self.is_supervised = True
            print(f"  [{split}] Supervised Mode: Loaded Clean Targets from {os.path.basename(clean_path)}")
        else:
            self.freq_data_target = self.freq_data_input  # fall back to self-supervision
            self.is_supervised = False
            print(f"  [{split}] Self-Supervised Mode: No Clean Targets found. Using Input as Target.")

        print(f"  Loaded {split} set: {len(self.freq_data_input)} samples, shape={self.freq_data_input.shape}")

    def __len__(self):
        return len(self.freq_data_input)

    def __getitem__(self, idx):
        """
        Returns:
            y_input:  Model input (obs_dim,) - float32 tensor
            y_target: Loss target (obs_dim,) - float32 tensor (clean if available)
            label:    Class label (scalar) - string
        """
        y_input = torch.FloatTensor(self.freq_data_input[idx])
        y_target = torch.FloatTensor(self.freq_data_target[idx])
        label = self.labels[idx]
        return y_input, y_target, label


def get_dataloaders(dataset_key, snr_db=None, batch_size=16, num_workers=2):
    """
    Create training and validation dataloaders.

    Args:
        dataset_key: 'simulated' or 'measured'
        snr_db: Signal-to-noise ratio in dB
        batch_size: Batch size
        num_workers: Number of data-loading workers

    Returns:
        train_loader, val_loader
    """
    suffix = f"_snr{snr_db}" if snr_db is not None else ""
    data_dir = f'data_processed/lista_training/{dataset_key}{suffix}'

    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"LISTA training data not found: {data_dir}\n"
            f"Please run: python pgllms/preprocess.py --datasets {dataset_key} --snr_db {snr_db if snr_db is not None else 'None'} --force"
        )

    # Create datasets
    train_dataset = LISTADataset(data_dir, split='train')
    val_dataset = LISTADataset(data_dir, split='test')

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def compute_loss(x_pred, y_target, A_tensor, alpha=1.0, beta=0.01, gamma=0.0):
    """
    Compute the LISTA loss.

    Args:
        x_pred: Predicted sparse signal (batch, hidden_dim)
        y_target: Target frequency observation (batch, obs_dim) -- should be the clean signal
        A_tensor: Measurement matrix (obs_dim, hidden_dim)
        alpha: Reconstruction loss weight
        beta: L1 sparsity loss weight
        gamma: L0 support loss weight

    Returns:
        total_loss: Total loss
        loss_dict: Loss components
    """
    # Reconstruction loss: ||Ax - y_target||^2
    # Clean targets force the network to denoise
    Ax = torch.matmul(x_pred, A_tensor.t())  # (batch, obs_dim)
    recon_loss = torch.mean((Ax - y_target) ** 2)

    # L1 sparsity loss: ||x||_1
    sparse_loss = torch.mean(torch.abs(x_pred))

    # Optional L0 support loss: count of non-zero elements
    if gamma > 0:
        support_loss = torch.mean((x_pred.abs() > 1e-3).float().sum(dim=1))
    else:
        support_loss = torch.tensor(0.0, device=x_pred.device)

    total_loss = alpha * recon_loss + beta * sparse_loss + gamma * support_loss

    loss_dict = {
        'total': total_loss.item(),
        'recon': recon_loss.item(),
        'sparse': sparse_loss.item(),
        'support': support_loss.item() if gamma > 0 else 0.0
    }

    return total_loss, loss_dict


def compute_metrics(x_pred, y_target, A_tensor):
    """
    Compute evaluation metrics.

    Args:
        x_pred: Predicted sparse signal (batch, hidden_dim)
        y_target: Target frequency observation (batch, obs_dim) -- clean signal
        A_tensor: Measurement matrix (obs_dim, hidden_dim)

    Returns:
        metrics: Metrics dictionary
    """
    with torch.no_grad():
        # NMSE: Normalized Mean Squared Error, computed against the clean target
        Ax = torch.matmul(x_pred, A_tensor.t())
        mse = torch.mean((Ax - y_target) ** 2)
        y_power = torch.mean(y_target ** 2)
        
        # Guard against zero y_power
        if y_power < 1e-9:
            nmse = mse.item()
        else:
            nmse = (mse / y_power).item()

        # Sparsity: percentage of zero elements
        zero_count = (x_pred.abs() < 1e-3).float().sum()
        total_count = x_pred.numel()
        sparsity = (zero_count / total_count * 100).item()

        # Average number of non-zero elements per sample
        nnz_per_sample = (x_pred.abs() >= 1e-3).float().sum(dim=1)
        avg_nnz = nnz_per_sample.mean().item()

    return {
        'nmse': nmse,
        'sparsity': sparsity,
        'avg_nnz': avg_nnz
    }


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description='LISTA Training')
    parser.add_argument('--dataset_key', type=str, default='simulated',
                        choices=['simulated', 'measured', 'car_measured'],
                        help='Dataset to train on')
    parser.add_argument('--snr_db', type=float, default=None,
                        help='Training noise level (SNR dB). If not set, use clean data.')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs (default from config)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size for training (default from config)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (default from config)')
    return parser.parse_args()


def train_one_epoch(model, train_loader, A_tensor, optimizer, epoch, logger, config):
    """Train for one epoch."""
    model.train()

    loss_meter = AverageMeter()
    recon_meter = AverageMeter()
    sparse_meter = AverageMeter()

    start_time = time.time()

    epochs = config['training']['epochs']
    log_interval = config['log_interval']
    alpha_recon = config['training']['alpha_recon']
    beta_sparse = config['training']['beta_sparse']
    gamma_support = config['training']['gamma_support']

    for batch_idx, (y_input, y_target, label) in enumerate(train_loader):
        y_input = y_input.to(config['device'])
        y_target = y_target.to(config['device'])
        
        batch_size = y_input.size(0)

        # Forward pass (input: noisy data)
        x_pred = model(y_input, A_tensor)

        # Compute loss (target: clean data)
        total_loss, loss_dict = compute_loss(
            x_pred, y_target, A_tensor,
            alpha=alpha_recon,
            beta=beta_sparse,
            gamma=gamma_support
        )

        optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping (prevents gradient explosion)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        loss_meter.update(loss_dict['total'], batch_size)
        recon_meter.update(loss_dict['recon'], batch_size)
        sparse_meter.update(loss_dict['sparse'], batch_size)

        if (batch_idx + 1) % log_interval == 0:
            elapsed = time.time() - start_time
            logger.log(
                f"Epoch [{epoch+1}/{epochs}] "
                f"Batch [{batch_idx+1}/{len(train_loader)}] "
                f"Loss: {loss_meter.avg:.6f} "
                f"(Recon: {recon_meter.avg:.6f}, Sparse: {sparse_meter.avg:.6f}) "
                f"Time: {elapsed:.2f}s"
            )

    return loss_meter.avg


def validate(model, val_loader, A_tensor, logger, config):
    """Validate the model."""
    model.eval()

    loss_meter = AverageMeter()
    recon_meter = AverageMeter()
    sparse_meter = AverageMeter()

    nmse_meter = AverageMeter()
    sparsity_meter = AverageMeter()
    nnz_meter = AverageMeter()

    alpha_recon = config['training']['alpha_recon']
    beta_sparse = config['training']['beta_sparse']
    gamma_support = config['training']['gamma_support']

    with torch.no_grad():
        for y_input, y_target, label in val_loader:
            y_input = y_input.to(config['device'])
            y_target = y_target.to(config['device'])
            batch_size = y_input.size(0)

            # Forward pass (input)
            x_pred = model(y_input, A_tensor)

            # Compute loss (against target)
            total_loss, loss_dict = compute_loss(
                x_pred, y_target, A_tensor,
                alpha=alpha_recon,
                beta=beta_sparse,
                gamma=gamma_support
            )

            # Compute metrics (NMSE vs clean target)
            metrics = compute_metrics(x_pred, y_target, A_tensor)

            loss_meter.update(loss_dict['total'], batch_size)
            recon_meter.update(loss_dict['recon'], batch_size)
            sparse_meter.update(loss_dict['sparse'], batch_size)

            nmse_meter.update(metrics['nmse'], batch_size)
            sparsity_meter.update(metrics['sparsity'], batch_size)
            nnz_meter.update(metrics['avg_nnz'], batch_size)

    # Print validation results
    logger.log(f"\n{'='*80}")
    logger.log("Validation results:")
    logger.log(f"  Total loss: {loss_meter.avg:.6f}")
    logger.log(f"  Reconstruction loss: {recon_meter.avg:.6f}")
    logger.log(f"  L1 sparsity loss: {sparse_meter.avg:.6f}")
    logger.log(f"  NMSE (vs Clean): {nmse_meter.avg:.4f}")
    logger.log(f"  Sparsity: {sparsity_meter.avg:.2f}%")
    logger.log(f"  Avg non-zero elements: {nnz_meter.avg:.1f}")
    logger.log(f"{'='*80}\n")

    metrics_dict = {
        'loss': loss_meter.avg,
        'nmse': nmse_meter.avg,
        'sparsity': sparsity_meter.avg,
        'avg_nnz': nnz_meter.avg,
    }

    return loss_meter.avg, metrics_dict


def train():
    """Main training function."""
    args = parse_args()
    dataset_key = args.dataset_key

    ds_config = get_dataset_config(dataset_key)
    lista_cfg = ds_config['lista_config']

    # Build full config dict (dataset config + global training defaults)
    training_params = configs.SHARED_TRAINING_DEFAULTS.copy()
    training_params.update(lista_cfg.get('training', {}))

    config = {
        # Dataset basics
        'target_hrrp_len': ds_config['target_hrrp_len'],
        'freq_indices': ds_config['freq_indices'],

        # LISTA model architecture
        'obs_dim': lista_cfg['obs_dim'],
        'hidden_dim': lista_cfg['hidden_dim'],
        'num_layers': lista_cfg.get('num_layers', 10),
        'theta_init': lista_cfg.get('theta_init', 0.15),
        'alpha_init': lista_cfg.get('alpha_init', 0.01),

        # Post-processing
        'threshold_percent': lista_cfg.get('threshold_percent', 0.20),
        'nms_window': lista_cfg.get('nms_window', 5),
        'use_topk': lista_cfg.get('use_topk', 10),

        # Paths
        'checkpoint_path': lista_cfg['checkpoint_path'],
        'measurement_matrix_path': lista_cfg['measurement_matrix_path'],

        # Training hyperparameters
        'training': training_params,

        # Device & data loading
        'device': configs.DEVICE,
        'num_workers': configs.NUM_WORKERS,
        'pin_memory': configs.PIN_MEMORY,

        # Logging & checkpointing
        'checkpoint_dir': configs.CHECKPOINT_DIR,
        'save_freq': configs.SAVE_FREQ,
        'log_dir': configs.LOG_DIR,
        'log_interval': configs.LOG_INTERVAL,

        # Scheduler & seed
        'lr_scheduler': configs.LR_SCHEDULER,
        'random_seed': configs.RANDOM_SEED,
    }

    # CLI args override config
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.lr is not None:
        config['training']['learning_rate'] = args.lr

    set_random_seed(config['random_seed'])

    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs('results', exist_ok=True)

    logger = Logger(log_dir=config['log_dir'])
    logger.log("\n" + "="*80)
    logger.log("LISTA Training Started")
    logger.log("="*80)
    logger.log(f"Dataset: {dataset_key}")
    logger.log(f"SNR: {args.snr_db if args.snr_db is not None else 'Clean'} dB")
    logger.log(f"Epochs: {config['training']['epochs']}")
    logger.log(f"Batch size: {config['training']['batch_size']}")
    logger.log(f"Learning rate: {config['training']['learning_rate']}")
    logger.log(f"Device: {config['device']}")

    logger.log("\n" + "="*80)
    logger.log(f"LISTA Configuration - {dataset_key.upper()}")
    logger.log("="*80)
    logger.log(f"\nModel Architecture:")
    logger.log(f"  obs_dim: {config['obs_dim']}")
    logger.log(f"  hidden_dim: {config['hidden_dim']}")
    logger.log(f"  num_layers: {config['num_layers']}")
    logger.log(f"  theta_init: {config['theta_init']}")
    logger.log(f"  alpha_init: {config['alpha_init']}")
    logger.log(f"\nTraining:")
    logger.log(f"  epochs: {config['training']['epochs']}")
    logger.log(f"  batch_size: {config['training']['batch_size']}")
    logger.log(f"  learning_rate: {config['training']['learning_rate']}")
    logger.log(f"  early_stop_patience: {config['training']['early_stop_patience']}")
    logger.log(f"\nLoss Weights:")
    logger.log(f"  alpha_recon: {config['training']['alpha_recon']}")
    logger.log(f"  beta_sparse: {config['training']['beta_sparse']}")
    logger.log(f"  gamma_support: {config['training']['gamma_support']}")
    logger.log(f"\nDevice: {config['device']}")
    logger.log("="*80)

    logger.log("\nLoading data...")
    train_loader, val_loader = get_dataloaders(
        dataset_key=dataset_key,
        snr_db=args.snr_db,
        batch_size=config['training']['batch_size'],
        num_workers=config['num_workers']
    )
    logger.log(f"  Train set: {len(train_loader.dataset)} samples")
    logger.log(f"  Validation set: {len(val_loader.dataset)} samples")

    # Load preprocessed measurement matrix
    logger.log("\nLoading measurement matrix...")
    # Update matrix path to respect SNR suffix
    suffix = f"_snr{args.snr_db}" if args.snr_db is not None else ""
    matrix_path = os.path.join(f'data_processed/lista_training/{dataset_key}{suffix}', 'measurement_matrix_A.pkl')

    if not os.path.exists(matrix_path):
        # Fallback to default clean path if not found
        logger.log(f"Warning: Matrix not found at {matrix_path}")
        matrix_path = config['measurement_matrix_path'] # Default
        logger.log(f"Falling back to default: {matrix_path}")

    if not os.path.exists(matrix_path):
        raise FileNotFoundError(
            f"Measurement matrix not found: {matrix_path}\n"
            f"Please run preprocessing."
        )

    with open(matrix_path, 'rb') as f:
        A_np = pickle.load(f)

    A_tensor = torch.FloatTensor(A_np).to(config['device'])
    logger.log(f"  A matrix shape: {A_tensor.shape}")

    logger.log("\nCreating LISTA model...")
    model = LISTA(
        num_layers=config['num_layers'],
        obs_dim=config['obs_dim'],
        hidden_dim=config['hidden_dim'],
        A_matrix=A_np,
        theta_init=config['theta_init'],
        alpha_init=config['alpha_init']
    ).to(config['device'])

    params_info = model.get_params_summary()
    logger.log(f"  Total parameters: {params_info['total_params']:,}")
    logger.log(f"  Trainable parameters: {params_info['trainable_params']:,}")

    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        betas=config['training']['betas'],
        weight_decay=config['training']['weight_decay']
    )

    # TensorBoard
    writer = SummaryWriter(config['log_dir'])

    train_losses = []
    val_losses = []
    best_loss = float('inf')
    patience_counter = 0

    logger.log("\n" + "="*80)
    logger.log(f"Starting training (SNR={args.snr_db if args.snr_db is not None else 'Clean'})")
    logger.log("="*80)

    for epoch in range(config['training']['epochs']):
        logger.log(f"\nEpoch [{epoch+1}/{config['training']['epochs']}]")
        logger.log("-"*80)

        train_loss = train_one_epoch(model, train_loader, A_tensor, optimizer, epoch, logger, config)
        train_losses.append(train_loss)

        writer.add_scalar('Loss/train', train_loss, epoch)

        # Validate every val_interval epochs
        if (epoch + 1) % config['training']['val_interval'] == 0:
            val_loss, metrics = validate(model, val_loader, A_tensor, logger, config)
            val_losses.append(val_loss)

            writer.add_scalar('Loss/val', val_loss, epoch)
            writer.add_scalar('Metrics/NMSE', metrics['nmse'], epoch)
            writer.add_scalar('Metrics/Sparsity', metrics['sparsity'], epoch)
            writer.add_scalar('Metrics/AvgNNZ', metrics['avg_nnz'], epoch)

            # Save checkpoints (with dataset_key and SNR info)
            os.makedirs(config['checkpoint_dir'], exist_ok=True)
            snr_tag = f"_snr{args.snr_db}" if args.snr_db is not None else ""
            best_path = os.path.join(config['checkpoint_dir'], f'checkpoint_{dataset_key}{snr_tag}_best.pth')
            latest_path = os.path.join(config['checkpoint_dir'], f'checkpoint_{dataset_key}{snr_tag}_latest.pth')

            # Save latest checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
                'dataset_key': dataset_key,
                'snr_db': args.snr_db
            }, latest_path)

            # Save best checkpoint
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': val_loss,
                    'dataset_key': dataset_key,
                    'snr_db': args.snr_db
                }, best_path)
                logger.log(f"New best validation loss: {best_loss:.6f}")
                logger.log(f"  Model saved: {os.path.basename(best_path)}")
            else:
                patience_counter += 1
                logger.log(f"Validation loss did not improve ({patience_counter}/{config['training']['early_stop_patience']})")

                if patience_counter >= config['training']['early_stop_patience']:
                    logger.log(f"\nEarly stopping! Training terminated at epoch {epoch+1}")
                    break

    logger.log("\n" + "="*80)
    logger.log("Training completed!")
    logger.log("="*80)
    logger.log(f"Best validation loss: {best_loss:.6f}")

    snr_tag = f"_snr{args.snr_db}" if args.snr_db is not None else ""
    plot_path = os.path.join('results', f'training_curves_{dataset_key}{snr_tag}.png')
    plot_training_curves(train_losses, val_losses, save_path=plot_path, val_interval=config['training']['val_interval'])

    writer.close()

    return model


if __name__ == '__main__':
    model = train()

    print("\nTraining script finished!")