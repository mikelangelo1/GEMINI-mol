"""
Training Monitor for GEMINI-Mol

This module handles ALL visualization, logging, and monitoring during training.
It is completely separate from the core training loop.

Design Philosophy:
- Trainer focuses on training
- TrainingMonitor focuses on observability
- Clean separation of concerns
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

logger = logging.getLogger(__name__)


class TrainingMonitor:
    """
    Monitors training progress and handles logging/visualization.

    This class is responsible for:
    - Collecting metrics from training
    - Creating visualizations
    - Logging to external services (W&B, TensorBoard)
    - Generating reports
    - Tracking performance statistics

    It does NOT:
    - Perform training
    - Compute losses
    - Update model parameters
    """

    def __init__(
        self,
        output_dir: str,
        visualize: bool = True,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        plot_every_n_epochs: int = 10,
        save_plots: bool = True,
        verbose: bool = True
    ):
        """
        Initialize training monitor.

        Args:
            output_dir: Directory to save outputs
            visualize: Whether to create visualizations
            use_wandb: Whether to log to Weights & Biases
            use_tensorboard: Whether to log to TensorBoard
            plot_every_n_epochs: Create plots every N epochs
            save_plots: Whether to save plots to disk
            verbose: Whether to print progress
        """
        self.output_dir = Path(output_dir)
        self.visualize = visualize
        self.use_wandb = use_wandb
        self.use_tensorboard = use_tensorboard
        self.plot_every_n_epochs = plot_every_n_epochs
        self.save_plots = save_plots
        self.verbose = verbose

        # Create subdirectories
        self.plots_dir = self.output_dir / "plots"
        self.logs_dir = self.output_dir / "logs"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # History storage
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
            'grad_norm': [],
            'epoch_times': [],
            'memory_usage': [],
            'batch_times': []
        }

        # Logging backends
        self.wandb = None
        self.tensorboard_writer = None

        # Initialize backends
        self._initialize_backends()

        logger.info(f"TrainingMonitor initialized (visualize={visualize}, "
                   f"wandb={use_wandb}, tensorboard={use_tensorboard})")

    def _initialize_backends(self):
        """Initialize logging backends (W&B, TensorBoard)."""
        if self.use_wandb:
            try:
                import wandb
                self.wandb = wandb
                logger.info("W&B logging enabled")
            except ImportError:
                logger.warning("wandb not installed. Install with: pip install wandb")
                self.use_wandb = False

        if self.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tensorboard_writer = SummaryWriter(self.logs_dir / "tensorboard")
                logger.info("TensorBoard logging enabled")
            except ImportError:
                logger.warning("tensorboard not installed. Install with: pip install tensorboard")
                self.use_tensorboard = False

    def on_train_begin(self, config: Dict[str, Any]):
        """
        Called at the beginning of training.

        Args:
            config: Training configuration
        """
        if self.verbose:
            logger.info("=" * 70)
            logger.info("TRAINING STARTED")
            logger.info("=" * 70)

        # Initialize W&B run
        if self.use_wandb and self.wandb:
            self.wandb.init(
                project=config.get('wandb_project', 'gemini-mol'),
                config=config,
                name=config.get('experiment_name', None)
            )

        # Save config
        config_path = self.logs_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)

        self.train_start_time = datetime.now()

    def on_epoch_begin(self, epoch: int):
        """
        Called at the beginning of each epoch.

        Args:
            epoch: Current epoch number
        """
        if self.verbose:
            logger.info(f"\nEpoch {epoch + 1}")
            logger.info("-" * 50)

        self.epoch_start_time = datetime.now()

    def on_batch_end(self, batch_idx: int, loss: float, metrics: Optional[Dict] = None):
        """
        Called after each batch.

        Args:
            batch_idx: Batch index
            loss: Batch loss
            metrics: Optional additional metrics
        """
        # Can be used for real-time batch-level logging
        pass

    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float] = None,
        learning_rate: Optional[float] = None,
        grad_norm: Optional[float] = None,
        metrics: Optional[Dict] = None
    ):
        """
        Called at the end of each epoch.

        Args:
            epoch: Current epoch number
            train_loss: Training loss
            val_loss: Validation loss (optional)
            learning_rate: Current learning rate (optional)
            grad_norm: Gradient norm (optional)
            metrics: Additional metrics (optional)
        """
        # Compute epoch time
        epoch_time = (datetime.now() - self.epoch_start_time).total_seconds()

        # Update history
        self.history['train_loss'].append(train_loss)
        if val_loss is not None:
            self.history['val_loss'].append(val_loss)
        if learning_rate is not None:
            self.history['learning_rate'].append(learning_rate)
        if grad_norm is not None:
            self.history['grad_norm'].append(grad_norm)
        self.history['epoch_times'].append(epoch_time)

        # Log to console
        if self.verbose:
            self._log_to_console(epoch, train_loss, val_loss, learning_rate, epoch_time)

        # Log to W&B
        if self.use_wandb:
            self._log_to_wandb(epoch, train_loss, val_loss, learning_rate, grad_norm, metrics)

        # Log to TensorBoard
        if self.use_tensorboard:
            self._log_to_tensorboard(epoch, train_loss, val_loss, learning_rate, grad_norm)

        # Create visualizations
        if self.visualize and (epoch + 1) % self.plot_every_n_epochs == 0:
            self.create_visualizations(epoch)

        # Save history
        self._save_history()

    def on_train_end(self, final_metrics: Optional[Dict] = None):
        """
        Called at the end of training.

        Args:
            final_metrics: Final training metrics
        """
        total_time = (datetime.now() - self.train_start_time).total_seconds()

        if self.verbose:
            logger.info("=" * 70)
            logger.info("TRAINING COMPLETED")
            logger.info(f"Total time: {total_time / 3600:.2f} hours")
            logger.info("=" * 70)

        # Create final visualizations
        if self.visualize:
            self.create_final_report()

        # Close backends
        if self.use_wandb and self.wandb:
            self.wandb.finish()

        if self.tensorboard_writer:
            self.tensorboard_writer.close()

    def _log_to_console(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float],
        learning_rate: Optional[float],
        epoch_time: float
    ):
        """Log metrics to console."""
        log_msg = f"Epoch {epoch + 1}: train_loss={train_loss:.4f}"

        if val_loss is not None:
            log_msg += f", val_loss={val_loss:.4f}"

        if learning_rate is not None:
            log_msg += f", lr={learning_rate:.2e}"

        log_msg += f", time={epoch_time:.1f}s"

        logger.info(log_msg)

    def _log_to_wandb(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float],
        learning_rate: Optional[float],
        grad_norm: Optional[float],
        metrics: Optional[Dict]
    ):
        """Log metrics to Weights & Biases."""
        if not self.wandb:
            return

        log_dict = {
            'epoch': epoch,
            'train/loss': train_loss
        }

        if val_loss is not None:
            log_dict['val/loss'] = val_loss

        if learning_rate is not None:
            log_dict['train/learning_rate'] = learning_rate

        if grad_norm is not None:
            log_dict['train/grad_norm'] = grad_norm

        if metrics:
            for key, value in metrics.items():
                log_dict[f'metrics/{key}'] = value

        self.wandb.log(log_dict)

    def _log_to_tensorboard(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float],
        learning_rate: Optional[float],
        grad_norm: Optional[float]
    ):
        """Log metrics to TensorBoard."""
        if not self.tensorboard_writer:
            return

        self.tensorboard_writer.add_scalar('Loss/train', train_loss, epoch)

        if val_loss is not None:
            self.tensorboard_writer.add_scalar('Loss/val', val_loss, epoch)

        if learning_rate is not None:
            self.tensorboard_writer.add_scalar('Train/learning_rate', learning_rate, epoch)

        if grad_norm is not None:
            self.tensorboard_writer.add_scalar('Train/grad_norm', grad_norm, epoch)

    def create_visualizations(self, epoch: int):
        """
        Create training visualizations.

        Args:
            epoch: Current epoch
        """
        if not self.save_plots:
            return

        try:
            fig = self._create_training_dashboard()

            if fig is not None:
                plot_path = self.plots_dir / f"training_epoch_{epoch + 1}.png"
                fig.savefig(plot_path, dpi=300, bbox_inches='tight')
                plt.close(fig)

                logger.info(f"Visualization saved: {plot_path}")

                # Log to W&B
                if self.use_wandb and self.wandb:
                    self.wandb.log({"training_dashboard": self.wandb.Image(str(plot_path))})

        except Exception as e:
            logger.warning(f"Failed to create visualization: {e}")

    def _create_training_dashboard(self):
        """Create comprehensive training dashboard."""
        epochs = list(range(1, len(self.history['train_loss']) + 1))

        if not epochs:
            return None

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Training Dashboard', fontsize=16, fontweight='bold')

        # Plot 1: Loss curves
        ax = axes[0, 0]
        ax.plot(epochs, self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        if self.history['val_loss']:
            ax.plot(epochs, self.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Loss Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 2: Learning rate
        ax = axes[0, 1]
        if self.history['learning_rate']:
            ax.plot(epochs, self.history['learning_rate'], 'g-', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Learning Rate')
            ax.set_title('Learning Rate Schedule')
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No LR data', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')

        # Plot 3: Gradient norm
        ax = axes[1, 0]
        if self.history['grad_norm']:
            ax.plot(epochs, self.history['grad_norm'], 'm-', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Gradient Norm')
            ax.set_title('Gradient Norms')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No grad norm data', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')

        # Plot 4: Epoch times
        ax = axes[1, 1]
        if self.history['epoch_times']:
            ax.plot(epochs, self.history['epoch_times'], 'orange', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Time (s)')
            ax.set_title('Epoch Duration')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No timing data', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')

        plt.tight_layout()
        return fig

    def create_final_report(self):
        """Create final training report with all visualizations."""
        logger.info("Creating final training report...")

        fig = self._create_training_dashboard()

        if fig is not None:
            report_path = self.plots_dir / "final_training_report.png"
            fig.savefig(report_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"Final report saved: {report_path}")

    def _save_history(self):
        """Save training history to JSON."""
        history_path = self.logs_dir / "training_history.json"

        # Convert numpy arrays to lists for JSON serialization
        history_serializable = {}
        for key, value in self.history.items():
            if isinstance(value, (list, np.ndarray)):
                history_serializable[key] = [float(v) if not isinstance(v, (list, dict)) else v for v in value]
            else:
                history_serializable[key] = value

        with open(history_path, 'w') as f:
            json.dump(history_serializable, f, indent=2)

    def get_history(self) -> Dict[str, List]:
        """Get training history."""
        return self.history

    def get_best_epoch(self, metric: str = 'val_loss', minimize: bool = True) -> int:
        """
        Get the epoch with the best metric value.

        Args:
            metric: Metric to use
            minimize: Whether to minimize the metric

        Returns:
            Best epoch number
        """
        if metric not in self.history or not self.history[metric]:
            return 0

        values = self.history[metric]

        if minimize:
            return int(np.argmin(values))
        else:
            return int(np.argmax(values))
