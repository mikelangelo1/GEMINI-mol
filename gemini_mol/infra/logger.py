"""
Logging and Visualization Infrastructure

Handles ALL external logging and visualization:
- Weights & Biases (W&B)
- TensorBoard
- Plot generation
- File logging

Completely separate from training logic.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional
import matplotlib.pyplot as plt
import numpy as np

from ..engine.callbacks import Callback

logger = logging.getLogger(__name__)


class WandBLogger(Callback):
    """Weights & Biases logging callback."""

    def __init__(self, project: str, config: Dict, name: Optional[str] = None):
        """
        Initialize W&B logger.

        Args:
            project: W&B project name
            config: Configuration to log
            name: Optional run name
        """
        try:
            import wandb
            self.wandb = wandb
            self.enabled = True
        except ImportError:
            logger.warning("wandb not installed. W&B logging disabled.")
            self.wandb = None
            self.enabled = False

        self.project = project
        self.config = config
        self.name = name

    def on_train_begin(self, trainer, logs=None):
        if self.enabled:
            self.wandb.init(
                project=self.project,
                config=self.config,
                name=self.name
            )
            logger.info("W&B logging initialized")

    def on_epoch_end(self, epoch, trainer, logs=None):
        if self.enabled and logs:
            log_dict = {'epoch': epoch}

            # Add all metrics
            for key, value in logs.items():
                if value is not None:
                    log_dict[key] = value

            self.wandb.log(log_dict)

    def on_train_end(self, trainer, logs=None):
        if self.enabled:
            self.wandb.finish()
            logger.info("W&B logging finished")


class TensorBoardLogger(Callback):
    """TensorBoard logging callback."""

    def __init__(self, log_dir: str):
        """
        Initialize TensorBoard logger.

        Args:
            log_dir: Directory for TensorBoard logs
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            self.enabled = True
            logger.info(f"TensorBoard logging enabled: {log_dir}")
        except ImportError:
            logger.warning("tensorboard not installed. TensorBoard logging disabled.")
            self.writer = None
            self.enabled = False

    def on_epoch_end(self, epoch, trainer, logs=None):
        if self.enabled and logs:
            for key, value in logs.items():
                if value is not None:
                    self.writer.add_scalar(key, value, epoch)

    def on_train_end(self, trainer, logs=None):
        if self.enabled:
            self.writer.close()
            logger.info("TensorBoard logging finished")


class PlotLogger(Callback):
    """
    Plot generation callback.

    Creates training visualizations and saves them to disk.
    """

    def __init__(
        self,
        output_dir: str,
        plot_every_n_epochs: int = 10,
        create_final_report: bool = True
    ):
        """
        Initialize plot logger.

        Args:
            output_dir: Directory to save plots
            plot_every_n_epochs: Create plots every N epochs
            create_final_report: Whether to create final report
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plot_every_n_epochs = plot_every_n_epochs
        self.create_final_report = create_final_report

        # History storage
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'lr': [],
            'grad_norm': []
        }

    def on_epoch_end(self, epoch, trainer, logs=None):
        if logs:
            # Update history
            for key in self.history.keys():
                if key in logs and logs[key] is not None:
                    self.history[key].append(float(logs[key]))

            # Create plots
            if (epoch + 1) % self.plot_every_n_epochs == 0:
                self.create_training_plots(epoch)

    def on_train_end(self, trainer, logs=None):
        if self.create_final_report:
            self.create_training_plots(trainer.current_epoch, is_final=True)

    def create_training_plots(self, epoch: int, is_final: bool = False):
        """
        Create training visualization plots.

        Args:
            epoch: Current epoch
            is_final: Whether this is the final report
        """
        epochs = list(range(1, len(self.history['train_loss']) + 1))

        if not epochs:
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        title = 'Final Training Report' if is_final else f'Training Progress - Epoch {epoch + 1}'
        fig.suptitle(title, fontsize=16, fontweight='bold')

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
        if self.history['lr']:
            ax.plot(epochs, self.history['lr'], 'g-', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Learning Rate')
            ax.set_title('Learning Rate Schedule')
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3)
        else:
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
            ax.axis('off')

        # Plot 4: Summary statistics
        ax = axes[1, 1]
        summary_text = self._create_summary_text()
        ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='center', fontfamily='monospace')
        ax.axis('off')

        plt.tight_layout()

        # Save plot
        filename = 'final_report.png' if is_final else f'training_epoch_{epoch + 1}.png'
        plot_path = self.output_dir / filename
        fig.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

        logger.info(f"Training plot saved: {plot_path}")

    def _create_summary_text(self) -> str:
        """Create summary statistics text."""
        lines = ["Training Summary", "=" * 30]

        if self.history['train_loss']:
            final_train_loss = self.history['train_loss'][-1]
            best_train_loss = min(self.history['train_loss'])
            lines.append(f"Final train loss: {final_train_loss:.4f}")
            lines.append(f"Best train loss:  {best_train_loss:.4f}")

        if self.history['val_loss']:
            final_val_loss = self.history['val_loss'][-1]
            best_val_loss = min(self.history['val_loss'])
            best_epoch = self.history['val_loss'].index(best_val_loss) + 1
            lines.append(f"\nFinal val loss:   {final_val_loss:.4f}")
            lines.append(f"Best val loss:    {best_val_loss:.4f}")
            lines.append(f"Best epoch:       {best_epoch}")

        lines.append(f"\nTotal epochs:     {len(self.history['train_loss'])}")

        return "\n".join(lines)
