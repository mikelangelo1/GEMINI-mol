"""
Training Callbacks for GEMINI-Mol

Event-driven hooks for monitoring, logging, and checkpointing.
Clean separation from training logic.

Integrates with:
- core/training_monitor.py (TrainingMonitor)
- core/metrics_tracker.py (MetricsTracker)
"""

import logging
import sys
from typing import Dict, Any, Optional
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class Callback:
    """Base callback class."""

    def on_train_begin(self, trainer, logs: Optional[Dict] = None):
        """Called at the beginning of training."""
        pass

    def on_train_end(self, trainer, logs: Optional[Dict] = None):
        """Called at the end of training."""
        pass

    def on_epoch_begin(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Called at the beginning of each epoch."""
        pass

    def on_epoch_end(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Called at the end of each epoch."""
        pass

    def on_batch_begin(self, batch_idx: int, trainer, logs: Optional[Dict] = None):
        """Called at the beginning of each batch."""
        pass

    def on_batch_end(self, batch_idx: int, trainer, logs: Optional[Dict] = None):
        """Called at the end of each batch."""
        pass


class CallbackList:
    """Container for managing multiple callbacks."""

    def __init__(self, callbacks=None):
        self.callbacks = callbacks or []

    def append(self, callback):
        self.callbacks.append(callback)

    def on_train_begin(self, trainer, logs=None):
        for callback in self.callbacks:
            callback.on_train_begin(trainer, logs)

    def on_train_end(self, trainer, logs=None):
        for callback in self.callbacks:
            callback.on_train_end(trainer, logs)

    def on_epoch_begin(self, epoch, trainer, logs=None):
        for callback in self.callbacks:
            callback.on_epoch_begin(epoch, trainer, logs)

    def on_epoch_end(self, epoch, trainer, logs=None):
        for callback in self.callbacks:
            callback.on_epoch_end(epoch, trainer, logs)

    def on_batch_begin(self, batch_idx, trainer, logs=None):
        for callback in self.callbacks:
            callback.on_batch_begin(batch_idx, trainer, logs)

    def on_batch_end(self, batch_idx, trainer, logs=None):
        for callback in self.callbacks:
            callback.on_batch_end(batch_idx, trainer, logs)


class ProgressCallback(Callback):
    """Simple console progress logging."""

    def on_epoch_end(self, epoch, trainer, logs=None):
        if logs:
            msg = f"Epoch {epoch + 1}: "

            if 'train_loss' in logs:
                msg += f"train_loss={logs['train_loss']:.4f}"
            else:
                msg += "train_loss=N/A"
                logger.warning("FALLBACK: 'train_loss' not found in epoch logs")

            if 'val_loss' in logs:
                msg += f", val_loss={logs['val_loss']:.4f}"

            if 'lr' in logs:
                msg += f", lr={logs['lr']:.2e}"

            logger.info(msg)


class MetricsCallback(Callback):
    """Track and save training metrics."""

    def __init__(self, output_dir: str, resume: bool = False):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'lr': [],
            'grad_norm': []
        }
        
        if resume:
            history_path = self.output_dir / "metrics_history.json"
            if history_path.exists():
                try:
                    with open(history_path, 'r') as f:
                        loaded_history = json.load(f)
                        # Merge loaded history
                        for key in self.history.keys():
                            if key in loaded_history:
                                self.history[key] = loaded_history[key]
                    logger.info(f"Resumed metrics history from {history_path}")
                except Exception as e:
                    logger.warning(f"Failed to load metrics history: {e}")

    def on_epoch_end(self, epoch, trainer, logs=None):
        if logs:
            for key in self.history.keys():
                if key in logs:
                    self.history[key].append(float(logs[key]))

            # Save history
            history_path = self.output_dir / "metrics_history.json"
            with open(history_path, 'w') as f:
                json.dump(self.history, f, indent=2)

    def get_history(self):
        return self.history


class CheckpointCallback(Callback):
    """Save model checkpoints."""

    def __init__(self, output_dir: str, save_best_only: bool = True, monitor: str = 'val_loss'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.best_value = float('inf')

    def on_epoch_end(self, epoch, trainer, logs=None):
        if logs and self.monitor in logs:
            current_value = logs[self.monitor]

            # Check if this is the best model
            is_best = current_value < self.best_value

            if is_best:
                self.best_value = current_value
                checkpoint_path = self.output_dir / "best_model.pth"
                trainer.save_checkpoint(checkpoint_path)
                logger.info(f"Saved best model ({self.monitor}={current_value:.4f})")

            if not self.save_best_only:
                checkpoint_path = self.output_dir / f"checkpoint_epoch_{epoch + 1}.pth"
                trainer.save_checkpoint(checkpoint_path)


class GenerationValidationCallback(Callback):
    """Periodically checkpoint and GENERATE molecules to track whether the model is
    actually learning to produce valid structures (fail-fast monitoring).

    Every ``every_n_steps`` training steps: saves a step checkpoint, then runs
    de-novo generation for a fixed held-out pocket and logs the fraction of
    generated molecules that are connected / RDKit-parseable / aromatic. This
    surfaces problems early so a long run is not wasted on a model that cannot
    generate valid molecules. Fully best-effort: any error disables further checks
    and never interrupts training.
    """

    def __init__(self, output_dir, every_n_steps: int = 1000,
                 num_mols: int = 6, num_atoms: int = 15):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.every_n_steps = every_n_steps
        self.num_mols = num_mols
        self.num_atoms = num_atoms
        self.step = 0
        self._gen = None
        self._target = None
        self._enabled = True

    def _build(self, trainer):
        """Lazily build a held-out ProteinTarget + generator from the model."""
        import torch
        from torch_geometric.data import Data
        from ..core.generation.base_generator import GEMINIMolGenerator
        from ..core.multi_objective import ObjectiveEmbedding
        from ..modules.uncertainty.quantifier import UncertaintyCalibrator
        from ..core.multi_target_selectivity import ProteinTarget

        loader = trainer.val_loader or trainer.train_loader
        batch = next(iter(loader)).to(trainer.device)
        # first graph's protein atoms (clean coords — before any train mutation)
        g0 = (batch.batch == 0)
        prot = g0 & (~batch.lig_flag.bool())
        px = batch.x[prot].detach().long()
        ppos = batch.pos[prot].detach().float()
        atoms = Data(x=px, pos=ppos)
        H = trainer.model.config.hidden_size
        T = trainer.diffusion_scheduler.num_timesteps
        self._target = ProteinTarget(
            name="monitor", features=torch.zeros(1, H, device=trainer.device),
            center=ppos.mean(0), size=15.0, pos=ppos, atom_types=px, atoms=atoms)
        self._gen = GEMINIMolGenerator(
            model=trainer.model, diffusion_denoiser=trainer.diffusion_denoiser,
            diffusion_scheduler=trainer.diffusion_scheduler,
            objective_embedding=ObjectiveEmbedding(embedding_dim=256).to(trainer.device),
            uncertainty_calibrator=UncertaintyCalibrator(num_timesteps=T),
            device=trainer.device)

    def on_batch_end(self, batch_idx, trainer, logs=None):
        self.step += 1
        if not self._enabled or self.step % self.every_n_steps != 0:
            return
        try:
            from rdkit import Chem
            from ..config.generation_config import GenerationConfig
            # Save this step's weights for later probing, but PRUNE older step
            # checkpoints first — keeping every one (~75MB each) filled the disk on
            # the prior run (230 files / 17GB -> ENOSPC). Keep only the latest.
            for old in self.output_dir.glob("checkpoint_step_*.pth"):
                try:
                    old.unlink()
                except OSError:
                    pass
            trainer.save_checkpoint(self.output_dir / f"checkpoint_step_{self.step}.pth")
            if self._gen is None:
                self._build(trainer)
            was_training = trainer.model.training
            cfg = GenerationConfig(
                num_molecules=self.num_mols, num_atoms=self.num_atoms,
                use_uncertainty_rejection=False, guidance_scale=1.0,
                use_multi_objective=False, use_multi_target=False)
            res = self._gen.generate(self._target, cfg, reconstruct=True)
            trainer.model.train(was_training)
            smis = [s for s in res.smiles if s]
            parsed = [m for m in (Chem.MolFromSmiles(s) for s in smis) if m is not None]
            arom = sum(1 for m in parsed if any(a.GetIsAromatic() for a in m.GetAtoms()))
            k = self.num_mols
            logger.info(
                f"[GEN-CHECK step {self.step}] connected={len(smis)/k*100:.0f}% "
                f"parsed={len(parsed)/k*100:.0f}% aromatic={arom/max(len(parsed),1)*100:.0f}% "
                f"| examples={[Chem.MolToSmiles(m) for m in parsed[:3]]}")
        except Exception as e:
            logger.warning(f"[GEN-CHECK] disabled after error: {type(e).__name__}: {e}")
            self._enabled = False


class EarlyStoppingCallback(Callback):
    """Early stopping based on validation metric."""

    def __init__(self, monitor: str = 'val_loss', patience: int = 10, min_delta: float = 0.0):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.best_value = float('inf')
        self.wait = 0
        self.stopped_epoch = 0

    def on_epoch_end(self, epoch, trainer, logs=None):
        if logs and self.monitor in logs:
            current_value = logs[self.monitor]

            if current_value < self.best_value - self.min_delta:
                self.best_value = current_value
                self.wait = 0
            else:
                self.wait += 1

                if self.wait >= self.patience:
                    self.stopped_epoch = epoch
                    trainer.stop_training = True
                    logger.info(f"Early stopping triggered at epoch {epoch + 1}")

    def on_train_end(self, trainer, logs=None):
        if self.stopped_epoch > 0:
            logger.info(f"Stopped at epoch {self.stopped_epoch + 1}, "
                       f"best {self.monitor}: {self.best_value:.4f}")


class PerformanceCallback(Callback):
    """
    Track performance metrics including timing and memory usage.

    Monitors:
    - Batch processing time
    - Forward/backward pass timing
    - GPU memory usage
    - Throughput (samples/sec)
    """

    def __init__(self, output_dir: Optional[str] = None, log_interval: int = 10):
        """
        Args:
            output_dir: Directory to save performance logs
            log_interval: Log performance stats every N batches
        """
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.log_interval = log_interval

        # Timing tracking
        self.batch_times = []
        self.epoch_times = []

        # Memory tracking
        self.memory_stats = {
            'allocated': [],
            'reserved': [],
            'max_allocated': []
        }

        # Throughput tracking
        self.samples_per_sec = []

        # Internal state
        self._batch_start_time = None
        self._epoch_start_time = None
        self._batch_count = 0

    def on_epoch_begin(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Start epoch timer."""
        import time
        self._epoch_start_time = time.time()
        self._batch_count = 0

    def on_batch_begin(self, batch_idx: int, trainer, logs: Optional[Dict] = None):
        """Start batch timer."""
        import time
        self._batch_start_time = time.time()

    def on_batch_end(self, batch_idx: int, trainer, logs: Optional[Dict] = None):
        """Record batch timing and memory."""
        import time
        import torch

        # Batch timing
        batch_time = time.time() - self._batch_start_time
        self.batch_times.append(batch_time)
        self._batch_count += 1

        # Memory tracking (if CUDA available)
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(trainer.device) / 1024**3  # GB
            reserved = torch.cuda.memory_reserved(trainer.device) / 1024**3
            max_allocated = torch.cuda.max_memory_allocated(trainer.device) / 1024**3

            self.memory_stats['allocated'].append(allocated)
            self.memory_stats['reserved'].append(reserved)
            self.memory_stats['max_allocated'].append(max_allocated)

        # Log periodically
        if (batch_idx + 1) % self.log_interval == 0:
            avg_batch_time = sum(self.batch_times[-self.log_interval:]) / min(self.log_interval, len(self.batch_times))

            msg = f"Batch {batch_idx + 1}: {avg_batch_time*1000:.2f}ms/batch"

            if torch.cuda.is_available():
                msg += f", GPU: {reserved:.2f}GB"

            logger.debug(msg)

    def on_epoch_end(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Record epoch timing and compute statistics."""
        import time

        epoch_time = time.time() - self._epoch_start_time
        self.epoch_times.append(epoch_time)

        # Compute epoch statistics
        avg_batch_time = sum(self.batch_times[-self._batch_count:]) / self._batch_count if self._batch_count > 0 else 0

        # Estimate throughput (approximate)
        # This assumes batch size info is available in logs
        if logs and 'batch_size' in logs:
            batch_size = logs['batch_size']
        else:
            batch_size = 1
            if logs is not None:  # Only warn if logs exist but batch_size missing
                logger.warning(
                    "FALLBACK: 'batch_size' not found in logs. "
                    "Using batch_size=1 for throughput calculation. "
                    "Throughput metrics will be incorrect!"
                )
        throughput = batch_size / avg_batch_time if avg_batch_time > 0 else 0
        self.samples_per_sec.append(throughput)

        logger.info(f"Epoch {epoch + 1} completed in {epoch_time:.2f}s "
                   f"({avg_batch_time*1000:.2f}ms/batch, "
                   f"{throughput:.1f} samples/sec)")

        # Save performance stats
        if self.output_dir:
            self._save_performance_stats(epoch)

    def _save_performance_stats(self, epoch: int):
        """Save performance statistics to file."""
        import torch

        stats = {
            'epoch': epoch + 1,
            'epoch_time_sec': self.epoch_times[-1],
            'avg_batch_time_ms': sum(self.batch_times[-self._batch_count:]) / self._batch_count * 1000 if self._batch_count > 0 else 0,
            'throughput_samples_per_sec': self.samples_per_sec[-1] if self.samples_per_sec else 0
        }

        if torch.cuda.is_available() and self.memory_stats['allocated']:
            stats['gpu_memory_gb'] = {
                'allocated': self.memory_stats['allocated'][-1],
                'reserved': self.memory_stats['reserved'][-1],
                'max_allocated': self.memory_stats['max_allocated'][-1]
            }

        # Append to performance log
        perf_log_path = self.output_dir / "performance.jsonl"
        with open(perf_log_path, 'a') as f:
            f.write(json.dumps(stats) + '\n')

    def get_summary(self) -> Dict[str, Any]:
        """Get performance summary statistics."""
        import torch

        summary = {
            'total_batches': len(self.batch_times),
            'total_epochs': len(self.epoch_times),
            'avg_batch_time_ms': sum(self.batch_times) / len(self.batch_times) * 1000 if self.batch_times else 0,
            'avg_epoch_time_sec': sum(self.epoch_times) / len(self.epoch_times) if self.epoch_times else 0,
            'avg_throughput_samples_per_sec': sum(self.samples_per_sec) / len(self.samples_per_sec) if self.samples_per_sec else 0
        }

        if torch.cuda.is_available() and self.memory_stats['allocated']:
            summary['gpu_memory_gb'] = {
                'avg_allocated': sum(self.memory_stats['allocated']) / len(self.memory_stats['allocated']),
                'peak_allocated': max(self.memory_stats['max_allocated'])
            }

        return summary


class FileLoggingCallback(Callback):
    """
    Comprehensive file-based logging.

    Creates multiple log files:
    - training.log: Main training log (INFO level)
    - debug.log: Detailed debug information
    - error.log: Error messages only
    - metrics.log: Structured metrics logging
    """

    def __init__(self, output_dir: str, log_level: str = 'INFO', append: bool = False):
        """
        Args:
            output_dir: Directory for log files
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
            append: Whether to append to existing logs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_level = getattr(logging, log_level.upper())
        self.append = append

        # Setup file handlers
        self._setup_logging()

    def _setup_logging(self):
        """Setup multiple file handlers for different log types."""
        # Get root logger for gemini_mol
        root_logger = logging.getLogger('gemini_mol')
        root_logger.setLevel(logging.DEBUG)  # Capture all levels

        # Clear existing handlers to avoid duplicates
        root_logger.handlers.clear()

        # 1. Training log (INFO and above)
        training_handler = logging.FileHandler(self.output_dir / 'training.log')
        training_handler.setLevel(logging.INFO)
        training_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        training_handler.setFormatter(training_formatter)
        root_logger.addHandler(training_handler)

        # 2. Debug log (DEBUG and above)
        debug_handler = logging.FileHandler(self.output_dir / 'debug.log')
        debug_handler.setLevel(logging.DEBUG)
        debug_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        debug_handler.setFormatter(debug_formatter)
        root_logger.addHandler(debug_handler)

        # 3. Error log (ERROR and above)
        error_handler = logging.FileHandler(self.output_dir / 'error.log')
        error_handler.setLevel(logging.ERROR)
        error_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d]\n%(message)s\n',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        error_handler.setFormatter(error_formatter)
        root_logger.addHandler(error_handler)

        # 4. Console handler (INFO and above)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        root_logger.addHandler(console_handler)

        # Silence noisy per-sample DEBUG messages from data transforms
        for module in [
            'gemini_mol.data.transforms',
            'gemini_mol.data.functional_groups',
            'gemini_mol.data.fg_frames',
        ]:
            logging.getLogger(module).setLevel(logging.INFO)

        # Create metrics log file
        self.metrics_log = self.output_dir / 'metrics.log'
        
        mode = 'a' if self.append else 'w'
        # Only write header if not appending or if file doesn't exist
        write_header = not self.append or not self.metrics_log.exists()
        
        if write_header:
            with open(self.metrics_log, 'w') as f:
                f.write("# Epoch metrics log\n")
                f.write("# Format: epoch,train_loss,val_loss,lr,grad_norm\n")

        logger.info(f"File logging initialized in {self.output_dir}")
        logger.info(f"Log files: training.log, debug.log, error.log, metrics.log")

    def on_train_begin(self, trainer, logs: Optional[Dict] = None):
        """Log training start."""
        logger.info("=" * 70)
        logger.info("TRAINING STARTED")
        logger.info("=" * 70)

        if logs:
            logger.info(f"Configuration: {logs}")

    def on_epoch_end(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Log epoch metrics to file."""
        if logs:
            # Write structured metrics
            with open(self.metrics_log, 'a') as f:
                metrics_line = f"{epoch + 1},{logs.get('train_loss', '')},{logs.get('val_loss', '')},{logs.get('lr', '')},{logs.get('grad_norm', '')}\n"
                f.write(metrics_line)

    def on_train_end(self, trainer, logs: Optional[Dict] = None):
        """Log training completion."""
        logger.info("=" * 70)
        logger.info("TRAINING COMPLETED")
        logger.info("=" * 70)

        if logs:
            logger.info(f"Final results: {logs}")

        logger.info(f"All logs saved to: {self.output_dir}")


class WandBModelWatchCallback(Callback):
    """
    Enhanced W&B callback with model watching.

    Watches model gradients and parameters for better debugging.
    """

    def __init__(self, watch_model: bool = True, log_freq: int = 100):
        """
        Args:
            watch_model: Whether to watch model gradients/parameters
            log_freq: Frequency of gradient logging
        """
        self.watch_model = watch_model
        self.log_freq = log_freq
        self._wandb_available = False

        try:
            import wandb
            self._wandb_available = wandb.run is not None
        except ImportError:
            logger.warning("W&B not available, WandBModelWatchCallback disabled")

    def on_train_begin(self, trainer, logs: Optional[Dict] = None):
        """Setup model watching."""
        if not self._wandb_available:
            return

        if self.watch_model:
            try:
                import wandb

                # Watch model for gradients and parameters
                wandb.watch(
                    trainer.model,
                    log='all',  # Log gradients and parameters
                    log_freq=self.log_freq
                )

                # Also watch denoiser
                wandb.watch(
                    trainer.diffusion_denoiser,
                    log='all',
                    log_freq=self.log_freq
                )

                logger.info("W&B model watching enabled")

            except Exception as e:
                logger.warning(f"Failed to setup W&B model watching: {e}")
