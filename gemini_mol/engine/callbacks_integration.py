"""
Integration Callbacks for GEMINI-Mol

Wraps TrainingMonitor and MetricsTracker into the callback system,
and extends the base callbacks from callbacks.py.
"""

import logging
from typing import Dict, Optional
from pathlib import Path

from .callbacks import (
    Callback,
    ProgressCallback,
    MetricsCallback,
    PerformanceCallback,
    FileLoggingCallback,
    WandBModelWatchCallback
)
from ..core.training_monitor import TrainingMonitor
from ..core.metrics_tracker import MetricsTracker

logger = logging.getLogger(__name__)


class TrainingMonitorCallback(Callback):
    """
    Callback that wraps TrainingMonitor for comprehensive visualization and logging.

    Provides:
    - Loss curve visualization
    - Gradient norm tracking
    - Learning rate plots
    - Resource utilization monitoring
    - W&B / TensorBoard logging
    """

    def __init__(
        self,
        output_dir: str,
        visualize: bool = True,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        plot_every_n_epochs: int = 10
    ):
        """
        Initialize training monitor callback.

        Args:
            output_dir: Directory for outputs
            visualize: Whether to create plots
            use_wandb: Enable Weights & Biases logging
            use_tensorboard: Enable TensorBoard logging
            plot_every_n_epochs: Plot frequency
        """
        self.monitor = TrainingMonitor(
            output_dir=output_dir,
            visualize=visualize,
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
            plot_every_n_epochs=plot_every_n_epochs
        )

    def on_train_begin(self, trainer, logs: Optional[Dict] = None):
        """Initialize monitoring at training start."""
        # Prepare config dict for monitor
        config = logs if logs else {}
        if hasattr(trainer, 'config'):
            config = {**trainer.config, **config}
        self.monitor.on_train_begin(config)

    def on_epoch_begin(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Record epoch start."""
        self.monitor.on_epoch_begin(epoch)

    def on_epoch_end(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Record metrics and create visualizations."""
        if logs:
            # Pass logs to on_epoch_end for logging to W&B/TensorBoard
            # on_epoch_end will handle appending to history AND creating visualizations
            # DON'T call create_visualizations separately - it's already called inside on_epoch_end!
            self.monitor.on_epoch_end(
                epoch=epoch,
                train_loss=logs.get('train_loss'),
                val_loss=logs.get('val_loss'),
                learning_rate=logs.get('lr'),
                grad_norm=logs.get('grad_norm'),
                metrics=logs
            )

    def on_train_end(self, trainer, logs: Optional[Dict] = None):
        """Finalize monitoring and save final plots."""
        # Create final visualization
        self.monitor._create_training_dashboard()

        # Save history and create final report
        self.monitor._save_history()
        self.monitor.create_final_report()

        # Finalize W&B/TensorBoard
        final_metrics = logs if logs else {}
        self.monitor.on_train_end(final_metrics)

        logger.info(f"Training monitor saved to: {self.monitor.output_dir}")


class MetricsTrackerCallback(Callback):
    """
    Callback that wraps MetricsTracker for detailed performance metrics.

    Provides:
    - Batch-level timing
    - GPU memory tracking
    - Throughput computation
    - Resource utilization stats
    """

    def __init__(
        self,
        track_molecular_metrics: bool = False,
        track_resource_metrics: bool = True
    ):
        """
        Initialize metrics tracker callback.

        Args:
            track_molecular_metrics: Track molecular properties
            track_resource_metrics: Track GPU/memory usage
        """
        self.tracker = None  # Will be initialized with device from trainer
        self.track_molecular = track_molecular_metrics
        self.track_resources = track_resource_metrics

    def on_train_begin(self, trainer, logs: Optional[Dict] = None):
        """Initialize tracker with trainer's device."""
        self.tracker = MetricsTracker(
            track_molecular_metrics=self.track_molecular,
            track_resource_metrics=self.track_resources,
            device=trainer.device
        )

    def on_batch_begin(self, batch_idx: int, trainer, logs: Optional[Dict] = None):
        """Start batch timer."""
        if self.tracker:
            self.tracker.start_timer(f'batch_{batch_idx}')

    def on_batch_end(self, batch_idx: int, trainer, logs: Optional[Dict] = None):
        """Record batch metrics."""
        if self.tracker:
            elapsed = self.tracker.stop_timer(f'batch_{batch_idx}')

            # Record timing
            self.tracker.batch_metrics['batch_time'].append(elapsed)

            # Track resources if enabled
            if self.track_resources:
                resource_metrics = self.tracker.get_resource_metrics()
                for key, value in resource_metrics.items():
                    self.tracker.batch_metrics[key].append(value)

    def on_epoch_end(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Aggregate and log epoch metrics."""
        if self.tracker:
            # Compute aggregated metrics
            epoch_metrics = self.tracker.compute_epoch_metrics()

            # Add to logs for other callbacks
            if logs is not None:
                logs.update(epoch_metrics)

            # Log summary
            if self.track_resources:
                # Get GPU memory in GB (converted from MB)
                gpu_mem_mb = epoch_metrics.get('gpu_memory_allocated_mb_mean', None)
                gpu_mem = (gpu_mem_mb / 1024.0) if gpu_mem_mb is not None else 0.0

                # Get batch time in ms (converted from seconds)
                batch_time_sec = epoch_metrics.get('batch_time_mean', None)
                batch_time = (batch_time_sec * 1000.0) if batch_time_sec is not None else 0.0

                logger.info(f"Epoch {epoch + 1} resources: "
                           f"GPU={gpu_mem:.2f}GB, "
                           f"Time={batch_time:.2f}ms/batch")

            # Reset batch metrics for next epoch
            self.tracker.reset_batch_metrics()


class CombinedMonitoringCallback(Callback):
    """
    Combines all monitoring callbacks for complete training observability.

    Integrates:
    - ProgressCallback: Console progress logging
    - MetricsCallback: Metrics history tracking
    - PerformanceCallback: Timing and resource monitoring
    - FileLoggingCallback: File-based logging
    - TrainingMonitorCallback: Visualization and external logging
    - MetricsTrackerCallback: Detailed performance metrics
    - WandBModelWatchCallback: W&B model watching (optional)
    """

    def __init__(
        self,
        output_dir: str,
        visualize: bool = True,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        plot_every_n_epochs: int = 10,
        track_resources: bool = True,
        log_to_file: bool = True,
        log_interval: int = 10
    ):
        """
        Initialize combined monitoring.

        Args:
            output_dir: Directory for outputs
            visualize: Create visualizations
            use_wandb: Enable W&B
            use_tensorboard: Enable TensorBoard
            plot_every_n_epochs: Plot frequency
            track_resources: Track GPU/memory
            log_to_file: Enable file logging
            log_interval: Performance logging interval (batches)
        """
        output_dir = Path(output_dir)

        # Core callbacks from callbacks.py
        self.progress_callback = ProgressCallback()
        self.metrics_callback = MetricsCallback(output_dir=str(output_dir))
        self.performance_callback = PerformanceCallback(
            output_dir=str(output_dir),
            log_interval=log_interval
        )

        # File logging
        self.file_logging_callback = None
        if log_to_file:
            self.file_logging_callback = FileLoggingCallback(
                output_dir=str(output_dir)
            )

        # TrainingMonitor integration
        self.monitor_callback = TrainingMonitorCallback(
            output_dir=str(output_dir),
            visualize=visualize,
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
            plot_every_n_epochs=plot_every_n_epochs
        )

        # MetricsTracker integration
        self.metrics_tracker_callback = MetricsTrackerCallback(
            track_molecular_metrics=False,
            track_resource_metrics=track_resources
        )

        # W&B model watching
        self.wandb_watch_callback = None
        if use_wandb:
            self.wandb_watch_callback = WandBModelWatchCallback(log_freq=100)

        logger.info("CombinedMonitoringCallback initialized with:")
        logger.info("  ProgressCallback")
        logger.info("  MetricsCallback")
        logger.info("  PerformanceCallback")
        if log_to_file:
            logger.info("  FileLoggingCallback")
        logger.info("  TrainingMonitorCallback")
        logger.info("  MetricsTrackerCallback")
        if use_wandb:
            logger.info("  WandBModelWatchCallback")

    def on_train_begin(self, trainer, logs: Optional[Dict] = None):
        """Initialize all monitoring systems."""
        self.progress_callback.on_train_begin(trainer, logs)
        self.metrics_callback.on_train_begin(trainer, logs)
        self.performance_callback.on_train_begin(trainer, logs)

        if self.file_logging_callback:
            self.file_logging_callback.on_train_begin(trainer, logs)

        self.monitor_callback.on_train_begin(trainer, logs)
        self.metrics_tracker_callback.on_train_begin(trainer, logs)

        if self.wandb_watch_callback:
            self.wandb_watch_callback.on_train_begin(trainer, logs)

    def on_epoch_begin(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Delegate to all callbacks."""
        self.progress_callback.on_epoch_begin(epoch, trainer, logs)
        self.metrics_callback.on_epoch_begin(epoch, trainer, logs)
        self.performance_callback.on_epoch_begin(epoch, trainer, logs)

        if self.file_logging_callback:
            self.file_logging_callback.on_epoch_begin(epoch, trainer, logs)

        self.monitor_callback.on_epoch_begin(epoch, trainer, logs)
        self.metrics_tracker_callback.on_epoch_begin(epoch, trainer, logs)

    def on_batch_begin(self, batch_idx: int, trainer, logs: Optional[Dict] = None):
        """Delegate to all callbacks."""
        self.performance_callback.on_batch_begin(batch_idx, trainer, logs)
        self.metrics_tracker_callback.on_batch_begin(batch_idx, trainer, logs)

    def on_batch_end(self, batch_idx: int, trainer, logs: Optional[Dict] = None):
        """Delegate to all callbacks."""
        self.performance_callback.on_batch_end(batch_idx, trainer, logs)
        self.metrics_tracker_callback.on_batch_end(batch_idx, trainer, logs)

    def on_epoch_end(self, epoch: int, trainer, logs: Optional[Dict] = None):
        """Aggregate metrics and create visualizations."""
        # Progress and metrics
        self.progress_callback.on_epoch_end(epoch, trainer, logs)
        self.metrics_callback.on_epoch_end(epoch, trainer, logs)

        # Performance tracking
        self.performance_callback.on_epoch_end(epoch, trainer, logs)
        self.metrics_tracker_callback.on_epoch_end(epoch, trainer, logs)

        # File logging
        if self.file_logging_callback:
            self.file_logging_callback.on_epoch_end(epoch, trainer, logs)

        # Visualization and monitoring
        self.monitor_callback.on_epoch_end(epoch, trainer, logs)

    def on_train_end(self, trainer, logs: Optional[Dict] = None):
        """Finalize all monitoring."""
        self.progress_callback.on_train_end(trainer, logs)
        self.metrics_callback.on_train_end(trainer, logs)
        self.performance_callback.on_train_end(trainer, logs)

        if self.file_logging_callback:
            self.file_logging_callback.on_train_end(trainer, logs)

        self.monitor_callback.on_train_end(trainer, logs)
