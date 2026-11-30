"""
Engine Module for GEMINI-Mol

New refactored training infrastructure with clean separation of concerns:
- trainer.py: Core training loop
- callbacks.py: Event-driven hooks for monitoring/logging/checkpointing
- callbacks_integration.py: Integration with TrainingMonitor and MetricsTracker

Usage:
    from gemini_mol.engine import Trainer, CombinedMonitoringCallback, CheckpointCallback

    callbacks = [
        CombinedMonitoringCallback(  # Uses all callbacks internally
            output_dir="outputs",
            visualize=True,
            use_wandb=True
        ),
        CheckpointCallback(output_dir="outputs")
    ]
"""

from .trainer import Trainer
from .callbacks import (
    Callback,
    CallbackList,
    ProgressCallback,
    MetricsCallback,
    CheckpointCallback,
    EarlyStoppingCallback,
    PerformanceCallback,
    FileLoggingCallback,
    WandBModelWatchCallback
)
from .callbacks_integration import (
    TrainingMonitorCallback,
    MetricsTrackerCallback,
    CombinedMonitoringCallback
)

__all__ = [
    # Core
    "Trainer",

    # Base callbacks from callbacks.py
    "Callback",
    "CallbackList",
    "ProgressCallback",
    "MetricsCallback",
    "CheckpointCallback",
    "EarlyStoppingCallback",
    "PerformanceCallback",
    "FileLoggingCallback",
    "WandBModelWatchCallback",

    # Integration callbacks (wrapping TrainingMonitor and MetricsTracker)
    "TrainingMonitorCallback",
    "MetricsTrackerCallback",
    "CombinedMonitoringCallback",
]
