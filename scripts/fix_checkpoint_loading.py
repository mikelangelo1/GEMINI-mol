#!/usr/bin/env python3
"""
Workaround for PyTorch 2.6+ weights_only default change.
Registers Chemprop classes as safe globals for checkpoint loading.
"""
import torch.serialization

# Register Chemprop metrics as safe globals
try:
    from chemprop.nn.metrics import RMSE, R2Score
    torch.serialization.add_safe_globals([RMSE, R2Score])
    print("Registered Chemprop metrics as safe globals")
except Exception as e:
    print(f"Warning: Could not register metrics: {e}")
