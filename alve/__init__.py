"""
ALVe — Adaptive Layer Virtualization for Edge Devices

A memory-first transformer inference paradigm designed to run large language
models efficiently on resource-constrained edge hardware.
"""

__version__ = "0.1.0"
__author__ = "ALVe Contributors"

from alve.config import ALVeConfig
from alve.engine import InferenceEngine

__all__ = [
    "__version__",
    "ALVeConfig",
    "InferenceEngine",
]
