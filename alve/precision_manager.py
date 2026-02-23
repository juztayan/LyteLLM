"""
Dynamic Precision Manager

Adaptively adjusts numerical precision per layer type to optimize
memory usage while preserving model quality.

Static quantization wastes potential — ALVe adjusts dynamically:
  - Attention layers: higher precision (fp16)
  - FFN layers: mid precision (int8)
  - Early blocks: lower precision (int8/int4)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

from alve.config import PrecisionConfig

logger = logging.getLogger(__name__)


class Precision(Enum):
    """Supported precision formats."""

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"
    INT8 = "int8"
    INT4 = "int4"

    @property
    def bits(self) -> int:
        return {
            "fp32": 32, "fp16": 16, "bf16": 16,
            "fp8": 8, "int8": 8, "int4": 4,
        }[self.value]


@dataclass
class LayerPrecisionProfile:
    """Precision assignment for a single layer."""

    layer_index: int
    layer_type: str  # "attention", "ffn", "embedding", "norm"
    assigned_precision: Precision
    importance_score: float = 1.0  # Higher = more important


class DynamicPrecisionManager:
    """
    Runtime precision manager that assigns and adapts per-layer precision.

    Supports:
      - Static per-type assignments
      - (Future) Importance-based adaptive scaling
      - (Future) Runtime bit allocation via control model
    """

    def __init__(self, config: PrecisionConfig) -> None:
        self.config = config
        self._profiles: dict[int, LayerPrecisionProfile] = {}
        self._type_map: dict[str, Precision] = {
            "attention": Precision(config.attention_precision),
            "ffn": Precision(config.ffn_precision),
            "embedding": Precision.FP16,
            "norm": Precision.FP16,
        }
        logger.info(
            "PrecisionManager initialized — attention=%s, ffn=%s, adaptive=%s",
            config.attention_precision,
            config.ffn_precision,
            config.adaptive,
        )

    def assign_precision(
        self,
        layer_index: int,
        layer_type: str,
        total_layers: int,
    ) -> Precision:
        """
        Determine the precision for a given layer.

        Early layers (first 25%) get lower precision unless overridden.
        """
        if not self.config.enabled:
            return Precision.FP16

        # Early layer downgrade
        is_early = layer_index < (total_layers * 0.25)
        if is_early and layer_type in ("attention", "ffn"):
            precision = Precision(self.config.early_layers_precision)
        else:
            precision = self._type_map.get(layer_type, Precision.FP16)

        profile = LayerPrecisionProfile(
            layer_index=layer_index,
            layer_type=layer_type,
            assigned_precision=precision,
        )
        self._profiles[layer_index] = profile

        return precision

    def get_profile(self, layer_index: int) -> LayerPrecisionProfile | None:
        """Get the precision profile for a layer."""
        return self._profiles.get(layer_index)

    def get_memory_savings_ratio(self) -> float:
        """
        Estimate memory savings compared to full FP16.

        Returns a ratio where 1.0 = no savings, 0.5 = 50% savings.
        """
        if not self._profiles:
            return 1.0

        total_bits = 0
        baseline_bits = 0
        for profile in self._profiles.values():
            total_bits += profile.assigned_precision.bits
            baseline_bits += 16  # FP16 baseline

        return total_bits / baseline_bits if baseline_bits else 1.0

    def update_importance(self, layer_index: int, score: float) -> None:
        """
        Update the importance score for a layer.

        Future: used for adaptive precision scaling.
        """
        if layer_index in self._profiles:
            self._profiles[layer_index].importance_score = score

    def quantize_tensor(self, tensor: Any, target_precision: Precision) -> Any:
        """
        Quantize a tensor to the target precision.

        TODO: Implement actual quantization kernels.
        """
        # Placeholder — real implementation will use GGML/custom kernels
        return tensor

    def get_stats(self) -> dict[str, Any]:
        """Return precision assignment statistics."""
        if not self._profiles:
            return {"total_layers": 0, "savings_ratio": 1.0}

        precision_counts: dict[str, int] = {}
        for profile in self._profiles.values():
            key = profile.assigned_precision.value
            precision_counts[key] = precision_counts.get(key, 0) + 1

        return {
            "total_layers": len(self._profiles),
            "precision_distribution": precision_counts,
            "savings_ratio": self.get_memory_savings_ratio(),
        }
