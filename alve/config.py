"""
ALVe Configuration System

Centralizes all runtime configuration for ALVe subsystems.
All optimizations are toggleable via config — no hardcoded behaviors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# KV Cache Tier Configuration
# ---------------------------------------------------------------------------


@dataclass
class KVCacheTierConfig:
    """Configuration for a single KV cache tier."""

    enabled: bool = True
    max_size_mb: int = 512
    precision: str = "fp16"  # fp16, fp8, int8, int4
    compression: str = "none"  # none, zstd, lz4
    eviction_policy: str = "lru"  # lru, semantic, importance


# ---------------------------------------------------------------------------
# Subsystem Configurations
# ---------------------------------------------------------------------------


@dataclass
class WeightStreamerConfig:
    """Predictive Weight Streaming configuration."""

    enabled: bool = True
    prefetch_depth: int = 2  # How many layers ahead to prefetch
    async_io: bool = True
    memory_map: bool = True  # Use mmap for weight files
    io_priority: str = "normal"  # low, normal, high
    release_delay: int = 2  # Layers behind current to release


@dataclass
class KVCacheConfig:
    """Hierarchical KV Cache Virtualization configuration."""

    enabled: bool = True
    hot_tier: KVCacheTierConfig = field(
        default_factory=lambda: KVCacheTierConfig(
            max_size_mb=256,
            precision="fp16",
        )
    )
    warm_tier: KVCacheTierConfig = field(
        default_factory=lambda: KVCacheTierConfig(
            max_size_mb=1024,
            precision="int8",
        )
    )
    cold_tier: KVCacheTierConfig = field(
        default_factory=lambda: KVCacheTierConfig(
            enabled=False,
            max_size_mb=4096,
            precision="int4",
            compression="zstd",
        )
    )
    chunk_size_tokens: int = 256
    ring_buffer_warm: bool = True
    selective_recomputation: bool = False


@dataclass
class PrecisionConfig:
    """Dynamic Precision Manager configuration."""

    enabled: bool = False  # Disabled by default — experimental
    attention_precision: str = "fp16"
    ffn_precision: str = "int8"
    early_layers_precision: str = "int8"
    adaptive: bool = False  # Runtime bit allocation


@dataclass
class SchedulerConfig:
    """Multi-Request Layer Scheduler configuration."""

    enabled: bool = True
    max_batch_size: int = 4
    single_user_priority: bool = True  # Prioritize latency for single user
    layer_batching: bool = True


@dataclass
class PrunerConfig:
    """Token & Attention Pruning configuration."""

    enabled: bool = False  # Disabled by default — experimental
    entropy_threshold: float = 0.1
    head_pruning: bool = False
    token_eviction: bool = False
    sparsification_ratio: float = 0.0  # 0 = no pruning


@dataclass
class ContextPagerConfig:
    """Semantic Context Paging configuration."""

    enabled: bool = False  # Disabled by default — experimental
    active_window_tokens: int = 4096
    summary_compression: bool = False
    importance_scoring: bool = False
    recoverable_segments: bool = True


@dataclass
class SpeculativeConfig:
    """Speculative Decoding configuration."""

    enabled: bool = False  # Requires draft model
    draft_model_path: str = ""
    max_draft_tokens: int = 5
    acceptance_threshold: float = 0.9


@dataclass
class KernelConfig:
    """Edge-Optimized Kernel configuration."""

    flash_attention: bool = True
    fused_kernels: bool = True
    cache_aligned_tensors: bool = True
    memory_bandwidth_priority: bool = True


# ---------------------------------------------------------------------------
# Master Configuration
# ---------------------------------------------------------------------------


@dataclass
class ALVeConfig:
    """
    Master configuration for the ALVe inference engine.

    All optimizations are toggleable. Sensible defaults are provided
    for edge devices with limited memory.
    """

    # Model
    model_path: str = ""
    model_format: str = "gguf"  # gguf, safetensors, pytorch

    # Memory budget
    max_ram_mb: int = 4096
    max_vram_mb: int = 0  # 0 = CPU only

    # Subsystems
    weight_streamer: WeightStreamerConfig = field(default_factory=WeightStreamerConfig)
    kv_cache: KVCacheConfig = field(default_factory=KVCacheConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    pruner: PrunerConfig = field(default_factory=PrunerConfig)
    context_pager: ContextPagerConfig = field(default_factory=ContextPagerConfig)
    speculative: SpeculativeConfig = field(default_factory=SpeculativeConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)

    # Runtime
    deterministic: bool = False
    log_level: str = "INFO"
    benchmark_mode: bool = False

    # --- Serialization -------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> ALVeConfig:
        """Load configuration from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        return cls._from_dict(data)

    @classmethod
    def from_env(cls) -> ALVeConfig:
        """Create config from environment variables (ALVE_ prefix)."""
        config = cls()
        model_path = os.environ.get("ALVE_MODEL_PATH")
        if model_path:
            config.model_path = model_path
        max_ram = os.environ.get("ALVE_MAX_RAM_MB")
        if max_ram:
            config.max_ram_mb = int(max_ram)
        max_vram = os.environ.get("ALVE_MAX_VRAM_MB")
        if max_vram:
            config.max_vram_mb = int(max_vram)
        return config

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> ALVeConfig:
        """Recursively build config from a dictionary."""
        config = cls()

        # Top-level scalar fields
        for key in ("model_path", "model_format", "max_ram_mb", "max_vram_mb",
                     "deterministic", "log_level", "benchmark_mode"):
            if key in data:
                setattr(config, key, data[key])

        # Subsystem configs
        _sub_map: dict[str, type] = {
            "weight_streamer": WeightStreamerConfig,
            "kv_cache": KVCacheConfig,
            "precision": PrecisionConfig,
            "scheduler": SchedulerConfig,
            "pruner": PrunerConfig,
            "context_pager": ContextPagerConfig,
            "speculative": SpeculativeConfig,
            "kernels": KernelConfig,
        }
        for key, klass in _sub_map.items():
            if key in data and isinstance(data[key], dict):
                sub_data = data[key]
                sub_config = klass()
                for field_name, value in sub_data.items():
                    if hasattr(sub_config, field_name):
                        setattr(sub_config, field_name, value)
                setattr(config, key, sub_config)

        return config

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a plain dictionary."""
        from dataclasses import asdict
        return asdict(self)
