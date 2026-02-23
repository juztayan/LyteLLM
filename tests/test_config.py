"""
ALVe Test Suite — Configuration & Smoke Tests
"""

import os
import tempfile

import pytest
import yaml

from alve import __version__
from alve.config import (
    ALVeConfig,
    ContextPagerConfig,
    KernelConfig,
    KVCacheConfig,
    PrecisionConfig,
    PrunerConfig,
    SchedulerConfig,
    SpeculativeConfig,
    WeightStreamerConfig,
)
from alve.engine import InferenceEngine


class TestVersion:
    """Verify package version is set."""

    def test_version_exists(self):
        assert __version__ is not None
        assert isinstance(__version__, str)
        assert len(__version__) > 0

    def test_version_format(self):
        parts = __version__.split(".")
        assert len(parts) == 3
        for part in parts:
            assert part.isdigit()


class TestALVeConfig:
    """Test the configuration system."""

    def test_default_config(self):
        config = ALVeConfig()
        assert config.max_ram_mb == 4096
        assert config.max_vram_mb == 0
        assert config.model_format == "gguf"
        assert config.deterministic is False
        assert config.log_level == "INFO"

    def test_subsystem_defaults(self):
        config = ALVeConfig()
        assert config.weight_streamer.enabled is True
        assert config.weight_streamer.prefetch_depth == 2
        assert config.kv_cache.enabled is True
        assert config.precision.enabled is False  # Experimental
        assert config.scheduler.enabled is True
        assert config.pruner.enabled is False  # Experimental
        assert config.context_pager.enabled is False  # Experimental
        assert config.speculative.enabled is False  # Requires draft model
        assert config.kernels.flash_attention is True

    def test_kv_tiers(self):
        config = ALVeConfig()
        assert config.kv_cache.hot_tier.max_size_mb == 256
        assert config.kv_cache.hot_tier.precision == "fp16"
        assert config.kv_cache.warm_tier.max_size_mb == 1024
        assert config.kv_cache.warm_tier.precision == "int8"
        assert config.kv_cache.cold_tier.enabled is False

    def test_from_yaml(self):
        yaml_content = {
            "model_path": "/tmp/test.gguf",
            "max_ram_mb": 8192,
            "weight_streamer": {
                "prefetch_depth": 3,
                "async_io": False,
            },
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(yaml_content, f)
            f.flush()
            config = ALVeConfig.from_yaml(f.name)

        assert config.model_path == "/tmp/test.gguf"
        assert config.max_ram_mb == 8192
        assert config.weight_streamer.prefetch_depth == 3
        assert config.weight_streamer.async_io is False
        # Unchanged defaults
        assert config.weight_streamer.enabled is True
        os.unlink(f.name)

    def test_from_yaml_missing_file(self):
        with pytest.raises(FileNotFoundError):
            ALVeConfig.from_yaml("/nonexistent/path.yaml")

    def test_to_dict(self):
        config = ALVeConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert "model_path" in d
        assert "weight_streamer" in d
        assert "kv_cache" in d
        assert isinstance(d["weight_streamer"], dict)

    def test_all_toggleable(self):
        """Verify all subsystems have an 'enabled' toggle."""
        config = ALVeConfig()
        assert hasattr(config.weight_streamer, "enabled")
        assert hasattr(config.kv_cache, "enabled")
        assert hasattr(config.precision, "enabled")
        assert hasattr(config.scheduler, "enabled")
        assert hasattr(config.pruner, "enabled")
        assert hasattr(config.context_pager, "enabled")
        assert hasattr(config.speculative, "enabled")


class TestEngineInit:
    """Test engine initialization and lifecycle."""

    def test_engine_creates(self):
        config = ALVeConfig()
        engine = InferenceEngine(config)
        assert engine is not None
        assert engine._initialized is False

    def test_engine_initialize(self):
        config = ALVeConfig()
        engine = InferenceEngine(config)
        engine.initialize()
        assert engine._initialized is True

    def test_engine_double_initialize(self):
        config = ALVeConfig()
        engine = InferenceEngine(config)
        engine.initialize()
        engine.initialize()  # Should warn, not crash
        assert engine._initialized is True

    def test_engine_shutdown(self):
        config = ALVeConfig()
        engine = InferenceEngine(config)
        engine.initialize()
        engine.shutdown()
        assert engine._initialized is False

    def test_generate_without_init(self):
        config = ALVeConfig()
        engine = InferenceEngine(config)
        with pytest.raises(RuntimeError, match="not initialized"):
            engine.generate(input_tokens=[1, 2, 3])

    def test_generate_basic(self):
        config = ALVeConfig()
        engine = InferenceEngine(config)
        engine.initialize()
        result = engine.generate(input_tokens=[1, 2, 3], max_tokens=10)
        assert result is not None
        assert result.layers_processed == 32  # Default model layers
        assert result.total_time_ms >= 0

    def test_engine_stats(self):
        config = ALVeConfig()
        engine = InferenceEngine(config)
        engine.initialize()
        engine.generate(input_tokens=[1, 2, 3])
        stats = engine.get_stats()
        assert stats.total_inferences == 1
        assert stats.uptime_seconds >= 0

    def test_subsystem_stats(self):
        config = ALVeConfig()
        engine = InferenceEngine(config)
        engine.initialize()
        stats = engine.get_subsystem_stats()
        assert "weight_streamer" in stats
        assert "kv_cache" in stats
        assert "precision" in stats
        assert "scheduler" in stats
        assert "pruner" in stats
        assert "context_pager" in stats
        assert "speculative" in stats
        assert "kernels" in stats
        engine.shutdown()
