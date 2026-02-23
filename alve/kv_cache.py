"""
Hierarchical KV Cache Manager

Core differentiator of ALVe — tiered KV cache virtualization:
  - Hot Tier:  GPU / NPU SRAM — recent tokens, full precision
  - Warm Tier: System RAM — quantized KV, ring-buffer managed
  - Cold Tier: Disk / compressed — old tokens, recoverable

Goal: 4x–8x effective memory reduction for long contexts.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from alve.config import KVCacheConfig

logger = logging.getLogger(__name__)


@dataclass
class KVBlock:
    """A block of KV cache entries for a contiguous token range."""

    block_id: int
    start_token: int
    end_token: int  # exclusive
    keys: Any = None  # Tensor placeholder
    values: Any = None  # Tensor placeholder
    precision: str = "fp16"
    compressed: bool = False
    importance_score: float = 1.0
    last_access: float = field(default_factory=time.time)
    size_bytes: int = 0


class KVCacheTier:
    """A single tier in the KV cache hierarchy."""

    def __init__(self, name: str, max_size_mb: int, precision: str) -> None:
        self.name = name
        self.max_size_mb = max_size_mb
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.precision = precision
        self._blocks: OrderedDict[int, KVBlock] = OrderedDict()
        self._current_size: int = 0

    def get(self, block_id: int) -> KVBlock | None:
        """Retrieve a block by ID, updating access time."""
        block = self._blocks.get(block_id)
        if block is not None:
            block.last_access = time.time()
            self._blocks.move_to_end(block_id)
        return block

    def put(self, block: KVBlock) -> list[KVBlock]:
        """
        Insert a block into this tier.

        Returns a list of evicted blocks (if any) that should be
        demoted to the next tier.
        """
        evicted: list[KVBlock] = []

        # Evict until there's room
        while (self._current_size + block.size_bytes > self.max_size_bytes
               and self._blocks):
            _, old_block = self._blocks.popitem(last=False)
            self._current_size -= old_block.size_bytes
            evicted.append(old_block)

        self._blocks[block.block_id] = block
        self._current_size += block.size_bytes
        return evicted

    def remove(self, block_id: int) -> KVBlock | None:
        """Remove and return a block."""
        block = self._blocks.pop(block_id, None)
        if block:
            self._current_size -= block.size_bytes
        return block

    @property
    def usage_bytes(self) -> int:
        return self._current_size

    @property
    def usage_ratio(self) -> float:
        if self.max_size_bytes == 0:
            return 0.0
        return self._current_size / self.max_size_bytes

    @property
    def block_count(self) -> int:
        return len(self._blocks)

    def clear(self) -> None:
        self._blocks.clear()
        self._current_size = 0


class HierarchicalKVCacheManager:
    """
    Three-tier KV cache with automatic demotion and promotion.

    Blocks flow:  Hot → Warm → Cold  on eviction.
    Blocks promote: Cold → Warm → Hot  on access (rehydration).
    """

    def __init__(self, config: KVCacheConfig) -> None:
        self.config = config
        self._block_counter = 0
        self._chunk_size = config.chunk_size_tokens

        self.hot = KVCacheTier(
            name="hot",
            max_size_mb=config.hot_tier.max_size_mb,
            precision=config.hot_tier.precision,
        )
        self.warm = KVCacheTier(
            name="warm",
            max_size_mb=config.warm_tier.max_size_mb,
            precision=config.warm_tier.precision,
        )
        self.cold = KVCacheTier(
            name="cold",
            max_size_mb=config.cold_tier.max_size_mb,
            precision=config.cold_tier.precision,
        ) if config.cold_tier.enabled else None

        logger.info(
            "KV Cache initialized — hot: %dMB, warm: %dMB, cold: %s",
            config.hot_tier.max_size_mb,
            config.warm_tier.max_size_mb,
            f"{config.cold_tier.max_size_mb}MB" if self.cold else "disabled",
        )

    def store(self, keys: Any, values: Any, start_token: int, end_token: int) -> KVBlock:
        """
        Store a new KV block in the hot tier.

        Evicted blocks cascade to warm, then cold.
        """
        block = KVBlock(
            block_id=self._block_counter,
            start_token=start_token,
            end_token=end_token,
            keys=keys,
            values=values,
            precision=self.hot.precision,
        )
        self._block_counter += 1

        # Insert into hot tier
        evicted = self.hot.put(block)

        # Cascade evictions: hot → warm → cold
        for evicted_block in evicted:
            evicted_block = self._quantize_block(evicted_block, self.warm.precision)
            warm_evicted = self.warm.put(evicted_block)

            if self.cold:
                for cold_block in warm_evicted:
                    cold_block = self._compress_block(cold_block)
                    self.cold.put(cold_block)

        logger.debug(
            "Stored block %d (tokens %d–%d) in hot tier",
            block.block_id, start_token, end_token,
        )
        return block

    def lookup(self, token_position: int) -> KVBlock | None:
        """
        Find the KV block containing a given token position.

        Searches hot → warm → cold; promotes on access.
        """
        for tier in self._tier_chain():
            for block_id, block in tier._blocks.items():
                if block.start_token <= token_position < block.end_token:
                    if tier is not self.hot:
                        self._promote(block, from_tier=tier)
                    return block
        return None

    def get_stats(self) -> dict[str, Any]:
        """Return cache utilization statistics."""
        stats = {
            "hot_usage_mb": self.hot.usage_bytes / (1024 * 1024),
            "hot_blocks": self.hot.block_count,
            "hot_ratio": self.hot.usage_ratio,
            "warm_usage_mb": self.warm.usage_bytes / (1024 * 1024),
            "warm_blocks": self.warm.block_count,
            "warm_ratio": self.warm.usage_ratio,
        }
        if self.cold:
            stats.update({
                "cold_usage_mb": self.cold.usage_bytes / (1024 * 1024),
                "cold_blocks": self.cold.block_count,
                "cold_ratio": self.cold.usage_ratio,
            })
        return stats

    def clear(self) -> None:
        """Clear all tiers."""
        self.hot.clear()
        self.warm.clear()
        if self.cold:
            self.cold.clear()

    # --- Internal ------------------------------------------------------------

    def _tier_chain(self) -> list[KVCacheTier]:
        """Return tiers in search priority order."""
        tiers = [self.hot, self.warm]
        if self.cold:
            tiers.append(self.cold)
        return tiers

    def _promote(self, block: KVBlock, from_tier: KVCacheTier) -> None:
        """Promote a block from a lower tier back to hot."""
        from_tier.remove(block.block_id)
        if block.compressed:
            block = self._decompress_block(block)
        block.precision = self.hot.precision
        evicted = self.hot.put(block)
        for evicted_block in evicted:
            self.warm.put(self._quantize_block(evicted_block, self.warm.precision))

    def _quantize_block(self, block: KVBlock, target_precision: str) -> KVBlock:
        """
        Quantize a block to a lower precision.

        TODO: Implement actual quantization.
        """
        block.precision = target_precision
        return block

    def _compress_block(self, block: KVBlock) -> KVBlock:
        """
        Compress a block for cold storage.

        TODO: Implement zstd/lz4 compression.
        """
        block.compressed = True
        return block

    def _decompress_block(self, block: KVBlock) -> KVBlock:
        """
        Decompress a block from cold storage.

        TODO: Implement decompression.
        """
        block.compressed = False
        return block
