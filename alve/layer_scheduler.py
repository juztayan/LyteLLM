"""
Multi-Request Layer Scheduler

Instead of per-request full forward passes, ALVe batches requests
at the layer level for better hardware utilization:

  Layer 1 for [User A, User B, User C]
  Layer 2 for [User A, User B, User C]
  ...

Benefits:
  - Better matrix utilization and SIMD efficiency
  - Higher throughput on edge GPUs
  - Configurable single-user latency priority
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any
from collections import deque

from alve.config import SchedulerConfig

logger = logging.getLogger(__name__)


@dataclass
class InferenceRequest:
    """A single inference request to be scheduled."""

    request_id: str
    input_tokens: list[int] = field(default_factory=list)
    current_layer: int = 0
    total_layers: int = 0
    priority: int = 0  # Higher = more urgent
    created_at: float = field(default_factory=time.time)
    completed: bool = False
    output_tokens: list[int] = field(default_factory=list)


@dataclass
class LayerBatch:
    """A batch of requests to process at a single layer."""

    layer_index: int
    requests: list[InferenceRequest] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def batch_size(self) -> int:
        return len(self.requests)


class MultiRequestLayerScheduler:
    """
    Layer-level batching scheduler for multi-request inference.

    Groups requests at each layer to maximize hardware utilization.
    Falls back to sequential processing when only one request is active.
    """

    def __init__(self, config: SchedulerConfig) -> None:
        self.config = config
        self._pending: deque[InferenceRequest] = deque()
        self._active: list[InferenceRequest] = []
        self._completed: list[InferenceRequest] = []
        self._total_batches: int = 0
        self._total_requests: int = 0

    def submit(self, request: InferenceRequest) -> None:
        """Submit a new inference request."""
        self._pending.append(request)
        self._total_requests += 1
        logger.debug("Request %s submitted (%d pending)", request.request_id, len(self._pending))

    def form_batch(self, layer_index: int) -> LayerBatch | None:
        """
        Form a batch of requests ready for the given layer.

        Respects max_batch_size and single_user_priority.
        """
        if not self.config.enabled or not self.config.layer_batching:
            # Single-request mode
            if self._active:
                return LayerBatch(
                    layer_index=layer_index,
                    requests=[self._active[0]],
                )
            return None

        # Promote pending to active
        while self._pending and len(self._active) < self.config.max_batch_size:
            req = self._pending.popleft()
            self._active.append(req)

        if not self._active:
            return None

        # Single-user priority: if only one active, skip batching overhead
        if self.config.single_user_priority and len(self._active) == 1:
            return LayerBatch(
                layer_index=layer_index,
                requests=[self._active[0]],
            )

        # Form batch: select requests at or behind this layer
        batch_requests = [
            req for req in self._active
            if req.current_layer <= layer_index and not req.completed
        ]

        if not batch_requests:
            return None

        self._total_batches += 1
        return LayerBatch(
            layer_index=layer_index,
            requests=batch_requests[:self.config.max_batch_size],
        )

    def advance_layer(self, request_id: str) -> None:
        """Mark a request as having completed its current layer."""
        for req in self._active:
            if req.request_id == request_id:
                req.current_layer += 1
                if req.current_layer >= req.total_layers:
                    req.completed = True
                    self._active.remove(req)
                    self._completed.append(req)
                    logger.debug("Request %s completed", request_id)
                return

    def get_active_count(self) -> int:
        return len(self._active)

    def get_pending_count(self) -> int:
        return len(self._pending)

    def get_stats(self) -> dict[str, Any]:
        """Return scheduler statistics."""
        return {
            "active_requests": len(self._active),
            "pending_requests": len(self._pending),
            "completed_requests": len(self._completed),
            "total_batches_formed": self._total_batches,
            "total_requests": self._total_requests,
            "avg_batch_size": (
                self._total_requests / self._total_batches
                if self._total_batches > 0 else 0
            ),
        }

    def clear(self) -> None:
        """Clear all requests."""
        self._pending.clear()
        self._active.clear()
        self._completed.clear()
