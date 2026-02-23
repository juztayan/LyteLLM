"""
Semantic Context Pager

Inspired by OS virtual memory systems — treats context tokens
like memory pages with intelligent eviction:

  Active Window  →  Full-precision tokens
  Semantic Summary  →  Compressed representation
  Recoverable Segments  →  Stored for rehydration

Instead of LRU eviction, uses semantic importance scoring
to keep high-value context and compress low-value segments.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from alve.config import ContextPagerConfig

logger = logging.getLogger(__name__)


@dataclass
class ContextPage:
    """A page of context tokens with metadata."""

    page_id: int
    start_token: int
    end_token: int  # exclusive
    tokens: list[int] = field(default_factory=list)
    importance_score: float = 1.0
    is_summary: bool = False  # True if this is a compressed summary page
    is_recoverable: bool = True
    compressed_repr: Any = None  # Compressed/embedded representation
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)


class SemanticContextPager:
    """
    Virtual memory-inspired context management system.

    Maintains a sliding active window with semantic importance-based
    paging to extend effective context length on memory-constrained devices.

    Context structure:
      [Active Window]  — recent tokens at full precision
      [Summary Pages]  — compressed older context
      [Recoverable]    — stored segments that can be rehydrated
    """

    def __init__(self, config: ContextPagerConfig) -> None:
        self.config = config
        self._page_counter: int = 0
        self._active_pages: list[ContextPage] = []
        self._summary_pages: list[ContextPage] = []
        self._recoverable_pages: list[ContextPage] = []
        self._active_window_size: int = config.active_window_tokens

        logger.info(
            "ContextPager initialized — window=%d tokens, summary=%s, importance=%s",
            config.active_window_tokens,
            config.summary_compression,
            config.importance_scoring,
        )

    def add_tokens(self, tokens: list[int], page_size: int = 256) -> None:
        """
        Add new tokens to the context.

        Tokens are added to the active window. When the window overflows,
        older pages are evaluated for demotion to summary or recoverable.
        """
        if not self.config.enabled:
            return

        # Chunk tokens into pages
        for i in range(0, len(tokens), page_size):
            chunk = tokens[i : i + page_size]
            page = ContextPage(
                page_id=self._page_counter,
                start_token=i,
                end_token=i + len(chunk),
                tokens=chunk,
            )
            self._page_counter += 1
            self._active_pages.append(page)

        # Enforce window size
        self._enforce_window()

    def _enforce_window(self) -> None:
        """Demote oldest active pages when window exceeds limit."""
        total_active_tokens = sum(
            len(p.tokens) for p in self._active_pages
        )

        while total_active_tokens > self._active_window_size and self._active_pages:
            oldest = self._active_pages.pop(0)

            if self.config.importance_scoring:
                score = self._compute_importance(oldest)
                oldest.importance_score = score
            else:
                score = oldest.importance_score

            if score > 0.5 and self.config.summary_compression:
                # High importance → compress to summary
                summary = self._compress_to_summary(oldest)
                self._summary_pages.append(summary)
            elif self.config.recoverable_segments:
                # Low importance → store as recoverable
                oldest.is_recoverable = True
                self._recoverable_pages.append(oldest)

            total_active_tokens -= len(oldest.tokens)

    def get_active_context(self) -> list[int]:
        """Return tokens in the active window."""
        tokens: list[int] = []
        for page in self._active_pages:
            tokens.extend(page.tokens)
        return tokens

    def get_full_context_length(self) -> int:
        """Return the total number of tokens across all pages."""
        active = sum(len(p.tokens) for p in self._active_pages)
        summary = len(self._summary_pages)  # Each summary is 1 "compressed page"
        recoverable = sum(len(p.tokens) for p in self._recoverable_pages)
        return active + summary + recoverable

    def rehydrate(self, page_id: int) -> ContextPage | None:
        """
        Recover a page from recoverable storage back to active window.

        Returns the page if found and rehydrated, None otherwise.
        """
        for i, page in enumerate(self._recoverable_pages):
            if page.page_id == page_id:
                page = self._recoverable_pages.pop(i)
                page.last_access = time.time()
                self._active_pages.append(page)
                self._enforce_window()
                logger.debug("Page %d rehydrated to active window", page_id)
                return page
        return None

    def get_stats(self) -> dict[str, Any]:
        """Return paging statistics."""
        return {
            "active_pages": len(self._active_pages),
            "active_tokens": sum(len(p.tokens) for p in self._active_pages),
            "summary_pages": len(self._summary_pages),
            "recoverable_pages": len(self._recoverable_pages),
            "total_context_length": self.get_full_context_length(),
            "window_size": self._active_window_size,
        }

    def clear(self) -> None:
        """Clear all pages."""
        self._active_pages.clear()
        self._summary_pages.clear()
        self._recoverable_pages.clear()

    # --- Internal ------------------------------------------------------------

    def _compute_importance(self, page: ContextPage) -> float:
        """
        Score the semantic importance of a context page.

        TODO: Implement embedding-based importance scoring.
        Currently returns a placeholder based on recency.
        """
        age = time.time() - page.created_at
        # Simple decay — recent pages are more important
        return max(0.0, 1.0 - (age / 3600.0))

    def _compress_to_summary(self, page: ContextPage) -> ContextPage:
        """
        Compress a page into a summary representation.

        TODO: Implement actual semantic compression.
        """
        summary = ContextPage(
            page_id=page.page_id,
            start_token=page.start_token,
            end_token=page.end_token,
            tokens=[],  # Tokens replaced by compressed repr
            is_summary=True,
            is_recoverable=False,
            compressed_repr=page.tokens[:10],  # Placeholder
            importance_score=page.importance_score,
        )
        return summary
