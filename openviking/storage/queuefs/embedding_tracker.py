# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Track semantic queue fan-out until all embedding work is finished."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Optional

from openviking_cli.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class _TrackerEntry:
    remaining: int
    on_complete: Optional[Callable[[], Awaitable[None]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class EmbeddingTaskTracker:
    """In-memory tracker for semantic tasks that fan out into embeddings."""

    _instance: Optional["EmbeddingTaskTracker"] = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._entries: Dict[str, _TrackerEntry] = {}
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "EmbeddingTaskTracker":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    async def register(
        self,
        semantic_msg_id: Optional[str],
        total_count: int = 1,
        on_complete: Optional[Callable[[], Awaitable[None]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not semantic_msg_id:
            return
        remaining = max(1, int(total_count or 1))
        with self._lock:
            self._entries[semantic_msg_id] = _TrackerEntry(
                remaining=remaining,
                on_complete=on_complete,
                metadata=dict(metadata or {}),
            )

    async def increment(self, semantic_msg_id: Optional[str], count: int = 1) -> None:
        if not semantic_msg_id:
            return
        delta = max(0, int(count or 0))
        if delta == 0:
            return
        with self._lock:
            entry = self._entries.get(semantic_msg_id)
            if entry is None:
                entry = _TrackerEntry(remaining=0)
                self._entries[semantic_msg_id] = entry
            entry.remaining += delta

    async def decrement(self, semantic_msg_id: Optional[str], count: int = 1) -> None:
        if not semantic_msg_id:
            return
        delta = max(1, int(count or 1))
        callback: Optional[Callable[[], Awaitable[None]]] = None
        with self._lock:
            entry = self._entries.get(semantic_msg_id)
            if entry is None:
                return
            entry.remaining -= delta
            if entry.remaining > 0:
                return
            callback = entry.on_complete
            self._entries.pop(semantic_msg_id, None)

        if callback is None:
            return
        try:
            await callback()
        except Exception:
            logger.exception("Embedding completion callback failed for %s", semantic_msg_id)
