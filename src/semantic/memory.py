"""Distributed per-user memory module and shared expanding embedding matrix E.

Implements Section III-A-3 (Eq. 5) and Section III-E of Liu & Ratnarajah (2025).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional
import torch
import torch.nn as nn


@dataclass
class MemoryEntry:
    time_slot: int
    passage_units: torch.Tensor  # 1D LongTensor
    question_units: torch.Tensor  # 1D LongTensor
    answer_units: Optional[torch.Tensor] = None  # 1D LongTensor
    topic_id: int = -1  # metadata for synthetic/evaluation tracking

    def contexts(self) -> List[tuple[str, torch.Tensor]]:
        items: List[tuple[str, torch.Tensor]] = [
            ("passage", self.passage_units),
            ("question", self.question_units),
        ]
        if self.answer_units is not None and self.answer_units.numel() > 0:
            items.append(("answer", self.answer_units))
        return items


class DistributedMemoryModule:
    """FIFO memory queues M_{u,t} of length M for all U users (Eq. 5)."""

    def __init__(self, num_users: int, capacity: int = 10):
        self.num_users = num_users
        self.capacity = capacity
        self._queues: List[Deque[MemoryEntry]] = [
            deque(maxlen=capacity) for _ in range(num_users)
        ]

    def reset(self) -> None:
        for q in self._queues:
            q.clear()

    def push(self, user_id: int, entry: MemoryEntry) -> None:
        """Append newest interaction; automatically evicts oldest when full."""
        self._queues[user_id].appendleft(entry)

    def get_queue(self, user_id: int) -> List[MemoryEntry]:
        """Return M_{u,t} = [z_{u,t-1}; z_{u,t-2}; ...; z_{u,t-M}]."""
        return list(self._queues[user_id])

    def update_last_answer(self, user_id: int, answer_units: torch.Tensor) -> None:
        if self._queues[user_id]:
            self._queues[user_id][0].answer_units = answer_units.detach().cpu()

    def __len__(self) -> int:
        return sum(len(q) for q in self._queues)


class SharedExpandingEmbedding(nn.Module):
    """Shared BS embedding matrix E that dynamically expands for unseen units (Section III-E)."""

    def __init__(self, initial_vocab_size: int, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(initial_vocab_size, embed_dim)
        self._unit_to_idx: Dict[int, int] = {i: i for i in range(initial_vocab_size)}

    @property
    def vocab_size(self) -> int:
        return self.embedding.num_embeddings

    def _expand(self, new_size: int) -> None:
        old = self.embedding
        device = old.weight.device
        dtype = old.weight.dtype
        new_emb = nn.Embedding(new_size, self.embed_dim, device=device, dtype=dtype)
        with torch.no_grad():
            new_emb.weight[: old.num_embeddings].copy_(old.weight)
        self.embedding = new_emb

    def ensure_units(self, unit_ids: torch.Tensor) -> torch.Tensor:
        """Map arbitrary discrete unit IDs into E, expanding E if new units appear."""
        flat = unit_ids.detach().view(-1).tolist()
        mapped: List[int] = []
        new_units = [int(u) for u in set(flat) if int(u) not in self._unit_to_idx]
        if new_units:
            start = self.vocab_size
            self._expand(start + len(new_units))
            for offset, u in enumerate(sorted(new_units)):
                self._unit_to_idx[u] = start + offset
        for u in flat:
            mapped.append(self._unit_to_idx[int(u)])
        return torch.tensor(mapped, dtype=torch.long, device=unit_ids.device).view_as(
            unit_ids
        )

    def forward(self, unit_ids: torch.Tensor) -> torch.Tensor:
        indices = self.ensure_units(unit_ids)
        return self.embedding(indices)
