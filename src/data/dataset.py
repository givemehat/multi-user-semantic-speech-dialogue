"""Synthetic multi-turn speech dialogue generator & Spoken-NarrativeQA loader.

Reproduces the Section VI-A-1 experimental protocol:
- Each round has T_I = 10 time slots belonging to a single article/topic.
- At t = 1, the passage is 100% relevant to the question.
- As t advances to T_I, unrelated passages increase linearly from 0% to 90%,
  requiring historical context retrieval from distributed memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import json
import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import SystemConfig


@dataclass
class DialogueTurn:
    user_id: int
    time_slot: int
    topic_id: int
    is_unrelated_passage: bool
    passage_spec: torch.Tensor  # (L_p, F)
    question_spec: torch.Tensor  # (L_q, F)
    target_answer_units: torch.Tensor  # (L_a,)
    target_waveform: torch.Tensor  # (L_wav,)


class SyntheticMultiTurnDialogueDataset(Dataset):
    """Generates reproducible multi-user multi-turn dialogue rounds with spectral proxies."""

    def __init__(
        self,
        cfg: SystemConfig,
        num_rounds: int = 8,
        input_dim: int = 80,
        waveform_samples_per_token: int = 16,
        seed: int = 42,
    ):
        self.cfg = cfg
        self.num_rounds = num_rounds
        self.input_dim = input_dim
        self.samples_per_token = waveform_samples_per_token
        self.rng = np.random.default_rng(seed)

        self.num_topics = 16
        # Each topic has a distinct spectral prototype so retrieval & QA learn real structure
        self.topic_prototypes = torch.tensor(
            self.rng.normal(0.0, 1.0, size=(self.num_topics, input_dim)),
            dtype=torch.float32,
        )
        self.topic_answer_units = [
            torch.tensor(
                self.rng.integers(
                    0,
                    cfg.semantic.codebook_size,
                    size=cfg.semantic.answer_unit_range[0],
                ),
                dtype=torch.long,
            )
            for _ in range(self.num_topics)
        ]

        self.rounds: List[List[List[DialogueTurn]]] = self._generate_all_rounds()

    def _make_spectrum(self, topic_id: int, seq_len: int, noise_std: float = 0.25) -> torch.Tensor:
        proto = self.topic_prototypes[topic_id].unsqueeze(0)  # (1, F)
        t = torch.linspace(0.0, 2.0 * np.pi, steps=seq_len).unsqueeze(-1)
        modulation = 0.2 * torch.sin(t * (1 + (topic_id % 4)))
        return proto + modulation + noise_std * torch.randn(seq_len, self.input_dim)

    def _generate_all_rounds(self) -> List[List[List[DialogueTurn]]]:
        t_slots = self.cfg.training.time_slots_per_round
        u_count = self.cfg.channel.num_users
        p_min, p_max = self.cfg.semantic.passage_unit_range
        q_min, q_max = self.cfg.semantic.question_unit_range
        a_len = self.cfg.semantic.answer_unit_range[0]
        p_start = self.cfg.training.unrelated_prob_start
        p_end = self.cfg.training.unrelated_prob_end

        all_rounds: List[List[List[DialogueTurn]]] = []
        for _ in range(self.num_rounds):
            # Each user follows a primary topic for this dialogue round
            user_topics = self.rng.integers(0, self.num_topics, size=u_count)
            round_slots: List[List[DialogueTurn]] = []
            for t in range(t_slots):
                unrelated_prob = p_start + (t / max(1, t_slots - 1)) * (p_end - p_start)
                slot_turns: List[DialogueTurn] = []
                for u in range(u_count):
                    topic_id = int(user_topics[u])
                    is_unrelated = bool(self.rng.random() < unrelated_prob)
                    if is_unrelated:
                        p_topic = int((topic_id + self.rng.integers(1, self.num_topics)) % self.num_topics)
                    else:
                        p_topic = topic_id
                    lp = int(self.rng.integers(p_min, p_max + 1))
                    lq = int(self.rng.integers(q_min, q_max + 1))
                    passage_spec = self._make_spectrum(p_topic, lp)
                    question_spec = self._make_spectrum(topic_id, lq, noise_std=0.2)
                    ans_units = self.topic_answer_units[topic_id][:a_len].clone()
                    # Differentiable proxy waveform tied smoothly to topic & answer units
                    wav_len = a_len * self.samples_per_token
                    phase = torch.linspace(0.0, float(topic_id + 2) * np.pi, steps=wav_len)
                    target_wav = 0.5 * torch.sin(phase)
                    slot_turns.append(
                        DialogueTurn(
                            user_id=u,
                            time_slot=t,
                            topic_id=topic_id,
                            is_unrelated_passage=is_unrelated,
                            passage_spec=passage_spec,
                            question_spec=question_spec,
                            target_answer_units=ans_units,
                            target_waveform=target_wav,
                        )
                    )
                round_slots.append(slot_turns)
            all_rounds.append(round_slots)
        return all_rounds

    def __len__(self) -> int:
        return len(self.rounds)

    def __getitem__(self, idx: int) -> List[List[DialogueTurn]]:
        return self.rounds[idx]


class SpokenNarrativeQADataset(Dataset):
    """Loader for local Spoken-NarrativeQA manifest JSONL files.

    Expected JSONL record format:
        {
          "passage_wav": "/path/to/passage.wav",
          "question_wav": "/path/to/question.wav",
          "answer_wav": "/path/to/answer.wav",
          "answer_text": "reference answer transcript",
          "article_id": "doc_001"
        }
    """

    def __init__(self, manifest_path: str | Path, sample_rate: int = 16000):
        self.manifest_path = Path(manifest_path)
        self.sample_rate = sample_rate
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Spoken-NarrativeQA manifest not found: {self.manifest_path}. "
                "Use SyntheticMultiTurnDialogueDataset for local simulation runs."
            )
        self.records = [
            json.loads(line)
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        try:
            import torchaudio  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "torchaudio is required to load real waveforms. "
                "Install with: pip install -r requirements-pretrained.txt"
            ) from exc

        rec = self.records[idx]
        item = dict(rec)
        for key in ("passage_wav", "question_wav", "answer_wav"):
            if key in rec and rec[key]:
                wav, sr = torchaudio.load(rec[key])
                if sr != self.sample_rate:
                    wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
                item[key.replace("_wav", "_tensor")] = wav.mean(dim=0)
        return item
