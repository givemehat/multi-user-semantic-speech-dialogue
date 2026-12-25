"""End-to-end Multi-User Semantic Communication System and Four-Step Trainer.

Implements Algorithm 1 and Algorithm 2 of Liu & Ratnarajah (IEEE TNSE 2025):
- Step 1: Train semantic codec (HuBERT+TF quantizer, KD-SCR retriever, Unit-QA, Vocoder)
- Step 2: Train uplink JSC codec (Eq. 26)
- Step 3: Train downlink JSC codec (Eq. 27)
- Step 4: End-to-end fine-tuning (Eq. 28) + REDQ dynamic resource allocation (Algorithm 2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import SystemConfig
from src.channel.mimo import MassiveMIMOChannel
from src.data.dataset import SyntheticMultiTurnDialogueDataset
from src.jsc.codecs import build_jsc_pair
from src.rl.agents import build_rl_agent
from src.rl.env import SemanticDialogueEnv
from src.semantic.encoder import HuBERTSemanticEncoder
from src.semantic.memory import DistributedMemoryModule, MemoryEntry, SharedExpandingEmbedding
from src.semantic.qa_model import UnitQAGenerator
from src.semantic.retrieval import (
    DistillationRetrievalLoss,
    RawDotProductRetriever,
    SpeechContextRetriever,
)
from src.semantic.vocoder import UnitVocoder
from src.utils.device import resolve_device, set_seed
from src.utils.metrics import rouge_l_score


class MultiUserSemanticSystem(nn.Module):
    """Full end-to-end multi-user interactive speech dialogue semantic transceiver."""

    def __init__(self, cfg: SystemConfig, input_dim: int = 80, precoding: str = "rzf"):
        super().__init__()
        self.cfg = cfg
        self.precoding = precoding

        # User-side semantic encoder (HuBERT-base + hybrid Token Fusion)
        self.semantic_encoder = HuBERTSemanticEncoder(
            cfg.semantic, cfg.token_fusion, input_dim=input_dim
        )
        # Distributed per-user memory queue M_{u,t}
        self.memory = DistributedMemoryModule(
            num_users=cfg.channel.num_users,
            capacity=cfg.retrieval.memory_capacity,
        )
        # Speech Context Retrieval (KD-SCR) or raw dot-product ablation
        self.retriever = (
            SpeechContextRetriever(cfg.semantic.codebook_size, cfg.retrieval)
            if cfg.retrieval.enabled
            else None
        )
        self.raw_retriever = RawDotProductRetriever(cfg.retrieval)

        # BS shared expanding embedding matrix E (Section III-E)
        self.shared_embedding = SharedExpandingEmbedding(
            initial_vocab_size=cfg.semantic.codebook_size,
            embed_dim=cfg.jsc.ul_embed_dim,
        )
        # UL and DL JSC codecs (LSTM / Transformer / MLP)
        jsc = build_jsc_pair(cfg.jsc)
        self.ul_jsc_enc = jsc.ul_encoder
        self.ul_jsc_dec = jsc.ul_decoder
        self.dl_jsc_enc = jsc.dl_encoder
        self.dl_jsc_dec = jsc.dl_decoder

        # BS speech QA generator (Unit-LongT5-TQA proxy)
        self.qa_model = UnitQAGenerator(
            embed_dim=cfg.jsc.ul_embed_dim,
            dl_feature_dim=cfg.jsc.dl_embed_dim,
            num_layers=2,
            num_heads=4 if cfg.jsc.dl_embed_dim % 4 == 0 else 1,
            dropout=cfg.semantic.dropout,
            vocab_size=cfg.semantic.codebook_size,
        )
        # User-side vocoder (HiFi-GAN proxy)
        self.vocoder = UnitVocoder(
            feature_dim=cfg.jsc.dl_embed_dim,
            waveform_samples_per_token=16,
            hidden_dim=32,
        )
        # Wireless mMIMO channel
        self.channel = MassiveMIMOChannel(cfg.channel)

    def forward_single_turn_batch(
        self,
        passage_specs: torch.Tensor,  # (U, L_p, F)
        question_specs: torch.Tensor,  # (U, L_q, F)
        answer_len: int,
        snr_db: Optional[float] = None,
        ul_bandwidths_hz: Optional[torch.Tensor] = None,
        dl_bandwidths_hz: Optional[torch.Tensor] = None,
        dl_powers_w: Optional[torch.Tensor] = None,
        use_memory: bool = True,
    ) -> Dict[str, torch.Tensor | float]:
        """Run one multi-user time slot through the entire UL -> BS -> DL pipeline."""
        num_users = passage_specs.shape[0]
        device = passage_specs.device

        zp_ids, zq_ids = self.semantic_encoder(passage_specs, question_specs)

        # Assemble z'_{u,t} = [z_{s,u,t}; z_{p,u,t}; z_{q,u,t}] padded across users
        combined_list: List[torch.Tensor] = []
        for u in range(num_users):
            zp_u = zp_ids[u]
            zq_u = zq_ids[u]
            if use_memory:
                queue_u = self.memory.get_queue(u)
                ret_mod = self.retriever if self.retriever is not None else self.raw_retriever
                retrieved = ret_mod.retrieve(
                    memory_entries=queue_u,
                    query_units=zq_u,
                    current_passage_len=int(zp_u.numel()),
                    max_input_length=self.cfg.retrieval.max_input_length,
                )
                zs_u = retrieved.features.to(device)
            else:
                zs_u = torch.empty(0, dtype=torch.long, device=device)

            z_prime = torch.cat([zs_u, zp_u, zq_u], dim=0)
            combined_list.append(z_prime)

        max_len = max(int(z.numel()) for z in combined_list)
        padded_units = torch.zeros((num_users, max_len), dtype=torch.long, device=device)
        for u, z in enumerate(combined_list):
            padded_units[u, : z.numel()] = z

        # Shared embedding E + UL JSC encoder
        ul_emb = self.shared_embedding(padded_units)  # (U, L_max_u, D_ul)
        tx_ul = self.ul_jsc_enc(ul_emb)  # (U, N_ul)

        # UL mMIMO channel + L-MMSE reception
        h_ul_true, h_ul_hat = self.channel.sample_channel(num_users=num_users)
        rx_ul, ul_stats = self.channel.transmit_uplink(
            tx_ul, h_ul_true, h_ul_hat, bandwidths_hz=ul_bandwidths_hz, snr_db=snr_db
        )

        # UL JSC decoder -> BS QA generation
        ul_emb_hat = self.ul_jsc_dec(rx_ul, seq_len=max_len)
        ans_feats, ans_logits = self.qa_model(ul_emb_hat, answer_len=answer_len)

        # DL JSC encoder -> DL mMIMO channel + RZF (or SVD) precoding
        tx_dl = self.dl_jsc_enc(ans_feats)
        h_dl_true, h_dl_hat = self.channel.sample_channel(num_users=num_users)
        rx_dl, dl_stats = self.channel.transmit_downlink(
            tx_dl,
            h_dl_true,
            h_dl_hat,
            bandwidths_hz=dl_bandwidths_hz,
            powers_w=dl_powers_w,
            snr_db=snr_db,
            precoding=self.precoding,
        )

        # DL JSC decoder -> HiFi-GAN vocoder proxy
        ans_feats_hat = self.dl_jsc_dec(rx_dl, seq_len=answer_len)
        pred_wav = self.vocoder(ans_feats_hat)

        # Update distributed memory queues with current turn
        pred_units = ans_logits.argmax(dim=-1)
        if use_memory:
            for u in range(num_users):
                self.memory.push(
                    u,
                    MemoryEntry(
                        time_slot=len(self.memory.get_queue(u)),
                        passage_units=zp_ids[u].detach().cpu(),
                        question_units=zq_ids[u].detach().cpu(),
                        answer_units=pred_units[u].detach().cpu(),
                    ),
                )

        return {
            "ul_emb": ul_emb,
            "ul_emb_hat": ul_emb_hat,
            "ans_feats": ans_feats,
            "ans_feats_hat": ans_feats_hat,
            "ans_logits": ans_logits,
            "pred_units": pred_units,
            "pred_wav": pred_wav,
            "ul_symbols": float(tx_ul.shape[-1]),
            "dl_symbols": float(tx_dl.shape[-1]),
            "ul_delay_ms": float(ul_stats.delays_ms.mean().item()),
            "dl_delay_ms": float(dl_stats.delays_ms.mean().item()),
        }


@dataclass
class TrainingHistory:
    step1_retrieval_loss: List[float] = field(default_factory=list)
    step1_qa_loss: List[float] = field(default_factory=list)
    step1_vocoder_loss: List[float] = field(default_factory=list)
    step2_ul_jsc_loss: List[float] = field(default_factory=list)
    step3_dl_jsc_loss: List[float] = field(default_factory=list)
    step4_e2e_loss: List[float] = field(default_factory=list)
    rl_episode_rewards: List[float] = field(default_factory=list)
    eval_rouge_l: float = 0.0
    eval_avg_delay_ms: float = 0.0


class FourStepTrainer:
    """Executes Algorithm 1 (4 sequential training steps) and Algorithm 2 (REDQ)."""

    def __init__(self, cfg: SystemConfig, precoding: str = "rzf"):
        self.cfg = cfg
        set_seed(cfg.training.seed)
        self.device = resolve_device(cfg.training.device)
        # Keep training numerically stable on CPU/MPS; MPS complex autograd can fallback.
        if self.device.type == "mps":
            self.train_device = torch.device("cpu")
        else:
            self.train_device = self.device
        self.system = MultiUserSemanticSystem(cfg, precoding=precoding).to(self.train_device)
        self.kd_loss = DistillationRetrievalLoss(
            xi_1=cfg.retrieval.xi_1, xi_2=cfg.retrieval.xi_2
        )

    def _collect_turn_batch(self, round_data, slot_idx: int):
        turns = round_data[slot_idx]
        p_len = min(t.passage_spec.shape[0] for t in turns)
        q_len = min(t.question_spec.shape[0] for t in turns)
        p_specs = torch.stack([t.passage_spec[:p_len] for t in turns], dim=0).to(self.train_device)
        q_specs = torch.stack([t.question_spec[:q_len] for t in turns], dim=0).to(self.train_device)
        ans_units = torch.stack([t.target_answer_units for t in turns], dim=0).to(self.train_device)
        wavs = torch.stack([t.target_waveform for t in turns], dim=0).to(self.train_device)
        return p_specs, q_specs, ans_units, wavs

    def train_step1_semantic_codec(
        self, dataset: SyntheticMultiTurnDialogueDataset, history: TrainingHistory
    ) -> None:
        """Step 1: Quantizer K-means refinement + KD-SCR + QA + HiFi-GAN vocoder (Eqs. 23-25)."""
        params = (
            list(self.system.semantic_encoder.parameters())
            + list(self.system.shared_embedding.parameters())
            + list(self.system.qa_model.parameters())
            + list(self.system.vocoder.parameters())
        )
        if self.system.retriever is not None:
            params += list(self.system.retriever.parameters())
        opt = torch.optim.AdamW(params, lr=self.cfg.semantic.learning_rate)

        self.system.train()
        for epoch in range(self.cfg.semantic.epochs):
            r_losses, q_losses, v_losses = [], [], []
            for r_idx in range(len(dataset)):
                round_data = dataset[r_idx]
                p_specs, q_specs, ans_units, wavs = self._collect_turn_batch(round_data, slot_idx=0)
                _, cont_feats, _ = self.system.semantic_encoder.encode_features(
                    p_specs, apply_fusion=self.cfg.token_fusion.enabled
                )
                if epoch == 0 and r_idx == 0:
                    self.system.semantic_encoder.codebook.update_kmeans(cont_feats)

                zp_ids, zq_ids = self.system.semantic_encoder(p_specs, q_specs)

                # KD-based speech context retrieval loss (Eqs. 23-24)
                ret_loss = torch.tensor(0.0, device=self.train_device)
                if self.system.retriever is not None and zq_ids.shape[0] > 1:
                    q_s = self.system.retriever.encode_sequence(zq_ids)
                    c_s = self.system.retriever.encode_sequence(zp_ids)
                    # Lightweight detached teacher representation proxy (mirrors UASR+TDR distillation)
                    q_t = F.normalize(q_s.detach() + 0.05 * torch.randn_like(q_s), dim=-1)
                    c_t = F.normalize(c_s.detach() + 0.05 * torch.randn_like(c_s), dim=-1)
                    ret_loss = self.kd_loss(q_s, c_s, q_teacher=q_t, c_teacher_pos=c_t)

                # QA + Vocoder loss (Eq. 25)
                z_in = torch.cat([zp_ids, zq_ids], dim=1)
                emb = self.system.shared_embedding(z_in)
                ans_feats, ans_logits = self.system.qa_model(emb, answer_len=ans_units.shape[1])
                qa_loss = F.cross_entropy(
                    ans_logits.reshape(-1, ans_logits.shape[-1]), ans_units.reshape(-1)
                )
                pred_wav = self.system.vocoder(ans_feats)
                min_w = min(pred_wav.shape[-1], wavs.shape[-1])
                voc_loss = F.mse_loss(pred_wav[..., :min_w], wavs[..., :min_w])

                loss = ret_loss + qa_loss + voc_loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                r_losses.append(float(ret_loss.item()))
                q_losses.append(float(qa_loss.item()))
                v_losses.append(float(voc_loss.item()))

            history.step1_retrieval_loss.append(float(np.mean(r_losses)))
            history.step1_qa_loss.append(float(np.mean(q_losses)))
            history.step1_vocoder_loss.append(float(np.mean(v_losses)))

    def train_step2_ul_jsc(
        self, dataset: SyntheticMultiTurnDialogueDataset, history: TrainingHistory
    ) -> None:
        """Step 2: Train uplink JSC codec with embedding MSE loss (Eq. 26)."""
        opt = torch.optim.Adam(
            list(self.system.ul_jsc_enc.parameters()) + list(self.system.ul_jsc_dec.parameters()),
            lr=self.cfg.jsc.learning_rate,
        )
        self.system.train()
        for _ in range(self.cfg.jsc.epochs):
            losses = []
            for r_idx in range(len(dataset)):
                p_specs, q_specs, _, _ = self._collect_turn_batch(dataset[r_idx], slot_idx=0)
                with torch.no_grad():
                    zp_ids, zq_ids = self.system.semantic_encoder(p_specs, q_specs)
                    z_in = torch.cat([zp_ids, zq_ids], dim=1)
                    emb = self.system.shared_embedding(z_in)

                tx_ul = self.system.ul_jsc_enc(emb)
                h_t, h_e = self.system.channel.sample_channel(num_users=emb.shape[0])
                rx_ul, _ = self.system.channel.transmit_uplink(tx_ul, h_t, h_e)
                emb_hat = self.system.ul_jsc_dec(rx_ul, seq_len=emb.shape[1])
                loss = F.mse_loss(emb_hat, emb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
            history.step2_ul_jsc_loss.append(float(np.mean(losses)))

    def train_step3_dl_jsc(
        self, dataset: SyntheticMultiTurnDialogueDataset, history: TrainingHistory
    ) -> None:
        """Step 3: Train downlink JSC codec with feature MSE loss (Eq. 27)."""
        opt = torch.optim.Adam(
            list(self.system.dl_jsc_enc.parameters()) + list(self.system.dl_jsc_dec.parameters()),
            lr=self.cfg.jsc.learning_rate,
        )
        self.system.train()
        for _ in range(self.cfg.jsc.epochs):
            losses = []
            for r_idx in range(len(dataset)):
                p_specs, q_specs, ans_units, _ = self._collect_turn_batch(dataset[r_idx], slot_idx=0)
                with torch.no_grad():
                    zp_ids, zq_ids = self.system.semantic_encoder(p_specs, q_specs)
                    emb = self.system.shared_embedding(torch.cat([zp_ids, zq_ids], dim=1))
                    ans_feats, _ = self.system.qa_model(emb, answer_len=ans_units.shape[1])

                tx_dl = self.system.dl_jsc_enc(ans_feats)
                h_t, h_e = self.system.channel.sample_channel(num_users=ans_feats.shape[0])
                rx_dl, _ = self.system.channel.transmit_downlink(
                    tx_dl, h_t, h_e, precoding=self.system.precoding
                )
                ans_feats_hat = self.system.dl_jsc_dec(rx_dl, seq_len=ans_feats.shape[1])
                loss = F.mse_loss(ans_feats_hat, ans_feats)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
            history.step3_dl_jsc_loss.append(float(np.mean(losses)))

    def train_step4_end_to_end(
        self, dataset: SyntheticMultiTurnDialogueDataset, history: TrainingHistory
    ) -> None:
        """Step 4a: Joint end-to-end fine-tuning minimizing final answer MSE (Eq. 28)."""
        if not self.cfg.training.end_to_end_enabled:
            return
        opt = torch.optim.Adam(self.system.parameters(), lr=self.cfg.training.end_to_end_lr)
        self.system.train()
        for _ in range(self.cfg.training.end_to_end_epochs):
            losses = []
            for r_idx in range(len(dataset)):
                self.system.memory.reset()
                round_data = dataset[r_idx]
                for t in range(min(3, len(round_data))):
                    p_specs, q_specs, ans_units, wavs = self._collect_turn_batch(round_data, t)
                    out = self.system.forward_single_turn_batch(
                        p_specs, q_specs, answer_len=ans_units.shape[1], use_memory=True
                    )
                    pred_wav = out["pred_wav"]
                    assert isinstance(pred_wav, torch.Tensor)
                    min_w = min(pred_wav.shape[-1], wavs.shape[-1])
                    loss_wav = F.mse_loss(pred_wav[..., :min_w], wavs[..., :min_w])
                    ans_logits = out["ans_logits"]
                    assert isinstance(ans_logits, torch.Tensor)
                    loss_ce = F.cross_entropy(
                        ans_logits.reshape(-1, ans_logits.shape[-1]), ans_units.reshape(-1)
                    )
                    loss = loss_wav + 0.25 * loss_ce
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.item()))
            history.step4_e2e_loss.append(float(np.mean(losses)))

    def train_redq(
        self, history: TrainingHistory, algo: str = "redq"
    ) -> List[float]:
        """Step 4b: Train RL dynamic resource allocation agent (Algorithm 2)."""
        env = SemanticDialogueEnv(self.cfg, seed=self.cfg.training.seed)
        agent = build_rl_agent(
            algo=algo,
            state_dim=env.state_dim,
            action_dim=env.action_dim,
            cfg=self.cfg.redq,
            device=self.train_device,
        )

        # Prefill replay buffer with random actions
        state = env.reset()
        for _ in range(self.cfg.redq.prefill_steps):
            action = np.random.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            next_state, reward, done, _ = env.step(action)
            agent.buffer.push(state, action, reward, next_state, done)
            state = env.reset() if done else next_state

        ep_rewards: List[float] = []
        for ep in range(self.cfg.redq.num_episodes):
            state = env.reset()
            ep_r = 0.0
            noise = max(0.02, 0.2 * (1.0 - ep / max(1, self.cfg.redq.num_episodes)))
            for _ in range(self.cfg.redq.episode_length):
                action = agent.select_action(state, noise_std=noise)
                next_state, reward, done, _ = env.step(action)
                agent.buffer.push(state, action, reward, next_state, done)
                for _ in range(self.cfg.redq.utd_ratio):
                    agent.update()
                state = next_state
                ep_r += reward
                if done:
                    break
            ep_rewards.append(ep_r / max(1, self.cfg.redq.episode_length))

        history.rl_episode_rewards = ep_rewards
        return ep_rewards

    @torch.no_grad()
    def evaluate(
        self,
        dataset: SyntheticMultiTurnDialogueDataset,
        snr_db: Optional[float] = None,
    ) -> Dict[str, float]:
        self.system.eval()
        rouge_scores: List[float] = []
        ul_delays: List[float] = []
        dl_delays: List[float] = []
        ul_syms: List[float] = []

        for r_idx in range(len(dataset)):
            self.system.memory.reset()
            round_data = dataset[r_idx]
            for t in range(len(round_data)):
                p_specs, q_specs, ans_units, _ = self._collect_turn_batch(round_data, t)
                out = self.system.forward_single_turn_batch(
                    p_specs,
                    q_specs,
                    answer_len=ans_units.shape[1],
                    snr_db=snr_db,
                    use_memory=True,
                )
                pred_units = out["pred_units"]
                assert isinstance(pred_units, torch.Tensor)
                for u in range(pred_units.shape[0]):
                    r = rouge_l_score(pred_units[u].tolist(), ans_units[u].tolist())["f1"]
                    rouge_scores.append(r)
                ul_delays.append(float(out["ul_delay_ms"]))
                dl_delays.append(float(out["dl_delay_ms"]))
                ul_syms.append(float(out["ul_symbols"]))

        return {
            "rouge_l": float(np.mean(rouge_scores)) if rouge_scores else 0.0,
            "avg_ul_delay_ms": float(np.mean(ul_delays)) if ul_delays else 0.0,
            "avg_dl_delay_ms": float(np.mean(dl_delays)) if dl_delays else 0.0,
            "avg_ul_symbols": float(np.mean(ul_syms)) if ul_syms else 0.0,
        }

    def run_all(
        self,
        train_dataset: SyntheticMultiTurnDialogueDataset,
        eval_dataset: Optional[SyntheticMultiTurnDialogueDataset] = None,
        run_rl: bool = True,
    ) -> TrainingHistory:
        history = TrainingHistory()
        self.train_step1_semantic_codec(train_dataset, history)
        self.train_step2_ul_jsc(train_dataset, history)
        self.train_step3_dl_jsc(train_dataset, history)
        self.train_step4_end_to_end(train_dataset, history)
        if run_rl and self.cfg.redq.enabled:
            self.train_redq(history, algo="redq")

        metrics = self.evaluate(eval_dataset or train_dataset)
        history.eval_rouge_l = metrics["rouge_l"]
        history.eval_avg_delay_ms = metrics["avg_ul_delay_ms"] + metrics["avg_dl_delay_ms"]
        return history
