"""Reinforcement learning algorithms for dynamic resource allocation.

Implements:
- ``REDQAgent`` (Algorithm 2, Eqs. 31-35): J=10 Q-network ensemble, |F|=3 random
  subset target min, high UTD ratio N_T, soft target updates rho=0.005.
- ``SACAgent``: Soft Actor-Critic baseline (Haarnoja et al. [58]).
- ``TD3Agent``: Twin Delayed DDPG baseline (Dankwa & Zheng [59]).
- ``DDPGAgent``: Deep Deterministic Policy Gradient baseline (Lillicrap et al. [60]).
"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import REDQConfig


def _build_mlp(
    in_dim: int,
    hidden_dims: Tuple[int, ...],
    out_dim: int,
    output_activation: nn.Module | None = None,
) -> nn.Sequential:
    layers: List[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    if output_activation is not None:
        layers.append(output_activation)
    return nn.Sequential(*layers)


class ReplayBuffer:
    """Fixed-capacity cyclic experience replay buffer O."""

    def __init__(self, state_dim: int, action_dim: int, capacity: int = 20_000):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.states[idx], device=device),
            torch.as_tensor(self.actions[idx], device=device),
            torch.as_tensor(self.rewards[idx], device=device),
            torch.as_tensor(self.next_states[idx], device=device),
            torch.as_tensor(self.dones[idx], device=device),
        )

    def __len__(self) -> int:
        return self.size


class REDQAgent:
    """Randomized Ensembled Double Q-Learning (Algorithm 2, Eqs. 31-35)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        cfg: REDQConfig,
        device: torch.device,
    ):
        self.cfg = cfg
        self.device = device
        self.action_dim = action_dim
        self.gamma = cfg.gamma
        self.rho = cfg.soft_update_rho
        self.ensemble_size = cfg.ensemble_size
        self.subset_size = min(cfg.subset_size, cfg.ensemble_size)

        self.actor = _build_mlp(state_dim, cfg.actor_hidden, action_dim, nn.Tanh()).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)

        self.q_nets = nn.ModuleList(
            [
                _build_mlp(state_dim + action_dim, cfg.critic_hidden, 1)
                for _ in range(self.ensemble_size)
            ]
        ).to(device)
        self.q_targets = deepcopy(self.q_nets).to(device)
        for p in self.q_targets.parameters():
            p.requires_grad_(False)
        self.q_opts = [
            torch.optim.Adam(q.parameters(), lr=cfg.critic_lr) for q in self.q_nets
        ]
        self.buffer = ReplayBuffer(state_dim, action_dim, cfg.replay_capacity)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, noise_std: float = 0.1) -> np.ndarray:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        act = self.actor(s).squeeze(0).cpu().numpy()
        if noise_std > 0:
            act = act + np.random.normal(0.0, noise_std, size=self.action_dim).astype(np.float32)
        return np.clip(act, -1.0, 1.0)

    def update(self, batch_size: int | None = None) -> Dict[str, float]:
        bsz = self.cfg.batch_size if batch_size is None else batch_size
        if len(self.buffer) < bsz:
            return {"q_loss": 0.0, "actor_loss": 0.0}

        states, actions, rewards, next_states, dones = self.buffer.sample(bsz, self.device)
        sa = torch.cat([states, actions], dim=-1)

        # Random subset F of ensemble target Q-networks (Eq. 31)
        subset_idx = np.random.choice(self.ensemble_size, size=self.subset_size, replace=False)
        with torch.no_grad():
            next_actions = self.actor(next_states)
            next_sa = torch.cat([next_states, next_actions], dim=-1)
            q_sub = torch.stack([self.q_targets[j](next_sa) for j in subset_idx], dim=0)
            q_min = q_sub.min(dim=0).values
            target = rewards + self.gamma * (1.0 - dones) * q_min

        # Update all Q-networks (Eq. 32)
        q_losses = []
        for q_net, q_opt in zip(self.q_nets, self.q_opts):
            pred = q_net(sa)
            loss = F.mse_loss(pred, target)
            q_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
            q_opt.step()
            q_losses.append(float(loss.item()))

        # Update actor by maximizing mean ensemble Q (Eqs. 33-34)
        pi_actions = self.actor(states)
        pi_sa = torch.cat([states, pi_actions], dim=-1)
        q_vals = torch.stack([q_net(pi_sa) for q_net in self.q_nets], dim=0).mean(dim=0)
        actor_loss = -q_vals.mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        # Soft update target networks (Eq. 35)
        with torch.no_grad():
            for q_net, q_tgt in zip(self.q_nets, self.q_targets):
                for p, pt in zip(q_net.parameters(), q_tgt.parameters()):
                    pt.data.mul_(1.0 - self.rho).add_(self.rho * p.data)

        return {"q_loss": float(np.mean(q_losses)), "actor_loss": float(actor_loss.item())}


class DDPGAgent:
    """DDPG baseline (single Q-network, deterministic actor)."""

    def __init__(self, state_dim: int, action_dim: int, cfg: REDQConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.action_dim = action_dim
        self.gamma = cfg.gamma
        self.rho = cfg.soft_update_rho

        self.actor = _build_mlp(state_dim, cfg.actor_hidden, action_dim, nn.Tanh()).to(device)
        self.actor_tgt = deepcopy(self.actor).to(device)
        self.q = _build_mlp(state_dim + action_dim, cfg.critic_hidden, 1).to(device)
        self.q_tgt = deepcopy(self.q).to(device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=cfg.critic_lr)
        self.buffer = ReplayBuffer(state_dim, action_dim, cfg.replay_capacity)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, noise_std: float = 0.1) -> np.ndarray:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        act = self.actor(s).squeeze(0).cpu().numpy()
        if noise_std > 0:
            act = act + np.random.normal(0.0, noise_std, size=self.action_dim).astype(np.float32)
        return np.clip(act, -1.0, 1.0)

    def update(self, batch_size: int | None = None) -> Dict[str, float]:
        bsz = self.cfg.batch_size if batch_size is None else batch_size
        if len(self.buffer) < bsz:
            return {"q_loss": 0.0, "actor_loss": 0.0}
        states, actions, rewards, next_states, dones = self.buffer.sample(bsz, self.device)
        with torch.no_grad():
            target = rewards + self.gamma * (1.0 - dones) * self.q_tgt(
                torch.cat([next_states, self.actor_tgt(next_states)], dim=-1)
            )
        q_loss = F.mse_loss(self.q(torch.cat([states, actions], dim=-1)), target)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.q_opt.step()

        actor_loss = -self.q(torch.cat([states, self.actor(states)], dim=-1)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_tgt.parameters()):
                pt.data.mul_(1.0 - self.rho).add_(self.rho * p.data)
            for p, pt in zip(self.actor.parameters(), self.actor_tgt.parameters()):
                pt.data.mul_(1.0 - self.rho).add_(self.rho * p.data)
        return {"q_loss": float(q_loss.item()), "actor_loss": float(actor_loss.item())}


class TD3Agent:
    """TD3 baseline (twin critics, target smoothing, delayed actor updates)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        cfg: REDQConfig,
        device: torch.device,
        policy_delay: int = 2,
    ):
        self.cfg = cfg
        self.device = device
        self.action_dim = action_dim
        self.gamma = cfg.gamma
        self.rho = cfg.soft_update_rho
        self.policy_delay = policy_delay
        self._updates = 0

        self.actor = _build_mlp(state_dim, cfg.actor_hidden, action_dim, nn.Tanh()).to(device)
        self.actor_tgt = deepcopy(self.actor).to(device)
        self.q1 = _build_mlp(state_dim + action_dim, cfg.critic_hidden, 1).to(device)
        self.q2 = _build_mlp(state_dim + action_dim, cfg.critic_hidden, 1).to(device)
        self.q1_tgt = deepcopy(self.q1).to(device)
        self.q2_tgt = deepcopy(self.q2).to(device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.critic_lr)
        self.buffer = ReplayBuffer(state_dim, action_dim, cfg.replay_capacity)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, noise_std: float = 0.1) -> np.ndarray:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        act = self.actor(s).squeeze(0).cpu().numpy()
        if noise_std > 0:
            act = act + np.random.normal(0.0, noise_std, size=self.action_dim).astype(np.float32)
        return np.clip(act, -1.0, 1.0)

    def update(self, batch_size: int | None = None) -> Dict[str, float]:
        bsz = self.cfg.batch_size if batch_size is None else batch_size
        if len(self.buffer) < bsz:
            return {"q_loss": 0.0, "actor_loss": 0.0}
        self._updates += 1
        states, actions, rewards, next_states, dones = self.buffer.sample(bsz, self.device)
        with torch.no_grad():
            noise = (torch.randn_like(actions) * 0.1).clamp(-0.25, 0.25)
            next_act = (self.actor_tgt(next_states) + noise).clamp(-1.0, 1.0)
            next_sa = torch.cat([next_states, next_act], dim=-1)
            q_tgt = torch.min(self.q1_tgt(next_sa), self.q2_tgt(next_sa))
            target = rewards + self.gamma * (1.0 - dones) * q_tgt

        sa = torch.cat([states, actions], dim=-1)
        q_loss = F.mse_loss(self.q1(sa), target) + F.mse_loss(self.q2(sa), target)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 1.0)
        self.q_opt.step()

        actor_loss_val = 0.0
        if self._updates % self.policy_delay == 0:
            actor_loss = -self.q1(torch.cat([states, self.actor(states)], dim=-1)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()
            actor_loss_val = float(actor_loss.item())
            with torch.no_grad():
                for net, tgt in ((self.q1, self.q1_tgt), (self.q2, self.q2_tgt), (self.actor, self.actor_tgt)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.data.mul_(1.0 - self.rho).add_(self.rho * p.data)
        return {"q_loss": float(q_loss.item()), "actor_loss": actor_loss_val}


class _GaussianActor(nn.Module):
    def __init__(self, state_dim: int, hidden_dims: Tuple[int, ...], action_dim: int):
        super().__init__()
        self.trunk = _build_mlp(state_dim, hidden_dims, hidden_dims[-1], nn.ReLU())
        self.mu = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std = nn.Linear(hidden_dims[-1], action_dim)

    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(state)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(-5.0, 2.0)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = (dist.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return action, log_prob


class SACAgent:
    """Soft Actor-Critic baseline (twin critics + entropy regularization)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        cfg: REDQConfig,
        device: torch.device,
        alpha: float = 0.05,
    ):
        self.cfg = cfg
        self.device = device
        self.action_dim = action_dim
        self.gamma = cfg.gamma
        self.rho = cfg.soft_update_rho
        self.alpha = alpha

        self.actor = _GaussianActor(state_dim, cfg.actor_hidden, action_dim).to(device)
        self.q1 = _build_mlp(state_dim + action_dim, cfg.critic_hidden, 1).to(device)
        self.q2 = _build_mlp(state_dim + action_dim, cfg.critic_hidden, 1).to(device)
        self.q1_tgt = deepcopy(self.q1).to(device)
        self.q2_tgt = deepcopy(self.q2).to(device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.critic_lr)
        self.buffer = ReplayBuffer(state_dim, action_dim, cfg.replay_capacity)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, noise_std: float = 0.1) -> np.ndarray:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        if noise_std > 0:
            act, _ = self.actor.sample(s)
        else:
            h = self.actor.trunk(s)
            act = torch.tanh(self.actor.mu(h))
        return act.squeeze(0).cpu().numpy()

    def update(self, batch_size: int | None = None) -> Dict[str, float]:
        bsz = self.cfg.batch_size if batch_size is None else batch_size
        if len(self.buffer) < bsz:
            return {"q_loss": 0.0, "actor_loss": 0.0}
        states, actions, rewards, next_states, dones = self.buffer.sample(bsz, self.device)
        with torch.no_grad():
            next_act, next_lp = self.actor.sample(next_states)
            next_sa = torch.cat([next_states, next_act], dim=-1)
            q_tgt = torch.min(self.q1_tgt(next_sa), self.q2_tgt(next_sa)) - self.alpha * next_lp
            target = rewards + self.gamma * (1.0 - dones) * q_tgt

        sa = torch.cat([states, actions], dim=-1)
        q_loss = F.mse_loss(self.q1(sa), target) + F.mse_loss(self.q2(sa), target)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 1.0)
        self.q_opt.step()

        pi_act, pi_lp = self.actor.sample(states)
        pi_sa = torch.cat([states, pi_act], dim=-1)
        q_pi = torch.min(self.q1(pi_sa), self.q2(pi_sa))
        actor_loss = (self.alpha * pi_lp - q_pi).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_tgt), (self.q2, self.q2_tgt)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.data.mul_(1.0 - self.rho).add_(self.rho * p.data)
        return {"q_loss": float(q_loss.item()), "actor_loss": float(actor_loss.item())}


def build_rl_agent(
    algo: str,
    state_dim: int,
    action_dim: int,
    cfg: REDQConfig,
    device: torch.device,
):
    name = algo.lower()
    if name == "redq":
        return REDQAgent(state_dim, action_dim, cfg, device)
    if name == "sac":
        return SACAgent(state_dim, action_dim, cfg, device)
    if name == "td3":
        return TD3Agent(state_dim, action_dim, cfg, device)
    if name == "ddpg":
        return DDPGAgent(state_dim, action_dim, cfg, device)
    raise ValueError(f"Unsupported RL algorithm: {algo}")
