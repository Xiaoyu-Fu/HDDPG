from __future__ import annotations

"""
使用统一的 PyTorch / GPU 训练栈，对双层 IES 环境上的 DDPG、TD3、PPO、A2C 进行对比。

这里刻意和当前仓库中的 `ddpg_two_stage.py`、`two_stage_ies_env_2.py` 保持一致：
1. 全部神经网络都使用 torch 实现，可放到 GPU 上训练。
2. 全部算法都跑同一个双层滚动 Gurobi 环境。
3. 评估阶段统一使用确定性动作，保证横向对比公平。
"""

import argparse
import copy
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ddpg_two_stage import Actor, Critic, DDPGAgent, ReplayBuffer, RunningMeanStd, set_global_seed
from two_stage_ies_env_2 import TwoStageIESEnv


def resolve_torch_device(requested: str) -> str:
    req = requested.strip().lower()
    if req in {"auto", "gpu"}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return requested


def clone_module_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_dispatch_csv(path: Path, dispatch: dict[str, np.ndarray]) -> None:
    keys = list(dispatch.keys())
    if not keys:
        return
    rows = len(dispatch[keys[0]])
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "hour_idx"] + keys)
        for k in range(rows):
            writer.writerow([k, k // 4] + [float(dispatch[key][k]) for key in keys])


def collect_episode_dispatch(env: TwoStageIESEnv) -> dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float64) for k, v in env.dispatch_trace.items()}


def run_policy_eval(env_cfg: dict[str, Any], policy_fn) -> tuple[float, float, dict[str, np.ndarray]]:
    env = TwoStageIESEnv(**env_cfg)
    state = env.reset()
    done = False
    total_reward = 0.0
    while not done:
        action = policy_fn(state)
        state, reward, done, _ = env.step(action)
        total_reward += reward
    return float(total_reward), float(env.total_cost), collect_episode_dispatch(env)


class GaussianActor(nn.Module):
    """PPO/A2C 共用的高斯策略网络，输出动作均值并维护可学习方差。"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: tuple[int, int], init_std: float) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.fc1 = nn.Linear(state_dim, h1)
        self.ln1 = nn.LayerNorm(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2)
        self.mu = nn.Linear(h2, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(max(init_std, 1e-3)), dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound1 = 1.0 / math.sqrt(self.fc1.weight.shape[1])
        bound2 = 1.0 / math.sqrt(self.fc2.weight.shape[1])
        nn.init.uniform_(self.fc1.weight, -bound1, bound1)
        nn.init.uniform_(self.fc1.bias, -bound1, bound1)
        nn.init.uniform_(self.fc2.weight, -bound2, bound2)
        nn.init.uniform_(self.fc2.bias, -bound2, bound2)
        nn.init.uniform_(self.mu.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.mu.bias, -3e-3, 3e-3)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.ln1(self.fc1(state)))
        x = F.relu(self.ln2(self.fc2(x)))
        return torch.tanh(self.mu(x))

    def dist(self, state: torch.Tensor) -> Normal:
        mu = self.forward(state)
        std = torch.exp(self.log_std).clamp(1e-3, 1.0)
        return Normal(mu, std.expand_as(mu))


class ValueNet(nn.Module):
    """PPO/A2C 的状态价值网络。"""

    def __init__(self, state_dim: int, hidden_dims: tuple[int, int]) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.fc1 = nn.Linear(state_dim, h1)
        self.ln1 = nn.LayerNorm(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2)
        self.out = nn.Linear(h2, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound1 = 1.0 / math.sqrt(self.fc1.weight.shape[1])
        bound2 = 1.0 / math.sqrt(self.fc2.weight.shape[1])
        nn.init.uniform_(self.fc1.weight, -bound1, bound1)
        nn.init.uniform_(self.fc1.bias, -bound1, bound1)
        nn.init.uniform_(self.fc2.weight, -bound2, bound2)
        nn.init.uniform_(self.fc2.bias, -bound2, bound2)
        nn.init.uniform_(self.out.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.out.bias, -3e-3, 3e-3)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.ln1(self.fc1(state)))
        x = F.relu(self.ln2(self.fc2(x)))
        return self.out(x)


class TorchAgentBase:
    """统一封装状态归一化与设备管理，减少各算法重复代码。"""

    def __init__(self, state_dim: int, action_dim: int, device: str) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.state_rms = RunningMeanStd((state_dim,))

    def update_state_stats(self, state: np.ndarray) -> None:
        self.state_rms.update(state)

    def _normalize_np(self, state: np.ndarray) -> np.ndarray:
        return self.state_rms.normalize(np.asarray(state, dtype=np.float32))

    def _normalize_tensor(self, state: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.state_rms.mean, device=state.device, dtype=state.dtype)
        var = torch.as_tensor(self.state_rms.var, device=state.device, dtype=state.dtype)
        return torch.clamp((state - mean) / torch.sqrt(var + 1e-6), -10.0, 10.0)


class TD3Agent(TorchAgentBase):
    """Twin Delayed DDPG 的 torch 版实现。"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, int],
        device: str,
        gamma: float = 0.99,
        tau: float = 0.005,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        critic_weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        policy_noise: float = 0.12,
        noise_clip: float = 0.25,
        policy_delay: int = 2,
    ) -> None:
        super().__init__(state_dim, action_dim, device)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.grad_clip = float(grad_clip)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_delay = int(policy_delay)
        self.update_step = 0

        self.actor = Actor(state_dim, action_dim, hidden_dims=hidden_dims).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic1 = Critic(state_dim, action_dim, hidden_dims=hidden_dims).to(self.device)
        self.critic2 = Critic(state_dim, action_dim, hidden_dims=hidden_dims).to(self.device)
        self.critic1_target = copy.deepcopy(self.critic1).to(self.device)
        self.critic2_target = copy.deepcopy(self.critic2).to(self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.critic1_optimizer = torch.optim.Adam(
            self.critic1.parameters(),
            lr=float(critic_lr),
            weight_decay=float(critic_weight_decay),
        )
        self.critic2_optimizer = torch.optim.Adam(
            self.critic2.parameters(),
            lr=float(critic_lr),
            weight_decay=float(critic_weight_decay),
        )

    @torch.no_grad()
    def select_action(self, state: np.ndarray, noise_scale: float = 0.0, deterministic: bool = False) -> np.ndarray:
        state_t = torch.as_tensor(self._normalize_np(state), dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor(state_t).cpu().numpy()[0]
        if not deterministic and noise_scale > 0.0:
            action = action + float(noise_scale) * np.random.randn(self.action_dim).astype(np.float32)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def train(self, replay: ReplayBuffer, batch_size: int = 128) -> dict[str, float]:
        if replay.size < int(batch_size):
            return {"actor_loss": float("nan"), "critic_loss": float("nan")}

        states, actions, rewards, next_states, dones = replay.sample(batch_size)
        states_t = self._normalize_tensor(torch.as_tensor(states, dtype=torch.float32, device=self.device))
        actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = self._normalize_tensor(torch.as_tensor(next_states, dtype=torch.float32, device=self.device))
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            noise = torch.randn_like(actions_t) * self.policy_noise
            noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)
            next_actions = torch.clamp(self.actor_target(next_states_t) + noise, -1.0, 1.0)
            target_q1 = self.critic1_target(next_states_t, next_actions)
            target_q2 = self.critic2_target(next_states_t, next_actions)
            target_q = rewards_t + (1.0 - dones_t) * self.gamma * torch.minimum(target_q1, target_q2)

        q1 = self.critic1(states_t, actions_t)
        q2 = self.critic2(states_t, actions_t)
        critic1_loss = F.mse_loss(q1, target_q)
        critic2_loss = F.mse_loss(q2, target_q)

        self.critic1_optimizer.zero_grad(set_to_none=True)
        critic1_loss.backward()
        nn.utils.clip_grad_norm_(self.critic1.parameters(), self.grad_clip)
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad(set_to_none=True)
        critic2_loss.backward()
        nn.utils.clip_grad_norm_(self.critic2.parameters(), self.grad_clip)
        self.critic2_optimizer.step()

        self.update_step += 1
        actor_loss_value = float("nan")
        if self.update_step % self.policy_delay == 0:
            actor_actions = self.actor(states_t)
            actor_loss = -self.critic1(states_t, actor_actions).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
            self.actor_optimizer.step()
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)
            actor_loss_value = float(actor_loss.detach().cpu().item())

        return {
            "actor_loss": actor_loss_value,
            "critic_loss": float(0.5 * (critic1_loss.detach().cpu().item() + critic2_loss.detach().cpu().item())),
        }

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - self.tau).add_(self.tau * source_param.data)


class PPOAgent(TorchAgentBase):
    """PPO 的 torch 版实现。"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, int],
        device: str,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        actor_lr: float = 2e-4,
        critic_lr: float = 5e-4,
        action_std: float = 0.20,
        ppo_epochs: int = 8,
        minibatch_size: int = 32,
        grad_clip: float = 1.0,
        entropy_coef: float = 1e-3,
    ) -> None:
        super().__init__(state_dim, action_dim, device)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.ppo_epochs = int(ppo_epochs)
        self.minibatch_size = int(minibatch_size)
        self.grad_clip = float(grad_clip)
        self.entropy_coef = float(entropy_coef)

        self.actor = GaussianActor(state_dim, action_dim, hidden_dims=hidden_dims, init_std=action_std).to(self.device)
        self.value = ValueNet(state_dim, hidden_dims=hidden_dims).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=float(critic_lr))

    @torch.no_grad()
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_t = torch.as_tensor(self._normalize_np(state), dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.actor.dist(state_t)
        action = dist.mean if deterministic else dist.sample()
        return torch.clamp(action, -1.0, 1.0).cpu().numpy()[0].astype(np.float32)

    @torch.no_grad()
    def log_prob_action(self, state: np.ndarray, action: np.ndarray) -> tuple[float, float]:
        state_t = torch.as_tensor(self._normalize_np(state), dtype=torch.float32, device=self.device).unsqueeze(0)
        action_t = torch.as_tensor(np.asarray(action, dtype=np.float32), dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.actor.dist(state_t)
        log_prob = dist.log_prob(action_t).sum(dim=-1, keepdim=True)
        value = self.value(state_t)
        return float(log_prob.cpu().item()), float(value.cpu().item())

    def update(self, traj: list[dict[str, Any]]) -> dict[str, float]:
        if not traj:
            return {"actor_loss": float("nan"), "critic_loss": float("nan")}

        states = np.asarray([x["state"] for x in traj], dtype=np.float32)
        actions = np.asarray([x["action"] for x in traj], dtype=np.float32)
        rewards = np.asarray([x["reward"] for x in traj], dtype=np.float32).reshape(-1, 1)
        dones = np.asarray([x["done"] for x in traj], dtype=np.float32).reshape(-1, 1)
        old_log_probs = np.asarray([x["log_prob"] for x in traj], dtype=np.float32).reshape(-1, 1)
        values = np.asarray([x["value"] for x in traj], dtype=np.float32).reshape(-1, 1)

        num_steps = len(traj)
        advantages = np.zeros((num_steps, 1), dtype=np.float32)
        returns = np.zeros((num_steps, 1), dtype=np.float32)
        last_gae = 0.0
        next_value = 0.0
        for t in reversed(range(num_steps)):
            mask = 1.0 - float(dones[t, 0])
            delta = float(rewards[t, 0]) + self.gamma * next_value * mask - float(values[t, 0])
            last_gae = delta + self.gamma * self.gae_lambda * mask * last_gae
            advantages[t, 0] = last_gae
            returns[t, 0] = last_gae + float(values[t, 0])
            next_value = float(values[t, 0])
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states_t = self._normalize_tensor(torch.as_tensor(states, dtype=torch.float32, device=self.device))
        actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        old_log_probs_t = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        actor_losses: list[float] = []
        critic_losses: list[float] = []
        idx_all = np.arange(num_steps)
        for _ in range(self.ppo_epochs):
            np.random.shuffle(idx_all)
            for start in range(0, num_steps, self.minibatch_size):
                mb = idx_all[start : start + self.minibatch_size]
                states_mb = states_t[mb]
                actions_mb = actions_t[mb]
                old_log_probs_mb = old_log_probs_t[mb]
                advantages_mb = advantages_t[mb]
                returns_mb = returns_t[mb]

                dist = self.actor.dist(states_mb)
                log_probs = dist.log_prob(actions_mb).sum(dim=-1, keepdim=True)
                entropy = dist.entropy().sum(dim=-1, keepdim=True).mean()
                ratio = torch.exp(log_probs - old_log_probs_mb)

                surr1 = ratio * advantages_mb
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages_mb
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                values_pred = self.value(states_mb)
                critic_loss = F.mse_loss(values_pred, returns_mb)

                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
                self.actor_optimizer.step()

                self.value_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.value.parameters(), self.grad_clip)
                self.value_optimizer.step()

                actor_losses.append(float(actor_loss.detach().cpu().item()))
                critic_losses.append(float(critic_loss.detach().cpu().item()))

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else float("nan"),
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else float("nan"),
        }


class A2CAgent(TorchAgentBase):
    """A2C 的 torch 版实现。"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, int],
        device: str,
        gamma: float = 0.99,
        actor_lr: float = 2e-4,
        critic_lr: float = 4e-4,
        action_std: float = 0.25,
        grad_clip: float = 1.0,
        entropy_coef: float = 1e-3,
    ) -> None:
        super().__init__(state_dim, action_dim, device)
        self.gamma = float(gamma)
        self.grad_clip = float(grad_clip)
        self.entropy_coef = float(entropy_coef)

        self.actor = GaussianActor(state_dim, action_dim, hidden_dims=hidden_dims, init_std=action_std).to(self.device)
        self.value = ValueNet(state_dim, hidden_dims=hidden_dims).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=float(critic_lr))

    @torch.no_grad()
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_t = torch.as_tensor(self._normalize_np(state), dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.actor.dist(state_t)
        action = dist.mean if deterministic else dist.sample()
        return torch.clamp(action, -1.0, 1.0).cpu().numpy()[0].astype(np.float32)

    @torch.no_grad()
    def log_prob_action(self, state: np.ndarray, action: np.ndarray) -> tuple[float, float]:
        state_t = torch.as_tensor(self._normalize_np(state), dtype=torch.float32, device=self.device).unsqueeze(0)
        action_t = torch.as_tensor(np.asarray(action, dtype=np.float32), dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.actor.dist(state_t)
        log_prob = dist.log_prob(action_t).sum(dim=-1, keepdim=True)
        value = self.value(state_t)
        return float(log_prob.cpu().item()), float(value.cpu().item())

    def update(self, traj: list[dict[str, Any]]) -> dict[str, float]:
        if not traj:
            return {"actor_loss": float("nan"), "critic_loss": float("nan")}

        rewards = np.asarray([x["reward"] for x in traj], dtype=np.float32).reshape(-1, 1)
        dones = np.asarray([x["done"] for x in traj], dtype=np.float32).reshape(-1, 1)
        returns = np.zeros_like(rewards)
        future = 0.0
        for t in reversed(range(len(traj))):
            future = float(rewards[t, 0]) + self.gamma * future * (1.0 - float(dones[t, 0]))
            returns[t, 0] = future

        states_t = self._normalize_tensor(
            torch.as_tensor(np.asarray([x["state"] for x in traj], dtype=np.float32), dtype=torch.float32, device=self.device)
        )
        actions_t = torch.as_tensor(np.asarray([x["action"] for x in traj], dtype=np.float32), dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        dist = self.actor.dist(states_t)
        log_probs = dist.log_prob(actions_t).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True).mean()
        values = self.value(states_t)
        advantages = returns_t - values.detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        actor_loss = -(log_probs * advantages).mean() - self.entropy_coef * entropy
        critic_loss = F.mse_loss(values, returns_t)

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.actor_optimizer.step()

        self.value_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.value.parameters(), self.grad_clip)
        self.value_optimizer.step()

        return {
            "actor_loss": float(actor_loss.detach().cpu().item()),
            "critic_loss": float(critic_loss.detach().cpu().item()),
        }


def train_ddpg(
    train_env_cfg: dict[str, Any],
    eval_env_cfg: dict[str, Any],
    episodes: int,
    seed: int,
    batch_size: int,
    warmup_steps: int,
    updates_per_step: int,
    hidden_dims: tuple[int, int],
    device: str,
    gamma: float,
    tau: float,
    actor_lr: float,
    critic_lr: float,
    critic_weight_decay: float,
    grad_clip: float,
    noise_start: float,
    noise_end: float,
    noise_decay_episodes: int,
    capacity: int,
) -> dict[str, Any]:
    set_global_seed(seed)
    env = TwoStageIESEnv(**train_env_cfg)
    agent = DDPGAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        gamma=gamma,
        tau=tau,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        critic_weight_decay=critic_weight_decay,
        grad_clip=grad_clip,
        hidden_dims=hidden_dims,
        device=device,
    )
    replay = ReplayBuffer(state_dim=env.state_dim, action_dim=env.action_dim, capacity=capacity)

    best_cost = float("inf")
    best_actor = clone_module_state(agent.actor)
    logs: list[dict[str, Any]] = []
    global_step = 0

    for ep in range(1, episodes + 1):
        state = env.reset()
        agent.update_state_stats(state)
        agent.reset_noise()
        done = False
        total_reward = 0.0
        losses: list[dict[str, float]] = []

        progress = min(max(ep - 1, 0) / max(noise_decay_episodes - 1, 1), 1.0)
        noise_scale = noise_start + (noise_end - noise_start) * progress

        while not done:
            if global_step < warmup_steps:
                action = np.random.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            else:
                action = agent.select_action(state, noise_scale=noise_scale)
            next_state, reward, done, info = env.step(action)
            actual_action = info.get("actual_action", action)
            replay.add(state, actual_action, reward, next_state, float(done))
            agent.update_state_stats(next_state)
            state = next_state
            total_reward += reward
            global_step += 1
            if global_step >= warmup_steps and replay.size >= batch_size:
                for _ in range(updates_per_step):
                    losses.append(agent.train(replay, batch_size=batch_size))

        cost = float(env.total_cost)
        if cost < best_cost:
            best_cost = cost
            best_actor = clone_module_state(agent.actor)
        logs.append(
            {
                "algorithm": "DDPG",
                "episode": ep,
                "episode_reward": total_reward,
                "episode_cost": cost,
                "avg_actor_loss": float(np.nanmean([x["actor_loss"] for x in losses])) if losses else float("nan"),
                "avg_critic_loss": float(np.nanmean([x["critic_loss"] for x in losses])) if losses else float("nan"),
            }
        )
        print(f"[DDPG] Episode {ep:03d}: cost={cost:10.2f}, reward={total_reward:8.4f}, noise={noise_scale:.3f}")

    agent.actor.load_state_dict(best_actor)
    eval_ret, eval_cost, dispatch = run_policy_eval(eval_env_cfg, lambda st: agent.select_action(st, noise_scale=0.0))
    return {"logs": logs, "best_train_cost": best_cost, "eval_cost": eval_cost, "eval_reward": eval_ret, "dispatch": dispatch}


def train_td3(
    train_env_cfg: dict[str, Any],
    eval_env_cfg: dict[str, Any],
    episodes: int,
    seed: int,
    batch_size: int,
    warmup_steps: int,
    updates_per_step: int,
    hidden_dims: tuple[int, int],
    device: str,
    gamma: float,
    tau: float,
    actor_lr: float,
    critic_lr: float,
    critic_weight_decay: float,
    grad_clip: float,
    noise_start: float,
    noise_end: float,
    noise_decay_episodes: int,
    capacity: int,
    td3_policy_noise: float,
    td3_noise_clip: float,
    td3_policy_delay: int,
) -> dict[str, Any]:
    set_global_seed(seed + 100)
    env = TwoStageIESEnv(**train_env_cfg)
    agent = TD3Agent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dims=hidden_dims,
        device=device,
        gamma=gamma,
        tau=tau,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        critic_weight_decay=critic_weight_decay,
        grad_clip=grad_clip,
        policy_noise=td3_policy_noise,
        noise_clip=td3_noise_clip,
        policy_delay=td3_policy_delay,
    )
    replay = ReplayBuffer(state_dim=env.state_dim, action_dim=env.action_dim, capacity=capacity)

    best_cost = float("inf")
    best_actor = clone_module_state(agent.actor)
    logs: list[dict[str, Any]] = []
    global_step = 0

    for ep in range(1, episodes + 1):
        state = env.reset()
        agent.update_state_stats(state)
        done = False
        total_reward = 0.0
        losses: list[dict[str, float]] = []

        progress = min(max(ep - 1, 0) / max(noise_decay_episodes - 1, 1), 1.0)
        noise_scale = noise_start + (noise_end - noise_start) * progress

        while not done:
            if global_step < warmup_steps:
                action = np.random.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            else:
                action = agent.select_action(state, noise_scale=noise_scale, deterministic=False)
            next_state, reward, done, info = env.step(action)
            actual_action = info.get("actual_action", action)
            replay.add(state, actual_action, reward, next_state, float(done))
            agent.update_state_stats(next_state)
            state = next_state
            total_reward += reward
            global_step += 1
            if global_step >= warmup_steps and replay.size >= batch_size:
                for _ in range(updates_per_step):
                    losses.append(agent.train(replay, batch_size=batch_size))

        cost = float(env.total_cost)
        if cost < best_cost:
            best_cost = cost
            best_actor = clone_module_state(agent.actor)
        logs.append(
            {
                "algorithm": "TD3",
                "episode": ep,
                "episode_reward": total_reward,
                "episode_cost": cost,
                "avg_actor_loss": float(np.nanmean([x["actor_loss"] for x in losses])) if losses else float("nan"),
                "avg_critic_loss": float(np.nanmean([x["critic_loss"] for x in losses])) if losses else float("nan"),
            }
        )
        print(f"[TD3 ] Episode {ep:03d}: cost={cost:10.2f}, reward={total_reward:8.4f}, noise={noise_scale:.3f}")

    agent.actor.load_state_dict(best_actor)
    eval_ret, eval_cost, dispatch = run_policy_eval(eval_env_cfg, lambda st: agent.select_action(st, deterministic=True))
    return {"logs": logs, "best_train_cost": best_cost, "eval_cost": eval_cost, "eval_reward": eval_ret, "dispatch": dispatch}


def train_ppo(
    train_env_cfg: dict[str, Any],
    eval_env_cfg: dict[str, Any],
    episodes: int,
    seed: int,
    hidden_dims: tuple[int, int],
    device: str,
    gamma: float,
    grad_clip: float,
    ppo_actor_lr: float,
    ppo_critic_lr: float,
    ppo_action_std: float,
    ppo_epochs: int,
    ppo_minibatch_size: int,
    ppo_clip_eps: float,
    ppo_gae_lambda: float,
    ppo_entropy_coef: float,
) -> dict[str, Any]:
    set_global_seed(seed + 200)
    env = TwoStageIESEnv(**train_env_cfg)
    agent = PPOAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dims=hidden_dims,
        device=device,
        gamma=gamma,
        gae_lambda=ppo_gae_lambda,
        clip_eps=ppo_clip_eps,
        actor_lr=ppo_actor_lr,
        critic_lr=ppo_critic_lr,
        action_std=ppo_action_std,
        ppo_epochs=ppo_epochs,
        minibatch_size=ppo_minibatch_size,
        grad_clip=grad_clip,
        entropy_coef=ppo_entropy_coef,
    )

    best_cost = float("inf")
    best_actor = clone_module_state(agent.actor)
    logs: list[dict[str, Any]] = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        agent.update_state_stats(state)
        done = False
        total_reward = 0.0
        traj: list[dict[str, Any]] = []

        while not done:
            action = agent.select_action(state, deterministic=False)
            next_state, reward, done, info = env.step(action)
            actual_action = info.get("actual_action", action)
            log_prob, value = agent.log_prob_action(state, actual_action)
            traj.append(
                {
                    "state": np.asarray(state, dtype=np.float32),
                    "action": np.asarray(actual_action, dtype=np.float32),
                    "reward": float(reward),
                    "done": float(done),
                    "log_prob": float(log_prob),
                    "value": float(value),
                }
            )
            agent.update_state_stats(next_state)
            state = next_state
            total_reward += reward

        loss = agent.update(traj)
        cost = float(env.total_cost)
        if cost < best_cost:
            best_cost = cost
            best_actor = clone_module_state(agent.actor)
        logs.append(
            {
                "algorithm": "PPO",
                "episode": ep,
                "episode_reward": total_reward,
                "episode_cost": cost,
                "avg_actor_loss": float(loss["actor_loss"]),
                "avg_critic_loss": float(loss["critic_loss"]),
            }
        )
        print(f"[PPO ] Episode {ep:03d}: cost={cost:10.2f}, reward={total_reward:8.4f}")

    agent.actor.load_state_dict(best_actor)
    eval_ret, eval_cost, dispatch = run_policy_eval(eval_env_cfg, lambda st: agent.select_action(st, deterministic=True))
    return {"logs": logs, "best_train_cost": best_cost, "eval_cost": eval_cost, "eval_reward": eval_ret, "dispatch": dispatch}


def train_a2c(
    train_env_cfg: dict[str, Any],
    eval_env_cfg: dict[str, Any],
    episodes: int,
    seed: int,
    hidden_dims: tuple[int, int],
    device: str,
    gamma: float,
    grad_clip: float,
    a2c_actor_lr: float,
    a2c_critic_lr: float,
    a2c_action_std: float,
    a2c_entropy_coef: float,
) -> dict[str, Any]:
    set_global_seed(seed + 300)
    env = TwoStageIESEnv(**train_env_cfg)
    agent = A2CAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dims=hidden_dims,
        device=device,
        gamma=gamma,
        actor_lr=a2c_actor_lr,
        critic_lr=a2c_critic_lr,
        action_std=a2c_action_std,
        grad_clip=grad_clip,
        entropy_coef=a2c_entropy_coef,
    )

    best_cost = float("inf")
    best_actor = clone_module_state(agent.actor)
    logs: list[dict[str, Any]] = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        agent.update_state_stats(state)
        done = False
        total_reward = 0.0
        traj: list[dict[str, Any]] = []

        while not done:
            action = agent.select_action(state, deterministic=False)
            next_state, reward, done, info = env.step(action)
            actual_action = info.get("actual_action", action)
            log_prob, value = agent.log_prob_action(state, actual_action)
            traj.append(
                {
                    "state": np.asarray(state, dtype=np.float32),
                    "action": np.asarray(actual_action, dtype=np.float32),
                    "reward": float(reward),
                    "done": float(done),
                    "log_prob": float(log_prob),
                    "value": float(value),
                }
            )
            agent.update_state_stats(next_state)
            state = next_state
            total_reward += reward

        loss = agent.update(traj)
        cost = float(env.total_cost)
        if cost < best_cost:
            best_cost = cost
            best_actor = clone_module_state(agent.actor)
        logs.append(
            {
                "algorithm": "A2C",
                "episode": ep,
                "episode_reward": total_reward,
                "episode_cost": cost,
                "avg_actor_loss": float(loss["actor_loss"]),
                "avg_critic_loss": float(loss["critic_loss"]),
            }
        )
        print(f"[A2C ] Episode {ep:03d}: cost={cost:10.2f}, reward={total_reward:8.4f}")

    agent.actor.load_state_dict(best_actor)
    eval_ret, eval_cost, dispatch = run_policy_eval(eval_env_cfg, lambda st: agent.select_action(st, deterministic=True))
    return {"logs": logs, "best_train_cost": best_cost, "eval_cost": eval_cost, "eval_reward": eval_ret, "dispatch": dispatch}


def plot_compare_curve(path: Path, logs: list[dict[str, Any]]) -> None:
    order_pref = ["DDPG", "TD3", "PPO", "A2C"]
    unique = sorted(set(row["algorithm"] for row in logs))
    algs = [alg for alg in order_pref if alg in unique] + [alg for alg in unique if alg not in order_pref]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = {"DDPG": "#1f77b4", "TD3": "#2ca02c", "PPO": "#d62728", "A2C": "#ff7f0e"}
    for alg in algs:
        rows = [r for r in logs if r["algorithm"] == alg]
        ax.plot(
            [r["episode"] for r in rows],
            [r["episode_cost"] for r in rows],
            marker="o",
            linewidth=1.0,
            markersize=2.0,
            label=alg,
            color=colors.get(alg),
        )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Cost")
    ax.set_title("DDPG vs TD3 vs PPO vs A2C (Two-Stage IES, Torch)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_cost_box(path: Path, logs: list[dict[str, Any]]) -> None:
    algs = [alg for alg in ["DDPG", "TD3", "PPO", "A2C"] if any(r["algorithm"] == alg for r in logs)]
    if not algs:
        return
    data = [[r["episode_cost"] for r in logs if r["algorithm"] == alg] for alg in algs]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bp = ax.boxplot(data, labels=algs, patch_artist=True)
    colors = {"DDPG": "#1f77b4", "TD3": "#2ca02c", "PPO": "#d62728", "A2C": "#ff7f0e"}
    for patch, alg in zip(bp["boxes"], algs):
        patch.set_facecolor(colors.get(alg, "#999999"))
        patch.set_alpha(0.4)
    ax.set_ylabel("Episode Cost")
    ax.set_title("Cost Distribution by Algorithm")
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare DDPG / TD3 / PPO / A2C on the two-stage IES environment.")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--capacity", type=int, default=200000)
    parser.add_argument("--warmup-steps", type=int, default=24)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--load-scale", type=float, default=1.0)
    parser.add_argument("--reward-scale", type=float, default=10000.0)
    parser.add_argument("--infeasible-penalty", type=float, default=50000.0)
    parser.add_argument("--train-mip-gap", type=float, default=1e-3)
    parser.add_argument("--eval-mip-gap", type=float, default=1e-4)
    parser.add_argument("--solver-threads", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--critic-weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--noise-start", type=float, default=0.10)
    parser.add_argument("--noise-end", type=float, default=0.02)
    parser.add_argument("--noise-decay-episodes", type=int, default=80)

    parser.add_argument("--td3-policy-noise", type=float, default=0.12)
    parser.add_argument("--td3-noise-clip", type=float, default=0.25)
    parser.add_argument("--td3-policy-delay", type=int, default=2)

    parser.add_argument("--ppo-actor-lr", type=float, default=2e-4)
    parser.add_argument("--ppo-critic-lr", type=float, default=5e-4)
    parser.add_argument("--ppo-action-std", type=float, default=0.20)
    parser.add_argument("--ppo-epochs", type=int, default=8)
    parser.add_argument("--ppo-minibatch-size", type=int, default=32)
    parser.add_argument("--ppo-clip-eps", type=float, default=0.2)
    parser.add_argument("--ppo-gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-entropy-coef", type=float, default=1e-3)

    parser.add_argument("--a2c-actor-lr", type=float, default=2e-4)
    parser.add_argument("--a2c-critic-lr", type=float, default=4e-4)
    parser.add_argument("--a2c-action-std", type=float, default=0.25)
    parser.add_argument("--a2c-entropy-coef", type=float, default=1e-3)

    parser.add_argument("--log-csv", type=str, default="compare_training_log.csv")
    parser.add_argument("--summary-csv", type=str, default="compare_summary.csv")
    parser.add_argument("--curve-png", type=str, default="compare_training_curve.png")
    parser.add_argument("--box-png", type=str, default="compare_episode_cost_boxplot.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_torch_device(args.device)
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    print(f"Using torch device: {device}")

    hidden_dims = (args.hidden_dim, args.hidden_dim)
    train_env_cfg = {
        "load_scale": args.load_scale,
        "reward_scale": args.reward_scale,
        "infeasible_penalty": args.infeasible_penalty,
        "mip_gap": args.train_mip_gap,
        "solver_threads": args.solver_threads,
    }
    eval_env_cfg = {
        "load_scale": args.load_scale,
        "reward_scale": args.reward_scale,
        "infeasible_penalty": args.infeasible_penalty,
        "mip_gap": args.eval_mip_gap,
        "solver_threads": args.solver_threads,
    }

    print("Start training DDPG / TD3 / PPO / A2C with the same torch-based setup...")
    result_ddpg = train_ddpg(
        train_env_cfg=train_env_cfg,
        eval_env_cfg=eval_env_cfg,
        episodes=args.episodes,
        seed=args.seed,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        updates_per_step=args.updates_per_step,
        hidden_dims=hidden_dims,
        device=device,
        gamma=args.gamma,
        tau=args.tau,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        critic_weight_decay=args.critic_weight_decay,
        grad_clip=args.grad_clip,
        noise_start=args.noise_start,
        noise_end=args.noise_end,
        noise_decay_episodes=args.noise_decay_episodes,
        capacity=args.capacity,
    )
    result_td3 = train_td3(
        train_env_cfg=train_env_cfg,
        eval_env_cfg=eval_env_cfg,
        episodes=args.episodes,
        seed=args.seed,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        updates_per_step=args.updates_per_step,
        hidden_dims=hidden_dims,
        device=device,
        gamma=args.gamma,
        tau=args.tau,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        critic_weight_decay=args.critic_weight_decay,
        grad_clip=args.grad_clip,
        noise_start=args.noise_start,
        noise_end=args.noise_end,
        noise_decay_episodes=args.noise_decay_episodes,
        capacity=args.capacity,
        td3_policy_noise=args.td3_policy_noise,
        td3_noise_clip=args.td3_noise_clip,
        td3_policy_delay=args.td3_policy_delay,
    )
    result_ppo = train_ppo(
        train_env_cfg=train_env_cfg,
        eval_env_cfg=eval_env_cfg,
        episodes=args.episodes,
        seed=args.seed,
        hidden_dims=hidden_dims,
        device=device,
        gamma=args.gamma,
        grad_clip=args.grad_clip,
        ppo_actor_lr=args.ppo_actor_lr,
        ppo_critic_lr=args.ppo_critic_lr,
        ppo_action_std=args.ppo_action_std,
        ppo_epochs=args.ppo_epochs,
        ppo_minibatch_size=args.ppo_minibatch_size,
        ppo_clip_eps=args.ppo_clip_eps,
        ppo_gae_lambda=args.ppo_gae_lambda,
        ppo_entropy_coef=args.ppo_entropy_coef,
    )
    result_a2c = train_a2c(
        train_env_cfg=train_env_cfg,
        eval_env_cfg=eval_env_cfg,
        episodes=args.episodes,
        seed=args.seed,
        hidden_dims=hidden_dims,
        device=device,
        gamma=args.gamma,
        grad_clip=args.grad_clip,
        a2c_actor_lr=args.a2c_actor_lr,
        a2c_critic_lr=args.a2c_critic_lr,
        a2c_action_std=args.a2c_action_std,
        a2c_entropy_coef=args.a2c_entropy_coef,
    )

    all_logs = result_ddpg["logs"] + result_td3["logs"] + result_ppo["logs"] + result_a2c["logs"]
    write_rows_csv(Path(args.log_csv), all_logs)
    plot_compare_curve(Path(args.curve_png), all_logs)
    plot_cost_box(Path(args.box_png), all_logs)

    save_dispatch_csv(Path("compare_dispatch_DDPG.csv"), result_ddpg["dispatch"])
    save_dispatch_csv(Path("compare_dispatch_TD3.csv"), result_td3["dispatch"])
    save_dispatch_csv(Path("compare_dispatch_PPO.csv"), result_ppo["dispatch"])
    save_dispatch_csv(Path("compare_dispatch_A2C.csv"), result_a2c["dispatch"])

    summary = [
        {
            "algorithm": "DDPG",
            "best_train_cost": result_ddpg["best_train_cost"],
            "eval_cost": result_ddpg["eval_cost"],
            "eval_reward": result_ddpg["eval_reward"],
        },
        {
            "algorithm": "TD3",
            "best_train_cost": result_td3["best_train_cost"],
            "eval_cost": result_td3["eval_cost"],
            "eval_reward": result_td3["eval_reward"],
        },
        {
            "algorithm": "PPO",
            "best_train_cost": result_ppo["best_train_cost"],
            "eval_cost": result_ppo["eval_cost"],
            "eval_reward": result_ppo["eval_reward"],
        },
        {
            "algorithm": "A2C",
            "best_train_cost": result_a2c["best_train_cost"],
            "eval_cost": result_a2c["eval_cost"],
            "eval_reward": result_a2c["eval_reward"],
        },
    ]
    write_rows_csv(Path(args.summary_csv), summary)

    print("\nComparison finished.")
    for row in summary:
        print(
            f"{row['algorithm']:>4} | best_train_cost={row['best_train_cost']:.2f} | "
            f"eval_cost={row['eval_cost']:.2f} | eval_reward={row['eval_reward']:.4f}"
        )
    print(f"log csv       : {Path(args.log_csv).resolve()}")
    print(f"summary csv   : {Path(args.summary_csv).resolve()}")
    print(f"curve png     : {Path(args.curve_png).resolve()}")
    print(f"boxplot png   : {Path(args.box_png).resolve()}")
    print(f"dispatch DDPG : {Path('compare_dispatch_DDPG.csv').resolve()}")
    print(f"dispatch TD3  : {Path('compare_dispatch_TD3.csv').resolve()}")
    print(f"dispatch PPO  : {Path('compare_dispatch_PPO.csv').resolve()}")
    print(f"dispatch A2C  : {Path('compare_dispatch_A2C.csv').resolve()}")


if __name__ == "__main__":
    main()
