from __future__ import annotations

"""
双层 IES 调度使用的标准 DDPG 组件。

文件职责可以分成四层：
1. `RunningMeanStd`：维护状态均值与方差，用于在线归一化观测。
2. `ReplayBuffer`：存储 `(s, a, r, s', done)` 转移样本。
3. `Actor` / `Critic`：策略网络与价值网络。
4. `DDPGAgent`：负责选动作、更新网络、软更新目标网络。

这里保持“环境仍在 numpy / Gurobi 侧运行，神经网络训练在 torch 侧运行”的结构，
因此很多接口都显式做了 numpy <-> torch 的转换。
"""

import copy
import math
import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RunningMeanStd:
    """在线统计状态分布，避免不同量纲的状态直接送进网络。"""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        """把一个 batch 的状态并入历史统计量。"""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        batch_mean = arr.mean(axis=0)
        batch_var = arr.var(axis=0)
        batch_count = float(arr.shape[0])
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: float) -> None:
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta**2) * self.count * batch_count / total_count
        new_var = m2 / total_count

        self.mean = new_mean
        self.var = np.maximum(new_var, 1e-12)
        self.count = total_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """返回裁剪后的标准化状态，抑制异常大值。"""
        arr = np.asarray(x, dtype=np.float32)
        std = np.sqrt(self.var + 1e-6, dtype=np.float64)
        norm = (arr.astype(np.float64) - self.mean) / std
        return np.clip(norm, -10.0, 10.0).astype(np.float32)


class OrnsteinUhlenbeckNoise:
    """DDPG 常用的 OU 噪声，让连续动作在时间上更平滑。"""

    def __init__(self, action_dim: int, theta: float = 0.15, sigma: float = 0.2) -> None:
        self.action_dim = int(action_dim)
        self.theta = float(theta)
        self.sigma = float(sigma)
        self.state = np.zeros(self.action_dim, dtype=np.float32)

    def reset(self) -> None:
        self.state.fill(0.0)

    def sample(self) -> np.ndarray:
        noise = self.theta * (-self.state) + self.sigma * np.random.randn(self.action_dim).astype(np.float32)
        self.state = self.state + noise
        return self.state.copy()


class ReplayBuffer:
    """经验回放池，打乱样本时间相关性。"""

    def __init__(self, state_dim: int, action_dim: int, capacity: int = 10000) -> None:
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: float,
    ) -> None:
        """写入一条转移，超出容量后循环覆盖最旧数据。"""
        idx = self.ptr
        self.states[idx] = np.asarray(state, dtype=np.float32)
        self.actions[idx] = np.asarray(action, dtype=np.float32)
        self.rewards[idx, 0] = float(reward)
        self.next_states[idx] = np.asarray(next_state, dtype=np.float32)
        self.dones[idx, 0] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """均匀随机采样，用于 off-policy 更新。"""
        idx = np.random.randint(0, self.size, size=int(batch_size))
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )


def _init_linear(layer: nn.Linear, final: bool = False) -> None:
    """采用 DDPG 常见的均匀初始化；输出层范围更小，减轻初期饱和。"""
    if final:
        nn.init.uniform_(layer.weight, -3e-3, 3e-3)
        nn.init.uniform_(layer.bias, -3e-3, 3e-3)
        return
    bound = 1.0 / math.sqrt(layer.weight.shape[1])
    nn.init.uniform_(layer.weight, -bound, bound)
    nn.init.uniform_(layer.bias, -bound, bound)


class Actor(nn.Module):
    """策略网络：输入状态，输出 [-1, 1] 范围内的连续动作。"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: tuple[int, int] = (128,128)) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.fc1 = nn.Linear(state_dim, h1)
        self.ln1 = nn.LayerNorm(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2)
        self.out = nn.Linear(h2, action_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _init_linear(self.fc1)
        _init_linear(self.fc2)
        _init_linear(self.out, final=True)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # LayerNorm 可以缓和状态尺度变化带来的训练抖动。
        x = F.relu(self.ln1(self.fc1(state)))
        x = F.relu(self.ln2(self.fc2(x)))
        return torch.tanh(self.out(x))


class Critic(nn.Module):
    """价值网络：估计给定状态-动作对的 Q 值。"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: tuple[int, int] = (128,128)) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.fc1 = nn.Linear(state_dim, h1)
        self.ln1 = nn.LayerNorm(h1)
        self.fc2 = nn.Linear(h1 + action_dim, h2)
        self.ln2 = nn.LayerNorm(h2)
        self.out = nn.Linear(h2, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _init_linear(self.fc1)
        _init_linear(self.fc2)
        _init_linear(self.out, final=True)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # 先编码状态，再与动作拼接，符合 DDPG 中 critic 的经典写法。
        s = F.relu(self.ln1(self.fc1(state)))
        x = torch.cat([s, action], dim=-1)
        x = F.relu(self.ln2(self.fc2(x)))
        return self.out(x)


@dataclass
class DDPGConfig:
    """便于集中记录超参数的配置结构。"""

    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    critic_weight_decay: float = 1e-4
    grad_clip: float = 1.0
    actor_bc_coef: float = 0.0
    hidden_dims: tuple[int, int] = (128, 128)
    device: str = "auto"


class DDPGAgent:
    """标准 DDPG 智能体。"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        tau: float = 0.005,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        critic_weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        actor_bc_coef: float = 0.0,
        hidden_dims: Iterable[int] = (128, 128),
        device: str = "auto",
    ) -> None:
        hidden_dims = tuple(int(x) for x in hidden_dims)
        if len(hidden_dims) != 2:
            raise ValueError(f"Expected exactly two hidden dimensions, got {hidden_dims}.")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.grad_clip = float(grad_clip)
        self.actor_bc_coef = float(actor_bc_coef)

        self.actor = Actor(state_dim, action_dim, hidden_dims=hidden_dims).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic = Critic(state_dim, action_dim, hidden_dims=hidden_dims).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=float(critic_lr),
            weight_decay=float(critic_weight_decay),
        )

        self.state_rms = RunningMeanStd((state_dim,))
        self.noise = OrnsteinUhlenbeckNoise(action_dim=action_dim)

    def update_state_stats(self, state: np.ndarray) -> None:
        """在环境交互后持续更新状态分布统计。"""
        self.state_rms.update(state)

    def reset_noise(self) -> None:
        """每个 episode 开头重置 OU 噪声状态。"""
        self.noise.reset()

    def _normalize_np(self, state: np.ndarray) -> np.ndarray:
        return self.state_rms.normalize(state)

    def _normalize_tensor(self, state: torch.Tensor) -> torch.Tensor:
        """torch 侧的状态归一化版本，训练批次和推理都会用到。"""
        mean = torch.as_tensor(self.state_rms.mean, device=state.device, dtype=state.dtype)
        var = torch.as_tensor(self.state_rms.var, device=state.device, dtype=state.dtype)
        norm = (state - mean) / torch.sqrt(var + 1e-6)
        return torch.clamp(norm, -10.0, 10.0)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, noise_scale: float = 0.0) -> np.ndarray:
        """
        选动作流程：
        1. 先用运行统计量归一化状态；
        2. 送入 actor 得到确定性动作；
        3. 训练阶段可叠加 OU 探索噪声；
        4. 最后裁剪回 [-1, 1]。
        """
        state_np = self._normalize_np(np.asarray(state, dtype=np.float32))
        state_t = torch.as_tensor(state_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor(state_t).cpu().numpy()[0]
        if noise_scale > 0.0:
            action = action + float(noise_scale) * self.noise.sample()
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def train(self, replay: ReplayBuffer, batch_size: int = 64) -> dict[str, float]:
        """
        一次 DDPG 更新包含两步：
        1. critic 拟合 TD 目标；
        2. actor 通过 critic 的梯度提升当前策略下的 Q 值。
        """
        if replay.size < int(batch_size):
            return {"actor_loss": float("nan"), "critic_loss": float("nan")}

        states, actions, rewards, next_states, dones = replay.sample(batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        states_t = self._normalize_tensor(states_t)
        next_states_t = self._normalize_tensor(next_states_t)

        with torch.no_grad():
            # 目标网络用于构造更平滑的 bootstrap 目标，减小训练震荡。
            next_actions = self.actor_target(next_states_t)
            target_q = rewards_t + (1.0 - dones_t) * self.gamma * self.critic_target(next_states_t, next_actions)

        current_q = self.critic(states_t, actions_t)
        critic_loss = F.mse_loss(current_q, target_q)

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()

        actor_actions = self.actor(states_t)
        # DDPG 的 actor 目标就是最大化 Q(s, pi(s))。
        actor_loss = -self.critic(states_t, actor_actions).mean()
        if self.actor_bc_coef > 0.0:
            # 如果做行为克隆 warm-start，可以在 actor 损失里混入监督项。
            actor_loss = actor_loss + self.actor_bc_coef * F.mse_loss(actor_actions, actions_t)

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.actor_optimizer.step()

        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)

        return {
            "actor_loss": float(actor_loss.detach().cpu().item()),
            "critic_loss": float(critic_loss.detach().cpu().item()),
        }

    def behavior_clone(self, replay: ReplayBuffer, batch_size: int = 64, steps: int = 1) -> float:
        """可选的行为克隆预热，让 actor 先模仿示教动作。"""
        if replay.size < int(batch_size):
            return float("nan")

        losses: list[float] = []
        for _ in range(int(steps)):
            states, actions, _, _, _ = replay.sample(batch_size)
            states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
            states_t = self._normalize_tensor(states_t)

            pred_actions = self.actor(states_t)
            bc_loss = F.mse_loss(pred_actions, actions_t)

            self.actor_optimizer.zero_grad(set_to_none=True)
            bc_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
            self.actor_optimizer.step()
            losses.append(float(bc_loss.detach().cpu().item()))

        self._soft_update(self.actor, self.actor_target)
        return float(np.mean(losses)) if losses else float("nan")

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        """Polyak 软更新：target <- (1-tau) * target + tau * source。"""
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - self.tau).add_(self.tau * source_param.data)
