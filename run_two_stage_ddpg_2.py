from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ddpg_two_stage import DDPGAgent, ReplayBuffer, set_global_seed
from two_stage_ies_env_2 import TwoStageIESEnv
from experiment_utils import summarize_experiment_outputs, write_run_analysis


def _stacked_bars(ax, x, components, negative):
    base = np.zeros_like(x, dtype=np.float64)
    for label, values, color in components:
        vals = -np.array(values) if negative else np.array(values)
        ax.bar(
            x,
            vals,
            bottom=base,
            label=label,
            width=0.82,
            alpha=0.88,
            color=color,
            edgecolor="white",
            linewidth=0.25,
        )
        base = base + vals


def plot_energy_flow(path: Path, env: TwoStageIESEnv) -> None:
    p = env.params
    d = {k: np.array(v) for k, v in env.dispatch_trace.items()}
    t = len(d["P_CHP"])
    if t == 0:
        return
    x = np.arange(t)

    e_supply = [
        ("Wind", d["P_util_WT"], "#7FB3D5"),
        ("PV", d["P_util_PV"], "#90CAF9"),
        ("CHP", d["P_CHP"], "#66BB6A"),
        ("FC", d["P_FC"], "#43A047"),
        ("TP", d["P_TP"], "#A1887F"),
        ("ES Dis", d["P_dis"], "#4DB6AC"),
        ("Grid Buy", d["P_buy"], "#1E88E5"),
    ]
    e_demand = [
        ("Elec Load", p["p_load"][:t], "#F2C185"),
        ("Electrolyzer", d["P_EL"], "#E57373"),
        ("Compressor", d["P_cmp"], "#EF9A9A"),
        ("ES Charge", d["P_ch"], "#F06292"),
        ("H2 Recovery P", d["P_re"], "#BDBDBD"),
    ]
    q_supply = [
        ("CHP Heat", d["Q_CHP"], "#66BB6A"),
        ("GB Heat", d["Q_GB"], "#FFA726"),
        ("FC Heat", d["Q_FC"], "#26A69A"),
    ]
    q_demand = [("Heat Load", p["q_load"][:t], "#F2C185")]

    h_supply = [
        ("EL H2", d["H_EL"], "#4FC3F7"),
        ("H2 Buy", d["H_buy"], "#1E88E5"),
        ("H2 Recovery", d["H_re"], "#80CBC4"),
        ("H2 Dis", d["H_dis"], "#26A69A"),
    ]
    h_demand = [
        ("CHP H2", d["H_CHP"], "#81C784"),
        ("FC H2", d["H_FC"], "#66BB6A"),
        ("H2G", d["H_H2G"], "#FFA726"),
        ("H2 Load", p["h_load"][:t], "#F2C185"),
        ("H2 Charge", d["H_ch"], "#F06292"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 5), sharex=True)
    _stacked_bars(axes[0], x, e_supply, False)
    _stacked_bars(axes[0], x, e_demand, True)
    axes[0].set_title("Electricity Flow")
    axes[0].set_ylabel("Power")

    _stacked_bars(axes[1], x, q_supply, False)
    _stacked_bars(axes[1], x, q_demand, True)
    axes[1].set_title("Heat Flow")
    axes[1].set_ylabel("Heat")

    _stacked_bars(axes[2], x, h_supply, False)
    _stacked_bars(axes[2], x, h_demand, True)
    axes[2].set_title("Hydrogen Flow")
    axes[2].set_ylabel("Hydrogen")

    for ax in axes:
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xlabel("Time (15min steps)")
        ax.set_xticks(range(0, t, 8))
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.legend(loc="upper left", fontsize=7, ncol=2)

    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def save_dispatch_csv(path: Path, env: TwoStageIESEnv) -> None:
    keys = list(env.dispatch_trace.keys())
    rows = len(env.dispatch_trace[keys[0]]) if keys else 0
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "hour_idx"] + keys)
        for k in range(rows):
            writer.writerow([k, k // env.steps_per_hour] + [float(env.dispatch_trace[key][k]) for key in keys])


def save_training_log(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path: Path, model: torch.nn.Module, agent: DDPGAgent) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "state_mean": agent.state_rms.mean,
            "state_var": agent.state_rms.var,
            "state_count": agent.state_rms.count,
        },
        path,
    )


def resolve_torch_device(requested: str) -> str:
    req = requested.strip().lower()
    if req in {"auto", "gpu"}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return requested


def evaluate_policy(
    agent: DDPGAgent,
    load_scale: float,
    reward_scale: float,
    infeasible_penalty: float,
    mip_gap: float,
    solver_threads: int,
    scenario: str,
    output_dir: Path,
) -> tuple[float, float, float, TwoStageIESEnv]:
    env = TwoStageIESEnv(
        load_scale=load_scale,
        reward_scale=reward_scale,
        infeasible_penalty=infeasible_penalty,
        mip_gap=mip_gap,
        solver_threads=solver_threads,
        scenario=scenario,
        output_dir=output_dir,
    )
    state = env.reset()
    done = False
    total_reward = 0.0
    fallback_count = 0
    while not done:
        action = agent.select_action(state, noise_scale=0.0)
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        fallback_count += int(info.get("used_fallback", False))
        state = next_state
    fallback_rate = fallback_count / max(env.H_upper, 1)
    return env.total_cost, total_reward, fallback_rate, env


def collect_oracle_episode(
    agent: DDPGAgent,
    replay: ReplayBuffer,
    load_scale: float,
    reward_scale: float,
    infeasible_penalty: float,
    mip_gap: float,
    solver_threads: int,
    scenario: str,
    output_dir: Path,
) -> tuple[float, float]:
    env = TwoStageIESEnv(
        load_scale=load_scale,
        reward_scale=reward_scale,
        infeasible_penalty=infeasible_penalty,
        mip_gap=mip_gap,
        solver_threads=solver_threads,
        scenario=scenario,
        output_dir=output_dir,
    )
    state = env.reset()
    agent.update_state_stats(state)
    done = False
    total_reward = 0.0

    while not done:
        oracle = env._solve_remaining_horizon_milp(None, optimize_upper=True)
        if not oracle.feasible:
            raise RuntimeError(f"Oracle rollout infeasible at hour {env.h}, status={oracle.status}")
        action = env._encode_actual_action(oracle.upper_target)
        next_state, reward, done, _ = env.step_with_target(oracle.upper_target)
        replay.add(state, action, reward, next_state, float(done))
        agent.update_state_stats(next_state)
        total_reward += reward
        state = next_state

    return env.total_cost, total_reward


def plot_training_curve(path: Path, train_costs: list[float], eval_costs: list[float], eval_every: int) -> None:
    episodes = np.arange(1, len(train_costs) + 1)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(episodes, train_costs, color="#1f77b4", linewidth=1.4, label="Train Cost")
    eval_x = np.arange(eval_every, eval_every * len(eval_costs) + 1, eval_every)
    if len(eval_x) == len(eval_costs):
        ax.plot(eval_x, eval_costs, color="#d62728", linewidth=1.6, label="Eval Cost")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cost")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train standard PyTorch DDPG on the two-stage IES environment.")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--capacity", type=int, default=200000)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--load-scale", type=float, default=1.0)
    parser.add_argument("--reward-scale", type=float, default=10000.0)
    parser.add_argument("--infeasible-penalty", type=float, default=50000.0)
    parser.add_argument("--train-mip-gap", type=float, default=1e-3)
    parser.add_argument("--eval-mip-gap", type=float, default=1e-4)
    parser.add_argument("--solver-threads", type=int, default=0)
    parser.add_argument("--scenario", type=str, default="base")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--case-name", type=str, default=None)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--critic-weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--actor-bc-coef", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--noise-start", type=float, default=0.02)
    parser.add_argument("--noise-end", type=float, default=0.005)
    parser.add_argument("--noise-decay-episodes", type=int, default=80)
    parser.add_argument("--prefill-oracle-episodes", type=int, default=0)
    parser.add_argument("--prefill-updates", type=int, default=0)
    parser.add_argument("--bc-warmstart-steps", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def train(args: argparse.Namespace) -> None:
    set_global_seed(args.seed)
    device = resolve_torch_device(args.device)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    print(f"Using torch device: {device}")
    print(f"Scenario: {args.scenario}")
    print(f"Output dir: {output_dir}")

    env = TwoStageIESEnv(
        load_scale=args.load_scale,
        reward_scale=args.reward_scale,
        infeasible_penalty=args.infeasible_penalty,
        mip_gap=args.train_mip_gap,
        solver_threads=args.solver_threads,
        scenario=args.scenario,
        output_dir=output_dir,
    )
    agent = DDPGAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        gamma=args.gamma,
        tau=args.tau,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        critic_weight_decay=args.critic_weight_decay,
        grad_clip=args.grad_clip,
        actor_bc_coef=args.actor_bc_coef,
        hidden_dims=(args.hidden_dim, args.hidden_dim),
        device=device,
    )
    replay = ReplayBuffer(env.state_dim, env.action_dim, capacity=args.capacity)

    if args.prefill_oracle_episodes > 0:
        for idx in range(1, args.prefill_oracle_episodes + 1):
            oracle_cost, _ = collect_oracle_episode(
                agent,
                replay,
                load_scale=args.load_scale,
                reward_scale=args.reward_scale,
                infeasible_penalty=args.infeasible_penalty,
                mip_gap=args.eval_mip_gap,
                solver_threads=args.solver_threads,
                scenario=args.scenario,
                output_dir=output_dir,
            )
            print(f"[prefill] oracle episode {idx:02d} | cost={oracle_cost:10.2f} | replay={replay.size}")
        if args.bc_warmstart_steps > 0:
            bc_loss = agent.behavior_clone(replay, batch_size=args.batch_size, steps=args.bc_warmstart_steps)
            print(f"[prefill] behavior cloning | steps={args.bc_warmstart_steps} | loss={bc_loss:.6f}")
        for _ in range(args.prefill_updates):
            agent.train(replay, batch_size=args.batch_size)

    best_eval_cost = float("inf")
    logs: list[dict[str, float]] = []
    train_costs: list[float] = []
    eval_costs: list[float] = []
    global_step = 0

    for ep in range(1, args.episodes + 1):
        state = env.reset()
        agent.update_state_stats(state)
        agent.reset_noise()

        done = False
        episode_reward = 0.0
        fallback_count = 0
        teacher_cache_count = 0
        losses: list[dict[str, float]] = []

        while not done:
            progress = min(max(ep - 1, 0) / max(args.noise_decay_episodes - 1, 1), 1.0)
            noise_scale = args.noise_start + (args.noise_end - args.noise_start) * progress

            if global_step < args.warmup_steps:
                action = np.random.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            else:
                action = agent.select_action(state, noise_scale=noise_scale)

            next_state, reward, done, info = env.step(action)
            actual_action = info.get("actual_action", action)
            replay.add(state, actual_action, reward, next_state, float(done))

            agent.update_state_stats(next_state)
            fallback_count += int(info.get("used_fallback", False))
            teacher_cache_count += int(info.get("used_teacher_cache", False))
            episode_reward += reward
            state = next_state
            global_step += 1

            if global_step >= args.warmup_steps and replay.size >= args.batch_size:
                for _ in range(args.updates_per_step):
                    losses.append(agent.train(replay, batch_size=args.batch_size))

        train_costs.append(env.total_cost)
        avg_actor_loss = float(np.nanmean([x["actor_loss"] for x in losses])) if losses else float("nan")
        avg_critic_loss = float(np.nanmean([x["critic_loss"] for x in losses])) if losses else float("nan")
        train_fallback_rate = fallback_count / max(env.H_upper, 1)
        train_teacher_cache_rate = teacher_cache_count / max(env.H_upper, 1)

        eval_cost = float("nan")
        eval_reward = float("nan")
        eval_fallback_rate = float("nan")
        if ep % args.eval_every == 0:
            eval_cost, eval_reward, eval_fallback_rate, eval_env = evaluate_policy(
                agent,
                load_scale=args.load_scale,
                reward_scale=args.reward_scale,
                infeasible_penalty=args.infeasible_penalty,
                mip_gap=args.eval_mip_gap,
                solver_threads=args.solver_threads,
                scenario=args.scenario,
                output_dir=output_dir,
            )
            eval_costs.append(eval_cost)
            if eval_cost < best_eval_cost:
                best_eval_cost = eval_cost
                save_checkpoint(output_dir / "ddpg_two_stage_actor_best.pt", agent.actor, agent)
                save_checkpoint(output_dir / "ddpg_two_stage_critic_best.pt", agent.critic, agent)
                save_dispatch_csv(output_dir / "two_stage_best_dispatch.csv", eval_env)
                plot_energy_flow(output_dir / "best_episode_flow.png", eval_env)

        logs.append(
            {
                "episode": ep,
                "train_reward": float(episode_reward),
                "train_cost": float(env.total_cost),
                "noise_scale": float(noise_scale),
                "train_fallback_rate": float(train_fallback_rate),
                "train_teacher_cache_rate": float(train_teacher_cache_rate),
                "eval_cost": float(eval_cost),
                "eval_reward": float(eval_reward),
                "eval_fallback_rate": float(eval_fallback_rate),
                "avg_actor_loss": float(avg_actor_loss),
                "avg_critic_loss": float(avg_critic_loss),
            }
        )

        if np.isfinite(eval_cost):
            print(
                f"Ep {ep:04d} | train_cost={env.total_cost:10.2f} | eval_cost={eval_cost:10.2f} "
                f"| fallback={train_fallback_rate:5.2%} | noise={noise_scale:.3f}"
            )
        else:
            print(
                f"Ep {ep:04d} | train_cost={env.total_cost:10.2f} | fallback={train_fallback_rate:5.2%} "
                f"| noise={noise_scale:.3f}"
            )

    args_dict = vars(args).copy()
    args_dict["output_dir"] = str(output_dir)
    args_dict["device_resolved"] = device
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(args_dict, f, ensure_ascii=False, indent=2, default=str)

    save_training_log(output_dir / "two_stage_training_log.csv", logs)
    plot_training_curve(output_dir / "two_stage_training_curve.png", train_costs, eval_costs, args.eval_every)
    summarize_experiment_outputs(
        output_dir=output_dir,
        scenario=args.scenario,
        load_scale=args.load_scale,
        case_name=args.case_name or args.scenario,
    )
    write_run_analysis(
        output_dir=output_dir,
        title=args.case_name or args.scenario,
        scenario=args.scenario,
        comparison_note="Use this file as the run-level summary; the case-study scripts add cross-case interpretation.",
    )
    print(f"Training finished. Best eval cost: {best_eval_cost:.2f}")


if __name__ == "__main__":
    train(parse_args())
