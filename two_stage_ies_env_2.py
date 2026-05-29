from __future__ import annotations

"""
双层综合能源系统环境。

核心思路：
1. 强化学习智能体只决定上层 1h 计划功率与备用容量。
2. 每执行一步，环境都会调用一次“剩余时域滚动 Gurobi 模型”，
   用当前动作固定第一个小时的上层目标，再优化后续小时。
3. 环境奖励采用“当前小时真实阶段成本 + 碳交易增量成本”的口径，
   从而让 RL 与参考调度模型尽量共享同一套物理约束与经济解释。

因此，这个环境本质上不是近似仿真器，而是把参考 MILP 包装成了 RL 接口。
"""
# 9维动作空间，two_stage_ies_env动作空间为计划出力，此代码加上上备用和下备用。
from dataclasses import dataclass
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from ies_milp_gurobi import build_model as build_reference_model, build_parameters as build_reference_parameters


SCENARIO_DESCRIPTIONS = {
    "base": "Full integrated energy system.",
    "no_storage": "Disable both electric and hydrogen storage.",
    "no_cc_tank": "Disable carbon-capture rich/poor solvent tank shifting while keeping capture equipment.",
    "no_methanation": "Disable hydrogen-to-gas methanation.",
}


def normalize_scenario_name(scenario: str | None) -> str:
    name = (scenario or "base").strip().lower()
    aliases = {
        "default": "base",
        "full": "base",
        "baseline": "base",
        "none": "base",
    }
    name = aliases.get(name, name)
    if name not in SCENARIO_DESCRIPTIONS:
        valid = ", ".join(sorted(SCENARIO_DESCRIPTIONS))
        raise ValueError(f"Unknown scenario '{scenario}'. Valid scenarios: {valid}.")
    return name


def apply_scenario_overrides(params: dict[str, Any], scenario: str | None) -> dict[str, Any]:
    """Return a copy of params with equipment disabled for the requested case study."""
    params = dict(params)
    name = normalize_scenario_name(scenario)
    params["scenario"] = name

    if name == "no_storage":
        params["P_ch_max"] = 0.0
        params["P_dis_max"] = 0.0
        params["H_ch_max"] = 0.0
        params["H_dis_max"] = 0.0
        params["V_E_min"] = float(params["V_E_init"])
        params["V_E_max"] = float(params["V_E_init"])
        params["V_E_terminal"] = float(params["V_E_init"])
        params["V_H_min"] = float(params["V_H_init"])
        params["V_H_max"] = float(params["V_H_init"])
        params["V_H_terminal"] = float(params["V_H_init"])
    elif name == "no_cc_tank":
        params["V_rich_min"] = float(params["V_rich_init"])
        params["V_rich_max"] = float(params["V_rich_init"])
        params["V_rich_terminal"] = float(params["V_rich_init"])
        params["V_poor_min"] = float(params["V_poor_init"])
        params["V_poor_max"] = float(params["V_poor_init"])
        params["V_poor_terminal"] = float(params["V_poor_init"])
    elif name == "no_methanation":
        params["H_H2G_max"] = 0.0

    return params


def _write_iis_safely(model: gp.Model, output_dir: Path, stem: str) -> Path | None:
    """Compute and write a Gurobi IIS without letting diagnostic I/O abort fallback logic."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.computeIIS()
    candidates = [
        output_dir / f"{stem}.ilp",
        Path(tempfile.gettempdir()) / f"{stem}.ilp",
    ]
    last_error: Exception | None = None
    for path in candidates:
        try:
            model.write(str(path))
            return path
        except gp.GurobiError as exc:
            last_error = exc
    print(f"[warn] unable to write IIS file for {stem}: {last_error}")
    return None


def build_parameters(hours: int = 24, load_scale: float = 1.0) -> dict[str, Any]:
    """
    直接复用参考 Gurobi 模型参数，只在 RL 接口层补充少量特有设定。

    这里保留了与参考模型一致的设备参数、预测数据和成本系数；
    仅新增软终端罚项和 fallback 罚项，以便滚动优化在训练时更稳定。
    """
    params = dict(build_reference_parameters(hours=hours, load_scale=load_scale))
    # Remove commitment decisions from the RL interface: all units stay online and
    # hourly plans stay above their physical minimum outputs.
    params["P_CHP_min_rl"] = float(params["P_CHP_min"])
    params["P_EL_min_rl"] = float(params["P_EL_min"])
    params["P_TP_min_rl"] = float(params["P_TP_min"])
    # Soft terminal tracking keeps hourly MILPs feasible while still guiding storage states.
    params["c_terminal_soft_e"] = 50.0
    params["c_terminal_soft_h"] = 200.0
    params["c_terminal_soft_cc"] = 5000.0
    params["fallback_penalty"] = 2000.0
    return params


@dataclass
class BlockSolveResult:
    """记录单个小时滚动求解后的关键信息，便于环境推进和 teacher cache 复用。"""

    feasible: bool
    status: int
    block_cost: float
    carbon_quota: float
    carbon_actual: float
    upper_target: dict[str, float]
    dispatch: dict[str, list[float]]
    future_targets: list[dict[str, float]] | None = None
    future_dispatch_blocks: list[dict[str, list[float]]] | None = None
    future_carbon_quota: list[float] | None = None
    future_carbon_actual: list[float] | None = None


class TwoStageIESEnv:
    def __init__(
        self,
        load_scale: float = 1.0,
        reward_scale: float = 10000.0,
        infeasible_penalty: float = 50000.0,
        mip_gap: float = 1e-4,
        solver_threads: int = 0,
        scenario: str | None = "base",
        output_dir: str | Path | None = None,
    ) -> None:
        """初始化环境与求解器配置。"""
        self.scenario = normalize_scenario_name(scenario)
        self.params = apply_scenario_overrides(build_parameters(hours=24, load_scale=load_scale), self.scenario)
        self.H_upper = int(self.params["H_upper"])
        self.steps_per_hour = int(self.params["steps_per_hour"])
        self.reward_scale = float(reward_scale)
        self.infeasible_penalty = float(infeasible_penalty)
        self.mip_gap = float(mip_gap)
        self.solver_threads = int(solver_threads)
        self.output_dir = Path(output_dir) if output_dir is not None else Path(".")

        self.action_keys = [
            "P_plan_TP",
            "P_plan_CHP",
            "P_plan_EL",
            "R_up_TP",
            "R_dn_TP",
            "R_up_CHP",
            "R_dn_CHP",
            "R_up_EL",
            "R_dn_EL",
        ]
        self.action_dim = len(self.action_keys)
        # 1 time index + 24-hour lookahead of 6 forecast channels + 11 system-state features.
        self.state_dim = 1 + 6 * self.H_upper + 11
        self.reset()

    def reset(self) -> np.ndarray:
        """重置到第 0 个小时，并恢复储能/碳捕集/上层计划等初值。"""
        p = self.params
        self.h = 0
        self.V_E_prev = float(p["V_E_init"])
        self.V_H_prev = float(p["V_H_init"])
        self.V_rich_prev = float(p["V_rich_init"])
        self.V_poor_prev = float(p["V_poor_init"])

        self.P_plan_TP_prev = max(float(p["P_TP_min_rl"]), float(p["P_plan_TP_init"]))
        self.P_plan_CHP_prev = max(float(p["P_CHP_min_rl"]), float(p["P_plan_CHP_init"]))
        self.P_plan_EL_prev = max(float(p["P_EL_min_rl"]), float(p["P_plan_EL_init"]))
        self.Q_GB_prev = float(p["Q_GB_init"])
        self.H_FC_prev = float(p["H_FC_init"])

        self.carbon_quota_cum = 0.0
        self.carbon_actual_cum = 0.0
        self.carbon_trade_cost = 0.0

        self.last_cost = 0.0
        self.total_cost = 0.0
        self.dispatch_trace = {k: [] for k in self._dispatch_keys()}
        self._teacher_targets: list[dict[str, float]] = []
        self._teacher_dispatch_blocks: list[dict[str, list[float]]] = []
        self._teacher_carbon_quota: list[float] = []
        self._teacher_carbon_actual: list[float] = []
        return self._get_state()

    def _dispatch_keys(self) -> list[str]:
        return [
            "P_buy",
            "G_buy",
            "H_buy",
            "P_ch",
            "P_dis",
            "V_E",
            "H_ch",
            "H_dis",
            "V_H",
            "P_EL",
            "P_cmp",
            "H_tot_EL",
            "H_EL",
            "G_CHP",
            "H_CHP",
            "F_CHP",
            "P_CHP",
            "Q_CHP",
            "C_CHP",
            "G_GB",
            "Q_GB",
            "C_GB",
            "H_FC",
            "P_FC",
            "Q_FC",
            "H_H2G",
            "G_H2G",
            "C_H2G",
            "P_tot_TP",
            "C_tot_TP",
            "C_abs_CC",
            "C_S",
            "C_reg_CC",
            "C_CC",
            "P_CC",
            "P_TP",
            "C_TP",
            "v_rich",
            "v_poor",
            "V_rich",
            "V_poor",
            "H_re",
            "P_re",
            "P_util_WT",
            "P_util_PV",
            "P_curt_WT",
            "P_curt_PV",
        ]

    def _get_state(self) -> np.ndarray:
        """
        组装 RL 状态：
        1. 当前小时索引；
        2. 从当前时刻起 24h 的负荷/可再生/电价前瞻；
        3. 储能、碳捕集液位、上一步计划值、碳缺口和上一时段成本。
        """
        if self.h >= self.H_upper:
            return np.zeros(self.state_dim, dtype=np.float32)

        p = self.params
        carbon_gap = self.carbon_actual_cum - self.carbon_quota_cum
        future_features: list[float] = []
        for offset in range(self.H_upper):
            hour = self.h + offset
            if hour >= self.H_upper:
                future_features.extend([0.0] * 6)
                continue
            k0 = hour * self.steps_per_hour
            k1 = (hour + 1) * self.steps_per_hour
            future_features.extend(
                [
                    np.mean(p["p_load"][k0:k1]) / 1500.0,
                    np.mean(p["q_load"][k0:k1]) / 1500.0,
                    np.mean(p["h_load"][k0:k1]) / 1500.0,
                    np.mean(p["wt_pred"][k0:k1]) / 1200.0,
                    np.mean(p["pv_pred"][k0:k1]) / 2500.0,
                    np.mean(p["c_e_buy"][k0:k1]) / 1.5,
                ]
            )

        return np.array(
            [
                self.h / max(self.H_upper - 1, 1),
                *future_features,
                self.V_E_prev / float(p["V_E_max"]),
                self.V_H_prev / float(p["V_H_max"]),
                self.V_rich_prev / float(p["V_rich_max"]),
                self.V_poor_prev / float(p["V_poor_max"]),
                self.P_plan_TP_prev / float(p["P_TP_max"]),
                self.P_plan_CHP_prev / float(p["P_CHP_max"]),
                self.P_plan_EL_prev / float(p["P_EL_max"]),
                self.Q_GB_prev / float(p["Q_GB_max"]),
                self.H_FC_prev / float(p["H_FC_max"]),
                carbon_gap / max(4.0 * float(p["carbon_d"]), 1.0),
                self.last_cost / self.reward_scale,
            ],
            dtype=np.float32,
        )

    def _plan_min(self, key: str) -> float:
        p = self.params
        if key == "TP":
            return float(p["P_TP_min_rl"])
        if key == "CHP":
            return float(p["P_CHP_min_rl"])
        if key == "EL":
            return float(p["P_EL_min_rl"])
        raise KeyError(key)

    def _project_continuous_output(
        self,
        key: str,
        raw: float,
        prev: float,
        p_max: float,
        ramp_up: float,
        ramp_dn: float,
    ) -> float:
        """把 actor 输出的 [-1, 1] 连续动作映射到满足爬坡与上下界的计划功率。"""
        raw = float(np.clip(raw, -1.0, 1.0))
        p_min = self._plan_min(key)
        plan_lo = max(p_min, prev - ramp_dn)
        plan_hi = min(p_max, prev + ramp_up)
        if plan_hi < plan_lo:
            plan_hi = plan_lo
        alpha = 0.5 * (raw + 1.0)
        return float(plan_lo + alpha * (plan_hi - plan_lo))

    def _current_hour_heat_feasible_chp_band(self) -> tuple[float, float]:
        """
        根据当小时热负荷、GB/FC 爬坡能力，反推出 CHP 计划功率可行区间。

        这是 RL 接口层最重要的“动作修复”依据之一，用来减少明显不可行动作。
        """
        p = self.params
        k0 = self.h * self.steps_per_hour
        heat_per_power = float(p["eta_Q_CHP"]) / max(float(p["eta_E_CHP"]), 1e-6)

        ramp_gb_dn = float(p["dQ_GB_min"]) * float(p["dt"])
        ramp_gb_up = float(p["dQ_GB_max"]) * float(p["dt"])
        ramp_fc_dn = float(p["dH_FC_min"]) * float(p["dt"])
        ramp_fc_up = float(p["dH_FC_max"]) * float(p["dt"])

        required_chp_min = float(self._plan_min("CHP"))
        allowed_chp_max = float(p["P_CHP_max"])

        for t in range(self.steps_per_hour):
            q_load = float(p["q_load"][k0 + t])

            q_gb_min = float(np.clip(self.Q_GB_prev + (t + 1) * ramp_gb_dn, 0.0, float(p["Q_GB_max"])))
            q_gb_max = float(np.clip(self.Q_GB_prev + (t + 1) * ramp_gb_up, 0.0, float(p["Q_GB_max"])))

            h_fc_min = float(np.clip(self.H_FC_prev + (t + 1) * ramp_fc_dn, 0.0, float(p["H_FC_max"])))
            h_fc_max = float(np.clip(self.H_FC_prev + (t + 1) * ramp_fc_up, 0.0, float(p["H_FC_max"])))
            q_fc_min = float(p["eta_Q_FC"]) * h_fc_min
            q_fc_max = float(p["eta_Q_FC"]) * h_fc_max

            required_chp_min = max(required_chp_min, (q_load - q_gb_max - q_fc_max) / heat_per_power)
            allowed_chp_max = min(allowed_chp_max, (q_load - q_gb_min - q_fc_min) / heat_per_power)

        return float(required_chp_min), float(allowed_chp_max)

    def _repair_chp_target_for_heat(self, target: dict[str, float]) -> tuple[dict[str, float], bool]:
        """对 CHP 的计划值和上下备用做热平衡可行性修复。"""
        p = self.params
        repaired = dict(target)

        plan = float(repaired["P_plan_CHP"])
        r_up = float(repaired["R_up_CHP"])
        r_dn = float(repaired["R_dn_CHP"])

        p_min = float(self._plan_min("CHP"))
        p_max = float(p["P_CHP_max"])
        ramp_lo = max(p_min, self.P_plan_CHP_prev - float(p["dP_CHP_dn_1h"]))
        ramp_hi = min(p_max, self.P_plan_CHP_prev + float(p["dP_CHP_up_1h"]))

        required_chp_min, allowed_chp_max = self._current_hour_heat_feasible_chp_band()
        feasible_plan_lo = max(ramp_lo, required_chp_min - float(p["R_up_CHP_max"]))
        feasible_plan_hi = min(ramp_hi, allowed_chp_max + float(p["R_dn_CHP_max"]))

        if feasible_plan_lo <= feasible_plan_hi:
            plan = float(np.clip(plan, feasible_plan_lo, feasible_plan_hi))
        else:
            # When the hourly heat band is empty, choose the least-aggressive plan and
            # stretch reserves toward the feasible side to avoid immediate infeasibility.
            center = 0.5 * (required_chp_min + allowed_chp_max)
            plan = float(np.clip(center, ramp_lo, ramp_hi))

        r_dn_cap = min(float(p["R_dn_CHP_max"]), max(plan - p_min, 0.0))
        r_up_cap = min(float(p["R_up_CHP_max"]), max(p_max - plan, 0.0))

        r_dn = float(np.clip(r_dn, 0.0, r_dn_cap))
        r_up = float(np.clip(r_up, 0.0, r_up_cap))

        if feasible_plan_lo <= feasible_plan_hi:
            r_dn = max(r_dn, min(r_dn_cap, max(plan - allowed_chp_max, 0.0)))
            r_up = max(r_up, min(r_up_cap, max(required_chp_min - plan, 0.0)))
        else:
            if plan > allowed_chp_max:
                r_dn = r_dn_cap
            if plan < required_chp_min:
                r_up = r_up_cap

        repaired["P_plan_CHP"] = float(plan)
        repaired["R_up_CHP"] = float(r_up)
        repaired["R_dn_CHP"] = float(r_dn)

        changed = any(abs(float(repaired[k]) - float(target[k])) > 1e-6 for k in ("P_plan_CHP", "R_up_CHP", "R_dn_CHP"))
        return repaired, changed

    def _project_action(self, action: np.ndarray) -> dict[str, float]:
        """
        把 agent 输出的 9 维归一化动作，解码成上层目标：
        - 3 个计划功率；
        - 6 个上下备用容量。
        """
        p = self.params
        x = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        p_plan_tp = self._project_continuous_output(
            "TP",
            x[0],
            self.P_plan_TP_prev,
            float(p["P_TP_max"]),
            float(p["dP_TP_up_1h"]),
            float(p["dP_TP_dn_1h"]),
        )
        p_plan_chp = self._project_continuous_output(
            "CHP",
            x[1],
            self.P_plan_CHP_prev,
            float(p["P_CHP_max"]),
            float(p["dP_CHP_up_1h"]),
            float(p["dP_CHP_dn_1h"]),
        )
        p_plan_el = self._project_continuous_output(
            "EL",
            x[2],
            self.P_plan_EL_prev,
            float(p["P_EL_max"]),
            float(p["dP_EL_up_1h"]),
            float(p["dP_EL_dn_1h"]),
        )

        def decode_reserve(raw_val: float, cap: float) -> float:
            if cap <= 1e-9:
                return 0.0
            return float(0.5 * (float(raw_val) + 1.0) * cap)

        r_up_tp = decode_reserve(x[3], min(float(p["R_up_TP_max"]), float(p["P_TP_max"]) - p_plan_tp))
        r_dn_tp = decode_reserve(x[4], min(float(p["R_dn_TP_max"]), p_plan_tp - self._plan_min("TP")))
        r_up_chp = decode_reserve(x[5], min(float(p["R_up_CHP_max"]), float(p["P_CHP_max"]) - p_plan_chp))
        r_dn_chp = decode_reserve(x[6], min(float(p["R_dn_CHP_max"]), p_plan_chp - self._plan_min("CHP")))
        r_up_el = decode_reserve(x[7], min(float(p["R_up_EL_max"]), float(p["P_EL_max"]) - p_plan_el))
        r_dn_el = decode_reserve(x[8], min(float(p["R_dn_EL_max"]), p_plan_el - self._plan_min("EL")))

        target = {
            "P_plan_TP": float(p_plan_tp),
            "P_plan_CHP": float(p_plan_chp),
            "P_plan_EL": float(p_plan_el),
            "R_up_TP": float(r_up_tp),
            "R_dn_TP": float(r_dn_tp),
            "R_up_CHP": float(r_up_chp),
            "R_dn_CHP": float(r_dn_chp),
            "R_up_EL": float(r_up_el),
            "R_dn_EL": float(r_dn_el),
        }
        target, _ = self._repair_chp_target_for_heat(target)
        return target

    def _encode_actual_action(self, target: dict[str, float]) -> np.ndarray:
        """
        把最终实际执行的上层目标重新编码回 [-1, 1]。

        这样当环境对动作做了 repair / fallback 后，回放池里仍能存入
        “真正生效的动作”，减轻策略学习的标签噪声。
        """
        p = self.params

        def encode_plan(key: str, val: float, prev: float, p_max: float, ramp_up: float, ramp_dn: float) -> float:
            p_min = self._plan_min(key)
            plan_lo = max(p_min, prev - ramp_dn)
            plan_hi = min(p_max, prev + ramp_up)
            if plan_hi <= plan_lo + 1e-9:
                return 0.0
            alpha = (float(val) - plan_lo) / (plan_hi - plan_lo)
            return float(np.clip(2.0 * alpha - 1.0, -1.0, 1.0))

        def encode_reserve(val: float, cap: float) -> float:
            if cap <= 1e-9:
                return 0.0
            return float(np.clip(2.0 * float(val) / cap - 1.0, -1.0, 1.0))

        return np.array(
            [
                encode_plan("TP", target["P_plan_TP"], self.P_plan_TP_prev, float(p["P_TP_max"]), float(p["dP_TP_up_1h"]), float(p["dP_TP_dn_1h"])),
                encode_plan("CHP", target["P_plan_CHP"], self.P_plan_CHP_prev, float(p["P_CHP_max"]), float(p["dP_CHP_up_1h"]), float(p["dP_CHP_dn_1h"])),
                encode_plan("EL", target["P_plan_EL"], self.P_plan_EL_prev, float(p["P_EL_max"]), float(p["dP_EL_up_1h"]), float(p["dP_EL_dn_1h"])),
                encode_reserve(target["R_up_TP"], min(float(p["R_up_TP_max"]), float(p["P_TP_max"]) - float(target["P_plan_TP"]))),
                encode_reserve(target["R_dn_TP"], min(float(p["R_dn_TP_max"]), float(target["P_plan_TP"]) - self._plan_min("TP"))),
                encode_reserve(target["R_up_CHP"], min(float(p["R_up_CHP_max"]), float(p["P_CHP_max"]) - float(target["P_plan_CHP"]))),
                encode_reserve(target["R_dn_CHP"], min(float(p["R_dn_CHP_max"]), float(target["P_plan_CHP"]) - self._plan_min("CHP"))),
                encode_reserve(target["R_up_EL"], min(float(p["R_up_EL_max"]), float(p["P_EL_max"]) - float(target["P_plan_EL"]))),
                encode_reserve(target["R_dn_EL"], min(float(p["R_dn_EL_max"]), float(target["P_plan_EL"]) - self._plan_min("EL"))),
            ],
            dtype=np.float32,
        )

    def _carbon_trade_cost(self, delta_c: float) -> float:
        """按照参考模型中的分段线性规则，计算累计碳缺口对应的交易成本。"""
        d = float(self.params["carbon_d"])
        alpha = float(self.params["carbon_alpha"])
        c_ini = float(self.params["carbon_c_ini"])
        carbon_m = float(self.params.get("carbon_trade_bound", self.params["M"]))
        xs = np.array(
            [-carbon_m, -d, d, 2.0 * d, 3.0 * d, 4.0 * d, carbon_m],
            dtype=np.float64,
        )
        ys = np.array(
            [
                -carbon_m,
                -c_ini * d,
                c_ini * d,
                c_ini * d * (2.0 + alpha),
                c_ini * d * (3.0 + 3.0 * alpha),
                c_ini * d * (4.0 + 6.0 * alpha),
                carbon_m,
            ],
            dtype=np.float64,
        )
        if delta_c <= xs[0]:
            return float(ys[0])
        if delta_c >= xs[-1]:
            return float(ys[-1])
        return float(np.interp(delta_c, xs, ys))

    def _build_remaining_horizon_params(self) -> dict[str, Any]:
        """
        构造“从当前小时到终点”的滚动优化参数。

        每走一步都会把初始储能、上一小时计划值、累计碳缺口等状态
        回写进参考模型，保证 RL 与 Gurobi 使用的是同一个系统状态。
        """
        full = self.params
        hour0 = self.h
        step0 = self.h * self.steps_per_hour
        remaining_hours = self.H_upper - self.h
        remaining_steps = remaining_hours * self.steps_per_hour

        params = dict(full)
        params["T"] = remaining_hours
        params["H_upper"] = remaining_hours
        params["K_lower"] = remaining_steps
        params["carbon_gap_init"] = self.carbon_actual_cum - self.carbon_quota_cum
        params["mip_gap"] = self.mip_gap
        params["output_flag"] = 0

        hourly_keys = [
            "p_load_hourly",
            "q_load_hourly",
            "h_load_hourly",
            "wt_pred_hourly",
            "pv_pred_hourly",
            "c_e_buy_hourly",
            "c_e_sell_hourly",
        ]
        for key in hourly_keys:
            if key in params:
                params[key] = list(full[key][hour0 : hour0 + remaining_hours])

        step_keys = [
            "p_load",
            "q_load",
            "h_load",
            "wt_pred",
            "pv_pred",
            "c_e_buy",
            "c_e_sell",
            "c_g_buy",
            "c_h_buy",
        ]
        for key in step_keys:
            if key in params:
                params[key] = list(full[key][step0 : step0 + remaining_steps])

        params["V_E_init"] = float(self.V_E_prev)
        params["V_H_init"] = float(self.V_H_prev)
        params["V_rich_init"] = float(self.V_rich_prev)
        params["V_poor_init"] = float(self.V_poor_prev)
        params["P_plan_TP_init"] = float(self.P_plan_TP_prev)
        params["P_plan_CHP_init"] = float(self.P_plan_CHP_prev)
        params["P_plan_EL_init"] = float(self.P_plan_EL_prev)
        params["Y_TP_init"] = 1.0
        params["Y_CHP_init"] = 1.0
        params["Y_EL_init"] = 1.0
        params["Q_GB_init"] = float(self.Q_GB_prev)
        params["H_FC_init"] = float(self.H_FC_prev)

        # No commitment decisions: all units stay online across the remaining horizon.
        return params

    def _set_teacher_cache(self, res: BlockSolveResult) -> None:
        """缓存当前滚动优化得到的后续小时解，供下个时刻快速 fallback。"""
        future_targets = res.future_targets or []
        future_dispatch_blocks = res.future_dispatch_blocks or []
        future_carbon_quota = res.future_carbon_quota or []
        future_carbon_actual = res.future_carbon_actual or []
        if len(future_targets) <= 1:
            self._teacher_targets = []
            self._teacher_dispatch_blocks = []
            self._teacher_carbon_quota = []
            self._teacher_carbon_actual = []
            return
        self._teacher_targets = [dict(x) for x in future_targets[1:]]
        self._teacher_dispatch_blocks = [{k: list(v) for k, v in block.items()} for block in future_dispatch_blocks[1:]]
        self._teacher_carbon_quota = [float(x) for x in future_carbon_quota[1:]]
        self._teacher_carbon_actual = [float(x) for x in future_carbon_actual[1:]]

    def _teacher_result_from_cache(self) -> BlockSolveResult | None:
        """如果上一轮已经算过完整剩余时域，可直接复用下一小时结果。"""
        if not self._teacher_targets or not self._teacher_dispatch_blocks:
            return None
        return BlockSolveResult(
            feasible=True,
            status=int(GRB.OPTIMAL),
            block_cost=float(self._hour_dispatch_cost(self._teacher_targets[0], self._teacher_dispatch_blocks[0], k0=self.h * self.steps_per_hour)),
            carbon_quota=float(self._teacher_carbon_quota[0]),
            carbon_actual=float(self._teacher_carbon_actual[0]),
            upper_target=dict(self._teacher_targets[0]),
            dispatch={k: list(v) for k, v in self._teacher_dispatch_blocks[0].items()},
            future_targets=[dict(x) for x in self._teacher_targets],
            future_dispatch_blocks=[{k: list(v) for k, v in block.items()} for block in self._teacher_dispatch_blocks],
            future_carbon_quota=[float(x) for x in self._teacher_carbon_quota],
            future_carbon_actual=[float(x) for x in self._teacher_carbon_actual],
        )

    def _hour_dispatch_cost(self, target: dict[str, float], dispatch: dict[str, list[float]], k0: int) -> float:
        """
        计算单小时真实阶段成本。

        注意这里故意不把整段未来软终端罚项塞进来，保持 reward 更接近
        “当前动作在本小时产生的实际经济后果”。
        碳交易成本则在 `step` 中按累计缺口增量单独结算。
        """
        p = self.params
        dt = float(p["dt"])
        steps = range(self.steps_per_hour)

        e_plan = (
            float(p["c_plan_TP"]) * float(target["P_plan_TP"])
            + float(p["c_plan_CHP"]) * float(target["P_plan_CHP"])
            + float(p["c_plan_EL"]) * float(target["P_plan_EL"])
        )
        e_reserve = (
            float(p["c_res_up_TP"]) * float(target["R_up_TP"])
            + float(p["c_res_dn_TP"]) * float(target["R_dn_TP"])
            + float(p["c_res_up_CHP"]) * float(target["R_up_CHP"])
            + float(p["c_res_dn_CHP"]) * float(target["R_dn_CHP"])
            + float(p["c_res_up_EL"]) * float(target["R_up_EL"])
            + float(p["c_res_dn_EL"]) * float(target["R_dn_EL"])
        )
        e_buy = sum(
            dt
            * (
                float(p["c_e_buy"][k0 + t]) * dispatch["P_buy"][t]
                + float(p["c_g_buy"][k0 + t]) * dispatch["G_buy"][t]
                + float(p["c_h_buy"][k0 + t]) * dispatch["H_buy"][t]
            )
            for t in steps
        )
        e_opr = sum(
            dt
            * (
                float(p["c_om_WT"]) * float(p["wt_pred"][k0 + t])
                + float(p["c_om_PV"]) * float(p["pv_pred"][k0 + t])
                + float(p["c_om_CHP"]) * dispatch["P_CHP"][t]
                + float(p["c_om_GB"]) * dispatch["Q_GB"][t]
                + float(p["c_om_EL"]) * dispatch["P_EL"][t]
                + float(p["c_om_FC"]) * dispatch["P_FC"][t]
                + float(p["c_ch"]) * dispatch["P_ch"][t]
                + float(p["c_dis"]) * dispatch["P_dis"][t]
                + float(p["c_H_ch"]) * dispatch["H_ch"][t]
                + float(p["c_H_dis"]) * dispatch["H_dis"][t]
                + float(p["c_re"]) * dispatch["P_re"][t]
            )
            for t in steps
        )
        e_curt = sum(dt * float(p["c_curt"]) * (dispatch["P_curt_WT"][t] + dispatch["P_curt_PV"][t]) for t in steps)
        e_coal = sum(dt * float(p["c_coal"]) * dispatch["P_tot_TP"][t] for t in steps)
        e_cc = sum(dt * float(p["c_cc"]) * dispatch["C_CC"][t] for t in steps)
        return float(e_plan + e_reserve + e_buy + e_opr + e_curt + e_coal + e_cc)

    def _solve_remaining_horizon_milp(self, target: dict[str, float] | None, optimize_upper: bool = False) -> BlockSolveResult:
        """
        用参考 Gurobi 模型求解从当前时刻到末端的滚动优化问题。

        - `optimize_upper=False`：固定当前小时 RL 给出的上层目标；
        - `optimize_upper=True`：把当前小时也交给 Gurobi 作为 teacher/oracle。
        """
        params = self._build_remaining_horizon_params()
        model, handles = build_reference_model(params, include_balance_constraints=True)
        model.Params.OutputFlag = 0
        if self.solver_threads > 0:
            model.Params.Threads = self.solver_threads

        step_vars = handles["vars_hourly"]
        last = int(params["K_lower"]) - 1
        soft_terminal_penalty = gp.LinExpr()
        model.update()

        def soften_terminal(name: str, var: gp.Var, target_value: float, penalty_coeff: float) -> None:
            # 把参考模型中的硬终端条件改成软约束，降低滚动时域训练中的不可行概率。
            nonlocal soft_terminal_penalty
            constr = model.getConstrByName(name)
            if constr is not None:
                model.remove(constr)
            slack_lb = model.addVar(lb=0.0, name=f"{name}_slack_lb")
            slack_ub = model.addVar(lb=0.0, name=f"{name}_slack_ub")
            model.addConstr(var >= target_value - slack_lb, name=f"{name}_soft_lb")
            model.addConstr(var <= target_value + slack_ub, name=f"{name}_soft_ub")
            soft_terminal_penalty += penalty_coeff * (slack_lb + slack_ub)

        soften_terminal("esto_terminal", step_vars["V_E"][last], float(params["V_E_terminal"]), float(params["c_terminal_soft_e"]))
        soften_terminal("hsto_terminal", step_vars["V_H"][last], float(params["V_H_terminal"]), float(params["c_terminal_soft_h"]))
        soften_terminal("cc_vrich_terminal", step_vars["V_rich"][last], float(params["V_rich_terminal"]), float(params["c_terminal_soft_cc"]))
        soften_terminal("cc_vpoor_terminal", step_vars["V_poor"][last], float(params["V_poor_terminal"]), float(params["c_terminal_soft_cc"]))
        model.update()
        model.setObjective(model.getObjective() + soft_terminal_penalty, GRB.MINIMIZE)

        upper_vars = handles["vars_upper"]
        if not optimize_upper:
            assert target is not None
            for key in self.action_keys:
                model.addConstr(upper_vars[key][0] == float(target[key]), name=f"fix_{key}_0")

        model.optimize()
        if model.Status == GRB.INF_OR_UNBD:
            model.Params.DualReductions = 0
            model.optimize()

        if model.Status == GRB.INFEASIBLE:
            _write_iis_safely(model, self.output_dir, f"infeasible_block_h{self.h}")
            return BlockSolveResult(
                feasible=False,
                status=int(model.Status),
                block_cost=self.infeasible_penalty,
                carbon_quota=0.0,
                carbon_actual=0.0,
                upper_target={},
                dispatch={},
            )
        if model.Status not in {GRB.OPTIMAL, GRB.SUBOPTIMAL}:
            return BlockSolveResult(
                feasible=False,
                status=int(model.Status),
                block_cost=self.infeasible_penalty,
                carbon_quota=0.0,
                carbon_actual=0.0,
                upper_target={},
                dispatch={},
            )

        steps = range(self.steps_per_hour)
        remaining_hours = int(params["H_upper"])

        def vals(name: str) -> list[float]:
            return [float(step_vars[name][t].X) for t in steps]

        solved_target = {
            key: float(upper_vars[key][0].X if optimize_upper else target[key])
            for key in self.action_keys
        }
        dispatch = {key: vals(key) for key in self._dispatch_keys()}
        future_targets = [
            {key: float(upper_vars[key][hour].X) for key in self.action_keys}
            for hour in range(remaining_hours)
        ]
        future_dispatch_blocks = []
        future_carbon_quota = []
        future_carbon_actual = []
        for hour in range(remaining_hours):
            k_start = hour * self.steps_per_hour
            k_end = k_start + self.steps_per_hour
            block = {
                key: [float(step_vars[key][k].X) for k in range(k_start, k_end)]
                for key in self._dispatch_keys()
            }
            future_dispatch_blocks.append(block)
            future_carbon_quota.append(
                float(
                    params["dt"]
                    * sum(
                        float(params["chi_E_coal"]) * step_vars["P_TP"][k].X
                        + float(params["chi_E_gas"]) * float(params["eta_E_CHP"]) * step_vars["G_CHP"][k].X
                        + float(params["chi_Q_gas"]) * float(params["eta_Q_CHP"]) * step_vars["G_CHP"][k].X
                        for k in range(k_start, k_end)
                    )
                )
            )
            future_carbon_actual.append(
                float(
                    params["dt"]
                    * sum(
                        step_vars["C_CHP"][k].X
                        + step_vars["C_GB"][k].X
                        + step_vars["C_TP"][k].X
                        - step_vars["C_H2G"][k].X
                        for k in range(k_start, k_end)
                    )
                )
            )

        carbon_quota = float(
            params["dt"]
            * sum(
                float(params["chi_E_coal"]) * step_vars["P_TP"][t].X
                + float(params["chi_E_gas"]) * float(params["eta_E_CHP"]) * step_vars["G_CHP"][t].X
                + float(params["chi_Q_gas"]) * float(params["eta_Q_CHP"]) * step_vars["G_CHP"][t].X
                for t in steps
            )
        )
        carbon_actual = float(
            params["dt"]
            * sum(
                step_vars["C_CHP"][t].X + step_vars["C_GB"][t].X + step_vars["C_TP"][t].X - step_vars["C_H2G"][t].X
                for t in steps
            )
        )
        block_cost = self._hour_dispatch_cost(solved_target, dispatch, k0=self.h * self.steps_per_hour)

        return BlockSolveResult(
            feasible=True,
            status=int(model.Status),
            block_cost=float(block_cost),
            carbon_quota=carbon_quota,
            carbon_actual=carbon_actual,
            upper_target=solved_target,
            dispatch=dispatch,
            future_targets=future_targets,
            future_dispatch_blocks=future_dispatch_blocks,
            future_carbon_quota=future_carbon_quota,
            future_carbon_actual=future_carbon_actual,
        )

    def _solve_hour_milp(self, target: dict[str, float] | None, optimize_upper: bool = False) -> BlockSolveResult:
        """
        单小时近视求解器，主要用于诊断。

        与主流程不同，这里只看当前 1 小时，因此结果不一定和“完整剩余时域滚动优化”
        完全一致。主训练 / 评估流程默认使用 `_solve_remaining_horizon_milp`。
        """
        p = self.params
        dt = float(p["dt"])
        steps = range(self.steps_per_hour)
        k0 = self.h * self.steps_per_hour

        m = gp.Model("two_stage_hour_block")
        m.Params.OutputFlag = 0
        soft_terminal_penalty = gp.LinExpr()

        def add_soft_band(var: gp.Var, lb: float, ub: float, name: str, penalty_coeff: float) -> None:
            nonlocal soft_terminal_penalty
            slack_lb = m.addVar(lb=0.0, name=f"{name}_slack_lb")
            slack_ub = m.addVar(lb=0.0, name=f"{name}_slack_ub")
            m.addConstr(var >= lb - slack_lb, name=f"{name}_lb")
            m.addConstr(var <= ub + slack_ub, name=f"{name}_ub")
            soft_terminal_penalty += penalty_coeff * (slack_lb + slack_ub)

        def add_upper_vars(unit: str, prev_plan: float, p_max: float, ramp_up: float, ramp_dn: float, r_up_max: float, r_dn_max: float):
            p_min = self._plan_min(unit)
            plan_lo = max(p_min, prev_plan - ramp_dn)
            plan_hi = min(p_max, prev_plan + ramp_up)
            if plan_hi < plan_lo:
                plan_hi = plan_lo
            plan = m.addVar(lb=plan_lo, ub=plan_hi, name=f"P_plan_{unit}")
            r_up = m.addVar(lb=0.0, ub=r_up_max, name=f"R_up_{unit}")
            r_dn = m.addVar(lb=0.0, ub=r_dn_max, name=f"R_dn_{unit}")
            m.addConstr(plan - r_dn >= p_min, name=f"plan_{unit.lower()}_lb")
            m.addConstr(plan + r_up <= p_max, name=f"plan_{unit.lower()}_ub")
            return plan, r_up, r_dn

        if optimize_upper:
            P_plan_TP, R_up_TP, R_dn_TP = add_upper_vars(
                "TP",
                self.P_plan_TP_prev,
                float(p["P_TP_max"]),
                float(p["dP_TP_up_1h"]),
                float(p["dP_TP_dn_1h"]),
                float(p["R_up_TP_max"]),
                float(p["R_dn_TP_max"]),
            )
            P_plan_CHP, R_up_CHP, R_dn_CHP = add_upper_vars(
                "CHP",
                self.P_plan_CHP_prev,
                float(p["P_CHP_max"]),
                float(p["dP_CHP_up_1h"]),
                float(p["dP_CHP_dn_1h"]),
                float(p["R_up_CHP_max"]),
                float(p["R_dn_CHP_max"]),
            )
            P_plan_EL, R_up_EL, R_dn_EL = add_upper_vars(
                "EL",
                self.P_plan_EL_prev,
                float(p["P_EL_max"]),
                float(p["dP_EL_up_1h"]),
                float(p["dP_EL_dn_1h"]),
                float(p["R_up_EL_max"]),
                float(p["R_dn_EL_max"]),
            )
        else:
            assert target is not None
            P_plan_TP = float(target["P_plan_TP"])
            P_plan_CHP = float(target["P_plan_CHP"])
            P_plan_EL = float(target["P_plan_EL"])
            R_up_TP = float(target["R_up_TP"])
            R_dn_TP = float(target["R_dn_TP"])
            R_up_CHP = float(target["R_up_CHP"])
            R_dn_CHP = float(target["R_dn_CHP"])
            R_up_EL = float(target["R_up_EL"])
            R_dn_EL = float(target["R_dn_EL"])

        P_curt_WT = m.addVars(steps, lb=0.0, name="P_curt_WT")
        P_util_WT = m.addVars(steps, lb=0.0, name="P_util_WT")
        P_curt_PV = m.addVars(steps, lb=0.0, name="P_curt_PV")
        P_util_PV = m.addVars(steps, lb=0.0, name="P_util_PV")

        P_buy = m.addVars(steps, lb=0.0, name="P_buy")
        G_buy = m.addVars(steps, lb=0.0, name="G_buy")
        H_buy = m.addVars(steps, lb=0.0, name="H_buy")

        P_ch = m.addVars(steps, lb=0.0, ub=float(p["P_ch_max"]), name="P_ch")
        P_dis = m.addVars(steps, lb=0.0, ub=float(p["P_dis_max"]), name="P_dis")
        V_E = m.addVars(steps, lb=float(p["V_E_min"]), ub=float(p["V_E_max"]), name="V_E")

        H_ch = m.addVars(steps, lb=0.0, ub=float(p["H_ch_max"]), name="H_ch")
        H_dis = m.addVars(steps, lb=0.0, ub=float(p["H_dis_max"]), name="H_dis")
        V_H = m.addVars(steps, lb=float(p["V_H_min"]), ub=float(p["V_H_max"]), name="V_H")

        H_tot_EL = m.addVars(steps, lb=0.0, name="H_tot_EL")
        H_EL = m.addVars(steps, lb=0.0, name="H_EL")
        P_EL = m.addVars(steps, lb=0.0, ub=float(p["P_EL_max"]), name="P_EL")
        P_cmp = m.addVars(steps, lb=0.0, name="P_cmp")

        G_CHP = m.addVars(steps, lb=0.0, name="G_CHP")
        H_CHP = m.addVars(steps, lb=0.0, name="H_CHP")
        F_CHP = m.addVars(steps, lb=0.0, name="F_CHP")
        P_CHP = m.addVars(steps, lb=0.0, ub=float(p["P_CHP_max"]), name="P_CHP")
        Q_CHP = m.addVars(steps, lb=0.0, name="Q_CHP")
        C_CHP = m.addVars(steps, lb=0.0, name="C_CHP")

        G_GB = m.addVars(steps, lb=0.0, name="G_GB")
        Q_GB = m.addVars(steps, lb=0.0, ub=float(p["Q_GB_max"]), name="Q_GB")
        C_GB = m.addVars(steps, lb=0.0, name="C_GB")

        H_FC = m.addVars(steps, lb=0.0, ub=float(p["H_FC_max"]), name="H_FC")
        P_FC = m.addVars(steps, lb=0.0, name="P_FC")
        Q_FC = m.addVars(steps, lb=0.0, name="Q_FC")

        H_H2G = m.addVars(steps, lb=0.0, ub=float(p["H_H2G_max"]), name="H_H2G")
        G_H2G = m.addVars(steps, lb=0.0, name="G_H2G")
        C_H2G = m.addVars(steps, lb=0.0, name="C_H2G")

        P_tot_TP = m.addVars(steps, lb=0.0, ub=float(p["P_TP_max"]), name="P_tot_TP")
        C_tot_TP = m.addVars(steps, lb=0.0, name="C_tot_TP")
        C_abs_CC = m.addVars(steps, lb=0.0, name="C_abs_CC")
        C_S = m.addVars(steps, lb=-GRB.INFINITY, name="C_S")
        C_reg_CC = m.addVars(steps, lb=0.0, name="C_reg_CC")
        C_CC = m.addVars(steps, lb=0.0, name="C_CC")
        P_CC = m.addVars(steps, lb=0.0, name="P_CC")
        P_TP = m.addVars(steps, lb=-GRB.INFINITY, name="P_TP")
        C_TP = m.addVars(steps, lb=0.0, name="C_TP")

        v_rich = m.addVars(steps, lb=-GRB.INFINITY, name="v_rich")
        v_poor = m.addVars(steps, lb=-GRB.INFINITY, name="v_poor")
        V_rich = m.addVars(steps, lb=float(p["V_rich_min"]), ub=float(p["V_rich_max"]), name="V_rich")
        V_poor = m.addVars(steps, lb=float(p["V_poor_min"]), ub=float(p["V_poor_max"]), name="V_poor")

        H_re = m.addVars(steps, lb=0.0, name="H_re")
        P_re = m.addVars(steps, lb=0.0, name="P_re")

        for t in steps:
            g = k0 + t

            m.addConstr(P_curt_WT[t] + P_util_WT[t] == float(p["wt_pred"][g]), name=f"ren_wt_{g}")
            m.addConstr(P_curt_PV[t] + P_util_PV[t] == float(p["pv_pred"][g]), name=f"ren_pv_{g}")
            m.addConstr(P_buy[t] <= float(p["M_E"]), name=f"mutex_e_buy_{g}")
            m.addConstr(G_buy[t] <= float(p["M_G"]), name=f"mutex_g_buy_{g}")
            m.addConstr(H_buy[t] <= float(p["M_H"]), name=f"mutex_h_buy_{g}")

            # EL + compressor
            m.addConstr(P_EL[t] >= P_plan_EL - R_dn_EL, name=f"el_real_lb_{g}")
            m.addConstr(P_EL[t] <= P_plan_EL + R_up_EL, name=f"el_real_ub_{g}")
            m.addConstr(P_EL[t] == H_tot_EL[t] / float(p["eta_EL"]), name=f"el_power_{g}")
            m.addConstr(P_cmp[t] == H_tot_EL[t] * float(p["eta_cmp"]), name=f"el_cmp_{g}")
            m.addConstr(H_EL[t] == H_tot_EL[t] * (1.0 - float(p["eta_loss_cmp"])), name=f"el_h2_{g}")

            # CHP
            m.addConstr(P_CHP[t] >= P_plan_CHP - R_dn_CHP, name=f"chp_real_lb_{g}")
            m.addConstr(P_CHP[t] <= P_plan_CHP + R_up_CHP, name=f"chp_real_ub_{g}")
            m.addConstr(F_CHP[t] == G_CHP[t] + H_CHP[t], name=f"chp_fuel_{g}")
            m.addConstr(
                H_CHP[t] <= 0.23 * (H_CHP[t] / float(p["LHV_H"]) + G_CHP[t] / float(p["LHV_G"])),
                name=f"chp_ratio_{g}",
            )
            m.addConstr(P_CHP[t] == float(p["eta_E_CHP"]) * F_CHP[t], name=f"chp_p_{g}")
            m.addConstr(Q_CHP[t] == float(p["eta_Q_CHP"]) * F_CHP[t], name=f"chp_q_{g}")
            m.addConstr(
                C_CHP[t] == G_CHP[t] * float(p["lambda_G"]) * float(p["varphi_G"]),
                name=f"chp_carbon_{g}",
            )

            # GB / FC / H2G
            m.addConstr(Q_GB[t] == G_GB[t] * float(p["eta_GB"]), name=f"gb_q_{g}")
            m.addConstr(
                C_GB[t] == G_GB[t] * float(p["lambda_G"]) * float(p["varphi_G"]),
                name=f"gb_carbon_{g}",
            )
            m.addConstr(P_FC[t] == float(p["eta_E_FC"]) * H_FC[t], name=f"fc_p_{g}")
            m.addConstr(Q_FC[t] == float(p["eta_Q_FC"]) * H_FC[t], name=f"fc_q_{g}")
            m.addConstr(G_H2G[t] == float(p["eta_H2G"]) * H_H2G[t], name=f"h2g_g_{g}")
            m.addConstr(C_H2G[t] == float(p["lambda_H2G"]) * H_H2G[t], name=f"h2g_c_{g}")

            # TP + CC
            m.addConstr(P_tot_TP[t] >= P_plan_TP - R_dn_TP, name=f"tp_real_lb_{g}")
            m.addConstr(P_tot_TP[t] <= P_plan_TP + R_up_TP, name=f"tp_real_ub_{g}")
            m.addConstr(C_tot_TP[t] == float(p["beta_TP"]) * P_tot_TP[t], name=f"tp_c_tot_{g}")
            m.addConstr(
                C_abs_CC[t] == float(p["mu_TP"]) * float(p["eta_CC_1"]) * C_tot_TP[t],
                name=f"cc_abs_{g}",
            )
            m.addConstr(C_S[t] == float(p["epsilon_CO2"]) * v_rich[t], name=f"cc_storage_{g}")
            m.addConstr(C_reg_CC[t] == C_abs_CC[t] + C_S[t], name=f"cc_reg_{g}")
            m.addConstr(C_CC[t] == float(p["eta_CC_2"]) * C_reg_CC[t], name=f"cc_capture_{g}")
            m.addConstr(P_CC[t] == float(p["kappa_CC"]) * C_CC[t], name=f"cc_power_{g}")
            m.addConstr(
                P_TP[t] == P_tot_TP[t] - P_CC[t] - float(p["P0_CC"]),
                name=f"tp_net_p_{g}",
            )
            m.addConstr(C_TP[t] == C_tot_TP[t] - C_CC[t], name=f"tp_net_c_{g}")

            # Hydrogen recovery
            m.addConstr(
                H_re[t] == float(p["eps_re"]) * float(p["phi_re"]) * float(p["h_load"][g]),
                name=f"hrec_h_{g}",
            )
            m.addConstr(P_re[t] == float(p["eta_re"]) * H_re[t], name=f"hrec_p_{g}")

            # Multi-energy balances
            m.addConstr(
                P_util_WT[t] + P_util_PV[t] + P_CHP[t] + P_FC[t] + P_TP[t] + P_dis[t] + P_buy[t]
                == float(p["p_load"][g]) + P_EL[t] + P_cmp[t] + P_ch[t] + P_re[t],
                name=f"balance_power_{g}",
            )
            m.addConstr(
                Q_CHP[t] + Q_GB[t] + Q_FC[t] == float(p["q_load"][g]),
                name=f"balance_heat_{g}",
            )
            m.addConstr(G_buy[t] + G_H2G[t] == G_CHP[t] + G_GB[t], name=f"balance_gas_{g}")
            m.addConstr(
                H_EL[t] + H_buy[t] + H_re[t] + H_dis[t]
                == H_CHP[t] + H_FC[t] + H_H2G[t] + H_ch[t] + float(p["h_load"][g]),
                name=f"balance_h2_{g}",
            )

        # Storage dynamics
        m.addConstr(
            V_E[0] == self.V_E_prev + float(p["eta_ch"]) * P_ch[0] * dt - (P_dis[0] / float(p["eta_dis"])) * dt,
            name="esto_dyn_0",
        )
        m.addConstr(
            V_H[0] == self.V_H_prev + float(p["eta_H_ch"]) * H_ch[0] * dt - (H_dis[0] / float(p["eta_H_dis"])) * dt,
            name="hsto_dyn_0",
        )
        m.addConstr(V_rich[0] == self.V_rich_prev - v_rich[0] * dt, name="cc_vrich_0")
        m.addConstr(V_poor[0] == self.V_poor_prev - v_poor[0] * dt, name="cc_vpoor_0")
        for t in steps:
            m.addConstr(v_rich[t] + v_poor[t] == 0.0, name=f"cc_flow_link_{k0 + t}")
            if t == 0:
                continue
            m.addConstr(
                V_E[t] == V_E[t - 1] + float(p["eta_ch"]) * P_ch[t] * dt - (P_dis[t] / float(p["eta_dis"])) * dt,
                name=f"esto_dyn_{k0 + t}",
            )
            m.addConstr(
                V_H[t] == V_H[t - 1] + float(p["eta_H_ch"]) * H_ch[t] * dt - (H_dis[t] / float(p["eta_H_dis"])) * dt,
                name=f"hsto_dyn_{k0 + t}",
            )
            m.addConstr(V_rich[t] == V_rich[t - 1] - v_rich[t] * dt, name=f"cc_vrich_{k0 + t}")
            m.addConstr(V_poor[t] == V_poor[t - 1] - v_poor[t] * dt, name=f"cc_vpoor_{k0 + t}")

        if self.h == self.H_upper - 1:
            last = self.steps_per_hour - 1
            add_soft_band(
                V_E[last],
                float(p["V_E_terminal"]),
                float(p["V_E_terminal"]),
                "esto_terminal",
                float(p["c_terminal_soft_e"]),
            )
            add_soft_band(
                V_H[last],
                float(p["V_H_terminal"]),
                float(p["V_H_terminal"]),
                "hsto_terminal",
                float(p["c_terminal_soft_h"]),
            )
            add_soft_band(
                V_rich[last],
                float(p["V_rich_terminal"]),
                float(p["V_rich_terminal"]),
                "cc_vrich_terminal",
                float(p["c_terminal_soft_cc"]),
            )
            add_soft_band(
                V_poor[last],
                float(p["V_poor_terminal"]),
                float(p["V_poor_terminal"]),
                "cc_vpoor_terminal",
                float(p["c_terminal_soft_cc"]),
            )
        else:
            last = self.steps_per_hour - 1
            remaining_steps = (self.H_upper - self.h - 1) * self.steps_per_hour
            max_e_charge_future = remaining_steps * float(p["eta_ch"]) * float(p["P_ch_max"]) * dt
            max_e_discharge_future = remaining_steps * (float(p["P_dis_max"]) / float(p["eta_dis"])) * dt
            max_h_charge_future = remaining_steps * float(p["eta_H_ch"]) * float(p["H_ch_max"]) * dt
            max_h_discharge_future = remaining_steps * (float(p["H_dis_max"]) / float(p["eta_H_dis"])) * dt
            c_tot_tp_max = float(p["beta_TP"]) * float(p["P_TP_max"])
            cc_reach_safety = 1.0
            c_s_pos_max = max((1.0 / float(p["eta_CC_2"]) - float(p["mu_TP"]) * float(p["eta_CC_1"])) * c_tot_tp_max, 0.0)
            c_s_neg_max = float(p["mu_TP"]) * float(p["eta_CC_1"]) * c_tot_tp_max
            v_rich_pos_max = cc_reach_safety * c_s_pos_max / float(p["epsilon_CO2"])
            v_rich_neg_max = cc_reach_safety * c_s_neg_max / float(p["epsilon_CO2"])
            max_vrich_decrease_future = remaining_steps * v_rich_pos_max * dt
            max_vrich_increase_future = remaining_steps * v_rich_neg_max * dt
            max_vpoor_increase_future = remaining_steps * v_rich_pos_max * dt
            max_vpoor_decrease_future = remaining_steps * v_rich_neg_max * dt
            add_soft_band(
                V_E[last],
                float(p["V_E_terminal"]) - max_e_charge_future,
                float(p["V_E_terminal"]) + max_e_discharge_future,
                f"esto_terminal_reach_{self.h}",
                float(p["c_terminal_soft_e"]),
            )
            add_soft_band(
                V_H[last],
                float(p["V_H_terminal"]) - max_h_charge_future,
                float(p["V_H_terminal"]) + max_h_discharge_future,
                f"hsto_terminal_reach_{self.h}",
                float(p["c_terminal_soft_h"]),
            )
            add_soft_band(
                V_rich[last],
                float(p["V_rich_terminal"]) - max_vrich_increase_future,
                float(p["V_rich_terminal"]) + max_vrich_decrease_future,
                f"cc_vrich_reach_{self.h}",
                float(p["c_terminal_soft_cc"]),
            )
            add_soft_band(
                V_poor[last],
                float(p["V_poor_terminal"]) - max_vpoor_increase_future,
                float(p["V_poor_terminal"]) + max_vpoor_decrease_future,
                f"cc_vpoor_reach_{self.h}",
                float(p["c_terminal_soft_cc"]),
            )

        # Lower-stage ramping for GB and FC only, consistent with the reference MILP.
        ramp_gb_dn = float(p["dQ_GB_min"]) * dt
        ramp_gb_up = float(p["dQ_GB_max"]) * dt
        ramp_fc_dn = float(p["dH_FC_min"]) * dt
        ramp_fc_up = float(p["dH_FC_max"]) * dt
        m.addConstr(Q_GB[0] - self.Q_GB_prev >= ramp_gb_dn, name="ramp_gb_dn_0")
        m.addConstr(Q_GB[0] - self.Q_GB_prev <= ramp_gb_up, name="ramp_gb_up_0")
        m.addConstr(H_FC[0] - self.H_FC_prev >= ramp_fc_dn, name="ramp_fc_dn_0")
        m.addConstr(H_FC[0] - self.H_FC_prev <= ramp_fc_up, name="ramp_fc_up_0")
        for t in steps:
            if t == 0:
                continue
            m.addConstr(Q_GB[t] - Q_GB[t - 1] >= ramp_gb_dn, name=f"ramp_gb_dn_{k0 + t}")
            m.addConstr(Q_GB[t] - Q_GB[t - 1] <= ramp_gb_up, name=f"ramp_gb_up_{k0 + t}")
            m.addConstr(H_FC[t] - H_FC[t - 1] >= ramp_fc_dn, name=f"ramp_fc_dn_{k0 + t}")
            m.addConstr(H_FC[t] - H_FC[t - 1] <= ramp_fc_up, name=f"ramp_fc_up_{k0 + t}")

        e_plan = (
            float(p["c_plan_TP"]) * P_plan_TP
            + float(p["c_plan_CHP"]) * P_plan_CHP
            + float(p["c_plan_EL"]) * P_plan_EL
        )
        e_reserve = (
            float(p["c_res_up_TP"]) * R_up_TP
            + float(p["c_res_dn_TP"]) * R_dn_TP
            + float(p["c_res_up_CHP"]) * R_up_CHP
            + float(p["c_res_dn_CHP"]) * R_dn_CHP
            + float(p["c_res_up_EL"]) * R_up_EL
            + float(p["c_res_dn_EL"]) * R_dn_EL
        )
        e_buy = gp.quicksum(
            dt
            * (
                float(p["c_e_buy"][k0 + t]) * P_buy[t]
                + float(p["c_g_buy"][k0 + t]) * G_buy[t]
                + float(p["c_h_buy"][k0 + t]) * H_buy[t]
            )
            for t in steps
        )
        e_opr = gp.quicksum(
            dt
            * (
                float(p["c_om_WT"]) * float(p["wt_pred"][k0 + t])
                + float(p["c_om_PV"]) * float(p["pv_pred"][k0 + t])
                + float(p["c_om_CHP"]) * P_CHP[t]
                + float(p["c_om_GB"]) * Q_GB[t]
                + float(p["c_om_EL"]) * P_EL[t]
                + float(p["c_om_FC"]) * P_FC[t]
                + float(p["c_ch"]) * P_ch[t]
                + float(p["c_dis"]) * P_dis[t]
                + float(p["c_H_ch"]) * H_ch[t]
                + float(p["c_H_dis"]) * H_dis[t]
                + float(p["c_re"]) * P_re[t]
            )
            for t in steps
        )
        e_curt = gp.quicksum(dt * float(p["c_curt"]) * (P_curt_WT[t] + P_curt_PV[t]) for t in steps)
        e_coal = gp.quicksum(dt * float(p["c_coal"]) * P_tot_TP[t] for t in steps)
        e_cc = gp.quicksum(dt * float(p["c_cc"]) * C_CC[t] for t in steps)

        m.setObjective(
            e_plan + e_reserve + e_buy + e_opr + e_curt + e_coal + e_cc + soft_terminal_penalty,
            GRB.MINIMIZE,
        )
        m.optimize()
        if m.Status == GRB.INF_OR_UNBD:
            m.Params.DualReductions = 0
            m.optimize()

        if m.Status == GRB.INFEASIBLE:
            _write_iis_safely(m, self.output_dir, f"infeasible_block_h{self.h}")
            return BlockSolveResult(
                feasible=False,
                status=int(m.Status),
                block_cost=self.infeasible_penalty,
                carbon_quota=0.0,
                carbon_actual=0.0,
                upper_target={},
                dispatch={},
            )
        if m.Status not in {GRB.OPTIMAL, GRB.SUBOPTIMAL}:
            return BlockSolveResult(
                feasible=False,
                status=int(m.Status),
                block_cost=self.infeasible_penalty,
                carbon_quota=0.0,
                carbon_actual=0.0,
                upper_target={},
                dispatch={},
            )

        def vals(var: gp.tupledict) -> list[float]:
            return [float(var[t].X) for t in steps]

        carbon_quota = dt * sum(
            float(p["chi_E_coal"]) * P_TP[t].X
            + float(p["chi_E_gas"]) * float(p["eta_E_CHP"]) * G_CHP[t].X
            + float(p["chi_Q_gas"]) * float(p["eta_Q_CHP"]) * G_CHP[t].X
            for t in steps
        )
        carbon_actual = dt * sum(
            C_CHP[t].X + C_GB[t].X + C_TP[t].X - C_H2G[t].X
            for t in steps
        )
        solved_target = {
            "P_plan_TP": float(P_plan_TP.X if optimize_upper else P_plan_TP),
            "P_plan_CHP": float(P_plan_CHP.X if optimize_upper else P_plan_CHP),
            "P_plan_EL": float(P_plan_EL.X if optimize_upper else P_plan_EL),
            "R_up_TP": float(R_up_TP.X if optimize_upper else R_up_TP),
            "R_dn_TP": float(R_dn_TP.X if optimize_upper else R_dn_TP),
            "R_up_CHP": float(R_up_CHP.X if optimize_upper else R_up_CHP),
            "R_dn_CHP": float(R_dn_CHP.X if optimize_upper else R_dn_CHP),
            "R_up_EL": float(R_up_EL.X if optimize_upper else R_up_EL),
            "R_dn_EL": float(R_dn_EL.X if optimize_upper else R_dn_EL),
        }

        dispatch = {
            "P_buy": vals(P_buy),
            "G_buy": vals(G_buy),
            "H_buy": vals(H_buy),
            "P_ch": vals(P_ch),
            "P_dis": vals(P_dis),
            "V_E": vals(V_E),
            "H_ch": vals(H_ch),
            "H_dis": vals(H_dis),
            "V_H": vals(V_H),
            "P_EL": vals(P_EL),
            "P_cmp": vals(P_cmp),
            "H_tot_EL": vals(H_tot_EL),
            "H_EL": vals(H_EL),
            "G_CHP": vals(G_CHP),
            "H_CHP": vals(H_CHP),
            "F_CHP": vals(F_CHP),
            "P_CHP": vals(P_CHP),
            "Q_CHP": vals(Q_CHP),
            "C_CHP": vals(C_CHP),
            "G_GB": vals(G_GB),
            "Q_GB": vals(Q_GB),
            "C_GB": vals(C_GB),
            "H_FC": vals(H_FC),
            "P_FC": vals(P_FC),
            "Q_FC": vals(Q_FC),
            "H_H2G": vals(H_H2G),
            "G_H2G": vals(G_H2G),
            "C_H2G": vals(C_H2G),
            "P_tot_TP": vals(P_tot_TP),
            "C_tot_TP": vals(C_tot_TP),
            "C_abs_CC": vals(C_abs_CC),
            "C_S": vals(C_S),
            "C_reg_CC": vals(C_reg_CC),
            "C_CC": vals(C_CC),
            "P_CC": vals(P_CC),
            "P_TP": vals(P_TP),
            "C_TP": vals(C_TP),
            "v_rich": vals(v_rich),
            "v_poor": vals(v_poor),
            "V_rich": vals(V_rich),
            "V_poor": vals(V_poor),
            "H_re": vals(H_re),
            "P_re": vals(P_re),
            "P_util_WT": vals(P_util_WT),
            "P_util_PV": vals(P_util_PV),
            "P_curt_WT": vals(P_curt_WT),
            "P_curt_PV": vals(P_curt_PV),
        }

        # 统一成本口径：这里也返回“单小时真实阶段成本”，不直接使用包含软罚项的 ObjVal。
        block_cost = self._hour_dispatch_cost(solved_target, dispatch, k0=k0)

        return BlockSolveResult(
            feasible=True,
            status=int(m.Status),
            block_cost=float(block_cost),
            carbon_quota=float(carbon_quota),
            carbon_actual=float(carbon_actual),
            upper_target=solved_target,
            dispatch=dispatch,
        )

    def _fallback_target(self) -> dict[str, float]:
        """在当前动作不可行且没有 teacher cache 时，构造一个保守兜底目标。"""
        p = self.params
        k0 = self.h * self.steps_per_hour

        plan_tp_lo = max(self._plan_min("TP"), self.P_plan_TP_prev - float(p["dP_TP_dn_1h"]))
        plan_tp_hi = min(float(p["P_TP_max"]), self.P_plan_TP_prev + float(p["dP_TP_up_1h"]))
        plan_tp = float(np.clip(self.P_plan_TP_prev, plan_tp_lo, plan_tp_hi))

        plan_el_lo = max(self._plan_min("EL"), self.P_plan_EL_prev - float(p["dP_EL_dn_1h"]))
        plan_el_hi = min(float(p["P_EL_max"]), self.P_plan_EL_prev + float(p["dP_EL_up_1h"]))
        plan_el = float(np.clip(0.0, plan_el_lo, plan_el_hi))

        ramp_gb_up = float(p["dQ_GB_max"]) * float(p["dt"])
        ramp_fc_up = float(p["dH_FC_max"]) * float(p["dt"])
        chp_heat_per_power = float(p["eta_Q_CHP"]) / max(float(p["eta_E_CHP"]), 1e-6)
        required_p_chp = 0.0
        for t in range(self.steps_per_hour):
            gb_cap = min(float(p["Q_GB_max"]), self.Q_GB_prev + (t + 1) * ramp_gb_up)
            h_fc_cap = min(float(p["H_FC_max"]), self.H_FC_prev + (t + 1) * ramp_fc_up)
            q_fc_cap = float(p["eta_Q_FC"]) * h_fc_cap
            q_need = max(float(p["q_load"][k0 + t]) - gb_cap - q_fc_cap, 0.0)
            required_p_chp = max(required_p_chp, q_need / max(chp_heat_per_power, 1e-6))

        plan_chp_lo = max(self._plan_min("CHP"), self.P_plan_CHP_prev - float(p["dP_CHP_dn_1h"]))
        plan_chp_hi = min(float(p["P_CHP_max"]), self.P_plan_CHP_prev + float(p["dP_CHP_up_1h"]))
        desired_plan_chp = max(self._plan_min("CHP"), required_p_chp - float(p["R_up_CHP_max"]))
        plan_chp = float(np.clip(desired_plan_chp, plan_chp_lo, plan_chp_hi))
        return {
            "P_plan_TP": plan_tp,
            "P_plan_CHP": plan_chp,
            "P_plan_EL": plan_el,
            "R_up_TP": min(float(p["R_up_TP_max"]), float(p["P_TP_max"]) - plan_tp),
            "R_dn_TP": min(float(p["R_dn_TP_max"]), plan_tp - self._plan_min("TP")),
            "R_up_CHP": min(float(p["R_up_CHP_max"]), float(p["P_CHP_max"]) - plan_chp),
            "R_dn_CHP": min(float(p["R_dn_CHP_max"]), plan_chp - self._plan_min("CHP")),
            "R_up_EL": min(float(p["R_up_EL_max"]), float(p["P_EL_max"]) - plan_el),
            "R_dn_EL": min(float(p["R_dn_EL_max"]), plan_el - self._plan_min("EL")),
        }

    def _step_with_projected_target(self, target: dict[str, float]) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """
        环境一步的主流程：
        1. 先做动作修复；
        2. 求解剩余时域滚动 MILP；
        3. 若失败则尝试 teacher cache 或 oracle fallback；
        4. 更新物理状态、累计成本、碳交易成本，并返回 reward。
        """
        target, used_target_repair = self._repair_chp_target_for_heat(target)
        res = self._solve_remaining_horizon_milp(target, optimize_upper=False)

        used_fallback = False
        used_teacher_cache = False
        if not res.feasible:
            teacher_res = self._teacher_result_from_cache()
            if teacher_res is not None:
                res = teacher_res
                target = res.upper_target
                used_fallback = True
                used_teacher_cache = True
            else:
                res = self._solve_remaining_horizon_milp(None, optimize_upper=True)
                if res.feasible:
                    target = res.upper_target
                used_fallback = True

        act_array = self._encode_actual_action(target)
        if not res.feasible:
            penalty_cost = self.infeasible_penalty
            self.total_cost += penalty_cost
            self.last_cost = penalty_cost
            self.h += 1
            done = self.h >= self.H_upper
            self._teacher_targets = []
            self._teacher_dispatch_blocks = []
            self._teacher_carbon_quota = []
            self._teacher_carbon_actual = []
            return (
                self._get_state(),
                -penalty_cost / self.reward_scale,
                done,
                {
                    "actual_action": act_array,
                    "used_fallback": used_fallback,
                    "used_teacher_cache": used_teacher_cache,
                    "used_target_repair": used_target_repair,
                },
            )

        self.V_E_prev = res.dispatch["V_E"][-1]
        self.V_H_prev = res.dispatch["V_H"][-1]
        self.V_rich_prev = res.dispatch["V_rich"][-1]
        self.V_poor_prev = res.dispatch["V_poor"][-1]
        self.P_plan_TP_prev = target["P_plan_TP"]
        self.P_plan_CHP_prev = target["P_plan_CHP"]
        self.P_plan_EL_prev = target["P_plan_EL"]
        self.Q_GB_prev = res.dispatch["Q_GB"][-1]
        self.H_FC_prev = res.dispatch["H_FC"][-1]

        carbon_gap_prev = self.carbon_actual_cum - self.carbon_quota_cum
        self.carbon_quota_cum += res.carbon_quota
        self.carbon_actual_cum += res.carbon_actual
        carbon_gap_now = self.carbon_actual_cum - self.carbon_quota_cum
        carbon_trade_increment = self._carbon_trade_cost(carbon_gap_now) - self._carbon_trade_cost(carbon_gap_prev)
        self.carbon_trade_cost += carbon_trade_increment

        for key, values in res.dispatch.items():
            self.dispatch_trace[key].extend(values)

        self._set_teacher_cache(res)
        cost = res.block_cost + carbon_trade_increment + (float(self.params["fallback_penalty"]) if used_fallback else 0.0)

        self.total_cost += cost
        self.last_cost = cost
        self.h += 1
        done = self.h >= self.H_upper

        return (
            self._get_state(),
            -cost / self.reward_scale,
            done,
            {
                "actual_action": act_array,
                "used_fallback": used_fallback,
                "used_teacher_cache": used_teacher_cache,
                "used_target_repair": used_target_repair,
                "carbon_quota_cum": self.carbon_quota_cum,
                "carbon_actual_cum": self.carbon_actual_cum,
                "carbon_trade_cost": self.carbon_trade_cost,
                "carbon_trade_increment": carbon_trade_increment,
            },
        )

    def step_with_target(self, target: dict[str, float]) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """直接输入物理量形式的上层目标，常用于 oracle / 调试。"""
        clean_target = {key: float(target[key]) for key in self.action_keys}
        return self._step_with_projected_target(clean_target)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """标准 Gym 风格接口：输入 agent 动作，输出下一个状态与奖励。"""
        target = self._project_action(action)
        return self._step_with_projected_target(target)
