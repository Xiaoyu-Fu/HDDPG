from __future__ import annotations

"""
24h two-stage MILP for integrated energy system (IES).

Model structure
---------------
1) Upper stage (1h, 24 periods):
   - All TP/CHP/EL units are fixed online; no start/stop decisions.
   - Buy/sell mode binaries for electricity/gas/hydrogen.
   - Planned outputs and reserve capacities for TP/CHP/EL.
   - Planned battery / hydrogen storage SOC trajectories.
2) Lower stage (15min, 96 periods):
   - Continuous dispatch for all devices.
   - TP/CHP/EL realize output via plan + adjustment.
   - Storage dynamics follow 15min physics and track upper SOC plans.
"""

import csv
from pathlib import Path
from typing import Any

import gurobipy as gp
import matplotlib
import numpy as np
from gurobipy import GRB

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_24h_profiles(hours: int = 24, load_scale: float = 1.0) -> dict[str, list[float]]:
    """Build fixed 24h profiles."""
    if hours != 24:
        raise ValueError(f"This version expects 24h profiles, got hours={hours}.")

    p_load = [
    525, 505, 495, 505, 560, 690, 805, 845, 
    860, 875, 695, 745, 690, 675, 675, 725, 
    750, 925, 855, 835, 795, 770, 720, 690
]
    q_load = [
    780, 845, 865, 860, 890, 900, 815, 750, 
    710, 635, 600, 725, 695, 915, 880, 795, 
    795, 800, 990, 910, 860, 860, 850, 860
]
    h_load = [1225.12, 1127.11, 963.77, 1045.44, 1241.46, 1453.82, 1633.5, 1306.8,
 1241.46, 947.43, 1078.11, 865.76, 473.71, 441.05, 359.37, 65.34,
 81.68, 326.7, 326.7, 130.68, 294.03, 686.07, 718.74, 571.73]
    
    wt_pred = [8.09, 10.784, 17.122, 10.596, 8.328, 36.74, 52.12, 27.38,
                0.0, 0.0, 0.0, 0.0, 17.696, 43.04, 102.44, 163.14, 263.2, 
                29.84, 160.74, 813.0, 1032.4, 921.4, 793.2, 658.6]
    pv_pred = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        459.1,
        1003.0,
        1561.0,
        1911.0,
        2290.0,
        2328.0,
        2329.0,
        2135.0,
        1634.0,
        1189.0,
        795.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]

    p_load = [load_scale * x for x in p_load]
    q_load = [load_scale * x for x in q_load]
    h_load = [load_scale * x for x in h_load]

    c_e_buy = [
        0.41,
        0.41,
        0.41,
        0.41,
        0.41,
        0.41,
        0.41,
        1.21,
        1.21,
        1.21,
        1.21,
        1.21,
        0.68,
        0.68,
        0.68,
        0.68,
        0.68,
        1.21,
        1.21,
        1.21,
        1.21,
        1.21,
        0.41,
        0.41,
    ]
    c_e_sell = [
        0.35,
        0.35,
        0.35,
        0.35,
        0.35,
        0.35,
        0.35,
        1.00,
        1.00,
        1.00,
        1.00,
        1.00,
        0.50,
        0.50,
        0.50,
        0.50,
        0.50,
        1.00,
        1.00,
        1.00,
        1.00,
        1.00,
        0.35,
        0.35,
    ]
    return {
        "p_load": p_load,
        "q_load": q_load,
        "h_load": h_load,
        "wt_pred": wt_pred,
        "pv_pred": pv_pred,
        "c_e_buy": c_e_buy,
        "c_e_sell": c_e_sell,
    }


def interpolate_hourly_to_quarter(profile_hourly: list[float]) -> list[float]:
    """
    Interpolate 24-point hourly profile to 96-point 15min profile.

    Periodic linear interpolation is used (hour 24 equals hour 0).
    """
    if len(profile_hourly) != 24:
        raise ValueError(f"Expected 24 points, got {len(profile_hourly)}.")
    y = np.asarray(profile_hourly, dtype=np.float64)
    x_hour = np.arange(25, dtype=np.float64)
    y_wrap = np.concatenate([y, y[:1]])
    x_15m = np.arange(0.0, 24.0, 0.25, dtype=np.float64)
    return np.interp(x_15m, x_hour, y_wrap).tolist()


def build_parameters(hours: int = 24, load_scale: float = 1.0) -> dict[str, Any]:
    """Build parameter dictionary from the current two-stage model.tex."""
    prof_h = build_24h_profiles(hours=hours, load_scale=load_scale)
    steps_per_hour = 4
    k_lower = hours * steps_per_hour
    dt = 1.0 / float(steps_per_hour)
    m_val = 10000.0

    p_load_q = interpolate_hourly_to_quarter(prof_h["p_load"])
    q_load_q = interpolate_hourly_to_quarter(prof_h["q_load"])
    h_load_q = interpolate_hourly_to_quarter(prof_h["h_load"])
    wt_pred_q = interpolate_hourly_to_quarter(prof_h["wt_pred"])
    pv_pred_q = interpolate_hourly_to_quarter(prof_h["pv_pred"])
    c_e_buy_q = interpolate_hourly_to_quarter(prof_h["c_e_buy"])
    c_e_sell_q = interpolate_hourly_to_quarter(prof_h["c_e_sell"])

    return {
        "T": hours,
        "H_upper": hours,
        "K_lower": k_lower,
        "steps_per_hour": steps_per_hour,
        "N_sub": steps_per_hour,
        "dt": dt,
        "p_load_hourly": prof_h["p_load"],
        "q_load_hourly": prof_h["q_load"],
        "h_load_hourly": prof_h["h_load"],
        "wt_pred_hourly": prof_h["wt_pred"],
        "pv_pred_hourly": prof_h["pv_pred"],
        "c_e_buy_hourly": prof_h["c_e_buy"],
        "c_e_sell_hourly": prof_h["c_e_sell"],
        "p_load": p_load_q,
        "q_load": q_load_q,
        "h_load": h_load_q,
        "wt_pred": wt_pred_q,
        "pv_pred": pv_pred_q,
        "c_e_buy": c_e_buy_q,
        # "c_e_sell": c_e_sell_q,
        # "c_e_sell": [0.0] * k_lower,
        "c_g_buy": [0.38] * k_lower,
        # "c_g_sell": [0.30] * k_lower,
        # "c_g_sell": [0.0] * k_lower,
        "c_h_buy": [5.0] * k_lower,
        # "c_h_sell": [1.60] * k_lower,
        # "c_h_sell": [0.0] * k_lower,
        "M": m_val,
        "M_E": m_val,
        "M_G": m_val,
        "M_H": m_val,
        "LHV_G": 9.9,
        "LHV_H": 3.0,
        "Delta_T_min": 2,
        "P_ch_max": 500.0,
        "P_dis_max": 500.0,
        "V_E_min": 100.0,
        "V_E_max": 2000.0,
        "V_E_init": 500.0,
        "V_E_terminal": 250.0,
        "eta_ch": 0.9,
        "eta_dis": 0.9,
        "H_ch_max": 500.0,
        "H_dis_max": 500.0,
        "V_H_min": 100.0,
        "V_H_max": 2000.0,
        "V_H_init": 500.0,
        "V_H_terminal": 500.0,
        "eta_H_ch": 0.95,
        "eta_H_dis": 0.95,
        "eta_EL": 0.75,
        "eta_cmp": 0.5,
        "eta_loss_cmp": 0.15,
        "P_EL_min": 100.0,
        "P_EL_max": 2000.0,
        "P_plan_EL_init": 100.0,
        "Y_EL_init": 1.0,
        "dP_EL_dn_1h": 400.0,
        "dP_EL_up_1h": 400.0,
        "R_up_EL_max": 400.0,
        "R_dn_EL_max": 400.0,
        "eta_E_CHP": 0.5,
        "eta_Q_CHP": 0.4,
        "P_CHP_min": 200.0,
        "P_CHP_max": 1000.0,
        "P_plan_CHP_init": 200.0,
        "Y_CHP_init": 1.0,
        "dP_CHP_dn_1h": 400.0,
        "dP_CHP_up_1h": 400.0,
        "R_up_CHP_max": 400.0,
        "R_dn_CHP_max": 400.0,
        "eta_GB": 0.9,
        "Q_GB_max": 2000.0,
        "Q_GB_init": 0.0,
        "dQ_GB_min": -400.0,
        "dQ_GB_max": 400.0,
        "eta_E_FC": 0.5,
        "eta_Q_FC": 0.4,
        "H_FC_max": 2000.0,
        "H_FC_init": 0.0,
        "dH_FC_min": -400.0,
        "dH_FC_max": 400.0,
        "eta_H2G": 0.7,
        "H_H2G_max": 2000.0,
        "lambda_H2G": 0.167,
        "P_TP_min": 300.0,
        "P_TP_max": 2000.0,
        "P_plan_TP_init": 300.0,
        "Y_TP_init": 1.0,
        "dP_TP_dn_1h": 500.0,
        "dP_TP_up_1h": 500.0,
        "R_up_TP_max": 500.0,
        "R_dn_TP_max": 500.0,
        "beta_TP": 1.02, # kg/kwh
        "mu_TP": 0.9,
        "eta_CC_1": 0.95,
        "eta_CC_2": 0.9,
        "kappa_CC": 0.268, # kwh/kg
        "P0_CC": 20.0, # kw
        "epsilon_CO2": 1321.23, # kg/m3
        "V_rich_min": 30.0,
        "V_rich_max": 600.0,
        "V_poor_min": 30.0,
        "V_poor_max": 600.0,
        "V_rich_init": 100.0,
        "V_rich_terminal": 100.0,
        "V_poor_init": 100.0,
        "V_poor_terminal": 100.0,
        "eps_re": 0.95,
        "phi_re": 0.24,
        # model.tex leaves eta^re blank; keep the existing default here.
        "eta_re": 0.127,
        "lambda_G": 0.055152, # kg/kwh
        "varphi_G": 0.99,
        "chi_E_coal": 0.7159,
        "chi_E_gas": 0.2201,
        "chi_Q_gas": 0.2005,
        "carbon_d": 2000,
        "carbon_alpha": 0.3,
        "carbon_c_ini": 0.14, # yuan/kg
        "carbon_trade_bound": 50000.0,
        "c_coal": 0.5,
        "c_curt": 0.4,
        "c_cc": 0.04, # yuan/kg
        "c_om_WT": 0.05,
        "c_om_PV": 0.03,
        "c_om_CHP": 0.025,
        "c_om_GB": 0.016,
        "c_om_EL": 0.014,
        "c_om_FC": 0.03,
        "c_plan_TP": 0.035,
        "c_plan_CHP": 0.025,
        "c_plan_EL": 0.014,
        "c_ch": 0.015,
        "c_dis": 0.015,
        "c_H_ch": 0.02,
        "c_H_dis": 0.02,
        "c_re": 0.01,
        "c_su_TP": 80.0,
        "c_sd_TP": 40.0,
        "c_su_CHP": 100.0,
        "c_sd_CHP": 35.0,
        "c_su_EL": 30.0,
        "c_sd_EL": 10.0,
        "c_res_up_TP": 0.05,
        "c_res_dn_TP": 0.05,
        "c_res_up_CHP": 0.04,
        "c_res_dn_CHP": 0.04,
        "c_res_up_EL": 0.03,
        "c_res_dn_EL": 0.03,
        "allow_unbounded_purchases": False,
        "allow_balance_relaxation": False,
        "c_dump_e": 20.0,
        "c_short_e": 100.0,
        "c_dump_h": 20.0,
        "c_short_h": 100.0,
        "c_dump_h2": 20.0,
        "c_short_h2": 100.0,
    }


def build_model(params: dict[str, Any], include_balance_constraints: bool = True) -> tuple[gp.Model, dict[str, Any]]:
    """
    Build 24h upper-hourly + lower-15min two-stage MILP.

    The signature keeps compatibility with previous scripts.
    """
    h_upper = int(params["H_upper"])
    k_lower = int(params["K_lower"])
    sph = int(params["steps_per_hour"])
    dt = float(params["dt"])
    hours = range(h_upper)
    steps = range(k_lower)
    allow_unbounded_purchases = bool(params.get("allow_unbounded_purchases", False))
    allow_balance_relaxation = bool(params.get("allow_balance_relaxation", False))
    def hour_of(k: int) -> int:
        return k // sph

    m = gp.Model("IES_24H_TWO_STAGE_1H_15MIN")
    if "output_flag" in params:
        m.Params.OutputFlag = int(params["output_flag"])

    # ------------------------------------------------------------------
    # Upper-stage variables (hourly)
    # ------------------------------------------------------------------
    Y_TP = m.addVars(hours, lb=1.0, ub=1.0, name="Y_TP")
    Y_CHP = m.addVars(hours, lb=1.0, ub=1.0, name="Y_CHP")
    Y_EL = m.addVars(hours, lb=1.0, ub=1.0, name="Y_EL")

    SU_TP = m.addVars(hours, lb=0.0, ub=0.0, name="SU_TP")
    SD_TP = m.addVars(hours, lb=0.0, ub=0.0, name="SD_TP")
    SU_CHP = m.addVars(hours, lb=0.0, ub=0.0, name="SU_CHP")
    SD_CHP = m.addVars(hours, lb=0.0, ub=0.0, name="SD_CHP")
    SU_EL = m.addVars(hours, lb=0.0, ub=0.0, name="SU_EL")
    SD_EL = m.addVars(hours, lb=0.0, ub=0.0, name="SD_EL")

    # Buy/sell mode binaries (hourly)
    # Y_E = m.addVars(hours, vtype=GRB.BINARY, name="Y_E")
    # Y_G = m.addVars(hours, vtype=GRB.BINARY, name="Y_G")
    # Y_H = m.addVars(hours, vtype=GRB.BINARY, name="Y_H")

    # Planned outputs and reserve capacities (hourly)
    P_plan_TP = m.addVars(hours, lb=0.0, ub=float(params["P_TP_max"]), name="P_plan_TP")
    P_plan_CHP = m.addVars(hours, lb=0.0, ub=float(params["P_CHP_max"]), name="P_plan_CHP")
    P_plan_EL = m.addVars(hours, lb=0.0, ub=float(params["P_EL_max"]), name="P_plan_EL")
    R_up_TP = m.addVars(hours, lb=0.0, ub=float(params["R_up_TP_max"]), name="R_up_TP")
    R_dn_TP = m.addVars(hours, lb=0.0, ub=float(params["R_dn_TP_max"]), name="R_dn_TP")
    R_up_CHP = m.addVars(hours, lb=0.0, ub=float(params["R_up_CHP_max"]), name="R_up_CHP")
    R_dn_CHP = m.addVars(hours, lb=0.0, ub=float(params["R_dn_CHP_max"]), name="R_dn_CHP")
    R_up_EL = m.addVars(hours, lb=0.0, ub=float(params["R_up_EL_max"]), name="R_up_EL")
    R_dn_EL = m.addVars(hours, lb=0.0, ub=float(params["R_dn_EL_max"]), name="R_dn_EL")

    # ------------------------------------------------------------------
    # Lower-stage variables (15min)
    # ------------------------------------------------------------------
    P_curt_WT = m.addVars(steps, lb=0.0, name="P_curt_WT")
    P_util_WT = m.addVars(steps, lb=0.0, name="P_util_WT")
    P_curt_PV = m.addVars(steps, lb=0.0, name="P_curt_PV")
    P_util_PV = m.addVars(steps, lb=0.0, name="P_util_PV")

    P_buy = m.addVars(steps, lb=0.0, name="P_buy")
    # P_sell = m.addVars(steps, lb=0.0, name="P_sell")
    G_buy = m.addVars(steps, lb=0.0, name="G_buy")
    # G_sell = m.addVars(steps, lb=0.0, name="G_sell")
    H_buy = m.addVars(steps, lb=0.0, name="H_buy")
    # H_sell = m.addVars(steps, lb=0.0, name="H_sell")

    P_ch = m.addVars(steps, lb=0.0, ub=float(params["P_ch_max"]), name="P_ch")
    P_dis = m.addVars(steps, lb=0.0, ub=float(params["P_dis_max"]), name="P_dis")
    V_E = m.addVars(
        steps,
        lb=float(params["V_E_min"]),
        ub=float(params["V_E_max"]),
        name="V_E",
    )
    # U_E_sto = m.addVars(steps, vtype=GRB.BINARY, name="U_E_sto")

    H_ch = m.addVars(steps, lb=0.0, ub=float(params["H_ch_max"]), name="H_ch")
    H_dis = m.addVars(steps, lb=0.0, ub=float(params["H_dis_max"]), name="H_dis")
    V_H = m.addVars(
        steps,
        lb=float(params["V_H_min"]),
        ub=float(params["V_H_max"]),
        name="V_H",
    )
    # U_H_sto = m.addVars(steps, vtype=GRB.BINARY, name="U_H_sto")

    H_tot_EL = m.addVars(steps, lb=0.0, name="H_tot_EL")
    H_EL = m.addVars(steps, lb=0.0, name="H_EL")
    P_EL = m.addVars(steps, lb=0.0, ub=float(params["P_EL_max"]), name="P_EL")
    P_cmp = m.addVars(steps, lb=0.0, name="P_cmp")

    G_CHP = m.addVars(steps, lb=0.0, name="G_CHP")
    H_CHP = m.addVars(steps, lb=0.0, name="H_CHP")
    F_CHP = m.addVars(steps, lb=0.0, name="F_CHP")
    P_CHP = m.addVars(steps, lb=0.0, ub=float(params["P_CHP_max"]), name="P_CHP")
    Q_CHP = m.addVars(steps, lb=0.0, name="Q_CHP")
    C_CHP = m.addVars(steps, lb=0.0, name="C_CHP")

    G_GB = m.addVars(steps, lb=0.0, name="G_GB")
    Q_GB = m.addVars(steps, lb=0.0, ub=float(params["Q_GB_max"]), name="Q_GB")
    C_GB = m.addVars(steps, lb=0.0, name="C_GB")

    H_FC = m.addVars(steps, lb=0.0, ub=float(params["H_FC_max"]), name="H_FC")
    P_FC = m.addVars(steps, lb=0.0, name="P_FC")
    Q_FC = m.addVars(steps, lb=0.0, name="Q_FC")

    H_H2G = m.addVars(steps, lb=0.0, ub=float(params["H_H2G_max"]), name="H_H2G")
    G_H2G = m.addVars(steps, lb=0.0, name="G_H2G")
    C_H2G = m.addVars(steps, lb=0.0, name="C_H2G")

    P_tot_TP = m.addVars(steps, lb=0.0, ub=float(params["P_TP_max"]), name="P_tot_TP")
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
    V_rich = m.addVars(
        steps,
        lb=float(params["V_rich_min"]),
        ub=float(params["V_rich_max"]),
        name="V_rich",
    )
    V_poor = m.addVars(
        steps,
        lb=float(params["V_poor_min"]),
        ub=float(params["V_poor_max"]),
        name="V_poor",
    )

    H_re = m.addVars(steps, lb=0.0, name="H_re")
    P_re = m.addVars(steps, lb=0.0, name="P_re")

    if allow_balance_relaxation:
        P_dump = m.addVars(steps, lb=0.0, name="P_dump")
        P_short = m.addVars(steps, lb=0.0, name="P_short")
        Q_dump = m.addVars(steps, lb=0.0, name="Q_dump")
        Q_short = m.addVars(steps, lb=0.0, name="Q_short")
        H_dump = m.addVars(steps, lb=0.0, name="H_dump")
        H_short = m.addVars(steps, lb=0.0, name="H_short")
    else:
        P_dump = None
        P_short = None
        Q_dump = None
        Q_short = None
        H_dump = None
        H_short = None

    # Carbon trading variables
    W = m.addVars(range(7), lb=0.0, ub=1.0, name="W")
    Z = m.addVars(range(6), vtype=GRB.BINARY, name="Z")
    C0_IES = m.addVar(lb=0.0, name="C0_IES")
    C_IES = m.addVar(lb=0.0, name="C_IES")
    Delta_C = m.addVar(lb=-GRB.INFINITY, name="Delta_C")
    E_trd_var = m.addVar(lb=-GRB.INFINITY, name="E_trd")

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------
    for k in steps:
        h = hour_of(k)

        # Renewable
        m.addConstr(P_curt_WT[k] + P_util_WT[k] == float(params["wt_pred"][k]), name=f"ren_wt_{k}")
        m.addConstr(P_curt_PV[k] + P_util_PV[k] == float(params["pv_pred"][k]), name=f"ren_pv_{k}")

        # Buy/sell logic from upper-stage binary
        if not allow_unbounded_purchases:
            m.addConstr(P_buy[k] <= float(params["M_E"]), name=f"mutex_e_buy_{k}")
            # m.addConstr(P_sell[k] <= float(params["M_E"]) * (1.0 - Y_E[h]), name=f"mutex_e_sell_{k}")
            m.addConstr(G_buy[k] <= float(params["M_G"]), name=f"mutex_g_buy_{k}")
            # m.addConstr(G_sell[k] <= float(params["M_G"]) * (1.0 - Y_G[h]), name=f"mutex_g_sell_{k}")
            m.addConstr(H_buy[k] <= float(params["M_H"]), name=f"mutex_h_buy_{k}")
            # m.addConstr(H_sell[k] <= float(params["M_H"]) * (1.0 - Y_H[h]), name=f"mutex_h_sell_{k}")

        # Storage mutex
        m.addConstr(P_ch[k] <= float(params["P_ch_max"]), name=f"esto_ch_mutex_{k}")
        m.addConstr(P_dis[k] <= float(params["P_dis_max"]), name=f"esto_dis_mutex_{k}")
        m.addConstr(H_ch[k] <= float(params["H_ch_max"]), name=f"hsto_ch_mutex_{k}")
        m.addConstr(H_dis[k] <= float(params["H_dis_max"]), name=f"hsto_dis_mutex_{k}")

        # EL + compressor
        m.addConstr(P_EL[k] >= P_plan_EL[h] - R_dn_EL[h], name=f"el_real_lb_{k}")
        m.addConstr(P_EL[k] <= P_plan_EL[h] + R_up_EL[h], name=f"el_real_ub_{k}")
        m.addConstr(P_EL[k] == H_tot_EL[k] / float(params["eta_EL"]), name=f"el_power_{k}")
        m.addConstr(P_cmp[k] == H_tot_EL[k] * float(params["eta_cmp"]), name=f"el_cmp_{k}")
        m.addConstr(H_EL[k] == H_tot_EL[k] * (1.0 - float(params["eta_loss_cmp"])), name=f"el_h2_{k}")

        # CHP
        m.addConstr(P_CHP[k] >= P_plan_CHP[h] - R_dn_CHP[h], name=f"chp_real_lb_{k}")
        m.addConstr(P_CHP[k] <= P_plan_CHP[h] + R_up_CHP[h], name=f"chp_real_ub_{k}")
        m.addConstr(F_CHP[k] == G_CHP[k] + H_CHP[k], name=f"chp_fuel_{k}")
        m.addConstr(
            H_CHP[k] <= 0.23 * (H_CHP[k] / float(params["LHV_H"]) + G_CHP[k] / float(params["LHV_G"])),
            name=f"chp_ratio_{k}",
        )
        m.addConstr(P_CHP[k] == float(params["eta_E_CHP"]) * F_CHP[k], name=f"chp_p_{k}")
        m.addConstr(Q_CHP[k] == float(params["eta_Q_CHP"]) * F_CHP[k], name=f"chp_q_{k}")
        m.addConstr(
            C_CHP[k] == G_CHP[k] * float(params["lambda_G"]) * float(params["varphi_G"]),
            name=f"chp_carbon_{k}",
        )

        # GB / FC / H2G
        m.addConstr(Q_GB[k] == G_GB[k] * float(params["eta_GB"]), name=f"gb_q_{k}")
        m.addConstr(
            C_GB[k] == G_GB[k] * float(params["lambda_G"]) * float(params["varphi_G"]),
            name=f"gb_carbon_{k}",
        )
        m.addConstr(P_FC[k] == float(params["eta_E_FC"]) * H_FC[k], name=f"fc_p_{k}")
        m.addConstr(Q_FC[k] == float(params["eta_Q_FC"]) * H_FC[k], name=f"fc_q_{k}")
        m.addConstr(G_H2G[k] == float(params["eta_H2G"]) * H_H2G[k], name=f"h2g_g_{k}")
        m.addConstr(C_H2G[k] == float(params["lambda_H2G"]) * H_H2G[k], name=f"h2g_c_{k}")

        # TP + CC
        m.addConstr(P_tot_TP[k] >= P_plan_TP[h] - R_dn_TP[h], name=f"tp_real_lb_{k}")
        m.addConstr(P_tot_TP[k] <= P_plan_TP[h] + R_up_TP[h], name=f"tp_real_ub_{k}")
        m.addConstr(C_tot_TP[k] == float(params["beta_TP"]) * P_tot_TP[k], name=f"tp_c_tot_{k}")
        m.addConstr(
            C_abs_CC[k] == float(params["mu_TP"]) * float(params["eta_CC_1"]) * C_tot_TP[k],
            name=f"cc_abs_{k}",
        )
        m.addConstr(C_S[k] == float(params["epsilon_CO2"]) * v_rich[k], name=f"cc_storage_{k}")
        m.addConstr(C_reg_CC[k] == C_abs_CC[k] + C_S[k], name=f"cc_reg_{k}")
        m.addConstr(
            C_CC[k] == float(params["eta_CC_2"]) * C_reg_CC[k],
            name=f"cc_capture_{k}",
        )
        m.addConstr(P_CC[k] == float(params["kappa_CC"]) * C_CC[k], name=f"cc_power_{k}")
        m.addConstr(
            P_TP[k] == P_tot_TP[k] - P_CC[k] - float(params["P0_CC"]) * Y_TP[h],
            name=f"tp_net_p_{k}",
        )
        m.addConstr(C_TP[k] == C_tot_TP[k] - C_CC[k], name=f"tp_net_c_{k}")

        # Hydrogen recovery
        m.addConstr(H_re[k] == float(params["eps_re"]) * float(params["phi_re"]) * float(params["h_load"][k]), name=f"hrec_h_{k}")
        m.addConstr(P_re[k] == float(params["eta_re"]) * H_re[k], name=f"hrec_p_{k}")

        # Multi-energy balance
        if include_balance_constraints:
            if allow_balance_relaxation:
                m.addConstr(
                    P_util_WT[k] + P_util_PV[k] + P_CHP[k] + P_FC[k] + P_TP[k] + P_dis[k] + P_buy[k] + P_short[k]
                    == float(params["p_load"][k]) + P_EL[k] + P_cmp[k] + P_ch[k] + P_re[k] + P_dump[k],
                    name=f"balance_power_{k}",
                )
                m.addConstr(
                    Q_CHP[k] + Q_GB[k] + Q_FC[k] + Q_short[k] == float(params["q_load"][k]) + Q_dump[k],
                    name=f"balance_heat_{k}",
                )
            else:
                m.addConstr(
                    P_util_WT[k] + P_util_PV[k] + P_CHP[k] + P_FC[k] + P_TP[k] + P_dis[k] + P_buy[k]
                    == float(params["p_load"][k]) + P_EL[k] + P_cmp[k] + P_ch[k] + P_re[k],
                    name=f"balance_power_{k}",
                )
                m.addConstr(Q_CHP[k] + Q_GB[k] + Q_FC[k] == float(params["q_load"][k]), name=f"balance_heat_{k}")
            m.addConstr(G_buy[k] + G_H2G[k] == G_CHP[k] + G_GB[k], name=f"balance_gas_{k}")
            if allow_balance_relaxation:
                m.addConstr(
                    H_EL[k] + H_buy[k] + H_re[k] + H_dis[k] + H_short[k]
                    == H_CHP[k] + H_FC[k] + H_H2G[k] + H_ch[k] + float(params["h_load"][k]) + H_dump[k],
                    name=f"balance_h2_{k}",
                )
            else:
                m.addConstr(
                    H_EL[k] + H_buy[k] + H_re[k] + H_dis[k]
                    == H_CHP[k] + H_FC[k] + H_H2G[k] + H_ch[k] + float(params["h_load"][k]),
                    name=f"balance_h2_{k}",
                )

    # Storage dynamics (15min)
    m.addConstr(
        V_E[0] == float(params["V_E_init"]) + float(params["eta_ch"]) * P_ch[0] * dt - (P_dis[0] / float(params["eta_dis"])) * dt,
        name="esto_dyn_0",
    )
    m.addConstr(
        V_H[0] == float(params["V_H_init"]) + float(params["eta_H_ch"]) * H_ch[0] * dt - (H_dis[0] / float(params["eta_H_dis"])) * dt,
        name="hsto_dyn_0",
    )
    for k in steps:
        if k == 0:
            continue
        m.addConstr(
            V_E[k] == V_E[k - 1] + float(params["eta_ch"]) * P_ch[k] * dt - (P_dis[k] / float(params["eta_dis"])) * dt,
            name=f"esto_dyn_{k}",
        )
        m.addConstr(
            V_H[k] == V_H[k - 1] + float(params["eta_H_ch"]) * H_ch[k] * dt - (H_dis[k] / float(params["eta_H_dis"])) * dt,
            name=f"hsto_dyn_{k}",
        )
    m.addConstr(V_E[k_lower - 1] == float(params["V_E_terminal"]), name="esto_terminal")
    m.addConstr(V_H[k_lower - 1] == float(params["V_H_terminal"]), name="hsto_terminal")

    # CC tank dynamics
    m.addConstr(V_rich[0] == float(params["V_rich_init"]) - v_rich[0] * dt, name="cc_vrich_0")
    m.addConstr(V_poor[0] == float(params["V_poor_init"]) - v_poor[0] * dt, name="cc_vpoor_0")
    for k in steps:
        if k == 0:
            continue
        m.addConstr(V_rich[k] == V_rich[k - 1] - v_rich[k] * dt, name=f"cc_vrich_{k}")
        m.addConstr(V_poor[k] == V_poor[k - 1] - v_poor[k] * dt, name=f"cc_vpoor_{k}")
    for k in steps:
        m.addConstr(v_rich[k] + v_poor[k] == 0.0, name=f"cc_flow_link_{k}")
    m.addConstr(V_rich[k_lower - 1] == float(params["V_rich_terminal"]), name="cc_vrich_terminal")
    m.addConstr(V_poor[k_lower - 1] == float(params["V_poor_terminal"]), name="cc_vpoor_terminal")

    # Commitment is removed: all units are fixed online for all hours.

    # Plan + reserve feasibility envelopes
    for h in hours:
        m.addConstr(P_plan_TP[h] - R_dn_TP[h] >= float(params["P_TP_min"]) * Y_TP[h], name=f"plan_tp_lb_{h}")
        m.addConstr(P_plan_TP[h] + R_up_TP[h] <= float(params["P_TP_max"]) * Y_TP[h], name=f"plan_tp_ub_{h}")
        m.addConstr(R_up_TP[h] <= float(params["R_up_TP_max"]), name=f"res_tp_up_cap_{h}")
        m.addConstr(R_dn_TP[h] <= float(params["R_dn_TP_max"]), name=f"res_tp_dn_cap_{h}")

        m.addConstr(P_plan_CHP[h] - R_dn_CHP[h] >= float(params["P_CHP_min"]) * Y_CHP[h], name=f"plan_chp_lb_{h}")
        m.addConstr(P_plan_CHP[h] + R_up_CHP[h] <= float(params["P_CHP_max"]) * Y_CHP[h], name=f"plan_chp_ub_{h}")
        m.addConstr(R_up_CHP[h] <= float(params["R_up_CHP_max"]), name=f"res_chp_up_cap_{h}")
        m.addConstr(R_dn_CHP[h] <= float(params["R_dn_CHP_max"]), name=f"res_chp_dn_cap_{h}")

        m.addConstr(P_plan_EL[h] - R_dn_EL[h] >= float(params["P_EL_min"]) * Y_EL[h], name=f"plan_el_lb_{h}")
        m.addConstr(P_plan_EL[h] + R_up_EL[h] <= float(params["P_EL_max"]) * Y_EL[h], name=f"plan_el_ub_{h}")
        m.addConstr(R_up_EL[h] <= float(params["R_up_EL_max"]), name=f"res_el_up_cap_{h}")
        m.addConstr(R_dn_EL[h] <= float(params["R_dn_EL_max"]), name=f"res_el_dn_cap_{h}")

    # Ramping for TP/CHP/EL plan variables
    ramp_tp_up = float(params["dP_TP_up_1h"])
    ramp_tp_dn = float(params["dP_TP_dn_1h"])
    ramp_chp_up = float(params["dP_CHP_up_1h"])
    ramp_chp_dn = float(params["dP_CHP_dn_1h"])
    ramp_el_up = float(params["dP_EL_up_1h"])
    ramp_el_dn = float(params["dP_EL_dn_1h"])
    for h in hours:
        if h == 0:
            m.addConstr(P_plan_TP[h] - float(params["P_plan_TP_init"]) <= ramp_tp_up, name="ramp_tp_up_0")
            m.addConstr(float(params["P_plan_TP_init"]) - P_plan_TP[h] <= ramp_tp_dn, name="ramp_tp_dn_0")
            m.addConstr(P_plan_CHP[h] - float(params["P_plan_CHP_init"]) <= ramp_chp_up, name="ramp_chp_up_0")
            m.addConstr(float(params["P_plan_CHP_init"]) - P_plan_CHP[h] <= ramp_chp_dn, name="ramp_chp_dn_0")
            m.addConstr(P_plan_EL[h] - float(params["P_plan_EL_init"]) <= ramp_el_up, name="ramp_el_up_0")
            m.addConstr(float(params["P_plan_EL_init"]) - P_plan_EL[h] <= ramp_el_dn, name="ramp_el_dn_0")
            continue

        m.addConstr(P_plan_TP[h] - P_plan_TP[h - 1] <= ramp_tp_up, name=f"ramp_tp_up_{h}")
        m.addConstr(P_plan_TP[h - 1] - P_plan_TP[h] <= ramp_tp_dn, name=f"ramp_tp_dn_{h}")
        m.addConstr(P_plan_CHP[h] - P_plan_CHP[h - 1] <= ramp_chp_up, name=f"ramp_chp_up_{h}")
        m.addConstr(P_plan_CHP[h - 1] - P_plan_CHP[h] <= ramp_chp_dn, name=f"ramp_chp_dn_{h}")
        m.addConstr(P_plan_EL[h] - P_plan_EL[h - 1] <= ramp_el_up, name=f"ramp_el_up_{h}")
        m.addConstr(P_plan_EL[h - 1] - P_plan_EL[h] <= ramp_el_dn, name=f"ramp_el_dn_{h}")

    # Lower-stage ramping for GB and FC
    ramp_gb_dn = float(params["dQ_GB_min"]) * dt
    ramp_gb_up = float(params["dQ_GB_max"]) * dt
    ramp_fc_dn = float(params["dH_FC_min"]) * dt
    ramp_fc_up = float(params["dH_FC_max"]) * dt
    m.addConstr(Q_GB[0] - float(params["Q_GB_init"]) >= ramp_gb_dn, name="ramp_gb_dn_0")
    m.addConstr(Q_GB[0] - float(params["Q_GB_init"]) <= ramp_gb_up, name="ramp_gb_up_0")
    m.addConstr(H_FC[0] - float(params["H_FC_init"]) >= ramp_fc_dn, name="ramp_fc_dn_0")
    m.addConstr(H_FC[0] - float(params["H_FC_init"]) <= ramp_fc_up, name="ramp_fc_up_0")
    for k in steps:
        if k == 0:
            continue
        m.addConstr(Q_GB[k] - Q_GB[k - 1] >= ramp_gb_dn, name=f"ramp_gb_dn_{k}")
        m.addConstr(Q_GB[k] - Q_GB[k - 1] <= ramp_gb_up, name=f"ramp_gb_up_{k}")
        m.addConstr(H_FC[k] - H_FC[k - 1] >= ramp_fc_dn, name=f"ramp_fc_dn_{k}")
        m.addConstr(H_FC[k] - H_FC[k - 1] <= ramp_fc_up, name=f"ramp_fc_up_{k}")

    # Carbon trading
    m.addConstr(
        C0_IES
        == dt
        * (
            float(params["chi_E_coal"]) * gp.quicksum(P_TP[k] for k in steps)
            + float(params["chi_E_gas"]) * float(params["eta_E_CHP"]) * gp.quicksum(G_CHP[k] for k in steps)
            + float(params["chi_Q_gas"]) * float(params["eta_Q_CHP"]) * gp.quicksum(G_CHP[k] for k in steps)
        ),
        name="carbon_quota",
    )
    m.addConstr(
        C_IES == dt * gp.quicksum(C_CHP[k] + C_GB[k] + C_TP[k] - C_H2G[k] for k in steps),
        name="carbon_actual",
    )
    carbon_gap_init = float(params.get("carbon_gap_init", 0.0))
    m.addConstr(Delta_C == carbon_gap_init + C_IES - C0_IES, name="carbon_gap")
    m.addConstr(gp.quicksum(W[i] for i in range(7)) == 1.0, name="carbon_w_sum")
    m.addConstr(gp.quicksum(Z[i] for i in range(6)) == 1.0, name="carbon_z_sum")
    m.addConstr(W[0] <= Z[0], name="carbon_adj_0")
    for i in range(1, 6):
        m.addConstr(W[i] <= Z[i - 1] + Z[i], name=f"carbon_adj_{i}")
    m.addConstr(W[6] <= Z[5], name="carbon_adj_6")

    carbon_d = float(params["carbon_d"])
    carbon_alpha = float(params["carbon_alpha"])
    carbon_c_ini = float(params["carbon_c_ini"])
    carbon_m = float(params.get("carbon_trade_bound", params["M"]))
    m.addConstr(
        Delta_C
        == -carbon_m * W[0]
        - carbon_d * W[1]
        + carbon_d * W[2]
        + 2.0 * carbon_d * W[3]
        + 3.0 * carbon_d * W[4]
        + 4.0 * carbon_d * W[5]
        + carbon_m * W[6],
        name="carbon_gap_piecewise",
    )
    m.addConstr(
        E_trd_var
        == -carbon_m * W[0]
        - carbon_c_ini * carbon_d * W[1]
        + carbon_c_ini * carbon_d * W[2]
        + carbon_c_ini * carbon_d * (2.0 + carbon_alpha) * W[3]
        + carbon_c_ini * carbon_d * (3.0 + 3.0 * carbon_alpha) * W[4]
        + carbon_c_ini * carbon_d * (4.0 + 6.0 * carbon_alpha) * W[5]
        + carbon_m * W[6],
        name="carbon_cost_piecewise",
    )

    # ------------------------------------------------------------------
    # Objective
    # ------------------------------------------------------------------
    e_plan = gp.quicksum(
        float(params["c_plan_TP"]) * P_plan_TP[h]
        + float(params["c_plan_CHP"]) * P_plan_CHP[h]
        + float(params["c_plan_EL"]) * P_plan_EL[h]
        for h in hours
    )
    e_reserve = gp.quicksum(
        float(params["c_res_up_TP"]) * R_up_TP[h]
        + float(params["c_res_dn_TP"]) * R_dn_TP[h]
        + float(params["c_res_up_CHP"]) * R_up_CHP[h]
        + float(params["c_res_dn_CHP"]) * R_dn_CHP[h]
        + float(params["c_res_up_EL"]) * R_up_EL[h]
        + float(params["c_res_dn_EL"]) * R_dn_EL[h]
        for h in hours
    )
    e_start = gp.LinExpr(0.0)
    e_buy = gp.quicksum(
        dt
        * (
            float(params["c_e_buy"][k]) * P_buy[k]
            + float(params["c_g_buy"][k]) * G_buy[k]
            + float(params["c_h_buy"][k]) * H_buy[k]
            # - float(params["c_e_sell"][k]) * P_sell[k]
            # - float(params["c_g_sell"][k]) * G_sell[k]
            # - float(params["c_h_sell"][k]) * H_sell[k]
        )
        for k in steps
    )
    e_opr = gp.quicksum(
        dt
        * (
            float(params["c_om_WT"]) * float(params["wt_pred"][k])
            + float(params["c_om_PV"]) * float(params["pv_pred"][k])
            + float(params["c_om_CHP"]) * P_CHP[k]
            + float(params["c_om_GB"]) * Q_GB[k]
            + float(params["c_om_EL"]) * P_EL[k]
            + float(params["c_om_FC"]) * P_FC[k]
            + float(params["c_ch"]) * P_ch[k]
            + float(params["c_dis"]) * P_dis[k]
            + float(params["c_H_ch"]) * H_ch[k]
            + float(params["c_H_dis"]) * H_dis[k]
            + float(params["c_re"]) * P_re[k]
        )
        for k in steps
    )
    e_curt = gp.quicksum(dt * float(params["c_curt"]) * (P_curt_WT[k] + P_curt_PV[k]) for k in steps)
    e_coal = gp.quicksum(dt * float(params["c_coal"]) * P_tot_TP[k] for k in steps)
    e_cc = gp.quicksum(dt * float(params["c_cc"]) * C_CC[k] for k in steps)
    e_trd = 1.0 * E_trd_var
    if allow_balance_relaxation:
        e_relax = gp.quicksum(
            dt
            * (
                float(params["c_dump_e"]) * P_dump[k]
                + float(params["c_short_e"]) * P_short[k]
                + float(params["c_dump_h"]) * Q_dump[k]
                + float(params["c_short_h"]) * Q_short[k]
                + float(params["c_dump_h2"]) * H_dump[k]
                + float(params["c_short_h2"]) * H_short[k]
            )
            for k in steps
        )
    else:
        e_relax = gp.LinExpr(0.0)

    total_cost = e_plan + e_reserve + e_start + e_trd + e_opr + e_buy + e_curt + e_coal + e_cc + e_relax
    m.setObjective(total_cost, GRB.MINIMIZE)
    if "mip_gap" in params:
        m.Params.MIPGap = float(params["mip_gap"])

    handles: dict[str, Any] = {
        "vars_upper": {
            "Y_TP": Y_TP,
            "Y_CHP": Y_CHP,
            "Y_EL": Y_EL,
            # "Y_E": Y_E,
            # "Y_G": Y_G,
            # "Y_H": Y_H,
            "SU_TP": SU_TP,
            "SD_TP": SD_TP,
            "SU_CHP": SU_CHP,
            "SD_CHP": SD_CHP,
            "SU_EL": SU_EL,
            "SD_EL": SD_EL,
            "P_plan_TP": P_plan_TP,
            "P_plan_CHP": P_plan_CHP,
            "P_plan_EL": P_plan_EL,
            "R_up_TP": R_up_TP,
            "R_dn_TP": R_dn_TP,
            "R_up_CHP": R_up_CHP,
            "R_dn_CHP": R_dn_CHP,
            "R_up_EL": R_up_EL,
            "R_dn_EL": R_dn_EL,
            "W": W,
            "Z": Z,
            "C0_IES": C0_IES,
            "C_IES": C_IES,
            "Delta_C": Delta_C,
            "E_trd": E_trd_var,
        },
        # Keep name vars_hourly for compatibility with legacy callers.
        "vars_hourly": {
            "P_buy": P_buy,
            # "P_sell": P_sell,
            "G_buy": G_buy,
            # "G_sell": G_sell,
            "H_buy": H_buy,
            # "H_sell": H_sell,
            "P_ch": P_ch,
            "P_dis": P_dis,
            "V_E": V_E,
            "H_ch": H_ch,
            "H_dis": H_dis,
            "V_H": V_H,
            "P_EL": P_EL,
            "P_cmp": P_cmp,
            "H_tot_EL": H_tot_EL,
            "H_EL": H_EL,
            "G_CHP": G_CHP,
            "H_CHP": H_CHP,
            "F_CHP": F_CHP,
            "P_CHP": P_CHP,
            "Q_CHP": Q_CHP,
            "C_CHP": C_CHP,
            "G_GB": G_GB,
            "Q_GB": Q_GB,
            "C_GB": C_GB,
            "H_FC": H_FC,
            "P_FC": P_FC,
            "Q_FC": Q_FC,
            "H_H2G": H_H2G,
            "G_H2G": G_H2G,
            "C_H2G": C_H2G,
            "P_tot_TP": P_tot_TP,
            "C_tot_TP": C_tot_TP,
            "C_abs_CC": C_abs_CC,
            "C_S": C_S,
            "C_reg_CC": C_reg_CC,
            "C_CC": C_CC,
            "P_CC": P_CC,
            "P_TP": P_TP,
            "C_TP": C_TP,
            "v_rich": v_rich,
            "v_poor": v_poor,
            "V_rich": V_rich,
            "V_poor": V_poor,
            "H_re": H_re,
            "P_re": P_re,
            "P_util_WT": P_util_WT,
            "P_util_PV": P_util_PV,
            "P_curt_WT": P_curt_WT,
            "P_curt_PV": P_curt_PV,
        },
        "objective_expr": {
            "E_plan": e_plan,
            "E_res": e_reserve,
            "E_start": e_start,
            "E_trd": e_trd,
            "E_buy": e_buy,
            "E_opr": e_opr,
            "E_curt": e_curt,
            "E_coal": e_coal,
            "E_cc": e_cc,
            "E_relax": e_relax,
            "E_total": total_cost,
        },
    }
    if allow_balance_relaxation:
        handles["vars_hourly"].update(
            {
                "P_dump": P_dump,
                "P_short": P_short,
                "Q_dump": Q_dump,
                "Q_short": Q_short,
                "H_dump": H_dump,
                "H_short": H_short,
            }
        )
    return m, handles


def write_step_csv(out_path: Path, step_vars: dict[str, gp.tupledict], k_lower: int, steps_per_hour: int) -> None:
    """Write 15min dispatch results."""
    keys = list(step_vars.keys())
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "hour_idx"] + keys)
        for k in range(k_lower):
            writer.writerow([k, k // steps_per_hour] + [float(step_vars[name][k].X) for name in keys])


def write_objective_csv(out_path: Path, obj_expr: dict[str, gp.LinExpr]) -> None:
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "value"])
        for k, expr in obj_expr.items():
            writer.writerow([k, float(expr.getValue())])


def get_values(step_vars: dict[str, gp.tupledict], name: str, n: int) -> np.ndarray:
    return np.array([float(step_vars[name][k].X) for k in range(n)], dtype=np.float64)


def _stacked_bars(
    ax: Any,
    x: np.ndarray,
    components: list[tuple[str, np.ndarray, str]],
    negative: bool,
    bar_width: float = 0.92,
) -> None:
    base = np.zeros_like(x, dtype=np.float64)
    for label, values, color in components:
        vals = -values if negative else values
        ax.bar(
            x,
            vals,
            bottom=base,
            label=label,
            width=bar_width,
            alpha=0.88,
            color=color,
            edgecolor="white",
            linewidth=0.25,
        )
        base = base + vals


def _format_96_step_axis(ax: Any, k_lower: int, steps_per_hour: int) -> None:
    """Show 96 quarter-hour bars while labeling only hours 1-24."""
    hour_centers = np.arange(0, k_lower, steps_per_hour, dtype=np.float64) + (steps_per_hour - 1) / 2.0
    hour_labels = [str(h) for h in range(1, len(hour_centers) + 1)]
    ax.set_xlim(-0.6, k_lower - 0.4)
    ax.set_xticks(hour_centers)
    ax.set_xticklabels(hour_labels)
    ax.set_xlabel("Hour")


def _plot_single_energy_flow(
    out_path: Path,
    title: str,
    ylabel: str,
    x: np.ndarray,
    k_lower: int,
    steps_per_hour: int,
    supply: list[tuple[str, np.ndarray, str]],
    demand: list[tuple[str, np.ndarray, str]],
) -> None:
    fig, ax = plt.subplots(figsize=(24, 6.8))
    _stacked_bars(ax, x, supply, negative=False, bar_width=0.94)
    _stacked_bars(ax, x, demand, negative=True, bar_width=0.94)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.axhline(0.0, color="black", linewidth=0.8)
    _format_96_step_axis(ax, k_lower, steps_per_hour)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_energy_flow_stacked(out_dir: Path, params: dict[str, Any], step_vars: dict[str, gp.tupledict]) -> list[Path]:
    """Plot electricity / heat / hydrogen flows as three separate 96-step figures."""
    k_lower = int(params["K_lower"])
    steps_per_hour = int(params["steps_per_hour"])
    x = np.arange(k_lower, dtype=np.float64)

    d = {k: get_values(step_vars, k, k_lower) for k in step_vars}
    p_load = np.array(params["p_load"], dtype=np.float64)
    q_load = np.array(params["q_load"], dtype=np.float64)
    h_load = np.array(params["h_load"], dtype=np.float64)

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
        ("Elec Load", p_load, "#F2C185"),
        ("Electrolyzer", d["P_EL"], "#E57373"),
        ("Compressor", d["P_cmp"], "#EF9A9A"),
        ("ES Charge", d["P_ch"], "#F06292"),
        # ("Grid Sell", d["P_sell"], "#BA68C8"),
        ("H2 Recovery P", d["P_re"], "#BDBDBD"),
    ]
    q_supply = [
        ("CHP Heat", d["Q_CHP"], "#66BB6A"),
        ("GB Heat", d["Q_GB"], "#FFA726"),
        ("FC Heat", d["Q_FC"], "#26A69A"),
    ]
    q_demand = [("Heat Load", q_load, "#F2C185")]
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
        # ("H2 Sell", d["H_sell"], "#AB47BC"),
        ("H2 Load", h_load, "#F2C185"),
        ("H2 Charge", d["H_ch"], "#F06292"),
    ]

    out_paths = [
        out_dir / "energy_flow_electricity.png",
        out_dir / "energy_flow_heat.png",
        out_dir / "energy_flow_hydrogen.png",
    ]
    _plot_single_energy_flow(
        out_path=out_paths[0],
        title="Electricity Energy Flow (24h, 15min)",
        ylabel="Power (kW)",
        x=x,
        k_lower=k_lower,
        steps_per_hour=steps_per_hour,
        supply=e_supply,
        demand=e_demand,
    )
    _plot_single_energy_flow(
        out_path=out_paths[1],
        title="Heat Energy Flow (24h, 15min)",
        ylabel="Heat (kW)",
        x=x,
        k_lower=k_lower,
        steps_per_hour=steps_per_hour,
        supply=q_supply,
        demand=q_demand,
    )
    _plot_single_energy_flow(
        out_path=out_paths[2],
        title="Hydrogen Energy Flow (24h, 15min)",
        ylabel="Hydrogen (kW_eq)",
        x=x,
        k_lower=k_lower,
        steps_per_hour=steps_per_hour,
        supply=h_supply,
        demand=h_demand,
    )
    return out_paths


def main() -> None:
    params = build_parameters(hours=24, load_scale=1.0)
    model, handles = build_model(params, include_balance_constraints=True)
    model.optimize()

    if model.Status == GRB.INF_OR_UNBD:
        model.Params.DualReductions = 0
        model.optimize()
    if model.Status == GRB.INFEASIBLE:
        iis_path = Path("ies_infeasible.ilp")
        model.computeIIS()
        model.write(str(iis_path))
        raise RuntimeError(f"Model infeasible, IIS written to: {iis_path.resolve()}")
    if model.Status not in {GRB.OPTIMAL, GRB.SUBOPTIMAL}:
        raise RuntimeError(f"Gurobi status not usable: {model.Status}")

    out_dispatch = Path("dispatch_results_full.csv")
    out_obj = Path("objective_breakdown_full.csv")
    out_plot_dir = Path(".")

    write_step_csv(
        out_path=out_dispatch,
        step_vars=handles["vars_hourly"],
        k_lower=int(params["K_lower"]),
        steps_per_hour=int(params["steps_per_hour"]),
    )
    write_objective_csv(out_obj, handles["objective_expr"])
    out_pngs = plot_energy_flow_stacked(out_plot_dir, params, handles["vars_hourly"])

    print("24h two-stage MILP solved.")
    print(f"Status               : {model.Status}")
    print(f"Objective            : {float(model.ObjVal):.4f}")
    print(f"Dispatch CSV         : {out_dispatch.resolve()}")
    print(f"Objective breakdown  : {out_obj.resolve()}")
    print("Energy flow figures  :")
    for out_png in out_pngs:
        print(f"  - {out_png.resolve()}")

    # ---------- 新增：导出15分钟负荷数据 ----------
    load_csv = Path("load_profiles_15min.csv")
    with load_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["period", "hour_index", "P_load_kW", "Q_load_kW", "H_load_kW", "Wind_kW", "PV_kW"])
        k_lower = int(params["K_lower"])
        steps_per_hour = int(params["steps_per_hour"])
        for k in range(k_lower):
            hour_idx = k // steps_per_hour
            writer.writerow([
                k, hour_idx,
                params["p_load"][k],
                params["q_load"][k],
                params["h_load"][k],
                params["wt_pred"][k],
                params["pv_pred"][k]
            ])
    print(f"15min load profiles saved to: {load_csv.resolve()}")

if __name__ == "__main__":
    main()
