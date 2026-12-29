"""Coupled 1D-Through-Thickness and 2D-Plume Ignition-Delay Solver for Glass-Glass BIPV Facades.

Author: Dr Martin Stephen, Tabernair UG (haftungsbeschränkt), Erlangen, Germany
Scope: Public T0/T1 computational fire-physics benchmark prior to physical facade trials.
License: MIT License with explicit NO PATENT LICENSE GRANTED clause.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Dict, List, Tuple

import numpy as np

SIGMA_SB = 5.670374419e-8  # W/(m^2 K^4)
R_GAS = 8.314462618  # J/(mol K)
T_INF_K = 293.15  # 20.0 C ambient


@dataclass(frozen=True)
class LayerSpec:
    name: str
    thickness_m: float
    k_w_mk: float
    rho_kg_m3: float
    cp_j_kgk: float


@dataclass(frozen=True)
class LaminateSpec:
    key: str
    label: str
    layers: Tuple[LayerSpec, LayerSpec, LayerSpec]  # front, encapsulant, rear
    t_ig_c: float
    ea_j_mol: float
    a_pre_s1: float
    alpha_front: float = 0.90
    eps_front: float = 0.88


@dataclass(frozen=True)
class MountingSpec:
    key: str
    label: str
    h_front_w_m2k: float
    h_rear_w_m2k: float
    eps_rear_eff: float


def build_laminates() -> Dict[str, LaminateSpec]:
    front_glass = LayerSpec("front_glass", 0.0032, 1.05, 2500.0, 840.0)
    rear_glass = LayerSpec("rear_glass", 0.0032, 1.05, 2500.0, 840.0)
    backsheet = LayerSpec("polymer_backsheet", 0.00035, 0.20, 1380.0, 1300.0)
    poe = LayerSpec("poe_encapsulant", 0.0009, 0.24, 880.0, 2300.0)
    eva = LayerSpec("eva_encapsulant", 0.0009, 0.23, 940.0, 2100.0)
    return {
        "GG_POE": LaminateSpec(
            key="GG_POE",
            label="Glass-Glass POE (3.2/0.9/3.2 mm)",
            layers=(front_glass, poe, rear_glass),
            t_ig_c=395.0,
            ea_j_mol=215000.0,
            a_pre_s1=1.2e14,
        ),
        "GG_EVA": LaminateSpec(
            key="GG_EVA",
            label="Glass-Glass EVA (3.2/0.9/3.2 mm)",
            layers=(front_glass, eva, rear_glass),
            t_ig_c=350.0,
            ea_j_mol=175000.0,
            a_pre_s1=4.5e12,
        ),
        "GB_EVA": LaminateSpec(
            key="GB_EVA",
            label="Glass-Backsheet EVA (3.2/0.9/0.35 mm)",
            layers=(front_glass, eva, backsheet),
            t_ig_c=350.0,
            ea_j_mol=175000.0,
            a_pre_s1=4.5e12,
        ),
    }


def build_mountings() -> Dict[str, MountingSpec]:
    return {
        "SEALED": MountingSpec(
            key="SEALED",
            label="Sealed unventilated rear (h_rear=2.0 W/m^2K)",
            h_front_w_m2k=15.0,
            h_rear_w_m2k=2.0,
            eps_rear_eff=0.15,
        ),
        "VENTILATED_VHF": MountingSpec(
            key="VENTILATED_VHF",
            label="Ventilated VHF rear air gap (h_rear=18.0 W/m^2K)",
            h_front_w_m2k=15.0,
            h_rear_w_m2k=18.0,
            eps_rear_eff=0.85,
        ),
    }


def rear_heat_loss_w_m2(t_rear_k: float, mount: MountingSpec) -> float:
    conv = mount.h_rear_w_m2k * (t_rear_k - T_INF_K)
    rad = mount.eps_rear_eff * SIGMA_SB * (t_rear_k**4 - T_INF_K**4)
    return conv + rad


def front_heat_loss_w_m2(t_front_k: float, lam: LaminateSpec, mount: MountingSpec) -> float:
    conv = mount.h_front_w_m2k * (t_front_k - T_INF_K)
    rad = lam.eps_front * SIGMA_SB * (t_front_k**4 - T_INF_K**4)
    return conv + rad


def solve_critical_heat_flux(lam: LaminateSpec, mount: MountingSpec) -> Dict[str, float]:
    """Exact steady-state critical heat flux q''_cr (kW/m^2) for T_poly_interface = T_ig."""
    l_front, l_enc, l_rear = lam.layers
    t_ig_k = lam.t_ig_c + 273.15
    r_front = l_front.thickness_m / l_front.k_w_mk
    r_behind = l_enc.thickness_m / l_enc.k_w_mk + l_rear.thickness_m / l_rear.k_w_mk

    # Bisection for T_rear in [T_INF_K, t_ig_k] satisfying T_ig - T_rear = r_behind * q''_rear(T_rear)
    lo = T_INF_K
    hi = t_ig_k
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        residual = (t_ig_k - mid) - r_behind * rear_heat_loss_w_m2(mid, mount)
        if residual > 0.0:
            lo = mid
        else:
            hi = mid
    t_rear_k = 0.5 * (lo + hi)
    q_rear = rear_heat_loss_w_m2(t_rear_k, mount)
    t_front_k = t_ig_k + q_rear * r_front
    q_front_loss = front_heat_loss_w_m2(t_front_k, lam, mount)
    q_cr_w_m2 = (q_rear + q_front_loss) / lam.alpha_front

    # Dimensionless rear Biot number based on linearized rear loss and total laminate resistance
    h_rear_eff = q_rear / max(t_rear_k - T_INF_K, 1.0e-9)
    r_tot = r_front + r_behind
    bi_rear = h_rear_eff * r_tot
    h_front_eff = q_front_loss / max(t_front_k - T_INF_K, 1.0e-9)
    pi_cool = h_rear_eff / h_front_eff

    return {
        "q_cr_kw_m2": q_cr_w_m2 / 1000.0,
        "t_front_ss_c": t_front_k - 273.15,
        "t_rear_ss_c": t_rear_k - 273.15,
        "q_rear_ss_kw_m2": q_rear / 1000.0,
        "bi_rear": bi_rear,
        "pi_cool": pi_cool,
    }


def build_grid(lam: LaminateSpec, cells_per_layer: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    dx_list: List[float] = []
    k_list: List[float] = []
    rcp_list: List[float] = []
    for layer, n_cells in zip(lam.layers, cells_per_layer):
        dx = layer.thickness_m / float(n_cells)
        for _ in range(n_cells):
            dx_list.append(dx)
            k_list.append(layer.k_w_mk)
            rcp_list.append(layer.rho_kg_m3 * layer.cp_j_kgk)
    poly_idx = cells_per_layer[0]  # First finite-volume cell of encapsulant adjacent to front glass
    return np.array(dx_list, dtype=np.float64), np.array(k_list, dtype=np.float64), np.array(rcp_list, dtype=np.float64), poly_idx


def _solve_tridiagonal(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    n = b.size
    cp = np.empty(n - 1, dtype=np.float64)
    dp = np.empty(n, dtype=np.float64)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n - 1):
        denom = b[i] - a[i - 1] * cp[i - 1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / denom
    denom_last = b[n - 1] - a[n - 2] * cp[n - 2]
    dp[n - 1] = (d[n - 1] - a[n - 2] * dp[n - 2]) / denom_last
    x = np.empty(n, dtype=np.float64)
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def simulate_transient_ignition(
    lam: LaminateSpec,
    mount: MountingSpec,
    q_inc_kw_m2: float,
    cells_per_layer: Tuple[int, int, int] = (16, 8, 16),
    dt_s: float = 0.5,
    t_max_s: float = 1800.0,
) -> Dict[str, float]:
    """Implicit backward-Euler 1D finite-volume transient solver with Newton radiation closure."""
    dx, k, rcp, poly_idx = build_grid(lam, cells_per_layer)
    n = dx.size
    # Interface conductances between cell i and i+1
    g_int = 2.0 / (dx[:-1] / k[:-1] + dx[1:] / k[1:])
    cap = rcp * dx / dt_s

    # Surface resistance from first/last cell center to boundary face
    r_half_front = 0.5 * dx[0] / k[0]
    r_half_rear = 0.5 * dx[-1] / k[-1]

    t_cells = np.full(n, T_INF_K, dtype=np.float64)
    t_ig_k = lam.t_ig_c + 273.15
    q_inc_w = q_inc_kw_m2 * 1000.0

    t_ig_s = None
    t_pyr_s = None
    arrhenius_int = 0.0
    max_energy_err_j_m2 = 0.0

    n_steps = int(round(t_max_s / dt_s))
    prev_t_poly = T_INF_K
    prev_alpha = 0.0

    a_sub = -g_int.copy()
    c_sup = -g_int.copy()
    b_base = cap.copy()
    b_base[:-1] += g_int
    b_base[1:] += g_int

    for step in range(1, n_steps + 1):
        t_old = t_cells.copy()
        t_iter = t_old.copy()

        # Newton linearization of nonlinear front/rear radiative boundaries (4 iterations -> machine precision)
        for _ in range(4):
            # Front boundary surface temperature T_s satisfies:
            # (T_s - T_0) / r_half_front = alpha*q_inc - h_f*(T_s - T_inf) - eps_f*sigma*(T_s^4 - T_inf^4)
            ts = t_iter[0]
            for _s in range(4):
                f_s = (ts - t_iter[0]) / r_half_front - (
                    lam.alpha_front * q_inc_w - front_heat_loss_w_m2(ts, lam, mount)
                )
                df_s = 1.0 / r_half_front + mount.h_front_w_m2k + 4.0 * lam.eps_front * SIGMA_SB * (ts**3)
                ts = ts - f_s / df_s
            h_f_lin = mount.h_front_w_m2k + 4.0 * lam.eps_front * SIGMA_SB * (ts**3)
            q_f_lin = lam.alpha_front * q_inc_w - front_heat_loss_w_m2(ts, lam, mount) + h_f_lin * ts
            u_front = h_f_lin / (1.0 + h_f_lin * r_half_front)
            s_front = q_f_lin / (1.0 + h_f_lin * r_half_front)

            # Rear boundary surface temperature T_r satisfies:
            # (T_{n-1} - T_r) / r_half_rear = h_r*(T_r - T_inf) + eps_r*sigma*(T_r^4 - T_inf^4)
            tr = t_iter[-1]
            for _r in range(4):
                f_r = (tr - t_iter[-1]) / r_half_rear + rear_heat_loss_w_m2(tr, mount)
                df_r = 1.0 / r_half_rear + mount.h_rear_w_m2k + 4.0 * mount.eps_rear_eff * SIGMA_SB * (tr**3)
                tr = tr - f_r / df_r
            h_r_lin = mount.h_rear_w_m2k + 4.0 * mount.eps_rear_eff * SIGMA_SB * (tr**3)
            q_r_lin = rear_heat_loss_w_m2(tr, mount) - h_r_lin * tr
            u_rear = h_r_lin / (1.0 + h_r_lin * r_half_rear)
            s_rear = -q_r_lin / (1.0 + h_r_lin * r_half_rear)

            b_diag = b_base.copy()
            rhs = cap * t_old
            b_diag[0] += u_front
            rhs[0] += s_front
            b_diag[-1] += u_rear
            rhs[-1] += s_rear

            t_iter = _solve_tridiagonal(a_sub, b_diag, c_sup, rhs)

        t_cells = t_iter

        # Exact discrete energy conservation check for this step
        ts_end = t_cells[0]
        for _s in range(5):
            f_s = (ts_end - t_cells[0]) / r_half_front - (
                lam.alpha_front * q_inc_w - front_heat_loss_w_m2(ts_end, lam, mount)
            )
            df_s = 1.0 / r_half_front + mount.h_front_w_m2k + 4.0 * lam.eps_front * SIGMA_SB * (ts_end**3)
            ts_end = ts_end - f_s / df_s
        tr_end = t_cells[-1]
        for _r in range(5):
            f_r = (tr_end - t_cells[-1]) / r_half_rear + rear_heat_loss_w_m2(tr_end, mount)
            df_r = 1.0 / r_half_rear + mount.h_rear_w_m2k + 4.0 * mount.eps_rear_eff * SIGMA_SB * (tr_end**3)
            tr_end = tr_end - f_r / df_r

        q_net_in = lam.alpha_front * q_inc_w - front_heat_loss_w_m2(ts_end, lam, mount)
        q_net_out = rear_heat_loss_w_m2(tr_end, mount)
        du_j_m2 = float(np.sum(rcp * dx * (t_cells - t_old)))
        step_err = abs(du_j_m2 - dt_s * (q_net_in - q_net_out))
        if step_err > max_energy_err_j_m2:
            max_energy_err_j_m2 = step_err

        # Interface temperature at front-glass / encapsulant boundary
        t_left = t_cells[poly_idx - 1]
        t_right = t_cells[poly_idx]
        w_left = (dx[poly_idx - 1] / k[poly_idx - 1])
        w_right = (dx[poly_idx] / k[poly_idx])
        t_poly = (t_left * w_right + t_right * w_left) / (w_left + w_right)

        t_now = step * dt_s
        if t_ig_s is None and t_poly >= t_ig_k:
            frac = (t_ig_k - prev_t_poly) / max(t_poly - prev_t_poly, 1.0e-12)
            t_ig_s = (step - 1 + frac) * dt_s

        # Arrhenius pyrolysis conversion integral (trapezoidal)
        k_prev = lam.a_pre_s1 * math.exp(-lam.ea_j_mol / (R_GAS * prev_t_poly))
        k_curr = lam.a_pre_s1 * math.exp(-lam.ea_j_mol / (R_GAS * t_poly))
        arrhenius_int += 0.5 * (k_prev + k_curr) * dt_s
        alpha_pyr = 1.0 - math.exp(-arrhenius_int)
        if t_pyr_s is None and alpha_pyr >= 0.05:
            frac_a = (0.05 - prev_alpha) / max(alpha_pyr - prev_alpha, 1.0e-12)
            t_pyr_s = (step - 1 + frac_a) * dt_s

        prev_t_poly = t_poly
        prev_alpha = alpha_pyr
        if (t_ig_s is not None) and (t_pyr_s is not None):
            break

    return {
        "q_inc_kw_m2": q_inc_kw_m2,
        "t_ig_s": t_ig_s,
        "t_pyr_s": t_pyr_s,
        "t_poly_end_c": prev_t_poly - 273.15,
        "max_energy_err_j_m2": max_energy_err_j_m2,
    }


def external_plume_critical_height_m(q_cr_kw_m2: float, q0_kw_m2: float = 75.0, z0_m: float = 1.60) -> float:
    """Critical vertical height z_crit (m) above window lintel where plume flux q''(z) = q''_cr."""
    if q_cr_kw_m2 >= q0_kw_m2:
        return 0.0
    return z0_m * ((q0_kw_m2 / q_cr_kw_m2) ** 0.6 - 1.0)


def roache_gci_3grid(lam: LaminateSpec, mount: MountingSpec, q_inc_kw_m2: float = 60.0) -> Dict[str, float]:
    """3-grid spatial/temporal refinement study (r = 2) with Roache (1994) GCI."""
    c_res = simulate_transient_ignition(lam, mount, q_inc_kw_m2, cells_per_layer=(8, 4, 8), dt_s=1.0)
    m_res = simulate_transient_ignition(lam, mount, q_inc_kw_m2, cells_per_layer=(16, 8, 16), dt_s=0.5)
    f_res = simulate_transient_ignition(lam, mount, q_inc_kw_m2, cells_per_layer=(32, 16, 32), dt_s=0.25)

    f1 = f_res["t_ig_s"]
    f2 = m_res["t_ig_s"]
    f3 = c_res["t_ig_s"]
    e21 = abs(f2 - f1)
    e32 = abs(f3 - f2)
    if e21 <= 1.0e-12 or e32 <= 1.0e-12:
        p_ord = 2.0
        gci_fine_pct = 0.0
    else:
        ratio = e32 / e21
        p_ord = max(0.5, min(3.0, math.log(ratio) / math.log(2.0)))
        gci_fine_pct = 1.25 * (e21 / abs(f1)) / (2.0**p_ord - 1.0) * 100.0
    return {
        "t_ig_coarse_s": f3,
        "t_ig_medium_s": f2,
        "t_ig_fine_s": f1,
        "observed_order_p": p_ord,
        "gci_fine_pct": gci_fine_pct,
    }


def orthogonal_sensitivity_qcr() -> Dict[str, float]:
    """Orthogonal one-at-a-time sensitivity of q''_cr across 4 engineering levers."""
    lams = build_laminates()
    mounts = build_mountings()
    base_lam = lams["GG_EVA"]
    base_mount = mounts["SEALED"]
    q0 = solve_critical_heat_flux(base_lam, base_mount)["q_cr_kw_m2"]

    # Lever 1: rear convection h_rear: 2 -> 18 W/(m^2 K)
    m_conv = MountingSpec("M_CONV", "conv", 15.0, 18.0, base_mount.eps_rear_eff)
    d_conv = abs(solve_critical_heat_flux(base_lam, m_conv)["q_cr_kw_m2"] - q0)

    # Lever 2: rear radiative sink eps_rear_eff: 0.15 -> 0.85
    m_rad = MountingSpec("M_RAD", "rad", 15.0, base_mount.h_rear_w_m2k, 0.85)
    d_rad = abs(solve_critical_heat_flux(base_lam, m_rad)["q_cr_kw_m2"] - q0)

    # Lever 3: polymer chemistry T_ig: EVA (350 C) -> POE (395 C)
    d_poly = abs(solve_critical_heat_flux(lams["GG_POE"], base_mount)["q_cr_kw_m2"] - q0)

    # Lever 4: front glass thickness: 2.0 mm -> 4.0 mm
    g2 = LayerSpec("fg2", 0.0020, 1.05, 2500.0, 840.0)
    g4 = LayerSpec("fg4", 0.0040, 1.05, 2500.0, 840.0)
    lam_g2 = LaminateSpec("G2", "g2", (g2, base_lam.layers[1], base_lam.layers[2]), base_lam.t_ig_c, base_lam.ea_j_mol, base_lam.a_pre_s1)
    lam_g4 = LaminateSpec("G4", "g4", (g4, base_lam.layers[1], base_lam.layers[2]), base_lam.t_ig_c, base_lam.ea_j_mol, base_lam.a_pre_s1)
    d_glass = abs(
        solve_critical_heat_flux(lam_g4, mounts["VENTILATED_VHF"])["q_cr_kw_m2"]
        - solve_critical_heat_flux(lam_g2, mounts["VENTILATED_VHF"])["q_cr_kw_m2"]
    )

    tot = d_conv + d_rad + d_poly + d_glass
    return {
        "delta_rear_convection_kw_m2": d_conv,
        "delta_rear_radiation_kw_m2": d_rad,
        "delta_polymer_chemistry_kw_m2": d_poly,
        "delta_front_glass_thickness_kw_m2": d_glass,
        "share_rear_convection_pct": 100.0 * d_conv / tot,
        "share_rear_radiation_pct": 100.0 * d_rad / tot,
        "share_polymer_chemistry_pct": 100.0 * d_poly / tot,
        "share_front_glass_thickness_pct": 100.0 * d_glass / tot,
    }


def run_benchmark_suite() -> Dict[str, object]:
    lams = build_laminates()
    mounts = build_mountings()
    flux_grid = [25.0, 35.0, 45.0, 60.0, 75.0]

    critical_table: Dict[str, Dict[str, float]] = {}
    transient_matrix: Dict[str, Dict[str, Dict[str, float]]] = {}
    scaling_exponents: Dict[str, Dict[str, float]] = {}
    max_energy_err = 0.0

    for l_key, lam in lams.items():
        for m_key, mount in mounts.items():
            combo = f"{l_key}__{m_key}"
            cr = solve_critical_heat_flux(lam, mount)
            cr["z_crit_plume_m"] = external_plume_critical_height_m(cr["q_cr_kw_m2"])
            critical_table[combo] = cr

            transient_matrix[combo] = {}
            xs: List[float] = []
            ys: List[float] = []
            for q in flux_grid:
                res = simulate_transient_ignition(lam, mount, q)
                transient_matrix[combo][f"{int(q)}kW"] = res
                if res["max_energy_err_j_m2"] > max_energy_err:
                    max_energy_err = res["max_energy_err_j_m2"]
                if q >= 45.0 and (res["t_ig_s"] is not None) and q > cr["q_cr_kw_m2"]:
                    xs.append(math.log(q - cr["q_cr_kw_m2"]))
                    ys.append(math.log(res["t_ig_s"]))
            # Power-law slope t_ig ~ (q - q_cr)^(-gamma)
            if len(xs) >= 2:
                x_arr = np.array(xs)
                y_arr = np.array(ys)
                slope, intercept = np.polyfit(x_arr, y_arr, 1)
                y_hat = slope * x_arr + intercept
                ss_res = float(np.sum((y_arr - y_hat) ** 2))
                ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
                r2 = 1.0 - ss_res / max(ss_tot, 1.0e-12)
                scaling_exponents[combo] = {"gamma": float(-slope), "r2": float(r2)}

    gci = roache_gci_3grid(lams["GG_POE"], mounts["VENTILATED_VHF"], 60.0)
    sens = orthogonal_sensitivity_qcr()

    # Deterministic replay check
    r1 = simulate_transient_ignition(lams["GG_POE"], mounts["VENTILATED_VHF"], 60.0)["t_ig_s"]
    r2 = simulate_transient_ignition(lams["GG_POE"], mounts["VENTILATED_VHF"], 60.0)["t_ig_s"]
    replay_drift = abs(r1 - r2)

    return {
        "critical_table": critical_table,
        "transient_matrix": transient_matrix,
        "scaling_exponents": scaling_exponents,
        "gci": gci,
        "sensitivity": sens,
        "max_energy_err_j_m2": max_energy_err,
        "deterministic_replay_drift_s": replay_drift,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark_suite(), indent=2, allow_nan=False))
