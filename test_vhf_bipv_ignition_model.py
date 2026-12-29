"""Comprehensive Physics, Conservation, and Regression Suite."""

from __future__ import annotations

import math
import pytest

import vhf_bipv_ignition_model as mod


def test_laminate_and_mounting_definitions():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    assert set(lams.keys()) == {"GG_POE", "GG_EVA", "GB_EVA"}
    assert set(mounts.keys()) == {"SEALED", "VENTILATED_VHF"}
    assert lams["GG_POE"].t_ig_c == 395.0
    assert lams["GG_EVA"].t_ig_c == 350.0
    assert lams["GB_EVA"].layers[2].thickness_m == pytest.approx(0.00035)
    assert mounts["SEALED"].h_rear_w_m2k == 2.0
    assert mounts["VENTILATED_VHF"].h_rear_w_m2k == 18.0


def test_heat_loss_functions_exact():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    assert mod.rear_heat_loss_w_m2(mod.T_INF_K, mounts["SEALED"]) == pytest.approx(0.0, abs=1e-12)
    assert mod.front_heat_loss_w_m2(mod.T_INF_K, lams["GG_POE"], mounts["SEALED"]) == pytest.approx(0.0, abs=1e-12)
    q_r_sealed = mod.rear_heat_loss_w_m2(500.0, mounts["SEALED"])
    q_r_vent = mod.rear_heat_loss_w_m2(500.0, mounts["VENTILATED_VHF"])
    assert q_r_vent > 5.0 * q_r_sealed
    expected_q_r_vent = 18.0 * (500.0 - mod.T_INF_K) + 0.85 * mod.SIGMA_SB * (500.0**4 - mod.T_INF_K**4)
    assert q_r_vent == pytest.approx(expected_q_r_vent, rel=1e-12)


def test_critical_heat_flux_monotonicity_and_exact_values():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    cr_poe_s = mod.solve_critical_heat_flux(lams["GG_POE"], mounts["SEALED"])
    cr_poe_v = mod.solve_critical_heat_flux(lams["GG_POE"], mounts["VENTILATED_VHF"])
    cr_eva_s = mod.solve_critical_heat_flux(lams["GG_EVA"], mounts["SEALED"])
    cr_eva_v = mod.solve_critical_heat_flux(lams["GG_EVA"], mounts["VENTILATED_VHF"])

    assert cr_poe_v["q_cr_kw_m2"] > cr_poe_s["q_cr_kw_m2"] + 10.0
    assert cr_eva_v["q_cr_kw_m2"] > cr_eva_s["q_cr_kw_m2"] + 9.0
    assert cr_poe_v["q_cr_kw_m2"] > cr_eva_v["q_cr_kw_m2"] + 5.0
    assert cr_poe_s["q_cr_kw_m2"] == pytest.approx(19.90, abs=0.05)
    assert cr_poe_v["q_cr_kw_m2"] == pytest.approx(32.08, abs=0.05)
    assert cr_eva_s["q_cr_kw_m2"] == pytest.approx(15.78, abs=0.05)
    assert cr_eva_v["q_cr_kw_m2"] == pytest.approx(25.69, abs=0.05)
    assert cr_poe_v["t_front_ss_c"] > lams["GG_POE"].t_ig_c > cr_poe_v["t_rear_ss_c"] > 20.0
    assert cr_poe_v["bi_rear"] > 5.0 * cr_poe_s["bi_rear"]
    assert cr_poe_v["pi_cool"] > 5.0 * cr_poe_s["pi_cool"]


def test_critical_heat_flux_steady_state_energy_balance():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    lam = lams["GG_POE"]
    mount = mounts["VENTILATED_VHF"]
    cr = mod.solve_critical_heat_flux(lam, mount)
    t_s = cr["t_front_ss_c"] + 273.15
    t_r = cr["t_rear_ss_c"] + 273.15
    q_in = lam.alpha_front * cr["q_cr_kw_m2"] * 1000.0
    q_out = mod.front_heat_loss_w_m2(t_s, lam, mount) + mod.rear_heat_loss_w_m2(t_r, mount)
    assert abs(q_in - q_out) < 1e-6


def test_grid_construction_and_conservation():
    lam = mod.build_laminates()["GG_POE"]
    dx, k, rcp, poly_idx = mod.build_grid(lam, (8, 4, 8))
    assert dx.size == 20
    assert poly_idx == 8
    total_thk = sum(layer.thickness_m for layer in lam.layers)
    assert float(dx.sum()) == pytest.approx(total_thk, rel=1e-12)
    assert k[0] == pytest.approx(1.05)
    assert k[poly_idx] == pytest.approx(0.24)
    assert rcp[0] == pytest.approx(2500.0 * 840.0)


def test_subcritical_exposure_does_not_ignite_ventilated_vhf():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    res = mod.simulate_transient_ignition(lams["GG_POE"], mounts["VENTILATED_VHF"], 25.0)
    assert res["t_ig_s"] is None
    assert res["t_poly_end_c"] < lams["GG_POE"].t_ig_c
    assert res["max_energy_err_j_m2"] < 1e-6


def test_supercritical_ignition_monotonic_with_flux():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    t45 = mod.simulate_transient_ignition(lams["GG_POE"], mounts["VENTILATED_VHF"], 45.0)["t_ig_s"]
    t60 = mod.simulate_transient_ignition(lams["GG_POE"], mounts["VENTILATED_VHF"], 60.0)["t_ig_s"]
    t75 = mod.simulate_transient_ignition(lams["GG_POE"], mounts["VENTILATED_VHF"], 75.0)["t_ig_s"]
    assert t45 is not None and t60 is not None and t75 is not None
    assert t45 > t60 > t75 > 0.0
    assert t45 == pytest.approx(217.5, abs=0.5)
    assert t60 == pytest.approx(137.2, abs=0.5)
    assert t75 == pytest.approx(100.6, abs=0.5)


def test_ventilated_vhf_extends_ignition_delay_and_pyrolysis():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    s_res = mod.simulate_transient_ignition(lams["GG_POE"], mounts["SEALED"], 45.0)
    v_res = mod.simulate_transient_ignition(lams["GG_POE"], mounts["VENTILATED_VHF"], 45.0)
    assert v_res["t_ig_s"] > s_res["t_ig_s"] + 25.0
    assert v_res["t_pyr_s"] > s_res["t_pyr_s"] + 20.0


def test_glass_glass_outperforms_glass_backsheet_ignition_delay():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    gb = mod.simulate_transient_ignition(lams["GB_EVA"], mounts["SEALED"], 60.0)
    gg = mod.simulate_transient_ignition(lams["GG_EVA"], mounts["SEALED"], 60.0)
    gg_poe = mod.simulate_transient_ignition(lams["GG_POE"], mounts["VENTILATED_VHF"], 60.0)
    assert gg_poe["t_ig_s"] > gg["t_ig_s"] > gb["t_ig_s"]
    assert gb["t_ig_s"] == pytest.approx(70.6, abs=0.5)
    assert gg["t_ig_s"] == pytest.approx(105.3, abs=0.5)


def test_discrete_energy_conservation_machine_tight():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    res = mod.simulate_transient_ignition(lams["GG_EVA"], mounts["VENTILATED_VHF"], 75.0)
    assert res["max_energy_err_j_m2"] < 1.0e-7


def test_external_plume_critical_height_exact():
    assert mod.external_plume_critical_height_m(75.0, 75.0, 1.60) == 0.0
    assert mod.external_plume_critical_height_m(80.0, 75.0, 1.60) == 0.0
    z_poe_v = mod.external_plume_critical_height_m(32.08, 75.0, 1.60)
    z_eva_s = mod.external_plume_critical_height_m(15.78, 75.0, 1.60)
    assert z_eva_s > 2.0 * z_poe_v
    assert z_poe_v == pytest.approx(1.06, abs=0.02)
    assert z_eva_s == pytest.approx(2.48, abs=0.02)


def test_roache_3grid_convergence_below_1_percent():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    gci = mod.roache_gci_3grid(lams["GG_POE"], mounts["VENTILATED_VHF"], 60.0)
    assert gci["t_ig_coarse_s"] > gci["t_ig_medium_s"] > gci["t_ig_fine_s"]
    assert gci["observed_order_p"] == pytest.approx(0.97, abs=0.05)
    assert gci["gci_fine_pct"] < 0.25


def test_orthogonal_sensitivity_decomposition_sums_to_100():
    sens = mod.orthogonal_sensitivity_qcr()
    total_pct = (
        sens["share_rear_convection_pct"]
        + sens["share_rear_radiation_pct"]
        + sens["share_polymer_chemistry_pct"]
        + sens["share_front_glass_thickness_pct"]
    )
    assert total_pct == pytest.approx(100.0, abs=1e-9)
    assert sens["share_rear_convection_pct"] == pytest.approx(34.74, abs=0.1)
    assert sens["share_rear_radiation_pct"] == pytest.approx(32.35, abs=0.1)
    assert sens["share_polymer_chemistry_pct"] == pytest.approx(24.78, abs=0.1)
    assert sens["share_front_glass_thickness_pct"] == pytest.approx(8.12, abs=0.1)


def test_scaling_exponents_and_rear_biot_shift():
    suite = mod.run_benchmark_suite()
    exps = suite["scaling_exponents"]
    assert exps["GG_POE__SEALED"]["gamma"] > exps["GG_POE__VENTILATED_VHF"]["gamma"]
    assert exps["GG_EVA__SEALED"]["gamma"] > exps["GG_EVA__VENTILATED_VHF"]["gamma"]
    assert exps["GG_POE__VENTILATED_VHF"]["r2"] > 0.995
    assert suite["max_energy_err_j_m2"] < 1.0e-7
    assert suite["deterministic_replay_drift_s"] == 0.0


def test_tridiagonal_solver_exact():
    import numpy as np
    a = np.array([-1.0, -1.0, -1.0])
    b = np.array([4.0, 4.0, 4.0, 4.0])
    c = np.array([-1.0, -1.0, -1.0])
    d = np.array([1.0, 2.0, 3.0, 4.0])
    x = mod._solve_tridiagonal(a, b, c, d)
    A = np.diag(b) + np.diag(a, -1) + np.diag(c, 1)
    assert np.allclose(A @ x, d, atol=1e-12)


def test_deterministic_replay_exact():
    lams = mod.build_laminates()
    mounts = mod.build_mountings()
    a = mod.simulate_transient_ignition(lams["GG_EVA"], mounts["SEALED"], 45.0)
    b = mod.simulate_transient_ignition(lams["GG_EVA"], mounts["SEALED"], 45.0)
    assert a == b
