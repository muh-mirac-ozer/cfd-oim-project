"""Run CFD Benchmark Experiments (Exp 1A subproblems, Exp 1B coupled OpenFOAM TO, Exp 1C proximal ablation)."""

from __future__ import annotations

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from baselines import (
    eval_discrete_objective,
    normalize_sensitivity,
    run_ramp_simp_cfd,
    solve_milp_highs,
    solve_sa_dense,
    solve_sa_sparse,
    solve_sdm_qoim_c,
)
from openfoam_io import CASE_SPECS, OpenFOAMCaseRunner, REPO_ROOT, build_port_mask, get_openfoam_env

RESULTS_DIR = REPO_ROOT / "results"
W_PERIM = 0.15
ALPHA_MAX = 1e4

PROX_N_ITERS = 25
PROX_EMA_BETA = 0.6
PROX_ALPHA0 = 10.0
PROX_RAMP_ITERS = 22
PROX_LAMBDA_TR = 0.15
PROX_START_IT = 8
PROX_RAMP_LEN = 4


def _method_label(bits: int) -> str:
    return "SDM-QOIM-FP64" if bits == 0 else f"SDM-QOIM-{bits}bit"


def _prox_method_label(bits: int) -> str:
    return "SDM-QOIM-Prox-FP64" if bits == 0 else f"SDM-QOIM-Prox-{bits}bit"


def run_exp1a() -> None:
    print("\n=== EXPERIMENT 1A: Real CFD Subproblem Benchmark (30 Seeds) ===")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = list(range(30))

    cases_1a = [
        ("pipe_bend_2d", 20, 20, 20.0),
        ("pipe_bend_2d", 20, 20, 100.0),
        ("double_pipe_2d", 30, 20, 20.0),
        ("double_pipe_2d", 30, 20, 100.0),
    ]
    stage_iters = {2: "early", 10: "mid", 24: "late"}

    raw_rows: List[Dict[str, object]] = []
    fields_archive: Dict[str, np.ndarray] = {}

    for case_name, nx, ny, re_val in cases_1a:
        spec = CASE_SPECS[case_name]
        v_target = int(round(spec.vf_target * nx * ny))
        fixed = build_port_mask(case_name, nx, ny)
        work_dir = Path(f"/tmp/cfd_oim_work/exp1a_traj_{case_name}_Re{int(re_val)}")

        print(f"Generating real OpenFOAM trajectory: {case_name} {nx}x{ny} Re={int(re_val)}")
        traj = run_ramp_simp_cfd(
            case_name=case_name,
            nx=nx,
            ny=ny,
            reynolds=re_val,
            work_dir=work_dir,
            alpha_max=ALPHA_MAX,
            n_iters=30,
            capture_iters=list(stage_iters.keys()),
        )

        for it, stage_name in stage_iters.items():
            sens = traj["captured_sens"][it]
            fields_archive[f"{case_name}_Re{int(re_val)}_{stage_name}_sens"] = sens
            c, g_ref = normalize_sensitivity(sens, fixed)
            fields_archive[f"{case_name}_Re{int(re_val)}_{stage_name}_c"] = c

            milp = solve_milp_highs(c, W_PERIM, v_target, fixed, time_limit=60.0)
            f_star = float(milp["objective_F"])
            print(
                f"  [{case_name} Re={int(re_val)} {stage_name}] "
                f"MILP F*={f_star:.4f} (vol={milp['vol_fluid']}/{v_target}, {milp['wall_ms']:.1f} ms)"
            )
            raw_rows.append(
                {
                    "geometry": case_name,
                    "nx": nx,
                    "ny": ny,
                    "Re": int(re_val),
                    "stage": stage_name,
                    "method": "HiGHS-MILP",
                    "bits": -1,
                    "seed": 0,
                    "objective_F": f_star,
                    "F_star": f_star,
                    "gap_pct": 0.0,
                    "vol_fluid": milp["vol_fluid"],
                    "vol_target": v_target,
                    "vol_err": milp["vol_err"],
                    "abs_vol_err": abs(int(milp["vol_err"])),
                    "feasible": int(abs(int(milp["vol_err"])) <= 1),
                    "wall_ms": float(milp["wall_ms"]),
                    "g_ref": g_ref,
                }
            )

            # SA-Dense (30 seeds)
            sa_d_list = solve_sa_dense(c, W_PERIM, v_target, fixed, seeds=seeds, num_sweeps=300)
            for r in sa_d_list:
                f_val = float(r["objective_F"])
                verr = int(r["vol_err"])
                raw_rows.append(
                    {
                        "geometry": case_name,
                        "nx": nx,
                        "ny": ny,
                        "Re": int(re_val),
                        "stage": stage_name,
                        "method": "SA-Dense",
                        "bits": -1,
                        "seed": int(r["seed"]),
                        "objective_F": f_val,
                        "F_star": f_star,
                        "gap_pct": (f_val - f_star) / abs(f_star) * 100.0,
                        "vol_fluid": int(r["vol_fluid"]),
                        "vol_target": v_target,
                        "vol_err": verr,
                        "abs_vol_err": abs(verr),
                        "feasible": int(abs(verr) <= 1),
                        "wall_ms": float(r["wall_ms"]),
                        "g_ref": g_ref,
                    }
                )

            # SA-Sparse (30 seeds)
            sa_s_list = solve_sa_sparse(
                c, W_PERIM, v_target, fixed, seeds=seeds, dual_iters=16, num_sweeps=300
            )
            for r in sa_s_list:
                f_val = float(r["objective_F"])
                verr = int(r["vol_err"])
                raw_rows.append(
                    {
                        "geometry": case_name,
                        "nx": nx,
                        "ny": ny,
                        "Re": int(re_val),
                        "stage": stage_name,
                        "method": "SA-Sparse",
                        "bits": -1,
                        "seed": int(r["seed"]),
                        "objective_F": f_val,
                        "F_star": f_star,
                        "gap_pct": (f_val - f_star) / abs(f_star) * 100.0,
                        "vol_fluid": int(r["vol_fluid"]),
                        "vol_target": v_target,
                        "vol_err": verr,
                        "abs_vol_err": abs(verr),
                        "feasible": int(abs(verr) <= 1),
                        "wall_ms": float(r["wall_ms"]),
                        "g_ref": g_ref,
                    }
                )

            # SDM-QOIM for 3, 4, 6, 8, FP64 (30 seeds each in OpenMP batch)
            for bits in (3, 4, 6, 8, 0):
                df_oim, _ = solve_sdm_qoim_c(
                    c, W_PERIM, v_target, fixed, bits=bits, seed_start=0, n_seeds=30
                )
                label = _method_label(bits)
                for row in df_oim.itertuples(index=False):
                    f_val = float(row.objective_F)
                    verr = int(row.vol_err)
                    raw_rows.append(
                        {
                            "geometry": case_name,
                            "nx": nx,
                            "ny": ny,
                            "Re": int(re_val),
                            "stage": stage_name,
                            "method": label,
                            "bits": bits,
                            "seed": int(row.seed),
                            "objective_F": f_val,
                            "F_star": f_star,
                            "gap_pct": (f_val - f_star) / abs(f_star) * 100.0,
                            "vol_fluid": int(row.vol_fluid),
                            "vol_target": v_target,
                            "vol_err": verr,
                            "abs_vol_err": abs(verr),
                            "feasible": int(abs(verr) <= 1),
                            "wall_ms": float(row.wall_ms),
                            "g_ref": g_ref,
                        }
                    )

    df_raw = pd.DataFrame(raw_rows)
    raw_path = RESULTS_DIR / "exp1a_subproblem_raw.csv"
    df_raw.to_csv(raw_path, index=False)

    # Aggregated median/IQR statistics per (geometry, Re, stage, method) and overall
    def _agg(grp: pd.DataFrame) -> pd.Series:
        q25_g, q50_g, q75_g = np.percentile(grp["gap_pct"], [25, 50, 75])
        q25_v, q50_v, q75_v = np.percentile(grp["abs_vol_err"], [25, 50, 75])
        q25_t, q50_t, q75_t = np.percentile(grp["wall_ms"], [25, 50, 75])
        return pd.Series(
            {
                "n_runs": len(grp),
                "median_gap_pct": q50_g,
                "iqr_gap_pct": q75_g - q25_g,
                "median_abs_vol_err": q50_v,
                "iqr_abs_vol_err": q75_v - q25_v,
                "feasible_pct": 100.0 * grp["feasible"].mean(),
                "median_wall_ms": q50_t,
                "iqr_wall_ms": q75_t - q25_t,
            }
        )

    df_by_case = (
        df_raw.groupby(["geometry", "Re", "stage", "method"], sort=False)
        .apply(_agg, include_groups=False)
        .reset_index()
    )
    df_overall = (
        df_raw.groupby(["method"], sort=False)
        .apply(_agg, include_groups=False)
        .reset_index()
    )
    df_overall.insert(0, "geometry", "ALL")
    df_overall.insert(1, "Re", 0)
    df_overall.insert(2, "stage", "ALL")

    df_stats = pd.concat([df_overall, df_by_case], ignore_index=True)
    stats_path = RESULTS_DIR / "exp1a_subproblem_stats.csv"
    df_stats.to_csv(stats_path, index=False)
    np.savez_compressed("/tmp/cfd_oim_work/exp1a_fields.npz", **fields_archive)

    print("\n--- Exp 1A Overall Summary ---")
    print(df_overall[["method", "median_gap_pct", "iqr_gap_pct", "median_abs_vol_err", "feasible_pct", "median_wall_ms"]].to_string(index=False))


def _cache_path(task: Tuple[str, int, int, float, str, int, int]) -> Path:
    case_name, nx, ny, re_val, method_kind, bits, seed = task
    cache_dir = Path("/tmp/cfd_oim_work/exp1b_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{case_name}_{nx}x{ny}_Re{int(re_val)}_{method_kind}_b{bits}_s{seed}.pkl"


def _run_one_coupled_job(task: Tuple[str, int, int, float, str, int, int]) -> Dict[str, object]:
    """Worker function for parallel Experiment 1B runs with checkpointing and relaxation fallback."""
    cache_file = _cache_path(task)
    if cache_file.exists():
        with cache_file.open("rb") as fp:
            return pickle.load(fp)

    case_name, nx, ny, re_val, method_kind, bits, seed = task
    spec = CASE_SPECS[case_name]
    n = nx * ny
    v_target = int(round(spec.vf_target * n))
    fixed = build_port_mask(case_name, nx, ny)
    work_dir = Path(f"/tmp/cfd_oim_work/exp1b_{case_name}_Re{int(re_val)}_{method_kind}_b{bits}_s{seed}")

    if method_kind == "RAMP-SIMP":
        res = run_ramp_simp_cfd(
            case_name=case_name,
            nx=nx,
            ny=ny,
            reynolds=re_val,
            work_dir=work_dir,
            alpha_max=ALPHA_MAX,
            n_iters=30,
        )
        traces = []
        for t in res["traces"]:
            traces.append(
                {
                    "geometry": case_name,
                    "nx": nx,
                    "ny": ny,
                    "Re": int(re_val),
                    "method": "RAMP-SIMP",
                    "bits": -1,
                    "seed": 0,
                    "iter": int(t["iter"]),
                    "J": float(t["J"]),
                    "delta_p": float(t["delta_p"]),
                    "Vf": float(t["Vf"]),
                    "solver_ms": float(t["solver_ms"]),
                }
            )
        summary = {
            "geometry": case_name,
            "nx": nx,
            "ny": ny,
            "Re": int(re_val),
            "method": "RAMP-SIMP",
            "bits": -1,
            "seed": 0,
            "J_binary": float(res["J_binary"]),
            "delta_p_binary": float(res["delta_p_binary"]),
            "J_continuous": float(res["J_continuous"]),
            "Vf_actual": float(res["Vf_actual"]),
            "Vf_err": float(res["Vf_err"]),
            "M_nd": float(res["M_nd"]),
            "adjoint_fallback_iters": 0,
            "solver_ms_per_iter": float(res["solver_ms_per_iter"]),
            "total_wall_s": float(res["total_wall_s"]),
        }
        out = {
            "summary": summary,
            "traces": traces,
            "x_bin": res["x_bin"],
            "gamma": res["gamma_final"],
            "Ux": res["Ux_bin"],
            "Uy": res["Uy_bin"],
        }
        with cache_file.open("wb") as fp:
            pickle.dump(out, fp)
        return out

    # Discrete coupled loop (SA-Sparse or SDM-QOIM)
    t_wall0 = time.perf_counter()
    n_iters = 15
    alpha_sched = [100.0, 300.0, 1000.0, 3000.0] + [ALPHA_MAX] * (n_iters - 4)
    method_label = "SA-Sparse" if method_kind == "SA-Sparse" else _method_label(bits)

    div_scheme = "bounded Gauss upwind" if re_val >= 100.0 else "Gauss linear"
    runner = OpenFOAMCaseRunner(
        case_name=case_name,
        nx=nx,
        ny=ny,
        reynolds=re_val,
        work_dir=work_dir,
        primal_tol=1e-6,
        adjoint_tol=1e-6,
        max_primal_iter=1500,
        max_adjoint_iter=1500,
        div_scheme=div_scheme,
    )

    alpha_curr = np.full((nx, ny), 50.0, dtype=np.float64)
    alpha_curr[fixed == 1] = 0.0
    traces: List[Dict[str, object]] = []
    solver_times: List[float] = []
    x_bin = (fixed == 1).astype(np.int32)
    prev_sens = np.zeros((nx, ny), dtype=np.float64)
    adjoint_fallback_iters = 0

    try:
        for it in range(n_iters):
            try:
                res = runner.solve(alpha_curr, primal_only=False, write_cell_summary=True, write_fields=True)
            except RuntimeError:
                runner.reset_fields()
                try:
                    res = runner.solve(alpha_curr, primal_only=False, write_cell_summary=True, write_fields=True)
                except RuntimeError:
                    runner.reset_fields()
                    runner.set_relaxation(0.15, 0.4)
                    try:
                        res = runner.solve(alpha_curr, primal_only=False, write_cell_summary=True, write_fields=True)
                    except RuntimeError:
                        # Adjoint ill-conditioned on severe 3-bit blockage: fallback to primal-only J
                        adjoint_fallback_iters += 1
                        runner.reset_fields()
                        res = runner.solve(alpha_curr, primal_only=True, write_cell_summary=True, write_fields=True)
                        res["sensitivity"] = prev_sens.copy()
                    runner.set_relaxation(0.3, 0.7)
            runner.warm_start_from_time1()
            sens = res["sensitivity"]
            assert isinstance(sens, np.ndarray)
            prev_sens = sens.copy()
            c, _ = normalize_sensitivity(sens, fixed)
            seed_it = (seed * 101 + it) & 0x7FFFFFFF

            if method_kind == "SA-Sparse":
                sa_out = solve_sa_sparse(
                    c, W_PERIM, v_target, fixed, seeds=[seed_it], dual_iters=14, num_sweeps=300
                )[0]
                x_bin = sa_out["x"]
                sol_ms = float(sa_out["wall_ms"])
            else:
                df_oim, x_bin = solve_sdm_qoim_c(
                    c, W_PERIM, v_target, fixed, bits=bits, seed_start=seed_it, n_seeds=1
                )
                sol_ms = float(df_oim["wall_ms"].iloc[0])

            solver_times.append(sol_ms)
            a_sol = alpha_sched[it]
            alpha_curr = np.where(x_bin == 1, 0.0, a_sol)
            traces.append(
                {
                    "geometry": case_name,
                    "nx": nx,
                    "ny": ny,
                    "Re": int(re_val),
                    "method": method_label,
                    "bits": bits,
                    "seed": seed,
                    "iter": it,
                    "J": float(res["J"]),
                    "delta_p": float(res["delta_p"]),
                    "Vf": float(np.mean(x_bin)),
                    "solver_ms": sol_ms,
                }
            )

        # Clean binary evaluation at alpha_max = 1e4
        runner.reset_fields()
        alpha_final = np.where(x_bin == 1, 0.0, ALPHA_MAX)
        try:
            fin = runner.solve(alpha_final, primal_only=True, write_cell_summary=True)
        except RuntimeError:
            runner.reset_fields()
            runner.set_relaxation(0.15, 0.4)
            fin = runner.solve(alpha_final, primal_only=True, write_cell_summary=True)
            runner.set_relaxation(0.3, 0.7)
        total_wall_s = time.perf_counter() - t_wall0
        vf_act = float(np.mean(x_bin))
        summary = {
            "geometry": case_name,
            "nx": nx,
            "ny": ny,
            "Re": int(re_val),
            "method": method_label,
            "bits": bits,
            "seed": seed,
            "J_binary": float(fin["J"]),
            "delta_p_binary": float(fin["delta_p"]),
            "J_continuous": float(fin["J"]),
            "Vf_actual": vf_act,
            "Vf_err": vf_act - spec.vf_target,
            "M_nd": 0.0,
            "adjoint_fallback_iters": adjoint_fallback_iters,
            "solver_ms_per_iter": float(np.mean(solver_times)),
            "total_wall_s": total_wall_s,
        }
        out = {
            "summary": summary,
            "traces": traces,
            "x_bin": x_bin,
            "gamma": x_bin.astype(np.float64),
            "Ux": fin["Ux"],
            "Uy": fin["Uy"],
        }
        with cache_file.open("wb") as fp:
            pickle.dump(out, fp)
        return out
    finally:
        runner.cleanup()


def run_exp1b(max_workers: int = 6) -> None:
    print(f"\n=== EXPERIMENT 1B: Full Closed-Loop Coupled OpenFOAM TO (workers={max_workers}) ===")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Warm up OpenFOAM env cache in parent
    get_openfoam_env()

    cases_1b = [
        ("pipe_bend_2d", 40, 40, 20.0),
        ("pipe_bend_2d", 40, 40, 100.0),
        ("double_pipe_2d", 60, 40, 20.0),
        ("double_pipe_2d", 60, 40, 100.0),
    ]

    tasks: List[Tuple[str, int, int, float, str, int, int]] = []
    for case_name, nx, ny, re_val in cases_1b:
        tasks.append((case_name, nx, ny, re_val, "RAMP-SIMP", -1, 0))
        for seed in range(10):
            tasks.append((case_name, nx, ny, re_val, "SA-Sparse", -1, seed))
            for bits in (3, 4, 6, 8, 0):
                tasks.append((case_name, nx, ny, re_val, "SDM-QOIM", bits, seed))

    print(f"Total Experiment 1B closed-loop OpenFOAM jobs: {len(tasks)}")
    t0 = time.perf_counter()

    summaries: List[Dict[str, object]] = []
    all_traces: List[Dict[str, object]] = []
    # Store per-(case, Re, method) job results temporarily to pick median-J snapshot
    snapshot_pool: Dict[Tuple[str, int, str], List[Dict[str, object]]] = {}

    done_count = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_run_one_coupled_job, t): t for t in tasks}
        for fut in as_completed(future_map):
            t = future_map[fut]
            out = fut.result()
            done_count += 1
            s = out["summary"]
            summaries.append(s)
            all_traces.extend(out["traces"])

            m_name = str(s["method"])
            if m_name in ("RAMP-SIMP", "SA-Sparse", "SDM-QOIM-4bit", "SDM-QOIM-6bit"):
                key = (str(s["geometry"]), int(s["Re"]), m_name)
                snapshot_pool.setdefault(key, []).append(out)

            if done_count % 20 == 0 or done_count == len(tasks):
                elapsed = time.perf_counter() - t0
                print(
                    f"  Progress: {done_count}/{len(tasks)} jobs "
                    f"({elapsed:.1f}s elapsed) | last={s['geometry']} Re={s['Re']} {s['method']} s={s['seed']} J={s['J_binary']:.5f}"
                )

    df_sum = pd.DataFrame(summaries).sort_values(["geometry", "Re", "method", "seed"]).reset_index(drop=True)
    df_tr = pd.DataFrame(all_traces).sort_values(["geometry", "Re", "method", "seed", "iter"]).reset_index(drop=True)
    df_sum.to_csv(RESULTS_DIR / "exp1b_coupled_cfd.csv", index=False)
    df_tr.to_csv(RESULTS_DIR / "exp1b_convergence_traces.csv", index=False)

    # Save median-J snapshots for Fig 3
    snap_dict: Dict[str, np.ndarray] = {}
    for (geom, re_val, m_name), items in snapshot_pool.items():
        items_sorted = sorted(items, key=lambda d: float(d["summary"]["J_binary"]))
        med_item = items_sorted[len(items_sorted) // 2]
        prefix = f"{geom}_Re{re_val}_{m_name}".replace("-", "_")
        snap_dict[f"{prefix}_xbin"] = med_item["x_bin"]
        snap_dict[f"{prefix}_gamma"] = med_item["gamma"]
        snap_dict[f"{prefix}_Ux"] = med_item["Ux"]
        snap_dict[f"{prefix}_Uy"] = med_item["Uy"]
    np.savez_compressed(RESULTS_DIR / "exp1b_topology_snapshots.npz", **snap_dict)

    print("\n--- Exp 1B Summary (Median across seeds) ---")
    med_tbl = (
        df_sum.groupby(["geometry", "Re", "method"], sort=False)
        .agg(
            med_J_bin=("J_binary", "median"),
            iqr_J_bin=("J_binary", lambda s: np.percentile(s, 75) - np.percentile(s, 25)),
            med_dp=("delta_p_binary", "median"),
            med_Vf_err=("Vf_err", lambda s: np.median(np.abs(s))),
            med_M_nd=("M_nd", "median"),
            med_solver_ms=("solver_ms_per_iter", "median"),
        )
        .reset_index()
    )
    print(med_tbl.to_string(index=False))


def _cache_path_1c(task: Tuple[str, int, int, float, int, int]) -> Path:
    case_name, nx, ny, re_val, bits, seed = task
    cache_dir = Path("/tmp/cfd_oim_work/exp1c_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{case_name}_{nx}x{ny}_Re{int(re_val)}_prox_b{bits}_s{seed}.pkl"


def _run_one_prox_job(task: Tuple[str, int, int, float, int, int]) -> Dict[str, object]:
    """Worker for parallel Experiment 1C (SDM-QOIM-Prox with EMA + proximal trust-region bias)."""
    cache_file = _cache_path_1c(task)
    if cache_file.exists():
        with cache_file.open("rb") as fp:
            return pickle.load(fp)

    case_name, nx, ny, re_val, bits, seed = task
    spec = CASE_SPECS[case_name]
    n = nx * ny
    v_target = int(round(spec.vf_target * n))
    fixed = build_port_mask(case_name, nx, ny)
    work_dir = Path(f"/tmp/cfd_oim_work/exp1c_{case_name}_Re{int(re_val)}_b{bits}_s{seed}")

    t_wall0 = time.perf_counter()
    alpha_sched = (
        np.geomspace(PROX_ALPHA0, ALPHA_MAX, PROX_RAMP_ITERS).tolist()
        + [ALPHA_MAX] * (PROX_N_ITERS - PROX_RAMP_ITERS)
    )
    method_label = _prox_method_label(bits)
    div_scheme = "bounded Gauss upwind" if re_val >= 100.0 else "Gauss linear"

    runner = OpenFOAMCaseRunner(
        case_name=case_name,
        nx=nx,
        ny=ny,
        reynolds=re_val,
        work_dir=work_dir,
        primal_tol=1e-6,
        adjoint_tol=1e-6,
        max_primal_iter=1500,
        max_adjoint_iter=1500,
        div_scheme=div_scheme,
    )

    alpha_curr = np.full((nx, ny), PROX_ALPHA0, dtype=np.float64)
    alpha_curr[fixed == 1] = 0.0
    traces: List[Dict[str, object]] = []
    solver_times: List[float] = []
    x_bin = (fixed == 1).astype(np.int32)
    prev_sens = np.zeros((nx, ny), dtype=np.float64)
    c_ema: np.ndarray | None = None
    c_eff = np.zeros((nx, ny), dtype=np.float64)
    s_prev = np.zeros((nx, ny), dtype=np.float64)
    adjoint_fallback_iters = 0

    try:
        for it in range(PROX_N_ITERS):
            try:
                res = runner.solve(alpha_curr, primal_only=False, write_cell_summary=True, write_fields=True)
            except RuntimeError:
                runner.reset_fields()
                try:
                    res = runner.solve(alpha_curr, primal_only=False, write_cell_summary=True, write_fields=True)
                except RuntimeError:
                    runner.reset_fields()
                    runner.set_relaxation(0.15, 0.4)
                    try:
                        res = runner.solve(alpha_curr, primal_only=False, write_cell_summary=True, write_fields=True)
                    except RuntimeError:
                        adjoint_fallback_iters += 1
                        runner.reset_fields()
                        res = runner.solve(alpha_curr, primal_only=True, write_cell_summary=True, write_fields=True)
                        res["sensitivity"] = prev_sens.copy()
                    runner.set_relaxation(0.3, 0.7)

            runner.warm_start_from_time1()
            sens = res["sensitivity"]
            assert isinstance(sens, np.ndarray)
            prev_sens = sens.copy()

            c_curr, _ = normalize_sensitivity(sens, fixed)
            if c_ema is None:
                c_ema = c_curr.copy()
            else:
                c_ema = PROX_EMA_BETA * c_curr + (1.0 - PROX_EMA_BETA) * c_ema

            if it < PROX_START_IT:
                lam_t = 0.0
            else:
                lam_t = PROX_LAMBDA_TR * min(1.0, float(it - PROX_START_IT + 1) / float(PROX_RAMP_LEN))

            s_prev = 2.0 * x_bin.astype(np.float64) - 1.0
            # Equivalent in Ising local field: h_i <- h_i + (lam_t / 2) * s_prev_i
            c_eff = c_ema - lam_t * s_prev

            seed_it = (seed * 101 + it) & 0x7FFFFFFF
            df_oim, x_bin = solve_sdm_qoim_c(
                c_eff, W_PERIM, v_target, fixed, bits=bits, seed_start=seed_it, n_seeds=1
            )
            sol_ms = float(df_oim["wall_ms"].iloc[0])
            solver_times.append(sol_ms)

            a_sol = alpha_sched[it]
            alpha_curr = np.where(x_bin == 1, 0.0, a_sol)
            traces.append(
                {
                    "geometry": case_name,
                    "nx": nx,
                    "ny": ny,
                    "Re": int(re_val),
                    "method": method_label,
                    "bits": bits,
                    "seed": seed,
                    "iter": it,
                    "J": float(res["J"]),
                    "delta_p": float(res["delta_p"]),
                    "Vf": float(np.mean(x_bin)),
                    "solver_ms": sol_ms,
                    "lambda_t": float(lam_t),
                }
            )

        runner.reset_fields()
        alpha_final = np.where(x_bin == 1, 0.0, ALPHA_MAX)
        try:
            fin = runner.solve(alpha_final, primal_only=True, write_cell_summary=True)
        except RuntimeError:
            runner.reset_fields()
            runner.set_relaxation(0.15, 0.4)
            fin = runner.solve(alpha_final, primal_only=True, write_cell_summary=True)
            runner.set_relaxation(0.3, 0.7)

        total_wall_s = time.perf_counter() - t_wall0
        vf_act = float(np.mean(x_bin))
        summary = {
            "geometry": case_name,
            "nx": nx,
            "ny": ny,
            "Re": int(re_val),
            "method": method_label,
            "bits": bits,
            "seed": seed,
            "J_binary": float(fin["J"]),
            "delta_p_binary": float(fin["delta_p"]),
            "J_continuous": float(fin["J"]),
            "Vf_actual": vf_act,
            "Vf_err": vf_act - spec.vf_target,
            "M_nd": 0.0,
            "lambda_tr": PROX_LAMBDA_TR,
            "ema_beta": PROX_EMA_BETA,
            "n_iters": PROX_N_ITERS,
            "adjoint_fallback_iters": adjoint_fallback_iters,
            "solver_ms_per_iter": float(np.mean(solver_times)),
            "total_wall_s": total_wall_s,
        }
        assert c_ema is not None
        out = {
            "summary": summary,
            "traces": traces,
            "x_bin": x_bin,
            "gamma": x_bin.astype(np.float64),
            "Ux": fin["Ux"],
            "Uy": fin["Uy"],
            "c_ema": c_ema,
            "c_eff": c_eff,
            "s_prev": s_prev,
        }
        with cache_file.open("wb") as fp:
            pickle.dump(out, fp)
        return out
    finally:
        runner.cleanup()


def run_exp1c(max_workers: int = 6) -> None:
    print(f"\n=== EXPERIMENT 1C: SDM-QOIM-Prox Proximal Ablation (workers={max_workers}) ===")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    get_openfoam_env()

    cases_1c = [
        ("pipe_bend_2d", 40, 40, 20.0),
        ("pipe_bend_2d", 40, 40, 100.0),
        ("double_pipe_2d", 60, 40, 20.0),
        ("double_pipe_2d", 60, 40, 100.0),
    ]

    tasks: List[Tuple[str, int, int, float, int, int]] = []
    for case_name, nx, ny, re_val in cases_1c:
        for bits in (4, 6, 8, 0):
            for seed in range(10):
                tasks.append((case_name, nx, ny, re_val, bits, seed))

    print(f"Total Experiment 1C closed-loop OpenFOAM jobs: {len(tasks)}")
    t0 = time.perf_counter()

    summaries: List[Dict[str, object]] = []
    all_traces: List[Dict[str, object]] = []
    snapshot_pool: Dict[Tuple[str, int, str], List[Dict[str, object]]] = {}

    done_count = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_run_one_prox_job, t): t for t in tasks}
        for fut in as_completed(future_map):
            out = fut.result()
            done_count += 1
            s = out["summary"]
            summaries.append(s)
            all_traces.extend(out["traces"])

            key = (str(s["geometry"]), int(s["Re"]), str(s["method"]))
            snapshot_pool.setdefault(key, []).append(out)

            if done_count % 20 == 0 or done_count == len(tasks):
                elapsed = time.perf_counter() - t0
                print(
                    f"  Progress: {done_count}/{len(tasks)} jobs "
                    f"({elapsed:.1f}s elapsed) | last={s['geometry']} Re={s['Re']} {s['method']} s={s['seed']} J={s['J_binary']:.5f}"
                )

    df_sum = pd.DataFrame(summaries).sort_values(["geometry", "Re", "method", "seed"]).reset_index(drop=True)
    df_tr = pd.DataFrame(all_traces).sort_values(["geometry", "Re", "method", "seed", "iter"]).reset_index(drop=True)
    df_sum.to_csv(RESULTS_DIR / "exp1c_proximal_ablation.csv", index=False)
    df_tr.to_csv(RESULTS_DIR / "exp1c_proximal_traces.csv", index=False)

    snap_dict: Dict[str, np.ndarray] = {}
    for (geom, re_val, m_name), items in snapshot_pool.items():
        items_sorted = sorted(items, key=lambda d: float(d["summary"]["J_binary"]))
        med_item = items_sorted[len(items_sorted) // 2]
        prefix = f"{geom}_Re{re_val}_{m_name}".replace("-", "_")
        snap_dict[f"{prefix}_xbin"] = med_item["x_bin"]
        snap_dict[f"{prefix}_Ux"] = med_item["Ux"]
        snap_dict[f"{prefix}_Uy"] = med_item["Uy"]
        snap_dict[f"{prefix}_c_ema"] = med_item["c_ema"]
        snap_dict[f"{prefix}_c_eff"] = med_item["c_eff"]
        snap_dict[f"{prefix}_s_prev"] = med_item["s_prev"]
    np.savez_compressed(RESULTS_DIR / "exp1c_proximal_snapshots.npz", **snap_dict)

    print("\n--- Exp 1C Summary (Median across 10 seeds) ---")
    med_tbl = (
        df_sum.groupby(["geometry", "Re", "method"], sort=False)
        .agg(
            med_J_bin=("J_binary", "median"),
            iqr_J_bin=("J_binary", lambda s: np.percentile(s, 75) - np.percentile(s, 25)),
            med_dp=("delta_p_binary", "median"),
            med_Vf_err=("Vf_err", lambda s: np.median(np.abs(s))),
            med_solver_ms=("solver_ms_per_iter", "median"),
        )
        .reset_index()
    )
    print(med_tbl.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["1a", "1b", "1c", "all"], default="all")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.exp in ("1a", "all"):
        run_exp1a()
    if args.exp in ("1b", "all"):
        run_exp1b(max_workers=args.workers)
    if args.exp in ("1c", "all"):
        run_exp1c(max_workers=args.workers)


if __name__ == "__main__":
    main()
