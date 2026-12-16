"""Mesh independence verification (1x, 2x, 3x) for converged binary topologies on OpenFOAM."""

from __future__ import annotations

import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from openfoam_io import OpenFOAMCaseRunner, REPO_ROOT, get_openfoam_env

RESULTS_DIR = REPO_ROOT / "results"
ALPHA_MAX = 1e4


def _eval_one_mesh(
    task: Tuple[str, int, str, int, int, int, np.ndarray]
) -> Dict[str, object]:
    geom, re_val, method_label, scale_k, nx, ny, x_bin_1x = task
    x_up = np.kron(x_bin_1x, np.ones((scale_k, scale_k), dtype=np.int32))
    alpha_field = np.where(x_up == 1, 0.0, ALPHA_MAX)

    work_dir = Path(f"/tmp/cfd_oim_work/mesh_ind/{geom}_Re{re_val}_{method_label}_x{scale_k}")
    div_scheme = "bounded Gauss upwind" if re_val >= 100 else "Gauss linear"

    runner = OpenFOAMCaseRunner(
        case_name=geom,
        nx=nx,
        ny=ny,
        reynolds=float(re_val),
        work_dir=work_dir,
        primal_tol=1e-6,
        adjoint_tol=1e-6,
        max_primal_iter=4000,
        max_adjoint_iter=100,
        div_scheme=div_scheme,
    )
    t0 = time.perf_counter()
    try:
        try:
            res = runner.solve(alpha_field, primal_only=True, write_cell_summary=False, write_fields=False)
        except RuntimeError:
            runner.reset_fields()
            runner.set_relaxation(0.15, 0.4)
            res = runner.solve(alpha_field, primal_only=True, write_cell_summary=False, write_fields=False)
        wall_s = time.perf_counter() - t0
        return {
            "geometry": geom,
            "Re": re_val,
            "method": method_label,
            "mesh_scale": f"{scale_k}x",
            "scale_factor": scale_k,
            "nx": nx,
            "ny": ny,
            "n_cells": nx * ny,
            "J_bin": float(res["J"]),
            "delta_p": float(res["delta_p"]),
            "primal_iters": int(res["primal_iters"]),
            "primal_res": float(res["primal_res"]),
            "wall_s": wall_s,
        }
    finally:
        runner.cleanup()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    get_openfoam_env()

    snap1b = np.load(RESULTS_DIR / "exp1b_topology_snapshots.npz")
    snap1c = np.load(RESULTS_DIR / "exp1c_proximal_snapshots.npz")

    design_specs = [
        ("pipe_bend_2d", 40, 40, 20),
        ("pipe_bend_2d", 40, 40, 100),
        ("double_pipe_2d", 60, 40, 100),
    ]
    methods = [
        ("RAMP-SIMP", snap1b, "RAMP_SIMP"),
        ("SDM-QOIM-Prox-4bit", snap1c, "SDM_QOIM_Prox_4bit"),
        ("SDM-QOIM-Prox-6bit", snap1c, "SDM_QOIM_Prox_6bit"),
    ]

    tasks: List[Tuple[str, int, str, int, int, int, np.ndarray]] = []
    for geom, nx0, ny0, re_val in design_specs:
        for m_label, src_npz, m_key in methods:
            x_bin = src_npz[f"{geom}_Re{re_val}_{m_key}_xbin"]
            for k in (1, 2, 3):
                tasks.append((geom, re_val, m_label, k, nx0 * k, ny0 * k, x_bin))

    print(f"Running {len(tasks)} mesh independence Brinkman-OpenFOAM evaluations...")
    t_all = time.perf_counter()
    rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_eval_one_mesh, t) for t in tasks]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(
                f"  {row['geometry']:14s} Re={row['Re']:3d} {row['method']:18s} "
                f"{row['mesh_scale']} ({row['nx']}x{row['ny']}) -> J={row['J_bin']:.6f}, "
                f"dp={row['delta_p']:.4f}, it={row['primal_iters']}"
            )

    df = pd.DataFrame(rows).sort_values(["geometry", "Re", "method", "scale_factor"]).reset_index(drop=True)

    # Compute relative difference vs. finest (3x) mesh for each (geometry, Re, method)
    ref_j: Dict[Tuple[str, int, str], float] = {}
    ref_dp: Dict[Tuple[str, int, str], float] = {}
    for _, r in df[df["scale_factor"] == 3].iterrows():
        key = (str(r["geometry"]), int(r["Re"]), str(r["method"]))
        ref_j[key] = float(r["J_bin"])
        ref_dp[key] = float(r["delta_p"])

    rel_j = []
    rel_dp = []
    for _, r in df.iterrows():
        key = (str(r["geometry"]), int(r["Re"]), str(r["method"]))
        j3 = ref_j[key]
        dp3 = ref_dp[key]
        rel_j.append((float(r["J_bin"]) - j3) / abs(j3) * 100.0)
        rel_dp.append((float(r["delta_p"]) - dp3) / abs(dp3) * 100.0)

    df["rel_diff_vs_3x_J_pct"] = rel_j
    df["rel_diff_vs_3x_dp_pct"] = rel_dp

    # Verify relative superiority (SDM-QOIM-Prox vs RAMP-SIMP) and full ranking preserved across 1x, 2x, 3x
    ranking_by_scale: Dict[Tuple[str, int, int], Tuple[str, ...]] = {}
    vs_simp_by_scale: Dict[Tuple[str, int, int], Tuple[bool, bool]] = {}
    for (geom, re_val, k), grp in df.groupby(["geometry", "Re", "scale_factor"]):
        ranking_by_scale[(str(geom), int(re_val), int(k))] = tuple(grp.sort_values("J_bin")["method"].tolist())
        vals = grp.set_index("method")["J_bin"].to_dict()
        vs_simp_by_scale[(str(geom), int(re_val), int(k))] = (
            bool(vals["SDM-QOIM-Prox-4bit"] < vals["RAMP-SIMP"]),
            bool(vals["SDM-QOIM-Prox-6bit"] < vals["RAMP-SIMP"]),
        )

    df["beats_ramp_simp"] = [
        bool(
            r.J_bin
            < df[
                (df["geometry"] == r.geometry)
                & (df["Re"] == r.Re)
                & (df["scale_factor"] == r.scale_factor)
                & (df["method"] == "RAMP-SIMP")
            ]["J_bin"].iloc[0]
        )
        if "Prox" in str(r.method)
        else False
        for r in df.itertuples(index=False)
    ]
    df["prox_vs_simp_preserved"] = [
        vs_simp_by_scale[(str(r.geometry), int(r.Re), int(r.scale_factor))]
        == vs_simp_by_scale[(str(r.geometry), int(r.Re), 1)]
        for r in df.itertuples(index=False)
    ]
    df["full_rank_preserved"] = [
        ranking_by_scale[(str(r.geometry), int(r.Re), int(r.scale_factor))]
        == ranking_by_scale[(str(r.geometry), int(r.Re), 1)]
        for r in df.itertuples(index=False)
    ]

    out_csv = RESULTS_DIR / "mesh_independence.csv"
    df.to_csv(out_csv, index=False)
    shutil.rmtree("/tmp/cfd_oim_work/mesh_ind", ignore_errors=True)
    print(f"\nSaved {out_csv} ({len(df)} rows) in {time.perf_counter() - t_all:.1f}s")
    print(
        df[
            [
                "geometry",
                "Re",
                "method",
                "mesh_scale",
                "J_bin",
                "delta_p",
                "rel_diff_vs_3x_J_pct",
                "prox_vs_simp_preserved",
                "full_rank_preserved",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
