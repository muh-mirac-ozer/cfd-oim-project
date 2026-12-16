"""Competitor solvers (HiGHS MILP, SA-Dense, SA-Sparse, RAMP-SIMP) and C SDM-QOIM wrapper."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import dimod
import highspy
import neal
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from openfoam_io import CASE_SPECS, OpenFOAMCaseRunner, REPO_ROOT, build_port_mask

SDM_QOIM_BIN = REPO_ROOT / "solver_c" / "bin" / "sdm_qoim"


def normalize_sensitivity(
    sens_grid: np.ndarray, fixed_mask: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Monotonically compress and normalize OpenFOAM sensitivities into linear cost c_k."""
    free = fixed_mask < 0
    vals = np.abs(sens_grid[free])
    g_ref = float(max(np.percentile(vals, 75) if vals.size else 1.0, 1e-15))
    g_comp = np.sign(sens_grid) * np.power(np.abs(sens_grid) / g_ref, 0.35)
    g_scale = float(max(np.percentile(np.abs(g_comp[free]), 95) if vals.size else 1.0, 1e-12))
    g_tilde = np.clip(g_comp / g_scale, -2.0, 2.0)
    c = -g_tilde  # More positive sensitivity => more negative cost => favor fluid x=1
    return c, g_ref


def eval_discrete_objective(
    c: np.ndarray, w_perim: float, x_bin: np.ndarray
) -> Tuple[float, int]:
    """Evaluate unquantized linear + 4-neighbor perimeter objective F(x)."""
    x = x_bin.astype(np.int64)
    lin = float(np.sum(c * x))
    perim = int(np.sum(x[:-1, :] != x[1:, :]) + np.sum(x[:, :-1] != x[:, 1:]))
    return lin + w_perim * float(perim), int(np.sum(x))


def solve_milp_highs(
    c: np.ndarray,
    w_perim: float,
    v_target: int,
    fixed_mask: np.ndarray,
    time_limit: float = 30.0,
) -> Dict[str, object]:
    """Exact McCormick/L1 MILP global reference using HiGHS."""
    t0 = time.perf_counter()
    nx, ny = c.shape
    n = nx * ny
    c_flat = c.ravel()
    f_flat = fixed_mask.ravel()

    edges: List[Tuple[int, int]] = []
    for ix in range(nx):
        for iy in range(ny):
            i = ix * ny + iy
            if ix + 1 < nx:
                edges.append((i, (ix + 1) * ny + iy))
            if iy + 1 < ny:
                edges.append((i, ix * ny + (iy + 1)))
    m = len(edges)
    num_vars = n + m

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("threads", 1)

    lb = np.zeros(num_vars, dtype=np.float64)
    ub = np.ones(num_vars, dtype=np.float64)
    for i in range(n):
        if f_flat[i] == 1:
            lb[i] = 1.0
            ub[i] = 1.0
        elif f_flat[i] == 0:
            lb[i] = 0.0
            ub[i] = 0.0

    costs = np.empty(num_vars, dtype=np.float64)
    costs[:n] = c_flat
    costs[n:] = w_perim

    integrality = np.full(num_vars, highspy.HighsVarType.kContinuous, dtype=object)
    integrality[:n] = highspy.HighsVarType.kInteger

    h.addVars(num_vars, lb, ub)
    h.changeColsCost(num_vars, np.arange(num_vars, dtype=np.int32), costs)
    h.changeColsIntegrality(
        n,
        np.arange(n, dtype=np.int32),
        np.full(n, highspy.HighsVarType.kInteger),
    )

    # Constraints:
    # Row 0..m-1:   x_i - x_j - z_e <= 0
    # Row m..2m-1: -x_i + x_j - z_e <= 0
    # Row 2m:       sum(x_i) <= v_target
    num_rows = 2 * m + 1
    row_lb = np.full(num_rows, -highspy.kHighsInf, dtype=np.float64)
    row_ub = np.zeros(num_rows, dtype=np.float64)
    row_ub[2 * m] = float(v_target)

    starts = np.empty(num_rows, dtype=np.int32)
    nnz = 6 * m + n
    indices = np.empty(nnz, dtype=np.int32)
    values = np.empty(nnz, dtype=np.float64)

    pos = 0
    for e_idx, (u, v) in enumerate(edges):
        r1 = 2 * e_idx
        starts[r1] = pos
        indices[pos : pos + 3] = (u, v, n + e_idx)
        values[pos : pos + 3] = (1.0, -1.0, -1.0)
        pos += 3

        r2 = r1 + 1
        starts[r2] = pos
        indices[pos : pos + 3] = (u, v, n + e_idx)
        values[pos : pos + 3] = (-1.0, 1.0, -1.0)
        pos += 3

    starts[2 * m] = pos
    indices[pos : pos + n] = np.arange(n, dtype=np.int32)
    values[pos : pos + n] = 1.0
    pos += n

    st_rows = h.addRows(num_rows, row_lb, row_ub, nnz, starts, indices, values)
    if st_rows != highspy.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS addRows failed: {st_rows}")
    h.changeObjectiveSense(highspy.ObjSense.kMinimize)
    h.run()

    sol = h.getSolution()
    col_val = np.array(sol.col_value[:n], dtype=np.float64)
    x_bin = (col_val >= 0.5).astype(np.int32).reshape(nx, ny)
    f_val, vol = eval_discrete_objective(c, w_perim, x_bin)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    status = str(h.modelStatusToString(h.getModelStatus()))

    return {
        "x": x_bin,
        "objective_F": f_val,
        "vol_fluid": vol,
        "vol_target": int(v_target),
        "vol_err": int(vol - v_target),
        "status": status,
        "wall_ms": wall_ms,
    }


def solve_sa_dense(
    c: np.ndarray,
    w_perim: float,
    v_target: int,
    fixed_mask: np.ndarray,
    seeds: Sequence[int],
    num_sweeps: int = 300,
) -> List[Dict[str, object]]:
    """Dense QUBO Simulated Annealing (dwave-neal) with quadratic volume penalty."""
    t_build0 = time.perf_counter()
    nx, ny = c.shape
    n = nx * ny
    c_flat = c.ravel()
    f_flat = fixed_mask.ravel()

    free_idx = np.flatnonzero(f_flat < 0)
    fixed_fluid = int(np.sum(f_flat == 1))
    v_free = v_target - fixed_fluid

    # Penalty weight sufficient to enforce volume without collapsing linear precision
    max_local = float(np.max(np.abs(c_flat[free_idx])) + 4.0 * w_perim) if free_idx.size else 1.0
    penalty_A = max(3.0, 1.5 * max_local)

    m_free = free_idx.size
    Q = np.full((m_free, m_free), 2.0 * penalty_A, dtype=np.float64)
    np.fill_diagonal(Q, c_flat[free_idx] + penalty_A * (1.0 - 2.0 * v_free))

    # Map global cell index -> free position (-1 if fixed)
    pos_map = np.full(n, -1, dtype=np.int32)
    pos_map[free_idx] = np.arange(m_free, dtype=np.int32)

    # Add 4-neighbor perimeter terms: w_perim * (x_i + x_j - 2 x_i x_j)
    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            pu = pos_map[u]
            for vx, vy in ((ix + 1, iy), (ix, iy + 1)):
                if vx >= nx or vy >= ny:
                    continue
                v = vx * ny + vy
                pv = pos_map[v]
                if pu >= 0 and pv >= 0:
                    Q[pu, pu] += w_perim
                    Q[pv, pv] += w_perim
                    Q[pu, pv] -= w_perim
                    Q[pv, pu] -= w_perim
                elif pu >= 0 and f_flat[v] == 1:
                    Q[pu, pu] -= w_perim
                elif pu >= 0 and f_flat[v] == 0:
                    Q[pu, pu] += w_perim
                elif pv >= 0 and f_flat[u] == 1:
                    Q[pv, pv] -= w_perim
                elif pv >= 0 and f_flat[u] == 0:
                    Q[pv, pv] += w_perim

    Q_upper = np.triu(Q)
    bqm = dimod.BinaryQuadraticModel.from_numpy_matrix(Q_upper)
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    sampler = neal.SimulatedAnnealingSampler()
    out: List[Dict[str, object]] = []
    base_x = np.where(f_flat == 1, 1, 0).astype(np.int32)

    for s in seeds:
        t0 = time.perf_counter()
        ss = sampler.sample(bqm, num_reads=1, num_sweeps=num_sweeps, seed=int(s))
        sample = ss.first.sample
        x_full = base_x.copy()
        x_free = np.array([sample[k] for k in range(m_free)], dtype=np.int32)
        x_full[free_idx] = x_free
        x_grid = x_full.reshape(nx, ny)
        f_val, vol = eval_discrete_objective(c, w_perim, x_grid)
        wall_ms = (time.perf_counter() - t0) * 1000.0 + build_ms / max(len(seeds), 1)
        out.append(
            {
                "seed": int(s),
                "x": x_grid,
                "objective_F": f_val,
                "vol_fluid": vol,
                "vol_target": int(v_target),
                "vol_err": int(vol - v_target),
                "wall_ms": wall_ms,
            }
        )
    return out


def solve_sa_sparse(
    c: np.ndarray,
    w_perim: float,
    v_target: int,
    fixed_mask: np.ndarray,
    seeds: Sequence[int],
    dual_iters: int = 14,
    num_sweeps: int = 300,
) -> List[Dict[str, object]]:
    """Sparse 4-neighbor QUBO Simulated Annealing with Dual Bisection on mu."""
    t_build0 = time.perf_counter()
    nx, ny = c.shape
    n = nx * ny
    c_flat = c.ravel()
    f_flat = fixed_mask.ravel()

    free_idx = np.flatnonzero(f_flat < 0)
    m_free = free_idx.size
    pos_map = np.full(n, -1, dtype=np.int32)
    pos_map[free_idx] = np.arange(m_free, dtype=np.int32)

    lin_base = c_flat[free_idx].copy()
    quad: Dict[Tuple[int, int], float] = {}
    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            pu = int(pos_map[u])
            for vx, vy in ((ix + 1, iy), (ix, iy + 1)):
                if vx >= nx or vy >= ny:
                    continue
                v = vx * ny + vy
                pv = int(pos_map[v])
                if pu >= 0 and pv >= 0:
                    lin_base[pu] += w_perim
                    lin_base[pv] += w_perim
                    a, b = (pu, pv) if pu < pv else (pv, pu)
                    quad[(a, b)] = quad.get((a, b), 0.0) - 2.0 * w_perim
                elif pu >= 0 and f_flat[v] == 1:
                    lin_base[pu] -= w_perim
                elif pu >= 0 and f_flat[v] == 0:
                    lin_base[pu] += w_perim
                elif pv >= 0 and f_flat[u] == 1:
                    lin_base[pv] -= w_perim
                elif pv >= 0 and f_flat[u] == 0:
                    lin_base[pv] += w_perim

    bqm = dimod.BinaryQuadraticModel(
        {k: float(lin_base[k]) for k in range(m_free)},
        quad,
        0.0,
        vartype=dimod.BINARY,
    )
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    min_c = float(np.min(c_flat[free_idx])) if m_free else 0.0
    max_c = float(np.max(c_flat[free_idx])) if m_free else 0.0
    margin = 4.0 * w_perim + 1.0

    sampler = neal.SimulatedAnnealingSampler()
    base_x = np.where(f_flat == 1, 1, 0).astype(np.int32)
    out: List[Dict[str, object]] = []

    for s in seeds:
        t0 = time.perf_counter()
        mu_lo = -max_c - margin
        mu_hi = -min_c + margin

        best_abs_verr = n + 1
        best_F = float("inf")
        best_x = base_x.reshape(nx, ny).copy()
        best_vol = 0
        best_verr = 0
        best_mu = 0.0

        for d in range(dual_iters):
            mu_mid = 0.5 * (mu_lo + mu_hi)
            for k in range(m_free):
                bqm.set_linear(k, float(lin_base[k] + mu_mid))
            sub_seed = int(((int(s) + 1) * 1000003) ^ ((d + 1) * 2654435761)) & 0x7FFFFFFF
            ss = sampler.sample(bqm, num_reads=1, num_sweeps=num_sweeps, seed=sub_seed)
            sample = ss.first.sample

            x_full = base_x.copy()
            x_full[free_idx] = np.array([sample[k] for k in range(m_free)], dtype=np.int32)
            x_grid = x_full.reshape(nx, ny)
            f_curr, vol = eval_discrete_objective(c, w_perim, x_grid)
            verr = vol - v_target
            abs_verr = abs(verr)

            is_better = False
            if abs_verr <= 1 and best_abs_verr > 1:
                is_better = True
            elif abs_verr <= 1 and best_abs_verr <= 1:
                if f_curr < best_F - 1e-12 or (abs(f_curr - best_F) <= 1e-12 and abs_verr < best_abs_verr):
                    is_better = True
            elif best_abs_verr > 1:
                if abs_verr < best_abs_verr or (abs_verr == best_abs_verr and f_curr < best_F):
                    is_better = True

            if is_better:
                best_abs_verr = abs_verr
                best_F = f_curr
                best_x = x_grid
                best_vol = vol
                best_verr = verr
                best_mu = mu_mid

            if verr == 0:
                break
            elif verr > 0:
                mu_lo = mu_mid
            else:
                mu_hi = mu_mid

        wall_ms = (time.perf_counter() - t0) * 1000.0 + build_ms / max(len(seeds), 1)
        out.append(
            {
                "seed": int(s),
                "x": best_x,
                "objective_F": best_F,
                "vol_fluid": best_vol,
                "vol_target": int(v_target),
                "vol_err": best_verr,
                "mu_opt": best_mu,
                "wall_ms": wall_ms,
            }
        )
    return out


def solve_sdm_qoim_c(
    c: np.ndarray,
    w_perim: float,
    v_target: int,
    fixed_mask: np.ndarray,
    bits: int,
    seed_start: int = 0,
    n_seeds: int = 1,
    steps: int = 250,
    dt: float = 0.08,
    ks_min: float = 0.0,
    ks_max: float = 0.25,
    sigma: float = 0.03,
    dual_iters: int = 16,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Run compiled C + OpenMP sdm_qoim binary and return (summary_df, best_spins_grid)."""
    nx, ny = c.shape
    c_flat = c.ravel()
    f_flat = fixed_mask.ravel()

    with tempfile.TemporaryDirectory(prefix="sdm_qoim_") as td:
        td_path = Path(td)
        sens_csv = td_path / "sens.csv"
        out_summary = td_path / "summary.csv"
        out_spins = td_path / "spins.txt"

        with sens_csv.open("w") as fp:
            for ci, fi in zip(c_flat, f_flat):
                fp.write(f"{ci:.16g},{int(fi)}\n")

        cmd = [
            str(SDM_QOIM_BIN),
            "--nx", str(nx),
            "--ny", str(ny),
            "--sens", str(sens_csv),
            "--w-perim", f"{w_perim:.12g}",
            "--v-target", str(int(v_target)),
            "--bits", str(int(bits)),
            "--seed-start", str(int(seed_start)),
            "--n-seeds", str(int(n_seeds)),
            "--steps", str(int(steps)),
            "--dt", f"{dt:.12g}",
            "--ks-min", f"{ks_min:.12g}",
            "--ks-max", f"{ks_max:.12g}",
            "--sigma", f"{sigma:.12g}",
            "--dual-iters", str(int(dual_iters)),
            "--out-summary", str(out_summary),
            "--out-spins", str(out_spins),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        df = pd.read_csv(out_summary)
        spins = np.loadtxt(out_spins, dtype=np.int32).reshape(nx, ny)
    return df, spins


def build_cone_filter(nx: int, ny: int, r_min_cells: float = 1.5) -> csr_matrix:
    """Normalized 2D cone density filter matrix W (N x N) in cell units."""
    n = nx * ny
    rows, cols, vals = [], [], []
    rad = int(np.ceil(r_min_cells))
    for ix in range(nx):
        for iy in range(ny):
            i = ix * ny + iy
            nbrs = []
            wsum = 0.0
            for dx in range(-rad, rad + 1):
                jx = ix + dx
                if jx < 0 or jx >= nx:
                    continue
                for dy in range(-rad, rad + 1):
                    jy = iy + dy
                    if jy < 0 or jy >= ny:
                        continue
                    dist = float(np.hypot(dx, dy))
                    if dist < r_min_cells:
                        w = r_min_cells - dist
                        nbrs.append((jx * ny + jy, w))
                        wsum += w
            for j, w in nbrs:
                rows.append(i)
                cols.append(j)
                vals.append(w / wsum)
    return csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def run_ramp_simp_cfd(
    case_name: str,
    nx: int,
    ny: int,
    reynolds: float,
    work_dir: Path,
    alpha_max: float = 1e4,
    n_iters: int = 30,
    capture_iters: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """Run Borrvall-Petersson RAMP continuation + OC with OpenFOAM primal+adjoint."""
    t_wall0 = time.perf_counter()
    spec = CASE_SPECS[case_name]
    n = nx * ny
    v_target = int(round(spec.vf_target * n))
    fixed_mask = build_port_mask(case_name, nx, ny)
    free = (fixed_mask < 0).ravel()

    div_scheme = "bounded Gauss upwind" if reynolds >= 100.0 else "Gauss linear"
    runner = OpenFOAMCaseRunner(
        case_name=case_name,
        nx=nx,
        ny=ny,
        reynolds=reynolds,
        work_dir=work_dir,
        primal_tol=1e-6,
        adjoint_tol=1e-6,
        max_primal_iter=1500,
        max_adjoint_iter=1500,
        div_scheme=div_scheme,
    )

    W = build_cone_filter(nx, ny, r_min_cells=1.5)
    gamma = np.full(n, spec.vf_target, dtype=np.float64)
    gamma[fixed_mask.ravel() == 1] = 1.0

    traces: List[Dict[str, object]] = []
    captured_sens: Dict[int, np.ndarray] = {}
    last_Ux = None
    last_Uy = None
    last_J = float("nan")
    last_dp = float("nan")

    try:
        for it in range(n_iters):
            if it < 10:
                q_ramp = 0.01
            elif it < 20:
                q_ramp = 0.1
            else:
                q_ramp = 1.0

            gamma_phys = W.dot(gamma)
            gamma_phys[fixed_mask.ravel() == 1] = 1.0
            gamma_phys = np.clip(gamma_phys, 0.0, 1.0)

            alpha_flat = alpha_max * q_ramp * (1.0 - gamma_phys) / (q_ramp + gamma_phys)
            alpha_grid = alpha_flat.reshape(nx, ny)

            res = runner.solve(alpha_grid, primal_only=False, write_cell_summary=True, write_fields=True)
            runner.warm_start_from_time1()

            J_curr = float(res["J"])
            dp_curr = float(res["delta_p"])
            sens_grid = res["sensitivity"]
            assert isinstance(sens_grid, np.ndarray)
            last_Ux = res["Ux"]
            last_Uy = res["Uy"]
            last_J = J_curr
            last_dp = dp_curr

            if capture_iters and it in capture_iters:
                captured_sens[it] = sens_grid.copy()

            m_nd = float(4.0 / n * np.sum(gamma_phys * (1.0 - gamma_phys)) * 100.0)
            vf_actual = float(np.mean(gamma_phys))

            t_oc0 = time.perf_counter()
            dalpha_dgamma = -alpha_max * q_ramp * (1.0 + q_ramp) / np.square(q_ramp + gamma_phys)
            dc_dgamma_phys = sens_grid.ravel() * dalpha_dgamma
            dc_dgamma = W.T.dot(dc_dgamma_phys)

            # Standard OC update with move limit and Lagrange bisection
            # Keep only negative sensitivities (positive flow benefit); clamp positive to tiny floor
            sens_neg = np.maximum(-dc_dgamma, 1e-18)
            move = 0.2
            l1, l2 = 1e-15, 1e15
            gamma_new = gamma.copy()
            for _ in range(55):
                lmid = 0.5 * (l1 + l2)
                if lmid <= 0:
                    break
                be = np.sqrt(sens_neg / lmid)
                cand = np.clip(gamma * be, np.maximum(0.0, gamma - move), np.minimum(1.0, gamma + move))
                cand[fixed_mask.ravel() == 1] = 1.0
                cand_phys = W.dot(cand)
                cand_phys[fixed_mask.ravel() == 1] = 1.0
                if np.sum(cand_phys) > v_target:
                    l1 = lmid
                else:
                    l2 = lmid
                gamma_new = cand
                if abs(l2 - l1) / max(l1 + l2, 1e-18) < 1e-9:
                    break
            gamma = gamma_new
            oc_ms = (time.perf_counter() - t_oc0) * 1000.0

            traces.append(
                {
                    "iter": it,
                    "q_ramp": q_ramp,
                    "J": J_curr,
                    "delta_p": dp_curr,
                    "Vf": vf_actual,
                    "M_nd": m_nd,
                    "solver_ms": oc_ms,
                }
            )

        # Final physical density and thresholded binary OpenFOAM evaluation
        gamma_final = W.dot(gamma)
        gamma_final[fixed_mask.ravel() == 1] = 1.0
        gamma_final = np.clip(gamma_final, 0.0, 1.0)
        m_nd_final = float(4.0 / n * np.sum(gamma_final * (1.0 - gamma_final)) * 100.0)

        # Threshold top-V_target cells (always keeping fixed port cells)
        x_bin_flat = np.zeros(n, dtype=np.int32)
        x_bin_flat[fixed_mask.ravel() == 1] = 1
        rem = v_target - int(np.sum(x_bin_flat))
        free_indices = np.flatnonzero(free)
        top_free = free_indices[np.argsort(gamma_final[free_indices])[::-1][:rem]]
        x_bin_flat[top_free] = 1
        x_bin = x_bin_flat.reshape(nx, ny)

        alpha_bin = np.where(x_bin == 1, 0.0, alpha_max)
        runner.reset_fields()
        bin_res = runner.solve(alpha_bin, primal_only=True, write_cell_summary=True)
        total_wall_s = time.perf_counter() - t_wall0

        return {
            "J_continuous": last_J,
            "delta_p_continuous": last_dp,
            "J_binary": float(bin_res["J"]),
            "delta_p_binary": float(bin_res["delta_p"]),
            "Vf_actual": float(np.mean(x_bin)),
            "Vf_err": float(np.mean(x_bin) - spec.vf_target),
            "M_nd": m_nd_final,
            "gamma_final": gamma_final.reshape(nx, ny),
            "x_bin": x_bin,
            "Ux_bin": bin_res["Ux"],
            "Uy_bin": bin_res["Uy"],
            "Ux_cont": last_Ux,
            "Uy_cont": last_Uy,
            "traces": traces,
            "captured_sens": captured_sens,
            "total_wall_s": total_wall_s,
            "solver_ms_per_iter": float(np.mean([t["solver_ms"] for t in traces])),
        }
    finally:
        runner.cleanup()
