"""Finite-difference verification of continuous adjoint sensitivities."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from openfoam_io import OpenFOAMCaseRunner, REPO_ROOT


def build_transitional_alpha(nx: int, ny: int) -> np.ndarray:
    """Smooth intermediate Brinkman field on [0,1]x[0,1] for non-trivial FD test."""
    xs = (np.arange(nx) + 0.5) / nx
    ys = (np.arange(ny) + 0.5) / ny
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    alpha = 50.0 + 150.0 * (1.0 - np.exp(-((xx - 0.45) ** 2 + (yy - 0.55) ** 2) / 0.25))
    return alpha


def run_fd_verification() -> Tuple[pd.DataFrame, bool]:
    nx, ny = 20, 20
    delta_alpha = 1.0
    # 8 diverse interior cells spanning inlet jet, bend, core, and outlet approach
    probe_coords: List[Tuple[int, int]] = [
        (2, 15),
        (6, 15),
        (10, 14),
        (13, 12),
        (15, 9),
        (15, 5),
        (15, 2),
        (8, 8),
    ]

    alpha_base = build_transitional_alpha(nx, ny)
    rows = []
    all_passed = True

    for re_val in (20.0, 100.0):
        work_dir = Path(f"/tmp/cfd_oim_work/fd_verify_Re{int(re_val)}")
        runner = OpenFOAMCaseRunner(
            case_name="pipe_bend_2d",
            nx=nx,
            ny=ny,
            reynolds=re_val,
            work_dir=work_dir,
            primal_tol=1e-10,
            adjoint_tol=1e-10,
            max_primal_iter=5000,
            max_adjoint_iter=5000,
            div_scheme="Gauss linear",
        )
        try:
            base = runner.solve(alpha_base, primal_only=False, write_cell_summary=True, write_fields=True)
            print(
                f"[Re={int(re_val)}] Base J={base['J']:.12g}, "
                f"primal_iters={base['primal_iters']} (res={base['primal_res']:.2e}), "
                f"adjoint_iters={base['adjoint_iters']} (res={base['adjoint_res']:.2e})"
            )
            sens_grid = base["sensitivity"]
            assert isinstance(sens_grid, np.ndarray)

            # Warm-start perturbations from converged baseline primal fields
            runner.warm_start_from_time1()

            for ix, iy in probe_coords:
                cell_id = int(runner._grid_to_cell[ix, iy])
                x_c = (ix + 0.5) / nx
                y_c = (iy + 0.5) / ny
                a0 = float(alpha_base[ix, iy])

                alpha_plus = alpha_base.copy()
                alpha_plus[ix, iy] = a0 + delta_alpha
                res_plus = runner.solve(alpha_plus, primal_only=True, write_cell_summary=False)

                alpha_minus = alpha_base.copy()
                alpha_minus[ix, iy] = a0 - delta_alpha
                res_minus = runner.solve(alpha_minus, primal_only=True, write_cell_summary=False)

                g_fd = (float(res_plus["J"]) - float(res_minus["J"])) / (2.0 * delta_alpha)
                g_adj = float(sens_grid[ix, iy])
                abs_err = abs(g_adj - g_fd)
                rel_err = abs_err / max(abs(g_fd), 1e-15)
                sign_match = int(np.sign(g_adj) == np.sign(g_fd))

                rows.append(
                    {
                        "Re": int(re_val),
                        "cell_id": cell_id,
                        "ix": ix,
                        "iy": iy,
                        "x": round(x_c, 6),
                        "y": round(y_c, 6),
                        "alpha_base": a0,
                        "delta_alpha": delta_alpha,
                        "J_plus": float(res_plus["J"]),
                        "J_minus": float(res_minus["J"]),
                        "g_fd": g_fd,
                        "g_adjoint": g_adj,
                        "abs_err": abs_err,
                        "rel_err": rel_err,
                        "sign_match": sign_match,
                    }
                )

            sub = pd.DataFrame([r for r in rows if r["Re"] == int(re_val)])
            r_val, p_val = pearsonr(sub["g_fd"], sub["g_adjoint"])
            sign_pct = 100.0 * sub["sign_match"].mean()
            med_rel = 100.0 * sub["rel_err"].median()
            print(
                f"[Re={int(re_val)}] Sign match={sign_pct:.1f}%, "
                f"Pearson r={r_val:.6f} (p={p_val:.2e}), median rel err={med_rel:.2f}%"
            )
            if sign_pct < 100.0 or r_val < 0.99:
                all_passed = False
        finally:
            runner.cleanup()

    df_out = pd.DataFrame(rows)
    out_path = REPO_ROOT / "results" / "adjoint_fd_verification.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)
    print(f"Saved FD verification CSV to {out_path}")
    return df_out, all_passed


if __name__ == "__main__":
    df_res, passed = run_fd_verification()
    print(df_res[["Re", "ix", "iy", "g_fd", "g_adjoint", "rel_err", "sign_match"]].to_string(index=False))
    if not passed:
        raise SystemExit("VERIFICATION FAILED: Sign agreement < 100% or Pearson r < 0.99")
    print("VERIFICATION PASSED: Sign agreement = 100% and Pearson r >= 0.99 at Re=20 and Re=100.")
