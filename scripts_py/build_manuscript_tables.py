"""Auto-generate publication LaTeX tables (booktabs) directly from verified raw CSVs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"
TABLES_DIR = MANUSCRIPT_DIR / "tables"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        return f"${mant:.2f}\\times 10^{{{exp}}}$"
    return f"{p:.4f}"


def _esc(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%")


def build_tab1_fd() -> None:
    df = pd.read_csv(RESULTS_DIR / "adjoint_fd_verification.csv")
    rows = []
    for re_val, grp in df.groupby("Re"):
        r_val, p_val = pearsonr(grp["g_fd"], grp["g_adjoint"])
        sign_pct = 100.0 * grp["sign_match"].mean()
        med_rel = 100.0 * grp["rel_err"].median()
        max_rel = 100.0 * grp["rel_err"].max()
        rows.append(
            f"{int(re_val)} & {len(grp)} & {sign_pct:.1f}\\% & {r_val:.6f} & {_fmt_p(p_val)} & {med_rel:.2f}\\% & {max_rel:.2f}\\% \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Continuous adjoint sensitivity verification against central finite differences ($\\delta\\alpha = 1.0$) on the $20\\times 20$ pipe-bend domain.}",
            "\\label{tab:fd_verification}",
            "\\begin{tabular}{rrrrrrr}",
            "\\toprule",
            "$Re$ & $n_{\\text{cells}}$ & Sign Match & Pearson $r$ & $p$-value & Median Rel. Err. & Max Rel. Err. \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (TABLES_DIR / "tab1_fd_verification.tex").write_text(tex)


def build_tab2_exp1a() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp1a_subproblem_stats.csv")
    sub = df[df["geometry"] == "ALL"].copy()
    rows = []
    for r in sub.itertuples(index=False):
        rows.append(
            f"\\texttt{{{_esc(str(r.method))}}} & {int(r.n_runs)} & "
            f"{r.median_gap_pct:.2f}\\% ({r.iqr_gap_pct:.2f}\\%) & "
            f"{r.median_abs_vol_err:.1f} ({r.iqr_abs_vol_err:.1f}) & "
            f"{r.feasible_pct:.2f}\\% & "
            f"{r.median_wall_ms:.2f} ({r.iqr_wall_ms:.2f}) \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Subproblem optimality gap vs.\\ exact HiGHS MILP, volume feasibility ($|V - V^*| \\le 1$), and solver latency across 12 real OpenFOAM adjoint sensitivity fields ($30$ seeds per stochastic solver). Values are reported as median (IQR).}",
            "\\label{tab:exp1a_subproblems}",
            "\\begin{tabular}{lrrrrr}",
            "\\toprule",
            "Method & Runs & Gap vs.\\ MILP & $|V - V^*|$ (cells) & Vol.\\ Feas. & Runtime (ms) \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (TABLES_DIR / "tab2_exp1a_subproblems.tex").write_text(tex)


def build_tab3_coupled_ablation() -> None:
    df1b = pd.read_csv(RESULTS_DIR / "exp1b_coupled_cfd.csv")
    df1c = pd.read_csv(RESULTS_DIR / "exp1c_proximal_ablation.csv")
    df = pd.concat([df1b, df1c], ignore_index=True)

    keep_methods = [
        "RAMP-SIMP",
        "SA-Sparse",
        "SDM-QOIM-4bit",
        "SDM-QOIM-Prox-4bit",
        "SDM-QOIM-6bit",
        "SDM-QOIM-Prox-6bit",
        "SDM-QOIM-FP64",
        "SDM-QOIM-Prox-FP64",
    ]
    sub = df[df["method"].isin(keep_methods)].copy()
    cases = [
        ("pipe_bend_2d", 20, "Pipe Bend (40x40)"),
        ("pipe_bend_2d", 100, "Pipe Bend (40x40)"),
        ("double_pipe_2d", 20, "Double Pipe (60x40)"),
        ("double_pipe_2d", 100, "Double Pipe (60x40)"),
    ]
    rows: List[str] = []
    for geom, re_val, g_lbl in cases:
        for idx, m in enumerate(keep_methods):
            g = sub[(sub["geometry"] == geom) & (sub["Re"] == re_val) & (sub["method"] == m)]
            med_j = float(g["J_binary"].median())
            iqr_j = float(g["J_binary"].quantile(0.75) - g["J_binary"].quantile(0.25))
            med_dp = float(g["delta_p_binary"].median())
            med_ms = float(g["solver_ms_per_iter"].median())
            pinched = int((g["J_binary"] > 1.0).sum())
            iqr_str = "---" if m == "RAMP-SIMP" else f"{iqr_j:.4f}"
            g_col = f"{g_lbl}, $Re={re_val}$" if idx == 0 else ""
            rows.append(
                f"{g_col} & \\texttt{{{_esc(m)}}} & {med_j:.6f} & {iqr_str} & {med_dp:.4f} & {med_ms:.1f} & {pinched}/{len(g)} \\\\"
            )
        if geom != "double_pipe_2d" or re_val != 100:
            rows.append("\\midrule")

    tex = "\n".join(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Closed-loop OpenFOAM topology optimization results ($\\alpha_{\\max}=10^4$ binary evaluation) comparing RAMP-SIMP, sparse SA, undamped SDM-QOIM, and proximal-damped SDM-QOIM-Prox ($10$ seeds each for stochastic solvers).}",
            "\\label{tab:coupled_ablation}",
            "\\small",
            "\\begin{tabular}{llrrrrr}",
            "\\toprule",
            "Case & Method & Med.\\ $J_{\\mathrm{bin}}$ & IQR $J_{\\mathrm{bin}}$ & Med.\\ $\\Delta p$ & Solver ms/iter & Pinched ($J>1$) \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (TABLES_DIR / "tab3_coupled_cfd_ablation.tex").write_text(tex)


def build_tab4_stats() -> None:
    df1 = pd.read_csv(RESULTS_DIR / "subproblem_stat_tests.csv")
    df2 = pd.read_csv(RESULTS_DIR / "exp1c_stat_tests.csv")

    rows: List[str] = []
    # Select representative Wilcoxon-Holm rows from subproblem and proximal closed-loop studies
    sub1 = df1[(df1["experiment"] == "Exp1A") & (df1["metric"] == "gap_pct") & (df1["test_type"] == "Wilcoxon-Holm")]
    for r in sub1.itertuples(index=False):
        rows.append(
            f"Subproblem Gap & \\texttt{{{_esc(str(r.method_a))}}} vs.\\ \\texttt{{{_esc(str(r.method_b))}}} & "
            f"{int(r.n_pairs)} & {r.median_diff_a_minus_b:+.3f}\\% & {_fmt_p(float(r.p_holm))} & "
            f"{'Yes' if int(r.significant_005) else 'No'} \\\\"
        )
    rows.append("\\midrule")
    sub2 = df2[
        df2["scope"].isin(["ALL", "pipe_bend_2d_ALL", "double_pipe_2d_ALL", "double_pipe_2d_Re100"])
        & (df2["family"] == "Prox_vs_Undamped")
    ]
    for r in sub2.itertuples(index=False):
        rows.append(
            f"Closed-Loop ({_esc(str(r.scope))}) & \\texttt{{{_esc(str(r.method_a))}}} vs.\\ \\texttt{{{_esc(str(r.method_b))}}} & "
            f"{int(r.n_pairs)} & {r.median_diff_a_minus_b:+.5f} & {_fmt_p(float(r.p_holm))} & "
            f"{'Yes' if int(r.significant_005) else 'No'} \\\\"
        )

    tex = "\n".join(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Paired Wilcoxon signed-rank tests with Holm--Bonferroni family-wise error correction across subproblem optimality gaps and closed-loop OpenFOAM proximal ablation runs.}",
            "\\label{tab:statistical_tests}",
            "\\small",
            "\\begin{tabular}{llrrrr}",
            "\\toprule",
            "Comparison Scope & Pair (A vs.\\ B) & $n$ & Med.\\ $(A-B)$ & $p_{\\mathrm{Holm}}$ & Sig.\\ ($\\alpha=0.05$) \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (TABLES_DIR / "tab4_statistical_tests.tex").write_text(tex)


def build_tab5_mesh_independence() -> None:
    df = pd.read_csv(RESULTS_DIR / "mesh_independence.csv")
    rows: List[str] = []
    for r in df.itertuples(index=False):
        geom_lbl = "Pipe Bend" if r.geometry == "pipe_bend_2d" else "Double Pipe"
        rel_str = "---" if int(r.scale_factor) == 3 else f"{r.rel_diff_vs_3x_J_pct:+.2f}\\%"
        rows.append(
            f"{geom_lbl} ($Re={int(r.Re)}$) & \\texttt{{{_esc(str(r.method))}}} & "
            f"{r.mesh_scale} ({int(r.nx)}$\\times${int(r.ny)}) & {r.J_bin:.6f} & {r.delta_p:.4f} & "
            f"{rel_str} & {'Yes' if bool(r.prox_vs_simp_preserved) else 'No'} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{2D Brinkman-OpenFOAM mesh independence study across $1\\times$, $2\\times$, and $3\\times$ spatial refinement for median converged topologies.}",
            "\\label{tab:mesh_independence}",
            "\\small",
            "\\begin{tabular}{llrrrrr}",
            "\\toprule",
            "Case & Method & Mesh ($N_x\\times N_y$) & $J_{\\mathrm{bin}}$ & $\\Delta p$ & $\\Delta J$ vs.\\ $3\\times$ & Rank Preserved \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (TABLES_DIR / "tab5_mesh_independence.tex").write_text(tex)


def build_tab6_3d_cross_validation() -> None:
    df_of = pd.read_csv(RESULTS_DIR / "validation_3d_openfoam.csv")
    df_ss = pd.read_csv(RESULTS_DIR / "validation_3d_simscale.csv").set_index("design_name")

    rows: List[str] = []
    for r in df_of.itertuples(index=False):
        name = str(r.design_name)
        ss = df_ss.loc[name]
        if str(ss["status"]) == "Finished":
            ss_cells = f"{int(ss['n_cells_simscale']):,}"
            ss_dp = f"{float(ss['delta_p_simscale_Pa']):.4f}"
            ss_pp = f"{float(ss['P_pump_simscale_W']):.4f}"
            ss_u = f"{float(ss['U_max_simscale_m_s']):.3f}"
            diff_dp = f"{float(ss['rel_diff_dp_vs_openfoam_pct']):+.1f}\\%"
        else:
            ss_cells = "---"
            ss_dp = "N/A$^*$"
            ss_pp = "N/A$^*$"
            ss_u = "---"
            diff_dp = "---"

        rows.append(
            f"\\texttt{{{_esc(name)}}} & {int(r.n_cells_3d):,} & {r.delta_p_3d_Pa:.4f} & {r.J_3d_W:.4f} & "
            f"{r.U_max_midplane_m_s:.3f} & {ss_cells} & {ss_dp} & {ss_pp} & {diff_dp} \\\\"
        )

    tex = "\n".join(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Brinkman-free 3D solid-wall (\\texttt{noSlip}) laminar Navier--Stokes cross-verification ($Re=100$, $H=0.25\\text{ m}$, $\\nu=0.002\\text{ m}^2/\\text{s}$, $\\rho=1\\text{ kg/m}^3$) between OpenFOAM \\texttt{simpleFoam} and SimScale. $^*$SimScale single-region incompressible solver rejects two disjoint solid bodies in one simulation.}",
            "\\label{tab:3d_cross_validation}",
            "\\scriptsize",
            "\\begin{tabular}{lrrrrrrrr}",
            "\\toprule",
            "Design & OF Cells & OF $\\Delta p$ (Pa) & OF $J_{\\mathrm{3D}}$ (W) & OF $|U|_{\\max}$ & SS Cells & SS $\\Delta p$ (Pa) & SS $P_{\\mathrm{pump}}$ (W) & $\\Delta p$ Diff. \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (TABLES_DIR / "tab6_3d_cross_validation.tex").write_text(tex)


def build_tab7_hardware_mcu() -> None:
    df_q = pd.read_csv(RESULTS_DIR / "spectral_quantization_bounds.csv")
    df_lt = pd.read_csv(RESULTS_DIR / "ltspice_8spin_summary.csv")
    df_mcu = pd.read_csv(RESULTS_DIR / "embedded_mcu_summary.csv")

    q_sub = df_q[df_q["bits"].isin([3, 4, 6])]
    rows_q: List[str] = []
    for r in q_sub.itertuples(index=False):
        rows_q.append(
            f"\\texttt{{{_esc(str(r.patch_name))}}} ($N={int(r.n_spins)}$) & {int(r.bits)} & "
            f"{r.J_edge_quant:.5f} & {r.B_worst:.4f} & {r.deltaE_gap_vol:.4f} & "
            f"{int(r.exact_gs_preserved_unconst)}/{int(r.exact_gs_preserved_vol)} & {r.inversion_rate_low256_pct:.2f}\\% \\\\"
        )

    rows_hw: List[str] = []
    for r in df_lt.itertuples(index=False):
        rows_hw.append(
            f"LTspice 2N3904 LC OIM ({int(r.bits)}-bit, $\\sigma={r.tol_pct:.0f}\\%$) & "
            f"\\texttt{{patch\\_8spin}} & {int(r.n_runs)} & {r.median_t_settle_us:.1f} $\\mu$s & "
            f"{r.P_gs_pct:.1f}\\% & {r.median_E_sol_uJ:.2f} \\\\"
        )
    for r in df_mcu.itertuples(index=False):
        if str(r.kind) == "STEP_BENCH":
            continue
        rows_hw.append(
            f"8-bit Embedded MCU (\\texttt{{{_esc(str(r.kind))}}}, \\texttt{{{_esc(str(r.variant))}}}) & "
            f"\\texttt{{{_esc(str(r.patch))}}} & {int(r.n_runs)} & {r.median_time_ms:.3f} ms & "
            f"{r.gs_accuracy_pct:.1f}\\% & {r.median_e_mcu_uJ:.2f} \\\\"
        )

    tex = "\n".join(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Quantization spectral-bound theorem verification (top) and physical 100 kHz 2N3904 LC oscillator SPICE vs.\\ 8-bit embedded RISC microcontroller (16 MHz, 32 KB Flash, 2 KB SRAM) energy/latency measurements (bottom).}",
            "\\label{tab:hardware_quantization_mcu}",
            "\\scriptsize",
            "\\begin{tabular}{lrrrrrr}",
            "\\toprule",
            "Patch & Bits $b$ & $\\hat{J}_{\\mathrm{edge}}$ & $B_{\\mathrm{worst}}$ & $\\Delta E_{\\mathrm{vol}}$ & GS Preserved (U/V) & Low-256 Inv. \\\\",
            "\\midrule",
            *rows_q,
            "\\midrule",
            "Platform & Patch & Runs & Median Time & GS Acc. & Energy ($\\mu$J) & \\\\",
            "\\midrule",
            *rows_hw,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (TABLES_DIR / "tab7_hardware_quantization_mcu.tex").write_text(tex)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    build_tab1_fd()
    build_tab2_exp1a()
    build_tab3_coupled_ablation()
    build_tab4_stats()
    build_tab5_mesh_independence()
    build_tab6_3d_cross_validation()
    build_tab7_hardware_mcu()
    print(f"Generated 7 verified LaTeX tables in {TABLES_DIR}")


if __name__ == "__main__":
    main()
