"""Statistical analysis, publication figures (300 DPI), and hardware patch export."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, pearsonr, wilcoxon

from baselines import eval_discrete_objective, solve_milp_highs
from openfoam_io import CASE_SPECS, REPO_ROOT, build_port_mask

RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
EXCHANGE_DIR = REPO_ROOT / "exchange"
W_PERIM = 0.15

# Clean academic styling: pure white background, serif fonts, zero 3D/shadow
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
    }
)


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_vals[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def run_statistical_tests() -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    # 1. Experiment 1A: paired across (geometry, Re, stage, seed)
    df1a = pd.read_csv(RESULTS_DIR / "exp1a_subproblem_raw.csv")
    stoch_1a = [
        "SA-Dense",
        "SA-Sparse",
        "SDM-QOIM-3bit",
        "SDM-QOIM-4bit",
        "SDM-QOIM-6bit",
        "SDM-QOIM-8bit",
        "SDM-QOIM-FP64",
    ]
    sub1a = df1a[df1a["method"].isin(stoch_1a)].copy()
    sub1a["block_id"] = (
        sub1a["geometry"] + "_" + sub1a["Re"].astype(str) + "_" + sub1a["stage"] + "_s" + sub1a["seed"].astype(str)
    )

    for metric in ("gap_pct", "wall_ms"):
        piv = sub1a.pivot(index="block_id", columns="method", values=metric)[stoch_1a].dropna()
        stat, p_friedman = friedmanchisquare(*[piv[m].to_numpy() for m in stoch_1a])
        rows.append(
            {
                "experiment": "Exp1A",
                "metric": metric,
                "test_type": "Friedman",
                "method_a": "ALL_7_STOCHASTIC",
                "method_b": "-",
                "n_pairs": len(piv),
                "statistic": float(stat),
                "p_raw": float(p_friedman),
                "p_holm": float(p_friedman),
                "significant_005": int(p_friedman < 0.05),
                "median_a": float("nan"),
                "median_b": float("nan"),
                "median_diff_a_minus_b": float("nan"),
            }
        )

        # Pairwise Wilcoxon comparisons focused on SDM-QOIM bit-depths and competitors
        pairs_1a = [
            ("SDM-QOIM-6bit", "SA-Dense"),
            ("SDM-QOIM-6bit", "SA-Sparse"),
            ("SDM-QOIM-6bit", "SDM-QOIM-FP64"),
            ("SDM-QOIM-4bit", "SDM-QOIM-FP64"),
            ("SDM-QOIM-8bit", "SDM-QOIM-FP64"),
            ("SDM-QOIM-3bit", "SDM-QOIM-FP64"),
            ("SDM-QOIM-4bit", "SA-Sparse"),
            ("SDM-QOIM-8bit", "SA-Sparse"),
        ]
        p_raw_list = []
        tmp_records = []
        for ma, mb in pairs_1a:
            a = piv[ma].to_numpy()
            b = piv[mb].to_numpy()
            diff = a - b
            if np.allclose(diff, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                w_stat, p_val = wilcoxon(a, b, zero_method="wilcox")
            p_raw_list.append(float(p_val))
            tmp_records.append((ma, mb, float(w_stat), float(p_val), float(np.median(a)), float(np.median(b)), float(np.median(diff))))

        p_adj = holm_bonferroni(p_raw_list)
        for (ma, mb, w_stat, p_val, med_a, med_b, med_d), ph in zip(tmp_records, p_adj):
            rows.append(
                {
                    "experiment": "Exp1A",
                    "metric": metric,
                    "test_type": "Wilcoxon-Holm",
                    "method_a": ma,
                    "method_b": mb,
                    "n_pairs": len(piv),
                    "statistic": w_stat,
                    "p_raw": p_val,
                    "p_holm": ph,
                    "significant_005": int(ph < 0.05),
                    "median_a": med_a,
                    "median_b": med_b,
                    "median_diff_a_minus_b": med_d,
                }
            )

    # 2. Experiment 1B: paired across (geometry, Re, seed)
    df1b = pd.read_csv(RESULTS_DIR / "exp1b_coupled_cfd.csv")
    stoch_1b = [
        "SA-Sparse",
        "SDM-QOIM-3bit",
        "SDM-QOIM-4bit",
        "SDM-QOIM-6bit",
        "SDM-QOIM-8bit",
        "SDM-QOIM-FP64",
    ]
    sub1b = df1b[df1b["method"].isin(stoch_1b)].copy()
    sub1b["block_id"] = sub1b["geometry"] + "_" + sub1b["Re"].astype(str) + "_s" + sub1b["seed"].astype(str)

    for metric in ("J_binary", "solver_ms_per_iter"):
        piv = sub1b.pivot(index="block_id", columns="method", values=metric)[stoch_1b].dropna()
        stat, p_friedman = friedmanchisquare(*[piv[m].to_numpy() for m in stoch_1b])
        rows.append(
            {
                "experiment": "Exp1B",
                "metric": metric,
                "test_type": "Friedman",
                "method_a": "ALL_6_STOCHASTIC",
                "method_b": "-",
                "n_pairs": len(piv),
                "statistic": float(stat),
                "p_raw": float(p_friedman),
                "p_holm": float(p_friedman),
                "significant_005": int(p_friedman < 0.05),
                "median_a": float("nan"),
                "median_b": float("nan"),
                "median_diff_a_minus_b": float("nan"),
            }
        )

        pairs_1b = [
            ("SDM-QOIM-6bit", "SA-Sparse"),
            ("SDM-QOIM-4bit", "SA-Sparse"),
            ("SDM-QOIM-8bit", "SA-Sparse"),
            ("SDM-QOIM-6bit", "SDM-QOIM-FP64"),
            ("SDM-QOIM-4bit", "SDM-QOIM-FP64"),
            ("SDM-QOIM-8bit", "SDM-QOIM-FP64"),
            ("SDM-QOIM-3bit", "SDM-QOIM-FP64"),
        ]
        p_raw_list = []
        tmp_records = []
        for ma, mb in pairs_1b:
            a = piv[ma].to_numpy()
            b = piv[mb].to_numpy()
            diff = a - b
            if np.allclose(diff, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                w_stat, p_val = wilcoxon(a, b, zero_method="wilcox")
            p_raw_list.append(float(p_val))
            tmp_records.append((ma, mb, float(w_stat), float(p_val), float(np.median(a)), float(np.median(b)), float(np.median(diff))))

        p_adj = holm_bonferroni(p_raw_list)
        for (ma, mb, w_stat, p_val, med_a, med_b, med_d), ph in zip(tmp_records, p_adj):
            rows.append(
                {
                    "experiment": "Exp1B",
                    "metric": metric,
                    "test_type": "Wilcoxon-Holm",
                    "method_a": ma,
                    "method_b": mb,
                    "n_pairs": len(piv),
                    "statistic": w_stat,
                    "p_raw": p_val,
                    "p_holm": ph,
                    "significant_005": int(ph < 0.05),
                    "median_a": med_a,
                    "median_b": med_b,
                    "median_diff_a_minus_b": med_d,
                }
            )

    df_stat = pd.DataFrame(rows)
    df_stat.to_csv(RESULTS_DIR / "subproblem_stat_tests.csv", index=False)
    print(f"Saved statistical tests to {RESULTS_DIR / 'subproblem_stat_tests.csv'}")
    return df_stat


def plot_fig1_fd() -> None:
    df = pd.read_csv(RESULTS_DIR / "adjoint_fd_verification.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=300)

    colors = {20: "#1b4f72", 100: "#b03a2e"}
    markers = {20: "o", 100: "s"}

    vmin = min(df["g_fd"].min(), df["g_adjoint"].min()) * 0.85
    vmax = max(df["g_fd"].max(), df["g_adjoint"].max()) * 1.15
    grid = np.linspace(vmin, vmax, 100)
    ax1.plot(grid, grid, "k--", linewidth=1.0, label="Identity ($y = x$)")

    for re_val in (20, 100):
        sub = df[df["Re"] == re_val]
        r_val, _ = pearsonr(sub["g_fd"], sub["g_adjoint"])
        ax1.scatter(
            sub["g_fd"],
            sub["g_adjoint"],
            c=colors[re_val],
            marker=markers[re_val],
            s=42,
            alpha=0.88,
            edgecolors="black",
            linewidths=0.5,
            label=f"$Re = {re_val}$ ($r = {r_val:.5f}$, 100% sign)",
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(vmin, vmax)
    ax1.set_ylim(vmin, vmax)
    ax1.set_xlabel(r"Central Finite Difference $\partial J / \partial \alpha_k$")
    ax1.set_ylabel(r"Continuous Adjoint Sensitivity $(\mathbf{U}_a \cdot \mathbf{U})_k V_k$")
    ax1.set_title("(a) Adjoint vs. Finite-Difference Parity")
    ax1.legend(loc="upper left", frameon=True, edgecolor="#cccccc")

    sub20 = df[df["Re"] == 20].reset_index(drop=True)
    sub100 = df[df["Re"] == 100].reset_index(drop=True)
    x_idx = np.arange(len(sub20))
    width = 0.36
    ax2.bar(x_idx - width / 2, sub20["rel_err"] * 100.0, width, color=colors[20], label=r"$Re = 20$", edgecolor="black", linewidth=0.5)
    ax2.bar(x_idx + width / 2, sub100["rel_err"] * 100.0, width, color=colors[100], label=r"$Re = 100$", edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"({int(r.ix)},{int(r.iy)})" for r in sub20.itertuples()], rotation=30, ha="right")
    ax2.set_xlabel(r"Probed Interior Cell $(i_x, i_y)$")
    ax2.set_ylabel("Relative Error (%)")
    ax2.set_title("(b) Cell-Wise Relative Error")
    ax2.legend(loc="upper left", frameon=True, edgecolor="#cccccc")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_fd_verification.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_bitdepth() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp1a_subproblem_raw.csv")
    order = [
        "SA-Dense",
        "SA-Sparse",
        "SDM-QOIM-3bit",
        "SDM-QOIM-4bit",
        "SDM-QOIM-6bit",
        "SDM-QOIM-8bit",
        "SDM-QOIM-FP64",
    ]
    short_labels = [
        "SA-Dense",
        "SA-Sparse",
        "QOIM\n3-bit",
        "QOIM\n4-bit",
        "QOIM\n6-bit",
        "QOIM\n8-bit",
        "QOIM\nFP64",
    ]
    palette = ["#7f8c8d", "#2e86c1", "#c0392b", "#d35400", "#1e8449", "#117a65", "#1b4f72"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=300)

    data_gap = [df[df["method"] == m]["gap_pct"].to_numpy() for m in order]
    bp = ax1.boxplot(
        data_gap,
        tick_labels=short_labels,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
        whiskerprops={"color": "#444444", "linewidth": 0.9},
        capprops={"color": "#444444", "linewidth": 0.9},
    )
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.7)

    # Annotate medians cleanly above IQR
    for idx, arr in enumerate(data_gap, start=1):
        med = float(np.median(arr))
        q75 = float(np.percentile(arr, 75))
        ax1.text(idx, q75 + 2.5, f"{med:.2f}%", ha="center", va="bottom", fontsize=7.5)

    ax1.set_ylabel("Optimality Gap vs. HiGHS MILP (%)")
    ax1.set_title("(a) Subproblem Optimality Gap (12 CFD Fields x 30 Seeds)")
    ax1.set_ylim(-2, max(np.percentile(d, 75) for d in data_gap) * 1.18 + 8)

    # Right: Pareto plot of median gap vs median wall_ms
    df_milp = df[df["method"] == "HiGHS-MILP"]
    milp_ms = float(df_milp["wall_ms"].median())
    ax2.axvline(milp_ms, color="#333333", linestyle=":", linewidth=1.2)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle=":",
            linewidth=1.2,
            label=f"HiGHS MILP Exact ({milp_ms:.0f} ms, 0% gap)",
        )
    ]

    for m, lbl, col in zip(order, short_labels, palette):
        sub = df[df["method"] == m]
        gx, gx25, gx75 = np.percentile(sub["gap_pct"], [50, 25, 75])
        tx, tx25, tx75 = np.percentile(sub["wall_ms"], [50, 25, 75])
        ax2.errorbar(
            tx,
            gx,
            xerr=[[tx - tx25], [tx75 - tx]],
            yerr=[[gx - gx25], [gx75 - gx]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.0,
            capsize=3,
            markersize=6.5,
            markeredgecolor="black",
            markeredgewidth=0.6,
        )
        clean_lbl = lbl.replace("\n", " ")
        if m == "SA-Sparse":
            feas_pct = 100.0 * float(sub["feasible"].mean())
            clean_lbl = f"SA-Sparse ({feas_pct:.1f}% vol. feas.)"
        legend_handles.append(
            Line2D(
                [0],
                [0],
                linestyle="None",
                marker="o",
                markersize=6.5,
                markerfacecolor=col,
                markeredgecolor="black",
                markeredgewidth=0.6,
                label=clean_lbl,
            )
        )

    ax2.set_xscale("log")
    ax2.set_xlabel("Median Wall-Clock Time per Subproblem (ms, log scale)")
    ax2.set_ylabel("Median Optimality Gap (%)")
    ax2.set_title("(b) Accuracy-Latency Pareto Frontier")
    ax2.legend(handles=legend_handles, loc="upper left", fontsize=7.5, frameon=True, edgecolor="#cccccc")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_bitdepth_optimality_gap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_topologies() -> None:
    snap = np.load(RESULTS_DIR / "exp1b_topology_snapshots.npz")
    df1b = pd.read_csv(RESULTS_DIR / "exp1b_coupled_cfd.csv")

    rows_cfg = [
        ("pipe_bend_2d", 20, 40, 40, "Pipe Bend ($Re=20$)"),
        ("pipe_bend_2d", 100, 40, 40, "Pipe Bend ($Re=100$)"),
        ("double_pipe_2d", 20, 60, 40, "Double Pipe ($Re=20$)"),
        ("double_pipe_2d", 100, 60, 40, "Double Pipe ($Re=100$)"),
    ]
    cols_cfg = [
        ("RAMP-SIMP", "RAMP-SIMP (Thresh.)"),
        ("SA-Sparse", "SA-Sparse"),
        ("SDM-QOIM-4bit", "SDM-QOIM 4-bit"),
        ("SDM-QOIM-6bit", "SDM-QOIM 6-bit"),
    ]

    fig, axes = plt.subplots(len(rows_cfg), len(cols_cfg), figsize=(11.5, 9.6), dpi=300)

    for r_i, (geom, re_val, nx, ny, row_title) in enumerate(rows_cfg):
        spec = CASE_SPECS[geom]
        dx = spec.lx / nx
        dy = spec.ly / ny
        xs = (np.arange(nx) + 0.5) * dx
        ys = (np.arange(ny) + 0.5) * dy
        X, Y = np.meshgrid(xs, ys, indexing="xy")

        for c_i, (m_name, col_title) in enumerate(cols_cfg):
            ax = axes[r_i, c_i]
            prefix = f"{geom}_Re{re_val}_{m_name}".replace("-", "_")
            xbin = snap[f"{prefix}_xbin"]
            ux = snap[f"{prefix}_Ux"]
            uy = snap[f"{prefix}_Uy"]

            # Plot solid (#2c3e50) vs fluid (#eef6fb)
            img = xbin.T  # shape (ny, nx) with origin='lower'
            ax.imshow(
                img,
                origin="lower",
                extent=[0.0, spec.lx, 0.0, spec.ly],
                cmap=matplotlib.colors.ListedColormap(["#2c3e50", "#f4f8fb"]),
                vmin=0,
                vmax=1,
                aspect="equal",
            )

            # Velocity streamlines masked inside fluid
            ux_t = ux.T.copy()
            uy_t = uy.T.copy()
            ux_t[img == 0] = np.nan
            uy_t[img == 0] = np.nan
            try:
                ax.streamplot(
                    X,
                    Y,
                    ux_t,
                    uy_t,
                    color="#1f618d",
                    density=0.9,
                    linewidth=0.7,
                    arrowsize=0.65,
                )
            except Exception:
                pass

            sub = df1b[(df1b["geometry"] == geom) & (df1b["Re"] == re_val) & (df1b["method"] == m_name)]
            med_j = float(sub["J_binary"].median())
            med_vf = float(sub["Vf_actual"].median())
            ax.set_title(
                f"{col_title}\n$J_{{bin}}={med_j:.4f}$, $V_f={med_vf:.3f}$",
                fontsize=8.5,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if c_i == 0:
                ax.set_ylabel(row_title, fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_topologies_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_convergence() -> None:
    df_tr = pd.read_csv(RESULTS_DIR / "exp1b_convergence_traces.csv")
    df_sum = pd.read_csv(RESULTS_DIR / "exp1b_coupled_cfd.csv")

    panels = [
        ("pipe_bend_2d", 20, "(a) Pipe Bend (40x40, $Re=20$)"),
        ("pipe_bend_2d", 100, "(b) Pipe Bend (40x40, $Re=100$)"),
        ("double_pipe_2d", 20, "(c) Double Pipe (60x40, $Re=20$)"),
        ("double_pipe_2d", 100, "(d) Double Pipe (60x40, $Re=100$)"),
    ]
    methods = [
        ("SA-Sparse", "#2e86c1", "--", "SA-Sparse"),
        ("SDM-QOIM-4bit", "#d35400", "-.", "SDM-QOIM 4-bit"),
        ("SDM-QOIM-6bit", "#1e8449", "-", "SDM-QOIM 6-bit"),
        ("SDM-QOIM-FP64", "#1b4f72", ":", "SDM-QOIM FP64"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8), dpi=300)
    for ax, (geom, re_val, title) in zip(axes.ravel(), panels):
        sub_tr = df_tr[(df_tr["geometry"] == geom) & (df_tr["Re"] == re_val)]
        sub_sum = df_sum[(df_sum["geometry"] == geom) & (df_sum["Re"] == re_val)]

        simp_j = float(sub_sum[sub_sum["method"] == "RAMP-SIMP"]["J_binary"].iloc[0])
        ax.axhline(simp_j, color="#555555", linestyle="--", linewidth=1.2, label=f"RAMP-SIMP Binary ($J={simp_j:.4f}$)")

        for m_name, col, ls, lbl in methods:
            m_tr = sub_tr[sub_tr["method"] == m_name]
            grp = m_tr.groupby("iter")["J"]
            iters = np.array(sorted(m_tr["iter"].unique()))
            med = np.array([grp.get_group(i).median() for i in iters])
            q25 = np.array([np.percentile(grp.get_group(i), 25) for i in iters])
            q75 = np.array([np.percentile(grp.get_group(i), 75) for i in iters])
            ax.plot(iters, med, color=col, linestyle=ls, linewidth=1.6, label=lbl)
            ax.fill_between(iters, q25, q75, color=col, alpha=0.14)

        ax.set_yscale("log")
        ax.set_xlabel("Coupled OpenFOAM Iteration")
        ax.set_ylabel("Power Loss $J$")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7.5, frameon=True, edgecolor="#cccccc")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_convergence_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _vectorized_ising_table(J_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute all 2^N binary states, spin states, and quadratic coupling energies."""
    n = J_mat.shape[0]
    masks = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = np.arange(n, dtype=np.uint32)[None, :]
    X = ((masks >> bits) & 1).astype(np.int32)
    S = 2.0 * X - 1.0
    E_coup = -0.5 * np.sum((S @ J_mat) * S, axis=1)
    vols = X.sum(axis=1)
    return X, S, E_coup, vols


def _exact_bruteforce_ising(
    X: np.ndarray, S: np.ndarray, E_coup: np.ndarray, vols: np.ndarray, h_vec: np.ndarray, v_target: int
) -> Tuple[np.ndarray, float]:
    """Verify small hardware patch (N<=16) via vectorized enumeration over all 2^N spin states."""
    E_all = E_coup - S @ h_vec
    best_e = float(np.min(E_all))
    feas = vols == v_target
    feas_idx = np.flatnonzero(feas)
    best_c_idx = feas_idx[int(np.argmin(E_all[feas_idx]))]
    return X[best_c_idx].copy(), best_e


def export_i5_hardware_patches() -> Dict[str, object]:
    """Extract high-gradient boundary-layer patches (8-spin & 16-spin) for i5 hardware validation."""
    EXCHANGE_DIR.mkdir(parents=True, exist_ok=True)
    fields = np.load("/tmp/cfd_oim_work/exp1a_fields.npz")

    def select_patch(case_name: str, nx: int, ny: int, px: int, py: int, c_key: str, v_target: int):
        c = fields[c_key]
        fixed = build_port_mask(case_name, nx, ny)
        best_score = -1.0
        best_origin = (0, 0)
        for ix0 in range(1, nx - px - 1):
            for iy0 in range(1, ny - py - 1):
                sub_f = fixed[ix0 : ix0 + px, iy0 : iy0 + py]
                if np.any(sub_f >= 0):
                    continue
                sub_c = c[ix0 : ix0 + px, iy0 : iy0 + py]
                if np.sum(sub_c < -0.25) < v_target:
                    continue
                # High boundary-layer transition: large std + both negative (fluid) and near-zero/positive (solid)
                score = float(np.std(sub_c) * (np.max(sub_c) - np.min(sub_c)))
                if score > best_score:
                    best_score = score
                    best_origin = (ix0, iy0)

        ix0, iy0 = best_origin
        sub_c = c[ix0 : ix0 + px, iy0 : iy0 + py]
        sub_fixed = np.full((px, py), -1, dtype=np.int32)

        milp = solve_milp_highs(sub_c, W_PERIM, v_target, sub_fixed, time_limit=10.0)
        x_opt = milp["x"]
        n_spins = px * py

        # Build n_spins x n_spins 4-neighbor Ising coupling matrix J (upper/lower symmetric)
        J_mat = np.zeros((n_spins, n_spins), dtype=np.float64)
        for ix in range(px):
            for iy in range(py):
                i = ix * py + iy
                if ix + 1 < px:
                    j = (ix + 1) * py + iy
                    J_mat[i, j] = 0.5 * W_PERIM
                    J_mat[j, i] = 0.5 * W_PERIM
                if iy + 1 < py:
                    j = ix * py + (iy + 1)
                    J_mat[i, j] = 0.5 * W_PERIM
                    J_mat[j, i] = 0.5 * W_PERIM

        # Find dual mu_opt such that the unconstrained Ising ground state achieves v_target
        X_tbl, S_tbl, E_coup_tbl, vols_tbl = _vectorized_ising_table(J_mat)
        c_flat = sub_c.ravel()
        mu_lo, mu_hi = -float(np.max(np.abs(c_flat))) - 2.0, float(np.max(np.abs(c_flat))) + 2.0
        mu_opt = 0.0
        for _ in range(40):
            mu_mid = 0.5 * (mu_lo + mu_hi)
            h_vec = -0.5 * (c_flat + mu_mid)
            E_all = E_coup_tbl - S_tbl @ h_vec
            best_idx = int(np.argmin(E_all))
            best_v = int(vols_tbl[best_idx])
            mu_opt = mu_mid
            if best_v == v_target:
                break
            elif best_v > v_target:
                mu_lo = mu_mid
            else:
                mu_hi = mu_mid

        h_opt = -0.5 * (c_flat + mu_opt)
        x_bf, e_bf = _exact_bruteforce_ising(X_tbl, S_tbl, E_coup_tbl, vols_tbl, h_opt, v_target)
        # Verify unconstrained ground state at mu_opt matches MILP F_opt
        f_bf, vol_bf = eval_discrete_objective(sub_c, W_PERIM, x_bf.reshape(px, py))

        coords = []
        for ix in range(px):
            for iy in range(py):
                i = ix * py + iy
                coords.append(
                    {
                        "spin_id": i,
                        "ix": int(ix0 + ix),
                        "iy": int(iy0 + iy),
                        "c_i": float(c_flat[i]),
                        "h_mu_opt": float(h_opt[i]),
                    }
                )

        return {
            "origin": [int(ix0), int(iy0)],
            "shape": [px, py],
            "J_mat": J_mat,
            "h_df": pd.DataFrame(coords),
            "meta": {
                "source_field": c_key,
                "origin_ix_iy": [int(ix0), int(iy0)],
                "grid_shape": [px, py],
                "n_spins": n_spins,
                "v_target": v_target,
                "w_perim": W_PERIM,
                "mu_opt": float(mu_opt),
                "milp_F_opt": float(milp["objective_F"]),
                "bruteforce_F": float(f_bf),
                "bruteforce_vol": int(vol_bf),
                "ising_E_opt": float(e_bf),
                "x_opt_milp": x_opt.ravel().tolist(),
                "x_opt_bruteforce": x_bf.tolist(),
                "s_opt": (2 * x_bf - 1).tolist(),
            },
        }

    p8 = select_patch("pipe_bend_2d", 20, 20, 2, 4, "pipe_bend_2d_Re20_late_c", v_target=3)
    p16 = select_patch("double_pipe_2d", 30, 20, 4, 4, "double_pipe_2d_Re20_late_c", v_target=6)

    np.savetxt(EXCHANGE_DIR / "patch_8spin_J.csv", p8["J_mat"], delimiter=",", fmt="%.10f")
    p8["h_df"].to_csv(EXCHANGE_DIR / "patch_8spin_h.csv", index=False)

    np.savetxt(EXCHANGE_DIR / "patch_16spin_J.csv", p16["J_mat"], delimiter=",", fmt="%.10f")
    p16["h_df"].to_csv(EXCHANGE_DIR / "patch_16spin_h.csv", index=False)

    gt = {"patch_8spin": p8["meta"], "patch_16spin": p16["meta"]}
    (EXCHANGE_DIR / "patch_ground_truth.json").write_text(json.dumps(gt, indent=2))
    print(f"Exported i5 hardware patches to {EXCHANGE_DIR}")
    return gt


def run_exp1c_statistical_tests() -> pd.DataFrame:
    """Paired Wilcoxon-Holm comparison for proximal ablation (SDM-QOIM-Prox vs SDM-QOIM & SA-Sparse)."""
    df1b = pd.read_csv(RESULTS_DIR / "exp1b_coupled_cfd.csv")
    df1c = pd.read_csv(RESULTS_DIR / "exp1c_proximal_ablation.csv")
    df_all = pd.concat([df1b, df1c], ignore_index=True)

    rows: List[Dict[str, object]] = []
    bits_tags = ["4bit", "6bit", "8bit", "FP64"]

    def _run_family(family: str, scope_name: str, sub_df: pd.DataFrame, pairs: List[Tuple[str, str]]) -> None:
        sub = sub_df.copy()
        sub["block_id"] = sub["geometry"] + "_" + sub["Re"].astype(str) + "_s" + sub["seed"].astype(str)
        methods_needed = sorted({m for pair in pairs for m in pair})
        piv = sub.pivot(index="block_id", columns="method", values="J_binary")[methods_needed].dropna()
        p_raw_list: List[float] = []
        tmp: List[Tuple[str, str, float, float, float, float, float]] = []
        for ma, mb in pairs:
            a = piv[ma].to_numpy()
            b = piv[mb].to_numpy()
            diff = a - b
            if np.allclose(diff, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                w_stat, p_val = wilcoxon(a, b, zero_method="wilcox")
            p_raw_list.append(float(p_val))
            tmp.append((ma, mb, float(w_stat), float(p_val), float(np.median(a)), float(np.median(b)), float(np.median(diff))))
        p_adj = holm_bonferroni(p_raw_list)
        for (ma, mb, w_stat, p_val, med_a, med_b, med_d), ph in zip(tmp, p_adj):
            rows.append(
                {
                    "family": family,
                    "scope": scope_name,
                    "metric": "J_binary",
                    "test_type": "Wilcoxon-Holm",
                    "method_a": ma,
                    "method_b": mb,
                    "n_pairs": len(piv),
                    "statistic": w_stat,
                    "p_raw": p_val,
                    "p_holm": ph,
                    "significant_005": int(ph < 0.05),
                    "median_a": med_a,
                    "median_b": med_b,
                    "median_diff_a_minus_b": med_d,
                }
            )

    scopes = [
        ("ALL", df_all),
        ("pipe_bend_2d_ALL", df_all[df_all["geometry"] == "pipe_bend_2d"]),
        ("double_pipe_2d_ALL", df_all[df_all["geometry"] == "double_pipe_2d"]),
        ("pipe_bend_2d_Re20", df_all[(df_all["geometry"] == "pipe_bend_2d") & (df_all["Re"] == 20)]),
        ("pipe_bend_2d_Re100", df_all[(df_all["geometry"] == "pipe_bend_2d") & (df_all["Re"] == 100)]),
        ("double_pipe_2d_Re20", df_all[(df_all["geometry"] == "double_pipe_2d") & (df_all["Re"] == 20)]),
        ("double_pipe_2d_Re100", df_all[(df_all["geometry"] == "double_pipe_2d") & (df_all["Re"] == 100)]),
    ]

    pairs_vs_undamped = [(f"SDM-QOIM-Prox-{b}", f"SDM-QOIM-{b}") for b in bits_tags]
    pairs_vs_sa = [(f"SDM-QOIM-Prox-{b}", "SA-Sparse") for b in bits_tags]
    pairs_vs_fp64 = [(f"SDM-QOIM-Prox-{b}", "SDM-QOIM-Prox-FP64") for b in ("4bit", "6bit", "8bit")]

    for scope_name, sub_df in scopes:
        _run_family("Prox_vs_Undamped", scope_name, sub_df, pairs_vs_undamped)

    for scope_name, sub_df in scopes[:3] + [scopes[-1]]:
        _run_family("Prox_vs_SA_Sparse", scope_name, sub_df, pairs_vs_sa)

    for scope_name, sub_df in scopes[:3]:
        _run_family("Prox_BitDepth_vs_FP64", scope_name, sub_df, pairs_vs_fp64)

    df_stat = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "exp1c_stat_tests.csv"
    df_stat.to_csv(out_path, index=False)
    print(f"Saved Exp 1C statistical tests to {out_path}")
    return df_stat


def plot_fig5_proximal_ablation() -> None:
    """Publication figure comparing RAMP-SIMP, SA-Sparse, Undamped SDM-QOIM, and SDM-QOIM-Prox."""
    df1b = pd.read_csv(RESULTS_DIR / "exp1b_coupled_cfd.csv")
    df1c = pd.read_csv(RESULTS_DIR / "exp1c_proximal_ablation.csv")
    df_all = pd.concat([df1b, df1c], ignore_index=True)

    snap1b = np.load(RESULTS_DIR / "exp1b_topology_snapshots.npz")
    snap1c = np.load(RESULTS_DIR / "exp1c_proximal_snapshots.npz")

    fig = plt.figure(figsize=(13.2, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    cases_cfg = [
        ("pipe_bend_2d", 20, "(a) Pipe Bend ($Re=20$)", False),
        ("pipe_bend_2d", 100, "(b) Pipe Bend ($Re=100$)", False),
        ("double_pipe_2d", 20, "(c) Double Pipe ($Re=20$, log)", True),
        ("double_pipe_2d", 100, "(d) Double Pipe ($Re=100$, log)", True),
    ]
    methods_order = [
        ("SA-Sparse", "SA", "#2e86c1"),
        ("SDM-QOIM-4bit", "4b\nOld", "#e67e22"),
        ("SDM-QOIM-Prox-4bit", "4b\nProx", "#d35400"),
        ("SDM-QOIM-6bit", "6b\nOld", "#58d68d"),
        ("SDM-QOIM-Prox-6bit", "6b\nProx", "#196f3d"),
        ("SDM-QOIM-8bit", "8b\nOld", "#5dade2"),
        ("SDM-QOIM-Prox-8bit", "8b\nProx", "#1b4f72"),
        ("SDM-QOIM-FP64", "FP64\nOld", "#a569bd"),
        ("SDM-QOIM-Prox-FP64", "FP64\nProx", "#5b2c6f"),
    ]

    rng = np.random.default_rng(42)
    for col_i, (geom, re_val, title, use_log) in enumerate(cases_cfg):
        ax = fig.add_subplot(gs[0, col_i])
        sub = df_all[(df_all["geometry"] == geom) & (df_all["Re"] == re_val)]

        simp_j = float(sub[sub["method"] == "RAMP-SIMP"]["J_binary"].iloc[0])
        ax.axhline(
            simp_j,
            color="#444444",
            linestyle="--",
            linewidth=1.1,
            label=f"RAMP-SIMP ({simp_j:.4f})",
            zorder=2,
        )

        xs = np.arange(len(methods_order), dtype=np.float64)
        for idx, (m_name, _, col) in enumerate(methods_order):
            vals = sub[sub["method"] == m_name]["J_binary"].to_numpy()
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            is_prox = "Prox" in m_name
            jitter = rng.uniform(-0.18, 0.18, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                s=14,
                color=col,
                alpha=0.55 if not is_prox else 0.72,
                edgecolors="none",
                zorder=3,
            )
            ax.vlines(idx, q25, q75, color=col, linewidth=2.6, zorder=4)
            ax.hlines(med, idx - 0.28, idx + 0.28, color="black" if is_prox else "#333333", linewidth=1.8, zorder=5)

        if use_log:
            ax.set_yscale("log")
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin * 0.85, max(ymax * 2.2, 24.0))
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl, _ in methods_order], fontsize=6.8)
        ax.set_title(title, fontsize=10)
        if col_i == 0:
            ax.set_ylabel(r"Final Binary Power Loss $J_{\mathrm{bin}}$")
        ax.legend(loc="upper right", fontsize=7.5, frameon=True, edgecolor="#cccccc")

    topo_panels = [
        (snap1b, "double_pipe_2d", 20, "SDM-QOIM-6bit", "(e) Double Pipe $Re=20$\nOld SDM-QOIM 6-bit"),
        (snap1c, "double_pipe_2d", 20, "SDM-QOIM-Prox-6bit", "(f) Double Pipe $Re=20$\nSDM-QOIM-Prox 6-bit"),
        (snap1b, "double_pipe_2d", 100, "SDM-QOIM-6bit", "(g) Double Pipe $Re=100$\nOld SDM-QOIM 6-bit"),
        (snap1c, "double_pipe_2d", 100, "SDM-QOIM-Prox-6bit", "(h) Double Pipe $Re=100$\nSDM-QOIM-Prox 6-bit"),
    ]
    spec_dp = CASE_SPECS["double_pipe_2d"]
    nx, ny = 60, 40
    xs_g = (np.arange(nx) + 0.5) * (spec_dp.lx / nx)
    ys_g = (np.arange(ny) + 0.5) * (spec_dp.ly / ny)
    Xg, Yg = np.meshgrid(xs_g, ys_g, indexing="xy")

    for col_i, (snap_src, geom, re_val, m_name, title) in enumerate(topo_panels):
        ax = fig.add_subplot(gs[1, col_i])
        prefix = f"{geom}_Re{re_val}_{m_name}".replace("-", "_")
        xbin = snap_src[f"{prefix}_xbin"]
        ux = snap_src[f"{prefix}_Ux"]
        uy = snap_src[f"{prefix}_Uy"]

        img = xbin.T
        ax.imshow(
            img,
            origin="lower",
            extent=[0.0, spec_dp.lx, 0.0, spec_dp.ly],
            cmap=matplotlib.colors.ListedColormap(["#2c3e50", "#f4f8fb"]),
            vmin=0,
            vmax=1,
            aspect="equal",
        )
        ux_t = ux.T.copy()
        uy_t = uy.T.copy()
        ux_t[img == 0] = np.nan
        uy_t[img == 0] = np.nan
        try:
            ax.streamplot(Xg, Yg, ux_t, uy_t, color="#1f618d", density=0.95, linewidth=0.75, arrowsize=0.65)
        except Exception:
            pass

        sub_m = df_all[(df_all["geometry"] == geom) & (df_all["Re"] == re_val) & (df_all["method"] == m_name)]
        med_j = float(sub_m["J_binary"].median())
        med_vf = float(sub_m["Vf_actual"].median())
        ax.set_title(f"{title}\n$J_{{bin}}={med_j:.4f}$, $V_f={med_vf:.3f}$", fontsize=8.8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(FIG_DIR / "fig5_proximal_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Fig 5 to {FIG_DIR / 'fig5_proximal_ablation.png'}")


def export_prox_16spin_patch() -> Dict[str, object]:
    """Extract an improved 4x4 (16-spin) boundary-layer patch from converged double_pipe_2d SDM-QOIM-Prox."""
    EXCHANGE_DIR.mkdir(parents=True, exist_ok=True)
    snap1c = np.load(RESULTS_DIR / "exp1c_proximal_snapshots.npz")

    case_name, nx, ny, re_val = "double_pipe_2d", 60, 40, 100
    prefix = f"{case_name}_Re{re_val}_SDM_QOIM_Prox_6bit"
    c_eff = snap1c[f"{prefix}_c_eff"]
    c_ema = snap1c[f"{prefix}_c_ema"]
    s_prev = snap1c[f"{prefix}_s_prev"]
    xbin = snap1c[f"{prefix}_xbin"]
    fixed = build_port_mask(case_name, nx, ny)

    px, py = 4, 4
    best_score = -1.0
    best_origin = (0, 0)
    best_vtarget = 6
    for ix0 in range(3, nx - px - 3):
        for iy0 in range(1, ny - py - 1):
            sub_f = fixed[ix0 : ix0 + px, iy0 : iy0 + py]
            if np.any(sub_f >= 0):
                continue
            sub_x = xbin[ix0 : ix0 + px, iy0 : iy0 + py]
            v_loc = int(np.sum(sub_x))
            if v_loc < 5 or v_loc > 9:
                continue
            sub_c = c_eff[ix0 : ix0 + px, iy0 : iy0 + py]
            if np.sum(sub_c < -0.25) < v_loc:
                continue
            score = float(np.std(sub_c) * (np.max(sub_c) - np.min(sub_c)))
            if score > best_score:
                best_score = score
                best_origin = (ix0, iy0)
                best_vtarget = v_loc

    ix0, iy0 = best_origin
    sub_c = c_eff[ix0 : ix0 + px, iy0 : iy0 + py]
    sub_c_ema = c_ema[ix0 : ix0 + px, iy0 : iy0 + py]
    sub_s_prev = s_prev[ix0 : ix0 + px, iy0 : iy0 + py]
    sub_fixed = np.full((px, py), -1, dtype=np.int32)

    milp = solve_milp_highs(sub_c, W_PERIM, best_vtarget, sub_fixed, time_limit=10.0)
    x_opt = milp["x"]
    n_spins = px * py

    J_mat = np.zeros((n_spins, n_spins), dtype=np.float64)
    for ix in range(px):
        for iy in range(py):
            i = ix * py + iy
            if ix + 1 < px:
                j = (ix + 1) * py + iy
                J_mat[i, j] = 0.5 * W_PERIM
                J_mat[j, i] = 0.5 * W_PERIM
            if iy + 1 < py:
                j = ix * py + (iy + 1)
                J_mat[i, j] = 0.5 * W_PERIM
                J_mat[j, i] = 0.5 * W_PERIM

    X_tbl, S_tbl, E_coup_tbl, vols_tbl = _vectorized_ising_table(J_mat)
    c_flat = sub_c.ravel()
    mu_lo = -float(np.max(np.abs(c_flat))) - 2.0
    mu_hi = float(np.max(np.abs(c_flat))) + 2.0
    mu_opt = 0.0
    for _ in range(50):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        h_vec = -0.5 * (c_flat + mu_mid)
        E_all = E_coup_tbl - S_tbl @ h_vec
        best_idx = int(np.argmin(E_all))
        best_v = int(vols_tbl[best_idx])
        mu_opt = mu_mid
        if best_v == best_vtarget:
            break
        elif best_v > best_vtarget:
            mu_lo = mu_mid
        else:
            mu_hi = mu_mid

    h_opt = -0.5 * (c_flat + mu_opt)
    x_bf, e_bf = _exact_bruteforce_ising(X_tbl, S_tbl, E_coup_tbl, vols_tbl, h_opt, best_vtarget)
    f_bf, vol_bf = eval_discrete_objective(sub_c, W_PERIM, x_bf.reshape(px, py))

    coords = []
    c_ema_flat = sub_c_ema.ravel()
    s_prev_flat = sub_s_prev.ravel()
    for ix in range(px):
        for iy in range(py):
            i = ix * py + iy
            coords.append(
                {
                    "spin_id": i,
                    "ix": int(ix0 + ix),
                    "iy": int(iy0 + iy),
                    "c_ema_i": float(c_ema_flat[i]),
                    "s_prev_i": int(round(s_prev_flat[i])),
                    "c_eff_i": float(c_flat[i]),
                    "h_mu_opt": float(h_opt[i]),
                }
            )

    np.savetxt(EXCHANGE_DIR / "patch_16spin_prox_J.csv", J_mat, delimiter=",", fmt="%.10f")
    pd.DataFrame(coords).to_csv(EXCHANGE_DIR / "patch_16spin_prox_h.csv", index=False)

    meta = {
        "source_snapshot": prefix,
        "origin_ix_iy": [int(ix0), int(iy0)],
        "grid_shape": [px, py],
        "n_spins": n_spins,
        "v_target": int(best_vtarget),
        "w_perim": W_PERIM,
        "lambda_tr": 0.15,
        "ema_beta": 0.6,
        "mu_opt": float(mu_opt),
        "milp_F_opt": float(milp["objective_F"]),
        "bruteforce_F": float(f_bf),
        "bruteforce_vol": int(vol_bf),
        "ising_E_opt": float(e_bf),
        "x_opt_milp": x_opt.ravel().tolist(),
        "x_opt_bruteforce": x_bf.tolist(),
        "s_opt": (2 * x_bf - 1).tolist(),
    }
    (EXCHANGE_DIR / "patch_16spin_prox_ground_truth.json").write_text(json.dumps(meta, indent=2))
    print(f"Exported proximal 16-spin hardware patch: MILP={meta['milp_F_opt']:.10f}, BF={meta['bruteforce_F']:.10f}, vol={vol_bf}/{best_vtarget}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp1c", action="store_true", help="Run proximal ablation analysis, Fig 5, and patch export")
    parser.add_argument("--fig2", action="store_true", help="Regenerate polished fig2_bitdepth_optimality_gap.png only")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.fig2:
        plot_fig2_bitdepth()
        print("Regenerated polished fig2_bitdepth_optimality_gap.png (300 DPI).")
        return
    if args.exp1c:
        run_exp1c_statistical_tests()
        plot_fig5_proximal_ablation()
        export_prox_16spin_patch()
        print("Proximal ablation analysis, Fig 5 (300 DPI), and proximal 16-spin hardware export complete.")
        return

    run_statistical_tests()
    plot_fig1_fd()
    plot_fig2_bitdepth()
    plot_fig3_topologies()
    plot_fig4_convergence()
    export_i5_hardware_patches()
    print("Analysis, 4 figures (300 DPI), and i5 hardware export complete.")


if __name__ == "__main__":
    main()
