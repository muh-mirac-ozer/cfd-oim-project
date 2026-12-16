"""Generate Fig 9 (300 DPI): 2D Mesh Independence & 3D Solid-Wall OpenFOAM vs. SimScale Validation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

from export_3d_channels import _extract_channel_polygons
from openfoam_io import REPO_ROOT

RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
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


def _plot_masked_midplane(
    ax: plt.Axes,
    u_arr: np.ndarray,
    x_bin: np.ndarray,
    title: str,
    vmax: float,
) -> matplotlib.contour.TriContourSet:
    """Plot 3D z=0.125 m velocity magnitude |U| cleanly masked to the extracted fluid polygon."""
    pts_fluid, _ = _extract_channel_polygons("pipe_bend_2d", x_bin, 1.0, 1.0)[0]
    poly_path = MplPath(pts_fluid)

    # Background solid region in clean dark slate; white inside channel
    x_f = u_arr[:, 0]
    y_f = u_arr[:, 1]
    u_mag = np.linalg.norm(u_arr[:, 3:6], axis=1)

    tri = mtri.Triangulation(x_f, y_f)
    cx = np.mean(x_f[tri.triangles], axis=1)
    cy = np.mean(y_f[tri.triangles], axis=1)
    centroids = np.column_stack([cx, cy])
    inside = poly_path.contains_points(centroids, radius=-1e-5)
    tri.set_mask(~inside)

    ax.set_facecolor("#2c3e50")
    ax.grid(False)
    levels = np.linspace(0.0, vmax, 21)
    tcf = ax.tricontourf(tri, u_mag, levels=levels, cmap="viridis", extend="max")
    # Outline exact channel wall
    closed = np.vstack([pts_fluid, pts_fluid[0]])
    ax.plot(closed[:, 0], closed[:, 1], color="#111111", linewidth=0.9)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_title(title, fontsize=9.8)
    return tcf


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_mesh = pd.read_csv(RESULTS_DIR / "mesh_independence.csv")
    df_of = pd.read_csv(RESULTS_DIR / "validation_3d_openfoam.csv")
    df_ss = pd.read_csv(RESULTS_DIR / "validation_3d_simscale.csv")
    mp = np.load(RESULTS_DIR / "validation_3d_midplanes.npz")
    s1b = np.load(RESULTS_DIR / "exp1b_topology_snapshots.npz")
    s1c = np.load(RESULTS_DIR / "exp1c_proximal_snapshots.npz")

    fig = plt.figure(figsize=(12.6, 8.0), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.28)

    # Row 1: Panel (a) Mesh Independence across 1x -> 2x -> 3x
    mesh_panels = [
        ("pipe_bend_2d", 20, "(a1) Mesh Independence: Pipe Bend ($Re=20$)", ["40x40\n(1x)", "80x80\n(2x)", "120x120\n(3x)"]),
        ("pipe_bend_2d", 100, "(a2) Mesh Independence: Pipe Bend ($Re=100$)", ["40x40\n(1x)", "80x80\n(2x)", "120x120\n(3x)"]),
        ("double_pipe_2d", 100, "(a3) Mesh Independence: Double Pipe ($Re=100$)", ["60x40\n(1x)", "120x80\n(2x)", "180x120\n(3x)"]),
    ]
    method_styles = [
        ("RAMP-SIMP", "#34495e", "--", "s", "RAMP-SIMP (Thresh.)"),
        ("SDM-QOIM-Prox-4bit", "#d35400", "-", "o", "SDM-QOIM-Prox 4-bit"),
        ("SDM-QOIM-Prox-6bit", "#196f3d", "-", "^", "SDM-QOIM-Prox 6-bit"),
    ]
    for col_i, (geom, re_val, title, xticklabels) in enumerate(mesh_panels):
        ax = fig.add_subplot(gs[0, col_i])
        sub = df_mesh[(df_mesh["geometry"] == geom) & (df_mesh["Re"] == re_val)]
        for m_name, col, ls, mk, lbl in method_styles:
            msub = sub[sub["method"] == m_name].sort_values("scale_factor")
            xs = msub["scale_factor"].to_numpy()
            ys = msub["J_bin"].to_numpy()
            ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=6.0, linewidth=1.6, label=lbl)
            # Annotate 3x value neatly
            ax.annotate(
                f"{ys[-1]:.4f}",
                xy=(xs[-1], ys[-1]),
                xytext=(-6, 5 if m_name != "SDM-QOIM-Prox-6bit" else -12),
                textcoords="offset points",
                ha="right",
                fontsize=7.5,
                color=col,
            )
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(xticklabels, fontsize=8.0)
        ax.set_xlim(0.75, 3.25)
        ax.set_ylim(0.0, float(sub["J_bin"].max()) * 1.24)
        ax.set_title(title)
        if col_i == 0:
            ax.set_ylabel(r"Power Loss $J_{\mathrm{bin}}$")
        ax.legend(loc="best", frameon=True, edgecolor="#cccccc")

    # Row 2, Col 0: Panel (b1) 3D Solid-Wall Pressure Drop Comparison (OpenFOAM vs SimScale)
    ax_b1 = fig.add_subplot(gs[1, 0])
    labels_3d = ["Pipe Bend\nRAMP-SIMP", "Pipe Bend\nQOIM-Prox 4b", "Double Pipe\nRAMP-SIMP", "Double Pipe\nQOIM-Prox 6b"]
    design_order = [
        "pipe_bend_Re100_RAMP_SIMP",
        "pipe_bend_Re100_SDM_QOIM_Prox_4bit",
        "double_pipe_Re100_RAMP_SIMP",
        "double_pipe_Re100_SDM_QOIM_Prox_6bit",
    ]
    of_idx = df_of.set_index("design_name")
    ss_idx = df_ss.set_index("design_name")

    dp_of = [float(of_idx.loc[d, "delta_p_3d_Pa"]) for d in design_order]
    dp_ss = [float(ss_idx.loc[d, "delta_p_simscale_Pa"]) for d in design_order[:2]]

    x_all = np.arange(len(labels_3d), dtype=np.float64)
    width = 0.34
    bars_of = ax_b1.bar(x_all - width / 2, dp_of, width, color="#1b4f72", edgecolor="black", linewidth=0.6, label="OpenFOAM 3D (55k–76k cells)")
    bars_ss = ax_b1.bar(x_all[:2] + width / 2, dp_ss, width, color="#c0392b", edgecolor="black", linewidth=0.6, label="SimScale 3D (~400k cells)")

    for b in bars_of:
        h = b.get_height()
        ax_b1.text(b.get_x() + b.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1b4f72")
    for b in bars_ss:
        h = b.get_height()
        ax_b1.text(b.get_x() + b.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color="#c0392b")

    # Mark single-region N/A for double_pipe on SimScale
    for xi in (2, 3):
        ax_b1.text(xi + width / 2, 0.25, "N/A*", ha="center", va="bottom", fontsize=7.2, color="#666666")

    ax_b1.annotate(
        "OpenFOAM: -74.0%\nSimScale: -68.7%",
        xy=(1.0, 2.55),
        xytext=(1.18, 5.20),
        ha="center",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8f9f9", "edgecolor": "#aaaaaa"},
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
    )
    ax_b1.set_xticks(x_all)
    ax_b1.set_xticklabels(labels_3d, fontsize=7.5)
    ax_b1.set_ylim(0.0, 7.6)
    ax_b1.set_ylabel(r"3D Solid-Wall $\Delta p$ (Pa)")
    ax_b1.set_title("(b1) 3D Brinkman-Free $\\Delta p$ ($Re=100$, $H=0.25$ m)")
    ax_b1.legend(loc="upper right", fontsize=7.4, frameon=True, edgecolor="#cccccc")

    # Row 2, Col 1 & 2: Midplane (z = 0.125 m) 3D velocity contours
    ax_b2 = fig.add_subplot(gs[1, 1])
    tcf2 = _plot_masked_midplane(
        ax_b2,
        mp["pipe_bend_Re100_RAMP_SIMP_U"],
        s1b["pipe_bend_2d_Re100_RAMP_SIMP_xbin"],
        title=f"(b2) 3D OpenFOAM $z=H/2$: RAMP-SIMP\n($\\Delta p=5.59$ Pa, $|U|_{{\\max}}=3.68$ m/s)",
        vmax=3.70,
    )

    ax_b3 = fig.add_subplot(gs[1, 2])
    tcf3 = _plot_masked_midplane(
        ax_b3,
        mp["pipe_bend_Re100_SDM_QOIM_Prox_4bit_U"],
        s1c["pipe_bend_2d_Re100_SDM_QOIM_Prox_4bit_xbin"],
        title=f"(b3) 3D OpenFOAM $z=H/2$: SDM-QOIM-Prox 4b\n($\\Delta p=1.45$ Pa, $|U|_{{\\max}}=1.68$ m/s)",
        vmax=3.70,
    )

    cbar = fig.colorbar(tcf2, ax=[ax_b2, ax_b3], fraction=0.024, pad=0.03)
    cbar.set_label(r"Mid-Plane Velocity $|U|$ (m/s)")

    out_path = FIG_DIR / "fig9_3d_and_mesh_validation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
