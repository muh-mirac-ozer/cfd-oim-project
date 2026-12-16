"""LTspice 8-Spin Physical 2N3904 LC Oscillator Ising Machine Driver & Analyzer."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCHANGE_DIR = REPO_ROOT / "exchange"
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
LTSPICE_DIR = REPO_ROOT / "hardware_proteus" / "ltspice"

LTSPICE_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ADI" / "LTspice" / "LTspice.exe"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.0,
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


def quantize_mid_tread(val: np.ndarray, scale: float, bits: int) -> np.ndarray:
    qmax = (1 << (bits - 1)) - 1
    q = np.clip(np.round((val / scale) * qmax), -qmax, qmax)
    return (q / qmax) * scale


def build_8spin_netlist(
    J_q: np.ndarray,
    h_q: np.ndarray,
    scale: float,
    bits: int,
    seed: int = 0,
    sigma_tol: float = 0.0,
    title_tag: str = "nominal",
) -> str:
    """Generate physical 100 kHz 8-spin 2N3904 cross-coupled LC OIM SPICE netlist."""
    rng = np.random.default_rng(seed + 1000 * bits + int(round(sigma_tol * 10000)))
    R_min = 4700.0  # Weight scale maps to 4.7 kOhm (matched to tank R=4.7 kOhm)

    def pert(val: float) -> float:
        if sigma_tol <= 0.0:
            return val
        factor = float(np.clip(1.0 + sigma_tol * rng.normal(), 0.70, 1.30))
        return val * factor

    lines = [
        f"* 8-Spin 2N3904 Differential LC OIM ({bits}-bit, {title_tag}, sigma={sigma_tol*100:.1f}%, seed={seed})",
        "Vdd vdd 0 DC 5.0",
        f"Rdiv1 vdd vbias {pert(16000.0):.2f}",
        f"Rdiv2 vbias 0 {pert(10000.0):.2f}",
        f"Cdiv vbias 0 {pert(100e-9):.4e}",
        "",
        "* 100 kHz Differential Local-Field Reference (0 deg and 180 deg, centered at 5.0V)",
        "Vrefp vrefp 0 SIN(5.0 1.75 100k 0 0 90)",
        "Vrefn vrefn 0 SIN(5.0 1.75 100k 0 0 270)",
        "",
        "* 2f0 = 200 kHz SHIL Subharmonic Pump (0/180 deg aligned, ramped 80us..300us)",
        "Bshil vpump 0 V = 0.55 * min(1.0, max(0.0, (time-80u)/220u)) * sin(2*pi*200k*time - 0.75)",
        "",
    ]

    for i in range(8):
        ipulse = float(rng.choice([-1.0, 1.0]) * rng.uniform(5e-6, 15e-6))
        lines += [
            f"* --- Oscillator Spin {i} (h_q={h_q[i]:.6f}) ---",
            f"L{i}a vdd vp{i} {pert(0.5e-3):.6e} Rser=2.5",
            f"L{i}b vdd vn{i} {pert(0.5e-3):.6e} Rser=2.5",
            f"C{i} vp{i} vn{i} {pert(2.518e-9):.6e}",
            f"Rtank{i} vp{i} vn{i} {pert(4700.0):.2f}",
            f"Q{i}a vp{i} b{i}a vt{i} 0 2N3904",
            f"Q{i}b vn{i} b{i}b vt{i} 0 2N3904",
            f"Cb{i}a vn{i} b{i}a {pert(10e-9):.4e}",
            f"Cb{i}b vp{i} b{i}b {pert(10e-9):.4e}",
            f"Rb{i}a vbias b{i}a {pert(22000.0):.2f}",
            f"Rb{i}b vbias b{i}b {pert(22000.0):.2f}",
            f"Rtail{i} vt{i} 0 {pert(2700.0):.2f}",
            f"Cshil{i} vpump vt{i} {pert(2.2e-9):.4e}",
            f"Ikick{i} vp{i} vn{i} PULSE(0 {ipulse:.3e} 0 10n 10n 300n 1)",
        ]
        if abs(h_q[i]) > 1e-12:
            Rh = pert(R_min * (scale / abs(h_q[i])))
            if h_q[i] > 0:
                lines.append(f"Rhp{i} vp{i} vrefp {Rh:.2f}")
                lines.append(f"Rhn{i} vn{i} vrefn {Rh:.2f}")
            else:
                lines.append(f"Rhp{i} vp{i} vrefn {Rh:.2f}")
                lines.append(f"Rhn{i} vn{i} vrefp {Rh:.2f}")

    lines.append("")
    lines.append("* --- 4-Neighbor Resistive Coupling Network ---")
    for i in range(8):
        for j in range(i + 1, 8):
            if abs(J_q[i, j]) > 1e-12:
                Rij = pert(R_min * (scale / abs(J_q[i, j])))
                lines.append(f"Rcp_{i}_{j} vp{i} vp{j} {Rij:.2f}")
                lines.append(f"Rcn_{i}_{j} vn{i} vn{j} {Rij:.2f}")

    save_nodes = " ".join(f"V(vp{i}) V(vn{i})" for i in range(8))
    lines += [
        "",
        ".model 2N3904 NPN(IS=1E-14 VAF=100 BF=300 IKF=0.4 XTB=1.5 BR=4 CJC=4E-12 CJE=8E-12 RB=20 RC=0.1 RE=0.1 TF=0.35E-9 TR=50E-9)",
        f".save V(vdd) I(Vdd) V(vrefp) V(vrefn) I(Vrefp) I(Vrefn) V(vpump) I(Bshil) {save_nodes}",
        ".tran 0 500u 0 100n uic",
        ".meas TRAN P_vdd AVG (-V(vdd)*I(Vdd)) FROM 50u TO 500u",
        ".meas TRAN P_ref AVG (-V(vrefp)*I(Vrefp)-V(vrefn)*I(Vrefn)) FROM 50u TO 500u",
        ".meas TRAN P_shil AVG (-V(vpump)*I(Bshil)) FROM 50u TO 500u",
        ".end",
        "",
    ]
    return "\n".join(lines)


def read_ltspice_raw(raw_path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    raw = raw_path.read_bytes()
    marker = "Binary:\n".encode("utf-16le")
    pos = raw.find(marker)
    enc = "utf-16le"
    if pos == -1:
        marker = b"Binary:\n"
        pos = raw.find(marker)
        enc = "latin1"
    hdr = raw[:pos].decode(enc)
    data = raw[pos + len(marker) :]

    npts = 0
    vars_list = []
    in_vars = False
    for line in hdr.splitlines():
        if line.startswith("No. Points:"):
            npts = int(line.split(":")[1].strip())
        elif line.startswith("Variables:"):
            in_vars = True
        elif in_vars and line.strip():
            parts = line.strip().split("\t")
            vars_list.append((int(parts[0]), parts[1], parts[2]))

    rec_dtype = np.dtype([("time", "<f8")] + [(v[1], "<f4") for v in vars_list[1:]])
    arr = np.frombuffer(data, dtype=rec_dtype, count=npts)
    t = np.asarray(arr["time"], dtype=np.float64)
    vdiff = {f"spin_{i}": np.asarray(arr[f"V(vp{i})"] - arr[f"V(vn{i})"], dtype=np.float64) for i in range(8)}
    return t, vdiff


def parse_ltspice_power(log_path: Path) -> Tuple[float, float, float, float]:
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    if "\x00" in txt:
        txt = log_path.read_text(encoding="utf-16-le", errors="ignore")
    def grab(name: str) -> float:
        m = re.search(rf"^\s*{name}:[^=]*=\s*([+-]?[0-9eE\.\+\-]+)", txt, re.IGNORECASE | re.MULTILINE)
        return float(m.group(1)) * 1000.0 if m else 0.0  # W -> mW

    p_vdd = grab("p_vdd")
    p_ref = grab("p_ref")
    p_shil = grab("p_shil")
    p_total = max(0.0, p_vdd) + max(0.0, p_ref) + max(0.0, p_shil)
    return p_vdd, p_ref, p_shil, p_total


def analyze_transient(
    t: np.ndarray, vdiff: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Uniformly resample and compute sliding 2-cycle (20 us) I/Q phase & settling time."""
    dt_u = 50e-9  # 50 ns -> 200 samples per 10 us cycle
    tu = np.linspace(0.0, t[-1], int(round(t[-1] / dt_u)) + 1)
    c0 = np.cos(2.0 * np.pi * 100e3 * tu)
    s0 = np.sin(2.0 * np.pi * 100e3 * tu)

    win = 400  # 20 us = 2 full 100 kHz cycles
    step = 20  # 1 us evaluation grid
    centers_idx = np.arange(win // 2, len(tu) - win // 2, step)
    t_ph = tu[centers_idx]
    phases = np.zeros((8, len(t_ph)), dtype=np.float64)

    kernel = np.ones(win, dtype=np.float64) / float(win)
    for i in range(8):
        vd = np.interp(tu, t, vdiff[f"spin_{i}"])
        I_ma = 2.0 * np.convolve(vd * c0, kernel, mode="same")[centers_idx]
        Q_ma = -2.0 * np.convolve(vd * s0, kernel, mode="same")[centers_idx]
        phases[i] = np.degrees(np.arctan2(Q_ma, I_ma))

    # Final locked phase in [420 us, 490 us]
    m_end = (t_ph >= 420e-6) & (t_ph <= 490e-6)
    # Circular mean over steady window
    phi_end = np.degrees(
        np.arctan2(
            np.mean(np.sin(np.radians(phases[:, m_end])), axis=1),
            np.mean(np.cos(np.radians(phases[:, m_end])), axis=1),
        )
    )
    spins = np.where(np.cos(np.radians(phi_end)) >= 0.0, 1, -1)

    # Settling time: earliest t >= 40 us after which all 8 phases remain within +-15 deg of phi_end
    valid_mask = t_ph >= 40e-6
    t_eval = t_ph[valid_mask]
    ph_eval = phases[:, valid_mask]
    diff_deg = ((ph_eval - phi_end[:, None] + 180.0) % 360.0) - 180.0
    in_band = np.all(np.abs(diff_deg) <= 15.0, axis=0)
    # Suffix all-true from index k to end
    t_settle_us = 500.0
    if np.all(in_band[-10:]):
        bad_idx = np.where(~in_band)[0]
        last_bad = int(bad_idx[-1]) if len(bad_idx) > 0 else -1
        if last_bad + 1 < len(t_eval):
            t_settle_us = float(t_eval[last_bad + 1] * 1e6)

    # Max phase error relative to ideal {0, 180}
    target_deg = np.where(spins > 0, 0.0, 180.0)
    err_0_180 = np.abs(((phi_end - target_deg + 180.0) % 360.0) - 180.0)
    max_lock_err_deg = float(np.max(err_0_180))
    return t_ph, phases, phi_end, spins, t_settle_us, max_lock_err_deg


def run_ltspice_file(cir_path: Path) -> Tuple[float, float]:
    t0 = time.perf_counter()
    res = subprocess.run(
        [str(LTSPICE_EXE), "-b", str(cir_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    wall_s = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"LTspice failed on {cir_path}: {res.stderr}")
    return wall_s, res.returncode


def cleanup_temp_ltspice(stem_path: Path, keep_cir: bool = False) -> None:
    for ext in (".raw", ".log", ".db", ".fft", ".op.raw"):
        p = stem_path.with_suffix(ext)
        if p.exists():
            p.unlink()
    if not keep_cir and stem_path.with_suffix(".cir").exists():
        stem_path.with_suffix(".cir").unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot-only", action="store_true", help="Re-run nominal 6-bit LTspice and replot fig8 using ltspice_8spin_summary.csv")
    args = parser.parse_args()

    if not LTSPICE_EXE.exists():
        raise FileNotFoundError(f"LTspice not found at {LTSPICE_EXE}")

    LTSPICE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    J = np.loadtxt(EXCHANGE_DIR / "patch_8spin_J.csv", delimiter=",")
    df_h = pd.read_csv(EXCHANGE_DIR / "patch_8spin_h.csv")
    h = df_h["h_mu_opt"].to_numpy()
    c_vec = df_h["c_i"].to_numpy()
    gt = json.loads((EXCHANGE_DIR / "patch_ground_truth.json").read_text())["patch_8spin"]
    s_opt = np.array(gt["s_opt"], dtype=int)
    E_opt = float(gt["ising_E_opt"])
    F_opt = float(gt["milp_F_opt"])
    w_perim = float(gt["w_perim"])
    v_target = int(gt["v_target"])

    scale = float(max(np.max(np.abs(J)), np.max(np.abs(h))))

    if args.replot_only:
        cir_path = LTSPICE_DIR / "oim_8spin_6bit.cir"
        run_ltspice_file(cir_path)
        t, vdiff = read_ltspice_raw(cir_path.with_suffix(".raw"))
        _, _, _, p_tot = parse_ltspice_power(cir_path.with_suffix(".log"))
        t_ph, phases, _, _, t_settle_us, _ = analyze_transient(t, vdiff)
        cleanup_temp_ltspice(cir_path, keep_cir=True)
        df_sum = pd.read_csv(RESULTS_DIR / "ltspice_8spin_summary.csv")
        nom6_plot_data = {
            "t": t,
            "vdiff": vdiff,
            "t_ph": t_ph,
            "phases": phases,
            "t_settle_us": t_settle_us,
            "p_tot": p_tot,
            "e_sol_uJ": p_tot * t_settle_us * 1e-3,
        }
        plot_fig8(nom6_plot_data, df_sum, s_opt, FIG_DIR / "fig8_ltspice_8spin_circuit.png")
        print("Regenerated fig8_ltspice_8spin_circuit.png cleanly.")
        return

    def eval_energies(spins: np.ndarray) -> Tuple[float, float, int, float]:
        e_ising = float(-0.5 * (spins @ J @ spins) - h @ spins)
        x = ((spins + 1) // 2).astype(int)
        xg = x.reshape(2, 4)
        perim = int(np.sum(xg[:-1, :] != xg[1:, :]) + np.sum(xg[:, :-1] != xg[:, 1:]))
        F_val = float(np.sum(c_vec * x) + w_perim * perim)
        gap_pct = ((F_val - F_opt) / abs(F_opt)) * 100.0
        return e_ising, e_ising - E_opt, int(np.sum(x)), gap_pct

    records: List[Dict[str, object]] = []
    nom6_plot_data = None

    # 1. Nominal runs (4-bit and 6-bit), retain clean .cir netlists
    print("=== Running Nominal 8-Spin LTspice Simulations (4-bit & 6-bit) ===")
    for bits in (4, 6):
        Jq = quantize_mid_tread(J, scale, bits)
        hq = quantize_mid_tread(h, scale, bits)
        cir_path = LTSPICE_DIR / f"oim_8spin_{bits}bit.cir"
        cir_path.write_text(build_8spin_netlist(Jq, hq, scale, bits, seed=42, sigma_tol=0.0, title_tag="nominal"))

        wall_s, _ = run_ltspice_file(cir_path)
        t, vdiff = read_ltspice_raw(cir_path.with_suffix(".raw"))
        p_vdd, p_ref, p_shil, p_tot = parse_ltspice_power(cir_path.with_suffix(".log"))
        t_ph, phases, phi_end, spins, t_settle_us, max_lock_err = analyze_transient(t, vdiff)

        e_is, e_err, vol, cfd_gap = eval_energies(spins)
        e_sol_uJ = p_tot * t_settle_us * 1e-3
        gs_match = int(np.array_equal(spins, s_opt))

        if bits == 6:
            nom6_plot_data = {
                "t": t,
                "vdiff": vdiff,
                "t_ph": t_ph,
                "phases": phases,
                "t_settle_us": t_settle_us,
                "spins": spins,
                "p_tot": p_tot,
                "e_sol_uJ": e_sol_uJ,
            }

        cleanup_temp_ltspice(cir_path, keep_cir=True)

        print(
            f"  Nominal {bits}-bit: GS_match={gs_match}, t_settle={t_settle_us:.1f} us, "
            f"P_tot={p_tot:.2f} mW, E_sol={e_sol_uJ:.2f} uJ, max_lock_err={max_lock_err:.1f} deg ({wall_s:.2f}s)"
        )
        records.append(
            {
                "bits": bits,
                "tol_pct": 0.0,
                "run_type": "nominal",
                "seed": 42,
                "gs_match": gs_match,
                "vol_fluid": vol,
                "vol_err": abs(vol - v_target),
                "ising_E": e_is,
                "ising_err": e_err,
                "cfd_gap_pct": cfd_gap,
                "t_settle_us": t_settle_us,
                "p_vdd_mW": p_vdd,
                "p_ref_mW": p_ref,
                "p_shil_mW": p_shil,
                "p_total_mW": p_tot,
                "E_sol_uJ": e_sol_uJ,
                "max_lock_err_deg": max_lock_err,
                "sim_wall_s": wall_s,
            }
        )

    # 2. Monte Carlo runs (30 seeds x {4-bit, 6-bit} x {1%, 5%})
    print("\n=== Running 30-Seed LTspice Component Tolerance Monte Carlo ===")
    for bits in (4, 6):
        Jq = quantize_mid_tread(J, scale, bits)
        hq = quantize_mid_tread(h, scale, bits)
        for tol in (0.01, 0.05):
            hits = 0
            t_settles = []
            e_sols = []
            for seed in range(30):
                cir_tmp = LTSPICE_DIR / f"_mc_tmp_{bits}b_t{int(tol*100)}_s{seed}.cir"
                cir_tmp.write_text(
                    build_8spin_netlist(Jq, hq, scale, bits, seed=seed, sigma_tol=tol, title_tag="mc")
                )
                wall_s, _ = run_ltspice_file(cir_tmp)
                t, vdiff = read_ltspice_raw(cir_tmp.with_suffix(".raw"))
                p_vdd, p_ref, p_shil, p_tot = parse_ltspice_power(cir_tmp.with_suffix(".log"))
                _, _, _, spins, t_settle_us, max_lock_err = analyze_transient(t, vdiff)
                cleanup_temp_ltspice(cir_tmp, keep_cir=False)

                e_is, e_err, vol, cfd_gap = eval_energies(spins)
                e_sol_uJ = p_tot * t_settle_us * 1e-3
                gs_match = int(np.array_equal(spins, s_opt))
                hits += gs_match
                t_settles.append(t_settle_us)
                e_sols.append(e_sol_uJ)

                records.append(
                    {
                        "bits": bits,
                        "tol_pct": tol * 100.0,
                        "run_type": "mc",
                        "seed": seed,
                        "gs_match": gs_match,
                        "vol_fluid": vol,
                        "vol_err": abs(vol - v_target),
                        "ising_E": e_is,
                        "ising_err": e_err,
                        "cfd_gap_pct": cfd_gap,
                        "t_settle_us": t_settle_us,
                        "p_vdd_mW": p_vdd,
                        "p_ref_mW": p_ref,
                        "p_shil_mW": p_shil,
                        "p_total_mW": p_tot,
                        "E_sol_uJ": e_sol_uJ,
                        "max_lock_err_deg": max_lock_err,
                        "sim_wall_s": wall_s,
                    }
                )
            print(
                f"  MC {bits}-bit tol={tol*100:.0f}% (n=30): P_gs={hits/30*100:.1f}%, "
                f"med t_settle={np.median(t_settles):.1f} us, med E_sol={np.median(e_sols):.2f} uJ"
            )

    df_all = pd.DataFrame(records)
    df_all.to_csv(EXCHANGE_DIR / "ltspice_8spin_metrics.csv", index=False)

    # Summary table
    sum_rows = []
    for (bits, tol_pct), grp in df_all.groupby(["bits", "tol_pct"]):
        sum_rows.append(
            {
                "bits": int(bits),
                "tol_pct": float(tol_pct),
                "n_runs": len(grp),
                "P_gs_pct": float(grp["gs_match"].mean() * 100.0),
                "vol_exact_pct": float((grp["vol_err"] == 0).mean() * 100.0),
                "median_t_settle_us": float(grp["t_settle_us"].median()),
                "iqr_t_settle_us": float(grp["t_settle_us"].quantile(0.75) - grp["t_settle_us"].quantile(0.25)),
                "median_p_total_mW": float(grp["p_total_mW"].median()),
                "median_E_sol_uJ": float(grp["E_sol_uJ"].median()),
                "iqr_E_sol_uJ": float(grp["E_sol_uJ"].quantile(0.75) - grp["E_sol_uJ"].quantile(0.25)),
                "median_ising_err": float(grp["ising_err"].median()),
                "median_lock_err_deg": float(grp["max_lock_err_deg"].median()),
            }
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(RESULTS_DIR / "ltspice_8spin_summary.csv", index=False)

    # 3. Generate Fig 8 (300 DPI)
    plot_fig8(nom6_plot_data, df_sum, s_opt, FIG_DIR / "fig8_ltspice_8spin_circuit.png")
    print("\n=== LTspice Complete ===")


def plot_fig8(nom: Dict, df_sum: pd.DataFrame, s_opt: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=300)

    # (a) Steady-state 100 kHz locked differential waveforms (440-470 us)
    ax = axes[0]
    t_us = nom["t"] * 1e6
    m_w = (t_us >= 440.0) & (t_us <= 470.0)
    col_pos = "#1e8449"
    col_neg = "#1b4f72"
    plotted_p = plotted_n = False
    for i in range(8):
        vd = nom["vdiff"][f"spin_{i}"][m_w]
        if s_opt[i] > 0:
            lbl = "Spin +1 (0 deg, x=1)" if not plotted_p else None
            plotted_p = True
            ax.plot(t_us[m_w], vd, color=col_pos, linewidth=1.1, alpha=0.85, label=lbl)
        else:
            lbl = "Spin -1 (180 deg, x=0)" if not plotted_n else None
            plotted_n = True
            ax.plot(t_us[m_w], vd, color=col_neg, linewidth=1.1, alpha=0.75, linestyle="--", label=lbl)
    ax.set_ylim(-4.5, 5.2)
    ax.set_xlabel("Time ($\\mu$s)")
    ax.set_ylabel("Tank Differential Voltage $V_{p,i} - V_{n,i}$ (V)")
    ax.set_title("(a) 100 kHz Steady-State Phase Lock (6-bit)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, edgecolor="#cccccc")

    # (b) Phase locking trajectory phi_i(t)
    ax = axes[1]
    tp_us = nom["t_ph"] * 1e6
    plotted_p = plotted_n = False
    for i in range(8):
        ph = nom["phases"][i]
        # Unwrap gently for clean plotting relative to 0 / 180
        if s_opt[i] > 0:
            lbl = r"Spins {3,6,7} $\to$ 0$^\circ$" if not plotted_p else None
            plotted_p = True
            ax.plot(tp_us, ph, color=col_pos, linewidth=1.3, label=lbl)
        else:
            # Wrap to [0, 360) for negative spins so they smoothly approach 180 deg without +-180 jump
            ph_wrap = np.mod(ph, 360.0)
            lbl = r"Spins {0,1,2,4,5} $\to$ 180$^\circ$" if not plotted_n else None
            plotted_n = True
            ax.plot(tp_us, ph_wrap, color=col_neg, linewidth=1.2, linestyle="--", label=lbl)
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax.axhline(180.0, color="#666666", linestyle=":", linewidth=0.8)
    ax.axvline(nom["t_settle_us"], color="#b03a2e", linestyle="-.", linewidth=1.2,
               label=f"$t_{{\\mathrm{{settle}}}} = {nom['t_settle_us']:.0f}\\;\\mu$s")
    ax.set_xlim(30, 500)
    ax.set_ylim(-45, 225)
    ax.set_xlabel("Time ($\\mu$s)")
    ax.set_ylabel("Oscillator Phase $\\phi_i(t)$ (deg)")
    ax.set_title(f"(b) SHIL Binarization ($E_{{\\mathrm{{sol}}}}={nom['e_sol_uJ']:.2f}\\;\\mu$J)")
    ax.legend(loc="lower right", fontsize=7.3, frameon=True, edgecolor="#cccccc")

    # (c) Tolerance robustness (P_gs and E_sol)
    ax = axes[2]
    tols = [0.0, 1.0, 5.0]
    x_pos = np.arange(len(tols))
    width = 0.34
    p4 = [float(df_sum[(df_sum["bits"] == 4) & (df_sum["tol_pct"] == tp)]["P_gs_pct"].iloc[0]) for tp in tols]
    p6 = [float(df_sum[(df_sum["bits"] == 6) & (df_sum["tol_pct"] == tp)]["P_gs_pct"].iloc[0]) for tp in tols]
    e4 = [float(df_sum[(df_sum["bits"] == 4) & (df_sum["tol_pct"] == tp)]["median_E_sol_uJ"].iloc[0]) for tp in tols]
    e6 = [float(df_sum[(df_sum["bits"] == 6) & (df_sum["tol_pct"] == tp)]["median_E_sol_uJ"].iloc[0]) for tp in tols]

    b1 = ax.bar(x_pos - width / 2, p4, width, color="#d35400", alpha=0.85, label="4-bit $P_{\\mathrm{gs}}$ (%)")
    b2 = ax.bar(x_pos + width / 2, p6, width, color="#1e8449", alpha=0.85, label="6-bit $P_{\\mathrm{gs}}$ (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0% (Nom.)", "1% MC (n=30)", "5% MC (n=30)"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Ground-State Success $P_{\\mathrm{gs}}$ (%)")
    ax.set_title("(c) LTspice R/L/C Tolerance & Energy")

    for rect, ev in zip(b1, e4):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2,
                f"{rect.get_height():.0f}%\n({ev:.1f} $\\mu$J)", ha="center", va="bottom", fontsize=7.0)
    for rect, ev in zip(b2, e6):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2,
                f"{rect.get_height():.0f}%\n({ev:.1f} $\\mu$J)", ha="center", va="bottom", fontsize=7.0)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, edgecolor="#cccccc")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
