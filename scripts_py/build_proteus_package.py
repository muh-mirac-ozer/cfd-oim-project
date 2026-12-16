"""Generate Proteus 8 cross-validation package (subcircuit, SPICE netlist, E24 BOM, pin table)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCHANGE_DIR = REPO_ROOT / "exchange"
PROTEUS_DIR = REPO_ROOT / "hardware_proteus" / "proteus"

E24_BASE = np.array([
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1
])

E96_BASE = np.array([
    1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30,
    1.33, 1.37, 1.40, 1.43, 1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74,
    1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10, 2.15, 2.21, 2.26, 2.32,
    2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
    3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12,
    4.22, 4.32, 4.42, 4.53, 4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49,
    5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65, 6.81, 6.98, 7.15, 7.32,
    7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76
])


def nearest_standard(val: float, base: np.ndarray) -> float:
    exp = np.floor(np.log10(val))
    cands = np.concatenate([base * (10.0 ** (exp - 1)), base * (10.0 ** exp), base * (10.0 ** (exp + 1))])
    return float(cands[int(np.argmin(np.abs(cands - val)))])


def quantize_mid_tread(val: np.ndarray, scale: float, bits: int) -> np.ndarray:
    qmax = (1 << (bits - 1)) - 1
    q = np.clip(np.round((val / scale) * qmax), -qmax, qmax)
    return (q / qmax) * scale


def main() -> None:
    PROTEUS_DIR.mkdir(parents=True, exist_ok=True)
    J = np.loadtxt(EXCHANGE_DIR / "patch_8spin_J.csv", delimiter=",")
    df_h = pd.read_csv(EXCHANGE_DIR / "patch_8spin_h.csv")
    h = df_h["h_mu_opt"].to_numpy()
    scale = float(max(np.max(np.abs(J)), np.max(np.abs(h))))
    R_min = 4700.0

    # 1. Standard SPICE subcircuit for 1-spin unit cell (Proteus ProSPICE compatible)
    sub_txt = """* 1-Spin 2N3904 Differential LC Oscillator Unit Cell (f0 = 100 kHz)
* Standard SPICE3/ProSPICE syntax for Proteus 8 ISIS MODEL / SUBCKT attachment
.SUBCKT OIM_CELL_2N3904 vp vn vdd vbias vpump
L1a vdd vp_int 0.5m
Rser1 vp_int vp 2.5
L1b vdd vn_int 0.5m
Rser2 vn_int vn 2.5
* C_tank = 2.518 nF (E24 physical realization: 2.2 nF // 330 pF = 2.53 nF)
Ctank vp vn 2.518n
Rtank vp vn 4.7k
Q1 vp b1 vt 0 2N3904_OIM
Q2 vn b2 vt 0 2N3904_OIM
Cb1 vn b1 10n
Cb2 vp b2 10n
Rb1 vbias b1 22k
Rb2 vbias b2 22k
Rtail vt 0 2.7k
Cshil vpump vt 2.2n
.MODEL 2N3904_OIM NPN(IS=1E-14 VAF=100 BF=300 IKF=0.4 XTB=1.5 BR=4 CJC=4E-12 CJE=8E-12 RB=20 RC=0.1 RE=0.1 TF=0.35E-9 TR=50E-9)
.ENDS OIM_CELL_2N3904
"""
    (PROTEUS_DIR / "oim_unit_cell.sub").write_text(sub_txt)

    # 2. BOM (E24 & E96 standard parts) for 6-bit (and 4-bit comparison)
    Jq6 = quantize_mid_tread(J, scale, 6)
    hq6 = quantize_mid_tread(h, scale, 6)
    Jq4 = quantize_mid_tread(J, scale, 4)
    hq4 = quantize_mid_tread(h, scale, 4)

    bom_rows = [
        {"ref_des": "U_OSC[0..7] (Q1,Q2)", "category": "NPN BJT", "qty": 16, "ideal_value": "2N3904", "e24_std": "2N3904", "e96_std": "2N3904", "err_e24_pct": 0.0, "notes": "Cross-coupled differential pair per spin"},
        {"ref_des": "L[0..7]a,b", "category": "Inductor", "qty": 16, "ideal_value": "0.5 mH (ESR 2.5 Ohm)", "e24_std": "470 uH or 500 uH", "e96_std": "500 uH", "err_e24_pct": 0.0, "notes": "2x per spin (L_diff = 1.0 mH)"},
        {"ref_des": "C[0..7]", "category": "Tank Capacitor", "qty": 8, "ideal_value": "2.518 nF", "e24_std": "2.2 nF // 330 pF", "e96_std": "2.2 nF // 330 pF", "err_e24_pct": 0.48, "notes": "100 kHz resonance with L_diff=1.0 mH"},
        {"ref_des": "Cb[0..7]a,b", "category": "AC Coupling Cap", "qty": 16, "ideal_value": "10 nF", "e24_std": "10 nF", "e96_std": "10 nF", "err_e24_pct": 0.0, "notes": "Cross-coupled base AC coupling"},
        {"ref_des": "Cshil[0..7]", "category": "SHIL Pump Cap", "qty": 8, "ideal_value": "2.2 nF", "e24_std": "2.2 nF", "e96_std": "2.2 nF", "err_e24_pct": 0.0, "notes": "200 kHz SHIL tail injection"},
        {"ref_des": "Rtank[0..7]", "category": "Tank Damping", "qty": 8, "ideal_value": "4.7 kOhm", "e24_std": "4.7 kOhm", "e96_std": "4.75 kOhm", "err_e24_pct": 0.0, "notes": "Loaded tank Q ~ 7.5"},
        {"ref_des": "Rb[0..7]a,b", "category": "Base Bias R", "qty": 16, "ideal_value": "22 kOhm", "e24_std": "22 kOhm", "e96_std": "22.1 kOhm", "err_e24_pct": 0.0, "notes": "Bias ~1.9V from divider"},
        {"ref_des": "Rtail[0..7]", "category": "Tail Current R", "qty": 8, "ideal_value": "2.7 kOhm", "e24_std": "2.7 kOhm", "e96_std": "2.74 kOhm", "err_e24_pct": 0.0, "notes": "Sets ~0.44 mA tail current"},
        {"ref_des": "Rdiv1, Rdiv2, Cdiv", "category": "Bias Divider", "qty": 3, "ideal_value": "16k, 10k, 100nF", "e24_std": "16k, 10k, 100nF", "e96_std": "16.2k, 10k, 100nF", "err_e24_pct": 0.0, "notes": "Shared 1.92V base bias from 5V Vdd"},
    ]

    pin_rows = []
    # Local field resistors
    for i in range(8):
        Rh6 = R_min * (scale / abs(hq6[i]))
        e24 = nearest_standard(Rh6, E24_BASE)
        e96 = nearest_standard(Rh6, E96_BASE)
        pol = "vrefp/vrefn (+)" if hq6[i] > 0 else "vrefn/vrefp (-)"
        bom_rows.append({
            "ref_des": f"Rhp{i}, Rhn{i}",
            "category": "Local Field h_i (6-bit)",
            "qty": 2,
            "ideal_value": f"{Rh6:.2f} Ohm",
            "e24_std": f"{e24:.0f} Ohm",
            "e96_std": f"{e96:.1f} Ohm",
            "err_e24_pct": round(abs(e24 - Rh6) / Rh6 * 100.0, 2),
            "notes": f"h_6bit={hq6[i]:+.5f} (h_4bit={hq4[i]:+.5f}), conn={pol}",
        })
        pin_rows.append({
            "component": f"Rhp{i} / Rhn{i}",
            "net_a": f"vp{i} / vn{i}",
            "net_b": "vrefp / vrefn" if hq6[i] > 0 else "vrefn / vrefp",
            "value_6bit": f"{Rh6:.2f} Ohm (E24: {e24:.0f})",
            "role": f"Local field h_{i} ({'fluid +1' if hq6[i] > 0 else 'solid -1'} bias)",
        })

    # Coupling resistors
    for i in range(8):
        for j in range(i + 1, 8):
            if abs(Jq6[i, j]) > 1e-12:
                Rij = R_min * (scale / abs(Jq6[i, j]))
                e24 = nearest_standard(Rij, E24_BASE)
                e96 = nearest_standard(Rij, E96_BASE)
                bom_rows.append({
                    "ref_des": f"Rcp_{i}_{j}, Rcn_{i}_{j}",
                    "category": "4-Neighbor J_ij (6-bit)",
                    "qty": 2,
                    "ideal_value": f"{Rij:.2f} Ohm",
                    "e24_std": f"{e24:.0f} Ohm",
                    "e96_std": f"{e96:.1f} Ohm",
                    "err_e24_pct": round(abs(e24 - Rij) / Rij * 100.0, 2),
                    "notes": f"J_6bit={Jq6[i,j]:.5f} (J_4bit={Jq4[i,j]:.5f}), ferromagnetic",
                })
                pin_rows.append({
                    "component": f"Rcp_{i}_{j} / Rcn_{i}_{j}",
                    "net_a": f"vp{i} / vn{i}",
                    "net_b": f"vp{j} / vn{j}",
                    "value_6bit": f"{Rij:.2f} Ohm (E24: {e24:.0f})",
                    "role": f"Perimeter coupling edge ({i},{j})",
                })

    pd.DataFrame(bom_rows).to_csv(PROTEUS_DIR / "bom_e24_8spin.csv", index=False)
    pd.DataFrame(pin_rows).to_csv(PROTEUS_DIR / "pin_net_table_8spin.csv", index=False)

    # 3. Standard SPICE3 netlist for Proteus import (6-bit E24-friendly values)
    cir_lines = [
        "* 8-Spin 2N3904 LC OIM (Standard SPICE3 / Proteus ProSPICE Netlist, 6-bit)",
        ".INCLUDE oim_unit_cell.sub",
        "",
        "Vdd vdd 0 DC 5.0",
        "Rdiv1 vdd vbias 16k",
        "Rdiv2 vbias 0 10k",
        "Cdiv vbias 0 100n",
        "",
        "* 100 kHz Differential Local-Field Reference (0 deg & 180 deg, 1.75V peak around 5V)",
        "Vrefp vrefp 0 SIN(5.0 1.75 100k 0 0 90)",
        "Vrefn vrefn 0 SIN(5.0 1.75 100k 0 0 270)",
        "",
        "* 200 kHz SHIL Subharmonic Pump (0.55V peak, -43 deg offset -> 0/180 deg locking)",
        "Vshil vpump 0 SIN(0 0.55 200k 80u 0 -43)",
        "",
    ]
    for i in range(8):
        cir_lines.append(f"X{i} vp{i} vn{i} vdd vbias vpump OIM_CELL_2N3904")
    cir_lines.append("")
    for i in range(8):
        Rh6 = nearest_standard(R_min * (scale / abs(hq6[i])), E96_BASE)
        if hq6[i] > 0:
            cir_lines.append(f"Rhp{i} vp{i} vrefp {Rh6:.1f}")
            cir_lines.append(f"Rhn{i} vn{i} vrefn {Rh6:.1f}")
        else:
            cir_lines.append(f"Rhp{i} vp{i} vrefn {Rh6:.1f}")
            cir_lines.append(f"Rhn{i} vn{i} vrefp {Rh6:.1f}")
    cir_lines.append("")
    for i in range(8):
        for j in range(i + 1, 8):
            if abs(Jq6[i, j]) > 1e-12:
                Rij = nearest_standard(R_min * (scale / abs(Jq6[i, j])), E96_BASE)
                cir_lines.append(f"Rcp_{i}_{j} vp{i} vp{j} {Rij:.1f}")
                cir_lines.append(f"Rcn_{i}_{j} vn{i} vn{j} {Rij:.1f}")
    cir_lines += [
        "",
        ".TRAN 100n 500u 0 100n UIC",
        ".END",
        "",
    ]
    (PROTEUS_DIR / "oim_8spin_proteus.cir").write_text("\n".join(cir_lines))
    print(f"Generated Proteus 8 package in {PROTEUS_DIR}")


if __name__ == "__main__":
    main()
