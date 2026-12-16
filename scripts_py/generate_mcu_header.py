"""Generate flash-stored fixed-point Q4.11 header (patch_data.h) for 8-bit embedded RISC microcontroller (16 MHz, 32 KB Flash, 2 KB SRAM) SDM-QOIM profiler."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCHANGE_DIR = REPO_ROOT / "exchange"
OUT_HDR = REPO_ROOT / "firmware_embedded" / "oim_fixedpoint_profiler" / "patch_data.h"


def quantize_mid_tread(val: np.ndarray, scale: float, bits: int) -> np.ndarray:
    qmax = (1 << (bits - 1)) - 1
    q = np.clip(np.round((val / scale) * qmax), -qmax, qmax)
    return (q / qmax) * scale


def to_q4_11(x: np.ndarray) -> np.ndarray:
    # Q4.11 signed 16-bit: 1.0 -> 2048 (range [-16, +15.9995])
    return np.clip(np.round(x * 2048.0), -32768, 32767).astype(np.int16)


def to_q8_7(x: np.ndarray) -> np.ndarray:
    # Q8.7 signed 16-bit: 1.0 -> 128 (range [-256, +255.99])
    return np.clip(np.round(x * 128.0), -32768, 32767).astype(np.int16)


def bitmask_from_x(x_list) -> int:
    mask = 0
    for i, v in enumerate(x_list):
        if int(v) == 1:
            mask |= (1 << i)
    return mask


def main() -> None:
    OUT_HDR.parent.mkdir(parents=True, exist_ok=True)

    gt_main = json.loads((EXCHANGE_DIR / "patch_ground_truth.json").read_text())["patch_8spin"]
    gt_prox = json.loads((EXCHANGE_DIR / "patch_16spin_prox_ground_truth.json").read_text())

    j8 = np.loadtxt(EXCHANGE_DIR / "patch_8spin_J.csv", delimiter=",")
    df_h8 = pd.read_csv(EXCHANGE_DIR / "patch_8spin_h.csv")
    h8 = df_h8["h_mu_opt"].to_numpy()
    c8 = df_h8["c_i"].to_numpy()
    sc8 = float(max(np.max(np.abs(j8)), np.max(np.abs(h8))))

    j16 = np.loadtxt(EXCHANGE_DIR / "patch_16spin_prox_J.csv", delimiter=",")
    df_h16 = pd.read_csv(EXCHANGE_DIR / "patch_16spin_prox_h.csv")
    h16 = df_h16["h_mu_opt"].to_numpy()
    c16 = df_h16["c_eff_i"].to_numpy()
    sc16 = float(max(np.max(np.abs(j16)), np.max(np.abs(h16))))

    # 256-entry sin(2*pi*idx/256) in Q1.14 (1.0 -> 16384)
    idx = np.arange(256, dtype=np.float64)
    sin_lut = np.clip(np.round(np.sin(2.0 * np.pi * idx / 256.0) * 16384.0), -32768, 32767).astype(np.int16)

    def fmt_arr(arr: np.ndarray, per_line: int = 8) -> str:
        items = [str(int(v)) for v in arr.ravel()]
        lines = []
        for k in range(0, len(items), per_line):
            lines.append("  " + ", ".join(items[k : k + per_line]))
        return ",\n".join(lines)

    j8_q4 = to_q4_11(quantize_mid_tread(j8, sc8, 4))
    j8_q6 = to_q4_11(quantize_mid_tread(j8, sc8, 6))
    h8_q4 = to_q4_11(quantize_mid_tread(h8, sc8, 4))
    h8_q6 = to_q4_11(quantize_mid_tread(h8, sc8, 6))
    c8_q87 = to_q8_7(c8)

    j16_q4 = to_q4_11(quantize_mid_tread(j16, sc16, 4))
    j16_q6 = to_q4_11(quantize_mid_tread(j16, sc16, 6))
    h16_q4 = to_q4_11(quantize_mid_tread(h16, sc16, 4))
    h16_q6 = to_q4_11(quantize_mid_tread(h16, sc16, 6))
    c16_q87 = to_q8_7(c16)

    # Edge J value (scalar, since 4-neighbor uniform coupling)
    j8_edge_4b = int(j8_q4[0, 1])
    j8_edge_6b = int(j8_q6[0, 1])
    j16_edge_4b = int(j16_q4[0, 1])
    j16_edge_6b = int(j16_q6[0, 1])

    hdr = f"""#ifndef PATCH_DATA_H
#define PATCH_DATA_H

#include <stdint.h>

#ifndef EMBEDDED_PROGMEM
#define EMBEDDED_PROGMEM
#endif
#ifndef EMBEDDED_READ_I16
#define EMBEDDED_READ_I16(ptr) (*(const int16_t *)(ptr))
#endif

// Auto-generated from exchange/ real CFD patches and ground_truth JSONs.
// Fixed-point formats:
//   Weights (J_hat, h_hat): Q4.11 (scale = 2048)
//   Linear cost c_i       : Q8.7  (scale = 128)
//   Sin LUT (256 entries) : Q1.14 (scale = 16384)
//   Phase phi_i           : uint16_t [0..65535] -> [0..2*pi)

#define P8_NX 2
#define P8_NY 4
#define P8_N  8
#define P8_VTARGET {int(gt_main['v_target'])}
#define P8_XOPT_MASK 0x{bitmask_from_x(gt_main['x_opt_bruteforce']):02X}u
#define P8_J_Q4 {j8_edge_4b}
#define P8_J_Q6 {j8_edge_6b}
#define P8_W_PERIM_Q87 {int(round(float(gt_main['w_perim']) * 128.0))}

#define P16_NX 4
#define P16_NY 4
#define P16_N  16
#define P16_VTARGET {int(gt_prox['v_target'])}
#define P16_XOPT_MASK 0x{bitmask_from_x(gt_prox['x_opt_bruteforce']):04X}u
#define P16_J_Q4 {j16_edge_4b}
#define P16_J_Q6 {j16_edge_6b}
#define P16_W_PERIM_Q87 {int(round(float(gt_prox['w_perim']) * 128.0))}

const int16_t SIN_LUT_256[256] EMBEDDED_PROGMEM = {{
{fmt_arr(sin_lut, 12)}
}};

const int16_t P8_H_4BIT[8] EMBEDDED_PROGMEM = {{
{fmt_arr(h8_q4, 8)}
}};

const int16_t P8_H_6BIT[8] EMBEDDED_PROGMEM = {{
{fmt_arr(h8_q6, 8)}
}};

const int16_t P8_C_Q87[8] EMBEDDED_PROGMEM = {{
{fmt_arr(c8_q87, 8)}
}};

const int16_t P16_H_4BIT[16] EMBEDDED_PROGMEM = {{
{fmt_arr(h16_q4, 8)}
}};

const int16_t P16_H_6BIT[16] EMBEDDED_PROGMEM = {{
{fmt_arr(h16_q6, 8)}
}};

const int16_t P16_C_Q87[16] EMBEDDED_PROGMEM = {{
{fmt_arr(c16_q87, 8)}
}};

#endif
"""
    OUT_HDR.write_text(hdr)
    print(f"Wrote {OUT_HDR}: P8_XOPT=0x{bitmask_from_x(gt_main['x_opt_bruteforce']):02X}, "
          f"P16_XOPT=0x{bitmask_from_x(gt_prox['x_opt_bruteforce']):04X}")


if __name__ == "__main__":
    main()
