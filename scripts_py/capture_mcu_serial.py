"""Capture 8-bit embedded RISC microcontroller (16 MHz, 32 KB Flash, 2 KB SRAM) hardware profiling CSV via checksummed command-response UART."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import serial

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCHANGE_DIR = REPO_ROOT / "exchange"
RESULTS_DIR = REPO_ROOT / "results"

# 8-bit embedded RISC microcontroller typical active power at 5.0 V, 16 MHz (~15 mA -> 75.0 mW)
MCU_ACTIVE_POWER_MW = 75.0


def verify_checksum(line: str) -> Optional[str]:
    if "*" not in line:
        return None
    payload, cks_hex = line.rsplit("*", 1)
    if len(cks_hex) != 2:
        return None
    try:
        expected = int(cks_hex, 16)
    except ValueError:
        return None
    calc = 0
    for ch in payload.encode("ascii", errors="ignore"):
        calc ^= ch
    if calc != expected:
        return None
    return payload


def wait_ready(ser: serial.Serial, timeout_s: float = 6.0) -> Optional[str]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        raw = ser.readline()
        if not raw:
            continue
        ln = raw.decode("ascii", errors="replace").strip()
        payload = verify_checksum(ln)
        if payload and payload.startswith("READY,"):
            return payload
    return None


def reopen_port(ser: Optional[serial.Serial], port: str, baud: int) -> serial.Serial:
    if ser is not None:
        try:
            ser.close()
        except Exception:
            pass
    time.sleep(0.25)
    new_ser = serial.Serial(port, baud, timeout=1.0)
    ready = wait_ready(new_ser, timeout_s=6.0)
    if ready is None:
        # Toggle DTR explicitly once more
        new_ser.dtr = False
        time.sleep(0.1)
        new_ser.dtr = True
        ready = wait_ready(new_ser, timeout_s=6.0)
    if ready is None:
        raise RuntimeError(f"Did not receive READY after reopening {port}")
    return new_ser


def query_cmd(
    ser: serial.Serial,
    port: str,
    baud: int,
    cmd: str,
    expected_prefix: str,
    cmd_timeout: float = 3.0,
    max_retries: int = 8,
) -> Tuple[serial.Serial, str, int]:
    retries = 0
    for attempt in range(max_retries):
        try:
            ser.reset_input_buffer()
            ser.write((cmd + "\n").encode("ascii"))
            ser.flush()
            t0 = time.time()
            while time.time() - t0 < cmd_timeout:
                raw = ser.readline()
                if not raw:
                    continue
                ln = raw.decode("ascii", errors="replace").strip()
                payload = verify_checksum(ln)
                if payload is None:
                    continue
                if payload.startswith("READY,"):
                    # Hardware reset occurred mid-command; retry cleanly
                    retries += 1
                    time.sleep(0.05)
                    break
                if payload.startswith(expected_prefix):
                    parts = payload.split(",")
                    if len(parts) == 9:
                        return ser, payload, retries
            else:
                # Timed out waiting for response -> USB-UART bridge/target likely reset -> reopen
                retries += 1
                ser = reopen_port(ser, port, baud)
        except serial.SerialException:
            retries += 1
            ser = reopen_port(ser, port, baud)
    raise RuntimeError(f"Command '{cmd}' failed after {max_retries} attempts")


def run_capture(port: str, baud: int = 9600) -> Tuple[List[str], int]:
    rows: List[str] = []
    total_retries = 0
    ser = reopen_port(None, port, baud)
    print(f"8-bit embedded RISC MCU handshake OK on {port} @ {baud} baud")

    try:
        cmds: List[Tuple[str, str, float]] = [
            ("M", "META,free_sram_bytes,", 3.0),
            ("S0", "STEP_BENCH,patch_8spin,", 4.0),
            ("S1", "STEP_BENCH,patch_16spin_prox,", 4.0),
        ]
        for seed in range(30):
            cmds.append((f"O,0,4,{seed}", f"OIM_RUN,patch_8spin,4bit,{seed},", 3.0))
            cmds.append((f"O,0,6,{seed}", f"OIM_RUN,patch_8spin,6bit,{seed},", 3.0))
            cmds.append((f"O,1,4,{seed}", f"OIM_RUN,patch_16spin_prox,4bit,{seed},", 3.0))
            cmds.append((f"O,1,6,{seed}", f"OIM_RUN,patch_16spin_prox,6bit,{seed},", 3.0))
        cmds.append(("B", "DIGITAL_REF,patch_8spin,bruteforce_256,0,", 3.0))
        for seed in range(30):
            cmds.append((f"G,{seed}", f"DIGITAL_REF,patch_16spin_prox,greedy_swap,{seed},", 3.0))
        cmds.append(("F", "DIGITAL_REF,patch_16spin_prox,bruteforce_65536,0,", 8.0))

        for idx, (cmd, prefix, tout) in enumerate(cmds):
            ser, payload, r_cnt = query_cmd(ser, port, baud, cmd, prefix, cmd_timeout=tout)
            total_retries += r_cnt
            rows.append(payload)
            if (idx + 1) % 15 == 0 or idx == len(cmds) - 1:
                print(f"  Progress: {idx + 1}/{len(cmds)} commands verified (recoveries={total_retries})")
    finally:
        try:
            ser.close()
        except Exception:
            pass

    return rows, total_retries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--flash-bytes", type=int, default=0)
    parser.add_argument("--flash-pct", type=float, default=0.0)
    parser.add_argument("--sram-bytes", type=int, default=0)
    parser.add_argument("--sram-pct", type=float, default=0.0)
    args = parser.parse_args()

    raw_lines, total_retries = run_capture(args.port, args.baud)
    print(f"Captured {len(raw_lines)} verified hardware lines (total_recoveries={total_retries})")

    rows = []
    free_sram = None
    for ln in raw_lines:
        parts = ln.split(",")
        kind, patch, variant, seed, dt_us, x_mask, vol, gs_match, ham = parts
        if kind == "META" and patch == "free_sram_bytes":
            free_sram = int(dt_us)
            continue
        dt_val = float(dt_us)
        e_mcu_uJ = MCU_ACTIVE_POWER_MW * dt_val * 1e-3  # mW * us * 1e-3 = uJ
        rows.append(
            {
                "kind": kind,
                "patch": patch,
                "variant": variant,
                "seed": int(seed),
                "time_us": int(dt_us),
                "time_ms": dt_val / 1000.0,
                "x_mask": x_mask,
                "vol": int(vol),
                "gs_match": int(gs_match),
                "hamming_err": int(ham),
                "mcu_power_mW": MCU_ACTIVE_POWER_MW,
                "e_mcu_uJ": e_mcu_uJ,
                "flash_bytes": args.flash_bytes,
                "flash_pct": args.flash_pct,
                "sram_bytes": args.sram_bytes,
                "sram_pct": args.sram_pct,
                "free_sram_bytes": free_sram if free_sram is not None else -1,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(EXCHANGE_DIR / "embedded_mcu_profiler_results.csv", index=False)

    lt_sum_path = RESULTS_DIR / "ltspice_8spin_summary.csv"
    lt_e_uJ = np.nan
    if lt_sum_path.exists():
        df_lt = pd.read_csv(lt_sum_path)
        sub = df_lt[(df_lt["bits"] == 6) & (df_lt["tol_pct"] == 0.0)]
        if len(sub) > 0:
            lt_e_uJ = float(sub["median_E_sol_uJ"].iloc[0])

    sum_rows = []
    for (kind, patch, variant), grp in df.groupby(["kind", "patch", "variant"], sort=False):
        med_us = float(grp["time_us"].median())
        iqr_us = float(grp["time_us"].quantile(0.75) - grp["time_us"].quantile(0.25))
        med_e = float(grp["e_mcu_uJ"].median())
        ratio_vs_analog = (
            (med_e / lt_e_uJ) if (not np.isnan(lt_e_uJ) and lt_e_uJ > 0 and patch == "patch_8spin") else np.nan
        )
        sum_rows.append(
            {
                "kind": kind,
                "patch": patch,
                "variant": variant,
                "n_runs": len(grp),
                "median_time_us": med_us,
                "iqr_time_us": iqr_us,
                "median_time_ms": med_us / 1000.0,
                "gs_accuracy_pct": float(grp["gs_match"].mean() * 100.0),
                "median_hamming_err": float(grp["hamming_err"].median()),
                "median_e_mcu_uJ": med_e,
                "ltspice_8spin_e_uJ": lt_e_uJ if patch == "patch_8spin" else np.nan,
                "mcu_vs_analog_energy_ratio": ratio_vs_analog,
                "flash_bytes": args.flash_bytes,
                "flash_pct": args.flash_pct,
                "sram_bytes": args.sram_bytes,
                "sram_pct": args.sram_pct,
                "free_sram_bytes": free_sram if free_sram is not None else -1,
                "uart_recoveries": total_retries,
            }
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(RESULTS_DIR / "embedded_mcu_summary.csv", index=False)
    print("\n=== 8-bit Embedded RISC MCU Hardware Summary ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
