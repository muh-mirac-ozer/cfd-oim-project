# firmware_embedded

Fixed-point `Q4.11` / `Q8.7` SDM-QOIM runtime and energy profiler firmware for the **8-bit embedded RISC microcontroller (16 MHz, 32 KB Flash, 2 KB SRAM)** (`oim_fixedpoint_profiler/oim_fixedpoint_profiler.c` + `patch_data.h`).

## Header Generation & Telemetry Capture
1. Generate `patch_data.h` from CFD sub-blocks:
   ```bash
   python scripts_py/generate_mcu_header.py
   ```
2. Compile with your target 8-bit embedded C toolchain linking board UART/timer/flash hooks (`mcu_uart_*`, `mcu_micros`, `mcu_delay_ms`, `mcu_free_sram_bytes`).
3. Capture checksummed UART profiling traces (`exchange/embedded_mcu_profiler_results.csv`, `results/embedded_mcu_summary.csv`):
   ```bash
   python scripts_py/capture_mcu_serial.py --port COM3 --flash-bytes 5862 --flash-pct 18.17 --sram-bytes 262 --sram-pct 12.79
   ```
