#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include "patch_data.h"

/* Portable board-support layer for 8-bit embedded RISC microcontroller (16 MHz, 32 KB Flash, 2 KB SRAM).
 * Link against target UART0 (9600 bps 8N1), microsecond hardware timer, and SRAM heap pointer symbols. */
extern int mcu_free_sram_bytes(void);
extern void mcu_uart_init_9600(void);
extern void mcu_uart_putc(char c);
extern char mcu_uart_getc(void);
extern uint32_t mcu_micros(void);
extern void mcu_delay_ms(uint16_t ms);
extern void mcu_watchdog_disable(uint8_t *reset_flags_out);

static void uart_init_9600(void) {
  mcu_uart_init_9600();
}

static void uart_putc(char c) {
  mcu_uart_putc(c);
}

static char uart_getc(void) {
  return mcu_uart_getc();
}

static uint8_t tx_xor = 0u;

static void tx_begin(void) {
  tx_xor = 0u;
}

static void tx_putc(char c) {
  tx_xor ^= (uint8_t)c;
  uart_putc(c);
}

static void tx_puts(const char *s) {
  while (*s) {
    tx_putc(*s++);
  }
}

static void tx_putu32(uint32_t v) {
  char buf[12];
  uint8_t idx = 0;
  if (v == 0u) {
    tx_putc('0');
    return;
  }
  while (v > 0u) {
    buf[idx++] = (char)('0' + (v % 10u));
    v /= 10u;
  }
  while (idx > 0u) {
    tx_putc(buf[--idx]);
  }
}

static void tx_puthex16(uint16_t v) {
  const char hex[] = "0123456789ABCDEF";
  tx_puts("0x");
  bool started = false;
  for (int8_t sh = 12; sh >= 0; sh -= 4) {
    uint8_t nib = (uint8_t)((v >> sh) & 0x0Fu);
    if (nib != 0u || started || sh == 0) {
      tx_putc(hex[nib]);
      started = true;
    }
  }
}

static void tx_end_line(void) {
  const char hex[] = "0123456789ABCDEF";
  uint8_t cks = tx_xor;
  uart_putc('*');
  uart_putc(hex[(cks >> 4) & 0x0Fu]);
  uart_putc(hex[cks & 0x0Fu]);
  uart_putc('\r');
  uart_putc('\n');
}

// Deterministic xorshift32 PRNG
static uint32_t rng_state = 1u;

static inline uint32_t xorshift32(void) {
  uint32_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rng_state = x;
  return x;
}

// Interpolated Q1.14 sine from 256-entry PROGMEM LUT; ang in [0..65535] -> [0..2*pi)
static inline int16_t sin_u16(uint16_t ang) {
  uint8_t idx = (uint8_t)(ang >> 8);
  uint8_t frac = (uint8_t)(ang & 0xFFu);
  int16_t s0 = EMBEDDED_READ_I16(&SIN_LUT_256[idx]);
  int16_t s1 = EMBEDDED_READ_I16(&SIN_LUT_256[(uint8_t)(idx + 1u)]);
  int32_t diff = (int32_t)(s1 - s0) * (int32_t)frac;
  return (int16_t)(s0 + (diff >> 8));
}

static inline uint8_t popcount16(uint16_t x) {
  uint8_t c = 0;
  while (x) {
    x &= (uint16_t)(x - 1u);
    c++;
  }
  return c;
}

static void oim_step_grid(
    uint8_t nx, uint8_t ny,
    uint16_t *phi,
    const int16_t *h_flash,
    int16_t J_q11,
    int16_t ks_q11,
    int16_t noise_amp_u16
) {
  uint8_t n = (uint8_t)(nx * ny);
  uint16_t phi_next[16];

  for (uint8_t ix = 0; ix < nx; ++ix) {
    for (uint8_t iy = 0; iy < ny; ++iy) {
      uint8_t i = (uint8_t)(ix * ny + iy);
      uint16_t pi = phi[i];

      int32_t coup_sin = 0;
      if (ix > 0)      coup_sin += (int32_t)sin_u16((uint16_t)(pi - phi[(uint8_t)((ix - 1) * ny + iy)]));
      if (ix + 1 < nx) coup_sin += (int32_t)sin_u16((uint16_t)(pi - phi[(uint8_t)((ix + 1) * ny + iy)]));
      if (iy > 0)      coup_sin += (int32_t)sin_u16((uint16_t)(pi - phi[(uint8_t)(ix * ny + (iy - 1))]));
      if (iy + 1 < ny) coup_sin += (int32_t)sin_u16((uint16_t)(pi - phi[(uint8_t)(ix * ny + (iy + 1))]));

      int16_t hi = EMBEDDED_READ_I16(&h_flash[i]);
      int32_t acc = -(int32_t)J_q11 * coup_sin;
      acc -= (int32_t)hi * (int32_t)sin_u16(pi);
      acc -= (int32_t)ks_q11 * (int32_t)sin_u16((uint16_t)(pi << 1));

      int32_t rhs_q11 = acc >> 14;
      int32_t dphi = (rhs_q11 * 522L) >> 11;

      if (noise_amp_u16 > 0) {
        uint32_t r = xorshift32();
        int16_t n1 = (int16_t)((int8_t)(r & 0xFFu));
        int16_t n2 = (int16_t)((int8_t)((r >> 8) & 0xFFu));
        int32_t nval = ((int32_t)(n1 + n2) * (int32_t)noise_amp_u16) >> 8;
        dphi += nval;
      }

      phi_next[i] = (uint16_t)((int32_t)pi + dphi);
    }
  }

  for (uint8_t i = 0; i < n; ++i) {
    phi[i] = phi_next[i];
  }
}

static uint16_t run_oim_fixed_point(
    uint8_t nx, uint8_t ny,
    const int16_t *h_flash,
    int16_t J_q11,
    uint32_t seed
) {
  const uint8_t n = (uint8_t)(nx * ny);
  const uint16_t steps = 200u;
  const uint16_t anneal_steps = 150u;
  uint16_t phi[16];

  rng_state = seed * 2654435761UL + 0x9E3779B9UL;
  if (rng_state == 0u) rng_state = 1u;

  for (uint8_t i = 0; i < n; ++i) {
    int16_t jit = (int16_t)(xorshift32() & 0x0FFFu) - 2048;
    phi[i] = (uint16_t)(16384 + jit);
  }

  for (uint16_t s = 0; s < steps; ++s) {
    uint32_t frac = ((uint32_t)s * 256UL) / (steps - 1u);
    uint32_t frac2 = (frac * frac) >> 8;
    int16_t ks_q11 = (int16_t)(102L + (((2048L - 102L) * (int32_t)frac2) >> 8));

    int16_t noise_amp = 0;
    if (s < anneal_steps) {
      noise_amp = (int16_t)(((int32_t)233 * (int32_t)(anneal_steps - s)) / (int32_t)anneal_steps);
    }

    oim_step_grid(nx, ny, phi, h_flash, J_q11, ks_q11, noise_amp);
  }

  uint16_t mask = 0;
  for (uint8_t i = 0; i < n; ++i) {
    if (phi[i] <= 16384u || phi[i] >= 49152u) {
      mask |= (uint16_t)(1u << i);
    }
  }
  return mask;
}

static int32_t eval_cfd_F_q87(
    uint8_t nx, uint8_t ny,
    const int16_t *c_flash,
    int16_t w_perim_q87,
    uint16_t mask
) {
  int32_t total = 0;
  for (uint8_t ix = 0; ix < nx; ++ix) {
    for (uint8_t iy = 0; iy < ny; ++iy) {
      uint8_t i = (uint8_t)(ix * ny + iy);
      uint8_t xi = (uint8_t)((mask >> i) & 1u);
      if (xi) {
        total += EMBEDDED_READ_I16(&c_flash[i]);
      }
      if (ix + 1 < nx) {
        uint8_t xj = (uint8_t)((mask >> (uint8_t)((ix + 1) * ny + iy)) & 1u);
        if (xi != xj) total += w_perim_q87;
      }
      if (iy + 1 < ny) {
        uint8_t xj = (uint8_t)((mask >> (uint8_t)(ix * ny + (iy + 1))) & 1u);
        if (xi != xj) total += w_perim_q87;
      }
    }
  }
  return total;
}

static uint16_t run_greedy_swap_16(uint32_t seed) {
  rng_state = seed * 1103515245UL + 12345UL;
  if (rng_state == 0u) rng_state = 1u;

  uint8_t perm[16];
  for (uint8_t i = 0; i < 16; ++i) perm[i] = i;
  for (uint8_t i = 15; i > 0; --i) {
    uint8_t j = (uint8_t)(xorshift32() % (uint32_t)(i + 1));
    uint8_t tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  uint16_t mask = 0;
  for (uint8_t i = 0; i < P16_VTARGET; ++i) {
    mask |= (uint16_t)(1u << perm[i]);
  }

  int32_t best_F = eval_cfd_F_q87(P16_NX, P16_NY, P16_C_Q87, P16_W_PERIM_Q87, mask);
  for (uint8_t iter = 0; iter < 32; ++iter) {
    uint16_t best_cand = mask;
    int32_t cand_best_F = best_F;
    for (uint8_t a = 0; a < 16; ++a) {
      if (!((mask >> a) & 1u)) continue;
      for (uint8_t b = 0; b < 16; ++b) {
        if ((mask >> b) & 1u) continue;
        uint16_t cand = (uint16_t)((mask & ~(uint16_t)(1u << a)) | (uint16_t)(1u << b));
        int32_t f = eval_cfd_F_q87(P16_NX, P16_NY, P16_C_Q87, P16_W_PERIM_Q87, cand);
        if (f < cand_best_F) {
          cand_best_F = f;
          best_cand = cand;
        }
      }
    }
    if (best_cand == mask) break;
    mask = best_cand;
    best_F = cand_best_F;
  }
  return mask;
}

static void send_row(
    const char *kind,
    const char *patch,
    const char *variant,
    uint16_t seed,
    uint32_t dt_us,
    uint16_t mask,
    uint16_t opt_mask,
    uint8_t n_spins
) {
  uint8_t vol = popcount16(mask);
  uint8_t gs = (mask == opt_mask) ? 1u : 0u;
  uint8_t ham = popcount16((uint16_t)(mask ^ opt_mask));
  if (n_spins == 8) {
    ham = popcount16((uint16_t)((mask ^ opt_mask) & 0x00FFu));
  }
  tx_begin();
  tx_puts(kind);
  tx_putc(',');
  tx_puts(patch);
  tx_putc(',');
  tx_puts(variant);
  tx_putc(',');
  tx_putu32(seed);
  tx_putc(',');
  tx_putu32(dt_us);
  tx_putc(',');
  tx_puthex16(mask);
  tx_putc(',');
  tx_putu32(vol);
  tx_putc(',');
  tx_putu32(gs);
  tx_putc(',');
  tx_putu32(ham);
  tx_end_line();
}

static uint8_t read_cmd(char *buf, uint8_t max_len) {
  uint8_t idx = 0;
  while (1) {
    char c = uart_getc();
    if (c == '\r') continue;
    if (c == '\n') {
      buf[idx] = '\0';
      return idx;
    }
    if (idx + 1u < max_len) {
      buf[idx++] = c;
    }
  }
}

static uint16_t parse_u16_token(const char *s, const char **next_out) {
  uint16_t v = 0;
  while (*s >= '0' && *s <= '9') {
    v = (uint16_t)(v * 10u + (uint16_t)(*s - '0'));
    s++;
  }
  if (*s == ',') s++;
  if (next_out) *next_out = s;
  return v;
}

static void profiler_init(void) {
  uint8_t rflags = 0u;
  mcu_watchdog_disable(&rflags);
  uart_init_9600();
  mcu_delay_ms(150u);

  tx_begin();
  tx_puts("READY,");
  tx_putu32((uint32_t)rflags);
  tx_end_line();
}

static void profiler_poll(void) {
  char cmd[32];
  uint8_t len = read_cmd(cmd, sizeof(cmd));
  if (len == 0u) return;

  if (cmd[0] == 'M') {
    tx_begin();
    tx_puts("META,free_sram_bytes,0,0,");
    tx_putu32((uint32_t)mcu_free_sram_bytes());
    tx_puts(",0x0,0,0,0");
    tx_end_line();
  } else if (cmd[0] == 'S' && cmd[1] == '0') {
    uint16_t phi_b[16];
    for (uint8_t i = 0; i < 16; ++i) phi_b[i] = 16384u + (uint16_t)(i * 173u);
    uint32_t t0 = mcu_micros();
    for (uint16_t k = 0; k < 1000u; ++k) {
      oim_step_grid(P8_NX, P8_NY, phi_b, P8_H_6BIT, P8_J_Q6, 1024, 0);
    }
    uint32_t dt = mcu_micros() - t0;
    volatile uint16_t sink = phi_b[0];
    (void)sink;
    tx_begin();
    tx_puts("STEP_BENCH,patch_8spin,1000_steps,0,");
    tx_putu32(dt);
    tx_puts(",0x0,0,0,0");
    tx_end_line();
  } else if (cmd[0] == 'S' && cmd[1] == '1') {
    uint16_t phi_b[16];
    for (uint8_t i = 0; i < 16; ++i) phi_b[i] = 16384u + (uint16_t)(i * 173u);
    uint32_t t0 = mcu_micros();
    for (uint16_t k = 0; k < 1000u; ++k) {
      oim_step_grid(P16_NX, P16_NY, phi_b, P16_H_6BIT, P16_J_Q6, 1024, 0);
    }
    uint32_t dt = mcu_micros() - t0;
    volatile uint16_t sink = phi_b[15];
    (void)sink;
    tx_begin();
    tx_puts("STEP_BENCH,patch_16spin_prox,1000_steps,0,");
    tx_putu32(dt);
    tx_puts(",0x0,0,0,0");
    tx_end_line();
  } else if (cmd[0] == 'O' && cmd[1] == ',') {
    const char *p = cmd + 2;
    uint16_t patch_id = parse_u16_token(p, &p);
    uint16_t bits = parse_u16_token(p, &p);
    uint16_t seed = parse_u16_token(p, &p);
    uint32_t t0 = mcu_micros();
    uint16_t mask = 0;
    if (patch_id == 0u) {
      const int16_t *h_ptr = (bits == 4u) ? P8_H_4BIT : P8_H_6BIT;
      int16_t j_val = (bits == 4u) ? P8_J_Q4 : P8_J_Q6;
      mask = run_oim_fixed_point(P8_NX, P8_NY, h_ptr, j_val, seed);
      uint32_t dt = mcu_micros() - t0;
      send_row("OIM_RUN", "patch_8spin", (bits == 4u) ? "4bit" : "6bit", seed, dt, mask, P8_XOPT_MASK, 8);
    } else {
      const int16_t *h_ptr = (bits == 4u) ? P16_H_4BIT : P16_H_6BIT;
      int16_t j_val = (bits == 4u) ? P16_J_Q4 : P16_J_Q6;
      mask = run_oim_fixed_point(P16_NX, P16_NY, h_ptr, j_val, seed);
      uint32_t dt = mcu_micros() - t0;
      send_row("OIM_RUN", "patch_16spin_prox", (bits == 4u) ? "4bit" : "6bit", seed, dt, mask, P16_XOPT_MASK, 16);
    }
  } else if (cmd[0] == 'B') {
    uint32_t t0 = mcu_micros();
    uint16_t bf8_mask = 0;
    int32_t bf8_best = 2147483647L;
    for (uint16_t m = 0; m < 256u; ++m) {
      if (popcount16(m) == P8_VTARGET) {
        int32_t f = eval_cfd_F_q87(P8_NX, P8_NY, P8_C_Q87, P8_W_PERIM_Q87, m);
        if (f < bf8_best) {
          bf8_best = f;
          bf8_mask = m;
        }
      }
    }
    uint32_t dt_bf8 = mcu_micros() - t0;
    send_row("DIGITAL_REF", "patch_8spin", "bruteforce_256", 0, dt_bf8, bf8_mask, P8_XOPT_MASK, 8);
  } else if (cmd[0] == 'G' && cmd[1] == ',') {
    uint16_t seed = parse_u16_token(cmd + 2, NULL);
    uint32_t t0 = mcu_micros();
    uint16_t gm = run_greedy_swap_16(seed);
    uint32_t dt = mcu_micros() - t0;
    send_row("DIGITAL_REF", "patch_16spin_prox", "greedy_swap", seed, dt, gm, P16_XOPT_MASK, 16);
  } else if (cmd[0] == 'F') {
    uint32_t t0 = mcu_micros();
    uint16_t bf16_mask = 0;
    int32_t bf16_best = 2147483647L;
    for (uint32_t m = 0; m < 65536UL; ++m) {
      uint16_t mu = (uint16_t)m;
      if (popcount16(mu) == P16_VTARGET) {
        int32_t f = eval_cfd_F_q87(P16_NX, P16_NY, P16_C_Q87, P16_W_PERIM_Q87, mu);
        if (f < bf16_best) {
          bf16_best = f;
          bf16_mask = mu;
        }
      }
    }
    uint32_t dt_bf16 = mcu_micros() - t0;
    send_row("DIGITAL_REF", "patch_16spin_prox", "bruteforce_65536", 0, dt_bf16, bf16_mask, P16_XOPT_MASK, 16);
  }

  mcu_delay_ms(10u);
}

int main(void) {
  profiler_init();
  while (1) {
    profiler_poll();
  }
  return 0;
}
