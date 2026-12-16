#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------------- Deterministic xoshiro256** PRNG ---------------- */
typedef struct {
    uint64_t s[4];
} rng_state_t;

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_state_t *rng, uint64_t seed) {
    uint64_t x = seed + 0x243F6A8885A308D3ULL;
    for (int i = 0; i < 4; ++i) {
        rng->s[i] = splitmix64(&x);
    }
}

static inline uint64_t rng_next_u64(rng_state_t *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

static inline double rng_uniform01(rng_state_t *rng) {
    /* Map upper 53 bits to (0, 1) */
    return ((double)(rng_next_u64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static inline double rng_normal01(rng_state_t *rng) {
    double u1 = rng_uniform01(rng);
    double u2 = rng_uniform01(rng);
    if (u1 < 1e-15) {
        u1 = 1e-15;
    }
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* ---------------- Quantization & Energy Helpers ---------------- */
static inline double quantize_mid_tread(double val, double scale, int bits) {
    if (bits <= 0) {
        return val;
    }
    const long long qmax = (1LL << (bits - 1)) - 1LL;
    double scaled = (val / scale) * (double)qmax;
    long long q = llround(scaled);
    if (q > qmax) q = qmax;
    if (q < -qmax) q = -qmax;
    return ((double)q / (double)qmax) * scale;
}

static void eval_unquantized_objective(
    int nx, int ny,
    const double *c,
    double w_perim,
    const uint8_t *x,
    double *out_F,
    double *out_ising,
    int *out_vol
) {
    double lin = 0.0;
    int perim_edges = 0;
    int vol = 0;
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            int i = ix * ny + iy;
            uint8_t xi = x[i];
            vol += (int)xi;
            lin += c[i] * (double)xi;
            if (ix + 1 < nx) {
                uint8_t xj = x[(ix + 1) * ny + iy];
                if (xi != xj) perim_edges += 1;
            }
            if (iy + 1 < ny) {
                uint8_t xj = x[ix * ny + (iy + 1)];
                if (xi != xj) perim_edges += 1;
            }
        }
    }
    *out_vol = vol;
    *out_F = lin + w_perim * (double)perim_edges;

    /* Ising energy H(s) = -J * sum s_i s_j - sum h_i s_i with J = w_perim/2, h_i = -c_i/2 */
    double J = 0.5 * w_perim;
    double ising_coup = 0.0;
    double ising_field = 0.0;
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            int i = ix * ny + iy;
            double si = x[i] ? 1.0 : -1.0;
            double hi = -0.5 * c[i];
            ising_field -= hi * si;
            if (ix + 1 < nx) {
                double sj = x[(ix + 1) * ny + iy] ? 1.0 : -1.0;
                ising_coup -= J * si * sj;
            }
            if (iy + 1 < ny) {
                double sj = x[ix * ny + (iy + 1)] ? 1.0 : -1.0;
                ising_coup -= J * si * sj;
            }
        }
    }
    *out_ising = ising_coup + ising_field;
}

static double compute_lyapunov(
    int nx, int ny,
    const double *phi,
    double J_hat,
    const double *h_hat,
    double ks
) {
    double e = 0.0;
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            int i = ix * ny + iy;
            double pi = phi[i];
            e -= h_hat[i] * cos(pi);
            e -= 0.5 * ks * cos(2.0 * pi);
            if (ix + 1 < nx) {
                e -= J_hat * cos(pi - phi[(ix + 1) * ny + iy]);
            }
            if (iy + 1 < ny) {
                e -= J_hat * cos(pi - phi[ix * ny + (iy + 1)]);
            }
        }
    }
    return e;
}

static void compute_rhs(
    int nx, int ny,
    const double *phi,
    const int8_t *fixed,
    double J_hat,
    const double *h_hat,
    double K_coup,
    double K_h,
    double ks,
    double *rhs
) {
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            int i = ix * ny + iy;
            if (fixed[i] >= 0) {
                rhs[i] = 0.0;
                continue;
            }
            double pi = phi[i];
            double coup = 0.0;
            if (ix > 0)      coup += sin(pi - phi[(ix - 1) * ny + iy]);
            if (ix + 1 < nx) coup += sin(pi - phi[(ix + 1) * ny + iy]);
            if (iy > 0)      coup += sin(pi - phi[ix * ny + (iy - 1)]);
            if (iy + 1 < ny) coup += sin(pi - phi[ix * ny + (iy + 1)]);
            rhs[i] = -K_coup * J_hat * coup - K_h * h_hat[i] * sin(pi) - ks * sin(2.0 * pi);
        }
    }
}

typedef struct {
    int seed;
    int bits;
    double objective_F;
    double ising_E;
    int vol_fluid;
    int vol_target;
    int vol_err;
    double mu_opt;
    int dual_iters_used;
    double wall_ms;
} seed_result_t;

static void run_oim_once(
    int nx, int ny,
    const double *c,
    const int8_t *fixed,
    double w_perim,
    double mu,
    int bits,
    int steps,
    double dt,
    double ks_min,
    double ks_max,
    double sigma0,
    uint64_t rng_seed_val,
    uint8_t *out_spins,
    double *trace_buf, /* optional, length steps+1 */
    double *phi_buf,
    double *h_hat,
    double *k1, double *k2, double *k3, double *k4, double *tmp_phi
) {
    const int N = nx * ny;
    const double J_raw = 0.5 * w_perim;
    double max_abs = fabs(J_raw);

    for (int i = 0; i < N; ++i) {
        double h_raw = -0.5 * (c[i] + mu);
        h_hat[i] = h_raw;
        if (fixed[i] < 0) {
            double ah = fabs(h_raw);
            if (ah > max_abs) max_abs = ah;
        }
    }
    if (max_abs < 1e-12) max_abs = 1e-12;

    const double J_hat = quantize_mid_tread(J_raw, max_abs, bits);
    for (int i = 0; i < N; ++i) {
        h_hat[i] = quantize_mid_tread(h_hat[i], max_abs, bits);
    }

    rng_state_t rng;
    rng_seed(&rng, rng_seed_val);

    for (int i = 0; i < N; ++i) {
        if (fixed[i] == 1) {
            phi_buf[i] = 0.0;
        } else if (fixed[i] == 0) {
            phi_buf[i] = M_PI;
        } else {
            /* Initialize symmetrically near pi/2 with small jitter */
            phi_buf[i] = 0.5 * M_PI + 0.15 * (2.0 * rng_uniform01(&rng) - 1.0);
        }
    }

    const double K_coup = 1.0;
    const double K_h = 1.0;
    const double sqrt_dt = sqrt(dt);
    const int anneal_noise_steps = (int)(0.75 * steps);

    if (trace_buf) {
        trace_buf[0] = compute_lyapunov(nx, ny, phi_buf, J_hat, h_hat, ks_min);
    }

    for (int s = 0; s < steps; ++s) {
        double denom = (double)(steps > 1 ? steps - 1 : 1);
        double frac = (steps > 1) ? (double)s / denom : 1.0;
        double frac_mid = ((double)s + 0.5) / denom;
        double frac_end = ((double)s + 1.0) / denom;
        if (frac_mid > 1.0) frac_mid = 1.0;
        if (frac_end > 1.0) frac_end = 1.0;
        double ks_t = ks_min + (ks_max - ks_min) * (frac * frac);
        double ks_mid = ks_min + (ks_max - ks_min) * (frac_mid * frac_mid);
        double ks_end = ks_min + (ks_max - ks_min) * (frac_end * frac_end);

        compute_rhs(nx, ny, phi_buf, fixed, J_hat, h_hat, K_coup, K_h, ks_t, k1);
        for (int i = 0; i < N; ++i) tmp_phi[i] = phi_buf[i] + 0.5 * dt * k1[i];
        compute_rhs(nx, ny, tmp_phi, fixed, J_hat, h_hat, K_coup, K_h, ks_mid, k2);
        for (int i = 0; i < N; ++i) tmp_phi[i] = phi_buf[i] + 0.5 * dt * k2[i];
        compute_rhs(nx, ny, tmp_phi, fixed, J_hat, h_hat, K_coup, K_h, ks_mid, k3);
        for (int i = 0; i < N; ++i) tmp_phi[i] = phi_buf[i] + dt * k3[i];
        compute_rhs(nx, ny, tmp_phi, fixed, J_hat, h_hat, K_coup, K_h, ks_end, k4);

        double sigma_t = (s < anneal_noise_steps)
            ? sigma0 * (1.0 - (double)s / (double)anneal_noise_steps)
            : 0.0;

        for (int i = 0; i < N; ++i) {
            if (fixed[i] == 1) {
                phi_buf[i] = 0.0;
            } else if (fixed[i] == 0) {
                phi_buf[i] = M_PI;
            } else {
                double next = phi_buf[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                if (sigma_t > 0.0) {
                    next += sigma_t * sqrt_dt * rng_normal01(&rng);
                }
                /* Wrap modulo 2*pi into [-pi, pi) */
                next = fmod(next + M_PI, 2.0 * M_PI);
                if (next < 0.0) next += 2.0 * M_PI;
                phi_buf[i] = next - M_PI;
            }
        }

        if (trace_buf) {
            trace_buf[s + 1] = compute_lyapunov(nx, ny, phi_buf, J_hat, h_hat, ks_end);
        }
    }

    for (int i = 0; i < N; ++i) {
        if (fixed[i] == 1) {
            out_spins[i] = 1;
        } else if (fixed[i] == 0) {
            out_spins[i] = 0;
        } else {
            out_spins[i] = (cos(phi_buf[i]) >= 0.0) ? 1 : 0;
        }
    }
}

static seed_result_t solve_single_seed(
    int nx, int ny,
    const double *c,
    const int8_t *fixed,
    double w_perim,
    int v_target,
    int bits,
    int seed,
    int steps,
    double dt,
    double ks_min,
    double ks_max,
    double sigma,
    int dual_iters,
    uint8_t *best_spins_out,
    double *trace_out
) {
    const double t0 = omp_get_wtime();
    const int N = nx * ny;

    double *h_hat = (double *)malloc((size_t)N * sizeof(double));
    double *phi_buf = (double *)malloc((size_t)N * sizeof(double));
    double *k1 = (double *)malloc((size_t)N * sizeof(double));
    double *k2 = (double *)malloc((size_t)N * sizeof(double));
    double *k3 = (double *)malloc((size_t)N * sizeof(double));
    double *k4 = (double *)malloc((size_t)N * sizeof(double));
    double *tmp_phi = (double *)malloc((size_t)N * sizeof(double));
    uint8_t *cand_spins = (uint8_t *)malloc((size_t)N * sizeof(uint8_t));
    uint8_t *best_spins = (uint8_t *)malloc((size_t)N * sizeof(uint8_t));

    /* Compute safe dual bracket [mu_lo, mu_hi] from sensitivity range */
    double min_c = DBL_MAX, max_c = -DBL_MAX;
    for (int i = 0; i < N; ++i) {
        if (fixed[i] < 0) {
            if (c[i] < min_c) min_c = c[i];
            if (c[i] > max_c) max_c = c[i];
        }
    }
    if (min_c > max_c) {
        min_c = 0.0;
        max_c = 0.0;
    }
    double margin = 4.0 * w_perim + 1.0;
    double mu_lo = -max_c - margin;
    double mu_hi = -min_c + margin;

    int best_abs_verr = N + 1;
    double best_F = DBL_MAX;
    double best_ising = 0.0;
    int best_vol = 0;
    int best_verr = 0;
    double best_mu = 0.0;
    int iters_used = 0;

    for (int d = 0; d < dual_iters; ++d) {
        iters_used = d + 1;
        double mu_mid = 0.5 * (mu_lo + mu_hi);
        uint64_t sub_seed = ((uint64_t)(seed + 1) * 1000003ULL) ^ ((uint64_t)(d + 1) * 6364136223846793005ULL);

        run_oim_once(
            nx, ny, c, fixed, w_perim, mu_mid, bits,
            steps, dt, ks_min, ks_max, sigma, sub_seed,
            cand_spins, NULL, phi_buf, h_hat, k1, k2, k3, k4, tmp_phi
        );

        double F_curr = 0.0, E_ising = 0.0;
        int vol = 0;
        eval_unquantized_objective(nx, ny, c, w_perim, cand_spins, &F_curr, &E_ising, &vol);
        int verr = vol - v_target;
        int abs_verr = verr < 0 ? -verr : verr;

        int is_better = 0;
        if (abs_verr <= 1 && best_abs_verr > 1) {
            is_better = 1;
        } else if (abs_verr <= 1 && best_abs_verr <= 1) {
            if (F_curr < best_F - 1e-12 || (fabs(F_curr - best_F) <= 1e-12 && abs_verr < best_abs_verr)) {
                is_better = 1;
            }
        } else if (best_abs_verr > 1) {
            if (abs_verr < best_abs_verr || (abs_verr == best_abs_verr && F_curr < best_F)) {
                is_better = 1;
            }
        }

        if (is_better) {
            best_abs_verr = abs_verr;
            best_F = F_curr;
            best_ising = E_ising;
            best_vol = vol;
            best_verr = verr;
            best_mu = mu_mid;
            memcpy(best_spins, cand_spins, (size_t)N * sizeof(uint8_t));
        }

        if (verr == 0) {
            break;
        } else if (verr > 0) {
            /* Too much fluid -> increase dual penalty mu */
            mu_lo = mu_mid;
        } else {
            /* Too little fluid -> decrease dual penalty mu */
            mu_hi = mu_mid;
        }
    }

    if (trace_out) {
        uint64_t sub_seed = ((uint64_t)(seed + 1) * 1000003ULL) ^ 0x9E3779B97F4A7C15ULL;
        run_oim_once(
            nx, ny, c, fixed, w_perim, best_mu, bits,
            steps, dt, ks_min, ks_max, sigma, sub_seed,
            cand_spins, trace_out, phi_buf, h_hat, k1, k2, k3, k4, tmp_phi
        );
    }

    if (best_spins_out) {
        memcpy(best_spins_out, best_spins, (size_t)N * sizeof(uint8_t));
    }

    const double t1 = omp_get_wtime();

    free(h_hat);
    free(phi_buf);
    free(k1);
    free(k2);
    free(k3);
    free(k4);
    free(tmp_phi);
    free(cand_spins);
    free(best_spins);

    seed_result_t res;
    res.seed = seed;
    res.bits = bits;
    res.objective_F = best_F;
    res.ising_E = best_ising;
    res.vol_fluid = best_vol;
    res.vol_target = v_target;
    res.vol_err = best_verr;
    res.mu_opt = best_mu;
    res.dual_iters_used = iters_used;
    res.wall_ms = (t1 - t0) * 1000.0;
    return res;
}

static int load_sens_file(const char *path, int N, double *c, int8_t *fixed) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: Cannot open sensitivity file '%s'\n", path);
        return -1;
    }
    char line[256];
    int idx = 0;
    while (fgets(line, sizeof(line), fp) && idx < N) {
        char *p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0' || *p == '\n' || *p == '\r' || *p == '#') continue;
        if ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z')) continue;
        double ci = 0.0;
        int fi = -1;
        int nread = sscanf(p, "%lf,%d", &ci, &fi);
        if (nread < 1) {
            nread = sscanf(p, "%lf %d", &ci, &fi);
        }
        if (nread >= 1) {
            c[idx] = ci;
            fixed[idx] = (nread >= 2) ? (int8_t)fi : -1;
            ++idx;
        }
    }
    fclose(fp);
    if (idx != N) {
        fprintf(stderr, "ERROR: Expected %d rows in '%s', got %d\n", N, path, idx);
        return -1;
    }
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --nx NX --ny NY --sens PATH --w-perim W --v-target V [options]\n"
        "Options:\n"
        "  --bits {0|3|4|6|8}     Quantization bits (0=FP64, default 0)\n"
        "  --seed-start INT       Starting seed (default 0)\n"
        "  --n-seeds INT          Number of seeds (default 1)\n"
        "  --steps INT            RK4 steps per dual iter (default 300)\n"
        "  --dt FLOAT             Time step (default 0.05)\n"
        "  --ks-min FLOAT         Initial SHIL gain (default 0.05)\n"
        "  --ks-max FLOAT         Final SHIL gain (default 1.50)\n"
        "  --sigma FLOAT          Initial noise amplitude (default 0.06)\n"
        "  --dual-iters INT       Max dual bisection iters (default 16)\n"
        "  --out-summary CSV      Per-seed summary CSV path\n"
        "  --out-spins PATH       Output binary spins (best seed) path\n"
        "  --out-trace CSV        Output Lyapunov energy trace for seed-start\n",
        prog);
}

int main(int argc, char **argv) {
    int nx = 0, ny = 0, v_target = -1;
    double w_perim = 0.15;
    int bits = 0;
    int seed_start = 0, n_seeds = 1;
    int steps = 300;
    double dt = 0.05, ks_min = 0.05, ks_max = 1.50, sigma = 0.06;
    int dual_iters = 16;
    const char *sens_path = NULL;
    const char *out_summary = NULL;
    const char *out_spins = NULL;
    const char *out_trace = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--nx") == 0 && i + 1 < argc) nx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ny") == 0 && i + 1 < argc) ny = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sens") == 0 && i + 1 < argc) sens_path = argv[++i];
        else if (strcmp(argv[i], "--w-perim") == 0 && i + 1 < argc) w_perim = atof(argv[++i]);
        else if (strcmp(argv[i], "--v-target") == 0 && i + 1 < argc) v_target = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bits") == 0 && i + 1 < argc) bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) seed_start = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-seeds") == 0 && i + 1 < argc) n_seeds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dt") == 0 && i + 1 < argc) dt = atof(argv[++i]);
        else if (strcmp(argv[i], "--ks-min") == 0 && i + 1 < argc) ks_min = atof(argv[++i]);
        else if (strcmp(argv[i], "--ks-max") == 0 && i + 1 < argc) ks_max = atof(argv[++i]);
        else if (strcmp(argv[i], "--sigma") == 0 && i + 1 < argc) sigma = atof(argv[++i]);
        else if (strcmp(argv[i], "--dual-iters") == 0 && i + 1 < argc) dual_iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out-summary") == 0 && i + 1 < argc) out_summary = argv[++i];
        else if (strcmp(argv[i], "--out-spins") == 0 && i + 1 < argc) out_spins = argv[++i];
        else if (strcmp(argv[i], "--out-trace") == 0 && i + 1 < argc) out_trace = argv[++i];
        else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (nx <= 0 || ny <= 0 || !sens_path || v_target < 0 || n_seeds <= 0) {
        print_usage(argv[0]);
        return 1;
    }
    if (!(bits == 0 || bits == 3 || bits == 4 || bits == 6 || bits == 8)) {
        fprintf(stderr, "ERROR: --bits must be 0, 3, 4, 6, or 8 (got %d)\n", bits);
        return 1;
    }

    const int N = nx * ny;
    double *c = (double *)malloc((size_t)N * sizeof(double));
    int8_t *fixed = (int8_t *)malloc((size_t)N * sizeof(int8_t));
    if (load_sens_file(sens_path, N, c, fixed) != 0) {
        free(c);
        free(fixed);
        return 1;
    }

    seed_result_t *results = (seed_result_t *)malloc((size_t)n_seeds * sizeof(seed_result_t));
    uint8_t *all_spins = (uint8_t *)malloc((size_t)n_seeds * (size_t)N * sizeof(uint8_t));
    double *trace0 = out_trace ? (double *)malloc((size_t)(steps + 1) * sizeof(double)) : NULL;

    const double batch_t0 = omp_get_wtime();

#pragma omp parallel for schedule(dynamic) if (n_seeds > 1)
    for (int k = 0; k < n_seeds; ++k) {
        int seed = seed_start + k;
        results[k] = solve_single_seed(
            nx, ny, c, fixed, w_perim, v_target, bits, seed,
            steps, dt, ks_min, ks_max, sigma, dual_iters,
            all_spins + (size_t)k * (size_t)N,
            (k == 0) ? trace0 : NULL
        );
    }

    const double batch_wall_ms = (omp_get_wtime() - batch_t0) * 1000.0;

    /* Pick best seed (smallest |vol_err| within feasibility <=1, then lowest objective_F) */
    int best_k = 0;
    for (int k = 1; k < n_seeds; ++k) {
        int av_k = abs(results[k].vol_err);
        int av_b = abs(results[best_k].vol_err);
        if (av_k <= 1 && av_b > 1) {
            best_k = k;
        } else if (av_k <= 1 && av_b <= 1) {
            if (results[k].objective_F < results[best_k].objective_F) best_k = k;
        } else if (av_b > 1) {
            if (av_k < av_b || (av_k == av_b && results[k].objective_F < results[best_k].objective_F)) {
                best_k = k;
            }
        }
    }

    if (out_summary) {
        FILE *fp = fopen(out_summary, "w");
        if (!fp) {
            fprintf(stderr, "ERROR: Cannot write '%s'\n", out_summary);
            return 1;
        }
        fprintf(fp, "seed,bits,objective_F,ising_E,vol_fluid,vol_target,vol_err,mu_opt,dual_iters,wall_ms\n");
        for (int k = 0; k < n_seeds; ++k) {
            fprintf(fp, "%d,%d,%.12f,%.12f,%d,%d,%d,%.10f,%d,%.4f\n",
                    results[k].seed, results[k].bits,
                    results[k].objective_F, results[k].ising_E,
                    results[k].vol_fluid, results[k].vol_target, results[k].vol_err,
                    results[k].mu_opt, results[k].dual_iters_used, results[k].wall_ms);
        }
        fclose(fp);
    }

    if (out_spins) {
        FILE *fp = fopen(out_spins, "w");
        if (!fp) {
            fprintf(stderr, "ERROR: Cannot write '%s'\n", out_spins);
            return 1;
        }
        uint8_t *bspins = all_spins + (size_t)best_k * (size_t)N;
        for (int i = 0; i < N; ++i) {
            fprintf(fp, "%u\n", (unsigned)bspins[i]);
        }
        fclose(fp);
    }

    if (out_trace && trace0) {
        FILE *fp = fopen(out_trace, "w");
        if (!fp) {
            fprintf(stderr, "ERROR: Cannot write '%s'\n", out_trace);
            return 1;
        }
        fprintf(fp, "step,time,lyapunov_energy\n");
        for (int s = 0; s <= steps; ++s) {
            fprintf(fp, "%d,%.6f,%.12f\n", s, (double)s * dt, trace0[s]);
        }
        fclose(fp);
    }

    printf("SDM-QOIM bits=%d n_seeds=%d best_seed=%d best_F=%.8f vol=%d/%d (err=%d) batch_ms=%.2f\n",
           bits, n_seeds, results[best_k].seed, results[best_k].objective_F,
           results[best_k].vol_fluid, v_target, results[best_k].vol_err, batch_wall_ms);

    free(c);
    free(fixed);
    free(results);
    free(all_spins);
    if (trace0) free(trace0);
    return 0;
}
