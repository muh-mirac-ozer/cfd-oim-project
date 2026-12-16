#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define GRID_SIZE 4
#define NUM_SPINS (GRID_SIZE * GRID_SIZE)
#define PHASE_LEVELS 65536
#define PHASE_MASK 65535
#define PHASE_LSB ((2.0 * M_PI) / (double)PHASE_LEVELS)

#define NUM_STEPS 500
#define DT 0.01
#define KS_SYNC 0.5
#define MONOTONIC_TOL 1e-12

static inline double q_to_rad(int32_t q) {
    return (double)(q & PHASE_MASK) * PHASE_LSB;
}

static void build_4neighbor_lattice(int8_t J[NUM_SPINS][NUM_SPINS]) {
    for (int i = 0; i < NUM_SPINS; ++i) {
        for (int j = 0; j < NUM_SPINS; ++j) {
            J[i][j] = 0;
        }
    }
    for (int r = 0; r < GRID_SIZE; ++r) {
        for (int c = 0; c < GRID_SIZE; ++c) {
            int idx = r * GRID_SIZE + c;
            if (r + 1 < GRID_SIZE) {
                int down = (r + 1) * GRID_SIZE + c;
                J[idx][down] = 1;
                J[down][idx] = 1;
            }
            if (c + 1 < GRID_SIZE) {
                int right = r * GRID_SIZE + (c + 1);
                J[idx][right] = 1;
                J[right][idx] = 1;
            }
        }
    }
}

static void init_deterministic_phases(int32_t phi_q[NUM_SPINS]) {
    uint64_t rng = 0x5EED2026CAFEBABEULL;
    for (int i = 0; i < NUM_SPINS; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int32_t q = (int32_t)((rng >> 48) & PHASE_MASK);
        /* Avoid exact unstable fixed points at multiples of pi/2 (16384 ticks) */
        if ((q % (PHASE_LEVELS / 4)) == 0) {
            q = (q + 137) & PHASE_MASK;
        }
        phi_q[i] = q;
    }
}

static double compute_lyapunov_energy(const int32_t phi_q[NUM_SPINS],
                                      const int8_t J[NUM_SPINS][NUM_SPINS]) {
    double e_coup = 0.0;
    double e_sync = 0.0;
    for (int i = 0; i < NUM_SPINS; ++i) {
        double phi_i = q_to_rad(phi_q[i]);
        e_sync -= 0.5 * KS_SYNC * cos(2.0 * phi_i);
        for (int j = i + 1; j < NUM_SPINS; ++j) {
            if (J[i][j] != 0) {
                double phi_j = q_to_rad(phi_q[j]);
                e_coup -= (double)J[i][j] * cos(phi_i - phi_j);
            }
        }
    }
    return e_coup + e_sync;
}

static double compute_ising_energy(const int32_t phi_q[NUM_SPINS],
                                   const int8_t J[NUM_SPINS][NUM_SPINS],
                                   char bitstring[NUM_SPINS + 1]) {
    int spins[NUM_SPINS];
    for (int i = 0; i < NUM_SPINS; ++i) {
        double phi_i = q_to_rad(phi_q[i]);
        spins[i] = (cos(phi_i) >= 0.0) ? 1 : -1;
        bitstring[i] = (spins[i] > 0) ? '1' : '0';
    }
    bitstring[NUM_SPINS] = '\0';

    double e_ising = 0.0;
    for (int i = 0; i < NUM_SPINS; ++i) {
        for (int j = i + 1; j < NUM_SPINS; ++j) {
            if (J[i][j] != 0) {
                e_ising -= (double)J[i][j] * (double)(spins[i] * spins[j]);
            }
        }
    }
    return e_ising;
}

int main(int argc, char **argv) {
    const char *out_csv = (argc > 1) ? argv[1] : "../exchange/smoke_test_oim.csv";

    int8_t J[NUM_SPINS][NUM_SPINS];
    int32_t phi_q[NUM_SPINS];
    double grad[NUM_SPINS];

    build_4neighbor_lattice(J);
    init_deterministic_phases(phi_q);

    FILE *fp = fopen(out_csv, "w");
    if (!fp) {
        fprintf(stderr, "ERROR: Cannot open output CSV '%s'\n", out_csv);
        return 1;
    }

    fprintf(fp, "step,time,lyapunov_energy,ising_energy,delta_energy,max_abs_grad,spins_bitstring\n");

    int omp_threads = 1;
#pragma omp parallel
    {
#pragma omp single
        omp_threads = omp_get_num_threads();
    }

    char bitstring[NUM_SPINS + 1];
    double e_init = compute_lyapunov_energy(phi_q, J);
    double e_prev = e_init;
    double e_ising = compute_ising_energy(phi_q, J, bitstring);
    int monotonic_violations = 0;

    fprintf(fp, "0,0.000000,%.12f,%.6f,0.000000000000,0.000000000000,%s\n",
            e_init, e_ising, bitstring);

    for (int step = 1; step <= NUM_STEPS; ++step) {
        double max_abs_grad = 0.0;

#pragma omp parallel for schedule(static) reduction(max : max_abs_grad)
        for (int i = 0; i < NUM_SPINS; ++i) {
            double phi_i = q_to_rad(phi_q[i]);
            double g_i = -KS_SYNC * sin(2.0 * phi_i);
            for (int j = 0; j < NUM_SPINS; ++j) {
                if (J[i][j] != 0) {
                    double phi_j = q_to_rad(phi_q[j]);
                    g_i -= (double)J[i][j] * sin(phi_i - phi_j);
                }
            }
            grad[i] = g_i;
            double abs_g = fabs(g_i);
            if (abs_g > max_abs_grad) {
                max_abs_grad = abs_g;
            }
        }

#pragma omp parallel for schedule(static)
        for (int i = 0; i < NUM_SPINS; ++i) {
            /* Truncate toward zero so |Delta phi_i| <= DT * |grad[i]| and sign matches grad[i] */
            int32_t delta_q = (int32_t)trunc((DT * grad[i]) / PHASE_LSB);
            int32_t next_q = (phi_q[i] + delta_q) & PHASE_MASK;
            phi_q[i] = next_q;
        }

        double e_curr = compute_lyapunov_energy(phi_q, J);
        double delta_e = e_curr - e_prev;
        if (delta_e > MONOTONIC_TOL) {
            ++monotonic_violations;
        }
        e_ising = compute_ising_energy(phi_q, J, bitstring);

        fprintf(fp, "%d,%.6f,%.12f,%.6f,%.12f,%.12f,%s\n",
                step, (double)step * DT, e_curr, e_ising, delta_e, max_abs_grad, bitstring);

        e_prev = e_curr;
    }

    fclose(fp);

    double e_final = e_prev;
    printf("=== OIM 4-Neighbor Quantized OpenMP Smoke Test ===\n");
    printf("Spins           : %d (%dx%d open grid, 24 edges)\n", NUM_SPINS, GRID_SIZE, GRID_SIZE);
    printf("Phase levels    : %d (16-bit)\n", PHASE_LEVELS);
    printf("OpenMP threads  : %d\n", omp_threads);
    printf("Steps           : %d (dt = %.4f, Ks = %.2f)\n", NUM_STEPS, DT, KS_SYNC);
    printf("Initial E_lyap  : %.12f\n", e_init);
    printf("Final E_lyap    : %.12f\n", e_final);
    printf("Final E_ising   : %.6f\n", e_ising);
    printf("Final bitstring : %s\n", bitstring);
    printf("Monotonic viol. : %d\n", monotonic_violations);
    printf("Output CSV      : %s\n", out_csv);

    if (monotonic_violations == 0 && e_final < e_init) {
        printf("STATUS          : PASS\n");
        return 0;
    }
    printf("STATUS          : FAIL\n");
    return 1;
}
