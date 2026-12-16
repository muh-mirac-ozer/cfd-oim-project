function run_lyapunov_quantization(fig6_only)
% RUN_LYAPUNOV_QUANTIZATION
% Theoretical Lyapunov Stability, Spectral Gap vs. Quantization Bound,
% SHIL Phase-Locking Eigenvalue Analysis, and Analog Component Tolerance MC.
%
% Optional arg: fig6_only (logical, default false) - regenerate fig6 quickly
% using existing spectral_quantization_bounds.csv + ode45 6-bit traces.
%
% Matches solver mathematical contract (solver_c/sdm_qoim.c & analyze_cfd_results.py):
%   E_Ising(s) = -0.5 * s' * J * s - h' * s,  s_i in {-1, +1}
%   h_i        = -0.5 * (c_i + mu_opt)
%   J_ij       = 0.5 * w_perim (4-neighbor symmetric, zero diagonal)
%   Quantization: symmetric mid-tread with common scale = max(|J|_max, |h|_max)

    if nargin < 1
        fig6_only = false;
    end
    clc;
    fprintf('=== MATLAB R2021a Lyapunov & Quantization Verification ===\n');

    script_dir = fileparts(mfilename('fullpath'));
    repo_root  = fileparts(script_dir);
    exch_dir   = fullfile(repo_root, 'exchange');
    res_dir    = fullfile(repo_root, 'results');
    fig_dir    = fullfile(res_dir, 'figures');
    if ~exist(res_dir, 'dir'), mkdir(res_dir); end
    if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

    % Load ground truths
    gt_main = jsondecode(fileread(fullfile(exch_dir, 'patch_ground_truth.json')));
    gt_prox = jsondecode(fileread(fullfile(exch_dir, 'patch_16spin_prox_ground_truth.json')));

    patches(1) = load_patch('patch_8spin', '8-Spin Pipe Bend (2x4)', ...
        fullfile(exch_dir, 'patch_8spin_J.csv'), ...
        fullfile(exch_dir, 'patch_8spin_h.csv'), ...
        gt_main.patch_8spin, 'c_i');

    patches(2) = load_patch('patch_16spin', '16-Spin Double Pipe (4x4)', ...
        fullfile(exch_dir, 'patch_16spin_J.csv'), ...
        fullfile(exch_dir, 'patch_16spin_h.csv'), ...
        gt_main.patch_16spin, 'c_i');

    patches(3) = load_patch('patch_16spin_prox', '16-Spin Proximal (4x4)', ...
        fullfile(exch_dir, 'patch_16spin_prox_J.csv'), ...
        fullfile(exch_dir, 'patch_16spin_prox_h.csv'), ...
        gt_prox, 'c_eff_i');

    if fig6_only
        fprintf('[fig6_only] Loading spectral_quantization_bounds.csv and regenerating fig6...\n');
        T_q = readtable(fullfile(res_dir, 'spectral_quantization_bounds.csv'));
        rng(42, 'twister');
        K_coup = 1.0;
        Ks_ode = 0.5;
        ode_opts = odeset('RelTol', 1e-9, 'AbsTol', 1e-11);
        lyap_traces = struct();
        for p_idx = 1:numel(patches)
            P = patches(p_idx);
            N = P.n_spins;
            phi0 = 0.5 * pi + 0.15 * (2 * rand(N, 1) - 1);
            [Jq, hq, ~, ~] = quantize_system(P.J, P.h, 6);
            rhs_fn = @(t, phi) oim_rhs(phi, Jq, hq, K_coup, Ks_ode);
            [t_sol, phi_sol] = ode45(rhs_fn, [0, 30], phi0, ode_opts);
            n_t = numel(t_sol);
            E_trace = zeros(n_t, 1);
            dEdt_analytical = zeros(n_t, 1);
            for k = 1:n_t
                ph = phi_sol(k, :).';
                E_trace(k) = oim_lyapunov(ph, Jq, hq, K_coup, Ks_ode);
                dph = oim_rhs(ph, Jq, hq, K_coup, Ks_ode);
                dEdt_analytical(k) = -sum(dph .^ 2);
            end
            n_violations = sum(diff(E_trace) > 1e-11);
            s_ode = ones(N, 1);
            s_ode(cos(phi_sol(end, :).') < 0) = -1;
            lyap_traces(p_idx).name = P.name;
            lyap_traces(p_idx).label = P.label;
            lyap_traces(p_idx).t = t_sol;
            lyap_traces(p_idx).E = E_trace;
            lyap_traces(p_idx).dEdt = dEdt_analytical;
            lyap_traces(p_idx).n_violations = n_violations;
            lyap_traces(p_idx).ode_gs_match = double(all(s_ode == P.s_opt));
        end
        plot_fig6(T_q, lyap_traces, fullfile(fig_dir, 'fig6_lyapunov_quantization_bound.png'));
        fprintf('=== fig6 REGENERATED ===\n');
        return;
    end

    %% 1. Spectral Gap & Quantization Bound Theorem
    fprintf('\n[1/4] Computing exact 2^N spectral gaps and quantization bounds...\n');
    bit_depths = [2, 3, 4, 5, 6, 8];
    q_rows = {};

    for p_idx = 1:numel(patches)
        P = patches(p_idx);
        N = P.n_spins;
        [X_all, S_all, vols] = build_state_space(N);
        E_true = -0.5 * sum((S_all * P.J) .* S_all, 2) - S_all * P.h;

        [E_sorted, ord_true] = sort(E_true, 'ascend');
        E0 = E_sorted(1);
        gs_deg = sum(abs(E_true - E0) <= 1e-12);
        deltaE_gap = E_sorted(2) - E0;
        strict_mask = E_true > (E0 + 1e-12);
        deltaE_gap_strict = min(E_true(strict_mask)) - E0;

        % Volume-constrained subspace
        vol_mask = (vols == P.v_target);
        E_vol = E_true(vol_mask);
        S_vol = S_all(vol_mask, :);
        X_vol = X_all(vol_mask, :);
        [E_vol_sorted, ord_vol] = sort(E_vol, 'ascend');
        E0_vol = E_vol_sorted(1);
        deltaE_gap_vol = E_vol_sorted(2) - E0_vol;
        E_vol_strict_mask = E_vol > (E0_vol + 1e-12);
        deltaE_gap_vol_strict = min(E_vol(E_vol_strict_mask)) - E0_vol;

        % Verify ground truth match
        assert(abs(E0 - P.ising_E_opt) < 1e-8, ...
            sprintf('Ground truth E0 mismatch on %s: %.10f vs %.10f', P.name, E0, P.ising_E_opt));
        F_opt_check = eval_cfd_objective(P.c, P.w_perim, P.grid_shape, P.x_opt);
        assert(abs(F_opt_check - P.milp_F_opt) < 1e-8, ...
            sprintf('Ground truth F_opt mismatch on %s', P.name));

        % Lowest K_inv states for rank-inversion metric
        K_inv = min(numel(E_true), 256);
        top_idx = ord_true(1:K_inv);
        E_top = E_true(top_idx);
        % Strictly ordered pairs (a < b in true energy)
        [I_pair, J_pair] = find(bsxfun(@lt, E_top, E_top.' - 1e-12));

        fprintf('  %-18s | N=%2d | E0=%9.5f | dE_gap=%8.5f | dE_gap_strict=%8.5f | dE_vol=%8.5f\n', ...
            P.name, N, E0, deltaE_gap, deltaE_gap_strict, deltaE_gap_vol_strict);

        for b = bit_depths
            [Jq, hq, scale_val, qmax] = quantize_system(P.J, P.h, b);
            dJ = Jq - P.J;
            dh = hq - P.h;

            % Non-zero coupling edge value after quantization
            nz_J = P.J(P.J ~= 0);
            nz_Jq = Jq(P.J ~= 0);
            J_edge_raw = nz_J(1);
            J_edge_q = nz_Jq(1);
            J_zero_flag = double(abs(J_edge_q) < 1e-12);

            % Analytical worst-case Hamiltonian perturbation bound
            B_worst = 0.5 * sum(abs(dJ(:))) + sum(abs(dh));

            % Exact quantized energies over all 2^N states
            Eq_all = -0.5 * sum((S_all * Jq) .* S_all, 2) - S_all * hq;
            dE_all = abs(Eq_all - E_true);
            max_abs_dE = max(dE_all);

            [~, opt_row] = min(abs(E_true - E0));
            gs_abs_dE = dE_all(opt_row);

            % Unconstrained quantized ground state(s)
            Eq_min = min(Eq_all);
            gs_q_idx = find(abs(Eq_all - Eq_min) <= 1e-12);
            % Worst-case true energy among quantized GS ties (adversarial tie-break)
            [ising_err_unconst, worst_pos] = max(E_true(gs_q_idx) - E0);
            s_q_star = S_all(gs_q_idx(worst_pos), :).';
            exact_gs_preserved_unconst = double(all(s_q_star == P.s_opt));

            % Volume-constrained quantized GS
            Eq_vol = Eq_all(vol_mask);
            Eq_vol_min = min(Eq_vol);
            gs_q_vol_idx = find(abs(Eq_vol - Eq_vol_min) <= 1e-12);
            [ising_err_vol, worst_vol_pos] = max(E_vol(gs_q_vol_idx) - E0_vol);
            pick_vol = gs_q_vol_idx(worst_vol_pos);
            s_q_vol = S_vol(pick_vol, :).';
            x_q_vol = X_vol(pick_vol, :).';
            exact_gs_preserved_vol = double(all(s_q_vol == P.s_opt));
            F_q_vol = eval_cfd_objective(P.c, P.w_perim, P.grid_shape, x_q_vol);
            cfd_gap_pct_vol = ((F_q_vol - P.milp_F_opt) / max(abs(P.milp_F_opt), 1e-12)) * 100.0;

            % Fraction of states below or tied with true s_opt in Eq
            s_opt_idx = find(all(bsxfun(@eq, S_all, P.s_opt.'), 2), 1);
            Eq_s_opt = Eq_all(s_opt_idx);
            states_below_gs_pct = (sum(Eq_all <= Eq_s_opt + 1e-12) - 1) / numel(Eq_all) * 100.0;

            % Rank inversion / collapse rate among lowest K_inv states
            Eq_top = Eq_all(top_idx);
            n_inv = sum(Eq_top(I_pair) >= Eq_top(J_pair) - 1e-12);
            inv_rate_pct = (n_inv / numel(I_pair)) * 100.0;

            q_rows(end+1, :) = {P.name, N, P.v_target, b, qmax, scale_val, ...
                J_edge_raw, J_edge_q, J_zero_flag, deltaE_gap, deltaE_gap_strict, ...
                gs_deg, deltaE_gap_vol, deltaE_gap_vol_strict, B_worst, max_abs_dE, ...
                gs_abs_dE, exact_gs_preserved_unconst, exact_gs_preserved_vol, ...
                ising_err_unconst, ising_err_vol, cfd_gap_pct_vol, inv_rate_pct, states_below_gs_pct}; %#ok<AGROW>
        end
    end

    q_headers = {'patch_name','n_spins','v_target','bits','qmax','scale', ...
        'J_edge_raw','J_edge_quant','J_collapsed_to_zero','deltaE_gap_unconst', ...
        'deltaE_gap_strict_unconst','gs_degeneracy_unconst','deltaE_gap_vol', ...
        'deltaE_gap_vol_strict','B_worst','max_abs_dE_all','gs_abs_dE', ...
        'exact_gs_preserved_unconst','exact_gs_preserved_vol','ising_err_unconst', ...
        'ising_err_vol','cfd_gap_pct_vol','inversion_rate_low256_pct','states_below_gs_pct'};
    T_q = cell2table(q_rows, 'VariableNames', q_headers);
    writetable(T_q, fullfile(res_dir, 'spectral_quantization_bounds.csv'));

    %% 2. Lyapunov Monotonic Decrease (ode45) & SHIL Hessian Stability
    fprintf('\n[2/4] Verifying ode45 Lyapunov monotonicity and SHIL Hessian eigenvalues...\n');
    rng(42, 'twister');
    K_coup = 1.0;
    Ks_ode = 0.5;
    ode_opts = odeset('RelTol', 1e-9, 'AbsTol', 1e-11);
    lyap_traces = struct();
    shil_rows = {};
    ks_sweep = linspace(0, 1.5, 31);

    for p_idx = 1:numel(patches)
        P = patches(p_idx);
        N = P.n_spins;
        phi0 = 0.5 * pi + 0.15 * (2 * rand(N, 1) - 1);

        for b = [4, 6]
            [Jq, hq, ~, ~] = quantize_system(P.J, P.h, b);

            % High-precision ode45 verification (constant Ks -> strict Lyapunov system)
            rhs_fn = @(t, phi) oim_rhs(phi, Jq, hq, K_coup, Ks_ode);
            [t_sol, phi_sol] = ode45(rhs_fn, [0, 30], phi0, ode_opts);

            n_t = numel(t_sol);
            E_trace = zeros(n_t, 1);
            dEdt_analytical = zeros(n_t, 1);
            for k = 1:n_t
                ph = phi_sol(k, :).';
                E_trace(k) = oim_lyapunov(ph, Jq, hq, K_coup, Ks_ode);
                dph = oim_rhs(ph, Jq, hq, K_coup, Ks_ode);
                dEdt_analytical(k) = -sum(dph .^ 2);
            end
            dE_step = diff(E_trace);
            n_violations = sum(dE_step > 1e-11);
            max_dE_pos = max([0; dE_step]);
            assert(n_violations == 0, sprintf('Lyapunov violation on %s %dbit!', P.name, b));

            % Final spin state read from ode45 trajectory
            s_ode = ones(N, 1);
            s_ode(cos(phi_sol(end, :).') < 0) = -1;
            ode_gs_match = double(all(s_ode == P.s_opt));

            if b == 6
                lyap_traces(p_idx).name = P.name;
                lyap_traces(p_idx).label = P.label;
                lyap_traces(p_idx).t = t_sol;
                lyap_traces(p_idx).E = E_trace;
                lyap_traces(p_idx).dEdt = dEdt_analytical;
                lyap_traces(p_idx).n_violations = n_violations;
                lyap_traces(p_idx).ode_gs_match = ode_gs_match;
            end

            % Exact Hessian at ground state s_opt: H(Ks) = H0 + 2*Ks*I
            H0_gs = compute_oim_hessian(P.s_opt, Jq, hq, K_coup, 0.0);
            lam_min_H0_gs = min(eig(0.5 * (H0_gs + H0_gs.')));
            Ks_crit_gs = max(0.0, -lam_min_H0_gs / (2.0 * K_coup));

            % Worst-case single-spin flip neighbor Hessian stability threshold
            lam_min_1flip = lam_min_H0_gs;
            for j = 1:N
                s_flip = P.s_opt;
                s_flip(j) = -s_flip(j);
                H0_f = compute_oim_hessian(s_flip, Jq, hq, K_coup, 0.0);
                lam_f = min(eig(0.5 * (H0_f + H0_f.')));
                if lam_f < lam_min_1flip
                    lam_min_1flip = lam_f;
                end
            end
            Ks_crit_1flip = max(0.0, -lam_min_1flip / (2.0 * K_coup));

            % Gershgorin bound sufficient for ALL 2^N binary corners to be locally stable
            gersh_row = sum(abs(Jq), 2) + sum(abs(Jq), 2) + abs(hq);
            Ks_crit_gersh = max(gersh_row) / (2.0 * K_coup);

            for ks_val = ks_sweep
                lam_min_gs = lam_min_H0_gs + 2.0 * ks_val * K_coup;
                lam_max_gs = max(eig(0.5*(H0_gs+H0_gs.'))) + 2.0 * ks_val * K_coup;
                shil_rows(end+1, :) = {P.name, b, ks_val, lam_min_gs, lam_max_gs, ...
                    double(lam_min_gs > 0), Ks_crit_gs, Ks_crit_1flip, Ks_crit_gersh, ...
                    n_violations, max_dE_pos, ode_gs_match}; %#ok<AGROW>
            end

            fprintf('  %-18s %dbit | ode45 violations=%d | ode_GS=%d | (Ks/K)_crit_GS=%.4f | (Ks/K)_crit_1flip=%.4f\n', ...
                P.name, b, n_violations, ode_gs_match, Ks_crit_gs, Ks_crit_1flip);
        end
    end

    s_headers = {'patch_name','bits','Ks_over_K','lambda_min_gs','lambda_max_gs', ...
        'gs_stable','Ks_over_K_crit_gs','Ks_over_K_crit_1flip','Ks_over_K_gershgorin', ...
        'ode45_violations','ode45_max_dE_pos','ode45_gs_match'};
    T_s = cell2table(shil_rows, 'VariableNames', s_headers);
    writetable(T_s, fullfile(res_dir, 'shil_hessian_stability.csv'));

    %% 3. Analog Component Tolerance Monte Carlo (200 runs, rng(42))
    fprintf('\n[3/4] Running 200-run Analog Component Tolerance Monte Carlo...\n');
    rng(42, 'twister');
    n_mc = 200;
    tol_levels = [0.00, 0.01, 0.02, 0.05, 0.10];
    mc_rows = {};

    % Match C solver schedule: dt=0.05, steps=400, ks_min=0.05, ks_max=1.0, sigma0=0.10
    dt = 0.05;
    n_steps = 400;
    ks_min = 0.05;
    ks_max = 1.00;
    sigma0 = 0.10;

    for p_idx = 1:numel(patches)
        P = patches(p_idx);
        N = P.n_spins;
        upper_mask = triu(abs(P.J) > 0, 1);
        [iu, ju] = find(upper_mask);
        n_edges = numel(iu);

        for b = [4, 6]
            [Jq_nom, hq_nom, ~, ~] = quantize_system(P.J, P.h, b);

            for sig_R = tol_levels
                gs_hits = zeros(n_mc, 1);
                vol_exact_hits = zeros(n_mc, 1);
                vol_tol1_hits = zeros(n_mc, 1);
                gap_pct = zeros(n_mc, 1);
                ising_err = zeros(n_mc, 1);

                for r = 1:n_mc
                    % Symmetric resistor/coupling mismatch + local bias mismatch
                    J_pert = Jq_nom;
                    if sig_R > 0
                        eps_edge = sig_R * randn(n_edges, 1);
                        for e = 1:n_edges
                            val_p = Jq_nom(iu(e), ju(e)) * (1.0 + eps_edge(e));
                            J_pert(iu(e), ju(e)) = val_p;
                            J_pert(ju(e), iu(e)) = val_p;
                        end
                        h_pert = hq_nom .* (1.0 + sig_R * randn(N, 1));
                    else
                        h_pert = hq_nom;
                    end

                    phi_init = 0.5 * pi + 0.15 * (2 * rand(N, 1) - 1);
                    phi_end = run_rk4_oim(phi_init, J_pert, h_pert, dt, n_steps, ks_min, ks_max, sigma0);

                    x_bin = double(cos(phi_end) >= 0);
                    s_bin = 2.0 * x_bin - 1.0;

                    vol_curr = sum(x_bin);
                    vol_err = abs(vol_curr - P.v_target);
                    vol_exact_hits(r) = double(vol_err == 0);
                    vol_tol1_hits(r) = double(vol_err <= 1);
                    gs_hits(r) = double(all(s_bin == P.s_opt));

                    E_true_r = -0.5 * (s_bin.' * P.J * s_bin) - P.h.' * s_bin;
                    ising_err(r) = E_true_r - P.ising_E_opt;

                    F_r = eval_cfd_objective(P.c, P.w_perim, P.grid_shape, x_bin);
                    gap_pct(r) = ((F_r - P.milp_F_opt) / max(abs(P.milp_F_opt), 1e-12)) * 100.0;
                end

                P_gs = mean(gs_hits) * 100.0;
                med_gap = median(gap_pct);
                iqr_gap = iqr(gap_pct);
                med_ierr = median(ising_err);
                vol_ex_pct = mean(vol_exact_hits) * 100.0;
                vol_t1_pct = mean(vol_tol1_hits) * 100.0;

                mc_rows(end+1, :) = {P.name, b, sig_R * 100.0, n_mc, P_gs, ...
                    med_gap, iqr_gap, med_ierr, vol_ex_pct, vol_t1_pct}; %#ok<AGROW>

                fprintf('  %-18s %dbit | sigma_R=%4.1f%% | P_gs=%5.1f%% | vol_ex=%5.1f%% | med_gap=%6.2f%%\n', ...
                    P.name, b, sig_R * 100.0, P_gs, vol_ex_pct, med_gap);
            end
        end
    end

    m_headers = {'patch_name','bits','sigma_R_pct','n_runs','P_gs_pct', ...
        'median_cfd_gap_pct','iqr_cfd_gap_pct','median_ising_err', ...
        'vol_exact_pct','vol_tol1_pct'};
    T_mc = cell2table(mc_rows, 'VariableNames', m_headers);
    writetable(T_mc, fullfile(res_dir, 'analog_mismatch_mc.csv'));

    %% 4. Generate 300 DPI Publication Figures (Fig 6 & Fig 7)
    fprintf('\n[4/4] Generating 300 DPI figures (fig6 and fig7)...\n');
    plot_fig6(T_q, lyap_traces, fullfile(fig_dir, 'fig6_lyapunov_quantization_bound.png'));
    plot_fig7(T_s, T_mc, fullfile(fig_dir, 'fig7_shil_stability_tolerance.png'));
    fprintf('=== MATLAB VERIFICATION COMPLETE ===\n');
end

%% ---------------- Helper Functions ----------------

function P = load_patch(name, label, j_path, h_path, meta, c_col_name)
    P.name = name;
    P.label = label;
    P.J = readmatrix(j_path);
    Th = readtable(h_path);
    P.h = Th.h_mu_opt;
    P.c = Th.(c_col_name);
    P.n_spins = meta.n_spins;
    P.v_target = meta.v_target;
    P.w_perim = meta.w_perim;
    P.grid_shape = meta.grid_shape(:).';
    P.ising_E_opt = meta.ising_E_opt;
    P.milp_F_opt = meta.milp_F_opt;
    P.x_opt = double(meta.x_opt_bruteforce(:));
    P.s_opt = double(meta.s_opt(:));
end

function [X, S, vols] = build_state_space(N)
    n_states = 2^N;
    masks = uint32((0:(n_states-1)).');
    X = zeros(n_states, N);
    for bit = 1:N
        X(:, bit) = double(bitget(masks, bit));
    end
    S = 2.0 * X - 1.0;
    vols = sum(X, 2);
end

function F = eval_cfd_objective(c_vec, w_perim, grid_shape, x_vec)
    px = grid_shape(1);
    py = grid_shape(2);
    % Row-major in Python (i = ix * py + iy) -> reshape [py, px]' in MATLAB
    Xg = reshape(x_vec, [py, px]).';
    lin = sum(c_vec(:) .* x_vec(:));
    perim = sum(sum(Xg(1:end-1, :) ~= Xg(2:end, :))) + ...
            sum(sum(Xg(:, 1:end-1) ~= Xg(:, 2:end)));
    F = lin + w_perim * perim;
end

function [Jq, hq, scale_val, qmax] = quantize_system(J, h, bits)
    qmax = 2^(bits - 1) - 1;
    scale_val = max([max(abs(J(:))), max(abs(h(:))), 1e-12]);
    Jq = quantize_arr(J, scale_val, qmax);
    hq = quantize_arr(h, scale_val, qmax);
end

function out = quantize_arr(arr, scale_val, qmax)
    scaled = (arr ./ scale_val) .* qmax;
    q = round(scaled);
    q = max(min(q, qmax), -qmax);
    out = (q ./ qmax) .* scale_val;
end

function dphi = oim_rhs(phi, J, h, K, Ks)
    % phi: N x 1
    % diff_mat(i, j) = phi(i) - phi(j)
    diff_mat = bsxfun(@minus, phi, phi.');
    coup = sum(J .* sin(diff_mat), 2);
    dphi = -K * coup - K * h .* sin(phi) - Ks * sin(2.0 * phi);
end

function E = oim_lyapunov(phi, J, h, K, Ks)
    diff_mat = bsxfun(@minus, phi, phi.');
    E_coup = -0.5 * K * sum(sum(J .* cos(diff_mat)));
    E_field = -K * sum(h .* cos(phi));
    E_shil = -0.5 * Ks * sum(cos(2.0 * phi));
    E = E_coup + E_field + E_shil;
end

function H = compute_oim_hessian(s, J, h, K, Ks)
    N = numel(s);
    S_prod = s * s.';
    H = -K * (J .* S_prod);
    diag_vals = K * sum(J .* S_prod, 2) + K * (h .* s) + 2.0 * Ks;
    H(1:(N+1):end) = diag_vals;
end

function phi = run_rk4_oim(phi0, J, h, dt, steps, ks_min, ks_max, sigma0)
    phi = phi0;
    N = numel(phi);
    sqrt_dt = sqrt(dt);
    anneal_steps = floor(0.75 * steps);
    denom = max(steps - 1, 1);

    for s = 0:(steps - 1)
        f0 = s / denom;
        fm = min((s + 0.5) / denom, 1.0);
        fe = min((s + 1.0) / denom, 1.0);

        ks0 = ks_min + (ks_max - ks_min) * (f0^2);
        ksm = ks_min + (ks_max - ks_min) * (fm^2);
        kse = ks_min + (ks_max - ks_min) * (fe^2);

        k1 = oim_rhs(phi, J, h, 1.0, ks0);
        k2 = oim_rhs(phi + 0.5 * dt * k1, J, h, 1.0, ksm);
        k3 = oim_rhs(phi + 0.5 * dt * k2, J, h, 1.0, ksm);
        k4 = oim_rhs(phi + dt * k3, J, h, 1.0, kse);

        phi = phi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if s < anneal_steps
            sig_t = sigma0 * (1.0 - s / anneal_steps);
            phi = phi + sig_t * sqrt_dt * randn(N, 1);
        end
        phi = mod(phi + pi, 2.0 * pi) - pi;
    end
end

function plot_fig6(T_q, lyap_traces, out_path)
    fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 11.0, 4.6]);
    set(fig, 'PaperPositionMode', 'auto');

    % Left Panel: Quantization Perturbation Bound vs Spectral Gap
    ax1 = subplot(1, 2, 1);
    hold(ax1, 'on');
    set(ax1, 'FontName', 'Times New Roman', 'FontSize', 10, 'Color', 'w', ...
        'YScale', 'log', 'Box', 'on', 'XGrid', 'on', 'YGrid', 'on', ...
        'GridColor', [0.85 0.85 0.85], 'GridLineStyle', '--');

    patch_names = {'patch_8spin', 'patch_16spin', 'patch_16spin_prox'};
    labels = {'8-Spin Pipe Bend', '16-Spin Double Pipe', '16-Spin Proximal'};
    colors = {[0.11, 0.31, 0.45], [0.83, 0.33, 0.00], [0.12, 0.52, 0.29]};
    markers = {'o', 's', '^'};

    for i = 1:3
        sub = T_q(strcmp(T_q.patch_name, patch_names{i}), :);
        plot(ax1, sub.bits, sub.B_worst, '-', 'Color', colors{i}, 'LineWidth', 1.7, ...
            'Marker', markers{i}, 'MarkerFaceColor', colors{i}, 'MarkerSize', 5, ...
            'DisplayName', [labels{i} ' $B_{\mathrm{worst}}(b)$']);
        plot(ax1, sub.bits, sub.max_abs_dE_all, '--', 'Color', colors{i}, 'LineWidth', 1.2, ...
            'Marker', markers{i}, 'MarkerFaceColor', 'w', 'MarkerSize', 4.5, ...
            'DisplayName', [labels{i} ' $\max |\Delta E|$']);
        gap_val = sub.deltaE_gap_vol_strict(1);
        yline(ax1, gap_val, ':', 'Color', colors{i}, 'LineWidth', 1.2, ...
            'DisplayName', sprintf('%s $\\Delta E_{\\mathrm{gap,vol}}=%.3f$', labels{i}, gap_val));
    end

    % Shade 3-bit dead-zone region where J_hat collapses to 0
    yl = [5e-3, 18];
    ylim(ax1, yl);
    xlim(ax1, [1.8, 8.2]);
    patch(ax1, [1.8 3.4 3.4 1.8], [yl(1) yl(1) yl(2) yl(2)], [0.9 0.2 0.2], ...
        'FaceAlpha', 0.08, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    text(ax1, 1.95, 11.2, {'$\hat{J}_{ij}=0$ Collapse', '($b \le 3$)'}, 'Interpreter', 'latex', ...
        'FontSize', 8.2, 'Color', [0.65 0.1 0.1], 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
    xline(ax1, 4.0, '-.', 'Color', [0.2 0.2 0.2], 'LineWidth', 1.0, 'HandleVisibility', 'off');
    text(ax1, 4.22, 11.2, '4-bit Safe Regime', 'FontName', 'Times New Roman', ...
        'FontSize', 8.5, 'Color', [0.15 0.15 0.15], 'FontWeight', 'bold', 'HorizontalAlignment', 'left');

    xlabel(ax1, 'Weight Bit Depth $b$', 'Interpreter', 'latex', 'FontSize', 10);
    ylabel(ax1, 'Hamiltonian Perturbation / Spectral Gap', 'FontName', 'Times New Roman', 'FontSize', 10);
    title(ax1, '(a) Quantization Error Bound vs. Spectral Gap', 'FontName', 'Times New Roman', 'FontSize', 11);
    leg1 = legend(ax1, 'Location', 'southwest', 'FontSize', 7.2, 'Interpreter', 'latex');
    set(leg1, 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8]);

    % Right Panel: ode45 Lyapunov E(t) Monotonic Decrease
    ax2 = subplot(1, 2, 2);
    hold(ax2, 'on');
    set(ax2, 'FontName', 'Times New Roman', 'FontSize', 10, 'Color', 'w', ...
        'Box', 'on', 'XGrid', 'on', 'YGrid', 'on', ...
        'GridColor', [0.85 0.85 0.85], 'GridLineStyle', '--');

    for i = 1:numel(lyap_traces)
        tr = lyap_traces(i);
        plot(ax2, tr.t, tr.E, '-', 'Color', colors{i}, 'LineWidth', 1.8, ...
            'DisplayName', sprintf('%s (single-init ode45, 0 viol.)', labels{i}));
    end
    xlabel(ax2, 'Dimensionless Time $t$', 'Interpreter', 'latex', 'FontSize', 10);
    ylabel(ax2, 'Lyapunov Energy $E(\mathbf{\phi}(t))$', 'Interpreter', 'latex', 'FontSize', 10);
    title(ax2, '(b) \texttt{ode45} Lyapunov Decrease (6-bit, $dE/dt \le 0$)', 'Interpreter', 'latex', 'FontSize', 11);
    xlim(ax2, [0, 15]);
    ylim(ax2, [-11.0, 5.2]);
    leg2 = legend(ax2, 'Location', 'northeast', 'FontSize', 7.8, 'FontName', 'Times New Roman');
    set(leg2, 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8]);

    % Inset for dE/dt <= 0 placed cleanly in open upper-middle-right region above flat E(t) tails
    p2 = get(ax2, 'Position');
    ax_in = axes('Position', [p2(1) + 0.44 * p2(3), p2(2) + 0.43 * p2(4), 0.50 * p2(3), 0.27 * p2(4)], ...
        'Color', 'w', 'Box', 'on');
    hold(ax_in, 'on');
    set(ax_in, 'FontName', 'Times New Roman', 'FontSize', 7.5, 'XGrid', 'on', 'YGrid', 'on', ...
        'GridColor', [0.9 0.9 0.9]);
    for i = 1:numel(lyap_traces)
        tr = lyap_traces(i);
        plot(ax_in, tr.t, tr.dEdt, '-', 'Color', colors{i}, 'LineWidth', 1.1);
    end
    yline(ax_in, 0, '--k', 'LineWidth', 0.8);
    xlim(ax_in, [0, 6]);
    xlabel(ax_in, '$t$', 'Interpreter', 'latex', 'FontSize', 8);
    ylabel(ax_in, '$dE/dt$', 'Interpreter', 'latex', 'FontSize', 8);
    title(ax_in, '$\dot{E} = -\sum \dot{\phi}_i^2 \le 0$', 'Interpreter', 'latex', 'FontSize', 8);

    print(fig, out_path, '-dpng', '-r300');
    close(fig);
end

function plot_fig7(T_s, T_mc, out_path)
    fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 11.0, 4.6]);
    set(fig, 'PaperPositionMode', 'auto');

    patch_names = {'patch_8spin', 'patch_16spin', 'patch_16spin_prox'};
    labels = {'8-Spin Pipe Bend', '16-Spin Double Pipe', '16-Spin Proximal'};
    colors = {[0.11, 0.31, 0.45], [0.83, 0.33, 0.00], [0.12, 0.52, 0.29]};

    % Left Panel: SHIL Stability Region (lambda_min(H) vs Ks/K)
    ax1 = subplot(1, 2, 1);
    hold(ax1, 'on');
    set(ax1, 'FontName', 'Times New Roman', 'FontSize', 10, 'Color', 'w', ...
        'Box', 'on', 'XGrid', 'on', 'YGrid', 'on', ...
        'GridColor', [0.85 0.85 0.85], 'GridLineStyle', '--');

    for i = 1:3
        sub4 = T_s(strcmp(T_s.patch_name, patch_names{i}) & (T_s.bits == 4), :);
        sub6 = T_s(strcmp(T_s.patch_name, patch_names{i}) & (T_s.bits == 6), :);
        plot(ax1, sub6.Ks_over_K, sub6.lambda_min_gs, '-', 'Color', colors{i}, 'LineWidth', 1.8, ...
            'DisplayName', sprintf('%s 6-bit (crit=%.3f)', labels{i}, sub6.Ks_over_K_crit_gs(1)));
        plot(ax1, sub4.Ks_over_K, sub4.lambda_min_gs, '--', 'Color', colors{i}, 'LineWidth', 1.3, ...
            'DisplayName', sprintf('%s 4-bit (crit=%.3f)', labels{i}, sub4.Ks_over_K_crit_gs(1)));
    end
    yline(ax1, 0, '-k', 'LineWidth', 1.0, 'HandleVisibility', 'off');
    xlim(ax1, [0, 1.5]);
    xlabel(ax1, 'SHIL Injection Ratio $K_s / K$', 'Interpreter', 'latex', 'FontSize', 10);
    ylabel(ax1, 'Minimum Hessian Eigenvalue $\lambda_{\min}(H)$', 'Interpreter', 'latex', 'FontSize', 10);
    title(ax1, '(a) SHIL Phase-Locking Stability Boundary', 'FontName', 'Times New Roman', 'FontSize', 11);
    leg1 = legend(ax1, 'Location', 'southeast', 'FontSize', 7.5, 'FontName', 'Times New Roman');
    set(leg1, 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8]);

    % Right Panel: Monte Carlo Component Tolerance vs P_gs
    ax2 = subplot(1, 2, 2);
    hold(ax2, 'on');
    set(ax2, 'FontName', 'Times New Roman', 'FontSize', 10, 'Color', 'w', ...
        'Box', 'on', 'XGrid', 'on', 'YGrid', 'on', ...
        'GridColor', [0.85 0.85 0.85], 'GridLineStyle', '--');

    for i = 1:3
        m4 = T_mc(strcmp(T_mc.patch_name, patch_names{i}) & (T_mc.bits == 4), :);
        m6 = T_mc(strcmp(T_mc.patch_name, patch_names{i}) & (T_mc.bits == 6), :);
        plot(ax2, m6.sigma_R_pct, m6.P_gs_pct, '-o', 'Color', colors{i}, 'LineWidth', 1.8, ...
            'MarkerFaceColor', colors{i}, 'MarkerSize', 5, ...
            'DisplayName', [labels{i} ' 6-bit']);
        plot(ax2, m4.sigma_R_pct, m4.P_gs_pct, '--s', 'Color', colors{i}, 'LineWidth', 1.3, ...
            'MarkerFaceColor', 'w', 'MarkerSize', 4.5, ...
            'DisplayName', [labels{i} ' 4-bit']);
    end
    ylim(ax2, [0, 105]);
    xlim(ax2, [0, 10]);
    xlabel(ax2, 'Component Tolerance $\sigma_R$ (\%)', 'Interpreter', 'latex', 'FontSize', 10);
    ylabel(ax2, 'Ground-State Success Probability $P_{\mathrm{gs}}$ (\%)', 'Interpreter', 'latex', 'FontSize', 10);
    title(ax2, '(b) Analog Mismatch Robustness ($N_{\mathrm{MC}}=200$)', 'Interpreter', 'latex', 'FontSize', 11);
    leg2 = legend(ax2, 'Location', 'southwest', 'FontSize', 7.5, 'FontName', 'Times New Roman');
    set(leg2, 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8]);

    print(fig, out_path, '-dpng', '-r300');
    close(fig);
end
