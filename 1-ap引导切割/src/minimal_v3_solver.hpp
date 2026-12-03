#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ap_patch_init.hpp"
#include "nwfsp_instance.hpp"
#include "reducer.hpp"

namespace sahid {

// =============================================================================
// Minimal Version v3: Dual-Guided Block Restructuring
//
// Strictly three mathematical operations in a clean feedback loop:
//   1. Dual Reduction            : Compute feasible global AP duals (u, v)
//   2. Decomposition             : ExpMedian residual cutting with cap M_max
//   3. Assignment Reconstruction : Warm-start lazy compressed AP
//                                  + necessary Karp Patching + simple RRT
//
// Deliberately excluded (for methodological clarity):
//   - No Level-1 pre-AP gate
//   - No standalone Level-2 gate module (only basic bound check before patching)
//   - No multi-stage adaptive cut expansion
//   - No incremental split AP update
//   - No dual-partner coupled cutting
//   - No node/block local search or Held-Karp windows
// =============================================================================

enum class V3InitMode {
    Random,   // Uniform random permutation (default for unbiased evaluation)
    ApPatch   // Global AP primal + Karp patching
};

struct MinimalV3Config {
    // Termination & reproducibility
    int max_iterations = 50000000;
    double time_limit_sec = 60.0;
    uint64_t seed = 42;

    // Stage 1: Global Dual Reduction & Initialization
    ReducerConfig reducer;
    V3InitMode init_mode = V3InitMode::Random;

    // Stage 2: Decomposition (ExpMedian + bounded block count M_max)
    double p_min = 0.05;               // Base cut prob for r_e == 0 edges
    double p_max = 0.92;               // Asymptotic cut prob for large r_e > 0 edges
    double p_min_stag = 0.15;          // Slightly higher r_e == 0 cut prob during stagnation
    double tau_stag_scale = 0.75;      // Mild temperature cooling during stagnation
    int max_cuts = 280;                // Upper bound M_max on block count (0 = unbounded)

    // Stage 3: Simple RRT Acceptance
    int stagnation_k = 10;             // Non-improving iterations before RRT escape
    double rrt_delta = 0.0005;         // Accept C_new <= (1 + rrt_delta) * C_best in stagnation

    // Diagnostics & verification
    bool enable_profile = false;
    bool verbose = false;
    bool verify_final = true;
};

struct V3TracePoint {
    int iter = 0;
    double time_sec = 0.0;
    int64_t best_cost = 0;
    int M = 0;
    int nz_edges = 0;
};

struct MinimalV3Stats {
    int64_t ap_solves = 0;
    int64_t single_cycle_hits = 0;
    int64_t multi_cycle_count = 0;
    int64_t basic_bound_skips = 0;     // Non-stagnation multi-cycle AP with L_B >= curr_cost (skip patch)
    int64_t patch_calls = 0;
    uint64_t patch_pair_evals = 0;
    int64_t single_cycle_imp = 0;
    int64_t multi_cycle_imp = 0;
    int64_t best_imp_single_cycle = 0;
    int64_t best_imp_multi_cycle = 0;
    int64_t ap_total_rows = 0;
    int64_t ap_tight_matched_rows = 0;
    int64_t ap_dijkstra_augments = 0;
    int64_t matrix_rows_built = 0;
    int64_t matrix_rows_possible = 0;
    double sum_M = 0.0;
    double sum_cycles = 0.0;
    double sum_zero_rc_ratio = 0.0;
    double t_cut_pack_ms = 0.0;
    double t_build_matrix_ms = 0.0;
    double t_dual_inherit_ms = 0.0;
    double t_tight_match_ms = 0.0;
    double t_row_tighten_ms = 0.0;
    double t_ap_augment_ms = 0.0;
    double t_patching_ms = 0.0;
    double t_materialize_ms = 0.0;
    double t_search_loop_ms = 0.0;
};

struct MinimalV3Result {
    std::vector<int> best_permutation;
    std::vector<int> best_cycle;
    int64_t best_makespan = 0;
    int64_t init_makespan = 0;
    int64_t dual_lower_bound_int = 0;
    int dual_matched_rows = 0;
    double gap_percent = 0.0;
    bool proven_optimal = false;
    bool verified_exact = false;

    int iterations_run = 0;
    int best_improvements = 0;
    int curr_improvements = 0;
    int rrt_accepts = 0;

    std::string reducer_method;
    std::string init_method;
    double dual_reduce_ms = 0.0;
    double init_construct_ms = 0.0;
    double total_time_sec = 0.0;

    MinimalV3Stats stats;
    std::vector<V3TracePoint> best_trace;
};

class MinimalV3Solver {
public:
    explicit MinimalV3Solver(MinimalV3Config cfg = MinimalV3Config{}) : cfg_(std::move(cfg)) {}

    MinimalV3Result solve(const NwfspInstance& inst) const {
        const auto t_start = std::chrono::steady_clock::now();
        MinimalV3Result res;
        res.init_method = (cfg_.init_mode == V3InitMode::ApPatch) ? "ap_patch" : "random";

        const int N = inst.num_jobs;
        const int L = inst.num_nodes();

        if (N <= 1) {
            res.best_cycle = (N == 0) ? std::vector<int>{0} : std::vector<int>{0, 1};
            res.best_permutation = (N == 0) ? std::vector<int>{} : std::vector<int>{1};
            res.best_makespan = (N == 0) ? 0 : inst.evaluate_permutation(res.best_permutation);
            res.init_makespan = res.best_makespan;
            res.dual_lower_bound_int = res.best_makespan;
            res.proven_optimal = true;
            res.verified_exact = true;
            return res;
        }

        std::mt19937_64 rng(cfg_.seed);
        auto elapsed_sec = [&]() -> double {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        };

        // =====================================================================
        // Stage 1: Global Dual Reduction -> feasible integer potentials (u, v)
        // =====================================================================
        ReducerConfig rcfg = cfg_.reducer;
        rcfg.materialize_r = false;  // Never allocate dense O(N^2) double reduced-cost matrix
        if (cfg_.time_limit_sec > 0.0) {
            rcfg.max_wall_ms = cfg_.time_limit_sec * 1000.0 + 250.0;
        }
        ReducerResult global_red = reduce_matrix(inst.c_raw.data(), L, rcfg, /*is_global=*/true);
        const std::vector<int64_t>& u_glob = global_red.u_int;
        const std::vector<int64_t>& v_glob = global_red.v_int;

        res.reducer_method = global_red.method_used;
        res.dual_reduce_ms = global_red.elapsed_ms;
        res.dual_lower_bound_int = global_red.lower_bound_int;
        res.dual_matched_rows = global_red.matched_rows;

        // =====================================================================
        // Initial Feasible Hamiltonian Cycle T_curr
        // =====================================================================
        const auto t_init0 = std::chrono::steady_clock::now();
        std::vector<int> T_curr(L);
        int64_t curr_cost = 0;

        if (cfg_.init_mode == V3InitMode::ApPatch) {
            std::vector<int> init_assign;
            if (global_red.is_exact_ap && static_cast<int>(global_red.assignment.size()) == L) {
                init_assign = global_red.assignment;
            } else {
                ReducerConfig exact_cfg = cfg_.reducer;
                exact_cfg.mode = ReducerMode::Hybrid;
                exact_cfg.materialize_r = false;
                auto exact_ap = reduce_matrix(inst.c_raw.data(), L, exact_cfg, true);
                init_assign = std::move(exact_ap.assignment);
            }
            PatchInitResult patched = patch_cycles_karp(inst.c_raw.data(), L, init_assign);
            T_curr = std::move(patched.cycle);
            curr_cost = patched.patched_cost;
        } else {
            for (int i = 0; i < L; ++i) T_curr[i] = i;
            std::shuffle(T_curr.begin() + 1, T_curr.end(), rng);
            curr_cost = inst.evaluate_cycle(T_curr);
        }

        res.init_construct_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_init0).count();
        res.init_makespan = curr_cost;

        std::vector<int> T_best = T_curr;
        int64_t best_cost = curr_cost;
        int stagnation_rounds = 0;

        const int64_t* c_raw_p = inst.c_raw.data();
        auto count_pos_edges = [&](const std::vector<int>& cyc) -> int {
            int cnt = 0;
            for (int i = 0; i < L; ++i) {
                const int u = cyc[i];
                const int w = cyc[(i + 1 == L) ? 0 : (i + 1)];
                if (c_raw_p[static_cast<size_t>(u) * L + w] - u_glob[u] - v_glob[w] > 0) ++cnt;
            }
            return cnt;
        };

        const int init_nz = count_pos_edges(T_best);
        res.best_trace.push_back({0, elapsed_sec(), best_cost, L, init_nz});
        if (init_nz == 0 || best_cost <= res.dual_lower_bound_int) {
            res.proven_optimal = true;
        }

        // =====================================================================
        // Stage 2 & 3: Decomposition -> Assignment Reconstruction Loop
        // =====================================================================
        const bool prof = cfg_.enable_profile;
        const bool has_time_limit = (cfg_.time_limit_sec > 0.0);
        const auto solver_deadline =
            t_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                          std::chrono::duration<double>(cfg_.time_limit_sec + 0.15));
        const auto* deadline_ptr = has_time_limit ? &solver_deadline : nullptr;

        // Reusable per-tour caches (updated only when T_curr changes)
        std::vector<int64_t> tour_edge_cost(L, 0);
        std::vector<int64_t> tour_edge_rc(L, 0);
        std::vector<int64_t> pos_rc_buf;
        pos_rc_buf.reserve(L);
        std::vector<double> cut_prob(L, 0.0);
        double median_pos = 1.0;
        int pos_count = 0;
        uint64_t tour_ver = 1;
        uint64_t cached_tour_ver = 0;
        uint64_t cached_prob_ver = 0;
        bool cached_prob_stag = false;

        // Reusable decomposition & compressed AP buffers (zero per-iter heap allocations)
        std::vector<int> cut_pos, pos_cuts, zero_cuts;
        cut_pos.reserve(L);
        pos_cuts.reserve(L);
        zero_cuts.reserve(L);
        std::vector<int> seg_start, seg_end, heads, tails, blk_cyc, T_new;
        std::vector<int64_t> c_virt;
        CompressedAPWorkspace ap_ws;
        ap_ws.profile_timing = prof;
        std::uniform_real_distribution<double> uni01(0.0, 1.0);

        const auto t_loop0 = std::chrono::steady_clock::now();

        for (int iter = 1; iter <= cfg_.max_iterations && !res.proven_optimal; ++iter) {
            if (has_time_limit && elapsed_sec() >= cfg_.time_limit_sec) break;
            bool iter_timed_out = false;
            res.iterations_run = iter;

            // -----------------------------------------------------------------
            // Stage 2: ExpMedian Residual Decomposition (with cap M_max)
            // -----------------------------------------------------------------
            const auto t_c0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            if (cached_tour_ver != tour_ver) {
                pos_rc_buf.clear();
                for (int i = 0; i < L; ++i) {
                    const int u = T_curr[i];
                    const int w = T_curr[(i + 1 == L) ? 0 : (i + 1)];
                    const int64_t ce = c_raw_p[static_cast<size_t>(u) * L + w];
                    const int64_t re = ce - u_glob[u] - v_glob[w];
                    tour_edge_cost[i] = ce;
                    tour_edge_rc[i] = re;
                    if (re > 0) pos_rc_buf.push_back(re);
                }
                pos_count = static_cast<int>(pos_rc_buf.size());
                median_pos = 1.0;
                if (!pos_rc_buf.empty()) {
                    const size_t npos = pos_rc_buf.size();
                    const size_t mid = npos / 2;
                    std::nth_element(pos_rc_buf.begin(), pos_rc_buf.begin() + mid, pos_rc_buf.end());
                    median_pos = static_cast<double>(pos_rc_buf[mid]);
                    if (npos % 2 == 0) {
                        const int64_t lmax = *std::max_element(pos_rc_buf.begin(), pos_rc_buf.begin() + mid);
                        median_pos = 0.5 * (static_cast<double>(lmax) + median_pos);
                    }
                    if (median_pos < 1e-9) median_pos = 1e-9;
                }
                cached_tour_ver = tour_ver;
            }

            if (pos_count == 0 || curr_cost <= res.dual_lower_bound_int) {
                if (curr_cost < best_cost) {
                    T_best = T_curr;
                    best_cost = curr_cost;
                }
                res.proven_optimal = true;
                res.best_trace.push_back({iter, elapsed_sec(), best_cost, 0, 0});
                break;
            }

            res.stats.sum_zero_rc_ratio += static_cast<double>(L - pos_count) / static_cast<double>(L);
            const bool in_stagnation = (stagnation_rounds >= cfg_.stagnation_k);

            // Recompute ExpMedian probabilities only when tour or stagnation state changes
            if (cached_prob_ver != tour_ver || cached_prob_stag != in_stagnation) {
                const double p_min_eff = in_stagnation ? cfg_.p_min_stag : cfg_.p_min;
                const double p_max_eff = std::max(p_min_eff, cfg_.p_max);
                const double span = p_max_eff - p_min_eff;
                const double inv_tau = 1.0 / std::max(1e-9, median_pos * (in_stagnation ? cfg_.tau_stag_scale : 1.0));
                for (int i = 0; i < L; ++i) {
                    if (tour_edge_rc[i] <= 0) {
                        cut_prob[i] = p_min_eff;
                    } else {
                        cut_prob[i] = p_min_eff + span * (1.0 - std::exp(-static_cast<double>(tour_edge_rc[i]) * inv_tau));
                    }
                }
                cached_prob_ver = tour_ver;
                cached_prob_stag = in_stagnation;
            }

            // Sample cut edges S and enforce simple stratified cap M_max (no partner coupling!)
            cut_pos.clear();
            pos_cuts.clear();
            zero_cuts.clear();
            for (int i = 0; i < L; ++i) {
                if (uni01(rng) < cut_prob[i]) {
                    if (cfg_.max_cuts > 0) {
                        if (tour_edge_rc[i] > 0) pos_cuts.push_back(i);
                        else zero_cuts.push_back(i);
                    } else {
                        cut_pos.push_back(i);
                    }
                }
            }

            if (cfg_.max_cuts > 0) {
                const int n_pos = static_cast<int>(pos_cuts.size());
                const int n_zero = static_cast<int>(zero_cuts.size());
                if (n_pos + n_zero <= cfg_.max_cuts) {
                    cut_pos.insert(cut_pos.end(), pos_cuts.begin(), pos_cuts.end());
                    cut_pos.insert(cut_pos.end(), zero_cuts.begin(), zero_cuts.end());
                } else {
                    const int target_zero = (n_zero > 0) ? std::min(n_zero, std::max(1, cfg_.max_cuts / 4)) : 0;
                    const int take_pos = std::min(n_pos, cfg_.max_cuts - target_zero);
                    const int take_zero = std::min(n_zero, cfg_.max_cuts - take_pos);
                    for (int k = 0; k < take_pos; ++k) {
                        const int j = k + static_cast<int>(rng() % static_cast<uint64_t>(n_pos - k));
                        std::swap(pos_cuts[k], pos_cuts[j]);
                        cut_pos.push_back(pos_cuts[k]);
                    }
                    for (int k = 0; k < take_zero; ++k) {
                        const int j = k + static_cast<int>(rng() % static_cast<uint64_t>(n_zero - k));
                        std::swap(zero_cuts[k], zero_cuts[j]);
                        cut_pos.push_back(zero_cuts[k]);
                    }
                }
            }

            // Ensure at least 3 cuts for a non-trivial compressed ATSP
            const int min_cuts = std::min(L, 3);
            if (static_cast<int>(cut_pos.size()) < min_cuts) {
                std::vector<uint8_t> chosen(L, 0);
                for (int idx : cut_pos) chosen[idx] = 1;
                for (int i = 0; i < L && static_cast<int>(cut_pos.size()) < min_cuts; ++i) {
                    if (!chosen[i] && tour_edge_rc[i] > 0) {
                        chosen[i] = 1;
                        cut_pos.push_back(i);
                    }
                }
                for (int i = 0; i < L && static_cast<int>(cut_pos.size()) < min_cuts; ++i) {
                    if (!chosen[i]) {
                        chosen[i] = 1;
                        cut_pos.push_back(i);
                    }
                }
            }
            if (!std::is_sorted(cut_pos.begin(), cut_pos.end())) {
                std::sort(cut_pos.begin(), cut_pos.end());
            }

            // O(M) zero-allocation block extraction (heads, tails, exact internal cost sum)
            const int M = static_cast<int>(cut_pos.size());
            seg_start.resize(M);
            seg_end.resize(M);
            heads.resize(M);
            tails.resize(M);
            int64_t cut_cost_sum = 0;
            for (int a = 0; a < M; ++a) {
                const int cpos = cut_pos[a];
                const int nxt_cpos = cut_pos[(a + 1 == M) ? 0 : (a + 1)];
                const int s = (cpos + 1 == L) ? 0 : (cpos + 1);
                seg_start[a] = s;
                seg_end[a] = nxt_cpos;
                heads[a] = T_curr[s];
                tails[a] = T_curr[nxt_cpos];
                cut_cost_sum += tour_edge_cost[cpos];
            }
            const int64_t sum_internal = curr_cost - cut_cost_sum;
            res.stats.sum_M += static_cast<double>(M);

            if (prof) {
                res.stats.t_cut_pack_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
            }

            // -----------------------------------------------------------------
            // Stage 3: Assignment Reconstruction (Warm-Start Lazy Compressed AP
            //          + Necessary Karp Patching + Simple RRT Acceptance)
            // -----------------------------------------------------------------
            const int64_t lb_ap = solve_compressed_ap_warmstart_lazy(
                c_raw_p, L, M, heads, tails, u_glob, v_glob,
                c_virt, ap_ws, deadline_ptr, &iter_timed_out);
            ++res.stats.ap_solves;
            if (iter_timed_out) {
                --res.iterations_run;
                break;
            }

            const int64_t L_B = sum_internal + lb_ap;

            // O(M) check: is optimal compressed assignment already a single Hamiltonian cycle?
            blk_cyc.resize(M);
            int cyc_len = 0;
            int cur_v = 0;
            do {
                blk_cyc[cyc_len++] = cur_v;
                cur_v = ap_ws.row_to_col[cur_v];
            } while (cur_v != 0 && cyc_len < M);
            const bool is_single_cycle = (cyc_len == M && cur_v == 0);

            int64_t new_cost = 0;
            if (is_single_cycle) {
                // Exact optimal tour in Omega(B) achieved directly — zero patching needed!
                ++res.stats.single_cycle_hits;
                res.stats.sum_cycles += 1.0;
                new_cost = L_B;
                if (new_cost < curr_cost) ++res.stats.single_cycle_imp;
            } else {
                ++res.stats.multi_cycle_count;
                // Basic bound check: when seeking strict improvement, if L_B >= curr_cost
                // then no Hamiltonian patching of this AP can improve curr_cost -> skip patching.
                if (!in_stagnation && L_B >= curr_cost) {
                    ++res.stats.basic_bound_skips;
                    ++stagnation_rounds;
                    continue;
                }

                // Patch disjoint subcycles into a single block tour via Karp Patching
                ++res.stats.patch_calls;
                const int rtk = in_stagnation ? (1 + (stagnation_rounds % 4)) : 1;
                const auto tp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                uint64_t extra_rows = 0;
                double extra_mat_ms = 0.0;
                PatchInitResult patched = patch_cycles_karp_fast(
                    c_raw_p, L, heads, tails, c_virt.data(), ap_ws.row_built.data(),
                    M, ap_ws.row_to_col, rtk, &rng, deadline_ptr, &iter_timed_out,
                    &extra_rows, prof ? &extra_mat_ms : nullptr);
                ap_ws.stats.rows_materialized += static_cast<int64_t>(extra_rows);
                ap_ws.stats.t_lazy_row_build_ms += extra_mat_ms;
                if (prof) {
                    const double wall_p =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                    res.stats.t_patching_ms += std::max(0.0, wall_p - extra_mat_ms);
                }
                res.stats.patch_pair_evals += patched.pair_evals;
                if (iter_timed_out) {
                    --res.iterations_run;
                    break;
                }

                res.stats.sum_cycles += static_cast<double>(patched.initial_cycles);
                new_cost = sum_internal + patched.patched_cost;
                if (new_cost < curr_cost) ++res.stats.multi_cycle_imp;
                blk_cyc = std::move(patched.cycle);
            }

            // Lazy O(N) tour materialization — only called when the candidate is accepted!
            auto materialize_tour = [&]() {
                const auto tm0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                T_new.clear();
                T_new.reserve(L);
                for (int sid : blk_cyc) {
                    int idx = seg_start[sid];
                    const int end_idx = seg_end[sid];
                    while (true) {
                        T_new.push_back(T_curr[idx]);
                        if (idx == end_idx) break;
                        idx = (idx + 1 == L) ? 0 : (idx + 1);
                    }
                }
                auto it0 = std::find(T_new.begin(), T_new.end(), 0);
                if (it0 == T_new.end()) {
                    throw std::runtime_error("MinimalV3Solver: materialized cycle missing dummy node 0");
                }
                std::rotate(T_new.begin(), it0, T_new.end());
                if (prof) {
                    res.stats.t_materialize_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
                }
            };

            // Simple Dual-Solution Greedy + Tight RRT Acceptance
            if (new_cost < best_cost) {
                materialize_tour();
                T_best = T_new;
                best_cost = new_cost;
                T_curr = std::move(T_new);
                curr_cost = new_cost;
                ++tour_ver;
                stagnation_rounds = 0;
                ++res.best_improvements;
                if (is_single_cycle) ++res.stats.best_imp_single_cycle;
                else ++res.stats.best_imp_multi_cycle;

                const int nz_now = count_pos_edges(T_best);
                res.best_trace.push_back({iter, elapsed_sec(), best_cost, M, nz_now});
                if (nz_now == 0 || best_cost <= res.dual_lower_bound_int) {
                    res.proven_optimal = true;
                }
                if (cfg_.verbose) {
                    std::cout << "[Iter " << std::setw(6) << iter << "] t="
                              << std::fixed << std::setprecision(2) << elapsed_sec()
                              << "s best=" << best_cost << " M=" << M
                              << " 1cyc=" << (is_single_cycle ? 1 : 0) << "\n";
                }
            } else if (!in_stagnation) {
                if (new_cost < curr_cost) {
                    materialize_tour();
                    T_curr = std::move(T_new);
                    curr_cost = new_cost;
                    ++tour_ver;
                    ++res.curr_improvements;
                }
                ++stagnation_rounds;
            } else {
                const double rrt_limit = (1.0 + cfg_.rrt_delta) * static_cast<double>(best_cost);
                if (static_cast<double>(new_cost) <= rrt_limit + 1e-9) {
                    materialize_tour();
                    if (T_new != T_curr) {
                        T_curr = std::move(T_new);
                        curr_cost = new_cost;
                        ++tour_ver;
                        stagnation_rounds = 0;
                        ++res.rrt_accepts;
                    } else {
                        ++stagnation_rounds;
                    }
                } else {
                    ++stagnation_rounds;
                }
            }
        }

        // Collect profiling stats
        res.stats.t_search_loop_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_loop0).count();
        res.stats.ap_total_rows = ap_ws.stats.total_rows;
        res.stats.ap_tight_matched_rows = ap_ws.stats.tight_matched_rows;
        res.stats.ap_dijkstra_augments = ap_ws.stats.dijkstra_augments;
        res.stats.matrix_rows_built = ap_ws.stats.rows_materialized;
        res.stats.matrix_rows_possible = ap_ws.stats.rows_possible;
        res.stats.t_build_matrix_ms = ap_ws.stats.t_lazy_row_build_ms;
        res.stats.t_dual_inherit_ms = ap_ws.stats.t_dual_inherit_ms;
        res.stats.t_tight_match_ms = ap_ws.stats.t_tight_match_ms;
        res.stats.t_row_tighten_ms = ap_ws.stats.t_row_tighten_ms;
        res.stats.t_ap_augment_ms = ap_ws.stats.t_augment_ms;

        // Finalize & independently verify exact NWFSP makespan
        res.best_cycle = std::move(T_best);
        res.best_permutation = inst.cycle_to_permutation(res.best_cycle);
        res.best_makespan = best_cost;
        res.gap_percent = (res.dual_lower_bound_int > 0)
                              ? (100.0 * static_cast<double>(best_cost - res.dual_lower_bound_int) /
                                 static_cast<double>(res.dual_lower_bound_int))
                              : 0.0;
        res.total_time_sec = elapsed_sec();

        if (cfg_.verify_final) {
            const int64_t sim_cmax = inst.simulate_makespan_exact(res.best_permutation);
            if (sim_cmax != best_cost) {
                throw std::runtime_error(
                    "MinimalV3Solver: ATSP cost (" + std::to_string(best_cost) +
                    ") != exact simulated NWFSP makespan (" + std::to_string(sim_cmax) + ")");
            }
            res.verified_exact = true;
        }
        return res;
    }

private:
    MinimalV3Config cfg_;
};

}  // namespace sahid
