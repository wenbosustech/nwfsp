#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nwfsp_instance.hpp"

namespace sahid {

constexpr double INF_REDUCED = 1e30;

enum class ReducerMode {
    Hybrid,          // Scale-Adaptive Hybrid Reducer (default)
    ExactDense,      // Full Exact Dense AP (Hodge + JV-ARR + Dense Dijkstra)
    ExactClassic,    // Full Classic Exact Dense AP (SimpleRC + JV-ARR + Dense Dijkstra)
    SparseAP,        // Hodge + SparseAP + Iterative Pricing (exact)
    SparseRepair,    // Method 4: Hodge + 1-Pass Sparse AP + O(N^2) Global Dual Repair (approx)
    TimedHungarian,  // Method 3: Hodge + Time-Budgeted Primal-Dual Hungarian (anytime feasible dual)
    HodgeRC,         // Method 2: O(N^2) Integer Hodge Feasible Dual
    SimpleRC         // Method 1: O(N^2) Simple Row-Column Reduction
};

struct ReducerConfig {
    ReducerMode mode = ReducerMode::Hybrid;
    int m_th_global = 5000;          // Global R: exact (Dense/SparseAP) up to this size, else HodgeRC
    int m_th_recon = 1000;           // Layer/reconstruction R^(l): exact below this size, else HodgeRC
    int dense_switch_th = 350;       // Use Dense AP below this size, SparseAP above it
    int sparse_k_row = 36;           // Initial top-K outgoing edges per row for SparseAP / SparseRepair
    int sparse_k_col = 8;            // Initial top-K incoming edges per col for SparseAP / SparseRepair
    double dual_budget_ms = 10.0;    // Time budget (ms) for TimedHungarian mode
    double dual_extra_ms = 0.0;      // If > 0, Hungarian budget (ms) measured AFTER Phase-1 Hodge/SimpleRC
    double max_wall_ms = 0.0;        // Hard wall-clock cap (ms) for Exact/Sparse global reducers (0 = unlimited)
    bool timed_use_arr = true;       // Use JV-ARR warm pass in TimedHungarian (false = pure SAP steps)
    bool timed_use_hodge = true;     // Start TimedHungarian from Hodge duals (false = SimpleRC)
    bool materialize_r = true;       // Materialize dense M x M double R (false saves O(M^2) time/RAM)
};

struct ReducerResult {
    int M = 0;
    std::vector<double> R;          // Flat M x M non-negative reduced cost matrix (optional when lazy)
    std::vector<double> u;          // Row dual potentials
    std::vector<double> v;          // Col dual potentials
    std::vector<double> u0_l2;      // Unshifted L2 Hodge row potentials (populated in reduce_hodge_rc)
    std::vector<double> v0_l2;      // Unshifted L2 Hodge col potentials (populated in reduce_hodge_rc)
    std::vector<int64_t> u_int;     // Dual-feasible integer row potentials u_i + v_j <= C_{ij}
    std::vector<int64_t> v_int;     // Dual-feasible integer col potentials
    std::vector<int> assignment;    // Primal assignment row_to_col (full when exact, partial when approx)
    std::vector<int> best_succ;     // Best tight/min-rc outgoing partner per row (for partner-coupled cutting)
    int matched_rows = 0;           // Number of matched primal rows in [0..M]
    int64_t lower_bound_int = 0;    // Integer dual lower bound L(u, v) = sum(u_int) + sum(v_int)
    double lower_bound = 0.0;       // Valid lower bound: sum(u) + sum(v) <= LB_AP <= C(T*)
    bool is_exact_ap = false;       // True if proven globally optimal AP
    std::string method_used;
    double elapsed_ms = 0.0;

    inline double at(int i, int j) const {
        return R[static_cast<size_t>(i) * M + j];
    }

    inline double edge_rc(const int64_t* C, int i, int j) const {
        if (i == j) return INF_REDUCED;
        if (!u_int.empty()) {
            return static_cast<double>(
                C[static_cast<size_t>(i) * M + j] - u_int[i] - v_int[j]);
        }
        if (!R.empty()) {
            return R[static_cast<size_t>(i) * M + j];
        }
        return static_cast<double>(C[static_cast<size_t>(i) * M + j]) - u[i] - v[j];
    }
};

// Reusable scratchpad for fast exact AP evaluation on compressed virtual-task matrices D_B.
// Warm-starts directly from global AP duals (u_glob_int, v_glob_int) and matches all
// zero-global-RC cyclic edges in O(M), so only the small set of positive-RC cut rows need
// Dijkstra augmentation. Materializing double R_B is deferred until the decomposition is accepted.
struct CompressedAPStats {
    int64_t calls = 0;
    int64_t total_rows = 0;
    int64_t tight_matched_rows = 0;
    int64_t greedy_matched_rows = 0;
    int64_t dijkstra_augments = 0;
    int64_t rows_materialized = 0;
    int64_t rows_possible = 0;
    int64_t inc_split_calls = 0;
    int64_t inc_split_reused_rows = 0;
    int64_t inc_split_augments = 0;
    double t_dual_inherit_ms = 0.0;
    double t_tight_match_ms = 0.0;
    double t_row_tighten_ms = 0.0;
    double t_augment_ms = 0.0;
    double t_lazy_row_build_ms = 0.0;
};

struct CompressedAPWorkspace {
    std::vector<int64_t> u;
    std::vector<int64_t> v;
    std::vector<int> row_to_col;
    std::vector<int> col_to_row;
    std::vector<int64_t> dist;
    std::vector<int> pred;
    std::vector<uint8_t> visited;
    std::vector<int> visited_cols;
    std::vector<int> collist;
    std::vector<double> R_buf;
    // Optional lazy row-on-demand cache for compressed matrix D_B
    std::vector<uint8_t> row_built;
    bool profile_timing = false;
    CompressedAPStats stats;
};

namespace detail {

// Compute continuous exact L2 bipartite Hodge potentials (u0, v0) minimizing
// sum_{i != j} (C[i,j] - u_i - v_j)^2 in O(M^2).
inline void compute_hodge_l2_potentials(
    const int64_t* C, int M, std::vector<double>& u0, std::vector<double>& v0) {
    u0.assign(M, 0.0);
    v0.assign(M, 0.0);
    if (M <= 2) return;

    std::vector<long double> row_sum(M, 0.0L);
    std::vector<long double> col_sum(M, 0.0L);
    long double total_sum = 0.0L;

    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        long double rs = 0.0L;
        for (int j = 0; j < M; ++j) {
            if (j == i) continue;
            long double val = static_cast<long double>(crow[j]);
            rs += val;
            col_sum[j] += val;
        }
        row_sum[i] = rs;
        total_sum += rs;
    }

    const long double Md = static_cast<long double>(M);
    const long double mu = total_sum / (Md * (Md - 1.0L));
    const long double denom = Md * (Md - 2.0L);
    const long double shift = (Md * mu) / (2.0L * (Md - 2.0L));

    for (int i = 0; i < M; ++i) {
        u0[i] = static_cast<double>(((Md - 1.0L) * row_sum[i] + col_sum[i]) / denom - shift);
        v0[i] = static_cast<double>(((Md - 1.0L) * col_sum[i] + row_sum[i]) / denom - shift);
    }
}

// Compute exact integer dual-feasible warm-start potentials (u, v) from precomputed L2 Hodge (u0_d, v0_d).
inline void compute_integer_hodge_duals_from_u0(
    const int64_t* C,
    int M,
    const std::vector<double>& u0_d,
    const std::vector<double>& v0_d,
    std::vector<int64_t>& u,
    std::vector<int64_t>& v) {
    u.assign(M, 0);
    v.assign(M, 0);
    if (M <= 1) return;
    if (M == 2) {
        u[0] = C[0 * 2 + 1];
        u[1] = C[1 * 2 + 0];
        return;
    }

    std::vector<int64_t> u0(M), v0(M);
    for (int i = 0; i < M; ++i) {
        u0[i] = static_cast<int64_t>(std::llround(u0_d[i]));
        v0[i] = static_cast<int64_t>(std::llround(v0_d[i]));
    }

    std::vector<int64_t> alpha_A(M, INF_COST);
    std::vector<int64_t> beta_B(M, INF_COST);
    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        const int64_t ui = u0[i];
        int64_t rmin = INF_COST;
        for (int j = 0; j < M; ++j) {
            if (j == i) continue;
            int64_t t = crow[j] - ui - v0[j];
            if (t < rmin) rmin = t;
            if (t < beta_B[j]) beta_B[j] = t;
        }
        alpha_A[i] = rmin;
    }

    std::vector<int64_t> u_A(M), v_B(M);
    for (int i = 0; i < M; ++i) {
        u_A[i] = u0[i] + alpha_A[i];
        v_B[i] = v0[i] + beta_B[i];
    }

    std::vector<int64_t> beta_A(M, INF_COST);
    std::vector<int64_t> alpha_B(M, INF_COST);
    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        const int64_t uiA = u_A[i];
        const int64_t ui0 = u0[i];
        int64_t rminB = INF_COST;
        for (int j = 0; j < M; ++j) {
            if (j == i) continue;
            int64_t tA = crow[j] - uiA - v0[j];
            if (tA < beta_A[j]) beta_A[j] = tA;
            int64_t tB = crow[j] - ui0 - v_B[j];
            if (tB < rminB) rminB = tB;
        }
        alpha_B[i] = rminB;
    }

    int64_t lb_A = 0, lb_B = 0;
    std::vector<int64_t> v_A(M), u_B(M);
    for (int i = 0; i < M; ++i) {
        v_A[i] = v0[i] + beta_A[i];
        u_B[i] = u0[i] + alpha_B[i];
        lb_A += u_A[i] + v_A[i];
        lb_B += u_B[i] + v_B[i];
    }

    if (lb_A >= lb_B) {
        u = std::move(u_A);
        v = std::move(v_A);
    } else {
        u = std::move(u_B);
        v = std::move(v_B);
    }
}

inline void compute_integer_hodge_duals(
    const int64_t* C, int M, std::vector<int64_t>& u, std::vector<int64_t>& v) {
    if (M <= 2) {
        std::vector<double> empty_u, empty_v;
        compute_integer_hodge_duals_from_u0(C, M, empty_u, empty_v, u, v);
        return;
    }
    std::vector<double> u0_d, v0_d;
    compute_hodge_l2_potentials(C, M, u0_d, v0_d);
    compute_integer_hodge_duals_from_u0(C, M, u0_d, v0_d, u, v);
}

// O(M^2) Jonker-Volgenant Reduction Transfer + 2-pass Augmenting Row Reduction.
inline void jv_warm_match_and_arr(
    const int64_t* C,
    int M,
    std::vector<int64_t>& u,
    std::vector<int64_t>& v,
    std::vector<int>& row_to_col,
    std::vector<int>& col_to_row) {
    row_to_col.assign(M, -1);
    col_to_row.assign(M, -1);

    std::vector<int> free_rows;
    free_rows.reserve(M * 2);

    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        const int64_t ui = u[i];
        for (int j = 0; j < M; ++j) {
            if (j == i || col_to_row[j] != -1) continue;
            if (crow[j] - ui - v[j] == 0) {
                row_to_col[i] = j;
                col_to_row[j] = i;
                break;
            }
        }
        if (row_to_col[i] == -1) free_rows.push_back(i);
    }

    for (int i = 0; i < M; ++i) {
        const int j1 = row_to_col[i];
        if (j1 == -1) continue;
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        int64_t u2 = INF_COST;
        for (int j = 0; j < M; ++j) {
            if (j == i || j == j1) continue;
            int64_t val = crow[j] - v[j];
            if (val < u2) u2 = val;
        }
        int64_t gap = u2 - u[i];
        if (gap > 0) {
            v[j1] -= gap;
            u[i] += gap;
        }
    }

    std::vector<int> next_free;
    next_free.reserve(M);
    for (int pass = 0; pass < 2 && !free_rows.empty(); ++pass) {
        next_free.clear();
        int step_budget = 2 * M;
        size_t idx = 0;
        while (idx < free_rows.size()) {
            const int i = free_rows[idx++];
            if (row_to_col[i] != -1) continue;

            const int64_t* crow = C + static_cast<size_t>(i) * M;
            int64_t u1 = INF_COST, u2 = INF_COST;
            int j1 = -1, j2 = -1;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t val = crow[j] - v[j];
                if (val < u2) {
                    if (val >= u1) {
                        u2 = val;
                        j2 = j;
                    } else {
                        u2 = u1;
                        j2 = j1;
                        u1 = val;
                        j1 = j;
                    }
                }
            }

            u[i] = u1;
            const int i0 = col_to_row[j1];
            if (i0 == -1) {
                row_to_col[i] = j1;
                col_to_row[j1] = i;
            } else if (u2 > u1 && step_budget > 0) {
                --step_budget;
                v[j1] -= (u2 - u1);
                u[i] = u2;
                row_to_col[i] = j1;
                col_to_row[j1] = i;
                row_to_col[i0] = -1;
                free_rows.push_back(i0);
            } else if (u2 == u1 && j2 != -1 && col_to_row[j2] == -1) {
                row_to_col[i] = j2;
                col_to_row[j2] = i;
            } else {
                next_free.push_back(i);
            }
        }
        free_rows.swap(next_free);
    }

    for (int i = 0; i < M; ++i) {
        if (row_to_col[i] != -1) continue;
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        int64_t u1 = INF_COST;
        for (int j = 0; j < M; ++j) {
            if (j == i) continue;
            int64_t val = crow[j] - v[j];
            if (val < u1) u1 = val;
        }
        u[i] = u1;
    }
}

// One dense Dijkstra shortest augmenting path for unmatched row i0.
// Returns false if optional `deadline` is reached before augmentation completes (leaving u, v untouched).
inline bool dense_dijkstra_augment(
    const int64_t* C,
    int M,
    int i0,
    std::vector<int64_t>& u,
    std::vector<int64_t>& v,
    std::vector<int>& row_to_col,
    std::vector<int>& col_to_row,
    std::vector<int64_t>& dist,
    std::vector<int>& pred,
    std::vector<uint8_t>& visited,
    std::vector<int>& visited_cols,
    std::vector<std::vector<int>>* opt_adj_record = nullptr,
    const std::chrono::steady_clock::time_point* deadline = nullptr) {
    std::fill_n(visited.data(), M, static_cast<uint8_t>(0));
    visited_cols.clear();

    const int64_t* row0 = C + static_cast<size_t>(i0) * M;
    const int64_t u0 = u[i0];
    for (int j = 0; j < M; ++j) {
        dist[j] = (j == i0) ? INF_COST : (row0[j] - u0 - v[j]);
        pred[j] = i0;
    }

    int j_free = -1;
    int64_t min_d = INF_COST;
    int step_chk = 0;

    while (true) {
        if (deadline != nullptr && (++step_chk & 63) == 0 &&
            std::chrono::steady_clock::now() >= *deadline) {
            return false;
        }
        int j_best = -1;
        int64_t best_d = INF_COST;
        for (int j = 0; j < M; ++j) {
            if (visited[j]) continue;
            int64_t dj = dist[j];
            if (dj < best_d || (dj == best_d && j_best != -1 &&
                                col_to_row[j] == -1 && col_to_row[j_best] != -1)) {
                best_d = dj;
                j_best = j;
            }
        }
        if (j_best < 0 || best_d >= INF_COST) {
            throw std::runtime_error("Dense AP augmentation failed: infeasible assignment");
        }

        if (col_to_row[j_best] == -1) {
            j_free = j_best;
            min_d = best_d;
            break;
        }

        visited[j_best] = 1;
        visited_cols.push_back(j_best);

        const int r = col_to_row[j_best];
        const int64_t* crow = C + static_cast<size_t>(r) * M;
        const int64_t ur = u[r];
        for (int j = 0; j < M; ++j) {
            if (visited[j] || j == r) continue;
            int64_t nd = best_d + (crow[j] - ur - v[j]);
            if (nd < dist[j]) {
                dist[j] = nd;
                pred[j] = r;
            }
        }
    }

    u[i0] += min_d;
    for (int jc : visited_cols) {
        int64_t delta = min_d - dist[jc];
        v[jc] -= delta;
        u[col_to_row[jc]] += delta;
    }

    int cur_col = j_free;
    while (true) {
        int r = pred[cur_col];
        int prev_col = row_to_col[r];
        col_to_row[cur_col] = r;
        row_to_col[r] = cur_col;
        if (opt_adj_record != nullptr) {
            auto& vec = (*opt_adj_record)[r];
            if (std::find(vec.begin(), vec.end(), cur_col) == vec.end()) {
                vec.push_back(cur_col);
            }
        }
        if (r == i0) break;
        cur_col = prev_col;
    }
    return true;
}

inline void materialize_reduced_matrix_int(
    const int64_t* C,
    int M,
    const std::vector<int64_t>& u_int,
    const std::vector<int64_t>& v_int,
    std::vector<double>& R_out) {
    R_out.resize(static_cast<size_t>(M) * M);
    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        double* rrow = R_out.data() + static_cast<size_t>(i) * M;
        const int64_t ui = u_int[i];
        for (int j = 0; j < M; ++j) {
            if (j == i) {
                rrow[j] = INF_REDUCED;
            } else {
                int64_t rc = crow[j] - ui - v_int[j];
                rrow[j] = static_cast<double>(rc);
            }
        }
    }
}

inline ReducerResult finalize_dual_int_result(
    const int64_t* C,
    int M,
    const std::vector<int64_t>& u_int,
    const std::vector<int64_t>& v_int,
    const std::vector<int>& row_to_col,
    bool is_exact,
    const std::string& method_name,
    double elapsed_ms,
    bool materialize_r = true) {
    ReducerResult res;
    res.M = M;
    res.u.resize(M);
    res.v.resize(M);
    res.u_int = u_int;
    res.v_int = v_int;
    res.assignment = row_to_col;
    res.is_exact_ap = is_exact;
    res.method_used = method_name;
    res.elapsed_ms = elapsed_ms;

    int matched = 0;
    for (int c : row_to_col) {
        if (c >= 0 && c < M) ++matched;
    }
    res.matched_rows = matched;

    int64_t lb_int = 0;
    for (int i = 0; i < M; ++i) {
        res.u[i] = static_cast<double>(u_int[i]);
        res.v[i] = static_cast<double>(v_int[i]);
        lb_int += u_int[i] + v_int[i];
    }
    res.lower_bound_int = lb_int;
    res.lower_bound = static_cast<double>(lb_int);

    if (materialize_r) {
        materialize_reduced_matrix_int(C, M, u_int, v_int, res.R);
    }
    return res;
}

inline ReducerResult finalize_exact_int_result(
    const int64_t* C,
    int M,
    const std::vector<int64_t>& u_int,
    const std::vector<int64_t>& v_int,
    const std::vector<int>& row_to_col,
    const std::string& method_name,
    double elapsed_ms,
    bool materialize_r = true) {
    return finalize_dual_int_result(
        C, M, u_int, v_int, row_to_col, true, method_name, elapsed_ms, materialize_r);
}

}  // namespace detail

// Fast Exact AP for compressed virtual-task matrix D_B (size M x M) warm-started from
// exact integer global AP duals (u_glob_int, v_glob_int).
// Precondition:
//   - heads[b] != tails[a] for all a != b (disjoint virtual tasks partitioning the cycle)
//   - u_glob_int[tails[a]] + v_glob_int[heads[b]] <= C_virt[a * M + b] for all a != b
//   - (optional cyclic identity matching) segments are in current tour order 0 -> 1 -> ... -> M-1 -> 0
// Postcondition:
//   - ws.u[0..M-1], ws.v[0..M-1] are exact optimal integer AP duals of D_B
//   - ws.row_to_col[0..M-1] is an exact optimal primal assignment of D_B
//   - returns exact integer LB_AP(D_B) = sum(u) + sum(v)
inline int64_t solve_compressed_ap_warmstart(
    const int64_t* C_virt,
    int M,
    const std::vector<int>& heads,
    const std::vector<int>& tails,
    const std::vector<int64_t>& u_glob_int,
    const std::vector<int64_t>& v_glob_int,
    CompressedAPWorkspace& ws,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    bool* timed_out_out = nullptr) {
    if (M <= 1) return 0;
    if (M == 2) {
        ws.u.assign(2, 0);
        ws.v.assign(2, 0);
        ws.u[0] = C_virt[1];
        ws.u[1] = C_virt[2];
        ws.row_to_col = {1, 0};
        ws.col_to_row = {1, 0};
        return C_virt[1] + C_virt[2];
    }

    ws.u.resize(M);
    ws.v.resize(M);
    ws.row_to_col.assign(M, -1);
    ws.col_to_row.assign(M, -1);
    if (static_cast<int>(ws.dist.size()) < M) {
        ws.dist.resize(M);
        ws.pred.resize(M);
        ws.visited.resize(M);
        ws.visited_cols.reserve(M);
    }

    ws.stats.calls += 1;
    ws.stats.total_rows += M;
    const bool prof = ws.profile_timing;

    // Step 1: O(M) dual-feasible warm-start directly from global AP duals!
    const auto t1_0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (int a = 0; a < M; ++a) {
        ws.u[a] = u_glob_int[tails[a]];
        ws.v[a] = v_glob_int[heads[a]];
    }
    const auto t1_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        ws.stats.t_dual_inherit_ms += std::chrono::duration<double, std::milli>(t1_1 - t1_0).count();
    }

    // Step 2: O(M) immediate tight matching of all cyclic edges a -> (a+1)%M that have rc == 0.
    // On AP+patching tours, ~80-95% of cut edges are zero-RC and match instantly!
    int unmatched_count = 0;
    int tight_cnt = 0;
    for (int a = 0; a < M; ++a) {
        const int nxt = (a + 1 == M) ? 0 : (a + 1);
        if (C_virt[static_cast<size_t>(a) * M + nxt] - ws.u[a] - ws.v[nxt] == 0) {
            ws.row_to_col[a] = nxt;
            ws.col_to_row[nxt] = a;
            ++tight_cnt;
        } else {
            ++unmatched_count;
        }
    }
    ws.stats.tight_matched_rows += tight_cnt;
    const auto t2_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        ws.stats.t_tight_match_ms += std::chrono::duration<double, std::milli>(t2_1 - t1_1).count();
    }

    // Step 3: Tighten u[a] for the small subset of unmatched rows & greedily match tight free cols
    int greedy_cnt = 0;
    if (unmatched_count > 0) {
        for (int a = 0; a < M; ++a) {
            if (ws.row_to_col[a] != -1) continue;
            const int64_t* crow = C_virt + static_cast<size_t>(a) * M;
            int64_t min_u = INF_COST;
            int free_best_j = -1;
            for (int j = 0; j < M; ++j) {
                if (j == a) continue;
                int64_t val = crow[j] - ws.v[j];
                if (val < min_u) {
                    min_u = val;
                    free_best_j = (ws.col_to_row[j] == -1) ? j : -1;
                } else if (val == min_u && free_best_j == -1 && ws.col_to_row[j] == -1) {
                    free_best_j = j;
                }
            }
            ws.u[a] = min_u;
            if (free_best_j != -1) {
                ws.row_to_col[a] = free_best_j;
                ws.col_to_row[free_best_j] = a;
                --unmatched_count;
                ++greedy_cnt;
            }
        }
    }
    ws.stats.greedy_matched_rows += greedy_cnt;
    const auto t3_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        ws.stats.t_row_tighten_ms += std::chrono::duration<double, std::milli>(t3_1 - t2_1).count();
    }

    // Step 4: Exact dense Dijkstra augmentation only for remaining unmatched rows
    if (unmatched_count > 0) {
        for (int a = 0; a < M; ++a) {
            if (ws.row_to_col[a] == -1) {
                if (deadline != nullptr && std::chrono::steady_clock::now() >= *deadline) {
                    if (timed_out_out != nullptr) *timed_out_out = true;
                    return 0;
                }
                ws.stats.dijkstra_augments += 1;
                if (!detail::dense_dijkstra_augment(
                        C_virt, M, a, ws.u, ws.v, ws.row_to_col, ws.col_to_row,
                        ws.dist, ws.pred, ws.visited, ws.visited_cols, nullptr, deadline)) {
                    if (timed_out_out != nullptr) *timed_out_out = true;
                    return 0;
                }
            }
        }
    }
    const auto t4_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        ws.stats.t_augment_ms += std::chrono::duration<double, std::milli>(t4_1 - t3_1).count();
    }

    int64_t lb_int = 0;
    for (int a = 0; a < M; ++a) {
        lb_int += ws.u[a] + ws.v[a];
    }
    return lb_int;
}

namespace detail {

// Materialize row `a` of compressed matrix C_virt on demand from C_raw[tails[a] * L_raw + heads[b]].
inline const int64_t* ensure_virt_row(
    const int64_t* c_raw,
    int L_raw,
    const int* heads,
    const int* tails,
    int M,
    int a,
    int64_t* c_virt,
    uint8_t* row_built,
    CompressedAPStats& stats,
    bool prof) {
    int64_t* vrow = c_virt + static_cast<size_t>(a) * M;
    if (!row_built[a]) {
        const auto tr0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        row_built[a] = 1;
        ++stats.rows_materialized;
        const int64_t* raw_row = c_raw + static_cast<size_t>(tails[a]) * L_raw;
        for (int b = 0; b < M; ++b) {
            vrow[b] = raw_row[heads[b]];
        }
        vrow[a] = INF_COST;
        if (prof) {
            stats.t_lazy_row_build_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        }
    }
    return vrow;
}

// Jonker-Volgenant compact-unscanned-column Dijkstra shortest augmenting path with lazy row build.
// Exact integer optimal primal-dual step with instant exit on zero-slack free columns.
inline bool jv_dijkstra_augment_lazy(
    const int64_t* c_raw,
    int L_raw,
    const int* heads,
    const int* tails,
    int M,
    int i0,
    int64_t* c_virt,
    uint8_t* row_built,
    std::vector<int64_t>& u,
    std::vector<int64_t>& v,
    std::vector<int>& row_to_col,
    std::vector<int>& col_to_row,
    std::vector<int64_t>& dist,
    std::vector<int>& pred,
    std::vector<int>& collist,
    CompressedAPStats& stats,
    bool prof,
    const std::chrono::steady_clock::time_point* deadline = nullptr) {
    const int64_t* row0 = ensure_virt_row(c_raw, L_raw, heads, tails, M, i0, c_virt, row_built, stats, prof);
    const int64_t u0 = u[i0];
    for (int j = 0; j < M; ++j) {
        collist[j] = j;
        dist[j] = (j == i0) ? INF_COST : (row0[j] - u0 - v[j]);
        pred[j] = i0;
    }

    int low = 0;
    int up = 0;
    int last = -1;
    int j_free = -1;
    int64_t min_d = 0;
    int step_chk = 0;

    while (j_free < 0) {
        if (deadline != nullptr && (++step_chk & 63) == 0 &&
            std::chrono::steady_clock::now() >= *deadline) {
            return false;
        }
        if (up == low) {
            last = low - 1;
            min_d = INF_COST;
            for (int k = up; k < M; ++k) {
                const int j = collist[k];
                const int64_t h = dist[j];
                if (h <= min_d) {
                    if (h < min_d) {
                        up = low;
                        min_d = h;
                    }
                    collist[k] = collist[up];
                    collist[up++] = j;
                }
            }
            if (min_d >= INF_COST) {
                throw std::runtime_error("jv_dijkstra_augment_lazy: infeasible assignment");
            }
            for (int k = low; k < up; ++k) {
                const int j = collist[k];
                if (col_to_row[j] == -1) {
                    j_free = j;
                    break;
                }
            }
            if (j_free >= 0) break;
        }

        const int j1 = collist[low++];
        const int r = col_to_row[j1];
        const int64_t* crow = ensure_virt_row(c_raw, L_raw, heads, tails, M, r, c_virt, row_built, stats, prof);
        const int64_t ur = u[r];
        const int64_t base_r = min_d - ur;

        for (int k = up; k < M; ++k) {
            const int j = collist[k];
            if (j == r) continue;
            const int64_t nd = base_r + crow[j] - v[j];
            if (nd < dist[j]) {
                dist[j] = nd;
                pred[j] = r;
                if (nd == min_d) {
                    if (col_to_row[j] == -1) {
                        j_free = j;
                        break;
                    }
                    collist[k] = collist[up];
                    collist[up++] = j;
                }
            }
        }
    }

    // Exact dual update for root i0 and strictly-shorter scanned columns [0..last]
    u[i0] += min_d;
    for (int k = 0; k <= last; ++k) {
        const int jc = collist[k];
        const int64_t delta = min_d - dist[jc];
        v[jc] -= delta;
        u[col_to_row[jc]] += delta;
    }

    // Augment primal matching along predecessor chain
    int cur_col = j_free;
    while (true) {
        const int r = pred[cur_col];
        const int prev_col = row_to_col[r];
        col_to_row[cur_col] = r;
        row_to_col[r] = cur_col;
        if (r == i0) break;
        cur_col = prev_col;
    }
    return true;
}

}  // namespace detail

// v2 Fast Lazy Warm-Start Exact Compressed AP:
// Never eagerly builds the full M x M matrix D_B!
//   Step 1: O(M) dual inheritance from global feasible (u_glob, v_glob)
//   Step 2: O(M) immediate tight matching of zero-RC cyclic edges directly via c_raw (0 matrix rows built!)
//   Step 3: Lazy row-on-demand tightening only for unmatched rows
//   Step 4: Jonker-Volgenant compact-unscanned lazy Dijkstra only for remaining unmatched rows
inline int64_t solve_compressed_ap_warmstart_lazy(
    const int64_t* c_raw,
    int L_raw,
    int M,
    const std::vector<int>& heads,
    const std::vector<int>& tails,
    const std::vector<int64_t>& u_glob_int,
    const std::vector<int64_t>& v_glob_int,
    std::vector<int64_t>& c_virt,
    CompressedAPWorkspace& ws,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    bool* timed_out_out = nullptr) {
    if (M <= 1) return 0;
    if (M == 2) {
        c_virt.resize(4);
        c_virt[0] = INF_COST;
        c_virt[1] = c_raw[static_cast<size_t>(tails[0]) * L_raw + heads[1]];
        c_virt[2] = c_raw[static_cast<size_t>(tails[1]) * L_raw + heads[0]];
        c_virt[3] = INF_COST;
        ws.row_built.assign(2, 1);
        ws.u = {c_virt[1], c_virt[2]};
        ws.v = {0, 0};
        ws.row_to_col = {1, 0};
        ws.col_to_row = {1, 0};
        return c_virt[1] + c_virt[2];
    }

    const size_t need_sz = static_cast<size_t>(M) * M;
    if (c_virt.size() < need_sz) {
        c_virt.resize(need_sz);
    }
    ws.row_built.assign(M, 0);
    ws.u.resize(M);
    ws.v.resize(M);
    ws.row_to_col.assign(M, -1);
    ws.col_to_row.assign(M, -1);
    if (static_cast<int>(ws.dist.size()) < M) {
        ws.dist.resize(M);
        ws.pred.resize(M);
        ws.collist.resize(M);
    }

    ws.stats.calls += 1;
    ws.stats.total_rows += M;
    ws.stats.rows_possible += M;
    const bool prof = ws.profile_timing;

    // Step 1: O(M) dual inheritance
    const auto t1_0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (int a = 0; a < M; ++a) {
        ws.u[a] = u_glob_int[tails[a]];
        ws.v[a] = v_glob_int[heads[a]];
    }
    const auto t1_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        ws.stats.t_dual_inherit_ms += std::chrono::duration<double, std::milli>(t1_1 - t1_0).count();
    }

    // Step 2: O(M) immediate tight matching directly on c_raw (zero matrix rows materialized!)
    int unmatched_count = 0;
    int tight_cnt = 0;
    for (int a = 0; a < M; ++a) {
        const int nxt = (a + 1 == M) ? 0 : (a + 1);
        const int64_t ce = c_raw[static_cast<size_t>(tails[a]) * L_raw + heads[nxt]];
        if (ce - ws.u[a] - ws.v[nxt] == 0) {
            ws.row_to_col[a] = nxt;
            ws.col_to_row[nxt] = a;
            ++tight_cnt;
        } else {
            ++unmatched_count;
        }
    }
    ws.stats.tight_matched_rows += tight_cnt;
    const auto t2_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        ws.stats.t_tight_match_ms += std::chrono::duration<double, std::milli>(t2_1 - t1_1).count();
    }

    if (unmatched_count == 0) {
        int64_t lb_int = 0;
        for (int a = 0; a < M; ++a) lb_int += ws.u[a] + ws.v[a];
        return lb_int;
    }

    // Step 3: Lazy row-on-demand tightening only for unmatched rows
    const double lazy_before_s3 = ws.stats.t_lazy_row_build_ms;
    int greedy_cnt = 0;
    for (int a = 0; a < M; ++a) {
        if (ws.row_to_col[a] != -1) continue;
        const int64_t* crow = detail::ensure_virt_row(
            c_raw, L_raw, heads.data(), tails.data(), M, a,
            c_virt.data(), ws.row_built.data(), ws.stats, prof);
        int64_t min_u = INF_COST;
        int free_best_j = -1;
        for (int j = 0; j < M; ++j) {
            if (j == a) continue;
            const int64_t val = crow[j] - ws.v[j];
            if (val < min_u) {
                min_u = val;
                free_best_j = (ws.col_to_row[j] == -1) ? j : -1;
            } else if (val == min_u && free_best_j == -1 && ws.col_to_row[j] == -1) {
                free_best_j = j;
            }
        }
        ws.u[a] = min_u;
        if (free_best_j != -1) {
            ws.row_to_col[a] = free_best_j;
            ws.col_to_row[free_best_j] = a;
            --unmatched_count;
            ++greedy_cnt;
        }
    }
    ws.stats.greedy_matched_rows += greedy_cnt;
    const auto t3_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        const double lazy_s3 = ws.stats.t_lazy_row_build_ms - lazy_before_s3;
        const double wall_s3 = std::chrono::duration<double, std::milli>(t3_1 - t2_1).count();
        ws.stats.t_row_tighten_ms += std::max(0.0, wall_s3 - lazy_s3);
    }

    // Step 4: Exact JV compact-unscanned lazy Dijkstra only for remaining unmatched rows
    if (unmatched_count > 0) {
        const double lazy_before = ws.stats.t_lazy_row_build_ms;
        for (int a = 0; a < M; ++a) {
            if (ws.row_to_col[a] == -1) {
                if (deadline != nullptr && std::chrono::steady_clock::now() >= *deadline) {
                    if (timed_out_out != nullptr) *timed_out_out = true;
                    return 0;
                }
                ws.stats.dijkstra_augments += 1;
                if (!detail::jv_dijkstra_augment_lazy(
                        c_raw, L_raw, heads.data(), tails.data(), M, a,
                        c_virt.data(), ws.row_built.data(),
                        ws.u, ws.v, ws.row_to_col, ws.col_to_row,
                        ws.dist, ws.pred, ws.collist, ws.stats, prof, deadline)) {
                    if (timed_out_out != nullptr) *timed_out_out = true;
                    return 0;
                }
            }
        }
        if (prof) {
            const auto t4_1 = std::chrono::steady_clock::now();
            const double lazy_during = ws.stats.t_lazy_row_build_ms - lazy_before;
            const double wall_ms = std::chrono::duration<double, std::milli>(t4_1 - t3_1).count();
            ws.stats.t_augment_ms += std::max(0.0, wall_ms - lazy_during);
        }
    }

    int64_t lb_int = 0;
    for (int a = 0; a < M; ++a) {
        lb_int += ws.u[a] + ws.v[a];
    }
    return lb_int;
}

// RQ4 Exact Incremental Primal-Dual AP Maintenance under Monotonic Block Splitting B^(s) -> B^(s+1):
// Given an already-solved compressed AP (u_old, v_old, row_to_col_old) of size M_old on partition B^(s),
// and a refined partition B^(s+1) of size M_new >= M_old where each old block p in [0..M_old-1]
// splits into contiguous new blocks [first_q[p] .. last_q[p]]:
//   - Preserves optimal duals & tight matching for ALL unsplit blocks (and split block boundaries!)
//   - Repairs any newly unblocked self-split edge (last_q[p] -> first_q[p]) in O(1) per split block
//   - Initializes new internal columns & rows strictly dual-feasibly
//   - Augments ONLY the newly unmatched rows via JV lazy Dijkstra -> bit-exact optimal LB_AP(D_{B^(s+1)})!
inline int64_t solve_compressed_ap_incremental_split(
    const int64_t* c_raw,
    int L_raw,
    int M_old,
    const std::vector<int64_t>& u_old,
    const std::vector<int64_t>& v_old,
    const std::vector<int>& r2c_old,
    int M_new,
    const std::vector<int>& heads_new,
    const std::vector<int>& tails_new,
    const std::vector<int>& first_q,
    const std::vector<int>& last_q,
    std::vector<int64_t>& c_virt,
    CompressedAPWorkspace& ws,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    bool* timed_out_out = nullptr) {
    if (M_new <= 2 || M_old <= 1 || M_new < M_old) {
        std::vector<int64_t> dummy_zero(L_raw, 0);
        return solve_compressed_ap_warmstart_lazy(
            c_raw, L_raw, M_new, heads_new, tails_new, dummy_zero, dummy_zero,
            c_virt, ws, deadline, timed_out_out);
    }

    const size_t need_sz = static_cast<size_t>(M_new) * M_new;
    if (c_virt.size() < need_sz) {
        c_virt.resize(need_sz);
    }
    ws.row_built.assign(M_new, 0);
    ws.u.assign(M_new, 0);
    ws.v.assign(M_new, 0);
    ws.row_to_col.assign(M_new, -1);
    ws.col_to_row.assign(M_new, -1);
    if (static_cast<int>(ws.dist.size()) < M_new) {
        ws.dist.resize(M_new);
        ws.pred.resize(M_new);
        ws.collist.resize(M_new);
    }

    ws.stats.calls += 1;
    ws.stats.inc_split_calls += 1;
    ws.stats.total_rows += M_new;
    ws.stats.rows_possible += M_new;
    const bool prof = ws.profile_timing;
    const auto t1_0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    std::vector<uint8_t> is_existing_row(M_new, 0);
    std::vector<uint8_t> is_existing_col(M_new, 0);
    std::vector<int> existing_rows;
    existing_rows.reserve(M_old);

    // Step 1: Inherit exact optimal compressed duals & tight primal matching from B^(s)
    for (int p = 0; p < M_old; ++p) {
        const int fq = first_q[p];
        const int lq = last_q[p];
        ws.u[lq] = u_old[p];
        ws.v[fq] = v_old[p];
        is_existing_row[lq] = 1;
        is_existing_col[fq] = 1;
        existing_rows.push_back(lq);
    }

    int reused_matched = 0;
    for (int p = 0; p < M_old; ++p) {
        const int r = last_q[p];
        const int c = first_q[r2c_old[p]];
        ws.row_to_col[r] = c;
        ws.col_to_row[c] = r;
        ++reused_matched;
    }

    // Step 2: Repair newly unblocked self-split edge (last_q[p] -> first_q[p]) for split blocks!
    for (int p = 0; p < M_old; ++p) {
        const int fq = first_q[p];
        const int lq = last_q[p];
        if (fq == lq) continue;
        const int64_t ce = c_raw[static_cast<size_t>(tails_new[lq]) * L_raw + heads_new[fq]];
        if (ws.u[lq] + ws.v[fq] > ce) {
            const int old_c = ws.row_to_col[lq];
            if (old_c != -1) {
                ws.col_to_row[old_c] = -1;
                ws.row_to_col[lq] = -1;
                --reused_matched;
            }
            ws.u[lq] = ce - ws.v[fq];
        }
    }
    ws.stats.tight_matched_rows += reused_matched;
    ws.stats.inc_split_reused_rows += reused_matched;

    const auto t1_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        ws.stats.t_dual_inherit_ms += std::chrono::duration<double, std::milli>(t1_1 - t1_0).count();
    }

    // Step 3: Initialize new internal columns strictly feasibly against all existing rows
    for (int q = 0; q < M_new; ++q) {
        if (is_existing_col[q]) continue;
        const int hq = heads_new[q];
        int64_t min_v = INF_COST;
        for (int r : existing_rows) {
            if (r == q) continue;
            const int64_t val = c_raw[static_cast<size_t>(tails_new[r]) * L_raw + hq] - ws.u[r];
            if (val < min_v) min_v = val;
        }
        ws.v[q] = min_v;
    }

    // Step 4: Initialize new internal rows (strictly feasible against ALL columns) & greedily match
    const double lazy_before_s4 = ws.stats.t_lazy_row_build_ms;
    int unmatched_count = M_new - reused_matched;
    int greedy_cnt = 0;
    for (int r = 0; r < M_new; ++r) {
        if (is_existing_row[r]) continue;
        const int64_t* crow = detail::ensure_virt_row(
            c_raw, L_raw, heads_new.data(), tails_new.data(), M_new, r,
            c_virt.data(), ws.row_built.data(), ws.stats, prof);
        int64_t min_u = INF_COST;
        int free_best_j = -1;
        for (int j = 0; j < M_new; ++j) {
            if (j == r) continue;
            const int64_t val = crow[j] - ws.v[j];
            if (val < min_u) {
                min_u = val;
                free_best_j = (ws.col_to_row[j] == -1) ? j : -1;
            } else if (val == min_u && free_best_j == -1 && ws.col_to_row[j] == -1) {
                free_best_j = j;
            }
        }
        ws.u[r] = min_u;
        if (free_best_j != -1) {
            ws.row_to_col[r] = free_best_j;
            ws.col_to_row[free_best_j] = r;
            --unmatched_count;
            ++greedy_cnt;
        }
    }
    ws.stats.greedy_matched_rows += greedy_cnt;
    const auto t3_1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        const double lazy_s4 = ws.stats.t_lazy_row_build_ms - lazy_before_s4;
        const double wall_s4 = std::chrono::duration<double, std::milli>(t3_1 - t1_1).count();
        ws.stats.t_row_tighten_ms += std::max(0.0, wall_s4 - lazy_s4);
    }

    // Step 5: Augment only the remaining unmatched rows via JV lazy Dijkstra
    if (unmatched_count > 0) {
        const double lazy_before = ws.stats.t_lazy_row_build_ms;
        for (int a = 0; a < M_new; ++a) {
            if (ws.row_to_col[a] == -1) {
                if (deadline != nullptr && std::chrono::steady_clock::now() >= *deadline) {
                    if (timed_out_out != nullptr) *timed_out_out = true;
                    return 0;
                }
                ws.stats.dijkstra_augments += 1;
                ws.stats.inc_split_augments += 1;
                if (!detail::jv_dijkstra_augment_lazy(
                        c_raw, L_raw, heads_new.data(), tails_new.data(), M_new, a,
                        c_virt.data(), ws.row_built.data(),
                        ws.u, ws.v, ws.row_to_col, ws.col_to_row,
                        ws.dist, ws.pred, ws.collist, ws.stats, prof, deadline)) {
                    if (timed_out_out != nullptr) *timed_out_out = true;
                    return 0;
                }
            }
        }
        if (prof) {
            const auto t4_1 = std::chrono::steady_clock::now();
            const double lazy_during = ws.stats.t_lazy_row_build_ms - lazy_before;
            const double wall_ms = std::chrono::duration<double, std::milli>(t4_1 - t3_1).count();
            ws.stats.t_augment_ms += std::max(0.0, wall_ms - lazy_during);
        }
    }

    int64_t lb_int = 0;
    for (int a = 0; a < M_new; ++a) {
        lb_int += ws.u[a] + ws.v[a];
    }
    return lb_int;
}

// 1. Method 2: O(M^2) Integer Hodge Feasible Dual
inline ReducerResult reduce_hodge_rc(const int64_t* C, int M, bool materialize_r = true) {
    const auto t0 = std::chrono::steady_clock::now();

    if (M <= 1) {
        ReducerResult res;
        res.M = M;
        res.u.assign(M, 0.0);
        res.v.assign(M, 0.0);
        res.u0_l2.assign(M, 0.0);
        res.v0_l2.assign(M, 0.0);
        res.u_int.assign(M, 0);
        res.v_int.assign(M, 0);
        if (materialize_r) res.R.assign(static_cast<size_t>(M) * M, INF_REDUCED);
        res.is_exact_ap = false;
        res.method_used = "hodge_rc";
        return res;
    }
    if (M == 2) {
        std::vector<int64_t> u = {C[1], C[2]};
        std::vector<int64_t> v = {0, 0};
        std::vector<int> r2c = {1, 0};
        const auto t1 = std::chrono::steady_clock::now();
        auto res = detail::finalize_dual_int_result(
            C, M, u, v, r2c, true, "hodge_rc",
            std::chrono::duration<double, std::milli>(t1 - t0).count(), materialize_r);
        res.u0_l2 = {static_cast<double>(C[1]), static_cast<double>(C[2])};
        res.v0_l2 = {0.0, 0.0};
        return res;
    }

    std::vector<double> u0, v0;
    detail::compute_hodge_l2_potentials(C, M, u0, v0);

    std::vector<int64_t> u_int, v_int;
    detail::compute_integer_hodge_duals_from_u0(C, M, u0, v0, u_int, v_int);

    std::vector<int> row_to_col(M, -1), col_to_row(M, -1), best_succ(M, -1);
    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        const int64_t ui = u_int[i];
        int64_t best_rc = INF_COST;
        int best_j = -1;
        for (int j = 0; j < M; ++j) {
            if (j == i) continue;
            const int64_t rc = crow[j] - ui - v_int[j];
            if (rc < best_rc) {
                best_rc = rc;
                best_j = j;
            }
            if (rc == 0 && col_to_row[j] == -1 && row_to_col[i] == -1) {
                row_to_col[i] = j;
                col_to_row[j] = i;
                best_j = j;
                break;
            }
        }
        best_succ[i] = (row_to_col[i] != -1) ? row_to_col[i] : best_j;
    }

    const auto t1 = std::chrono::steady_clock::now();
    auto res = detail::finalize_dual_int_result(
        C, M, u_int, v_int, row_to_col, false, "hodge_rc",
        std::chrono::duration<double, std::milli>(t1 - t0).count(), materialize_r);
    res.u0_l2 = std::move(u0);
    res.v0_l2 = std::move(v0);
    res.best_succ = std::move(best_succ);
    return res;
}

// 1b. Method 1: O(M^2) Simple Row-Column Reduction
inline ReducerResult reduce_simple_rc(const int64_t* C, int M, bool materialize_r = true) {
    const auto t0 = std::chrono::steady_clock::now();
    if (M <= 2) {
        auto res = reduce_hodge_rc(C, M, materialize_r);
        res.method_used = "simple_rc";
        return res;
    }

    std::vector<int64_t> v(M, INF_COST), u(M, INF_COST);
    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        for (int j = 0; j < M; ++j) {
            if (j != i && crow[j] < v[j]) v[j] = crow[j];
        }
    }
    std::vector<int> best_succ(M, -1);
    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        int64_t rmin = INF_COST;
        int best_j = -1;
        for (int j = 0; j < M; ++j) {
            if (j == i) continue;
            int64_t val = crow[j] - v[j];
            if (val < rmin) {
                rmin = val;
                best_j = j;
            }
        }
        u[i] = rmin;
        best_succ[i] = best_j;
    }

    std::vector<int> row_to_col(M, -1), col_to_row(M, -1);
    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        const int64_t ui = u[i];
        for (int j = 0; j < M; ++j) {
            if (j == i || col_to_row[j] != -1) continue;
            if (crow[j] - ui - v[j] == 0) {
                row_to_col[i] = j;
                col_to_row[j] = i;
                best_succ[i] = j;
                break;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    auto res = detail::finalize_dual_int_result(
        C, M, u, v, row_to_col, false, "simple_rc",
        std::chrono::duration<double, std::milli>(t1 - t0).count(), materialize_r);
    res.best_succ = std::move(best_succ);
    return res;
}

// 2a. Exact Dense Assignment Problem (Hodge-warm-started JV-ARR + Dense Dijkstra)
inline ReducerResult reduce_exact_dense_ap(
    const int64_t* C,
    int M,
    bool use_hodge_warmstart = true,
    bool materialize_r = true,
    double max_wall_ms = 0.0) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool has_deadline = (max_wall_ms > 0.0);
    const auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                   std::chrono::duration<double, std::milli>(max_wall_ms));
    const std::string method_name = use_hodge_warmstart ? "exact_dense_ap" : "exact_classic_ap";

    if (M <= 1) {
        ReducerResult res;
        res.M = M;
        res.u.assign(M, 0.0);
        res.v.assign(M, 0.0);
        res.u_int.assign(M, 0);
        res.v_int.assign(M, 0);
        res.assignment.assign(M, -1);
        res.R.assign(static_cast<size_t>(M) * M, INF_REDUCED);
        res.lower_bound_int = 0;
        res.lower_bound = 0.0;
        res.is_exact_ap = true;
        res.method_used = method_name;
        return res;
    }
    if (M == 2) {
        std::vector<int64_t> u = {C[1], C[2]};
        std::vector<int64_t> v = {0, 0};
        std::vector<int> r2c = {1, 0};
        const auto t1 = std::chrono::steady_clock::now();
        return detail::finalize_exact_int_result(
            C, M, u, v, r2c, method_name,
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    std::vector<int64_t> u, v;
    if (use_hodge_warmstart) {
        detail::compute_integer_hodge_duals(C, M, u, v);
    } else {
        v.assign(M, INF_COST);
        for (int i = 0; i < M; ++i) {
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            for (int j = 0; j < M; ++j) {
                if (j != i && crow[j] < v[j]) v[j] = crow[j];
            }
        }
        u.assign(M, INF_COST);
        for (int i = 0; i < M; ++i) {
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            int64_t rmin = INF_COST;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t val = crow[j] - v[j];
                if (val < rmin) rmin = val;
            }
            u[i] = rmin;
        }
    }

    std::vector<int> row_to_col, col_to_row;
    detail::jv_warm_match_and_arr(C, M, u, v, row_to_col, col_to_row);

    std::vector<int64_t> dist(M);
    std::vector<int> pred(M);
    std::vector<uint8_t> visited(M);
    std::vector<int> visited_cols;
    visited_cols.reserve(M);

    bool completed_all = true;
    for (int i = 0; i < M; ++i) {
        if (row_to_col[i] == -1) {
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                completed_all = false;
                break;
            }
            if (!detail::dense_dijkstra_augment(
                    C, M, i, u, v, row_to_col, col_to_row, dist, pred, visited, visited_cols,
                    nullptr, has_deadline ? &deadline : nullptr)) {
                completed_all = false;
                break;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    return detail::finalize_dual_int_result(
        C, M, u, v, row_to_col, completed_all, method_name,
        std::chrono::duration<double, std::milli>(t1 - t0).count(), materialize_r);
}

// 2b. Method 3: Anytime Time-Budgeted Primal-Dual Hungarian (Hodge/SimpleRC + Timed SAP)
// Maintains 100% exact integer dual feasibility u_i + v_j <= C_{ij} at every microsecond!
inline ReducerResult reduce_timed_hungarian(
    const int64_t* C,
    int M,
    double budget_ms,
    bool use_hodge_init = true,
    bool use_arr = true,
    bool materialize_r = true,
    double extra_ms = 0.0) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms_now = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    if (M <= 2) {
        auto res = reduce_exact_dense_ap(C, M, use_hodge_init, materialize_r);
        res.method_used = "timed_hungarian";
        return res;
    }

    // Phase 1: Initial O(M^2) feasible integer duals
    std::vector<int64_t> u, v;
    if (use_hodge_init) {
        detail::compute_integer_hodge_duals(C, M, u, v);
    } else {
        v.assign(M, INF_COST);
        u.assign(M, INF_COST);
        for (int i = 0; i < M; ++i) {
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            for (int j = 0; j < M; ++j) {
                if (j != i && crow[j] < v[j]) v[j] = crow[j];
            }
        }
        for (int i = 0; i < M; ++i) {
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            int64_t rmin = INF_COST;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t val = crow[j] - v[j];
                if (val < rmin) rmin = val;
            }
            u[i] = rmin;
        }
    }

    std::vector<int> row_to_col(M, -1), col_to_row(M, -1);
    std::vector<int> free_rows;
    free_rows.reserve(M * 2);
    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        const int64_t ui = u[i];
        for (int j = 0; j < M; ++j) {
            if (j == i || col_to_row[j] != -1) continue;
            if (crow[j] - ui - v[j] == 0) {
                row_to_col[i] = j;
                col_to_row[j] = i;
                break;
            }
        }
        if (row_to_col[i] == -1) free_rows.push_back(i);
    }

    if (extra_ms > 0.0) {
        budget_ms = elapsed_ms_now() + extra_ms;
    }

    if (elapsed_ms_now() >= budget_ms) {
        const double ms = elapsed_ms_now();
        return detail::finalize_dual_int_result(
            C, M, u, v, row_to_col, free_rows.empty(), "timed_hungarian", ms, materialize_r);
    }

    // Phase 2: Optional timed JV Reduction Transfer + ARR
    if (use_arr) {
        for (int i = 0; i < M; ++i) {
            if ((i & 31) == 0 && elapsed_ms_now() >= budget_ms) break;
            const int j1 = row_to_col[i];
            if (j1 == -1) continue;
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            int64_t u2 = INF_COST;
            for (int j = 0; j < M; ++j) {
                if (j == i || j == j1) continue;
                int64_t val = crow[j] - v[j];
                if (val < u2) u2 = val;
            }
            int64_t gap = u2 - u[i];
            if (gap > 0) {
                v[j1] -= gap;
                u[i] += gap;
            }
        }

        std::vector<int> next_free;
        next_free.reserve(M);
        bool time_up = (elapsed_ms_now() >= budget_ms);
        for (int pass = 0; pass < 2 && !free_rows.empty() && !time_up; ++pass) {
            next_free.clear();
            int step_budget = 2 * M;
            size_t idx = 0;
            while (idx < free_rows.size()) {
                if ((idx & 31) == 0 && elapsed_ms_now() >= budget_ms) {
                    time_up = true;
                    break;
                }
                const int i = free_rows[idx++];
                if (row_to_col[i] != -1) continue;

                const int64_t* crow = C + static_cast<size_t>(i) * M;
                int64_t u1 = INF_COST, u2 = INF_COST;
                int j1 = -1, j2 = -1;
                for (int j = 0; j < M; ++j) {
                    if (j == i) continue;
                    int64_t val = crow[j] - v[j];
                    if (val < u2) {
                        if (val >= u1) {
                            u2 = val;
                            j2 = j;
                        } else {
                            u2 = u1;
                            j2 = j1;
                            u1 = val;
                            j1 = j;
                        }
                    }
                }

                u[i] = u1;
                const int i0 = col_to_row[j1];
                if (i0 == -1) {
                    row_to_col[i] = j1;
                    col_to_row[j1] = i;
                } else if (u2 > u1 && step_budget > 0) {
                    --step_budget;
                    v[j1] -= (u2 - u1);
                    u[i] = u2;
                    row_to_col[i] = j1;
                    col_to_row[j1] = i;
                    row_to_col[i0] = -1;
                    free_rows.push_back(i0);
                } else if (u2 == u1 && j2 != -1 && col_to_row[j2] == -1) {
                    row_to_col[i] = j2;
                    col_to_row[j2] = i;
                } else {
                    next_free.push_back(i);
                }
            }
            if (!time_up) free_rows.swap(next_free);
        }

        // Tighten any remaining free rows where budget allows (monotonically increases L(u,v))
        for (int i = 0; i < M; ++i) {
            if (row_to_col[i] != -1) continue;
            if ((i & 31) == 0 && elapsed_ms_now() >= budget_ms) break;
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            int64_t u1 = INF_COST;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t val = crow[j] - v[j];
                if (val < u1) u1 = val;
            }
            u[i] = u1;
        }
    }

    // Phase 3: Time-budgeted shortest augmenting path (Hungarian Dijkstra) steps
    std::vector<int64_t> dist(M);
    std::vector<int> pred(M);
    std::vector<uint8_t> visited(M);
    std::vector<int> visited_cols;
    visited_cols.reserve(M);

    bool aborted_midway = false;
    for (int i0 = 0; i0 < M; ++i0) {
        if (row_to_col[i0] != -1) continue;
        if (elapsed_ms_now() >= budget_ms) {
            aborted_midway = true;
            break;
        }

        std::fill_n(visited.data(), M, static_cast<uint8_t>(0));
        visited_cols.clear();
        const int64_t* row0 = C + static_cast<size_t>(i0) * M;
        const int64_t u0 = u[i0];
        for (int j = 0; j < M; ++j) {
            dist[j] = (j == i0) ? INF_COST : (row0[j] - u0 - v[j]);
            pred[j] = i0;
        }

        int j_free = -1;
        int64_t min_d = INF_COST;
        int step_cnt = 0;
        while (true) {
            if ((++step_cnt & 63) == 0 && elapsed_ms_now() >= budget_ms) {
                aborted_midway = true;
                break;
            }
            int j_best = -1;
            int64_t best_d = INF_COST;
            for (int j = 0; j < M; ++j) {
                if (visited[j]) continue;
                int64_t dj = dist[j];
                if (dj < best_d || (dj == best_d && j_best != -1 &&
                                    col_to_row[j] == -1 && col_to_row[j_best] != -1)) {
                    best_d = dj;
                    j_best = j;
                }
            }
            if (j_best < 0 || best_d >= INF_COST) {
                aborted_midway = true;
                break;
            }
            if (col_to_row[j_best] == -1) {
                j_free = j_best;
                min_d = best_d;
                break;
            }
            visited[j_best] = 1;
            visited_cols.push_back(j_best);

            const int r = col_to_row[j_best];
            const int64_t* crow = C + static_cast<size_t>(r) * M;
            const int64_t ur = u[r];
            for (int j = 0; j < M; ++j) {
                if (visited[j] || j == r) continue;
                int64_t nd = best_d + (crow[j] - ur - v[j]);
                if (nd < dist[j]) {
                    dist[j] = nd;
                    pred[j] = r;
                }
            }
        }

        if (aborted_midway || j_free < 0) break;

        // Atomic dual & primal update (monotonically increases L(u,v) by min_d, keeps dual feasibility)
        u[i0] += min_d;
        for (int jc : visited_cols) {
            int64_t delta = min_d - dist[jc];
            v[jc] -= delta;
            u[col_to_row[jc]] += delta;
        }
        int cur_col = j_free;
        while (true) {
            int r = pred[cur_col];
            int prev_col = row_to_col[r];
            col_to_row[cur_col] = r;
            row_to_col[r] = cur_col;
            if (r == i0) break;
            cur_col = prev_col;
        }
    }

    bool all_matched = true;
    for (int i = 0; i < M; ++i) {
        if (row_to_col[i] == -1) {
            all_matched = false;
            break;
        }
    }

    const double ms = elapsed_ms_now();
    return detail::finalize_dual_int_result(
        C, M, u, v, row_to_col, all_matched, "timed_hungarian", ms, materialize_r);
}

// 3. HodgeRC Pre-screen + SparseAP (exact_verify=true: iterative pricing; false: Method 4 single-pass O(M^2) global dual repair)
inline ReducerResult reduce_hodge_sparse_ap(
    const int64_t* C,
    int M,
    int k_row = 36,
    int k_col = 8,
    bool exact_verify = true,
    bool materialize_r = true,
    double max_wall_ms = 0.0) {
    if (M <= 64 && exact_verify) {
        return reduce_exact_dense_ap(C, M, true, materialize_r, max_wall_ms);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const bool has_deadline = (max_wall_ms > 0.0);
    const auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                   std::chrono::duration<double, std::milli>(max_wall_ms));

    std::vector<int64_t> u, v;
    detail::compute_integer_hodge_duals(C, M, u, v);

    std::vector<int> row_to_col, col_to_row;
    detail::jv_warm_match_and_arr(C, M, u, v, row_to_col, col_to_row);

    int initial_unmatched = 0;
    for (int i = 0; i < M; ++i) {
        if (row_to_col[i] == -1) ++initial_unmatched;
    }
    if (initial_unmatched == 0) {
        const auto t1 = std::chrono::steady_clock::now();
        return detail::finalize_exact_int_result(
            C, M, u, v, row_to_col,
            exact_verify ? "hodge_sparse_ap" : "hodge_sparse_repair",
            std::chrono::duration<double, std::milli>(t1 - t0).count(), materialize_r);
    }

    const int kr = std::min(M - 1, std::max(2, k_row));
    const int kc = std::min(M - 1, std::max(2, k_col));

    std::vector<std::vector<int>> adj(M);
    std::vector<std::pair<int64_t, int>> row_buf(M - 1);

    struct ColTop {
        int count = 0;
        int64_t max_val = -1;
        int max_pos = 0;
        std::vector<std::pair<int64_t, int>> items;
    };
    std::vector<ColTop> col_tops(M);
    for (int j = 0; j < M; ++j) col_tops[j].items.resize(kc);

    for (int i = 0; i < M; ++i) {
        const int64_t* crow = C + static_cast<size_t>(i) * M;
        const int64_t ui = u[i];
        int idx = 0;
        for (int j = 0; j < M; ++j) {
            if (j == i) continue;
            int64_t rc = crow[j] - ui - v[j];
            row_buf[idx++] = {rc, j};

            auto& ct = col_tops[j];
            if (ct.count < kc) {
                ct.items[ct.count] = {rc, i};
                if (ct.count == 0 || rc > ct.max_val) {
                    ct.max_val = rc;
                    ct.max_pos = ct.count;
                }
                ct.count++;
            } else if (rc < ct.max_val) {
                ct.items[ct.max_pos] = {rc, i};
                int64_t new_max = ct.items[0].first;
                int new_pos = 0;
                for (int t = 1; t < kc; ++t) {
                    if (ct.items[t].first > new_max) {
                        new_max = ct.items[t].first;
                        new_pos = t;
                    }
                }
                ct.max_val = new_max;
                ct.max_pos = new_pos;
            }
        }
        std::nth_element(row_buf.begin(), row_buf.begin() + kr, row_buf.end());
        adj[i].reserve(kr + kc + 8);
        for (int t = 0; t < kr; ++t) {
            adj[i].push_back(row_buf[t].second);
        }
    }

    for (int j = 0; j < M; ++j) {
        const auto& ct = col_tops[j];
        for (int t = 0; t < ct.count; ++t) {
            adj[ct.items[t].second].push_back(j);
        }
    }
    for (int i = 0; i < M; ++i) {
        if (row_to_col[i] != -1) adj[i].push_back(row_to_col[i]);
    }
    std::vector<int> dedup_stamp(M, 0);
    int cur_dedup = 0;
    for (int i = 0; i < M; ++i) {
        ++cur_dedup;
        auto& vec = adj[i];
        size_t write = 0;
        for (int col : vec) {
            if (dedup_stamp[col] != cur_dedup) {
                dedup_stamp[col] = cur_dedup;
                vec[write++] = col;
            }
        }
        vec.resize(write);
    }

    std::vector<int64_t> s_dist(M, 0);
    std::vector<int> s_pred(M, -1);
    std::vector<int> dist_stamp(M, 0);
    std::vector<int> vis_stamp(M, 0);
    int stamp = 0;
    std::vector<int> visited_cols;
    visited_cols.reserve(M);

    std::vector<int64_t> d_dist(M);
    std::vector<int> d_pred(M);
    std::vector<uint8_t> d_visited(M);

    using HeapNode = std::pair<int64_t, int>;
    std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> pq;

    auto sparse_augment = [&](int i0) -> bool {
        ++stamp;
        if (stamp >= std::numeric_limits<int>::max() - 2) {
            std::fill(dist_stamp.begin(), dist_stamp.end(), 0);
            std::fill(vis_stamp.begin(), vis_stamp.end(), 0);
            stamp = 1;
        }
        visited_cols.clear();
        while (!pq.empty()) pq.pop();

        const int64_t* row0 = C + static_cast<size_t>(i0) * M;
        const int64_t u0 = u[i0];
        for (int j : adj[i0]) {
            int64_t rc = row0[j] - u0 - v[j];
            if (rc < 0) rc = 0;
            dist_stamp[j] = stamp;
            s_dist[j] = rc;
            s_pred[j] = i0;
            pq.push({rc, j});
        }

        int j_free = -1;
        int64_t min_d = INF_COST;

        while (!pq.empty()) {
            auto [d, j] = pq.top();
            pq.pop();
            if (vis_stamp[j] == stamp) continue;
            if (d > s_dist[j]) continue;

            if (col_to_row[j] == -1) {
                j_free = j;
                min_d = d;
                break;
            }

            vis_stamp[j] = stamp;
            visited_cols.push_back(j);

            const int r = col_to_row[j];
            const int64_t* crow = C + static_cast<size_t>(r) * M;
            const int64_t ur = u[r];
            for (int j2 : adj[r]) {
                if (vis_stamp[j2] == stamp) continue;
                int64_t rc = crow[j2] - ur - v[j2];
                if (rc < 0) rc = 0;
                int64_t nd = d + rc;
                if (dist_stamp[j2] != stamp || nd < s_dist[j2]) {
                    dist_stamp[j2] = stamp;
                    s_dist[j2] = nd;
                    s_pred[j2] = r;
                    pq.push({nd, j2});
                }
            }
        }

        if (j_free < 0) return false;

        u[i0] += min_d;
        for (int jc : visited_cols) {
            int64_t delta = min_d - s_dist[jc];
            v[jc] -= delta;
            u[col_to_row[jc]] += delta;
        }

        int cur_col = j_free;
        while (true) {
            int r = s_pred[cur_col];
            int prev_col = row_to_col[r];
            col_to_row[cur_col] = r;
            row_to_col[r] = cur_col;
            if (r == i0) break;
            cur_col = prev_col;
        }
        return true;
    };

    auto dense_pricing_repair = [&]() -> int {
        int unmatched_cnt = 0;
        std::vector<std::pair<int64_t, int>> negs;
        negs.reserve(32);

        for (int i = 0; i < M; ++i) {
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            const int64_t ui = u[i];
            int64_t min_rc = 0;
            negs.clear();

            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t rc = crow[j] - ui - v[j];
                if (rc < 0) {
                    if (rc < min_rc) min_rc = rc;
                    negs.push_back({rc, j});
                }
            }

            if (min_rc < 0) {
                if (negs.size() > 16) {
                    std::nth_element(negs.begin(), negs.begin() + 16, negs.end());
                    negs.resize(16);
                }
                ++cur_dedup;
                for (int col : adj[i]) dedup_stamp[col] = cur_dedup;
                for (const auto& [rc_val, col] : negs) {
                    if (dedup_stamp[col] != cur_dedup) {
                        dedup_stamp[col] = cur_dedup;
                        adj[i].push_back(col);
                    }
                }
                u[i] += min_rc;
                int c = row_to_col[i];
                if (c != -1) {
                    col_to_row[c] = -1;
                    row_to_col[i] = -1;
                }
            }
            if (row_to_col[i] == -1) {
                ++unmatched_cnt;
            }
        }
        return unmatched_cnt;
    };

    if (!exact_verify) {
        // Method 4: 1-Pass Sparse AP + Two-Sided O(M^2) Global Dual Repair (zero dense O(M^3) fallback)
        for (int i = 0; i < M; ++i) {
            if (row_to_col[i] == -1) {
                sparse_augment(i);
            }
        }
        // Pass 1 (Row Repair): restores global dual feasibility C[i,j] - u[i] - v[j] >= 0 for all i != j
        // Pass 2 (Col Tightening): v[j] = min_{i != j} (C[i,j] - u[i]) recovers any slack lost on v[j]!
        std::vector<int64_t> col_min(M, INF_COST);
        for (int i = 0; i < M; ++i) {
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            int64_t rmin = INF_COST;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t val = crow[j] - v[j];
                if (val < rmin) rmin = val;
            }
            u[i] = rmin;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t v_cand = crow[j] - rmin;
                if (v_cand < col_min[j]) col_min[j] = v_cand;
            }
        }
        v = std::move(col_min);

        // Re-match tight zero-RC edges in O(M^2) for diagnostics
        std::fill(row_to_col.begin(), row_to_col.end(), -1);
        std::fill(col_to_row.begin(), col_to_row.end(), -1);
        bool all_ok = true;
        for (int i = 0; i < M; ++i) {
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            const int64_t ui = u[i];
            for (int j = 0; j < M; ++j) {
                if (j == i || col_to_row[j] != -1) continue;
                if (crow[j] - ui - v[j] == 0) {
                    row_to_col[i] = j;
                    col_to_row[j] = i;
                    break;
                }
            }
            if (row_to_col[i] == -1) all_ok = false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        return detail::finalize_dual_int_result(
            C, M, u, v, row_to_col, all_ok, "hodge_sparse_repair",
            std::chrono::duration<double, std::milli>(t1 - t0).count(), materialize_r);
    }

    const int max_pricing_rounds = 10;
    bool timed_out = false;
    for (int round = 0; round <= max_pricing_rounds; ++round) {
        int sparse_failed_cnt = 0;
        for (int i = 0; i < M; ++i) {
            if (row_to_col[i] != -1) continue;
            if (has_deadline && (i & 15) == 0 && std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                break;
            }
            if (!sparse_augment(i)) {
                ++sparse_failed_cnt;
            }
        }
        if (timed_out) break;

        int unmatched = dense_pricing_repair();
        if (unmatched == 0) {
            break;
        }

        if (sparse_failed_cnt > 0 || round == max_pricing_rounds) {
            for (int i = 0; i < M; ++i) {
                if (row_to_col[i] == -1) {
                    if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                        timed_out = true;
                        break;
                    }
                    if (!detail::dense_dijkstra_augment(
                            C, M, i, u, v, row_to_col, col_to_row,
                            d_dist, d_pred, d_visited, visited_cols, &adj,
                            has_deadline ? &deadline : nullptr)) {
                        timed_out = true;
                        break;
                    }
                }
            }
            break;
        }
    }

    if (timed_out) {
        std::vector<int64_t> col_min(M, INF_COST);
        for (int i = 0; i < M; ++i) {
            const int64_t* crow = C + static_cast<size_t>(i) * M;
            int64_t rmin = INF_COST;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t val = crow[j] - v[j];
                if (val < rmin) rmin = val;
            }
            u[i] = rmin;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                int64_t vc = crow[j] - rmin;
                if (vc < col_min[j]) col_min[j] = vc;
            }
        }
        v = std::move(col_min);
        const auto t1 = std::chrono::steady_clock::now();
        return detail::finalize_dual_int_result(
            C, M, u, v, row_to_col, false, "hodge_sparse_ap",
            std::chrono::duration<double, std::milli>(t1 - t0).count(), materialize_r);
    }

    const auto t1 = std::chrono::steady_clock::now();
    return detail::finalize_exact_int_result(
        C, M, u, v, row_to_col, "hodge_sparse_ap",
        std::chrono::duration<double, std::milli>(t1 - t0).count(), materialize_r);
}

// 4. Scale-Adaptive Hybrid & Multi-Method Dual Reducer
inline ReducerResult reduce_matrix(
    const int64_t* C, int M, const ReducerConfig& cfg, bool is_global) {
    const bool mat_r = cfg.materialize_r;
    const double cap_ms = is_global ? cfg.max_wall_ms : 0.0;
    switch (cfg.mode) {
        case ReducerMode::ExactDense:
            return reduce_exact_dense_ap(C, M, true, mat_r, cap_ms);
        case ReducerMode::ExactClassic:
            return reduce_exact_dense_ap(C, M, false, mat_r, cap_ms);
        case ReducerMode::SparseAP:
            return (M <= 64) ? reduce_exact_dense_ap(C, M, true, mat_r, cap_ms)
                             : reduce_hodge_sparse_ap(C, M, cfg.sparse_k_row, cfg.sparse_k_col, true, mat_r, cap_ms);
        case ReducerMode::SparseRepair:
            return reduce_hodge_sparse_ap(C, M, cfg.sparse_k_row, cfg.sparse_k_col, false, mat_r, cap_ms);
        case ReducerMode::TimedHungarian:
            return reduce_timed_hungarian(
                C, M, cfg.dual_budget_ms, cfg.timed_use_hodge, cfg.timed_use_arr, mat_r, cfg.dual_extra_ms);
        case ReducerMode::HodgeRC:
            return reduce_hodge_rc(C, M, mat_r);
        case ReducerMode::SimpleRC:
            return reduce_simple_rc(C, M, mat_r);
        case ReducerMode::Hybrid:
        default: {
            const bool use_exact = is_global ? ((M - 1) <= cfg.m_th_global) : (M < cfg.m_th_recon);
            if (use_exact) {
                if (M <= cfg.dense_switch_th) {
                    return reduce_exact_dense_ap(C, M, true, mat_r, cap_ms);
                }
                return reduce_hodge_sparse_ap(C, M, cfg.sparse_k_row, cfg.sparse_k_col, true, mat_r, cap_ms);
            }
            return reduce_hodge_rc(C, M, mat_r);
        }
    }
}

}  // namespace sahid
