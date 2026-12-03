#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "nwfsp_instance.hpp"
#include "reducer.hpp"

namespace sahid {

struct LocalSearchConfig {
    int k_cand = 20;            // Top-K candidate predecessors/successors (Item 2: 15~20)
    int ms_window = 8;          // Sliding-window Held-Karp width w (Item 2: 6~8, max 13)
    int ms_top_b = 20;          // Max number of worst bad edges to target per MS pass (Item 2: 10~20)
    bool enable_1_insert = true;
    bool enable_2_insert = true;
    bool enable_ms = true;
    double zero_eps = 1e-9;     // Threshold for considering r_e > 0
};

struct LocalSearchStats {
    int64_t moves_1_insert = 0;
    int64_t moves_2_insert = 0;
    int64_t moves_ms = 0;
    int64_t ms_windows_solved = 0;
    int64_t ls_calls = 0;
};

// Exact Held-Karp DP for a fixed-endpoint window W[0..w-1] anchored between L_node and R_node.
inline int64_t solve_anchored_held_karp(
    const int64_t* C_raw,
    int L_stride,
    int L_node,
    int R_node,
    const int* W,
    int w,
    int* out_order,
    std::vector<int64_t>& dp,
    std::vector<int8_t>& parent) {
    if (w <= 0) return C_raw[static_cast<size_t>(L_node) * L_stride + R_node];
    if (w == 1) {
        out_order[0] = W[0];
        return C_raw[static_cast<size_t>(L_node) * L_stride + W[0]] +
               C_raw[static_cast<size_t>(W[0]) * L_stride + R_node];
    }

    int64_t sub[16][16];
    int64_t entry_c[16];
    int64_t exit_c[16];
    for (int i = 0; i < w; ++i) {
        entry_c[i] = C_raw[static_cast<size_t>(L_node) * L_stride + W[i]];
        exit_c[i] = C_raw[static_cast<size_t>(W[i]) * L_stride + R_node];
        const int64_t* crow = C_raw + static_cast<size_t>(W[i]) * L_stride;
        for (int j = 0; j < w; ++j) {
            sub[i][j] = crow[W[j]];
        }
    }

    const int full_mask = (1 << w) - 1;
    const size_t table_sz = static_cast<size_t>(1 << w) * w;
    if (dp.size() < table_sz) {
        dp.resize(table_sz);
        parent.resize(table_sz);
    }
    std::fill_n(dp.data(), table_sz, INF_COST);

    for (int j = 0; j < w; ++j) {
        const size_t idx = static_cast<size_t>(1 << j) * w + j;
        dp[idx] = entry_c[j];
        parent[idx] = -1;
    }

    for (int mask = 1; mask < full_mask; ++mask) {
        const size_t base = static_cast<size_t>(mask) * w;
        int m_last = mask;
        while (m_last) {
            const int last = __builtin_ctz(m_last);
            m_last &= (m_last - 1);
            const int64_t cur = dp[base + last];
            if (cur >= INF_COST) continue;

            int avail = full_mask ^ mask;
            const int64_t* srow = sub[last];
            while (avail) {
                const int nxt = __builtin_ctz(avail);
                avail &= (avail - 1);
                const int nmask = mask | (1 << nxt);
                const size_t nidx = static_cast<size_t>(nmask) * w + nxt;
                const int64_t cand = cur + srow[nxt];
                if (cand < dp[nidx]) {
                    dp[nidx] = cand;
                    parent[nidx] = static_cast<int8_t>(last);
                }
            }
        }
    }

    int best_last = 0;
    int64_t best_cost = INF_COST;
    const size_t full_base = static_cast<size_t>(full_mask) * w;
    for (int j = 0; j < w; ++j) {
        int64_t total = dp[full_base + j] + exit_c[j];
        if (total < best_cost) {
            best_cost = total;
            best_last = j;
        }
    }

    int mask = full_mask;
    int cur = best_last;
    for (int pos = w - 1; pos >= 0; --pos) {
        out_order[pos] = W[cur];
        int p = parent[static_cast<size_t>(mask) * w + cur];
        mask ^= (1 << cur);
        cur = p;
    }
    return best_cost;
}

// Reusable Item-2 Local Search Engine:
//   Top-K Candidate Tables + DLB 1-Insert -> DLB 2-Insert -> Bad-Edge Sliding-Window Held-Karp (MS)
class LocalSearcher {
public:
    LocalSearcher() = default;

    void init(const int64_t* c_raw, const double* r_global, int num_nodes, const LocalSearchConfig& cfg) {
        c_raw_ = c_raw;
        r_global_ = r_global;
        L_ = num_nodes;
        cfg_ = cfg;
        cfg_.ms_window = std::clamp(cfg_.ms_window, 2, 13);

        build_candidate_tables();

        prev_.resize(L_);
        next_.resize(L_);
        dlb1_.resize(L_);
        dlb2_.resize(L_);
        active_.reserve(L_);
        tour_buf_.resize(L_);
        visited_buf_.resize(L_);
        bad_edges_.reserve(L_);
        reset_nodes_.reserve(L_);
    }

    int64_t improve(std::vector<int>& cycle, int64_t initial_cost, LocalSearchStats& stats) {
        ++stats.ls_calls;
        if (L_ <= 2) return initial_cost;

        for (int i = 0; i < L_; ++i) {
            int u = cycle[i];
            int v = cycle[(i + 1) % L_];
            next_[u] = v;
            prev_[v] = u;
        }

        std::fill(dlb1_.begin(), dlb1_.end(), 0);
        std::fill(dlb2_.begin(), dlb2_.end(), 0);

        int64_t cost = initial_cost;

        while (true) {
            bool phase12_improved = true;
            while (phase12_improved) {
                phase12_improved = false;
                if (cfg_.enable_1_insert) {
                    if (run_1_insert(cost, stats)) {
                        phase12_improved = true;
                    }
                }
                if (cfg_.enable_2_insert && L_ >= 4) {
                    if (run_2_insert(cost, stats)) {
                        phase12_improved = true;
                    }
                }
            }

            if (cfg_.enable_ms && L_ >= 3) {
                if (run_bad_edge_ms(cost, stats)) {
                    continue;
                }
            }
            break;
        }

        int cur = 0;
        for (int i = 0; i < L_; ++i) {
            cycle[i] = cur;
            cur = next_[cur];
        }
        return cost;
    }

    const std::vector<int>& pred_candidates(int x) const { return pred_cand_[x]; }
    const std::vector<int>& succ_candidates(int x) const { return succ_cand_[x]; }

private:
    inline int64_t C(int u, int v) const {
        return c_raw_[static_cast<size_t>(u) * L_ + v];
    }

    inline double R(int u, int v) const {
        return r_global_[static_cast<size_t>(u) * L_ + v];
    }

    void build_candidate_tables() {
        const int K = std::min(std::max(1, cfg_.k_cand), std::max(0, L_ - 1));
        pred_cand_.assign(L_, {});
        succ_cand_.assign(L_, {});
        if (K == 0) return;

        std::vector<std::pair<double, int>> buf(L_ - 1);

        for (int i = 0; i < L_; ++i) {
            int idx = 0;
            const double* rrow = r_global_ + static_cast<size_t>(i) * L_;
            for (int q = 0; q < L_; ++q) {
                if (q == i) continue;
                buf[idx++] = {rrow[q], q};
            }
            std::partial_sort(buf.begin(), buf.begin() + K, buf.end());
            succ_cand_[i].resize(K);
            for (int t = 0; t < K; ++t) succ_cand_[i][t] = buf[t].second;
        }

        for (int i = 0; i < L_; ++i) {
            int idx = 0;
            for (int p = 0; p < L_; ++p) {
                if (p == i) continue;
                buf[idx++] = {r_global_[static_cast<size_t>(p) * L_ + i], p};
            }
            std::partial_sort(buf.begin(), buf.begin() + K, buf.end());
            pred_cand_[i].resize(K);
            for (int t = 0; t < K; ++t) pred_cand_[i][t] = buf[t].second;
        }
    }

    inline void reset_dlb_for_node(int node) {
        dlb1_[node] = 0;
        dlb2_[node] = 0;
        dlb2_[prev_[node]] = 0;
    }

    bool run_1_insert(int64_t& cost, LocalSearchStats& stats) {
        bool any_improved = false;

        while (true) {
            active_.clear();
            for (int x = 0; x < L_; ++x) {
                if (!dlb1_[x]) {
                    double awk = R(prev_[x], x) + R(x, next_[x]);
                    active_.push_back({awk, x});
                }
            }
            if (active_.empty()) break;

            std::sort(active_.begin(), active_.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

            bool pass_improved = false;
            for (const auto& [awk_val, x] : active_) {
                if (dlb1_[x]) continue;

                const int u = prev_[x];
                const int v = next_[x];
                const int64_t remove_gain = C(u, v) - C(u, x) - C(x, v);

                int best_p = -1;
                int64_t best_delta = 0;

                for (int p : pred_cand_[x]) {
                    if (p == x || p == u) continue;
                    const int q = next_[p];
                    const int64_t delta = remove_gain + C(p, x) + C(x, q) - C(p, q);
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_p = p;
                    }
                }

                for (int q : succ_cand_[x]) {
                    if (q == x) continue;
                    const int p = prev_[q];
                    if (p == x || p == u) continue;
                    const int64_t delta = remove_gain + C(p, x) + C(x, q) - C(p, q);
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_p = p;
                    }
                }

                if (best_delta < 0) {
                    const int p = best_p;
                    const int q = next_[p];
                    const int prev_u = prev_[u];
                    const int prev_p = prev_[p];

                    next_[u] = v;
                    prev_[v] = u;
                    next_[p] = x;
                    prev_[x] = p;
                    next_[x] = q;
                    prev_[q] = x;

                    cost += best_delta;
                    ++stats.moves_1_insert;
                    pass_improved = true;
                    any_improved = true;

                    dlb1_[u] = dlb2_[u] = 0;
                    dlb1_[v] = dlb2_[v] = 0;
                    dlb1_[p] = dlb2_[p] = 0;
                    dlb1_[q] = dlb2_[q] = 0;
                    dlb1_[x] = dlb2_[x] = 0;
                    dlb2_[prev_u] = 0;
                    dlb2_[prev_p] = 0;
                    dlb2_[prev_[v]] = 0;
                } else {
                    dlb1_[x] = 1;
                }
            }

            if (!pass_improved) break;
        }
        return any_improved;
    }

    bool run_2_insert(int64_t& cost, LocalSearchStats& stats) {
        bool any_improved = false;

        while (true) {
            active_.clear();
            for (int a = 0; a < L_; ++a) {
                if (!dlb2_[a]) {
                    const int b = next_[a];
                    const double awk = R(prev_[a], a) + R(b, next_[b]);
                    active_.push_back({awk, a});
                }
            }
            if (active_.empty()) break;

            std::sort(active_.begin(), active_.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

            bool pass_improved = false;
            for (const auto& [awk_val, a] : active_) {
                if (dlb2_[a]) continue;

                const int b = next_[a];
                const int u = prev_[a];
                const int v = next_[b];
                const int64_t remove_gain = C(u, v) - C(u, a) - C(b, v);

                int best_p = -1;
                int64_t best_delta = 0;

                for (int p : pred_cand_[a]) {
                    if (p == u || p == a || p == b) continue;
                    const int q = next_[p];
                    const int64_t delta = remove_gain + C(p, a) + C(b, q) - C(p, q);
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_p = p;
                    }
                }

                for (int q : succ_cand_[b]) {
                    if (q == a || q == b) continue;
                    const int p = prev_[q];
                    if (p == u || p == a || p == b) continue;
                    const int64_t delta = remove_gain + C(p, a) + C(b, q) - C(p, q);
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_p = p;
                    }
                }

                if (best_delta < 0) {
                    const int p = best_p;
                    const int q = next_[p];
                    const int prev_u = prev_[u];
                    const int prev_p = prev_[p];

                    next_[u] = v;
                    prev_[v] = u;
                    next_[p] = a;
                    prev_[a] = p;
                    next_[b] = q;
                    prev_[q] = b;

                    cost += best_delta;
                    ++stats.moves_2_insert;
                    pass_improved = true;
                    any_improved = true;

                    dlb1_[u] = dlb2_[u] = 0;
                    dlb1_[v] = dlb2_[v] = 0;
                    dlb1_[p] = dlb2_[p] = 0;
                    dlb1_[q] = dlb2_[q] = 0;
                    dlb1_[a] = dlb2_[a] = 0;
                    dlb1_[b] = dlb2_[b] = 0;
                    dlb2_[prev_u] = 0;
                    dlb2_[prev_p] = 0;
                    dlb2_[prev_[v]] = 0;
                } else {
                    dlb2_[a] = 1;
                }
            }

            if (!pass_improved) break;
        }
        return any_improved;
    }

    bool run_bad_edge_ms(int64_t& cost, LocalSearchStats& stats) {
        int cur = 0;
        for (int i = 0; i < L_; ++i) {
            tour_buf_[i] = cur;
            cur = next_[cur];
        }

        if (L_ - 1 <= cfg_.ms_window) {
            const int w = L_ - 1;
            if (w <= 0) return false;
            int W[16] = {}, W_opt[16] = {};
            for (int k = 0; k < w; ++k) W[k] = tour_buf_[k + 1];

            int64_t orig_cost = C(0, W[0]);
            for (int k = 0; k + 1 < w; ++k) orig_cost += C(W[k], W[k + 1]);
            orig_cost += C(W[w - 1], 0);

            int64_t opt_cost = solve_anchored_held_karp(
                c_raw_, L_, 0, 0, W, w, W_opt, dp_buf_, parent_buf_);
            ++stats.ms_windows_solved;

            if (opt_cost < orig_cost) {
                for (int k = 0; k < w; ++k) tour_buf_[k + 1] = W_opt[k];
                cost += (opt_cost - orig_cost);
                ++stats.moves_ms;
                for (int i = 0; i < L_; ++i) {
                    int u = tour_buf_[i];
                    int v = tour_buf_[(i + 1) % L_];
                    next_[u] = v;
                    prev_[v] = u;
                    dlb1_[u] = 0;
                    dlb2_[u] = 0;
                }
                return true;
            }
            return false;
        }

        bad_edges_.clear();
        for (int i = 0; i < L_; ++i) {
            double r_val = R(tour_buf_[i], tour_buf_[(i + 1) % L_]);
            if (r_val > cfg_.zero_eps) {
                bad_edges_.push_back({r_val, i});
            }
        }
        if (bad_edges_.empty()) return false;

        const int B = std::min(static_cast<int>(bad_edges_.size()), cfg_.ms_top_b);
        std::partial_sort(bad_edges_.begin(), bad_edges_.begin() + B, bad_edges_.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        bad_edges_.resize(B);

        const int w = cfg_.ms_window;
        const int left_expand = w / 2 - 1;

        std::fill(visited_buf_.begin(), visited_buf_.end(), 0);
        reset_nodes_.clear();

        int W[16] = {}, W_opt[16] = {}, pos[16] = {};
        bool improved = false;

        for (const auto& [r_val, edge_idx] : bad_edges_) {
            const int next_idx = (edge_idx + 1) % L_;
            if (visited_buf_[edge_idx] && visited_buf_[next_idx]) continue;

            const int start = (edge_idx - left_expand + L_) % L_;
            const int L_idx = (start - 1 + L_) % L_;
            const int R_idx = (start + w) % L_;
            const int L_node = tour_buf_[L_idx];
            const int R_node = tour_buf_[R_idx];

            for (int k = 0; k < w; ++k) {
                pos[k] = (start + k) % L_;
                W[k] = tour_buf_[pos[k]];
                visited_buf_[pos[k]] = 1;
            }

            int64_t orig_cost = C(L_node, W[0]);
            for (int k = 0; k + 1 < w; ++k) orig_cost += C(W[k], W[k + 1]);
            orig_cost += C(W[w - 1], R_node);

            int64_t opt_cost = solve_anchored_held_karp(
                c_raw_, L_, L_node, R_node, W, w, W_opt, dp_buf_, parent_buf_);
            ++stats.ms_windows_solved;

            if (opt_cost < orig_cost) {
                for (int k = 0; k < w; ++k) {
                    tour_buf_[pos[k]] = W_opt[k];
                    reset_nodes_.push_back(W_opt[k]);
                }
                reset_nodes_.push_back(L_node);
                reset_nodes_.push_back(R_node);
                reset_nodes_.push_back(tour_buf_[(L_idx - 1 + L_) % L_]);

                cost += (opt_cost - orig_cost);
                ++stats.moves_ms;
                improved = true;
            }
        }

        if (improved) {
            for (int i = 0; i < L_; ++i) {
                int u = tour_buf_[i];
                int v = tour_buf_[(i + 1) % L_];
                next_[u] = v;
                prev_[v] = u;
            }
            for (int node : reset_nodes_) {
                reset_dlb_for_node(node);
            }
        }

        return improved;
    }

    const int64_t* c_raw_ = nullptr;
    const double* r_global_ = nullptr;
    int L_ = 0;
    LocalSearchConfig cfg_;

    std::vector<std::vector<int>> pred_cand_;
    std::vector<std::vector<int>> succ_cand_;

    std::vector<int> prev_;
    std::vector<int> next_;
    std::vector<uint8_t> dlb1_;
    std::vector<uint8_t> dlb2_;
    std::vector<std::pair<double, int>> active_;
    std::vector<int> tour_buf_;
    std::vector<uint8_t> visited_buf_;
    std::vector<std::pair<double, int>> bad_edges_;
    std::vector<int> reset_nodes_;
    std::vector<int64_t> dp_buf_;
    std::vector<int8_t> parent_buf_;
};

}  // namespace sahid
