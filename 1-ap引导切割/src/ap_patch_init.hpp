#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "nwfsp_instance.hpp"

namespace sahid {

struct PatchInitResult {
    std::vector<int> cycle;       // Canonical (N+1)-node Hamiltonian cycle starting at dummy node 0
    int initial_cycles = 0;       // Number of disjoint cycles in the AP optimal solution
    int64_t patched_cost = 0;     // Makespan right after Karp cycle patching (before LS)
    uint64_t pair_evals = 0;      // Exact number of cross-cycle candidate edge pairs evaluated
};

// Karp's Cycle-Patching Heuristic (faithful C++ port of vfr_solver.py::patch_cycles):
// Given an exact AP primal assignment `successor` of size L = N + 1, repeatedly selects the
// pair of nodes (a, b) belonging to two different disjoint cycles that minimizes the makespan
// increase:
//   delta(a, b) = C(a, succ[b]) + C(b, succ[a]) - C(a, succ[a]) - C(b, succ[b])
// and swaps succ[a] <-> succ[b] until a single Hamiltonian cycle of length L is formed.
// If `random_top_k > 1`, uniformly samples among the `random_top_k` cheapest cross-cycle merges.
inline PatchInitResult patch_cycles_karp(
    const int64_t* c_raw,
    int L,
    const std::vector<int>& successor,
    int random_top_k = 1,
    std::mt19937_64* rng = nullptr,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    bool* timed_out_out = nullptr) {
    if (static_cast<int>(successor.size()) != L) {
        throw std::invalid_argument("patch_cycles_karp: successor length != L");
    }

    std::vector<int> succ = successor;
    std::vector<int> label(L, -1);

    int num_cycles = 0;
    for (int i = 0; i < L; ++i) {
        if (label[i] != -1) continue;
        int cur = i;
        while (label[cur] == -1) {
            label[cur] = num_cycles;
            cur = succ[cur];
            if (cur < 0 || cur >= L) {
                throw std::runtime_error("patch_cycles_karp: invalid successor index");
            }
        }
        ++num_cycles;
    }

    PatchInitResult out;
    out.initial_cycles = num_cycles;

    std::vector<int64_t> link_cost(L);
    std::vector<std::tuple<int64_t, int, int>> top_cands;

    while (num_cycles > 1) {
        if (deadline != nullptr && std::chrono::steady_clock::now() >= *deadline) {
            if (timed_out_out != nullptr) *timed_out_out = true;
            return out;
        }
        for (int a = 0; a < L; ++a) {
            link_cost[a] = c_raw[static_cast<size_t>(a) * L + succ[a]];
        }

        int best_a = -1;
        int best_b = -1;
        int64_t best_delta = INF_COST;

        if (random_top_k <= 1 || rng == nullptr) {
            uint64_t evals = 0;
            for (int a = 0; a < L; ++a) {
                const int la = label[a];
                const int sa = succ[a];
                const int64_t la_cost = link_cost[a];
                const int64_t* row_a = c_raw + static_cast<size_t>(a) * L;
                for (int b = a + 1; b < L; ++b) {
                    if (label[b] == la) continue;
                    ++evals;
                    const int sb = succ[b];
                    const int64_t delta =
                        row_a[sb] + c_raw[static_cast<size_t>(b) * L + sa] - la_cost - link_cost[b];
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_a = a;
                        best_b = b;
                    }
                }
            }
            out.pair_evals += evals;
        } else if (random_top_k <= 16) {
            struct Cand {
                int64_t d;
                int a;
                int b;
            };
            Cand best_k[16];
            int cnt = 0;
            const int k_cap = random_top_k;
            uint64_t evals = 0;
            for (int a = 0; a < L; ++a) {
                const int la = label[a];
                const int sa = succ[a];
                const int64_t la_cost = link_cost[a];
                const int64_t* row_a = c_raw + static_cast<size_t>(a) * L;
                for (int b = a + 1; b < L; ++b) {
                    if (label[b] == la) continue;
                    ++evals;
                    const int sb = succ[b];
                    const int64_t delta =
                        row_a[sb] + c_raw[static_cast<size_t>(b) * L + sa] - la_cost - link_cost[b];
                    if (cnt < k_cap) {
                        int pos = cnt++;
                        while (pos > 0 && delta < best_k[pos - 1].d) {
                            best_k[pos] = best_k[pos - 1];
                            --pos;
                        }
                        best_k[pos] = {delta, a, b};
                    } else if (delta < best_k[cnt - 1].d) {
                        int pos = cnt - 1;
                        while (pos > 0 && delta < best_k[pos - 1].d) {
                            best_k[pos] = best_k[pos - 1];
                            --pos;
                        }
                        best_k[pos] = {delta, a, b};
                    }
                }
            }
            out.pair_evals += evals;
            if (cnt <= 0) {
                throw std::runtime_error("patch_cycles_karp: no cross-cycle merge found");
            }
            std::uniform_int_distribution<int> pick(0, cnt - 1);
            const auto& chosen = best_k[pick(*rng)];
            best_delta = chosen.d;
            best_a = chosen.a;
            best_b = chosen.b;
        } else {
            top_cands.clear();
            top_cands.reserve(static_cast<size_t>(L) * 4);
            uint64_t evals = 0;
            for (int a = 0; a < L; ++a) {
                const int la = label[a];
                const int sa = succ[a];
                const int64_t la_cost = link_cost[a];
                const int64_t* row_a = c_raw + static_cast<size_t>(a) * L;
                for (int b = a + 1; b < L; ++b) {
                    if (label[b] == la) continue;
                    ++evals;
                    const int sb = succ[b];
                    const int64_t delta =
                        row_a[sb] + c_raw[static_cast<size_t>(b) * L + sa] - la_cost - link_cost[b];
                    top_cands.emplace_back(delta, a, b);
                }
            }
            out.pair_evals += evals;
            const int k_eff = std::min(random_top_k, static_cast<int>(top_cands.size()));
            if (k_eff <= 0) {
                throw std::runtime_error("patch_cycles_karp: no cross-cycle merge found");
            }
            std::nth_element(
                top_cands.begin(), top_cands.begin() + (k_eff - 1), top_cands.end(),
                [](const auto& x, const auto& y) { return std::get<0>(x) < std::get<0>(y); });
            std::uniform_int_distribution<int> pick(0, k_eff - 1);
            auto [d_chosen, a_chosen, b_chosen] = top_cands[pick(*rng)];
            best_delta = d_chosen;
            best_a = a_chosen;
            best_b = b_chosen;
        }

        if (best_a < 0 || best_b < 0) {
            throw std::runtime_error("patch_cycles_karp: failed to find cross-cycle pair");
        }

        // Swap successors -> merges cycle(best_a) and cycle(best_b) into one cycle
        std::swap(succ[best_a], succ[best_b]);
        const int keep_lbl = label[best_a];
        const int drop_lbl = label[best_b];
        for (int i = 0; i < L; ++i) {
            if (label[i] == drop_lbl) label[i] = keep_lbl;
        }
        --num_cycles;
    }

    // Extract canonical Hamiltonian cycle starting at dummy node 0
    out.cycle.resize(L);
    std::vector<uint8_t> seen(L, 0);
    int cur = 0;
    int64_t total_cost = 0;
    for (int i = 0; i < L; ++i) {
        if (seen[cur]) {
            throw std::runtime_error("patch_cycles_karp: resulting tour is not Hamiltonian");
        }
        seen[cur] = 1;
        out.cycle[i] = cur;
        int nxt = succ[cur];
        total_cost += c_raw[static_cast<size_t>(cur) * L + nxt];
        cur = nxt;
    }
    if (cur != 0) {
        throw std::runtime_error("patch_cycles_karp: cycle did not close back to dummy node 0");
    }
    out.patched_cost = total_cost;
    return out;
}

// Fast Cycle-Indexed & Best-Partner-Cached Karp Cycle Patching (v2):
// Operates directly on the compressed block graph (size M) using either lazy-built c_virt rows
// (falling back to direct c_raw[tails[a]*L_raw + heads[b]] lookups when a row wasn't materialized
// by AP — avoiding O(M^2) DRAM matrix builds on tiny-cycle patches!) or a prebuilt dense c_virt.
// Complexity:
//   - K == 1: O(M) fast path (0 pair evals)
//   - K == 2: exact |C0| * |C1| <= M^2 / 4 (zero wasted same-cycle iterations!)
//   - K >= 3, rtk == 1: Exact Global-Min Karp with per-node best-partner invalidation cache
//   - K >= 3, rtk > 1: Cycle-pair iteration (zero same-cycle iterations) + O(1) stack top-k
inline PatchInitResult patch_cycles_karp_fast(
    const int64_t* c_raw,
    int L_raw,
    const std::vector<int>& heads,
    const std::vector<int>& tails,
    int64_t* c_virt,
    uint8_t* row_built,
    int M,
    const std::vector<int>& successor,
    int random_top_k = 1,
    std::mt19937_64* rng = nullptr,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    bool* timed_out_out = nullptr,
    uint64_t* extra_rows_built_out = nullptr,
    double* extra_build_ms_out = nullptr) {
    if (static_cast<int>(successor.size()) != M) {
        throw std::invalid_argument("patch_cycles_karp_fast: successor length != M");
    }

    auto cost_ab = [&](int a, int b) -> int64_t {
        if (c_virt != nullptr && (row_built == nullptr || row_built[a])) {
            return c_virt[static_cast<size_t>(a) * M + b];
        }
        return c_raw[static_cast<size_t>(tails[a]) * L_raw + heads[b]];
    };

    std::vector<int> succ = successor;
    std::vector<int> label(M, -1);
    std::vector<std::vector<int>> cycs;
    cycs.reserve(16);

    for (int i = 0; i < M; ++i) {
        if (label[i] != -1) continue;
        const int cid = static_cast<int>(cycs.size());
        cycs.emplace_back();
        auto& nodes = cycs.back();
        int cur = i;
        while (label[cur] == -1) {
            label[cur] = cid;
            nodes.push_back(cur);
            cur = succ[cur];
            if (cur < 0 || cur >= M) {
                throw std::runtime_error("patch_cycles_karp_fast: invalid successor index");
            }
        }
    }

    int num_cycles = static_cast<int>(cycs.size());
    PatchInitResult out;
    out.initial_cycles = num_cycles;

    if (num_cycles > 1) {
        // Only materialize contiguous M x M cache when pair work exceeds row-build DRAM cost!
        const bool tiny_two_cycle =
            (num_cycles == 2 &&
             static_cast<int>(std::min(cycs[0].size(), cycs[1].size())) * 4 < M);
        std::vector<int64_t> local_mat;
        const int64_t* mat = c_virt;
        if (!tiny_two_cycle) {
            const auto tb0 = (extra_build_ms_out != nullptr)
                                 ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
            if (c_virt == nullptr) {
                local_mat.resize(static_cast<size_t>(M) * M);
                for (int a = 0; a < M; ++a) {
                    const int64_t* raw_row = c_raw + static_cast<size_t>(tails[a]) * L_raw;
                    int64_t* vrow = local_mat.data() + static_cast<size_t>(a) * M;
                    for (int b = 0; b < M; ++b) vrow[b] = raw_row[heads[b]];
                    vrow[a] = INF_COST;
                }
                mat = local_mat.data();
                if (extra_rows_built_out != nullptr) *extra_rows_built_out += M;
            } else if (row_built != nullptr) {
                uint64_t added = 0;
                for (int a = 0; a < M; ++a) {
                    if (!row_built[a]) {
                        row_built[a] = 1;
                        ++added;
                        const int64_t* raw_row = c_raw + static_cast<size_t>(tails[a]) * L_raw;
                        int64_t* vrow = c_virt + static_cast<size_t>(a) * M;
                        for (int b = 0; b < M; ++b) vrow[b] = raw_row[heads[b]];
                        vrow[a] = INF_COST;
                    }
                }
                if (extra_rows_built_out != nullptr) *extra_rows_built_out += added;
                mat = c_virt;
            }
            if (extra_build_ms_out != nullptr) {
                *extra_build_ms_out +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
            }
        }

        std::vector<int64_t> link_cost(M);
        if (!tiny_two_cycle) {
            for (int a = 0; a < M; ++a) link_cost[a] = mat[static_cast<size_t>(a) * M + succ[a]];
        } else {
            for (int a = 0; a < M; ++a) link_cost[a] = cost_ab(a, succ[a]);
        }

        if (num_cycles == 2) {
            // Exact single-merge bipartite scan: |C0| * |C1| <= M^2 / 4 (zero same-cycle checks!)
            const auto& c0 = (cycs[0].size() <= cycs[1].size()) ? cycs[0] : cycs[1];
            const auto& c1 = (cycs[0].size() <= cycs[1].size()) ? cycs[1] : cycs[0];
            int best_a = -1, best_b = -1;
            int64_t best_delta = INF_COST;
            uint64_t evals = static_cast<uint64_t>(c0.size()) * static_cast<uint64_t>(c1.size());

            if (tiny_two_cycle) {
                if (random_top_k <= 1 || rng == nullptr) {
                    for (int a : c0) {
                        const int sa = succ[a];
                        const int64_t la_cost = link_cost[a];
                        const int64_t* raw_a = c_raw + static_cast<size_t>(tails[a]) * L_raw;
                        const int head_sa = heads[sa];
                        for (int b : c1) {
                            const int sb = succ[b];
                            const int64_t delta =
                                raw_a[heads[sb]] +
                                c_raw[static_cast<size_t>(tails[b]) * L_raw + head_sa] -
                                la_cost - link_cost[b];
                            if (delta < best_delta) {
                                best_delta = delta;
                                best_a = a;
                                best_b = b;
                            }
                        }
                    }
                } else {
                    struct Cand { int64_t d; int a; int b; };
                    Cand best_k[16];
                    const int k_cap = std::min(16, random_top_k);
                    int cnt = 0;
                    for (int a : c0) {
                        const int sa = succ[a];
                        const int64_t la_cost = link_cost[a];
                        const int64_t* raw_a = c_raw + static_cast<size_t>(tails[a]) * L_raw;
                        const int head_sa = heads[sa];
                        for (int b : c1) {
                            const int sb = succ[b];
                            const int64_t delta =
                                raw_a[heads[sb]] +
                                c_raw[static_cast<size_t>(tails[b]) * L_raw + head_sa] -
                                la_cost - link_cost[b];
                            if (cnt < k_cap) {
                                int pos = cnt++;
                                while (pos > 0 && delta < best_k[pos - 1].d) { best_k[pos] = best_k[pos - 1]; --pos; }
                                best_k[pos] = {delta, a, b};
                            } else if (delta < best_k[cnt - 1].d) {
                                int pos = cnt - 1;
                                while (pos > 0 && delta < best_k[pos - 1].d) { best_k[pos] = best_k[pos - 1]; --pos; }
                                best_k[pos] = {delta, a, b};
                            }
                        }
                    }
                    std::uniform_int_distribution<int> pick(0, cnt - 1);
                    const auto& ch = best_k[pick(*rng)];
                    best_a = ch.a; best_b = ch.b;
                }
            } else if (random_top_k <= 1 || rng == nullptr) {
                for (int a : c0) {
                    const int sa = succ[a];
                    const int64_t la_cost = link_cost[a];
                    const int64_t* row_a = mat + static_cast<size_t>(a) * M;
                    for (int b : c1) {
                        const int sb = succ[b];
                        const int64_t delta =
                            row_a[sb] + mat[static_cast<size_t>(b) * M + sa] - la_cost - link_cost[b];
                        if (delta < best_delta) {
                            best_delta = delta;
                            best_a = a;
                            best_b = b;
                        }
                    }
                }
            } else {
                struct Cand { int64_t d; int a; int b; };
                Cand best_k[16];
                const int k_cap = std::min(16, random_top_k);
                int cnt = 0;
                for (int a : c0) {
                    const int sa = succ[a];
                    const int64_t la_cost = link_cost[a];
                    const int64_t* row_a = mat + static_cast<size_t>(a) * M;
                    for (int b : c1) {
                        const int sb = succ[b];
                        const int64_t delta =
                            row_a[sb] + mat[static_cast<size_t>(b) * M + sa] - la_cost - link_cost[b];
                        if (cnt < k_cap) {
                            int pos = cnt++;
                            while (pos > 0 && delta < best_k[pos - 1].d) { best_k[pos] = best_k[pos - 1]; --pos; }
                            best_k[pos] = {delta, a, b};
                        } else if (delta < best_k[cnt - 1].d) {
                            int pos = cnt - 1;
                            while (pos > 0 && delta < best_k[pos - 1].d) { best_k[pos] = best_k[pos - 1]; --pos; }
                            best_k[pos] = {delta, a, b};
                        }
                    }
                }
                std::uniform_int_distribution<int> pick(0, cnt - 1);
                const auto& ch = best_k[pick(*rng)];
                best_a = ch.a; best_b = ch.b;
            }
            out.pair_evals += evals;
            std::swap(succ[best_a], succ[best_b]);
        } else if (random_top_k <= 1 || rng == nullptr) {
            // Exact Global-Min Karp with per-node best cross-cycle partner invalidation cache (branchless L1/L2 mat)!
            std::vector<int64_t> best_d(M, INF_COST);
            std::vector<int> best_p(M, -1);
            std::vector<uint8_t> alive_cyc(cycs.size(), 1);
            const int n_init_cycs = static_cast<int>(cycs.size());

            uint64_t evals = 0;
            for (int c1 = 0; c1 < n_init_cycs; ++c1) {
                for (int c2 = c1 + 1; c2 < n_init_cycs; ++c2) {
                    const auto& n1 = cycs[c1];
                    const auto& n2 = cycs[c2];
                    evals += static_cast<uint64_t>(n1.size()) * static_cast<uint64_t>(n2.size());
                    for (int a : n1) {
                        const int sa = succ[a];
                        const int64_t la_cost = link_cost[a];
                        const int64_t* row_a = mat + static_cast<size_t>(a) * M;
                        int64_t bd_a = best_d[a];
                        int bp_a = best_p[a];
                        for (int b : n2) {
                            const int sb = succ[b];
                            const int64_t delta =
                                row_a[sb] + mat[static_cast<size_t>(b) * M + sa] - la_cost - link_cost[b];
                            if (delta < bd_a) { bd_a = delta; bp_a = b; }
                            if (delta < best_d[b]) { best_d[b] = delta; best_p[b] = a; }
                        }
                        best_d[a] = bd_a;
                        best_p[a] = bp_a;
                    }
                }
            }
            out.pair_evals += evals;

            auto recompute_node = [&](int x) {
                const int lx = label[x];
                const int sx = succ[x];
                const int64_t lx_cost = link_cost[x];
                const int64_t* row_x = mat + static_cast<size_t>(x) * M;
                int64_t bd = INF_COST;
                int bp = -1;
                uint64_t loc_ev = 0;
                for (int cid = 0; cid < n_init_cycs; ++cid) {
                    if (!alive_cyc[cid] || cid == lx) continue;
                    const auto& oth = cycs[cid];
                    loc_ev += static_cast<uint64_t>(oth.size());
                    for (int y : oth) {
                        const int sy = succ[y];
                        const int64_t delta =
                            row_x[sy] + mat[static_cast<size_t>(y) * M + sx] - lx_cost - link_cost[y];
                        if (delta < bd) { bd = delta; bp = y; }
                    }
                }
                best_d[x] = bd;
                best_p[x] = bp;
                out.pair_evals += loc_ev;
            };

            while (num_cycles > 1) {
                if (deadline != nullptr && std::chrono::steady_clock::now() >= *deadline) {
                    if (timed_out_out != nullptr) *timed_out_out = true;
                    return out;
                }
                int best_a = -1, best_b = -1;
                int64_t best_delta = INF_COST;
                for (int a = 0; a < M; ++a) {
                    if (best_d[a] < best_delta) {
                        best_delta = best_d[a];
                        best_a = a;
                        best_b = best_p[a];
                    }
                }
                if (best_a < 0 || best_b < 0) {
                    throw std::runtime_error("patch_cycles_karp_fast: failed to find cross-cycle pair");
                }

                std::swap(succ[best_a], succ[best_b]);
                link_cost[best_a] = mat[static_cast<size_t>(best_a) * M + succ[best_a]];
                link_cost[best_b] = mat[static_cast<size_t>(best_b) * M + succ[best_b]];

                int keep_c = label[best_a];
                int drop_c = label[best_b];
                if (cycs[keep_c].size() < cycs[drop_c].size()) std::swap(keep_c, drop_c);
                alive_cyc[drop_c] = 0;
                for (int v : cycs[drop_c]) {
                    label[v] = keep_c;
                    cycs[keep_c].push_back(v);
                }
                cycs[drop_c].clear();
                --num_cycles;
                if (num_cycles == 1) break;

                const int sa = succ[best_a], sb = succ[best_b];
                const int64_t la_c = link_cost[best_a], lb_c = link_cost[best_b];
                const int64_t* row_ba = mat + static_cast<size_t>(best_a) * M;
                const int64_t* row_bb = mat + static_cast<size_t>(best_b) * M;
                uint64_t upd_ev = 0;
                for (int x = 0; x < M; ++x) {
                    const int lx = label[x];
                    const int px = best_p[x];
                    const bool invalid = (x == best_a || x == best_b || px == best_a || px == best_b ||
                                          px < 0 || label[px] == lx);
                    if (invalid) {
                        recompute_node(x);
                    } else if (lx != keep_c) {
                        const int sx = succ[x];
                        const int64_t lx_c = link_cost[x];
                        const int64_t* row_x = mat + static_cast<size_t>(x) * M;
                        const int64_t da = row_x[sa] + row_ba[sx] - lx_c - la_c;
                        const int64_t db = row_x[sb] + row_bb[sx] - lx_c - lb_c;
                        upd_ev += 2;
                        if (da < best_d[x]) { best_d[x] = da; best_p[x] = best_a; }
                        if (db < best_d[x]) { best_d[x] = db; best_p[x] = best_b; }
                    }
                }
                out.pair_evals += upd_ev;
            }
        } else {
            // K >= 3 randomized top-k escape: cycle-pair loop (branchless L1/L2 mat) + stack top-k
            std::vector<uint8_t> alive_cyc(cycs.size(), 1);
            const int n_init_cycs = static_cast<int>(cycs.size());
            struct Cand { int64_t d; int a; int b; };
            const int k_cap = std::min(16, random_top_k);
            while (num_cycles > 1) {
                if (deadline != nullptr && std::chrono::steady_clock::now() >= *deadline) {
                    if (timed_out_out != nullptr) *timed_out_out = true;
                    return out;
                }
                Cand best_k[16];
                int cnt = 0;
                uint64_t evals = 0;
                for (int c1 = 0; c1 < n_init_cycs; ++c1) {
                    if (!alive_cyc[c1]) continue;
                    for (int c2 = c1 + 1; c2 < n_init_cycs; ++c2) {
                        if (!alive_cyc[c2]) continue;
                        const auto& n1 = cycs[c1];
                        const auto& n2 = cycs[c2];
                        evals += static_cast<uint64_t>(n1.size()) * static_cast<uint64_t>(n2.size());
                        for (int a : n1) {
                            const int sa = succ[a];
                            const int64_t la_cost = link_cost[a];
                            const int64_t* row_a = mat + static_cast<size_t>(a) * M;
                            for (int b : n2) {
                                const int sb = succ[b];
                                const int64_t delta =
                                    row_a[sb] + mat[static_cast<size_t>(b) * M + sa] - la_cost - link_cost[b];
                                if (cnt < k_cap) {
                                    int pos = cnt++;
                                    while (pos > 0 && delta < best_k[pos - 1].d) { best_k[pos] = best_k[pos - 1]; --pos; }
                                    best_k[pos] = {delta, a, b};
                                } else if (delta < best_k[cnt - 1].d) {
                                    int pos = cnt - 1;
                                    while (pos > 0 && delta < best_k[pos - 1].d) { best_k[pos] = best_k[pos - 1]; --pos; }
                                    best_k[pos] = {delta, a, b};
                                }
                            }
                        }
                    }
                }
                out.pair_evals += evals;
                std::uniform_int_distribution<int> pick(0, cnt - 1);
                const auto& chosen = best_k[pick(*rng)];
                const int best_a = chosen.a, best_b = chosen.b;
                std::swap(succ[best_a], succ[best_b]);
                link_cost[best_a] = mat[static_cast<size_t>(best_a) * M + succ[best_a]];
                link_cost[best_b] = mat[static_cast<size_t>(best_b) * M + succ[best_b]];

                int keep_c = label[best_a], drop_c = label[best_b];
                if (cycs[keep_c].size() < cycs[drop_c].size()) std::swap(keep_c, drop_c);
                alive_cyc[drop_c] = 0;
                for (int v : cycs[drop_c]) {
                    label[v] = keep_c;
                    cycs[keep_c].push_back(v);
                }
                cycs[drop_c].clear();
                --num_cycles;
            }
        }
    }

    // Extract canonical Hamiltonian cycle starting at block 0
    out.cycle.resize(M);
    std::vector<uint8_t> seen(M, 0);
    int cur = 0;
    int64_t total_cost = 0;
    for (int i = 0; i < M; ++i) {
        if (seen[cur]) {
            throw std::runtime_error("patch_cycles_karp_fast: resulting tour is not Hamiltonian");
        }
        seen[cur] = 1;
        out.cycle[i] = cur;
        const int nxt = succ[cur];
        total_cost += cost_ab(cur, nxt);
        cur = nxt;
    }
    if (cur != 0) {
        throw std::runtime_error("patch_cycles_karp_fast: cycle did not close back to node 0");
    }
    out.patched_cost = total_cost;
    return out;
}

}  // namespace sahid
