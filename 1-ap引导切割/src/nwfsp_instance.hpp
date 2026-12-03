#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace sahid {

constexpr int64_t INF_COST = (1LL << 50);

// No-Wait Flow Shop Scheduling Problem (NWFSP) instance minimizing makespan C_max.
// Jobs are 1-indexed in the ATSP formulation:
//   node 0       = dummy start/end node (processing times all 0)
//   nodes 1..N   = real jobs 0..N-1 in proc_time[]
//
// Start-to-start no-wait delay between consecutive jobs i -> j:
//   d_ss(i, j) = max_{1 <= k <= M} ( P[i][k] - P[j][k-1] )
// where P[i][k] = sum_{h=0}^{k-1} p[i][h], P[i][0] = 0, P[i][M] = total_p[i].
// Boundary with dummy node 0:
//   d_ss(0, j) = 0
//   d_ss(i, 0) = sum_{h=0}^{M-1} p[i][h]
// For any permutation pi = (pi_1, ..., pi_N) of {1..N}:
//   C_max(pi) = d_ss(0, pi_1) + sum_{t=1}^{N-1} d_ss(pi_t, pi_{t+1}) + d_ss(pi_N, 0).
struct NwfspInstance {
    int num_jobs = 0;      // N
    int num_machines = 0;  // M
    std::string name;

    // Flat processing times: proc[job * num_machines + mach], job in [0, N-1]
    std::vector<int64_t> proc;

    // Flat ATSP raw cost matrix of size (N+1) x (N+1), indexed [u * (N+1) + v]
    // Diagonal entries are set to INF_COST.
    std::vector<int64_t> c_raw;
    double dist_build_ms = 0.0;

    int num_nodes() const { return num_jobs + 1; }

    inline int64_t p(int job0, int mach) const {
        return proc[static_cast<size_t>(job0) * num_machines + mach];
    }

    inline int64_t cost(int u, int v) const {
        return c_raw[static_cast<size_t>(u) * (num_jobs + 1) + v];
    }

    // Build exact (N+1) x (N+1) ATSP distance matrix C_raw in O(N^2 * M) (AVX2-accelerated when available).
    void build_distance_matrix() {
        const auto t_dm0 = std::chrono::steady_clock::now();
        const int N = num_jobs;
        const int M = num_machines;
        const int L = N + 1;
        const int Mp1 = M + 1;

        std::vector<int64_t> pref(static_cast<size_t>(L) * Mp1, 0);
        int64_t max_pref = 0;
        int64_t min_p = 0;
        for (int i = 1; i <= N; ++i) {
            int64_t* prow = pref.data() + static_cast<size_t>(i) * Mp1;
            const int64_t* jrow = proc.data() + static_cast<size_t>(i - 1) * M;
            int64_t acc = 0;
            prow[0] = 0;
            for (int k = 0; k < M; ++k) {
                if (jrow[k] < min_p) min_p = jrow[k];
                acc += jrow[k];
                prow[k + 1] = acc;
            }
            if (acc > max_pref) max_pref = acc;
        }

        c_raw.assign(static_cast<size_t>(L) * L, INF_COST);

        // Dummy node 0 rows and cols
        c_raw[0] = INF_COST;
        for (int j = 1; j <= N; ++j) {
            c_raw[static_cast<size_t>(0) * L + j] = 0;
            c_raw[static_cast<size_t>(j) * L + 0] = pref[static_cast<size_t>(j) * Mp1 + M];
        }

#ifdef __AVX2__
        if (M > 0 && min_p >= 0 && max_pref <= 1000000000LL) {
            const int stride = (M + 7) & ~7;
            std::vector<int32_t> a_buf(static_cast<size_t>(L) * stride, -1000000000);
            std::vector<int32_t> b_buf(static_cast<size_t>(L) * stride, 0);
            for (int i = 1; i <= N; ++i) {
                const int64_t* prow = pref.data() + static_cast<size_t>(i) * Mp1;
                int32_t* ai = a_buf.data() + static_cast<size_t>(i) * stride;
                int32_t* bi = b_buf.data() + static_cast<size_t>(i) * stride;
                for (int k = 0; k < M; ++k) {
                    ai[k] = static_cast<int32_t>(prow[k + 1]);
                    bi[k] = static_cast<int32_t>(prow[k]);
                }
            }
            for (int i = 1; i <= N; ++i) {
                const int32_t* ai = a_buf.data() + static_cast<size_t>(i) * stride;
                int64_t* crow = c_raw.data() + static_cast<size_t>(i) * L;
                crow[i] = INF_COST;
                for (int j = 1; j <= N; ++j) {
                    if (i == j) continue;
                    const int32_t* bj = b_buf.data() + static_cast<size_t>(j) * stride;
                    __m256i vmax = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ai)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bj)));
                    for (int k = 8; k < stride; k += 8) {
                        __m256i diff = _mm256_sub_epi32(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ai + k)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bj + k)));
                        vmax = _mm256_max_epi32(vmax, diff);
                    }
                    __m128i lo = _mm256_castsi256_si128(vmax);
                    __m128i hi = _mm256_extracti128_si256(vmax, 1);
                    __m128i m1 = _mm_max_epi32(lo, hi);
                    __m128i m2 = _mm_max_epi32(m1, _mm_shuffle_epi32(m1, _MM_SHUFFLE(1, 0, 3, 2)));
                    __m128i m3 = _mm_max_epi32(m2, _mm_shuffle_epi32(m2, _MM_SHUFFLE(2, 3, 0, 1)));
                    crow[j] = static_cast<int64_t>(_mm_cvtsi128_si32(m3));
                }
            }
            const auto t_dm1 = std::chrono::steady_clock::now();
            dist_build_ms = std::chrono::duration<double, std::milli>(t_dm1 - t_dm0).count();
            return;
        }
#endif

        // Job-to-job delays: d_ss(i, j) = max_{k=1..M} (pref[i][k] - pref[j][k-1])
        for (int i = 1; i <= N; ++i) {
            const int64_t* pi = pref.data() + static_cast<size_t>(i) * Mp1;
            int64_t* crow = c_raw.data() + static_cast<size_t>(i) * L;
            for (int j = 1; j <= N; ++j) {
                if (i == j) {
                    crow[j] = INF_COST;
                    continue;
                }
                const int64_t* pj = pref.data() + static_cast<size_t>(j) * Mp1;
                int64_t best = pi[1] - pj[0];
                for (int k = 2; k <= M; ++k) {
                    int64_t diff = pi[k] - pj[k - 1];
                    if (diff > best) best = diff;
                }
                crow[j] = best;
            }
        }
        const auto t_dm1 = std::chrono::steady_clock::now();
        dist_build_ms = std::chrono::duration<double, std::milli>(t_dm1 - t_dm0).count();
    }

    // Compute tour cost from a 1-indexed job permutation of length N (jobs 1..N).
    int64_t evaluate_permutation(const std::vector<int>& perm) const {
        if (static_cast<int>(perm.size()) != num_jobs) {
            throw std::invalid_argument("Permutation length does not match num_jobs");
        }
        if (num_jobs == 0) return 0;
        int64_t total = cost(0, perm[0]);
        for (int i = 0; i + 1 < num_jobs; ++i) {
            total += cost(perm[i], perm[i + 1]);
        }
        total += cost(perm.back(), 0);
        return total;
    }

    // Compute closed-cycle cost of a full (N+1)-node tour containing {0..N}.
    int64_t evaluate_cycle(const std::vector<int>& cycle) const {
        const int L = num_nodes();
        if (static_cast<int>(cycle.size()) != L) {
            throw std::invalid_argument("Cycle length does not match N+1");
        }
        int64_t total = 0;
        for (int i = 0; i < L; ++i) {
            total += cost(cycle[i], cycle[(i + 1) % L]);
        }
        return total;
    }

    // Convert a full (N+1)-node cycle into a canonical 1-indexed job permutation [pi_1..pi_N]
    // by rotating node 0 to the front and stripping it.
    std::vector<int> cycle_to_permutation(const std::vector<int>& cycle) const {
        const int L = num_nodes();
        int pos0 = -1;
        for (int i = 0; i < L; ++i) {
            if (cycle[i] == 0) {
                pos0 = i;
                break;
            }
        }
        if (pos0 < 0) {
            throw std::invalid_argument("Cycle does not contain dummy node 0");
        }
        std::vector<int> perm;
        perm.reserve(num_jobs);
        for (int k = 1; k < L; ++k) {
            perm.push_back(cycle[(pos0 + k) % L]);
        }
        return perm;
    }

    // Independent from-scratch NWFSP schedule simulation (does NOT use c_raw!).
    int64_t simulate_makespan_exact(const std::vector<int>& perm) const {
        if (static_cast<int>(perm.size()) != num_jobs) {
            throw std::invalid_argument("Invalid permutation size");
        }
        std::vector<uint8_t> seen(num_jobs + 1, 0);
        for (int job : perm) {
            if (job < 1 || job > num_jobs || seen[job]) {
                throw std::invalid_argument("Permutation is not a bijection of 1..N");
            }
            seen[job] = 1;
        }
        if (num_jobs == 0) return 0;

        std::vector<int64_t> prev_finish(num_machines, 0);
        int64_t last_finish = 0;

        for (int idx = 0; idx < num_jobs; ++idx) {
            const int j0 = perm[idx] - 1;
            int64_t start_m0 = 0;
            int64_t pref = 0;
            for (int k = 0; k < num_machines; ++k) {
                int64_t req = prev_finish[k] - pref;
                if (req > start_m0) start_m0 = req;
                pref += p(j0, k);
            }
            int64_t t = start_m0;
            for (int k = 0; k < num_machines; ++k) {
                if (t < prev_finish[k]) {
                    throw std::runtime_error("Schedule verification failed: machine overlap");
                }
                t += p(j0, k);
                prev_finish[k] = t;
            }
            last_finish = t;
        }
        return last_finish;
    }

    static NwfspInstance generate_random(
        int N, int M, uint64_t seed = 42, int64_t min_p = 1, int64_t max_p = 99) {
        NwfspInstance inst;
        inst.num_jobs = N;
        inst.num_machines = M;
        inst.name = "rand_" + std::to_string(N) + "x" + std::to_string(M) + "_s" + std::to_string(seed);
        inst.proc.resize(static_cast<size_t>(N) * M);

        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int64_t> dist(min_p, max_p);
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < M; ++k) {
                inst.proc[static_cast<size_t>(i) * M + k] = dist(rng);
            }
        }
        inst.build_distance_matrix();
        return inst;
    }

    static NwfspInstance load_from_file(const std::string& path, int instance_index = 0) {
        std::ifstream fin(path);
        if (!fin.is_open()) {
            throw std::runtime_error("Cannot open instance file: " + path);
        }

        std::string content((std::istreambuf_iterator<char>(fin)),
                            std::istreambuf_iterator<char>());

        if (content.find("processing times") != std::string::npos ||
            content.find("number of jobs") != std::string::npos) {
            return parse_taillard(content, path, instance_index);
        }

        std::vector<std::vector<int64_t>> line_tokens;
        std::vector<int64_t> nums;
        std::istringstream ss(content);
        std::string line;
        while (std::getline(ss, line)) {
            auto pos = line.find('#');
            if (pos != std::string::npos) line.resize(pos);
            pos = line.find("//");
            if (pos != std::string::npos) line.resize(pos);
            std::istringstream ls(line);
            std::vector<int64_t> row_vals;
            int64_t val;
            while (ls >> val) {
                row_vals.push_back(val);
                nums.push_back(val);
            }
            if (!row_vals.empty()) {
                line_tokens.push_back(std::move(row_vals));
            }
        }
        if (nums.size() < 2) {
            throw std::runtime_error("Invalid instance file (too few tokens): " + path);
        }

        const int N = static_cast<int>(nums[0]);
        const int M = static_cast<int>(nums[1]);
        const size_t rem = nums.size() - 2;

        NwfspInstance inst;
        inst.num_jobs = N;
        inst.num_machines = M;
        inst.name = path;
        inst.proc.assign(static_cast<size_t>(N) * M, 0);

        bool is_mn_matrix = false;
        if (N != M && line_tokens.size() == static_cast<size_t>(M) + 1 &&
            line_tokens[0].size() == 2) {
            is_mn_matrix = true;
            for (int k = 0; k < M; ++k) {
                if (line_tokens[1 + k].size() != static_cast<size_t>(N)) {
                    is_mn_matrix = false;
                    break;
                }
            }
        }

        if (is_mn_matrix) {
            // Taillard / nwfsp_large m-row by n-col matrix format -> transpose to job-major [N][M]
            for (int k = 0; k < M; ++k) {
                const auto& rtok = line_tokens[1 + k];
                for (int i = 0; i < N; ++i) {
                    inst.proc[static_cast<size_t>(i) * M + k] = rtok[i];
                }
            }
        } else if (rem == static_cast<size_t>(N) * M) {
            for (int i = 0; i < N; ++i) {
                for (int k = 0; k < M; ++k) {
                    inst.proc[static_cast<size_t>(i) * M + k] =
                        nums[2 + static_cast<size_t>(i) * M + k];
                }
            }
        } else if (rem == static_cast<size_t>(N) * M * 2) {
            size_t idx = 2;
            for (int i = 0; i < N; ++i) {
                for (int k = 0; k < M; ++k) {
                    int mach = static_cast<int>(nums[idx++]);
                    int64_t pt = nums[idx++];
                    if (mach < 0 || mach >= M) {
                        throw std::runtime_error("Invalid machine index in paired format");
                    }
                    inst.proc[static_cast<size_t>(i) * M + mach] = pt;
                }
            }
        } else {
            throw std::runtime_error(
                "Unexpected number of values in " + path + ": got " + std::to_string(rem) +
                " for N=" + std::to_string(N) + ", M=" + std::to_string(M));
        }

        inst.build_distance_matrix();
        return inst;
    }

private:
    static NwfspInstance parse_taillard(
        const std::string& content, const std::string& path, int target_idx) {
        std::istringstream ss(content);
        std::string line;
        int cur_idx = -1;

        while (std::getline(ss, line)) {
            if (line.find("number of jobs") != std::string::npos) {
                ++cur_idx;
                int N = 0, M = 0;
                if (!(ss >> N >> M)) {
                    throw std::runtime_error("Failed reading N M in Taillard file");
                }
                while (std::getline(ss, line)) {
                    if (line.find("processing times") != std::string::npos) break;
                }
                std::vector<int64_t> mat(static_cast<size_t>(N) * M, 0);
                for (int k = 0; k < M; ++k) {
                    for (int i = 0; i < N; ++i) {
                        int64_t val = 0;
                        if (!(ss >> val)) {
                            throw std::runtime_error("Unexpected EOF in Taillard matrix");
                        }
                        mat[static_cast<size_t>(i) * M + k] = val;
                    }
                }
                if (cur_idx == target_idx) {
                    NwfspInstance inst;
                    inst.num_jobs = N;
                    inst.num_machines = M;
                    inst.name = path + "#" + std::to_string(target_idx);
                    inst.proc = std::move(mat);
                    inst.build_distance_matrix();
                    return inst;
                }
            }
        }
        throw std::runtime_error(
            "Taillard instance index " + std::to_string(target_idx) + " not found in " + path);
    }
};

}  // namespace sahid
