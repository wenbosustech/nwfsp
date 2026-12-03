#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

#include "local_search.hpp"
#include "minimal_v3_solver.hpp"
#include "nwfsp_instance.hpp"

using namespace sahid;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " -> " \
                      << (msg) << "\n";                                     \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

void test_v3_small_exact_vs_held_karp() {
    std::cout << "Running test_v3_small_exact_vs_held_karp...\n";
    for (int N : {6, 10, 12}) {
        NwfspInstance inst = NwfspInstance::generate_random(N, 10, 4000 + N);
        const int L = inst.num_nodes();
        std::vector<int> W(N), out(N);
        std::iota(W.begin(), W.end(), 1);
        std::vector<int64_t> dp;
        std::vector<int8_t> par;
        const int64_t opt = solve_anchored_held_karp(
            inst.c_raw.data(), L, 0, 0, W.data(), N, out.data(), dp, par);

        MinimalV3Config cfg;
        cfg.time_limit_sec = 2.0;
        cfg.max_iterations = 20000;
        cfg.reducer.mode = ReducerMode::ExactDense;
        cfg.init_mode = V3InitMode::Random;
        cfg.seed = 42;
        MinimalV3Solver solver(cfg);
        auto res = solver.solve(inst);

        CHECK(res.verified_exact, "Small instance exact simulation failed");
        CHECK(res.best_makespan == opt, "Minimal v3 did not match Held-Karp exact optimum on N=" + std::to_string(N));
    }
    std::cout << "  [PASS] test_v3_small_exact_vs_held_karp\n";
}

void test_v3_all_dual_modes_and_invariants() {
    std::cout << "Running test_v3_all_dual_modes_and_invariants...\n";
    NwfspInstance inst = NwfspInstance::generate_random(300, 20, 9999);

    std::vector<ReducerMode> modes = {
        ReducerMode::SimpleRC,
        ReducerMode::HodgeRC,
        ReducerMode::TimedHungarian,
        ReducerMode::SparseRepair,
        ReducerMode::SparseAP,
        ReducerMode::ExactClassic,
    };

    for (ReducerMode m : modes) {
        MinimalV3Config cfg;
        cfg.time_limit_sec = 0.4;
        cfg.max_iterations = 50000;
        cfg.reducer.mode = m;
        cfg.reducer.dual_budget_ms = 5.0;
        cfg.reducer.sparse_k_row = 16;
        cfg.reducer.sparse_k_col = 4;
        cfg.max_cuts = 120;
        cfg.enable_profile = true;
        cfg.init_mode = V3InitMode::Random;
        cfg.seed = 123;

        MinimalV3Solver solver(cfg);
        auto res = solver.solve(inst);

        CHECK(res.verified_exact, "Failed exact NWFSP verification in mode " + res.reducer_method);
        CHECK(res.best_makespan < res.init_makespan, "Did not improve random init in mode " + res.reducer_method);
        CHECK(res.best_makespan >= res.dual_lower_bound_int, "Best makespan fell below valid dual LB!");
        CHECK(res.stats.ap_solves > 0, "Expected AP solves > 0");
        CHECK(res.stats.matrix_rows_built <= res.stats.matrix_rows_possible, "Lazy matrix row accounting error");
        CHECK(res.stats.single_cycle_hits + res.stats.multi_cycle_count == res.stats.ap_solves,
              "Cycle split accounting mismatch");
        CHECK(res.stats.patch_calls + res.stats.basic_bound_skips == res.stats.multi_cycle_count,
              "Multi-cycle patch/skip accounting mismatch");
        const double avg_M = res.stats.sum_M / static_cast<double>(res.stats.ap_solves);
        CHECK(avg_M <= 120.01, "Exceeded max_cuts=120 bound!");
    }
    std::cout << "  [PASS] test_v3_all_dual_modes_and_invariants\n";
}

void test_v3_ap_patch_init_and_unbounded_cap() {
    std::cout << "Running test_v3_ap_patch_init_and_unbounded_cap...\n";
    NwfspInstance inst = NwfspInstance::generate_random(200, 15, 7777);
    MinimalV3Config cfg;
    cfg.time_limit_sec = 0.5;
    cfg.reducer.mode = ReducerMode::SparseAP;
    cfg.init_mode = V3InitMode::ApPatch;
    cfg.max_cuts = 0;  // unbounded
    cfg.enable_profile = true;

    MinimalV3Solver solver(cfg);
    auto res = solver.solve(inst);
    CHECK(res.verified_exact, "Unbounded AP-patch init verification failed");
    CHECK(res.best_makespan <= res.init_makespan, "Best makespan degraded below init");
    CHECK(res.stats.matrix_rows_built < res.stats.matrix_rows_possible,
          "Expected lazy compressed matrix to save row materializations on exact dual");
    std::cout << "  [PASS] test_v3_ap_patch_init_and_unbounded_cap\n";
}

int main() {
    test_v3_small_exact_vs_held_karp();
    test_v3_all_dual_modes_and_invariants();
    test_v3_ap_patch_init_and_unbounded_cap();
    std::cout << "\nALL MINIMAL V3 TESTS PASSED SUCCESSFULLY!\n";
    return 0;
}
