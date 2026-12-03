#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "minimal_v3_solver.hpp"
#include "nwfsp_instance.hpp"

using namespace sahid;

namespace {

void print_usage(const char* prog) {
    std::cout
        << "Minimal v3 NWFSP-ATSP Solver: Dual Reduction -> Decomposition -> Assignment Reconstruction\n"
        << "Usage:\n"
        << "  " << prog << " --input <path> [options]\n"
        << "  " << prog << " --random <N> <M> [options]\n\n"
        << "Options:\n"
        << "  --input <path>          Load NWFSP instance\n"
        << "  --inst-idx <int>        0-based index for multi-instance files (default: 0)\n"
        << "  --random <N> <M>        Generate random N-job M-machine instance\n"
        << "  --gen-seed <uint64>     Random instance seed (default: 1001)\n"
        << "  --time <double>         Wall-clock time limit in seconds (default: 60.0)\n"
        << "  --iters <int>           Max iterations (default: 50000000)\n"
        << "  --seed <uint64>         Solver RNG seed (default: 42)\n"
        << "  --init-mode <mode>      random | ap_patch (default: random)\n"
        << "  --reducer <mode>        sparse_ap | exact_classic | exact | sparse_repair |\n"
        << "                          timed_hungarian | hodge | simple_rc | hybrid (default: sparse_ap)\n"
        << "  --dual-budget-ms <val>  Total budget (ms) for timed_hungarian (default: 10.0)\n"
        << "  --dual-extra-ms <val>   Post-Hodge budget (ms) for timed_hungarian (default: 0.0)\n"
        << "  --sparse-k <int>        Candidate degree K for sparse_ap / sparse_repair (default: 36)\n"
        << "  --p-min <double>        ExpMedian r_e=0 cut prob (default: 0.05)\n"
        << "  --p-max <double>        ExpMedian asymptotic cut prob (default: 0.92)\n"
        << "  --max-cuts <int>        Max block count M_max per iter (default: 280; 0=unbounded)\n"
        << "  --stagnation-k <int>    Stagnation trigger rounds (default: 10)\n"
        << "  --rrt-delta <double>    Simple RRT threshold delta (default: 0.0005)\n"
        << "  --profile               Enable component-level millisecond profiling\n"
        << "  --verbose               Print best-improvement progress\n"
        << "  --json                  Output machine-readable JSON summary\n"
        << "  --json-trace            Include anytime best_trace array in JSON output\n";
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char uc : s) {
        char c = static_cast<char>(uc);
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (uc < 0x20 || uc >= 0x80) out += '_';
        else out += c;
    }
    return out;
}

void print_json(const NwfspInstance& inst, const MinimalV3Result& res, bool print_trace) {
    const double avg_M = (res.stats.ap_solves > 0)
                             ? (res.stats.sum_M / static_cast<double>(res.stats.ap_solves))
                             : 0.0;
    const double avg_K = (res.stats.single_cycle_hits + res.stats.patch_calls > 0)
                             ? (res.stats.sum_cycles /
                                static_cast<double>(res.stats.single_cycle_hits + res.stats.patch_calls))
                             : 0.0;
    const double avg_zrc = (res.iterations_run > 0)
                               ? (100.0 * res.stats.sum_zero_rc_ratio /
                                  static_cast<double>(res.iterations_run))
                               : 0.0;
    const double tight_pct = (res.stats.ap_total_rows > 0)
                                 ? (100.0 * static_cast<double>(res.stats.ap_tight_matched_rows) /
                                    static_cast<double>(res.stats.ap_total_rows))
                                 : 0.0;
    const double avg_aug = (res.stats.ap_solves > 0)
                               ? (static_cast<double>(res.stats.ap_dijkstra_augments) /
                                  static_cast<double>(res.stats.ap_solves))
                               : 0.0;

    std::cout << "{\n"
              << "  \"version\": \"v3_minimal\",\n"
              << "  \"instance\": \"" << json_escape(inst.name) << "\",\n"
              << "  \"num_jobs\": " << inst.num_jobs << ",\n"
              << "  \"num_machines\": " << inst.num_machines << ",\n"
              << "  \"init_method\": \"" << res.init_method << "\",\n"
              << "  \"global_reducer_method\": \"" << res.reducer_method << "\",\n"
              << "  \"patched_makespan\": " << res.init_makespan << ",\n"
              << "  \"best_makespan\": " << res.best_makespan << ",\n"
              << "  \"dual_lower_bound_int\": " << res.dual_lower_bound_int << ",\n"
              << "  \"dual_matched_rows\": " << res.dual_matched_rows << ",\n"
              << "  \"gap_percent\": " << std::fixed << std::setprecision(6) << res.gap_percent << ",\n"
              << "  \"proven_optimal\": " << (res.proven_optimal ? "true" : "false") << ",\n"
              << "  \"verified_exact\": " << (res.verified_exact ? "true" : "false") << ",\n"
              << "  \"dist_build_ms\": " << std::setprecision(3) << inst.dist_build_ms << ",\n"
              << "  \"global_reduce_ms\": " << std::setprecision(3) << res.dual_reduce_ms << ",\n"
              << "  \"init_construct_ms\": " << std::setprecision(3) << res.init_construct_ms << ",\n"
              << "  \"total_time_sec\": " << std::setprecision(4) << res.total_time_sec << ",\n"
              << "  \"iterations_run\": " << res.iterations_run << ",\n"
              << "  \"best_improvements\": " << res.best_improvements << ",\n"
              << "  \"curr_improvements\": " << res.curr_improvements << ",\n"
              << "  \"rrt_accepts\": " << res.rrt_accepts << ",\n"
              << "  \"ap_screen_calls\": " << res.stats.ap_solves << ",\n"
              << "  \"avg_zero_rc_pct\": " << std::setprecision(3) << avg_zrc << ",\n"
              << "  \"avg_accepted_M\": " << std::setprecision(2) << avg_M << ",\n"
              << "  \"avg_ap_cycles\": " << std::setprecision(3) << avg_K << ",\n"
              << "  \"single_cycle_opt_hits\": " << res.stats.single_cycle_hits << ",\n"
              << "  \"multi_cycle_count\": " << res.stats.multi_cycle_count << ",\n"
              << "  \"basic_bound_skips\": " << res.stats.basic_bound_skips << ",\n"
              << "  \"patch_calls\": " << res.stats.patch_calls << ",\n"
              << "  \"patch_pair_evals\": " << res.stats.patch_pair_evals << ",\n"
              << "  \"single_cycle_imp\": " << res.stats.single_cycle_imp << ",\n"
              << "  \"multi_cycle_patch_imp\": " << res.stats.multi_cycle_imp << ",\n"
              << "  \"best_imp_single_cycle\": " << res.stats.best_imp_single_cycle << ",\n"
              << "  \"best_imp_multi_cycle\": " << res.stats.best_imp_multi_cycle << ",\n"
              << "  \"ap_tight_match_pct\": " << std::setprecision(2) << tight_pct << ",\n"
              << "  \"ap_dijkstra_augments\": " << res.stats.ap_dijkstra_augments << ",\n"
              << "  \"avg_augments_per_ap\": " << std::setprecision(3) << avg_aug << ",\n"
              << "  \"matrix_rows_built\": " << res.stats.matrix_rows_built << ",\n"
              << "  \"matrix_rows_possible\": " << res.stats.matrix_rows_possible << ",\n"
              << "  \"t_cut_pack_ms\": " << std::setprecision(3) << res.stats.t_cut_pack_ms << ",\n"
              << "  \"t_build_matrix_ms\": " << std::setprecision(3) << res.stats.t_build_matrix_ms << ",\n"
              << "  \"t_dual_inherit_ms\": " << std::setprecision(3) << res.stats.t_dual_inherit_ms << ",\n"
              << "  \"t_tight_match_ms\": " << std::setprecision(3) << res.stats.t_tight_match_ms << ",\n"
              << "  \"t_row_tighten_ms\": " << std::setprecision(3) << res.stats.t_row_tighten_ms << ",\n"
              << "  \"t_ap_augment_ms\": " << std::setprecision(3) << res.stats.t_ap_augment_ms << ",\n"
              << "  \"t_patching_ms\": " << std::setprecision(3) << res.stats.t_patching_ms << ",\n"
              << "  \"t_materialize_ms\": " << std::setprecision(3) << res.stats.t_materialize_ms << ",\n"
              << "  \"t_search_loop_ms\": " << std::setprecision(3) << res.stats.t_search_loop_ms;
    if (print_trace) {
        std::cout << ",\n  \"best_trace\": [";
        for (size_t i = 0; i < res.best_trace.size(); ++i) {
            if (i > 0) std::cout << ",";
            const auto& pt = res.best_trace[i];
            std::cout << "[" << pt.iter << "," << std::fixed << std::setprecision(5) << pt.time_sec
                      << "," << pt.best_cost << "," << pt.M << "," << pt.nz_edges << "]";
        }
        std::cout << "]";
    }
    std::cout << "\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage(argv[0]);
            return 0;
        }

        std::string input_path;
        int inst_idx = 0;
        bool use_random = false;
        int rand_n = 100, rand_m = 20;
        uint64_t gen_seed = 1001;

        MinimalV3Config cfg;
        cfg.reducer.mode = ReducerMode::SparseAP;
        bool json_out = false;
        bool json_trace = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto need = [&](int c) {
                if (i + c >= argc) throw std::invalid_argument("Missing argument after " + arg);
            };
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--input") {
                need(1); input_path = argv[++i];
            } else if (arg == "--inst-idx") {
                need(1); inst_idx = std::stoi(argv[++i]);
            } else if (arg == "--random") {
                need(2); use_random = true; rand_n = std::stoi(argv[++i]); rand_m = std::stoi(argv[++i]);
            } else if (arg == "--gen-seed") {
                need(1); gen_seed = std::stoull(argv[++i]);
            } else if (arg == "--time") {
                need(1); cfg.time_limit_sec = std::stod(argv[++i]);
            } else if (arg == "--iters") {
                need(1); cfg.max_iterations = std::stoi(argv[++i]);
            } else if (arg == "--seed") {
                need(1); cfg.seed = std::stoull(argv[++i]);
            } else if (arg == "--init-mode") {
                need(1);
                std::string m = argv[++i];
                if (m == "random") cfg.init_mode = V3InitMode::Random;
                else if (m == "ap_patch") cfg.init_mode = V3InitMode::ApPatch;
                else throw std::invalid_argument("Unknown --init-mode: " + m);
            } else if (arg == "--reducer") {
                need(1);
                std::string m = argv[++i];
                if (m == "hybrid") cfg.reducer.mode = ReducerMode::Hybrid;
                else if (m == "exact") cfg.reducer.mode = ReducerMode::ExactDense;
                else if (m == "exact_classic") cfg.reducer.mode = ReducerMode::ExactClassic;
                else if (m == "sparse_ap") cfg.reducer.mode = ReducerMode::SparseAP;
                else if (m == "sparse_repair") cfg.reducer.mode = ReducerMode::SparseRepair;
                else if (m == "timed_hungarian") cfg.reducer.mode = ReducerMode::TimedHungarian;
                else if (m == "hodge") cfg.reducer.mode = ReducerMode::HodgeRC;
                else if (m == "simple_rc") cfg.reducer.mode = ReducerMode::SimpleRC;
                else throw std::invalid_argument("Unknown --reducer: " + m);
            } else if (arg == "--dual-budget-ms") {
                need(1); cfg.reducer.dual_budget_ms = std::stod(argv[++i]);
            } else if (arg == "--dual-extra-ms") {
                need(1); cfg.reducer.dual_extra_ms = std::stod(argv[++i]);
            } else if (arg == "--sparse-k") {
                need(1);
                cfg.reducer.sparse_k_row = std::stoi(argv[++i]);
                cfg.reducer.sparse_k_col = std::max(2, cfg.reducer.sparse_k_row / 4);
            } else if (arg == "--p-min") {
                need(1); cfg.p_min = std::stod(argv[++i]);
            } else if (arg == "--p-max") {
                need(1); cfg.p_max = std::stod(argv[++i]);
            } else if (arg == "--max-cuts") {
                need(1); cfg.max_cuts = std::stoi(argv[++i]);
            } else if (arg == "--stagnation-k") {
                need(1); cfg.stagnation_k = std::stoi(argv[++i]);
            } else if (arg == "--rrt-delta") {
                need(1); cfg.rrt_delta = std::stod(argv[++i]);
            } else if (arg == "--profile") {
                cfg.enable_profile = true;
            } else if (arg == "--verbose") {
                cfg.verbose = true;
            } else if (arg == "--json") {
                json_out = true;
            } else if (arg == "--json-trace") {
                json_out = true; json_trace = true;
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        NwfspInstance inst;
        if (!input_path.empty()) {
            inst = NwfspInstance::load_from_file(input_path, inst_idx);
        } else if (use_random) {
            inst = NwfspInstance::generate_random(rand_n, rand_m, gen_seed);
        } else {
            throw std::invalid_argument("Specify either --input <path> or --random <N> <M>");
        }

        MinimalV3Solver solver(cfg);
        MinimalV3Result res = solver.solve(inst);

        if (json_out) {
            print_json(inst, res, json_trace);
        } else {
            const double avg_M = (res.stats.ap_solves > 0)
                                     ? (res.stats.sum_M / static_cast<double>(res.stats.ap_solves))
                                     : 0.0;
            std::cout << "=== Minimal v3 Result ===\n"
                      << "Instance       : " << inst.name << " (" << inst.num_jobs << "x" << inst.num_machines << ")\n"
                      << "Reducer / Init : " << res.reducer_method << " (" << std::fixed << std::setprecision(1)
                      << res.dual_reduce_ms << " ms) | " << res.init_method << "\n"
                      << "Makespan       : " << res.best_makespan << " (LB=" << res.dual_lower_bound_int
                      << ", gap=" << std::setprecision(4) << res.gap_percent << "%)\n"
                      << "Iterations     : " << res.iterations_run << " (avgM=" << std::setprecision(1) << avg_M
                      << ", 1cyc=" << res.stats.single_cycle_hits << ", patch=" << res.stats.patch_calls
                      << ", boundSkip=" << res.stats.basic_bound_skips << ")\n"
                      << "Verified Exact : " << (res.verified_exact ? "YES" : "NO") << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
