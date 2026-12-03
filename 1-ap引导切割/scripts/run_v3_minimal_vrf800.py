#!/usr/bin/env python3
"""
Minimal v3 Benchmark on VFR 800x60 (10 instances x 60s x 8 dual methods)
Protocol matches v1 & v2 exactly:
  - Random init, seed=42, time=60s, rrt_delta=0.0005, max_cuts=280
  - Checkpoints: {0.1, 0.5, 1, 2, 5, 10, 30, 60} seconds
  - Automatically prints side-by-side v1 vs v2 vs Minimal v3 comparison table.
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

BIN = "build/nwfsp_v3_minimal.exe"
LARGE_DIR = Path("18-sahid纯粹1126/vrf instances/Large")
OUT_DIR = Path("results")

PROVEN_OPT_800 = {
    1: 112634, 2: 112306, 3: 111782, 4: 112154, 5: 112351,
    6: 112377, 7: 112640, 8: 112589, 9: 112950, 10: 111427,
}
EXACT_AP_LB_800 = {
    1: 112467, 2: 112140, 3: 111648, 4: 111973, 5: 112243,
    6: 112175, 7: 112506, 8: 112387, 9: 112776, 10: 111263,
}
CHECKPOINTS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]

METHODS = [
    ("1_simple_rc",           "简单行列归约 O(N^2)",             ["--reducer", "simple_rc"]),
    ("2_hodge_dual",          "Hodge可行对偶 O(N^2)",            ["--reducer", "hodge"]),
    ("3a_hodge_hung_10ms",    "Hodge+限时Hungarian(10ms)",       ["--reducer", "timed_hungarian", "--dual-budget-ms", "10.0"]),
    ("3b_hodge_hung_20ms",    "Hodge+限时Hungarian(20ms)",       ["--reducer", "timed_hungarian", "--dual-budget-ms", "20.0"]),
    ("4a_sparse_repair_k8",   "Hodge+稀疏AP(K=8)+全局修复",      ["--reducer", "sparse_repair", "--sparse-k", "8"]),
    ("4b_sparse_repair_k16",  "Hodge+稀疏AP(K=16)+全局修复",     ["--reducer", "sparse_repair", "--sparse-k", "16"]),
    ("4c_hodge_sparse_exact", "Hodge+稀疏AP+定价收敛",           ["--reducer", "sparse_ap", "--sparse-k", "36"]),
    ("5_exact_classic_ap",    "完整标准稠密精确AP O(N^3)",       ["--reducer", "exact_classic"]),
]


def best_at_time(trace: list[list], raw_init: int, t_query: float) -> int:
    val = raw_init
    for _it, t_sec, cost, _m, _nz in trace:
        if t_sec <= t_query + 1e-9:
            if cost < val:
                val = cost
        else:
            break
    return val


def run_one(idx: int, mkey: str, mlabel: str, exa: list[str], delay_s: float) -> dict:
    if delay_s > 0.0:
        time.sleep(delay_s)
    fpath = str(LARGE_DIR / f"VFR800_60_{idx}_Gap.txt")
    cmd = [
        BIN, "--input", fpath,
        "--iters", "50000000", "--time", "60.0", "--seed", "42",
        "--init-mode", "random", "--max-cuts", "280",
        "--rrt-delta", "0.0005", "--profile", "--json-trace", *exa,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    d = json.loads(proc.stdout)
    assert d["verified_exact"], f"Verification failed: {mkey} #{idx}"

    trace = d.pop("best_trace")
    raw_init = int(d["patched_makespan"])
    opt = PROVEN_OPT_800[idx]
    lb_ap = EXACT_AP_LB_800[idx]
    loop_ms = max(1e-6, float(d["t_search_loop_ms"]))

    row = {
        "inst_id": idx,
        "instance_name": f"VFR800_60_{idx}",
        "method_key": mkey,
        "method_label": mlabel,
        "dual_ms": round(float(d["global_reduce_ms"]), 2),
        "dual_matched_rows": int(d["dual_matched_rows"]),
        "dual_eps": lb_ap - int(d["dual_lower_bound_int"]),
        "avg_zero_rc_pct": round(float(d["avg_zero_rc_pct"]), 3),
        "avg_accepted_M": round(float(d["avg_accepted_M"]), 2),
        "iterations_run": int(d["iterations_run"]),
        "ap_screen_calls": int(d["ap_screen_calls"]),
        "patch_calls": int(d["patch_calls"]),
        "patch_pair_evals": int(d["patch_pair_evals"]),
        "basic_bound_skips": int(d["basic_bound_skips"]),
        "single_cycle_hits": int(d["single_cycle_opt_hits"]),
        "multi_cycle_cnt": int(d["multi_cycle_count"]),
        "rows_built_pct": round(100.0 * int(d["matrix_rows_built"]) / max(1, int(d["matrix_rows_possible"])), 2),
        "avg_augments_per_ap": round(float(d["avg_augments_per_ap"]), 2),
        "ap_tight_match_pct": round(float(d["ap_tight_match_pct"]), 2),
        "cut_pack_pct": round(100.0 * float(d["t_cut_pack_ms"]) / loop_ms, 2),
        "build_mat_pct": round(100.0 * float(d["t_build_matrix_ms"]) / loop_ms, 2),
        "ap_aug_pct": round(100.0 * float(d["t_ap_augment_ms"]) / loop_ms, 2),
        "patch_pct": round(100.0 * float(d["t_patching_ms"]) / loop_ms, 2),
        "proven_opt": opt,
        "raw_init_cmax": raw_init,
    }
    for cp in CHECKPOINTS:
        tag = str(cp).replace(".", "p")
        cv = best_at_time(trace, raw_init, cp)
        row[f"t_{tag}s"] = cv
        row[f"gap_{tag}s"] = cv - opt
    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(idx, mk, ml, exa) for mk, ml, exa in METHODS for idx in range(1, 11)]
    print(f"Launching Minimal v3 VFR800x60: {len(jobs)} x 60s runs (workers=10)...", flush=True)
    t0 = time.perf_counter()

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(run_one, idx, mk, ml, exa, (k % 10) * 0.3) for k, (idx, mk, ml, exa) in enumerate(jobs)]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  [{done:2d}/{len(jobs)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    m_order = [m[0] for m in METHODS]
    rows.sort(key=lambda r: (m_order.index(r["method_key"]), r["inst_id"]))

    det_csv = OUT_DIR / "vrf800_60_v3_minimal_anytime_dual_curves_60s.csv"
    with det_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_m = defaultdict(list)
    for r in rows:
        by_m[r["method_key"]].append(r)

    summary_rows = []
    print("\n=== MINIMAL v3 ANYTIME CURVE: VFR 800x60 (10 inst avg, Gap to OPT) ===")
    for mk, ml, _ in METHODS:
        rs = by_m[mk]
        n = len(rs)
        avg = lambda k: sum(x[k] for x in rs) / n
        srow = {
            "method_key": mk,
            "method_label": ml,
            "avg_dual_ms": round(avg("dual_ms"), 2),
            "avg_dual_eps": round(avg("dual_eps"), 1),
            "avg_zero_rc_pct": round(avg("avg_zero_rc_pct"), 2),
            "avg_accepted_M": round(avg("avg_accepted_M"), 1),
            "avg_iters_60s": round(avg("iterations_run"), 1),
            "single_cyc_pct": round(100.0 * avg("single_cycle_hits") / max(1.0, avg("ap_screen_calls")), 2),
            "avg_basic_skips": round(avg("basic_bound_skips"), 1),
            "rows_built_pct": round(avg("rows_built_pct"), 2),
            "cut_pack_pct": round(avg("cut_pack_pct"), 2),
            "build_mat_pct": round(avg("build_mat_pct"), 2),
            "ap_aug_pct": round(avg("ap_aug_pct"), 2),
            "patch_pct": round(avg("patch_pct"), 2),
            "raw_init": round(avg("raw_init_cmax"), 1),
        }
        g_strs = []
        for cp in CHECKPOINTS:
            tag = str(cp).replace(".", "p")
            mc = avg(f"t_{tag}s")
            mg = avg(f"gap_{tag}s")
            mrpd = sum((x[f"t_{tag}s"] - x["proven_opt"]) / x["proven_opt"] * 100.0 for x in rs) / n
            srow[f"t_{tag}s"] = round(mc, 2)
            srow[f"gap_{tag}s"] = round(mg, 2)
            srow[f"rpd_{tag}s"] = round(mrpd, 4)
            g_strs.append(f"+{mg:6.1f}")
        summary_rows.append(srow)
        print(
            f"{mk:<24s} | iters={srow['avg_iters_60s']:8.0f} | rows={srow['rows_built_pct']:5.1f}% | "
            + " | ".join(g_strs)
        )

    sum_csv = OUT_DIR / "vrf800_60_v3_minimal_anytime_dual_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    (OUT_DIR / "vrf800_60_v3_minimal_anytime_dual_summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Print direct v1 vs v2 vs v3 side-by-side summary
    v1_map, v2_map = {}, {}
    v1_path = OUT_DIR / "vrf800_60_anytime_dual_summary.csv"
    v2_path = OUT_DIR / "vrf800_60_v2_anytime_dual_summary.csv"
    if v1_path.exists():
        with v1_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v1_map[r["method_key"]] = r
    if v2_path.exists():
        with v2_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v2_map[r["method_key"]] = r

    print("\n=== SIDE-BY-SIDE COMPARISON ON VFR800x60: v1 vs v2 vs Minimal v3 (Gap to OPT) ===")
    print(f"{'Method':<24s} | {'0.1s (v1/v2/v3)':<25s} | {'1s (v1/v2/v3)':<22s} | {'10s (v1/v2/v3)':<20s} | {'60s (v1/v2/v3)':<20s}")
    print("-" * 122)
    for r3 in summary_rows:
        mk = r3["method_key"]
        r1 = v1_map.get(mk, {})
        r2 = v2_map.get(mk, {})
        def fmt(tag):
            g1 = float(r1[f"gap_{tag}s"]) if r1 else 0.0
            g2 = float(r2[f"gap_{tag}s"]) if r2 else 0.0
            g3 = float(r3[f"gap_{tag}s"])
            return f"{g1:6.1f}/{g2:6.1f}/{g3:6.1f}"
        print(f"{mk:<24s} | {fmt('0p1'):<25s} | {fmt('1p0'):<22s} | {fmt('10p0'):<20s} | {fmt('60p0'):<20s}")

    print(f"\nSaved -> {det_csv} & {sum_csv}", flush=True)


if __name__ == "__main__":
    main()
