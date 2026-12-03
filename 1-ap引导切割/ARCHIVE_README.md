# 存档 12：极简主线基线版本 v3 (`12-极简v3主线基线存档_112357`)

## 1. 存档概述

本存档完整冻结了 **极简主线版本 v3 (`MinimalV3Solver`)** 的源码、单元测试、可执行程序、实验脚本及 VFR800×60（60s）对比实验数据，作为后续 **层次化原始—对偶版本 v4 (`HierarchicalV4Solver`)** 受控归因实验的干净基线。

v3 严格回归三条核心数学主线：
1. **Dual Reduction**：计算全局可行 AP 对偶势 $(u, v)$（不分配 $O(N^2)$ 稠密约化矩阵）
2. **Decomposition**：ExpMedian 残差切割 + 上界块数控制 $M_{\max}=280$
3. **Assignment Reconstruction**：全局对偶热启动惰性压缩 AP（`solve_compressed_ap_warmstart_lazy`）+ 单环直通 / 必要时 Karp Patching（`patch_cycles_karp_fast`）+ 简单 RRT（$\delta=0.0005$）

## 2. 刻意移除的 v2 机制（以保证方法论纯粹性）

- 无一级门控（无 AP 前预过滤）
- 无独立二级门控模块（仅在非停滞期多环且 $L_B \ge C_{\text{curr}}$ 时跳过合环）
- 无多阶段自适应扩切（无 6 阶段停滞调度）
- 无拆块增量 AP（每轮独立全局对偶热启动）
- 无对偶伙伴耦合切割
- 无节点/块级局部搜索与 Held-Karp 窗口

## 3. VFR800×60（60s，10 实例均值，OPT 均值 = `112,321.0`）对比结果

| 对偶生成方法 | v1 Gap | **极简 v3 Gap** | 完整 v2 Gap | v2 相对 v3 额外改善 |
|---|---:|---:|---:|---:|
| `1_simple_rc` | +142.8 | **+123.7** | +107.9 | 15.8 |
| `2_hodge_dual` | +111.6 | **+86.7** | +83.6 | 3.1 |
| `3a_hodge_hung_10ms` | +96.5 | **+72.8** | +49.5 | 23.3 |
| `3b_hodge_hung_20ms` | +80.0 | **+73.1** | +44.9 | 28.2 |
| `4a_sparse_repair_k8` | +64.1 | **+48.7** | +42.2 | 6.5 |
| `4b_sparse_repair_k16` | +57.9 | **+48.0** | +45.2 | 2.8 |
| `4c_hodge_sparse_exact` | +43.2 | **+35.8** | +22.4 | 13.4 |
| `5_exact_classic_ap` | +44.7 | **+34.0** | +18.3 | 15.7 |

## 4. 目录清单与复现方式

- `src/`：`minimal_v3_solver.hpp`、`main_v3.cpp`、`reducer.hpp`、`ap_patch_init.hpp`、`nwfsp_instance.hpp`、`local_search.hpp`
- `tests/test_v3_minimal.cpp`：单元测试（Held-Karp 精确性、6 种对偶器全覆盖、严格 NWFSP 仿真校验）
- `build/nwfsp_v3_minimal.exe`、`build/test_v3_minimal.exe`：已编译并通过全部测试（`ALL MINIMAL V3 TESTS PASSED SUCCESSFULLY!`）
- `scripts/run_v3_minimal_vrf800.py`：VFR800×60（8 种对偶 × 10 实例 × 60s）复现脚本
- `results/`：v3 Anytime 曲线与汇总 JSON/CSV，以及 v1/v2 对照汇总 CSV
