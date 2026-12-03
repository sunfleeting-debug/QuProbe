# Phase 2 基准数据集与量子感知隔离沙箱技术规范（v1.0）

> **定位**：面向顶会（ICSE / FSE / ISSTA / ASE / NeurIPS / ICLR）仓库级量子单元测试生成研究的完整、可复现、量子感知评测基础设施。
> **上游锁定协议**：[EXPERIMENT_PROTOCOL.md](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_selection/EXPERIMENT_PROTOCOL.md) · [SELECTION_PROTOCOL.md](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_selection/SELECTION_PROTOCOL.md)

---

## 1. 三轨互补基准体系（3-Track Benchmark Suite）

所有筛选规则均由 [build_module_benchmark.py](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/build_module_benchmark.py) 确定性执行（`RANDOM_SEED = 42`），已验证连续两次运行输出 **SHA256 比特级完全一致**（见 [benchmark_manifest_hashes.json](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/benchmark_manifest_hashes.json)）：

### Track M：真实量子仓库核心模块集（`60` 个模块）
- **产物**：[track_m_quantum_modules_60.csv](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/track_m_quantum_modules_60.csv)（全量 `909` 个扫描模块的逐条排除审计表见 [track_m_all_scanned_audit.csv](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/track_m_all_scanned_audit.csv)）。
- **机械过滤规则（零人工挑题，对齐 `CoverUp` FSE'25 / `TestWeaver` ICSE'26 / `TestGenEval` ICLR'25）**：
  - `EX_M1A / EX_M1B`：仅保留核心量子计算子包（`qiskit.{circuit,quantum_info,transpiler,synthesis,primitives,dagcircuit}` 与 `qutip.{core,solver,measurement}`），自动剔除 `tests/`、`visualization/`、`providers/`、`cli/`、`__init__.py` 等非核心路径；
  - `EX_M2A / EX_M2B`：锁定非平凡多分支模块 `40 <= executable_loc <= 500` 且 `num_branches >= 5`（防 10 行无分支玩具代码稀释覆盖率区分度）；
  - `EX_M3`：要求模块命中至少 **2 维量子计算特征**（6 维静默探针：`complex_math` / `quantum_objects` / `linear_algebra_tensors` / `phase_or_unitary_semantics` / `stochastic_sampling` / `transpiler_or_qec`），自动剔除纯经典胶水文件（`-53` 个）。
- **子包分层抽样结果（`909 → 183 合格 → 60 定选`）**：
  - `qiskit==2.5.2`（30 个模块）：`circuit(6) / quantum_info(6) / primitives(6) / synthesis(5) / transpiler(5) / dagcircuit(2)`；
  - `qutip==5.3.1`（30 个模块）：`core(15) / solver(15)`；
  - 平均复杂度：**137.8 可执行行 / 37.3 分支**；量子特征覆盖：`quantum_objects` 51/60、`phase_or_unitary_semantics` 46/60、`linear_algebra_tensors` 36/60、`complex_math` 34/60、`stochastic_sampling` 21/60、`transpiler_or_qec` 15/60。

### Track C：同复杂度纯 Python 经典对照集（`30` 个模块）
- **产物**：[track_c_classical_control_30.csv](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/track_c_classical_control_30.csv)。
- **构建规则**：在 Python 3.13 标准库纯计算/算法模块中，剔除 OS/网络/GUI/并发/测试类模块后，应用完全一致的 `40 <= executable_loc <= 500` 与 `num_branches >= 5` 门槛（47 个合格 → `seed=42` 抽取 30 个，平均 218.4 LOC / 70.6 分支），用于做 apples-to-apples **“通用 Python vs 量子 Python 掉分诊断”**。

### Track B：统一真实历史量子缺陷集（`148` 条记录，含 `42` 条已执行验收 `F→P`）
- **产物**：[track_b_real_bugs_unified.csv](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/track_b_real_bugs_unified.csv)。
- **三层结构**：
  - `B1_Local_ExecVerified_28`（28 条）：本机已验证 `before=FAIL, after=PASS` 的 Qiskit + QuTiP 真实历史缺陷；
  - `B2_MultiFramework_T1_ExecVerified_14`（14 条）：跨 7 个框架（Cirq / PennyLane / Qibo / Qrisp / toqito / Pulser / graphix）已完成双版本执行验收的黄金 PR；
  - `B3_Stratified_12Repo_BugFix_Queue_106`（106 条）：12 大量子仓库 `seed=42` 时间分层 BugFix 扩展队列。

---

## 2. 量子感知隔离执行沙箱（`sandbox_runner.py`）

源码：[sandbox_runner.py](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/sandbox_runner.py)

1. **进程级严格隔离（Windows/Linux 原生兼容）**：
   - 每次执行均在全新子进程 + 独立临时目录 + `PYTHONHASHSEED=0` + `PYTEST_ADDOPTS=""` 中运行，OS 级硬超时 `30s`（彻底修复原版 `TestWeaver` 在 Windows 下因 `signal.SIGALRM` 崩溃的问题），确保零状态污染。
2. **3× 独立复跑防抖动纪律（专治量子采样随机性）**：
   - 自动区分：`VALID_PASS (3/3)`、`STATISTICAL_FLAKY (1/3 或 2/3)`、`ASSERTION_FAIL`、`RUNTIME_ERROR`、`SYNTAX_OR_IMPORT_ERROR`、`TIMEOUT`。
3. **双口径覆盖率核算（直接量化原版 `TestWeaver` 的“假覆盖膨胀”）**：
   - 零外部依赖的目标文件过滤行+分支（arc）追踪器，仅对被测单文件插桩（避免拖慢 Qiskit/QuTiP/NumPy 底层调用）；
   - 同时输出 `valid_line/branch_coverage_pct`（仅 `3/3` 通过测试计分）与 `raw_line/branch_coverage_pct`（含 `AssertionError`），自动计算 `fake_coverage_gap_pct`。
4. **量子专属诊断遥测（AST + 运行时双层归因）**：
   - **断言硬度分级**：`NONE` / `TRIVIAL_WEAK`（只测 `is not None`/`shape`/`isinstance`/`len`）/ `EXCEPTION_ONLY` / `VALUE_OR_STATE_CHECK` / `NUMERIC_EXACT` / `QUANTUM_SEMANTIC_INVARIANT`（酉性、厄米性、迹、保真度、全局相位等价）；
   - **量子失败根因自动标注**：`Q_PRECONDITION_VIOLATION`、`Q_PHASE_OR_COMPLEX_ASSERTION`、`Q_STOCHASTIC_SHOT_FLAKY`、`Q_API_OR_TYPE_CONSTRUCT_ERROR`、`CLASSICAL_OTHER_ERROR`。

---

## 3. 经典 + 量子混合 AST 变异测试引擎（`quantum_mutator.py`）

源码：[quantum_mutator.py](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/quantum_mutator.py)

- **零污染机制**：通过子进程内 `sys.meta_path` 导入钩子将变异源码覆盖到独立临时文件，**绝不修改 `.venv` 或源码仓库中任何磁盘文件**。
- **两类变异算子（对齐 `QMutPy` / `Muskit` / `Quantum Circuit Mutants` EMSE'25 / `ISSTA'26 P246`）**：
  - **量子算子（`QTM_*`）**：
    - `QTM_GATE_SWAP`：量子门/算符替换（`rx↔ry↔rz`、`h↔x`、`cx↔cz`、`sigmax↔sigmay↔sigmaz`、`create↔destroy` 等）；
    - `QTM_CONJ_DAG_DROP`：删去共轭/伴随转置（`.dag()` / `.conj()` / `.adjoint()` / `.inverse()` / `np.conj()`）；
    - `QTM_QUBIT_ARG_SWAP`：交换非对称双比特门的控制/目标比特参数（如 `cx(q0, q1) → cx(q1, q0)`）；
    - `QTM_PHASE_SIGN_FLIP`：复常数共轭/相位符号翻转（同时标注 `equiv_risk = GLOBAL_PHASE_RISK` 便于等价变异体敏感度分析）。
  - **经典算子（`CLS_*`）**：`CLS_AOR`（算术）、`CLS_ROR`（关系）、`CLS_LCR`（布尔）、`CLS_SIGN`（负号）。

---

## 4. 端到端实测验收记录（Live E2E Verification — 5/5 全部通过）

验收脚本：[verify_sandbox_e2e.py](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/verify_sandbox_e2e.py) · 实测报告：[sandbox_e2e_verification_report.json](file:///c:/Users/Lenovo/Documents/ChatGPT/QuantumPaperWriting/quantum_testgen_bench/sandbox_e2e_verification_report.json)

| 验收场景 | 目标真实模块（环境） | 实测裁决（Verdict） | 量子诊断标签 / 断言分级 | 实测核心指标 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 强量子不变量测试** | `qutip.core.metrics` (`.venv-qutip`) | `VALID_PASS (3/3)` | `QUANTUM_SEMANTIC_INVARIANT` | 有效行覆盖 `38.33%`；变异杀死 **`50.0% (3/6)`**（成功杀死非厄米 $S$ 门 `.dag()` 量子变异体） |
| **2. 弱 CoverUp 式测试** | `qutip.core.metrics` (`.venv-qutip`) | `VALID_PASS (3/3)` | `TRIVIAL_WEAK`（精准识别 `assert fidelity(...) is not None`） | 同等行覆盖 `38.33%`；变异杀死跌至 **`33.33% (2/6)`** |
| **3. 假覆盖 `AssertionError`** | `qiskit.quantum_info.quaternion` (`.venv-quantum`) | `ASSERTION_FAIL` | `Q_PHASE_OR_COMPLEX_ASSERTION` | 严格有效覆盖 **`0.0%`** vs 原始覆盖 `38.81%`（自动抓出 **`+38.81%` 假覆盖膨胀**） |
| **4. 量子物理前置条件违规** | `qiskit.circuit.gate` (`.venv-quantum`) | `RUNTIME_ERROR` | `Q_PRECONDITION_VIOLATION` | 自动拦截非酉矩阵 `ValueError("Input matrix is not unitary")` |
| **5. 随机测量采样抖动** | `qiskit.quantum_info` (`.venv-quantum`) | `STATISTICAL_FLAKY (2/5)` | `Q_STOCHASTIC_SHOT_FLAKY` | 跨子进程无固定种子复跑成功捕获概率采样抖动 |

---

## 5. 一键复现命令

```bash
# 1. 比特级重建三轨基准清单与 SHA256
python quantum_testgen_bench/build_module_benchmark.py

# 2. 运行 5 场景端到端量子沙箱与变异引擎验收
python quantum_testgen_bench/verify_sandbox_e2e.py

# 3. 统一离线评测任意方法生成的单测文件（含覆盖率 + 经典/量子变异分数）
python quantum_testgen_bench/evaluate_suite.py \
  --test-file path/to/test_gen.py \
  --target-file .venv-qutip/Lib/site-packages/qutip/core/metrics.py \
  --module-import qutip.core.metrics \
  --target-python .venv-qutip/Scripts/python.exe \
  --with-mutation
```
