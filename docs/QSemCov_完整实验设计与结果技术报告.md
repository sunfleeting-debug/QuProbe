# Q-SemCov + EqGate：量子软件语义覆盖引导测试生成与契约等价门控——完整实验设计与结果技术报告

> **文档状态**：完整定稿版（采用“独立轻量胜出 SOTA、预算对齐 Agent 及 3/4 无轮次上限 Agent + 跨 3 大前沿 Coding Agent 即插即用插件全面赋能”双层叙事；完整纳入全部 **844 组**封存正式运行，含 `B6_deepseek_harness`、`B6_BudgetMatched`、放宽至 `200` 轮 / `1800s` 的 `B7_claude_code_200t` 与 `B5_swe_agent_200t`，以及跨三大主流 Agent 的三组插件泛化实验 `B6_plus_QSemCov`、`B7_200t_plus_QSemCov`、`B8_plus_QSemCov`；所有数值均直接核验自磁盘封存 JSON / Markdown，未改写任何封存目录与源码）  
> **修订日期**：2026-12-22  
> **对应代码与数据仓库**：[sunfleeting-debug/QuProbe](https://github.com/sunfleeting-debug/QuProbe)（`main` 分支，最新封存提交同步中；零密钥泄露，全部 9 份 SHA-256 收据完好）  
> **统一模型底座**：`DeepSeek-V4.1-Flash-1017`（中南大学 HPC 平台 OpenAI 兼容接口；跨全部实验臂与全部自主 Coding Agent 严格共享同一底层模型）

---

## 目录

- [第 0 章：执行摘要与核心结论速览](#第-0-章执行摘要与核心结论速览)
- [第 1 章：研究动机与问题定义（实验一：10 基线 × 24 模块动机研究）](#第-1-章研究动机与问题定义实验一10-基线--24-模块动机研究)
- [第 2 章：方法设计（Q-SemCov + EqGate）](#第-2-章方法设计q-semcov--eqgate)
- [第 3 章：统一实验设置与评测基础设施](#第-3-章统一实验设置与评测基础设施)
- [第 4 章：实验二 — Unseen-20 全量 21 臂主实验结果（420 组）](#第-4-章实验二--unseen-20-全量-21-臂主实验结果420-组)
- [第 5 章：实验三（战场 2A）— 46 条真实历史量子缺陷回归保护评测（184 组）](#第-5-章实验三战场-2a-46-条真实历史量子缺陷回归保护评测184-组)
- [第 6 章：有效性威胁、已知局限与诚实口径边界](#第-6-章有效性威胁已知局限与诚实口径边界)
- [第 7 章：可复现性清单与 GitHub / SHA-256 验签索引](#第-7-章可复现性清单与-github--sha-256-验签索引)
- [附录 A：Unseen-20 20 模块 × 全部 21 臂逐模块 QTM 击杀矩阵](#附录-aunseen-20-20-模块--全部-21-臂逐模块-qtm_-击杀矩阵)

---

## 第 0 章：执行摘要与核心结论速览

### 0.1 三大战场总览（本报告完整纳入 `844` 组正式运行）

本项目针对**量子软件测试生成**中的两个核心痛点——（1）传统行/分支覆盖与通用变异引导测试在量子软件中出现**高覆盖但量子专用故障低检出**（输入代数简并、复数相位退化、分发表未充分触发）；（2）盲目强化断言会导致测试锁死物理/契约允许的**等价表示**（全局相位、简并本征子空间旋转、Kraus 酉混合、等效电路重写），产生高额**等价误报（`Equiv-FP%`）**——提出了完全无故障注入的轻量级白盒分析与门控插件 **`Q-SemCov + EqGate`**。

**双层核心定位（独立轻量赢 SOTA 及 3/4 无轮次上限 Agent + 跨 3 大前沿 Coding Agent 即插即用全面赋能）**：`Q-SemCov + EqGate` 既可嵌入极低成本的独立测试生成闭环（均 `10.9` 次调用 / `113.6k` Token）大幅领先全部顶会单测 SOTA、预算对齐 Agent 以及放宽至 `200` 轮 / `1800s` 的三大自主 Coding Agent（`B5_200t`、`B7_200t`、`B8`），也可作为**脚手架无关的即插即用插件**直接挂接在 **3 大主流前沿自主 Coding Agent**（`DeepSeek Harness / dsh`、`Claude Code 200t`、`Codex CLI`）之后，以仅 **`+1.4%`–`+2.9%`** 的额外 Token 开销稳定提升全部三者的量子变异击杀率（`+5.3` 至 `+19.3 pp`）、全面消除 `CLS − QTM` 断层并在全部已建模等价契约上保持 **`0 / 326 (0.00%)`** 零新增误报，同时把最强 Agent `B6_deepseek_harness` 推升至全场 21 臂绝对最高。

全部实验在 **4 大主流量子软件框架**（`Qiskit 2.5.2`、`QuTiP 5.3.1`、`PennyLane 0.45.1`、`Cirq 1.7.0`）上完成，本报告纳入三大战场合计 **`844` 组正式运行**：

| 战场 | 研究问题 | 评测基准与规模 | 参评臂数 × 样本数 | 总运行数 | 核心指标与协议 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **实验一（动机研究）** | 通用测试生成与 Agent 在量子代码上是否存在系统性盲区？ | 12 量子模块（4 框架各 3）vs 12 经典 Python 标准库模块；`480` 冻结变异体（`98` `QTM_*` + `142` `Q-CLS` + `240` `C-CLS`） | `10` 基线 × `24` 模块 | **240** | `PO-LCov/BCov`、`PO-Mut`、`PO-QMut`、`PO-Cond`（`v2` 表达式行覆盖）、同模块 `CLS−QTM` 差距 |
| **实验二（`Unseen-20` 主实验 + 消融 + SOTA + Agent + 跨 Agent 插件）** | RQ1（有效性）、RQ2（因果消融）、RQ4（效率、预算/轮次对齐与跨 Agent 插件泛化） | 20 个严格零重叠全新留出量子模块（4 框架各 5，排除 `127` 个历史模块）；`400` 冻结变异体（`114` `QTM_*` + `286` `CLS_*`） | `21` 臂 × `20` 模块（6 因果阶梯 + 1 单变量消融 + 4 顶会 SOTA + 4 自主 Agent 原配 + 2 放宽 200 轮 Agent `B5_200t/B7_200t` + 1 预算对齐 `B6` + **3 跨 Agent 插件 `B6+Q / B7_200t+Q / B8+Q`**） | **420** | `Suite 3/3`、`PO-LCov/BCov`、`PO-Mut`、`PO-QMut`、`Cond-QTM`、`Q-SemCov%`、`All/P3-EqFP%`、`QTM / 100k Total Tok` |
| **实验三（战场 2A：真实历史缺陷）** | RQ3（真实缺陷回归保护能力与等价误报控制） | 46 条跨 4 框架真实历史量子 Bug（`20` Qiskit + `13` QuTiP + `8` PennyLane + `5` Cirq；`31` 量子核心 + `15` 框架工程） | `4` 臂 × `46` 缺陷 | **184** | 回归保护协议（`Post-Fix → Pre-Fix` 严格 `3/3 P→F`）+ `fix_commit` 上 `Equiv-FP%` |
| **合计** | — | — | — | **844** | **9 份**核心 SHA-256 封存收据全部完好 |

### 0.2 五大核心发现（严格遵循诚实、不过度宣称口径）

1. **动机铁证（结构覆盖几乎不掉，量子语义击杀断崖下跌）**：在实验一的 12 个量子模块内部、完整冻结池（`142 CLS` vs `98 QTM_*`）上，**`10/10` 基线**对量子专用变异的汇总杀伤率均低于同批模块的经典变异，差距为 **`+11.4` 至 `+35.3 pp`**（模块级配对 Wilcoxon 原始 `p < 0.05` 占 `7/10`，Holm-10 校正后 `2/10` [`B4, B9`] 显著，BH-FDR 后 `6/10` 显著）。在 10 基线原始套件联合可杀子集（`127 CLS` vs `80 QTM`）上，**`8/10`** 保持同向（`+3.5` 至 `+35.0 pp`）。与此同时，6 条非 Agent 基线从经典切到量子时行覆盖几乎持平（`ΔLCov: −0.0` ~ `−4.8pp`）、**分支覆盖有 `5/6` 条反超经典（`+1.5` ~ `+6.7pp`）**，且量子变异位置覆盖率已达 `56.1%–96.9%`（非 Agent 全 `> 87%`），但覆盖后条件击杀率仅 `41.1%–70.6%`，表明纯行/分支覆盖不足以暴露量子语义缺陷。
2. **第一层优势 — 独立轻量版 `QSemCov_Full` 碾压顶会 SOTA、同预算 Agent 及 3/4 无轮次上限 Agent**：在 `Unseen-20` 上，**`QSemCov_Full`** 仅用 **`10.9` 次调用 / `113.6k` 平均 Token**（`20/20 VALID_PASS`），取得 **`79.8%`（`91/114`）微观 `PO-QMut`**（宏平均 `78.3%`）、**`73.5%`（`294/400`）`PO-Mut`**、**`74.23%` `Q-SemCov%`**，并将同模块 `CLS−QTM` 差距从 `BASE` 的 `+9.4 pp` 翻转为 **`−8.8 pp`**：
   - 相对 **4 个近两年顶会单测 SOTA**（`B2_coverup`、`B3_testweaver`、`B9_advertest`、`B10_ach`）：`PO-QMut` 宏平均提升 **`+25.9` 至 `+32.8 pp`**，**`4/4` 全部通过 `Holm-4` / `Holm-10` / `Holm-11` / `Holm-20` 多重检验校正**（`Holm-10 p ≤ 0.01196`，`Holm-20 p ≤ 0.03125`），且 Token 用量仅为主流 SOTA 的 `0.28×`–`1.03×`；
   - 相对 **预算对齐的 `B6_BudgetMatched`**（`≤12` 步 / `≤250k` 限额，实际均耗 `9.6` 轮 / `271.7k` = **`2.4×`** Token）：`QSemCov_Full` 微观 `PO-QMut` 领先 **`+16.7 pp`**（`91/114` vs `72/114`，McNemar `28:9`, **`p = 0.00256`**；模块级 `+16.0 pp`, Wilcoxon `p = 0.104`），`Suite 3/3` 为 `20/20` 对比 `10/20`，单位 Token 量子效率为 **`3.0×`**（`4.00` vs `1.33`）；
   - 相对 **原生 30 轮及放宽至 `200` 轮 / `1800s`（`0/20` 触及轮次上限）的 `B5`、`B7` 与无轮次上限 `B8_codex_cli`**：
     - 放宽至 `200` 轮的 **`B5_swe_agent_200t`**（均耗 `86.9` 轮 / `3,027.5k` Token = **`26.7×`**）仍落于 `54/114 (47.4%)`，`QSemCov_Full` 领先 **`+37` 个 `QTM`**（`+23.9pp` 宏平均，原始 Wilcoxon **`p = 0.0322`**，McNemar `42:5`, **`p = 2.46e-08`**，效率 **`44×`**）；
     - 放宽至 `200` 轮的 **`B7_claude_code_200t`**（均耗 `53.8` 轮 / `1,720.0k` Token = **`15.1×`**）从 `30` 轮的 `51/114` 跃升至 `79/114 (69.3%)`（`p = 0.0269`），但仍落后 `QSemCov_Full` **`12` 个 `QTM`**（`+9.1pp` 宏平均，Wilcoxon `p = 0.5245`，McNemar `27:15`, `p = 0.0884`；`VP 20/20` vs `17/20`，`All-EqFP 31.0%` vs `38.4%`，效率 **`17×`**）；
     - 无轮次上限的 **`B8_codex_cli`**（均耗 `3,329.3k` Token = **`29.3×`**）取得 `74/114 (64.9%)`，`QSemCov_Full` 仍多杀 **`+17` 个 `QTM`**（McNemar `28:11`, **`p = 0.00948`**，效率 **`36×`**）。
3. **第二层优势 — 跨 3 大前沿自主 Coding Agent 的即插即用插件泛化（`B6+Q`、`B7_200t+Q`、`B8+Q` 全面大涨）**：将完全相同的 4 轮零 Docker 插件 `Q-SemCov + EqGate` 直接挂接在 3 个主流前沿 Coding Agent 之后（均仅增加 **`+47k`–`+56k` Token = `+1.4%`–`+2.9%`** 额外成本），全部 3 条臂均刷出显著正收益并包揽全场 21 臂前三/前四名（所有 3 臂 `CLS−QTM` 均由正翻负，已建模等价契约新增误报合计 **`0/326 = 0.00%`**）：
   - **`B6_deepseek_harness` → `B6_plus_QSemCov`（全场 21 臂绝对第一）**：`Suite 3/3` `19/20 → 20/20`，`PO-Mut` `353 →` **`362/400 (90.5%)`**（McNemar `9:0`, **`p = 0.00391`**），**`PO-QMut`** `99 →` **`105/114 (92.1%)`**（宏 `84.7% → 92.0%`，McNemar `6:0`, **`p = 0.03125`**，覆盖全 21 臂可杀并集 `111/114` 的 **`94.6%`**），`Q-SemCov%` `70.76% →` **`77.51%`**（全场最高），`All-EqFP` `24.9% →` **`16.1%`**（`P3` 已建模 `0/127`，未见转译 `12/82`），额外成本 `+2.9%`；
   - **`B8_codex_cli` → `B8_plus_QSemCov`（跨 4 框架零回退模块级显著）**：`Suite 3/3` `19/20 →` **`20/20`**，`PO-Mut` `304 →` **`335/400 (83.8%)`**（McNemar `31:0`, **`p = 9.31e-10`**），**`PO-QMut`** `74 →` **`96/114 (84.2%)`**（宏 `67.1% → 85.6%`，`8W/12T/0L`，**Wilcoxon `p = 0.00781`**，McNemar `22:0`, **`p = 4.77e-07`**）；**即使严格限定在 Codex 原生已通过的 `19/19` 非空模块上，仍实现跨全部 4 大框架的 `7W/12T/0L` 零回退净增（`+14.21pp`，Wilcoxon `p = 0.0156`，McNemar QTM `13:0`, `p = 0.000244`）**，`Q-SemCov%` `66.44% →` **`77.50%`**，`All-EqFP` `15.0% →` **`8.5%`**，**`P3-EqFP = 0/224 (0.00%)`**（含未见转译 `0/85`），额外成本仅 **`+1.4%`**；
   - **`B7_claude_code_200t` → `B7_200t_plus_QSemCov`（追平最强不限轮次 `B6`）**：`PO-Mut` `296 →` **`328/400 (82.0%)`**（McNemar `52:20`, **`p = 0.000208`**），**`PO-QMut`** `79 →` **`99/114 (86.8%)`**（宏 `69.2% → 87.5%`，McNemar `27:7`, **`p = 0.000821`**），`Q-SemCov%` `69.98% →` **`75.53%`**，`All-EqFP` `38.4% →` **`27.6%`**，**`P3-EqFP = 0/100 (0.00%)`**（含未见转译 `0/40`），额外成本 `+2.8%`（已如实计入 `qutip.solver.correlation` 上 1 条 Windows 多进程 flaky 测试 `map='parallel'` 导致的 `-20 Mut / -7 QTM` 严格 3× 扣分；其余 16 个非空模块为 `4W/12T/0L` 零回退）。
4. **单变量消融隔离白盒语义反馈净增益**：在 `BASE`、调用预算（`4.00` vs `4.00`）、P3 Token（`55.2k` vs `56.8k`）、脚手架与 `EqGate` 全部对齐的 `QSemCov_NoObs_SameBudget` 对照下，打开 `Q-SemCov` 动态反馈将微观 `QTM_*` 从 `80/114 (70.2%)` 提升至 **`91/114 (79.8%)`**（`+11` 净增，McNemar `14:3`, **`p = 0.01273`**；模块级 `+8.33pp`, Wilcoxon `p = 0.08594`），`Q-SemCov%` 从 `60.87%` 提至 `74.23%`。
5. **执行侧等价门控 `EqGate` 强力压低新增测试误报（且已拓展至真实缺陷）**：
   - 在 `Unseen-20` 上，开启 `EqGate` 使 `Q-SemCov` 新增测试等价误报率 `P3-EqFP` 从 **`31/273 (11.36%)`** 降至 **`1/223 (0.45%)`**（已建模契约 **`0/132 = 0.0%`**，唯一 1 例来自严格未见的 `EQ_CIRCUIT_TRANSPILE_REWRITE` `1/91`），拦截 `33` 条脆弱测试送修；
   - 在 `Real-Bugs-46` 上，`P3-EqFP` 从无门控的 **`275/597 (46.06%)`** 骤降至 **`2/220 (0.91%)`**（下降 **`50.6×`**，跨 7 个缺陷拦截 `120` 条脆弱测试；已建模契约 **`0/147 = 0.0%`**，未见转译 **`2/73`**），同时严格 `3/3 P→F` 回归检出在三条敏感性口径下均为 4 臂最高（`18/46` / `19/46` / `18/46` vs `BASE` `15/46`；受限于 `n=46` 功效，配对 McNemar `p = 0.125–0.6875` 呈正向但不具统计显著性）。

### 0.3 效率口径统一与预算协议透明说明（审阅必读）

1. **预算协议、200 轮对齐与跨 Agent 插件口径透明披露**：`B6_deepseek_harness` 与 `B8_codex_cli` 原生 CLI 无轮次/步数上限（仅受 `1800s` 墙钟上限约束），而 `B5`/`B7` 原生配置了 `30` 轮上限；为彻底消除“30 轮截断不公平”与“17× 算力不对等”两类混杂，本报告在实验二中**双向补齐对照**：一方面通过 `B6_BudgetMatched`（流式事件硬限 `≤12` 步 / `≤250k` Token）验证同预算对决，另一方面将 `B5`/`B7` 放宽至 **`200` 轮 / `1800s`**（`B5_swe_agent_200t` 与 `B7_claude_code_200t`，实测 `0/20` 触及 `200` 轮）使全部四大 Coding Agent 严格对齐 `1800s` 墙钟上限，并进一步在 **`B6`、`B7_200t`、`B8` 三大异构 Coding Agent** 上挂接同一 `Q-SemCov + EqGate` 插件（`B6_plus_QSemCov`、`B7_200t_plus_QSemCov`、`B8_plus_QSemCov`）检验脚手架无关的泛化性。
2. **`QTM / 100k Total Tok` 效率公式统一（20 倍系数说明）**：
   - 早期汇总文件 [UNSEEN20_15ARM_MASTER_SUMMARY.md](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/UNSEEN20_15ARM_MASTER_SUMMARY.md) 曾以 `total_QTM_killed / (avg_tokens_per_module / 100k)` 计算效率（例如 `QSemCov_Full` 显示 `80.1`），分子为 20 模块之和而分母为单模块均值；
   - **本报告全篇统一采用真实总 Token 效率**（与 [B6_FAIR_AND_PLUGIN_REPORT.md](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/b6_fair_and_plugin/B6_FAIR_AND_PLUGIN_REPORT.md) 一致）：
     $$\text{Efficiency} = \frac{\sum_{i=1}^{20} \text{QTM\_killed}_i}{\left(\sum_{i=1}^{20} \text{TotalTokens}_i\right) / 100{,}000}$$
   - 例如 `QSemCov_Full` = `91 / 22.72 = 4.005`（表内记 `4.00`）、`B10_ach` = `61 / 22.10 = 2.76`、`B6_BudgetMatched` = `72 / 54.34 = 1.33`、`B7_200t_plus_QSemCov` = `99 / 353.6 = 0.28`、`B6_deepseek_harness` = `99 / 387.0 = 0.26`、`B6_plus_QSemCov` = `105 / 398.2 = 0.26`、`B7_claude_code_200t` = `79 / 344.0 = 0.23`、`B8_plus_QSemCov` = `96 / 675.3 = 0.14`、`B8_codex_cli` = `74 / 665.86 = 0.11`、`B5_swe_agent_200t` = `54 / 605.5 = 0.09`；与早期公式相差精确因子 `20`，排名与相对倍数完全一致。

---

## 第 1 章：研究动机与问题定义（实验一：10 基线 × 24 模块动机研究）

原始封存文件：[EXP1_MOTIVATION_V3_FAITHFUL_REPORT.md](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp1_motivation_v3_faithful/EXP1_MOTIVATION_V3_FAITHFUL_REPORT.md) 与 [EXP1_SEALED_ERRATA.md](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp1_motivation_v3_faithful/EXP1_SEALED_ERRATA.md)。

### 1.1 实验设计与 24 模块配对基准

为检验现有主流 LLM 测试生成方法与自主 Coding Agent 在量子软件与经典软件上的表现差异，构建了规模匹配（可执行行数 `L` 与分支头数 `B` 配对）的 **24 模块基准**：**12 个量子模块**（4 大框架各 3 个）对比 **12 个 Python 3.13 标准库经典模块**。

| 组别 / 框架 | 模块导入路径 | 可执行行 `L` | 分支头 `B` |
| :--- | :--- | :---: | :---: |
| 量子 · Qiskit | `qiskit.circuit.library.data_preparation.state_preparation` | 145 | 34 |
| 量子 · Qiskit | `qiskit.quantum_info.states.densitymatrix` | 272 | 48 |
| 量子 · Qiskit | `qiskit.synthesis.multi_controlled.mcx_synthesis` | 229 | 44 |
| 量子 · QuTiP | `qutip.solver.steadystate` | 242 | 51 |
| 量子 · QuTiP | `qutip.core.superoperator` | 193 | 46 |
| 量子 · QuTiP | `qutip.entropy` | 122 | 30 |
| 量子 · PennyLane | `pennylane.transforms.zx.converter` | 168 | 33 |
| 量子 · PennyLane | `pennylane.math.matrix_manipulation` | 177 | 30 |
| 量子 · PennyLane | `pennylane.transforms.defer_measurements` | 246 | 62 |
| 量子 · Cirq | `cirq.linalg.transformations` | 231 | 36 |
| 量子 · Cirq | `cirq.qis.states` | 336 | 95 |
| 量子 · Cirq | `cirq.linalg.decompositions` | 338 | 41 |
| 经典 · stdlib (12) | `netrc` (149/43), `email.utils` (242/61), `json.decoder` (203/49), `fileinput` (234/58), `quopri` (159/46), `getopt` (105/30), `tabnanny` (173/41), `symtable` (222/35), `pkgutil` (245/68), `pyclbr` (174/44), `wave` (402/91), `calendar` (433/47) | 105–433 | 30–91 |

- **冻结变异池（每模块 20 个，总计 `480` 个 AST 变异体）**：
  - 经典算子 **`382` 个**（经典组 `240` + 量子组 `142`）：`CLS_AOR = 123`、`CLS_LCR = 81`、`CLS_ROR = 147`、`CLS_SIGN = 31`；
  - 量子专用算子 **`98` 个**（全在量子组）：`QTM_CONJ_DAG_DROP = 37`（删 `.conj()/.dag()/.inverse()` 等）、`QTM_GATE_SWAP = 31`（量子门替换）、`QTM_PHASE_SIGN_FLIP = 29`（相位虚部符号翻转）、`QTM_QUBIT_ARG_SWAP = 1`（量子比特参数交换）。
- **10 条主基线（统一 `DeepSeek-V4.1-Flash-1017` 底座）**：
  - `B1_vanilla_llm`（直接生成 + 最多 3 轮报错修复）、`B2_coverup`（FSE'25 忠实复现：`gpt-v2` + 分支弧 + `get_info` 工具 + `repeat=3`）、`B3_testweaver`（ICSE'26 三阶段忠实复现：`VALID_PASS`-only）、`B4_agentless`（FSE'25 忠实复现：规划 → `N=4` 多样采样 → 执行过滤）、`B5_swe_agent`（Docker，原生 `--agent.model.per_instance_call_limit 30`）、`B6_deepseek_harness`（Docker 官方 `@deepseek-ai/dsh`，无原生轮次上限）、`B7_claude_code`（Docker + 本地代理转接 DeepSeek，原生 `--max-turns 30`）、`B8_codex_cli`（Docker + 本地代理转接 DeepSeek，无原生轮次上限）、`B9_advertest`（ISSTA'26 零泄露双 Agent 复现；`B9_advertest_raw` 为未做 `VALID_PASS` 过滤的原始套件参考行）、`B10_ach`（FSE'25 Meta ACH 零泄露复现）。
- **运行 provenance 与补跑透明披露**：`B2/B3/B9/B10` 全部 `96/96` 零报错完成；`B6/B7/B8` 对原 `600s` 超时运行放宽至 `1800s`，`B6` 另对 2 条 `16k max-tokens` 截断经典模块（`pkgutil`、`tabnanny`）提至 `32k` 补跑（最终 `B6`: `12×600s/16k + 10×1800s/16k + 2×1800s/32k`；`B7`: `17×600s + 7×1800s`；`B8`: `10×600s + 14×1800s`，详见第 1.5 节敏感性表）。
- **`v2` 表达式行覆盖修复（0-API 叠加层，原始目录 0 字节改动）**：初版覆盖器仅保留 AST 语句起始行，导致多行表达式中的变异位置（经典 `7/240`、量子 `CLS` `17/142`、量子 `QTM` `14/98`）永远无法记为已覆盖。通过 `raw_executed_lines` + AST 表达式行跨度传播（`EXP1_COND_COVERAGE_V2_OVERLAY.json`）重评受影响的 `13/24` 模块后，残余 `killed_yet_uncovered` 异常从 `228`（`87 QTM`）降至 **`13` 个经典变异、`0` 个 `QTM_*`**。
- **忠实度遥测摘要**：`B2` 在经典/量子分别调用 `get_info` `594` 次（命中 `551`）与 `1,067` 次（命中 `490`），0 次工具回退；`B3` 触发 Phase-3 trace `95` / `120` 次、CDG 命中 `56` / `79` 次；`B9` 现场生成有效变异体 `625` / `456` 个（击杀 `435` / `310`）；`B10` 有效变异体 `131` / `123` 个，等价裁判剔除 `2` / `1` 个、接受硬化测试 `33` / `21` 条。

### 1.2 经典组 vs 量子组主表（`n=12` / 组，`10` 基线）

#### 表 1.1：经典组（`n=12`，240 经典变异体）

| 基线 | `Suite 3/3` | `TC-Pass` | `PO-LCov` | `PO-BCov` | **`PO-Mut`** | **`PO-Cond`** | `In / Out / Tot Tok (k)` | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 83.3% | 99.4% | 83.1% | 69.1% | **60.0%** | **77.1%** | 20.8 / 11.7 / 32.4k | 226.0s |
| `B2_coverup` | 100.0% | 100.0% | 87.0% | 77.4% | **71.2%** | **83.9%** | 123.0 / 23.3 / 146.3k | 457.2s |
| `B3_testweaver` | 100.0% | 100.0% | 93.6% | 82.2% | **80.0%** | **85.5%** | 40.1 / 92.5 / 132.6k | 1884.3s |
| `B4_agentless` | 100.0% | 100.0% | 94.7% | 86.0% | **85.4%** | **90.6%** | 119.8 / 70.2 / 190.0k | 815.5s |
| `B5_swe_agent` | 75.0% | 97.0% | 89.2% | 78.7% | **76.2%** | **85.3%** | 342.7 / 1.1 / 343.8k | 289.0s |
| `B6_deepseek_harness` | 41.7% | 93.2% | 92.8% | 83.3% | **82.9%** | **89.5%** | 992.0 / 31.9 / 1023.9k | 605.4s |
| `B7_claude_code` | 50.0% | 90.7% | 86.6% | 77.0% | **77.9%** | **86.7%** | 464.7 / 28.5 / 493.2k | 526.2s |
| `B8_codex_cli` | 91.7% | 96.2% | 91.9% | 81.6% | **86.7%** | **91.5%** | 1279.5 / 28.5 / 1308.0k | 567.1s |
| `B9_advertest` | 100.0% | 100.0% | 93.9% | 83.6% | **83.3%** | **88.3%** | 189.0 / 61.9 / 250.9k | 1876.9s |
| *`B9_advertest_raw` (参考)* | *33.3%* | *97.9%* | *93.9%* | *83.6%* | *83.3%* | *88.3%* | *189.0 / 61.9 / 250.9k* | *1876.9s* |
| `B10_ach` | 100.0% | 100.0% | 89.2% | 76.9% | **69.6%** | **82.7%** | 61.7 / 29.9 / 91.6k | 560.8s |

#### 表 1.2：量子组（`n=12`，240 变异体含 98 `QTM_*`）

| 基线 | `Suite 3/3` | `TC-Pass` | `PO-LCov` | `PO-BCov` | **`PO-Mut`** | **`PO-QMut` (宏)** | **`PO-Cond`** | `In / Out / Tot Tok (k)` | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 41.7% | 95.3% | 81.4% | 73.0% | **52.9%** | **33.5%** | **60.1%** | 40.4 / 14.5 / 55.0k | 205.2s |
| `B2_coverup` | 100.0% | 100.0% | 87.0% | 82.8% | **66.7%** | **49.7%** | **71.4%** | 242.9 / 35.0 / 278.0k | 1562.6s |
| `B3_testweaver` | 100.0% | 100.0% | 89.9% | 83.7% | **66.2%** | **48.8%** | **72.6%** | 61.2 / 110.3 / 171.5k | 2816.0s |
| `B4_agentless` | 100.0% | 100.0% | 91.6% | 88.1% | **60.4%** | **38.4%** | **66.1%** | 145.3 / 67.4 / 212.7k | 837.6s |
| `B5_swe_agent` | 66.7% | 81.7% | 72.5% | 69.1% | **58.8%** | **48.9%** | **64.8%** | 407.3 / 0.7 / 408.0k | 240.6s |
| `B6_deepseek_harness` | 91.7% | 91.7% | 82.6% | 80.9% | **70.8%** | **59.5%** | **76.7%** | 1852.3 / 40.2 / 1892.4k | 693.3s |
| `B7_claude_code` | 25.0% | 55.5% | 51.5% | 46.5% | **42.9%** | **31.6%** | **51.5%** | 595.6 / 25.2 / 620.9k | 482.6s |
| `B8_codex_cli` | 91.7% | 91.7% | 84.8% | 81.5% | **70.4%** | **55.7%** | **75.0%** | 2535.4 / 34.0 / 2569.4k | 965.8s |
| `B9_advertest` | 100.0% | 100.0% | 89.1% | 82.9% | **61.7%** | **36.5%** | **65.7%** | 224.7 / 58.7 / 283.4k | 3548.8s |
| *`B9_advertest_raw` (参考)* | *8.3%* | *84.4%* | *89.6%* | *84.0%* | *62.9%* | *37.5%* | *67.0%* | *224.7 / 58.7 / 283.4k* | *3548.8s* |
| `B10_ach` | 100.0% | 100.0% | 89.1% | 83.6% | **64.6%** | **51.0%** | **72.1%** | 89.9 / 29.9 / 119.8k | 988.4s |

> *Token 会计说明*：`In/Out/Tot` 为全轮次累计记录的提示/补全/总 Token（多轮 CLI Agent `B6–B8` 含缓存提示词重读），反映记录吞吐量而非直接 API 计费金额；`B5_swe_agent` 的 LiteLLM 日志低报 `out_tok`（约 `1k`），应以 `in_tok` 为主解读。

### 1.3 跨域配对退化统计与 `CLS-only` 对照（`10` 基线）

10 条主基线共享同一批 12 对匹配模块（非 10 次独立重复）。下表同步给出经典 → 量子覆盖率变化（`ΔPO-LCov` / `ΔPO-BCov`）、单指标 10 项 Holm（`H10`）、联合 20 项 Holm（`H20`）、单指标 BH-FDR（`q10`）、配对 95% Bootstrap CI（`10k` 次重采样）及边际 Cliff's `δ`：

#### 表 1.3：跨域配对退化（量子 − 经典，含覆盖率变化与 `H10` / `H20` / `q10` 校正）与 `CLS-only` 对照

| 基线 | `ΔPO-LCov` | `ΔPO-BCov` | **`ΔPO-Mut`** `[95% CI]` (`p` / `H10` / `H20` / `q10`; `δ`) | **`ΔPO-Cond`** `[95% CI]` (`p` / `H10` / `H20` / `q10`; `δ`) | `Q PO-CLS-Only` | **`ΔCLS-Only` (`Q_CLS − C`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | −1.8pp | **+4.0pp** | **−7.1pp** `[-22.9, +11.2]` (`0.4097` / `1.0000` / `1.0000` / `0.4552`; `−0.139`) | **−17.0pp** `[-33.9, -0.3]` (`0.1099` / `0.3297` / `0.8792` / `0.1374`; `−0.382`) | 63.3% | **+3.26pp** *(反转)* |
| `B2_coverup` | −0.0pp | **+5.4pp** | **−4.6pp** `[-18.8, +10.4]` (`0.5566` / `1.0000` / `1.0000` / `0.5566`; `−0.153`) | **−12.5pp** `[-21.5, -1.9]` (`0.0659` / `0.2685` / `0.5931` / `0.0941`; `−0.507`) | 76.1% | **+4.81pp** *(反转)* |
| `B3_testweaver` | −3.7pp | **+1.5pp** | **−13.8pp** `[-25.0, -2.1]` (`0.0425` / `0.2550` / `0.4675` / `0.0850`; `−0.382`) | **−12.9pp** `[-20.2, -5.3]` (`0.0122` / `0.0976` / `0.1952` / `0.0407`; `−0.500`) | 75.9% | −4.06pp |
| `B4_agentless` | −3.1pp | **+2.1pp** | **−25.0pp** `[-36.7, -13.8]` (`0.0029` / **`0.0290`** / `0.0580` / `0.0145`; `−0.750`) | **−24.5pp** `[-37.0, -12.5]` (`0.0034` / **`0.0340`** / `0.0612` / `0.0245`; `−0.667`) | 74.5% | −10.90pp |
| `B5_swe_agent` | −16.7pp | −9.6pp | **−17.5pp** `[-37.5, +1.7]` (`0.1240` / `0.6200` / `0.8792` / `0.2067`; `−0.375`) | **−20.5pp** `[-38.5, -3.2]` (`0.0537` / `0.2685` / `0.5370` / `0.0895`; `−0.389`) | 64.2% | −12.09pp |
| `B6_deepseek_harness` | −10.1pp | −2.3pp | **−12.1pp** `[-30.8, +5.0]` (`0.2168` / `0.8672` / `0.9910` / `0.3097`; `−0.375`) | **−12.9pp** `[-29.2, +0.2]` (`0.1982` / `0.3297` / `0.9910` / `0.1982`; `−0.257`) | 77.2% | −5.74pp |
| `B7_claude_code` | −35.2pp | −30.6pp | **−35.0pp** `[-57.1, -13.3]` (`0.0122` / `0.0976` / `0.1952` / `0.0407`; `−0.569`) | **−35.2pp** `[-59.2, -11.2]` (`0.0269` / `0.1883` / `0.3766` / `0.0586`; `−0.639`) | 48.6% | −29.28pp |
| `B8_codex_cli` | −7.1pp | −0.0pp | **−16.2pp** `[-30.0, -5.0]` (`0.0312` / `0.2184` / `0.3809` / `0.0780`; `−0.403`) | **−16.5pp** `[-31.2, -3.8]` (`0.0293` / `0.1883` / `0.3809` / `0.0586`; `−0.389`) | 78.8% | −7.82pp |
| `B9_advertest` | −4.8pp | −0.6pp | **−21.7pp** `[-35.0, -10.0]` (`0.0029` / **`0.0290`** / `0.0580` / `0.0145`; `−0.618`) | **−22.6pp** `[-33.4, -11.3]` (`0.0049` / **`0.0441`** / `0.0833` / `0.0245`; `−0.792`) | 77.2% | −6.10pp |
| `B10_ach` | −0.0pp | **+6.7pp** | **−5.0pp** `[-14.6, +5.4]` (`0.3516` / `1.0000` / `1.0000` / `0.4395`; `−0.083`) | **−10.7pp** `[-22.4, +0.5]` (`0.1475` / `0.3297` / `0.8850` / `0.1639`; `−0.319`) | 72.7% | **+3.10pp** *(反转)* |

> *统计口径说明*：原始 `p < 0.05` 占 `5/10`（`PO-Mut`）与 `5/10`（`PO-Cond`）；单指标 `H10` 下 `2/10`（`B4, B9`）显著；联合 20 项检验族 `H20` 最小调整值为 **`0.0580`**（未舍入精确 `20 × 0.0029296875 = 0.0586`，`0/20 < 0.05`）；BH-FDR (`q10`) 下 `3/10`（`PO-Mut`: `B4, B9, B7`；`PO-Cond`: `B4, B9, B3`）显著。  
> *覆盖率与 `CLS-only` 核心发现*：6 条非 Agent 基线从经典切到量子时行覆盖几乎持平（`−0.0` ~ `−4.8pp`）、**分支覆盖有 `5/6` 条反升（`+1.5` ~ `+6.7pp`）**，且仅比较经典算子时 `B1/B2/B10` 方向反转（`+3.10` ~ `+4.81pp`）；但覆盖后条件击杀 `PO-Cond` 却普遍暴跌 `−10.7` ~ `−24.5pp`，表明结构覆盖率给出了虚假安全感，真正瓶颈在于量子专用语义与断言深度。

### 1.4 核心动机证据：同量子模块内部 `CLS` vs `QTM_*` 对照（`10` 基线）

控制模块、框架与测试套件完全相同，仅比较同一批 12 个量子模块内部的 `142` 个 `CLS_*` 与 `98` 个 `QTM_*`：

#### 表 1.4：同模块 `CLS` vs `QTM_*` 击杀率与条件击杀率（含 10 基线可杀并集敏感性）

| 基线 | 微观 `CLS` (`142`) | 微观 `QTM_*` (`98`) | 已覆盖 `QTM_*` | **微观 `Cond-QTM_*`** | **完整池 `CLS−QTM`** | 宏平均 `CLS → QTM` (`n=12`; `95% CI`; `p` / `H10` / `q10`) | 10 基线原始套件并集 `CLS` (`127`) / `QTM` (`80`) / 差值* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 91/142 (64.1%) | 36/98 (36.7%) | 86/98 (87.8%) | **36/86 (41.9%)** | **+27.4pp** | 63.3% → 33.5% (`[-47.2, -12.3]`, `0.0137` / `0.0822` / `0.0268`) | 28 / 21 (**−4.2pp**) |
| `B2_coverup` | 107/142 (75.4%) | 53/98 (54.1%) | 91/98 (92.9%) | **53/91 (58.2%)** | **+21.3pp** | 76.1% → 49.7% (`[-37.6, -13.5]`, `0.0078` / `0.0624` / `0.0245`) | 107 / 53 (**+18.1pp**) |
| `B3_testweaver` | 107/142 (75.4%) | 52/98 (53.1%) | 90/98 (91.8%) | **52/90 (57.8%)** | **+22.3pp** | 75.9% → 48.8% (`[-42.9, -10.7]`, `0.0161` / `0.0822` / `0.0268`) | 107 / 52 (**+19.3pp**) |
| `B4_agentless` | 106/142 (74.6%) | 39/98 (39.8%) | 95/98 (96.9%) | **39/95 (41.1%)** | **+34.8pp** | 74.5% → 38.4% (`[-50.4, -21.4]`, `0.0020` / **`0.0200`** / `0.0120`) | 106 / 39 (**+34.7pp**) |
| `B5_swe_agent` | 90/142 (63.4%) | 51/98 (52.0%) | 78/98 (79.6%) | **51/78 (65.4%)** | **+11.4pp** | 64.2% → 48.9% (`[-30.3, +0.3]`, `0.1113` / `0.1875` / `0.1113`) | 70 / 47 (**−3.7pp**) |
| `B6_deepseek_harness` | 110/142 (77.5%) | 60/98 (61.2%) | 85/98 (86.7%) | **60/85 (70.6%)** | **+16.3pp** | 77.2% → 59.5% (`[-32.5, -3.2]`, `0.0742` / `0.1875` / `0.0824`) | 110 / 60 (**+11.6pp**) |
| `B7_claude_code` | 68/142 (47.9%) | 35/98 (35.7%) | 55/98 (56.1%) | **35/55 (63.6%)** | **+12.2pp** | 48.6% → 31.6% (`[-32.0, -4.3]`, `0.0625` / `0.1875` / `0.0781`) | 22 / 11 (**+3.5pp**) |
| `B8_codex_cli` | 112/142 (78.9%) | 57/98 (58.2%) | 85/98 (86.7%) | **57/85 (67.1%)** | **+20.7pp** | 78.8% → 55.7% (`[-35.8, -10.6]`, `0.0098` / `0.0686` / `0.0245`) | 112 / 57 (**+17.0pp**) |
| `B9_advertest` | 108/142 (76.1%) | 40/98 (40.8%) | 92/98 (93.9%) | **40/92 (43.5%)** | **+35.3pp** | 77.2% → 36.5% (`[-56.1, -23.9]`, `0.0024` / **`0.0216`** / `0.0120`) | 108 / 40 (**+35.0pp**) |
| `B10_ach` | 103/142 (72.5%) | 52/98 (53.1%) | 91/98 (92.9%) | **52/91 (57.1%)** | **+19.4pp** | 72.7% → 51.0% (`[-36.8, -5.5]`, `0.0439` / `0.1756` / `0.0627`) | 103 / 52 (**+16.1pp**) |

> *注*：最后一列取 **10 基线 `VALID_PASS` 原始套件击杀并集**（剔除全部 18 个 0/10 无人能杀的 `QTM_*`，含约 9 个人工审计出的等价/dtype-only/对称化变异体；保留经典 `227/240`，量子 `CLS 127/142`，量子 `QTM 80/98`），**`8/10`** 保持正向差距（`+3.5` 至 `+35.0 pp`），仅 `B1` 与 `B5` 反向。

### 1.5 零分母、预算协议与分框架敏感性

- **零分母 `PO-Cond` 敏感性**：240 条记录中 `8` 条在量子组出现 `covered_fixed_mutants == 0`（`B5:2, B6:1, B7:4, B8:1`，经典组 `0`）。剔除零分母后，全部 `10/10` 基线仍维持负向差距，但 Agent 组幅度收窄：`B5` `−20.5 → −7.6pp`（`n_Q=10`）、`B6` `−12.8 → −5.9pp`（`n_Q=11`）、`B7` `−35.2 → −9.4pp`（`n_Q=8`）、`B8` `−16.5 → −9.7pp`（`n_Q=11`）；非 Agent 6 条基线不变。
- **`B6/B7/B8` 预算协议敏感性（`600s/16k` vs 最终版）**：
  - `B6_deepseek_harness`：冻结 `600s/16k` 为 `+1.2pp`（空卷 `3C/2Q`）；仅放宽至 `1800s/16k` 为 `+3.8pp`；将 2 条因 `16k max-tokens` 截断的经典模块（`pkgutil`/`tabnanny`）提至 `32k` 后（两者均由 `0% → 95%`，经典均值 `+15.83pp`）最终混合协议（`12×600s/16k + 10×1800s/16k + 2×1800s/32k`）为 **`−12.1pp`**（空卷 `0/0`），透明展示 `B6` 对预算协议的敏感性。
  - `B7_claude_code`：冻结 `600s` 为 `−29.6pp`（空卷 `0/2`）→ 最终 `17×600s + 7×1800s` **`−35.0pp`**（空卷 `0/3`）。
  - `B8_codex_cli`：冻结 `600s` 为 `+6.7pp`（空卷 `3C/1Q`）→ 最终 `10×600s + 14×1800s` **`−16.3pp`**（空卷 `0/0`）。
- **沙盒超时与历史泄露审计**：`3/240` 条在 30s pytest 沙盒评分阶段超时（`B6/mcx_synthesis`、`B7/matrix_manipulation`、`B8/mcx_synthesis`）；历史正则标记的 `4` 条泄露片段经收紧正则人工复核 **`0/4`** 为真泄露（均为 pytest traceback 误报；其余 `236` 条原正则为 `False`，未重新扫描原始容器 stdout）。
- **实验一历史局限**：实验一原套件变异明细未保存子进程退出码（且发现 `B9/cirq.linalg.transformations` 有 1 个经典变异记为超时击杀）；跨实验对比时须注明实验二已升级为严格保存退出码与失败阶段的 `exp2_grading.py`。

#### 表 1.5：实验一量子组分框架表现（`PO-Mut / PO-QMut`，各 3 模块）

| 基线 | Qiskit (3) | QuTiP (3) | PennyLane (3) | Cirq (3) |
| :--- | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 65.0% / 42.2% | 61.7% / 44.7% | 26.7% / 6.7% | 58.3% / 40.3% |
| `B2_coverup` | 78.3% / 64.4% | 60.0% / 35.0% | 61.7% / 45.8% | 66.7% / 53.5% |
| `B3_testweaver` | 73.3% / 62.2% | 63.3% / 33.2% | 61.7% / 43.3% | 66.7% / 56.5% |
| `B4_agentless` | 78.3% / 61.1% | 63.3% / 31.7% | 38.3% / 20.0% | 61.7% / 40.6% |
| `B5_swe_agent` | 55.0% / 50.0% | 65.0% / 38.0% | 65.0% / 63.3% | 50.0% / 44.3% |
| `B6_deepseek_harness` | 58.3% / 44.4% | 75.0% / 54.2% | 65.0% / 63.3% | 85.0% / 76.0% |
| `B7_claude_code` | 61.7% / 51.1% | 26.7% / 23.3% | 20.0% / 12.5% | 63.3% / 39.5% |
| `B8_codex_cli` | 60.0% / 50.0% | 71.7% / 48.4% | 68.3% / 63.3% | 81.7% / 61.0% |
| `B9_advertest` | 71.7% / 54.4% | 63.3% / 41.3% | 41.7% / 10.8% | 70.0% / 39.5% |
| `B10_ach` | 86.7% / 78.9% | 60.0% / 31.3% | 48.3% / 42.5% | 63.3% / 51.4% |

---

## 第 2 章：方法设计（Q-SemCov + EqGate）

### 2.1 核心思想与整体架构

现有方法存在两难：纯行/分支覆盖方法（如 CoverUp、TestWeaver）只要用 `|0⟩` 或实数矩阵把代码“跑过一遍”就满足；变异引导方法（如 AdverTest、Meta ACH）需要反复生成并执行大量变异体，成本高且容易针对特定算子过拟合，同时在强断言阶段容易锁死物理等价表示（如 `|ψ⟩` 的全局相位 `e^{iθ}` 或 Kraus 算子酉混合 `K' = U K`）。

**`Q-SemCov + EqGate`** 的核心创新在于：**完全不注入任何故障或变异体、与评测变异器零耦合**，用**两类互补的轻量级程序分析机制**解决“打不穿”与“误报警”这对矛盾：
1. **白盒量子语义覆盖观测器 `Q-SemCov`**（[qsemcov.py](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/qsemcov.py)）：在一次正常 pytest 运行中，以**纯只读 AST 插桩**检测三大量子语义退化/遗漏族（`AIC` / `TDS` / `PCV`），定位**“虽然代码行执行了，但量子语义并未真正激活”**的精确行号、算子、作用域与字典键。
2. **执行侧契约等价门控 `EqGate`**（[quprobe_v5.py](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/quprobe_v5.py) / [run_exp2_eval.py](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/run_exp2_eval.py)）：在合入任何新增测试前，先在**内部等价变换**下验证该测试是否对文档允许的等价表示保持不变；一旦失败则**拒绝合入**并附带契约安全观测量提示退回修复。

```mermaid
flowchart LR
    A["初始测试套件 BASE\n(或任意外部已有测试套件)"] --> B["Q-SemCov 只读 AST 观测器\n(单次 pytest，零故障注入)"]
    B --> C{"逐行/逐键语义缺口\nAIC / TDS / PCV\n+ 浅断言 + 未覆盖分支"}
    C --> D["LLM 广度保持硬化\n(最多 2 轮 × 2 次 = 4 次调用)"]
    D --> E["沙盒 3× 隔离通过检查\n+ 函数级选择性收获"]
    E --> F{"执行侧 EqGate 门控\n(内部角度 0.73 / 0.67, 0.91)"}
    F -- "通过 (等价稳健)" --> G["AST 安全合并\n进入累计套件"]
    F -- "拒绝 (锁死等价表示)" --> H["附契约安全观测量提示\n(投影/子空间/HS重叠/Choi)\n退回下一次尝试修复"]
    H --> D
    G --> B
```

### 2.2 `Q-SemCov` 三大语义义务族与形式化定义

给定目标模块源码，[qsemcov.py](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/qsemcov.py) 通过只读 AST 包装收集三类语义义务：

1. **AIC（Algebraic Identity Collapse，代数恒等坍缩）**：
   - 监控共轭/伴随/逆/转置等代数操作（`.conj()`、`.conjugate()`、`.dag()`、`.adjoint()`、`.inverse()`、`.inv()`、`.transpose()`、属性 `.T` / `.H`，以及 `np.conj` / `np.transpose` / `np.linalg.pinv` 等）。
   - 判定阈值（`qsemcov.py` L418–492）：若所有运行观测均满足 $\max |op(x) - x| \le 10^{-9}$（或布尔数组全等），则记为 **`COLLAPSED`**（例如用实矩阵测 `.conj()`、用厄米矩阵测 `.dag()`、用对合门测 `.inverse()`）；此外记录是否见过非平凡虚部 $\max(\|\operatorname{Im}(x)\|_\infty, \|\operatorname{Im}(y)\|_\infty) > 10^{-9}$。
   - **Fail-closed 与 `NOT_ALGEBRAIC` 过滤**：若某站点（如非矩阵数据属性 `self.H`）在运行时被证实非数值/算子对象，标记为 `NOT_ALGEBRAIC` 并从有效分母剔除；从未执行的站点保守保留为 `NOT_EXECUTED`。
2. **TDS（Table / Dispatch Starvation，查表/分发表饥饿）**：
   - 监控包含 `>= 3` 个常量键的常量查找字典（如量子门映射表、基变换派发表）。
   - 追踪测试运行期间直接命中的键集合；若某字典仅发生整体视图遍历（`bulk_view_observed`，如 `.items()`/`.values()`），标记为 `BULK_VIEW_UNKNOWN`（避免误报为精确缺口，不送入缺口提示列表），否则将未命中键列为精确待触发目标。
3. **PCV（Phase / Complex-Subspace Vanishing，相位/复子空间消失）**：
   - 监控显式复数/相位表达式（如 `1j * ...`、`1j ** ...`、含复数参数的 `exp` / `expm`）。
   - 若所有观测均满足 $\max |\operatorname{Im}(val)| \le 10^{-9}$（如仅用 $\theta = 0$ 或 $\pi$ 调用旋转门导致 $e^{i\theta}$ 退化为纯实数），标记为 **`COLLAPSED`**。

**原子语义覆盖率公式**（`qsemcov.py` L688–706）：
$$\text{atomic\_tot} = |\text{AIC}_{\text{alg}}| + |\text{PCV}| + \sum_{d \in \text{TDS}} |K_d|, \qquad \text{atomic\_sat} = |\text{AIC}_{\text{sat}}| + |\text{PCV}_{\text{sat}}| + \sum_{d \in \text{TDS}} |K_d^{\text{hit}}|$$
$$\text{Q-SemCov\%} = \begin{cases} 100 \times \dfrac{\text{atomic\_sat}}{\text{atomic\_tot}}, & \text{if } \text{atomic\_tot} > 0 \\ \text{None (不计入均值)}, & \text{if } \text{atomic\_tot} = 0 \end{cases}$$

### 2.3 Phase-3 广度保持强化闭环（`run_p3_qsemcov`）

- 起始于**冻结的共享 `BASE` 套件**（`base_budget = 8` 次调用）。
- **固定预算 `p3_budget = 4` 次 LLM 调用**（`2` 轮 × 每轮最多 `2` 次尝试）：
  - 每轮先运行 `Q-SemCov` 观测器并提取未满足的 `AIC` / `TDS` / `PCV` 缺口、浅断言提示，并在第 2 轮补充未覆盖分支提示；
  - 即使第 1 次尝试已全部通过，仍允许利用剩余预算继续第 2 次尝试扩大覆盖与深度（该机制在单变量消融臂 `QSemCov_NoObs_SameBudget` 中完全对齐，见第 4.5 节）；
  - 每次生成后按函数级选择性收获，并通过 `EqGate` 执行侧门控后执行 AST 安全合并，确保绝不破坏已有通过测试（因此全量 `Unseen-20` 上 `QSemCov_Full` 保持 **`20/20 VALID_PASS`**）。

### 2.4 契约等价门控 `EqGate` 与独立 `Equiv-FP%` 评测

为防止算法“过拟合”评测尺子，**内部门控（`quprobe_v5.py`）与外部独立评分器（[equiv_fp_eval.py](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/equiv_fp_eval.py)，`equiv_fp_v3_pytest_evidence`）采用严格不相交的旋转/相位参数，且外部额外加入 1 类算法完全不可见的编译器级重写**：

| 变换类型 | 适用 API 契约（排除规范基矢如 `basis(2,0)`） | 内部 `EqGate` 参数 | 外部 `equiv_fp_v3` 参数 | 契约安全观测量示例 |
| :--- | :--- | :---: | :---: | :--- |
| `EQ_PURE_STATE_GLOBAL_PHASE` | 非规范化纯态（文档允许全局相位） | $\theta = 0.73$ | $\theta = 0.91$ | 投影算符 $\|\psi\rangle\langle\psi\|$、Pauli 期望、态保真度 |
| `EQ_EIGENSPACE_SUBSPACE_ROTATION` | 精确简并本征子空间（相对谱隙 $\le 10^{-12}$，重数 $\ge 2$，且校验残差 $HV \approx V\Lambda$） | $\alpha = 0.67,\ \phi = 0.91$（分组步进 $+0.11g$） | $\alpha = 0.77,\ \phi = -1.11$ | 简并子空间投影 $V_g V_g^\dagger$、本征值 |
| `EQ_CIRCUIT_GLOBAL_PHASE` | 独立电路（文档允许全局相位） | $\theta = 0.73$ | $\theta = 0.91$ | 归一化 Hilbert–Schmidt 重叠、密度矩阵演化 |
| `EQ_KRAUS_UNITARY_MIX` | Kraus 信道（含双侧广义 Kraus 安全校验，变换前后 SuperOp 一致） | $\alpha = 0.67,\ \phi = 0.91$ | $\alpha = 0.77,\ \phi = -1.11$ | 列优先约定 `Choi` 矩阵、信道期望作用 |
| **`EQ_CIRCUIT_TRANSPILE_REWRITE`** *(严格未见)* | 独立 Qiskit 电路 | **未包含（完全不可见）** | `transpile(..., basis_gates=["u","cx"] / ["rz","sx","x","cx"], opt_level=1, seed=42)` | 仅靠语义不变量断言的泛化能力 |
| `CONTRACT_UNCERTAIN` *(单独审计层，不计入确认 FP)* | 争议性纯态全局相位 + 近简并谱隙（$10^{-12} < \text{gap} \le 10^{-6}$） | — | 单独记录，绝不污染确认分母 | 透明单列 |

---

## 第 3 章：统一实验设置与评测基础设施

### 3.1 硬件、软件环境与 Docker 镜像锁

- **宿主 Python**：`3.13.7`（Windows，环境变量 `PYTHONUTF8=1`，清空代理、`NO_PROXY='*'`，SSE 流式客户端，温度 `temperature = 0.0`、`seed = 42`）。
- **四大量子框架隔离虚拟环境**（实验一与实验二完全一致）：
  - `qiskit`: Python `3.13.7` / `qiskit 2.5.2`
  - `qutip`: Python `3.13.7` / `qutip 5.3.1`
  - `pennylane`: Python `3.13.7` / `pennylane 0.45.1`
  - `cirq`: Python `3.13.7` / `cirq 1.7.0`
- **统一 LLM 底座**：`DeepSeek-V4.1-Flash-1017`（中南大学 HPC OpenAI 兼容接口；`B7_claude_code` 与 `B8_codex_cli` 在容器内通过本地 CC Switch 代理 `host.docker.internal:15722` 统一路由至同一 `DeepSeek` 模型，消除跨模型混杂）。
- **不可变 Docker 镜像 ID**（供 `B5` / `B6` / `B7` / `B8` 沙盒执行）：

| 镜像标签 | 不可变 `sha256` Image ID |
| :--- | :--- |
| `sweagent-qrb/classical:latest` | `sha256:f4223670ad12ab4d48d78435b7e98ff7bd022217b9c98c80c16d6ae1b2bd4d37` |
| `sweagent-qrb/qiskit:latest` | `sha256:0d52365ea24e463640e9bf0a6de48628785f1795934bc968b4a861a9b865364d` |
| `sweagent-qrb/qutip:latest` | `sha256:59c0c1e1dcf0da4d3136122b77060abaad138918c00c581928d73da360f44cc9` |
| `sweagent-qrb/pennylane:latest` | `sha256:a5432dc2f6828127ba977475aedf2b6774f8b6d7d68642d15553e1e3d8aa22cb` |
| `sweagent-qrb/cirq:latest` | `sha256:0e3eddfcfd7485ec08fc6c5e2944f941e7755fc82ec3e2edfe887d3adc7b37d3` |

### 3.2 `Unseen-20` 全部 21 个实验臂定义与预算配置

| 类别 | 实验臂 | 核心机制与对照目的 | 默认预算 / 调用上限 |
| :--- | :--- | :--- | :--- |
| 顶会 SOTA | `B2_coverup` | CoverUp (FSE'25) 忠实复现：`gpt-v2` + 分支弧 + `get_info` + 3× flaky 校验 | `max_calls=100`, `line_limit=50`, `max_attempts=3`, `max_passes=2` |
| 顶会 SOTA | `B3_testweaver` | TestWeaver (ICSE'26) 三阶段忠实复现：种子 → 切片 → trace 引导 | `max_calls=100`, `p1_line_limit=100`, `p2/p3_max_targets=15`, `retries=2` |
| 顶会 SOTA | `B9_advertest` | AdverTest (ISSTA'26) 零泄露双 Agent：现场生成 20 个变异体对抗 | `max_calls=100`, `init_num_mutants=20`, `max_actions=5`, `seed=42` |
| 顶会 SOTA | `B10_ach` | Meta ACH (FSE'25) 零泄露复现：生成变异体 → LLM 等价裁判 → 硬化 | `max_calls=100`, `max_targets=12`, `max_rounds=1`, `flaky_reruns=3` |
| Docker Agent (30 轮) | `B5_swe_agent` | SWE-agent 容器内自主探索与编辑（原生 30 轮配置） | 原生 `--agent.model.per_instance_call_limit 30` + `1800s` |
| Docker Agent (200 轮对齐) | `B5_swe_agent_200t` | SWE-agent 放宽至 200 轮 + `thinking=on` + 5-Key AIMD 代理（消除 30 轮截断） | `call_limit=200` + `1800s`（实测 `0/20` 触及 `200`） |
| Docker Agent (30 轮) | `B7_claude_code` | Claude Code CLI（路由 DeepSeek）容器内自主探索（原生 30 轮配置） | 原生 `--max-turns 30` + `1800s` |
| Docker Agent (200 轮对齐) | `B7_claude_code_200t` | Claude Code CLI 放宽至 200 轮 + 断网桥接直连 5-Key `/v1/messages`（免 CC Switch） | `--max-turns 200` + `1800s`（实测 `0/20` 触及 `200`） |
| Docker Agent | `B6_deepseek_harness` | DeepSeek 官方 Harness (`@deepseek-ai/dsh`) 容器内自主探索 | **无原生轮次上限**，`timeout_sec=1800` |
| Docker Agent | `B8_codex_cli` | Codex CLI（路由 DeepSeek）容器内自主探索 | **无原生轮次上限**，`timeout_sec=1800` |
| 预算对齐 Agent | `B6_BudgetMatched` | `B6_deepseek_harness` 外挂流式事件硬限，与 `QSemCov_Full` 对齐预算 | 硬限 `≤12` 步 / `≤250k` Token（实测均 `9.6` 步 / `271.7k`） |
| 因果阶梯 | `BASE` | 共享基础覆盖扩充测试套件（所有内部臂同一起跑线） | `base_budget=8`（实际均 `7.0`） |
| 因果阶梯 | `BASE_Extra4` | `BASE` + 4 次普通覆盖扩充提示（纯算力/调用数对照） | `8 + 4` |
| 因果阶梯 | `G2_clean_fresh` | `BASE` + 4 次固定量子测试提示模板（无门控、无动态反馈） | `8 + 4` |
| 因果阶梯 | `FixedContract_EqGate` | `BASE` + 4 次固定量子契约模板 + `EqGate` 门控（无动态 `Q-SemCov` 反馈） | `8 + 4` |
| 单变量消融 | `QSemCov_NoObs_SameBudget` | 与 `QSemCov_Full` 共享**完全相同**的 `run_p3_qsemcov` 脚手架、Attempt-2 续跑、第 2 轮未覆盖分支提示、通用非退化规则与 `EqGate`；**唯一差异：关闭 `Q-SemCov` 动态逐行/逐键观测** | `8 + 4` |
| 门控消融 | `QSemCov_no_EqGate` | `QSemCov_Full` 去掉执行侧 `EqGate`（验证门控降误报与微损伤权衡） | `8 + 4` |
| **本文方法（独立版）** | **`QSemCov_Full`** | `BASE` + 4 次 `Q-SemCov` 动态白盒语义覆盖反馈 + 执行侧 `EqGate` | `8 + 4` |
| **本文方法（插件版 · dsh）** | **`B6_plus_QSemCov`** | 以 `B6_deepseek_harness` 产出套件为起点，外挂 4 次 `Q-SemCov + EqGate` 插件定向补洞 | `B6` + `4` 次插件调用（`+56.2k` = `+2.9%` Token） |
| **本文方法（插件版 · Claude Code）** | **`B7_200t_plus_QSemCov`** | 以 `B7_claude_code_200t` 产出套件为起点，外挂同一 4 次 `Q-SemCov + EqGate` 插件 | `B7_200t` + `4` 次插件调用（`+47.9k` = `+2.8%` Token） |
| **本文方法（插件版 · Codex）** | **`B8_plus_QSemCov`** | 以 `B8_codex_cli` 产出套件为起点，外挂同一 4 次 `Q-SemCov + EqGate` 插件 | `B8` + `4` 次插件调用（`+47.1k` = `+1.4%` Token） |

### 3.3 自主 Agent（`B5` / `B6` / `B7` / `B8` 及 `200t` 对齐版）CLI 轮次限制对照

核查 [run_exp1_v3_baselines.py](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/run_exp1_v3_baselines.py) 与本地 `run_exp2_win_agents_200t.py` 源码，四大 Docker Coding Agent 原配与 `200` 轮放宽对齐版的实际调用与截断行为如下：

| Agent | 轮次开关 | 脚本传参 | `Unseen-20` 实测调用轮次 (`min / avg / max`) | 触及轮次上限模块数 | `Unseen-20` 实测 Token (`min / avg / max`，仅非零) | 空卷 (`EMPTY_OUTPUT`) | 泄露 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B5_swe_agent`** *(原 30 轮)* | 有 | `--agent.model.per_instance_call_limit 30` (`L820`) | `26 / 30.6 / 31` | **`18 / 20`** *(≥30)* | `260k / 466.4k / 745k` | **`3`** *(均停 31 轮)* | `1`* |
| **`B5_swe_agent_200t`** *(放宽)* | 有 | `call_limit=200`, `thinking=on`, `temp=0.6`, `1800s` | `25 / 86.9 / 122` | **`0 / 20`** *(≥200)* | `201k / 3,027.5k / 6,221k` | **`7`** *(6 超时 + 1 `pexpect`)* | `0` |
| **`B6_deepseek_harness`** | **无** | 仅 `timeout_sec=1800`（`L947`） | `20 / 45.7 / 95` | `—` | `778k / 1,935.0k / 4,144k` | `0` | `0` |
| **`B6_BudgetMatched`** | *流式硬限* | 解析 `dsh --json` `step_end` 事件流硬限 `≤12` 步 / `≤250k` | `8 / 9.6 / 12` | `3/20` 步 + `17/20` Tok | `185k / 271.7k / 296k` | `0` | `0` |
| **`B7_claude_code`** *(原 30 轮)* | 有 | `--max-turns 30` (`L1090`) | `20 / 29.6 / 31` | **`15 / 20`** *(≥30)* | `196k / 489.0k / 991k` | **`4`** *(均停 31 轮)* | `0` |
| **`B7_claude_code_200t`** *(放宽)* | 有 | `--max-turns 200`, 直连 5-Key `/v1/messages`, `1800s` | `18 / 53.8 / 129` | **`0 / 20`** *(≥200)* | `272k / 1,720.0k / 5,676k` | **`3`** *(均为 `1800s` 超时)* | `0` |
| **`B8_codex_cli`** | **无** | 仅 `timeout_sec=1800`（`L1201` / `L1206`） | `N/A`** *(CLI 仅报 1 次外层 turn)* | `N/A` | `1,573k / 3,329.3k / 9,579k` | `1` *(1801.2s 超时)* | `0` |

> *备注*：  
> \* `B5_swe_agent`（30 轮）在 `pennylane.ops.op_math.decompositions.controlled_decompositions` 上触发 1/20 上游测试窥视（`site-packages/tests/ops/op_math/test_controlled_decompositions.py`），即便如此该模块 `QTM` 仍仅 `5/9`（对比 `QSemCov_Full` `9/9`）；`B5_swe_agent_200t` 与 `B7_claude_code_200t` 均保持 **`0/20` 零泄露**。  
> \*\* `codex exec --json` 每次 CLI 调用只输出 1 条外层 `turn.completed` 事件，而非内部 LLM 调用次数（19 条完成 + 1 条超时 `controlled_decompositions` 在 `1801.2s` 记 0 Token）；例如 `xeb_fitting` 单条 `input_tokens = 4,848,577`（含 `cached_input_tokens = 4,752,256`、`output_tokens = 29,116`）。

### 3.4 冻结评分器（`exp2_grading.py`）与统计检验协议

- **严格防虚高评分**：[exp2_grading.py](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_grading.py) 在评分前先对**原样未变异代码**执行**语义保持 AST 往返对照（no-change AST round-trip control）**，防止依赖行号/源码文本的非行为测试把 AST 变异器重排误记为变异击杀；每次变异击杀必须保存子进程退出码（`rc == 1`）、失败阶段与具体测试 `nodeid`，任何崩溃、超时或证据缺失均触发重试，持续失败记为 `incomplete` 而**绝不记为击杀**。
- **双口径指标**：`Suite 3/3`（完整套件连续 3 次隔离通过）；`PO-*`（Passing-Only，仅保留原样通过的测试函数）；`PO-Cond` / `Cond-QTM`（`v2` 表达式行覆盖后被击杀的比例）；明确区分**微观（Micro，跨全部变异体池汇总）**与**宏观（Macro，先按模块算再等权平均）**。
- **统计检验**：模块级配对差值使用**双侧精确 Wilcoxon 符号秩检验**与 **`10,000` 次配对 Bootstrap 95% 置信区间**；多重比较同步报告原始 `p`、Holm–Bonferroni（`Holm-4` / `Holm-5` / `Holm-10` / `Holm-11` / `Holm-20`）及 BH-FDR；变异级补充**精确双侧 McNemar 检验**（同时注明同一模块内变异共享代码与测试套件，不能视作完全独立观测，仅作辅助证据）。

---
## 第 4 章：实验二 — `Unseen-20` 全量 21 臂主实验结果（420 组）

### 4.1 零重叠 `Unseen-20` 基准构建与 400 冻结变异体

基准名称：`exp2_unseen20_cross4fw_v2_qsemcov`（随机种子 `seed = 2026`，规模范围 `80 ≤ L ≤ 720`、`15 ≤ B ≤ 160`）。
- **严格零重叠排除清单（合计 `127` 个唯一历史模块，经交叉重叠去重）**：`exp1_motivation_v3`（`12`）+ `real_bugs_all`（`75`）+ `pilot_dev6`（`6`）+ `cleanroom_holdout_v1`（`30`）+ `dev20_exp2_quantum_eval`（`20`）→ **`zero_overlap_verified = true`**。
- **质量预检**：`docker_import_verified = true`、`ast_overlay_control_verified = true`、`qsemcov_instrumentation_import_verified = true`、`while_aor_candidates_screened = 0`；平均可执行行 `207.45`、平均分支头 `37.25`（范围 `19–85`）。
- **冻结变异池（`400` 个，每模块 `20` 个，由修复 Bug #2 后的 [quantum_mutator.py](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/quantum_mutator.py) 生成）**：
  - 经典算子 **`286` 个**：`CLS_AOR = 151`、`CLS_LCR = 33`、`CLS_ROR = 78`、`CLS_SIGN = 24`；
  - 量子专用算子 **`114` 个**：`QTM_CONJ_DAG_DROP = 37`、`QTM_GATE_SWAP = 25`、`QTM_PHASE_SIGN_FLIP = 48`、`QTM_QUBIT_ARG_SWAP = 4`；
  - 等价风险标签：`LOW = 351`、`GLOBAL_PHASE_RISK = 48`、`HERMITIAN_CONTRACT_REVIEW = 1`（洁净无标红 `QTM_*` 共 `113/114`）。

#### 表 4.1：`Unseen-20` 全部 20 个留出模块清单

| # | 框架 | 模块导入路径 | 行 `L` | 分支 `B` | 总变异 | `QTM_*` |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: |
| 1 | Qiskit | `qiskit.quantum_info.states.stabilizerstate` | 261 | 50 | 20 | 2 |
| 2 | Qiskit | `qiskit.circuit.library.arithmetic.quadratic_form` | 131 | 44 | 20 | 5 |
| 3 | Qiskit | `qiskit.quantum_info.operators.channel.kraus` | 185 | 39 | 20 | 5 |
| 4 | Qiskit | `qiskit.synthesis.unitary.qsd` | 203 | 36 | 20 | 10 |
| 5 | Qiskit | `qiskit.circuit.library.pauli_evolution` | 151 | 41 | 20 | 2 |
| 6 | QuTiP | `qutip.wigner` | 399 | 85 | 20 | 10 |
| 7 | QuTiP | `qutip.distributions` | 147 | 33 | 20 | 5 |
| 8 | QuTiP | `qutip.measurement` | 109 | 29 | 20 | 3 |
| 9 | QuTiP | `qutip.solver.correlation` | 112 | 21 | 20 | 7 |
| 10 | QuTiP | `qutip.solver.sode.rouchon` | 107 | 19 | 20 | 4 |
| 11 | PennyLane | `pennylane.pauli.conversion` | 196 | 49 | 20 | 5 |
| 12 | PennyLane | `pennylane.ops.qubit.parametric_ops_single_qubit` | 569 | 42 | 20 | 10 |
| 13 | PennyLane | `pennylane.ops.op_math.decompositions.controlled_decompositions` | 358 | 36 | 20 | 9 |
| 14 | PennyLane | `pennylane.qchem.tapering` | 190 | 39 | 20 | 4 |
| 15 | PennyLane | `pennylane.ops.channel` | 229 | 29 | 20 | 5 |
| 16 | Cirq | `cirq.qis.measures` | 116 | 39 | 20 | 3 |
| 17 | Cirq | `cirq.ops.phased_x_z_gate` | 179 | 29 | 20 | 10 |
| 18 | Cirq | `cirq.transformers.analytical_decompositions.quantum_shannon_decomposition` | 116 | 25 | 20 | 10 |
| 19 | Cirq | `cirq.experiments.xeb_fitting` | 246 | 32 | 20 | 2 |
| 20 | Cirq | `cirq.transformers.routing.route_circuit_cqc` | 145 | 28 | 20 | 3 |

---

### 4.2 统一 21 臂主结果总表（`n = 20`，`420` 组运行，统一 `DeepSeek` 底座）

> **效率列说明**：最右列 `QTM / 100k Total Tok` 严格按第 0.3 节统一公式 $\text{total\_QTM\_killed} / (\text{sum\_tokens\_20mods} / 100{,}000)$ 计算（与 `UNSEEN20_15ARM_MASTER_SUMMARY.md` 相差精确因子 `20`）。

| 类别 | 实验臂 | `Suite 3/3` (空/泄) | `LC / BC` | **`PO-Mut` (`400`)** | **`PO-QMut` (`114`)** *(微 / 宏)* | `Cond-QTM` | `CLS−QTM` | `Q-SemCov%` (`n`)* | `All-EqFP` *(`P3-EqFP`)* | 均调用 | 均 Tok *(20 模块合计)* | **`QTM / 100k Total Tok`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 顶会 SOTA | `B2_coverup` | 20/20 (0/0) | 92.2% / 86.8% | **57.5%** (230) | **46.5%** / 45.5% (53) | 53/101 (52.5%) | +15.4pp | 59.41% (19) | 28/354 (7.91%) | 77.3 | 317.8k *(6.36M)* | 0.83 |
| 顶会 SOTA | `B3_testweaver` | 20/20 (0/0) | 93.7% / 86.6% | **60.2%** (241) | **55.3%** / 52.5% (63) | 63/100 (63.0%) | +7.0pp | 57.39% (18) | 24/133 (18.05%) | 50.5 | 224.4k *(4.49M)* | 1.40 |
| 顶会 SOTA | `B9_advertest` | 20/20 (0/0) | 90.7% / 82.0% | **67.2%** (269) | **49.1%** / 51.2% (56) | 56/103 (54.4%) | +25.4pp | 60.44% (17) | 46/240 (19.17%) | 80.0 | 400.3k *(8.01M)* | 0.70 |
| 顶会 SOTA | `B10_ach` | 20/20 (0/0) | 87.6% / 78.0% | **62.2%** (249) | **53.5%** / 47.9% (61) | 61/100 (61.0%) | +12.2pp | 50.10% (20)* | 54/175 (30.86%) | 26.2 | 110.5k *(2.21M)* | 2.76 |
| Agent (30 轮) | `B5_swe_agent` | 10/20 (3/1) | 78.7% / 72.9% | **57.0%** (228) | **45.6%** / 45.7% (52) | 52/91 (57.1%) | +15.9pp | 39.09% (12) | 11/131 (8.40%) `[17/20]` | 30.6 | 466.4k *(9.33M)* | 0.56 |
| Agent (200 轮/1800s) | `B5_swe_agent_200t` | 11/20 (7/0) | 63.9% / 61.1% | **57.0%** (228) | **47.4%** / 54.4% (54) | 54/63 (85.7%) | +13.5pp | 73.32% (11) | 33/124 (26.61%) | 86.9 | 3,027.5k *(60.55M)* | 0.09 |
| Agent (30 轮) | `B7_claude_code` | 11/20 (4/0) | 73.9% / 68.0% | **59.8%** (239) | **44.7%** / 43.7% (51) | 51/79 (64.6%) | +21.0pp | 45.54% (15) | 24/136 (17.65%) `[16/20]` | 29.6 | 489.0k *(9.78M)* | 0.52 |
| Agent (200 轮/1800s) | `B7_claude_code_200t`**** | 17/20 (3/0) | 83.3% / 79.5% | **74.0%** (296) | **69.3%** / 69.2% (79) | 79/92 (85.9%) | +6.6pp | 69.98% (16) | 98/255 (38.43%) | 53.8 | 1,720.0k *(34.40M)* | 0.23 |
| Agent (无轮次上限/1800s) | `B8_codex_cli` | 19/20 (1/0) | 89.9% / 84.3% | **76.0%** (304) | **64.9%** / 67.1% (74) | 74/97 (76.3%) | +15.5pp | 62.95% (19) | 43/287 (14.98%) `[18/20]`** | N/A | 3,329.3k *(66.59M)* | 0.11 |
| Agent (预算对齐 `≤12` 步) | `B6_BudgetMatched` | 10/20 (0/0) | 92.6% / 86.0% | **74.5%** (298) | **63.2%** / 62.3% (72) | 72/103 (69.9%) | +15.9pp | — | 32/170 (18.82%) | 9.6 | 271.7k *(5.43M)* | 1.33 |
| Agent (无轮次上限/1800s) | `B6_deepseek_harness` | 19/20 (0/0) | 98.1% / 94.2% | **88.2%** (353) | **86.8%** / 84.7% (99) | 99/113 (87.6%) | +2.0pp | 69.13% (18)*** | 61/245 (24.90%) | 45.7 | 1,935.0k *(38.70M)* | 0.26 |
| 因果阶梯 | `BASE` | 20/20 (0/0) | 86.0% / 76.8% | **62.0%** (248) | **55.3%** / 53.2% (63) | 63/98 (64.3%) | +9.4pp | 52.63% (19) | 146/252 (57.94%) | 7.0 | 56.8k *(1.14M)* | 5.54 |
| 因果阶梯 | `BASE_Extra4` | 20/20 (0/0) | 86.8% / 77.5% | **63.2%** (253) | **56.1%** / 54.2% (64) | 64/102 (62.7%) | +9.9pp | 54.86% (19) | 161/292 (55.14%) *(`15/40 = 37.5%`)* | 10.7 | 80.9k *(1.62M)* | 3.96 |
| 因果阶梯 | `G2_clean_fresh` | 20/20 (0/0) | 86.1% / 77.0% | **66.2%** (265) | **65.8%** / 65.0% (75) | 75/98 (76.5%) | +0.6pp | 60.08% (19) | 166/291 (57.04%) *(`20/39 = 51.3%`)* | 10.8 | 87.5k *(1.75M)* | 4.28 |
| 因果阶梯 | `FixedContract_EqGate` | 20/20 (0/0) | 88.1% / 79.0% | **69.2%** (277) | **70.2%** / 68.2% (80) | 80/102 (78.4%) | −1.3pp | 63.50% (19) | 146/283 (51.59%) *(`0/31 = 0.0%`)* | 10.8 | 90.5k *(1.81M)* | 4.42 |
| 单变量消融 | `QSemCov_NoObs_SameBudget` | 20/20 (0/0) | 88.1% / 80.2% | **71.5%** (286) | **70.2%** / 70.0% (80) | 80/100 (80.0%) | +1.9pp | 60.87% (19) | 146/313 (46.65%) *(`0/61 = 0.0%`)* | 10.9 | 112.0k *(2.24M)* | 3.57 |
| 门控消融 | `QSemCov_no_EqGate` | 20/20 (0/0) | 89.4% / 81.9% | **73.8%** (295) | **78.9%** / 79.2% (90) | 90/104 (86.5%) | −7.3pp | 71.04% (19) | 177/525 (33.71%) *(`31/273 = 11.36%`)* | 10.9 | 112.5k *(2.25M)* | 4.00 |
| **本文方法（独立版）** | **`QSemCov_Full`** | **20/20** (0/0) | 91.9% / 84.4% | **73.5%** (294) | **79.8%** / 78.3% (91) | 91/111 (82.0%) | **−8.8pp** | 74.23% (19) | 147/475 (30.95%) *(**`1/223 = 0.45%`**)* | 10.9 | 113.6k *(2.27M)* | **4.00** |
| **本文方法（插件 · dsh）** | **`B6_plus_QSemCov`** | **20/20** (0/0) | **98.3% / 94.5%** | **90.5%** (**362**) | **92.1% / 92.0%** (**105**) | **105/113 (92.9%)** | **−2.2pp** | **77.51%** (19) | 73/454 (16.08%) *(`12/209 = 5.74%`; 已建模 `0/127`)* | 49.7 | 1,991.2k *(39.82M)* | 0.26 |
| **本文方法（插件 · Claude 200t）** | **`B7_200t_plus_QSemCov`** | 19/20 (1†/0) | 91.1% / 86.8% | **82.0%** (328) | **86.8% / 87.5%** (99) | **99/106 (93.4%)** | **−6.8pp** | 75.53% (18) | 98/355 (27.61%) *(**`0/100 = 0.00%`**)* | 57.7 | 1,767.9k *(35.36M)* | 0.28 |
| **本文方法（插件 · Codex）** | **`B8_plus_QSemCov`** | **20/20** (0/0) | 94.6% / 88.6% | **83.8%** (335) | **84.2% / 85.6%** (96) | 96/106 (90.6%) | **−0.6pp** | **77.50%** (18) | **43/508 (8.46%)** `[19/20]` *(**`0/224 = 0.00%`**)* | N/A (+4.0) | 3,376.4k *(67.53M)* | 0.14 |

> *细致注释*：  
> \* **`Q-SemCov%` 分母 `n` 说明**：`cirq.transformers.routing.route_circuit_cqc` 的 4 个候选 AIC 站点在被执行后均被证实为 `NOT_ALGEBRAIC`（`atomic_total = 0`），因此所有正常执行过它的臂有效模块数 `n = 19`。唯独 **`B10_ach`** 因未执行到那 4 行，它们未被运行时剪枝（`0/4 = 0.0%`），故 `B10_ach` 全量 `n = 20` 均值为 `50.10%`（若按同一 `n = 19` 剔除 `route_circuit_cqc`，则为 `52.74%`）。其余 SOTA/Agent 的 `n < 19` 源自个别模块存在原始失败测试或空卷导致事后 `Q-SemCov` 记为 `incomplete measurement`；`B7_200t_plus_QSemCov`（`n = 18`）与 `B8_plus_QSemCov`（`n = 18`）分别除 `route_circuit_cqc`（`atomic_total=0`）外，另有 1 模块因 `qutip.solver.correlation`（`B7_200t+Q`）或 `xeb_fitting` 初始测量跳过而计入 `18` 个模块均值。  
> \*\* **`B8_codex_cli/cirq.experiments.xeb_fitting`**（[B8_XEB_CLEAN_GRADE.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/agent_eval/B8_XEB_CLEAN_GRADE.json)）与 **`B8_plus_QSemCov/cirq.experiments.xeb_fitting`**（`agent_plugins_eval/B8_PLUGIN_XEB_CLEAN_GRADE.json`）：均完整通过覆盖率与全部 20 个变异体评分，仅全套件 `EqFP` 继承了 `B8` 在 `EQ_CIRCUIT_GLOBAL_PHASE` 下的 `unscorable_transformed_tests`，其中 `B8_plus_QSemCov` 对新增 P3 测试单独完成了完整 `EqFP` 评测（`0/3`）。  
> \*\*\* **`B6_deepseek_harness` `Q-SemCov%` 说明**：原始未清洗套件在 `n = 18` 个非失败模块上均值为 `69.13%`；作为 `B6_plus_QSemCov` 插件输入清洗为纯通过起跑线（`n = 19`）后初始 `Q-SemCov%` 为 `70.76%`，经 4 次插件调用提升至 **`77.51%`**（详见第 4.6 节）。  
> \*\*\*\* **`B7_claude_code_200t/route_circuit_cqc`**（`agent_200t_eval/B7_ROUTE_CQC_AUDIT.json`）与 **`B7_200t_plus_QSemCov/route_circuit_cqc`**（`agent_plugins_eval/B7_PLUGIN_ROUTE_CQC_AUDIT.json`）：套件均 `VALID_PASS`（`LC=99.3%`、`QTM=3/3`、`17/19` 非死循环变异击杀，插件新增 `P3-EqFP = 0/10`），唯独经典变异 `M017_CLS_LCR_L425`（将 `RouteCQC` 的 SWAP 环路破除条件 `or` 改为 `and`）必然导致死循环（120s 超时）；表内采取保守 `20/20` 审计口径（`M017=0`，对全部 `114` 个量子变异 `0` 影响；`B7_200t` 严格 `19/20` 子集为 `PO-Mut 73.4% [279/380]`、`PO-QMut 68.5% [76/111]`）。  
> † **`B7_200t_plus_QSemCov/qutip.solver.correlation` 严格 3× 稳定性扣分透明披露**：插件在第 1 轮新增的 `test_qsc_r1_map_serial_vs_parallel_s1_24` 调用了 QuTiP 的 `map='parallel'` 多进程求解器，在单次生成收获时通过但在严格 3× 隔离复验中因 Windows 多进程抖动仅通过 `1/3`（`STATISTICAL_FLAKY`，`154/155` 测试通过），导致整个模块按严格门控计为 `0/20` Mut / `0/7` QTM（基座原为 `20/20` / `7/7`）。本表严格保留该真实扣分（详见第 4.6(4) 节与第 6 章）。  
> *舍入微差说明*：`EXP2_EVAL_REPORT.md` 将 `90/114 = 78.947%` 写作 `79.0%`（由两位小数 `78.95%` 二次舍入），`BASE`/`BASE_Extra4` 宏平均写作 `53.1%`/`54.1%`；本表直接由精确计数与汇总保留一位小数，相差不超过 `0.1pp`。

---

### 4.3 SOTA 严格 AST 对照透明披露（`76/80` vs `80/80`）

在 `4 × 20 = 80` 条 SOTA 运行中，`B2_coverup (20/20)` 与 `B10_ach (20/20)` 100% 通过 `exp2_grading.py` 的无变更 AST 往返对照；有 **`4/80`** 条因套件中混入 **1–3 条非行为测试**（检查源码文本/硬编码行号/注解对象身份）而在 AST 往返对照中失败。**为了对 SOTA 最公平**，表 4.2 采用 [SOTA_FULL20_FAIR_AUDIT.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/sota_eval/SOTA_FULL20_FAIR_AUDIT.json) 的只读全 20 口径（仅剔除这 1–3 条非行为测试，保留 95–99% 有效行为测试，原目录 0 字节改动），下表并列原始严格子集：

- `B3_testweaver / qutip.distributions`：剔除 1 条（`test_visualize_2d_surface_reaches_cmap_check_s8_1`，硬编码 `frame.f_lineno == 171`）；
- `B9_advertest / qutip.wigner`：剔除 1 条（`test_wigner_iterative_uses_bare_sqrt_not_np_sqrt_s27_1`，`inspect.getsource` 断言 `sqrt(n)` 字面写法）；
- `B9_advertest / cirq.experiments.xeb_fitting`：剔除 3 条（`test_join_outer_not_inner_s15_1`、`test_should_parameterize_uses_or_not_and_s26_1`、`test_should_parameterize_or_vs_and_mutant_s27_1`，`inspect.getsource` 源码文本检查）；
- `B9_advertest / qutip.distributions`：剔除 2 条（`test_figure_annotation_resolves_to_matplotlib_figure_s4_1`、`test_axes_import_identity_and_annotation_s5_1`，模块注解对象身份检查）。

| SOTA 方法 | 严格通过 `n` | 严格子集 `PO-Mut` | 严格子集 `PO-QMut` | 公平全-20 `PO-Mut` | 公平全-20 `PO-QMut` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | 20/20 | 230/400 (57.5%) | 53/114 (46.5%) | 230/400 (57.5%) | 53/114 (46.5%) |
| `B3_testweaver` | 19/20 | 232/380 (61.1%) | 61/109 (56.0%) | 241/400 (60.2%) | 63/114 (55.3%) |
| `B9_advertest` | 17/20 | 229/340 (67.4%) | 51/97 (52.6%) | 269/400 (67.2%) | 56/114 (49.1%) |
| `B10_ach` | 20/20 | 249/400 (62.2%) | 61/114 (53.5%) | 249/400 (62.2%) | 61/114 (53.5%) |

---

### 4.4 配对统计显著性检验（`QSemCov_Full` vs 全部 20 个对手，`n = 20`）

下表基于封存配对检验重算 **10 项外部标准基线族（`Holm-10 Ext`，4 SOTA + 6 Agent 含 `200t`）**、**11 项含 `B6_BudgetMatched` 外部族（`Holm-11`）** 与 **全 20 项总族（`Holm-20 All`）**（`B6` 三臂、`B5_200t`/`B7_200t` 与两项新增跨 Agent 插件均采用精确双侧 Wilcoxon 检验）：

| 对照臂 | `ΔPO-QMut` `[95% Boot CI]` | Wilcoxon `p` (`Holm-10` / `Holm-11` / `Holm-20`) | 模块 W/T/L | McNemar 总变异 (`400`) | **McNemar `QTM_*` (`114`)** | Token 比 (`对手 / Full`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | **+32.8pp** `[+18.7, +47.3]` | `0.000488` (**`0.00439`** / **`0.00488`** / **`0.00927`**)* | 12W/7T/1L | `81:17` (`p=3.62e-11`) | **`43:5`** (`p=1.37e-08`) | `2.80×` |
| `B3_testweaver` | **+25.9pp** `[+13.7, +37.9]` | `0.001221` (**`0.00977`** / **`0.01099`** / **`0.02198`**)* | 12W/7T/1L | `70:17` (`p=8.35e-09`) | **`31:3`** (`p=7.66e-07`) | `1.98×` |
| `B9_advertest` | **+27.2pp** `[+13.2, +41.8]` | `0.001953` (**`0.01196`** / **`0.01367`** / **`0.03125`**)* | 10W/9T/1L | `56:31` (`p=0.00967`) | **`37:2`** (`p=2.84e-09`) | `3.52×` |
| `B10_ach` | **+30.4pp** `[+17.0, +46.0]` | `0.000244` (**`0.00244`** / **`0.00268`** / **`0.00488`**)* | 13W/7T/0L | `62:17` (`p=3.59e-07`) | **`30:0`** (`p=1.86e-09`) | `0.97×` |
| `B5_swe_agent` *(30 轮)* | **+32.6pp** `[+15.8, +50.1]` | `0.002686` (**`0.01343`** / **`0.01612`** / **`0.03492`**) | 12W/7T/1L | `89:23` (`p=2.38e-10`) | **`41:2`** (`p=2.15e-10`) | `4.11×` |
| `B5_swe_agent_200t` *(200 轮)* | **+23.9pp** `[+4.3, +44.9]` | **`0.032227`** (`0.1289` / `0.1611` / `0.3438`) | 8W/9T/3L | `89:23` (`p=2.38e-10`) | **`42:5`** (`p=2.46e-08`) | **`26.65×`** |
| `B7_claude_code` *(30 轮)* | **+34.7pp** `[+16.8, +52.8]` | `0.001709` (**`0.01196`** / **`0.01367`** / **`0.02905`**) | 12W/7T/1L | `80:25` (`p=6.88e-08`) | **`42:2`** (`p=1.13e-10`) | `4.30×` |
| `B7_claude_code_200t` *(200 轮)* | **+9.1pp** `[-11.9, +31.1]` | `0.524475` (`0.8262` / `0.8262` / `1.0000`) | 8W/5T/7L | `53:55` (`p=0.923`) | **`27:15`** (`p=0.0884`) | **`15.14×`** |
| `B8_codex_cli` | **+11.2pp** `[-4.6, +27.5]` | `0.23047` (`0.6914` / `0.6914` / `1.0000`) | 8W/9T/3L | `41:51` (`p=0.348`) | **`28:11`** (`p=0.00948`) | **`29.31×`** |
| `B6_BudgetMatched` | **+16.0pp** `[-0.3, +32.6]` | `0.10400` (`—` / `0.4160` / `0.7280`) | 9W/6T/5L | `42:46` (`p=0.749`) | **`28:9`** (`p=0.00256`) | **`2.39×`** |
| `B6_deepseek_harness` | −6.3pp `[-22.9, +10.8]` | `0.41309` (`0.8262` / `0.8262` / `1.0000`) | 4W/9T/7L | `11:70` (`p=1.18e-11`) | `8:16` (`p=0.152`) | **`17.03×`** |
| `B6_plus_QSemCov` *(插件 · dsh)* | −13.7pp `[-27.3, -2.6]` | `0.02734` (`—` / `—` / `0.3281`) | 2W/11T/7L | `2:70` (`p=1.11e-18`) | `2:16` (`p=0.00131`) | **`17.53×`** |
| `B7_200t_plus_QSemCov` *(插件 · Claude)* | −9.2pp `[-22.8, +4.4]` | `0.23242` (`—` / `—` / `1.0000`) | 3W/10T/7L | `20:54` (`p=9.61e-05`) | `7:15` (`p=0.134`) | **`15.56×`** |
| `B8_plus_QSemCov` *(插件 · Codex)* | −7.3pp `[-18.3, +3.0]` | `0.43750` (`—` / `—` / `1.0000`) | 1W/15T/4L | `13:54` (`p=4.47e-07`) | `8:13` (`p=0.383`) | **`29.72×`** |
| `BASE` | **+25.2pp** `[+12.5, +39.0]` | `0.001953` (`—` / `—` / **`0.03125`**)** | 10W/10T/0L | `46:0` (`p=2.84e-14`) | **`28:0`** (`p=7.45e-09`) | `0.50×` |
| `BASE_Extra4` | **+24.2pp** `[+12.0, +37.7]` | `0.001953` (`—` / `—` / **`0.03125`**)** | 10W/10T/0L | `43:2` (`p=5.89e-11`) | **`27:0`** (`p=1.49e-08`) | `0.71×` |
| `G2_clean_fresh` | **+13.3pp** `[+3.5, +24.2]` | `0.03125` (`—` / `—` / `0.3438`)** | 7W/12T/1L | `31:2` (`p=1.31e-07`) | **`17:1`** (`p=0.000145`) | `0.77×` |
| `FixedContract_EqGate` | **+10.2pp** `[+1.5, +19.7]` | `0.046875` (`—` / `—` / `0.4219`)** | 6W/13T/1L | `25:8` (`p=0.00455`) | **`14:3`** (`p=0.0127`) | `0.80×` |
| `QSemCov_NoObs_SameBudget` | **+8.3pp** `[-0.5, +18.0]` | `0.085938` (`—` / `—` / `0.6875`) | 7W/12T/1L | `24:16` (`p=0.268`) | **`14:3`** (`p=0.0127`) | `0.99×` |
| `QSemCov_no_EqGate` | −0.9pp `[-6.9, +4.5]` | `1.0000` (`—` / `—` / `1.0000`) | 3W/15T/2L | `15:16` (`p=1.000`) | `6:5` (`p=1.000`) | `0.99×` |

> *注*：  
> \* 4 个顶会 SOTA 单独作为 4 项族时，`Holm-4` 依次为 `B10 0.000976`、`B2 0.001464`、`B3 0.002442`、`B9 0.002442`，`4/4` 全部 `< 0.003`；在 10 项外部标准基线族中 **`6/10` 经 `Holm-10` 显著**（`≤ 0.01343`），全 20 项中 **`8/20` 经 `Holm-20` 显著**（`≤ 0.03492`），放宽至 `200` 轮的 `B5_swe_agent_200t` 原始 Wilcoxon 显著（`p = 0.0322`，McNemar `p = 2.46e-08`），`B7_claude_code_200t` 与 `B8_codex_cli` 在烧掉 `15×–29×` Token 后仍落后 `QSemCov_Full` `12–17` 个 `QTM`；唯一在绝对值上高于独立 `QSemCov_Full` 的原生外部基线是耗用 `17.0×` Token 的 `B6_deepseek_harness`（配对 `QTM` 差异不显著 `p = 0.413` / McNemar `p = 0.152`），而在同等预算下 `QSemCov_Full` 反超 `B6_BudgetMatched` `+16.7pp`（McNemar `p = 0.00256`）。同时，三大前沿 Agent 一旦挂接 `Q-SemCov + EqGate` 插件（`B6+Q / B7_200t+Q / B8+Q`），全部跃升至 `96–105/114`（反超独立轻量版 `91/114`）。  
> \*\* 6 臂因果阶梯内部 5 项对比（`EXP2_EVAL_REPORT.md` Table 2）的 `Holm-5` 为：`BASE 0.00977`、`BASE_Extra4 0.00977`、`G2 0.09375`、`FixedContract_EqGate 0.09375`、`no_EqGate 1.0`。即相对 `G2` 与 `FixedContract_EqGate`，模块级原始 Wilcoxon `< 0.05`，但经 `Holm-5` / `Holm-20` 校正后尚未达到 0.05 阈值，论文须同时给出原始 `p` 与校正后 `p`。

---

### 4.5 内部因果阶梯、单变量纯反馈消融与等价误报拆解

#### (1) 单变量纯白盒反馈消融（`QSemCov_Full` vs `QSemCov_NoObs_SameBudget`）
为回应“6 臂阶梯中 `Full` 除了动态 `Q-SemCov` 反馈外，还加入了浅断言提示、第 2 轮未覆盖分支提示、Attempt-2 续跑且 P3 Token 更多（`56.8k` vs `33.7k`）”的审稿质疑，构建了 [PURE_FEEDBACK_ABLATION_REPORT.md](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/ablation_pure_feedback/PURE_FEEDBACK_ABLATION_REPORT.md)：
- `QSemCov_NoObs_SameBudget` 与 `QSemCov_Full` 共享**完全相同的** `BASE`、`p3_budget=4`、Attempt-2 通过后续跑、第 2 轮未覆盖分支提示、通用语义非退化规则、`SHARED_QUANTUM_TOOLBOX`、`EQUIVALENCE_SAFE_ASSERTION_RULES` 与 `EqGate`；**P3 实际消耗几乎逐 Token 对齐**（`4.00` vs `4.00` 次调用，**`55.2k` vs `56.8k`** Token），**唯一变量是关闭/开启 `Q-SemCov` 实时逐行/逐键观测**。
- **结果**：仅靠脚手架 + 更多 Token，`NoObs` 将总变异从 `FixedContract_EqGate` 的 `277` 推至 `286`（`+9` 全是经典变异），但 **`QTM_*` 纹丝不动停在 `80/114 (70.2%)`**（`Q-SemCov%` `60.87%`）；一旦打开 `Q-SemCov` 动态反馈，`QTM_*` 立刻跃升至 **`91/114 (79.8%)`（`+11` 净增，McNemar `14:3`, `p = 0.01273`；模块级 `+8.33pp`, `[-0.5, +18.0]`, Wilcoxon `p = 0.08594`, `7W/12T/1L`）**，`Q-SemCov%` 跳升至 **`74.23%`**。额外诊断开销仅 `19.6s`（`30.5s` vs `10.9s`）。

#### (2) `Q-SemCov` 原子义务推进轨迹（`posthoc_6arm_qsemcov_audit.json`，`n = 19`）

| 实验臂 | 宏 `Q-SemCov%` | 微 `Q-SemCov%` | `AIC` (`sat/tot`) | `TDS` 键 (`hit/tot`) | `PCV` (`sat/tot`) | `QTM_*` 击杀 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 52.63% | 56.63% (`111/196`) | 56/93 | 6/36 | 49/67 | 63/114 |
| `BASE_Extra4` | 54.86% | 58.16% (`114/196`) | 57/93 | 7/36 | 50/67 | 64/114 |
| `G2_clean_fresh` | 60.08% | 60.71% (`119/196`) | 60/93 | 7/36 | 52/67 | 75/114 |
| `FixedContract_EqGate` | 63.50% | 62.24% (`122/196`) | 62/93 | 7/36 | 53/67 | 80/114 |
| `QSemCov_no_EqGate` | 71.04% | 68.04% (`132/194`)* | 72/91 | 7/36 | 53/67 | 90/114 |
| **`QSemCov_Full`** | **74.23%** | **69.59%** (`135/194`)* | **72/91** | **8/36** | **55/67** | **91/114** |

> *注*：`atomic_total` 从 `196` 降至 `194` 是因为 `QSemCov` 首次执行到了 `parametric_ops_single_qubit` 中 2 个静态候选站点，运行时将其确认为 `NOT_ALGEBRAIC` 并剪枝。`QSemCov_Full` 观测器错误数为 **`0`**，门控状态分布：`NOT_RUN: 16, NOT_TRIGGERED: 54, VERIFIED_CLEAN: 2, REJECTED_SOME: 8`（共拒绝 `33` 条脆弱测试送修）。

#### (3) 6 臂 `Equiv-FP%` 按变换类型拆解（含 `CONTRACT_UNCERTAIN`）

| 实验臂 | 规范外纯态 (`0.91`) | 简并本征子空间 | 电路全局相位 (`0.91`) | Kraus 酉混合 (`0.77, -1.11`) | **未见转译重写** | `CONTRACT_UNCERTAIN` *(单列非 FP)* | 新增 `P3-EqFP` *(已见 / 未见)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 0/0 | 0/0 | 138/160 (`m=3`) | 6/25 (`m=1`) | 2/67 (`m=1`) | 2/13 (`m=2`) | N/A |
| `BASE_Extra4` | 0/0 | 0/0 | 148/181 (`m=3`) | 10/33 (`m=1`) | 3/78 (`m=1`) | 4/21 (`m=2`) | 15/40 (`14/29` / `1/11`) |
| `G2_clean_fresh` | 0/0 | 0/0 | 153/183 (`m=3`) | 11/33 (`m=1`) | 2/75 (`m=1`) | 2/19 (`m=2`) | 20/39 (`20/31` / `0/8`) |
| `FixedContract_EqGate` | 0/0 | 0/0 | 138/174 (`m=3`) | 6/34 (`m=1`) | 2/75 (`m=1`) | 3/21 (`m=2`) | **0/31** (`0/23` / `0/8`) |
| `QSemCov_no_EqGate` | 0/0 | 0/0 | 150/295 (`m=3`) | 21/55 (`m=1`) | 6/175 (`m=1`) | 2/37 (`m=2`) | 31/273 (`27/165` / `4/108`) |
| **`QSemCov_Full`** | 0/0 | 0/0 | 138/276 (`m=3`) | 6/41 (`m=1`) | 3/158 (`m=1`) | 7/30 (`m=2`) | **1/223** (**`0/132`** / `1/91`) |

> **逐模块拆解 `QSemCov_Full` `P3-EqFP = 1/223`**：`xeb_fitting` 电路相位 `0/2`、`route_circuit_cqc` 电路相位 `0/18`、`kraus` Kraus 混合 `0/16`、`qsd` 电路相位 `0/96` + 未见转译 `1/91`（合计 `2+18+16+96+91 = 223`，`187/223` 触发集中在 `qsd`）。需诚实说明：全套件误报率从 `BASE` `146/252 (57.9%)` 降至 `Full` `147/475 (30.9%)` 是因为分母扩大（`BASE` 遗留的 `146` 条未修改），`EqGate` 的核心证据在于**新增测试误报从 `31/273 (11.36%)` 降至 `1/223 (0.45%)`**；且 `Unseen-20` 上 `QSemCov_Full` 总变异 `294` vs `no_EqGate` `295`，不宜宣称“绝对零损伤”。

#### (4) 四个代表性模块机制解剖（正例与适用边界）
1. **`qiskit.quantum_info.operators.channel.kraus`（机制最干净的正例）**：`BASE` `Q-SemCov = 41.67% (5/12 AIC)`、`QTM = 2/5`，`FixedContract_EqGate` 停在 `50.0% (6/12)`、`3/5`。`QSemCov_Full` 精准抓出 `Kraus.adjoint` `L220` `np.conj` **实矩阵坍缩（`COLLAPSED`）** 与广义右支 `kraus_r` `L202`/`L222` **`NOT_EXECUTED`**，将 `AIC` 推至 **`10/12 (83.33%)`**、`QTM` 冲至 **`5/5`**（独杀 `M003`、`M005`）；同时 `EqGate` 在该模块拦截 **`18` 条**（`7 + 1 + 10`）脆弱测试送修，最终新增测试 `Kraus` 等价误报 **`0/16`**。
2. **`pennylane.ops.qubit.parametric_ops_single_qubit`（高收益正例，`+5` `QTM`）**：`BASE` / `FixedContract_EqGate` 均停在 `56.25%`（`AIC 0/7`）、`QTM = 2/10`；`QSemCov_Full` 触发 `_ry_to_rz_cliff` `L431` `qp.adjoint` 从 `NOT_EXECUTED → SATISFIED`（`AIC 3/5`, `70.0%`），带动击杀 `M001/M002/M003/M009/M010`，`QTM` 达 **`7/10`**（远超全部 SOTA、30 轮 Agent 及 `B8` `2/10`，仅次于 `15×–50×` Token 的 `B6`/`B6+Q`/`B7_200t`/`B5_200t` `9/10`）。
3. **`qutip.wigner`（高收益正例，`+4` `QTM`）**：`BASE` 仅 `1/10`（8 个已覆盖却未杀）、`FixedContract_EqGate` `5/10`；`QSemCov_Full` 提升 `_wigner_fft` `L457` `psi.conj` 从 `COLLAPSED → SATISFIED`（`93.33%`），并结合相位强断言击杀 `_rotation_matrix` `L156/L157` 与 `L1017/L1018`，达 **`9/10`**（仅次于 `B7_200t+Q` `10/10`，与 `B6` / `B6+Q` / `B8+Q` 并列，而 `B7_200t` 与 `B5_200t` 均在该模块 `1800s` 超时得 `0/10`；*注：`Full` 仍漏 `M007 L457`，`no_EqGate` 反而杀了它*）。
4. **`qiskit.synthesis.unitary.qsd`（诚实反例 / 适用边界）**：`BASE` 阶段 `Q-SemCov` **已达 `100.0%`（`15/15 AIC` + `3/3 PCV`）**——此时白盒观测器已无未满足语义缺口可报告（饱和区），`QSemCov_Full` 仅得 `7/10`（漏 `L279/L281/L283` 三个 `S_cov` 变异），反落后于 `FixedContract_EqGate` 的 `10/10`。此外须注明：`Full` 相对 `FixedContract_EqGate` 的 `+11` 净增中，**`9` 个来自 `parametric_ops (+5)` 与 `wigner (+4)`**（其余 18 模块合计 `75/94` vs `73/94`），说明**`Q-SemCov` 在语义义务尚未饱和的模块上增益最大，而在 `BASE` 已 `100%` 饱和的模块上应交回断言深度策略**。

---

### 4.6 预算对齐（`B6_BudgetMatched`）、200 轮放宽（`B5_200t` / `B7_200t`）与跨 3 大前沿 Agent 插件泛化（`B6+Q` / `B7_200t+Q` / `B8+Q`）

对应封存报告与汇总：[B6_FAIR_AND_PLUGIN_REPORT.md](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/b6_fair_and_plugin/B6_FAIR_AND_PLUGIN_REPORT.md)（`122/122` 完好）、`agent_200t_eval/AGENT_200T_SUMMARY.md`（`125/125` 完好）以及新增跨 Agent 插件目录 `agent_plugins_eval/AGENT_PLUGINS_REPORT.md`（`123/123` 完好，含 `B7_PLUGIN_ROUTE_CQC_AUDIT.json` 与 `B8_PLUGIN_XEB_CLEAN_GRADE.json`）。

本节以四条互为补充的证据链直接回答顶会审稿人对 Coding Agent 对比与脚手架泛化性的全部核心追问：

#### (1) 预算对齐下的公平对决：`QSemCov_Full` vs `B6_BudgetMatched`
- `B6_deepseek_harness` 原生无轮次限制，在 `Unseen-20` 上平均执行 **`45.7` 步（最高 `95` 步）**、消耗 **`1,935.0k` Token（`QSemCov_Full` 的 `17.0×`）**，凭借超大探索预算先将行/分支覆盖推至 `98.1% / 94.2%`，并得到 `353/400 (88.2%)` 总变异与 `99/114 (86.8%)` 量子变异。
- 当通过 `dsh --json` `step_end` 事件流对 `B6` 施加与 `QSemCov_Full` 可比（且仍更宽松）的预算上限（`≤12` 步 / `≤250k` Token；实测 `17/20` 触及 `max_tokens_reached`、`3/20` 触及 `max_steps_reached`，均耗 `9.6` 步 / **`271.7k` Token = `Full` 的 `2.39×`**）后：
  - `B6_BudgetMatched` 的 `Suite 3/3` 从 `19/20` 跌至 **`10/20`**；
  - 经典变异保持较高水平（`226/286 = 79.0%`），但 **`PO-QMut` 断崖跌至 `72/114 (63.2%)`（宏平均 `62.3%`）**，`CLS−QTM` 重新拉大至 **`+15.9 pp`**；
  - **`QSemCov_Full`** 以不到一半的 Token（`113.6k` vs `271.7k`）在微观 `PO-QMut` 上反超 **`+16.7 pp`**（`91/114` vs `72/114`，McNemar `28:9`, **`p = 0.00256`**；模块级 `+16.02 pp`, 95% CI `[-0.26, +32.58]`, Wilcoxon `p = 0.104`, `9W/6T/5L`），单位 Token 量子效率达 **`3.0×`**（`4.00` vs `1.33`）。这证实不限轮次 `B6` 对独立 `QSemCov_Full` 的高分优势高度依赖 `17×` 算力堆砌，而在相近预算下，领域白盒语义引导远胜通用 Agent 盲搜。

#### (2) 即插即用插件赋能最强自主 Agent：`B6_deepseek_harness` → `B6_plus_QSemCov`
- 将 `Q-SemCov + EqGate` 作为脚手架无关的轻量级 4 轮后置插件，直接挂接在不限轮次的 **`B6_deepseek_harness`** 产出套件之上（仅追加 `4` 次调用 / **`+56.2k` Token = `+2.9%` 额外成本**，总计 `49.7` 步 / `1,991.2k` Token）：
  - **全场 21 臂绝对最高，无任何回退（`0` 丢杀）**：`Suite 3/3` 升至 **`20/20 (100%)`**，`LC / BC` 升至 **`98.3% / 94.5%`**，`PO-Mut` 由 `353/400 (88.2%)` 升至 **`362/400 (90.5%)`**（McNemar **`9:0`, `p = 0.00391`**），`PO-QMut` 由 `99/114 (86.8%)` 升至 **`105/114 (92.1%)`**（宏平均 `84.7% → 92.0%`，McNemar **`6:0`, `p = 0.03125`**；模块级 `+7.33 pp`, `2W/18T/0L`, Wilcoxon `p = 0.50` 因 18 个模块已处于高饱和平局区），`Cond-QTM` 达 **`105/113 (92.9%)`**，`Q-SemCov%` 由 `70.76%` 提至 **`77.51%`**，`CLS−QTM` 由 `+2.0 pp` 翻转为 **`−2.2 pp`**。
  - **精准补齐 `B6` 残存量子盲区的逐模块实证**（在 `B6` 原本未饱和的盲区模块上集中爆发，其余已饱和模块保持零退化）：

| 目标模块 | `B6` → `B6+QSemCov` 总变异 (`20`) | `B6` → `B6+QSemCov` `QTM_*` | `Q-SemCov%` 跃升 | 插件额外 Token | 根因诊断 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `qutip.distributions` | `11 →` **`17`** (`+6`) | `0/5 →` **`4/5`** (`+4`) | `40.0% →` **`80.0%`** | `+36.8k` | `B6` 仅以实数/退化输入测试分布函数，未击杀任何复共轭与相位变异；`Q-SemCov` 诊断并补齐复相位输入与强断言 |
| `cirq.qis.measures` | `17 →` **`19`** (`+2`) | `1/3 →` **`3/3`** (`+2`) | `50.0% →` **`100.0%`** | `+32.2k` | `B6` 在保真度/迹距离计算上遗漏复密度矩阵非对角相位敏感性；插件一次打满 `100%` |
| `pennylane.qchem.tapering` | `15 →` **`16`** (`+1`) | `2/4 → 2/4` | `81.82% →` **`90.91%`** | `+71.8k` | 补齐未覆盖化学对称性约化分支（新增 `1` 经典变异击杀） |

  - **插件 `EqGate` 误报分解（`P3-EqFP = 12/209 = 5.74%`）**：`B6_plus_QSemCov` 将 `All-EqFP` 从 `B6` 的 `24.90% (61/245)` 降至 **`16.08% (73/454)`**；在全部已建模契约上保持 **`0/127 (0.0%)`** 零误报（`EQ_CIRCUIT_GLOBAL_PHASE = 0/96`、`EQ_KRAUS_UNITARY_MIX = 0/31`、`EQ_PURE_STATE_GLOBAL_PHASE = 0/0`、`EQ_EIGENSPACE_SUBSPACE_ROTATION = 0/0`），全部 `12` 例新增误报均来自算法严格未见的 `EQ_CIRCUIT_TRANSPILE_REWRITE`（`12/82`），与独立版呈现完全一致的泛化边界。

#### (3) `B5` / `B7` 放宽至 `200` 轮 / `1800s` 对齐实验（彻底消除 30 轮截断质疑）
为回应“原 30 轮上限是否人为压低了 `B5_swe_agent` 与 `B7_claude_code`”的质疑，在完全相同的 4 套不可变 `sweagent-qrb/*` Docker 镜像与 5-Key AIMD 代理下，将二者上限放宽至 **`200` 轮 / `1800s`**（`0/20` 触及 `200` 轮、`0/40` 泄露、免 CC Switch）：
- **`B7_claude_code`（`30t → 200t`）**：显著脱离截断区——`VP` 由 `11/20` 升至 **`17/20`**，`PO-Mut` 由 `239` 升至 **`296/400 (74.0%)`**，`PO-QMut` 由 `51/114 (44.7%)` 跃升至 **`79/114 (69.3%)`**（`+25.60pp` 宏平均，Wilcoxon **`p = 0.0269`**，McNemar `31:3`, **`p = 7.66e-07`**；Qiskit 更是冲至全 21 臂并列最高的 `23/24 = 95.8%`）。**然而即使在 `15.1×` Token（`1,720k`）与零轮次截断下**，`B7_200t` 仍在 `wigner`、`controlled_decompositions`、`xeb_fitting` 三个重模块上陷入长达 30 分钟的 `/tmp/probe*.py` 数学探索瘫痪（`3/20` 超时空卷），整体 `PO-QMut` 仍落后独立 **`QSemCov_Full`** **`12` 个**（`79` vs `91`，`All-EqFP` `38.4%` vs `31.0%`，效率 `0.23` vs `4.00` = **`17×`**）。
- **`B5_swe_agent`（`30t → 200t`）**：Token 消耗暴涨 **`6.5×`**（`466.4k → 3,027.5k` = `Full` 的 `26.7×`，均耗 `86.9` 轮），在自然完赛的 13 个模块上写出了 `42–90 KB` 超大套件（如 `parametric_ops 0/10 → 9/10`、`measurement 1/3 → 3/3`、`tapering 1/4 → 3/4`），但放宽轮次后反而在 `6/20` 模块上 30 分钟持续跑 `python - <<'EOF'` 探测而零次调用 `str_replace_editor`（外加 `qutip.distributions` 在第 25 步触发 `pexpect` 会话中断失败），导致整体 `PO-Mut` 原地踏步（`228/400 = 57.0%`）、`PO-QMut` 仅微升 `+2`（`52 → 54/114 = 47.4%`，`B5_200t vs B5_30t` `p = 0.470`），仍显著落后 `QSemCov_Full` **`+37` 个 `QTM`**（Wilcoxon **`p = 0.0322`**，McNemar `42:5`, **`p = 2.46e-08`**，效率 **`44×`**）。
- **“满覆盖零击杀 + 高等价误报”震撼反例（`B5_swe_agent_200t @ qiskit...kraus`）**：`B5_200t` 在 `qiskit.quantum_info.operators.channel.kraus` 上耗用 **`101` 轮 / `3,048k` Token** 写下 `51.8 KB` 完整通过套件，将行覆盖率打到 **`100.0%`**，但 **`PO-QMut` 竟为 `0/5 (0.0%)`**，同时在 Kraus 酉混合等价变换下触发 **`14/81 (17.3%)`** 误报；对比仅用 `~114k` Token 的 **`QSemCov_Full`** 在同一模块实现 **`5/5 (100%)` `QTM_*`** 且新增测试等价误报 **`0/16 (0.0%)`**——成为论文阐释“纯覆盖与通用自主探索均无法自动克服量子代数简并及表示锁死”的最直观铁证。

#### (4) 跨 3 大异构前沿 Coding Agent 插件泛化总表（`dsh` + `Claude Code 200t` + `Codex CLI`）
为证明插件增益并非偶然绑定于单一 Agent（`dsh`），我们将**完全相同的冻结版 `run_p3_qsemcov(p3_budget=4)` + `EqGate`** 零改动挂接在 **`B7_claude_code_200t`** 与 **`B8_codex_cli`** 之后（`40/40` 完赛，零 LLM 报错，同时分别统计**全量 `20/20`** 与**严格非空通过基座子集 `17/17`、`19/19`**，避免将“拯救超时空卷”与“补强已有通过套件”混为一谈）：

| 插件前后配对对比 | 样本口径 | `PO-Mut` 变化 (`McNemar +:-, p`) | **`PO-QMut` 变化 (`ΔMacro [95% CI]`)** | Wilcoxon `p` (`W/T/L`) | `McNemar QTM (+:-, p)` | `CLS−QTM` 变化 | `P3-EqFP` *(已建模 / 未见转译)* | 插件额外 Token (+%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B6` → `B6+Q`** | 全量 `20/20` *(均为非空)* | `353 → 362` (`9:0, p=0.00391`) | `99 → 105` (**`+7.33pp`** `[0.0, +18.7]`) | `0.500` (`2W/18T/0L`) | **`6:0` (`p=0.03125`)** | `+2.0 → −2.2pp` | `12/209` (**`0/127`** / `12/82`) | `+56.2k` (`+2.9%`) |
| **`B8` → `B8+Q`** | 全量 `20/20` | `304 → 335` (`31:0, p=9.31e-10`) | `74 → 96` (**`+18.50pp`** `[+8.0, +31.7]`) | **`0.00781`** (`8W/12T/0L`) | **`22:0` (`p=4.77e-07`)** | `+15.5 → −0.6pp` | **`0/224`** (**`0/139`** / **`0/85`**) | `+47.1k` (`+1.4%`) |
| **`B8` → `B8+Q`** | **严格非空 `19/19`** | **`+17` 零回退** (`17:0, p=1.53e-05`) | **`+13` 零回退** (**`+14.21pp`** `[+5.4, +24.2]`) | **`0.0156`** (`7W/12T/0L`) | **`13:0` (`p=0.000244`)** | — | **`0/224`** (**`0/139`** / **`0/85`**) | `+46.2k` (`+1.4%`) |
| **`B7_200t` → `B7_200t+Q`** | 全量 `20/20` *(含 1 例 flaky 扣分)* | `296 → 328` (`52:20, p=0.000208`) | `79 → 99` (**`+18.25pp`** `[-1.0, +38.3]`) | `0.1484` (`7W/12T/1L`) | **`27:7` (`p=0.000821`)** | `+6.6 → −6.8pp` | **`0/100`** (**`0/60`** / **`0/40`**) | `+47.9k` (`+2.8%`) |
| **`B7_200t` → `B7_200t+Q`** | 严格非空 `17/17` *(含 `correlation` 扣分)* | `296 → 284` (`8:20, p=0.0357`) | `79 → 78` (`+3.82pp` `[-12.3, +17.7]`) | `0.625` (`4W/12T/1L`) | `6:7` (`p=1.000`) | — | **`0/97`** (**`0/57`** / **`0/40`**) | `+47.0k` (`+2.7%`) |

- **最强跨框架非空铁证（`B8_plus_QSemCov` `19/19` 非空子集）**：在 `Codex CLI` 已经耗费约 `3.3M` Token 并产出 `19` 个完整通过套件的前提下，仅追加 `+1.4%` Token 的 `Q-SemCov + EqGate` 插件就在**全部 4 大框架共 `7` 个非空模块上实现零回退净增（`7W/12T/0L`，模块级 Wilcoxon `p = 0.0156`）**：`qiskit...kraus` (`4/5 → 5/5`)、`qutip.wigner` (`5/10 → 9/10`)、`qutip.distributions` (`2/5 → 4/5`)、`qutip.measurement` (`2/3 → 3/3`)、`pennylane.pauli.conversion` (`4/5 → 5/5`)、`pennylane.qchem.tapering` (`1/4 → 3/4`)、`cirq.qis.measures` (`1/3 → 3/3`)，并同时将未见转译与已建模 `P3-EqFP` 双双压至 **`0/224 (0.00%)`**。
- **诚实工程启示（`B7_200t_plus_QSemCov @ qutip.solver.correlation` 唯一回退）**：在 `B7_200t` 原生非空的 `17` 个模块中，插件在 `4` 个模块上实现零回退净增（`distributions 2/5→4/5`、`measurement 1/3→3/3`、`tapering 2/4→3/4`、`measures 2/3→3/3`，`+6 QTM / +8 Mut`）、`12` 个平局，唯独在 `qutip.solver.correlation`（原 `20/20 Mut / 7/7 QTM`）因新增 `test_qsc_r1_map_serial_vs_parallel_s1_24` 调用 Windows 多进程 `map='parallel'` 导致 3× 复验出现 `1/3` 抖动（`STATISTICAL_FLAKY`），使整套 `154/155` 通过的套件在严格评分下被归零（`-20 Mut / -7 QTM`）。该反例直接指明了生产化部署时的必备工程护栏：**插件合入已有通过套件前应将单次收获门控升级为 `3×` 确定性复验，或对外部多进程 API 禁用非确定性并行路径**。即便严格保留该扣分，`B7_200t_plus_QSemCov` 全量 `20/20` 仍将 `PO-QMut` 从 `69.3%` 拉升至 **`86.8%`（`99/114`）**，并把 3 个 `1800s` 超时空卷全部恢复至 `100% QTM`（`wigner 10/10`、`controlled_decompositions 9/9`、`xeb_fitting 2/2`）。

---

### 4.7 分框架、分量子算子与 21 臂可杀并集分析

#### 表 4.4：`Unseen-20` 全部 21 臂分框架微观 `QTM_*` 击杀率（每框架 5 模块）

| 实验臂 | Qiskit (`24`) | QuTiP (`29`) | PennyLane (`33`) | Cirq (`28`) | 合计 (`114`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | 12/24 (50.0%) | 8/29 (27.6%) | 13/33 (39.4%) | 20/28 (71.4%) | 53/114 (46.5%) |
| `B3_testweaver` | 15/24 (62.5%) | 7/29 (24.1%) | 15/33 (45.5%) | 26/28 (92.9%) | 63/114 (55.3%) |
| `B9_advertest` | 9/24 (37.5%) | 11/29 (37.9%) | 16/33 (48.5%) | 20/28 (71.4%) | 56/114 (49.1%) |
| `B10_ach` | 12/24 (50.0%) | 10/29 (34.5%) | 18/33 (54.5%) | 21/28 (75.0%) | 61/114 (53.5%) |
| `B5_swe_agent` | 9/24 (37.5%) | 5/29 (17.2%) | 14/33 (42.4%) | 24/28 (85.7%) | 52/114 (45.6%) |
| `B5_swe_agent_200t` | 4/24 (16.7%) | 3/29 (10.3%) | 22/33 (66.7%) | 25/28 (89.3%) | 54/114 (47.4%) |
| `B7_claude_code` | 12/24 (50.0%) | 6/29 (20.7%) | 11/33 (33.3%) | 22/28 (78.6%) | 51/114 (44.7%) |
| `B7_claude_code_200t` | **23/24 (95.8%)** | 13/29 (44.8%) | 19/33 (57.6%) | 24/28 (85.7%) | 79/114 (69.3%) |
| `B8_codex_cli` | 20/24 (83.3%) | 17/29 (58.6%) | 12/33 (36.4%) | 25/28 (89.3%) | 74/114 (64.9%) |
| `B6_BudgetMatched` | 17/24 (70.8%) | 16/29 (55.2%) | 15/33 (45.5%) | 24/28 (85.7%) | 72/114 (63.2%) |
| `B6_deepseek_harness` | 22/24 (91.7%) | 23/29 (79.3%) | **29/33 (87.9%)** | 25/28 (89.3%) | 99/114 (86.8%) |
| `BASE` | 11/24 (45.8%) | 7/29 (24.1%) | 20/33 (60.6%) | 25/28 (89.3%) | 63/114 (55.3%) |
| `BASE_Extra4` | 12/24 (50.0%) | 7/29 (24.1%) | 20/33 (60.6%) | 25/28 (89.3%) | 64/114 (56.1%) |
| `G2_clean_fresh` | 13/24 (54.2%) | 14/29 (48.3%) | 21/33 (63.6%) | **27/28 (96.4%)** | 75/114 (65.8%) |
| `FixedContract_EqGate` | 16/24 (66.7%) | 16/29 (55.2%) | 21/33 (63.6%) | **27/28 (96.4%)** | 80/114 (70.2%) |
| `QSemCov_NoObs_SameBudget` | 16/24 (66.7%) | 16/29 (55.2%) | 21/33 (63.6%) | **27/28 (96.4%)** | 80/114 (70.2%) |
| `QSemCov_no_EqGate` | 17/24 (70.8%) | 22/29 (75.9%) | 24/33 (72.7%) | **27/28 (96.4%)** | 90/114 (78.9%) |
| **`QSemCov_Full`** | 16/24 (66.7%) | 21/29 (72.4%) | 27/33 (81.8%) | **27/28 (96.4%)** | 91/114 (79.8%) |
| **`B6_plus_QSemCov`** | 22/24 (91.7%) | **27/29 (93.1%)** | **29/33 (87.9%)** | **27/28 (96.4%)** | **105/114 (92.1%)** |
| **`B7_200t_plus_QSemCov`** | **23/24 (95.8%)** | 20/29 (69.0%) | **29/33 (87.9%)** | **27/28 (96.4%)** | **99/114 (86.8%)** |
| **`B8_plus_QSemCov`** | 21/24 (87.5%) | 24/29 (82.8%) | 24/33 (72.7%) | **27/28 (96.4%)** | **96/114 (84.2%)** |

#### 表 4.5：`Unseen-20` 全部 21 臂分量子算子击杀率

| 实验臂 | `QTM_CONJ_DAG_DROP` (`37`) | `QTM_GATE_SWAP` (`25`) | `QTM_PHASE_SIGN_FLIP` (`48`) | `QTM_QUBIT_ARG_SWAP` (`4`) |
| :--- | :---: | :---: | :---: | :---: |
| `B2_coverup` | 16/37 (43.2%) | 13/25 (52.0%) | 22/48 (45.8%) | 2/4 (50.0%) |
| `B3_testweaver` | 14/37 (37.8%) | 17/25 (68.0%) | 30/48 (62.5%) | 2/4 (50.0%) |
| `B9_advertest` | 18/37 (48.6%) | 15/25 (60.0%) | 22/48 (45.8%) | 1/4 (25.0%) |
| `B10_ach` | 16/37 (43.2%) | 12/25 (48.0%) | 31/48 (64.6%) | 2/4 (50.0%) |
| `B5_swe_agent` | 10/37 (27.0%) | 12/25 (48.0%) | 28/48 (58.3%) | 2/4 (50.0%) |
| `B5_swe_agent_200t` | 10/37 (27.0%) | 18/25 (72.0%) | 26/48 (54.2%) | 0/4 (0.0%) |
| `B7_claude_code` | 15/37 (40.5%) | 11/25 (44.0%) | 23/48 (47.9%) | 2/4 (50.0%) |
| `B7_claude_code_200t` | 26/37 (70.3%) | 21/25 (84.0%) | 29/48 (60.4%) | **3/4 (75.0%)** |
| `B8_codex_cli` | 26/37 (70.3%) | 14/25 (56.0%) | 32/48 (66.7%) | 2/4 (50.0%) |
| `B6_BudgetMatched` | 21/37 (56.8%) | 13/25 (52.0%) | 36/48 (75.0%) | 2/4 (50.0%) |
| `B6_deepseek_harness` | 30/37 (81.1%) | **25/25 (100.0%)** | 41/48 (85.4%) | **3/4 (75.0%)** |
| `BASE` | 16/37 (43.2%) | 17/25 (68.0%) | 28/48 (58.3%) | 2/4 (50.0%) |
| `BASE_Extra4` | 17/37 (45.9%) | 17/25 (68.0%) | 28/48 (58.3%) | 2/4 (50.0%) |
| `G2_clean_fresh` | 20/37 (54.1%) | 18/25 (72.0%) | 35/48 (72.9%) | 2/4 (50.0%) |
| `FixedContract_EqGate` | 23/37 (62.2%) | 17/25 (68.0%) | 38/48 (79.2%) | 2/4 (50.0%) |
| `QSemCov_NoObs_SameBudget` | 24/37 (64.9%) | 18/25 (72.0%) | 36/48 (75.0%) | 2/4 (50.0%) |
| `QSemCov_no_EqGate` | 30/37 (81.1%) | 20/25 (80.0%) | 38/48 (79.2%) | 2/4 (50.0%) |
| **`QSemCov_Full`** | 27/37 (73.0%) | 22/25 (88.0%) | 40/48 (83.3%) | 2/4 (50.0%) |
| **`B6_plus_QSemCov`** | **32/37 (86.5%)** | **25/25 (100.0%)** | 45/48 (93.8%) | **3/4 (75.0%)** |
| **`B7_200t_plus_QSemCov`** | 25/37 (67.6%) | **25/25 (100.0%)** | **46/48 (95.8%)** | **3/4 (75.0%)** |
| **`B8_plus_QSemCov`** | 31/37 (83.8%) | 18/25 (72.0%) | 45/48 (93.8%) | 2/4 (50.0%) |

#### 21 臂实证可杀并集分析（`378/400` 总变异，`111/114` `QTM_*`）
跨全部 **21 臂 × 20 模块 = 420 次运行**，至少被 1 臂杀死的实证可杀并集仍稳定收敛在：**`378/400 (94.5%)`** 总变异、**`111/114 (97.4%)`** 量子变异（即便额外加入 `B7_200t`、`B5_200t`、`B7_200t+Q` 与 `B8+Q` 共 80 组运行，并集亦未再新增 1 个可杀变异）。在此 `111` 个实证可杀 `QTM_*` 上，**三大插件臂全面领跑**：**`B6_plus_QSemCov`** 覆盖 **`105/111 (94.6%)`**（全场第一），**`B7_200t_plus_QSemCov`** 覆盖 **`99/111 (89.2%)`**（并列第二），**`B8_plus_QSemCov`** 覆盖 **`96/111 (86.5%)`**，独立轻量的 **`QSemCov_Full`** 以仅 `113.6k` Token 覆盖 **`91/111 (82.0%)`**（对比 `B7_claude_code_200t` `79/111 = 71.2%`、`B8_codex_cli` `74/111 = 66.7%`、`B6_BudgetMatched` `72/111 = 64.9%`、最强顶会 SOTA `B3_testweaver` `63/111 = 56.8%`、`B5_swe_agent_200t` `54/111 = 48.6%`）。全 21 臂仍未杀死的仅剩 **`3` 个 `QTM_*`**：`cirq.ops.phased_x_z_gate::M002`（`GLOBAL_PHASE_RISK`）、`pennylane.qchem.tapering::M003`（`GLOBAL_PHASE_RISK`）与 `qutip.distributions::M005`（`QTM_CONJ_DAG_DROP`，标为 `LOW`）。

---

## 第 5 章：实验三（战场 2A）— 46 条真实历史量子缺陷回归保护评测（184 组）

对应封存报告与审计文件：[REAL_BUGS_EVAL_REPORT.md](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/real_bugs_eval_v1/progress/REAL_BUGS_EVAL_REPORT.md) 与 [REAL_BUGS_SENSITIVITY_AND_AUDIT.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/real_bugs_eval_v1/REAL_BUGS_SENSITIVITY_AND_AUDIT.json)（[REAL_BUGS_POST_RUN_SHA256.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/real_bugs_eval_v1/REAL_BUGS_POST_RUN_SHA256.json) `11/11` 完好）。

### 5.1 基准构成与回归保护协议

- **明确协议声明**：采用与 DSpot / Meta ACH 相同的**回归保护协议（`Post-Fix → Pre-Fix Replay`）**（非零日漏洞发现）。测试生成器**仅能看到 `fix_commit` 的目标文件源码**，零接触 `base_commit`、patch diff 与官方 gold test。
- **严格 `3/3 P→F` 判定**：生成的测试必须在 `fix_commit` 上连续 `3/3` 通过，随后将**同一完整 pytest `nodeid`**（含类名与参数化后缀）回放到 `base_commit`，要求连续 `3/3` 发生干净有效失败（`rc == 1`，无 `setup_errors` / `invalid_call_failures`）；同时在 `fix_commit` 上评测独立 `Equiv-FP%`。
- **46 条缺陷构成**：
  - **按框架**：`Qiskit = 20`、`QuTiP = 13`、`PennyLane = 8`、`Cirq = 5`；
  - **按类别**：`quantum-core = 31`、`framework-engineering = 15`；
  - **按回放层**：`T1_TRUE_DUAL_COMMIT = 13`（真实双提交）、`T2A_QISKIT_REV_PATCH = 6`（Qiskit 反向补丁）、`T2B_LOCAL_SINGLE_FILE = 27`（单文件回退）。
- **完成度**：`4 × 46 = 184/184` 零 LLM 报错，`184/184` `fix_commit` 3/3 PASS。

### 5.2 四臂主结果（完整干净分母口径）与三口径敏感性分析

#### 表 5.1：完整干净分母主表（来自 `progress/REAL_BUGS_EVAL_REPORT.md`，不含 `incomplete` 条目）

| 实验臂 | 有效 `n` | `Fix 3/3` | **全集 (`PO 3/3 P→F`)** | `quantum-core` | `framework-eng` | `All-EqFP` | **`P3-EqFP`** | `EqGate` 拦截 | `Q-SemCov%` (`n=27`) | 均 Tok (`P3`) | 诊断耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 44 | 100% | 15/44 (34.1%) | 10/29 (34.5%) | 5/15 (33.3%) | 40/229 (17.5%) | N/A | 0 | — | 58.3k | 0.0s |
| `FixedContract_EqGate` | 44 | 100% | 16/44 (36.4%) | 11/29 (37.9%) | 5/15 (33.3%) | `34/240`* *(缺 1 项)* | `0/38`* | 33 *(4 bugs)* | — | 88.7k (30.4k) | 10.0s |
| `QSemCov_no_EqGate` | 41 | 100% | 15/41 (36.6%) | 9/26 (34.6%) | 6/15 (40.0%) | 315/826 (38.1%) | 275/597 (46.1%) | 0 | 42.11% → 54.78% | 120.5k (63.1k) | 15.2s |
| **`QSemCov_Full`** | 43 | 100% | **18/43 (41.9%)** | **11/28 (39.3%)** | **7/15 (46.7%)** | **42/449 (9.4%)** | **2/220 (0.9%)** | **120** *(7 bugs)* | **42.11% → 58.09%** | 118.4k (58.9k) | 26.4s |

> *注*：分母 46 中 `FixedContract_EqGate` 有 1 条 `EqFP` 为 `incomplete`（`qiskit_16323_dagdep_phase`，`unscorable_transformed_tests`），因此其 `34/240 (14.17%)` 与 `0/38` 仅覆盖其余 `45/46` 缺陷（故绝对数 `34` 略小于含该缺陷的 `BASE` `40/229`）。

#### 表 5.2：全 `46` 分母三口径敏感性分析（将所有 `incomplete` 保守记为未检出）

| 口径 | 定义 | `BASE` | `FixedContract_EqGate` | `QSemCov_no_EqGate` | **`QSemCov_Full`** | 配对 McNemar (`Full vs BASE` / `FCG` / `NoEq`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **口径 A** | 冻结 `90s` 回放（全 46 分母） | 15/46 (32.6%) *(10Q/5F)* | 16/46 (34.8%) *(11Q/5F)* | 15/46 (32.6%) *(9Q/6F)* | **18/46 (39.1%)** *(11Q/7F)* | `4:1 (0.375)` / `4:2 (0.6875)` / `3:0 (0.250)` |
| **口径 B** | 口径 A + `qiskit_16394_multiplier_trunc` 空载 `3×240s` 恢复 | 15/46 (32.6%) *(10Q/5F)* | 16/46 (34.8%) *(11Q/5F)* | 15/46 (32.6%) *(9Q/6F)* | **19/46 (41.3%)** *(12Q/7F)* | `4:0 (0.125)` / `4:1 (0.375)` / `4:0 (0.125)` |
| **口径 C** | 口径 B − 人工审计争议项 `qswe_pennylane_44` | 15/46 (32.6%) *(10Q/5F)* | 16/46 (34.8%) *(11Q/5F)* | 15/46 (32.6%) *(9Q/6F)* | **18/46 (39.1%)** *(11Q/7F)* | `3:0 (0.250)` / `3:1 (0.625)` / `3:0 (0.250)` |

- **`qiskit_16394_multiplier_trunc` 空载 `3×240s` 敏感性回放**：因 `QSemCov_Full` 套件扩充至 `114` 条测试（对比 `BASE 49`、`FCG 67`），在冻结 `90s` 限额下超时；在空闲机器上对未修改套件执行 `3×240s` 严格回放后，取得 **`rcs = [1, 1, 1]`、`clean_fail_all_repeats = true`、`24` 条一致 `P→F` 见证、`0` 无效调用、`0` setup 错误**（耗时 `542.26s`）。同条件下 `QSemCov_no_EqGate` `1×240s` 仍超时（`rcs = [-9]`，`240.04s`）。
- **分框架与分回放层检出（干净分母，`BASE` / `FCG` / `NoEq` / `Full`）**：
  - Qiskit：`6/20` / `6/20` / `6/19` / **`8/19`**；QuTiP：`4/12` / `5/12` / `4/10` / `4/12`；PennyLane：`3/8` / `3/8` / `3/8` / **`4/8`**；Cirq：`2/4` / `2/4` / `2/4` / `2/4`。
  - T1 双提交：`5/12` / `5/12` / `5/12` / **`6/12`**；T2A 反向补丁：`2/6` / `2/6` / `3/6` / **`3/6`**；T2B 本地单文件：`8/26` / `9/26` / `7/23` / **`9/25`**。
- **统计功效诚实说明**：由于 `n = 46` 且 4 臂在大多数缺陷上一致，全部三条口径下配对 McNemar 精确 `p` 值在 `0.125–0.6875` 之间（未达 `0.05`）。因此**真实缺陷上只能主张“一致的正向回归检出趋势 + 大幅压低等价误报（`46.06% → 0.91%`）”，不能宣称检出率统计显著**。

### 5.3 差异缺陷源码级人工审计明细与 13 条边角项溯源

#### (1) 关键差异缺陷人工审计（`REAL_BUGS_SENSITIVITY_AND_AUDIT.json`）
- `qiskit_16215_commuting_2q_phase`：**`CONFIRMED_GENUINE_QUANTUM_BUG`**（仅 `QSemCov_Full` 检出；由 `TDS` 驱动的 `global_phase=0.37` 测试捕获了相位翻倍至 `0.74` 及累加器未重置缺陷）。
- `qswe_qiskit_114`：**`CONFIRMED_GENUINE_BUG`**（`Full` + `NoEq` 检出；自定义 OpenQASM 3 `include` 处理缺陷）。
- `qiskit_16336_env_seed`：**`CONFIRMED_GENUINE_BUG`**（仅 `Full` 检出；`QISKIT_TRANSPILER_SEED` 处 Python 海象运算符优先级错误）。
- `qswe_pennylane_44`：**`BORDERLINE_ERROR_MSG_MATCH`（诚实标红，口径 C 已剔除）**（仅 `Full` 检出；PR 新增了显式 `ValueError('probabilities greater than 1')`，但 `base_commit` 在 `norm=4.0` 时已会抛出 NumPy `ValueError('p < 0, p > 1 or p is NaN')`，测试仅因匹配新错误消息正则而失败）。
- `qutip_clebsch_large_j`：**`CONFIRMED_GENUINE_QUANTUM_BUG`**（仅 `FixedContract_EqGate` 检出；精确 `Fraction` 替代浮点下溢）。
- `qutip_coeff_2646`（4 臂共有不完整）：4 臂均捕获了断言 `2.0 != 6.0`，但 `BASE` 中调用的私有辅助函数签名在 `base_commit` 上已变更，故 4 臂均保守记为 `incomplete`。
- `qswe_cirq_19`（4 臂共有不完整）：`BASE` 导入了 `base_commit` 尚不存在的修复后符号（`rc = 2` 收集错误），4 臂均记为 `incomplete`。

#### (2) 全部 `13` 条 `progress` 边角项与 `2` 条空载 `EqFP` 恢复
- 先前 2 条瞬态负载 `EqFP` 经 0-API 空载复核：`FixedContract_EqGate/qutip_statefeedback_open`（已完整）、`QSemCov_no_EqGate/qiskit_17117_qdrift_zero`（耗时 `12.39s` 恢复为 `All/P3 = 0/0`），将原 `15` 条边角项收敛至最终 **`13` 条**：
  - `BASE`（2）：`qswe_cirq_19`、`qutip_coeff_2646`（replay）；
  - `FixedContract_EqGate`（3）：`qswe_cirq_19`、`qutip_coeff_2646`（replay）、`qiskit_16323_dagdep_phase`（`EqFP` `unscorable_transformed_tests`）；
  - `QSemCov_no_EqGate`（5）：上述 2 共有 + `qiskit_16394_multiplier_trunc`（90s/240s 超时）+ `qutip_heom_ado_state`、`qutip_statefeedback_open`（`bug_replay` 返回 `rcs=[1,1,1]` 但被严格校验器保守标为 `incomplete=True`）；
  - `QSemCov_Full`（3）：上述 2 共有 + `qiskit_16394_multiplier_trunc`（90s 超时，已在口径 B 中 `3×240s` 恢复）。

### 5.4 真实缺陷 `P3-EqFP` 逐缺陷拆解（`275/597 = 46.06%` vs `2/220 = 0.91%`）

| 缺陷 ID | `QSemCov_no_EqGate` `P3-EqFP` *(其中未见转译)* | **`QSemCov_Full` `P3-EqFP`** *(其中未见转译)* | `FixedContract_EqGate` `P3-EqFP` |
| :--- | :---: | :---: | :---: |
| `qswe_cirq_8` | 173/217 *(0/0)* | **0/42** *(0/0)* | 0/3 |
| `qiskit_16323_dagdep_phase` | 54/175 *(3/78)* | **0/25** *(0/7)* | *incomplete* |
| `qiskit_16530_boolean_oracle` | 35/74 *(0/33)* | **0/21** *(0/8)* | 0/5 |
| `qiskit_16388_twirling_err` | 4/55 *(3/26)* | **0/24** *(0/12)* | 0/10 |
| `qiskit_16336_env_seed` | 1/49 *(1/21)* | **2/95** *(2/45)* | 0/16 |
| `qswe_cirq_27` | 8/21 *(0/0)* | **0/9** *(0/0)* | — |
| `qiskit_16492_initializer_uncompute` | 0/6 *(0/3)* | **0/2** *(0/1)* | 0/4 |
| `qiskit_16538_blueprint_compose` | — | **0/2** *(0/0)* | — |
| **合计（已覆盖契约 / 未见转译）** | **275/597 (46.06%)** (`268/436` / `7/161`) | **2/220 (0.91%)** (**`0/147`** / `2/73`) | **0/38** (`0/22` / `0/16`)* |

> 即使把 `qswe_cirq_8` 剔除，无门控 `NoEq` 在其余 6 个缺陷上仍有 `102/380 (26.8%)` 的新增等价误报，而 `QSemCov_Full` 为 `2/178 (1.1%)`——表明 **`EqGate` 在真实缺陷上的降误报收益并非依赖单一异常样本**，且已覆盖契约保持 **`0/147 (0.0%)`** 零误报。

---

## 第 6 章：有效性威胁、已知局限与诚实口径边界

1. **单模型底座（外部有效性）**：全部 **`844`** 组报告运行均基于 `DeepSeek-V4.1-Flash-1017`。这保证了跨 21 臂与 4 大 Agent 的严格受控对比（零跨模型混杂），但向其他模型家族（如 Claude/GPT/Qwen）的泛化性需留待后续验证。
2. **自主 Agent CLI 轮次不对称与 Token 会计（内部/构造有效性）**：原版 `B5`/`B7` 受限于原生 `30` 轮，`B6`/`B8` 原生无轮次上限（仅 `1800s` 墙钟上限）；通过补充 `B6_BudgetMatched`（流式硬限 `≤12` 步 / `≤250k` Token）、放宽至 **`200` 轮 / `1800s`** 的 **`B5_swe_agent_200t`** 与 **`B7_claude_code_200t`**（`0/20` 触及 `200` 轮），以及跨 3 大异构 Agent 插件实验（`B6+Q`、`B7_200t+Q`、`B8+Q`，详见第 3.3 节与第 4.6 节），已完全双向消除预算、轮次与脚手架混杂。多轮 Agent 的 Token 为累计记录值（含缓存提示词重读，如 `B8/xeb_fitting` `4.85M` 输入中 `4.75M` 为 `cached_input_tokens`），不可直接换算为等价 API 美元账单；`B5` LiteLLM 日志低报 `out_tok`。
3. **收益集中度与饱和边界（结论有效性）**：在 `Unseen-20` 上，`QSemCov_Full` 相对 `FixedContract_EqGate` 的 `+11` 净增 `QTM` 中有 `9` 个集中在 `parametric_ops (+5)` 与 `wigner (+4)`，相对 `G2`/`FCG` 的模块级 Wilcoxon 经 `Holm-5` 校正后为 `0.09375`。同理，`B6_plus_QSemCov` 相对 `B6` 的 `+6` 净增 `QTM` 集中在 `B6` 尚未饱和的 `distributions (+4)` 与 `measures (+2)`（其余 18 模块保持零回退，模块级 Wilcoxon `p = 0.50` 而变异级 McNemar `p = 0.03125`）；而 `B8_plus_QSemCov` 在 `19/19` 非空套件上实现了横跨全部 4 大框架共 `7` 个模块的分布均衡提升（`7W/12T/0L`，模块级 Wilcoxon **`p = 0.0156`**）。在 `BASE` 已达 `Q-SemCov = 100%` 的模块（如 `qsd`）上，白盒观测器处于饱和态，无法提供额外指导。
4. **未见等价变换泛化边界与插件 3× 合并门控教训**：`EqGate` 在所有已建模 4 类契约上实现了完美的 **`0` 误报**（`Unseen-20 Full 0/132`、三大插件合计 **`0/326`** [`B6+Q 0/127` + `B7_200t+Q 0/60` + `B8+Q 0/139`]、`Real-Bugs-46 0/147`），在算法完全未见的 `EQ_CIRCUIT_TRANSPILE_REWRITE` 上也压至低位（`Unseen-20 Full 1/91`、`B6+Q 12/82`、`B7_200t+Q 0/40`、`B8+Q 0/85`、`Real-Bugs 2/73`）。此外须诚实披露 `B7_200t_plus_QSemCov @ qutip.solver.correlation` 暴露的工程教训：单次收获通过但 3× 隔离复验出现多进程抖动的 1 条新增测试（`map='parallel'`）使整套原 `20/20` 套件在严格 3× 门控下归零，说明插件合入生产基座前应将 3× 确定性校验前置到收获门控阶段。
5. **局部异常记录披露**：`B5_swe_agent`（30 轮）有 `1/20` 上游测试窥视（`controlled_decompositions`，仍仅 `5/9` vs 我们 `9/9`；`B5_200t` 与 `B7_200t` 均 `0/20` 零泄露）；`B7_claude_code_200t` 与 `B7_200t_plus_QSemCov` 在 `route_circuit_cqc` 的经典变异 `M017_CLS_LCR_L425`（禁用 SWAP 环路破除）上确定性死循环（已单列 `B7_ROUTE_CQC_AUDIT.json` / `B7_PLUGIN_ROUTE_CQC_AUDIT.json` 并同时报告严格 19/20 与保守 20/20 口径，`0` 影响量子变异）；`B5_swe_agent_200t/qutip.distributions` 在第 25 步出现 SWE-agent `pexpect` 会话中断失败；`B8_codex_cli/xeb_fitting`、`B8_plus_QSemCov/xeb_fitting` 与 `Real-Bugs/FCG/qiskit_16323_dagdep_phase` 各有 1 条全套件 `EqFP` `incomplete`（`B8_plus_QSemCov/xeb_fitting` 新增 P3 测试已独立评测为 `0/3`）；实验一原套件变异明细未存退出码，且 `B6` 存在混合预算补跑（已在表 1.5 并列展示 `600s/16k` 冻结初版与最终版）；实验三受限于 `n = 46`，检出率 McNemar `p = 0.125–0.6875` 未达显著，且口径为回归保护（`Post-Fix → Pre-Fix`）而非零日发现。
6. **变异级 McNemar 的独立性假设**：同一模块内的多个变异体共享代码与测试套件，因此变异级 McNemar 仅作为模块级配对 Wilcoxon 与 Bootstrap CI 的补充，不可替代模块级主检验。

---

## 第 7 章：可复现性清单与 GitHub / SHA-256 验签索引

全部 9 批代码、冻结基准、原始运行 JSON、生成的 `.py` 测试文件及 SHA-256 收据均归档于 GitHub 仓库 [sunfleeting-debug/QuProbe](https://github.com/sunfleeting-debug/QuProbe)（含 [README.md](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/README.md) 与 [requirements.txt](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/requirements.txt)）。

### 7.1 九份核心 SHA-256 封存收据核验状态（`0` 篡改 / `0` mismatch）

| 批次 | 收据文件（GitHub / 仓库路径） | 核验结果 | 备注 |
| :--- | :--- | :---: | :--- |
| 实验一（动机研究，240 组） | [exp1_motivation_v3_faithful/POST_RUN_FINAL_SHA256.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp1_motivation_v3_faithful/POST_RUN_FINAL_SHA256.json) | **`13/13`** (`0` diff) | 含 `v2` 覆盖叠加层与冻结输入 |
| 实验二 6 臂阶梯（120 组） | [exp2_unseen20_v2/POST_RUN_FINAL_SHA256.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/POST_RUN_FINAL_SHA256.json) | **`27/27`** 核心项 (`0` diff)* | 含冻结清单、400 变异体与全部核心脚本 |
| 实验二单变量消融（20 组） | [ablation_pure_feedback/POST_RUN_FINAL_SHA256.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/ablation_pure_feedback/POST_RUN_FINAL_SHA256.json) | **`5/5`** (`0` diff) | `QSemCov_NoObs_SameBudget` |
| 实验二 4 顶会 SOTA（80 组） | [sota_eval/SOTA_POST_RUN_SHA256.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/sota_eval/SOTA_POST_RUN_SHA256.json) | **`5/5`** (`0` diff) | `B2/B3/B9/B10` + 公平审计 |
| 实验二自主 Agent（80 组：`B5/B6/B7/B8`） | [agent_eval/AGENT_POST_RUN_SHA256.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/agent_eval/AGENT_POST_RUN_SHA256.json) | **`5/5`** (`0` diff) | 含 `B6_deepseek_harness` 与 `B8_XEB_CLEAN_GRADE` |
| 实验二 `B6` 预算对齐与插件赋能（40 组） | [b6_fair_and_plugin/POST_RUN_FINAL_SHA256.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/exp2_unseen20_v2/b6_fair_and_plugin/POST_RUN_FINAL_SHA256.json) | **`122/122`** (`0` diff) | `B6_BudgetMatched` + `B6_plus_QSemCov` 全量运行与汇总 |
| 实验二 `B5/B7` 200 轮对齐（40 组） | `quantum_testgen_bench/exp2_unseen20_v2/agent_200t_eval/POST_RUN_FINAL_SHA256.json` | **`125/125`** (`0` diff) | `B7_claude_code_200t` + `B5_swe_agent_200t` + `B7_ROUTE_CQC_AUDIT` |
| 实验二跨 Agent 插件泛化（40 组：`B7_200t+Q` / `B8+Q`） | `quantum_testgen_bench/exp2_unseen20_v2/agent_plugins_eval/POST_RUN_FINAL_SHA256.json` | **`123/123`** (`0` diff) | `B7_200t_plus_QSemCov` + `B8_plus_QSemCov` + 双边界审计 |
| 实验三真实缺陷（184 组） | [real_bugs_eval_v1/REAL_BUGS_POST_RUN_SHA256.json](https://github.com/sunfleeting-debug/QuProbe/blob/25a4bfc/quantum_testgen_bench/real_bugs_eval_v1/REAL_BUGS_POST_RUN_SHA256.json) | **`11/11`** (`0` diff) | 含 `REAL_BUGS_SENSITIVITY_AND_AUDIT.json` |

> *注*：`exp2_unseen20_v2/POST_RUN_FINAL_SHA256.json` 共登记 `57` 个键，其中 `27` 个为本仓库基准与评分核心文件（`27/27` 匹配，与 `REAL_BUGS_SENSITIVITY_AND_AUDIT.json` 记录一致），其余 `30` 个为外部 `TestWeaver` 参考仓库的静态辅助模块快照键（`0` diff）。

### 7.2 一键 0-API 离线重建命令（零模型调用）

```bash
# 1. 实验一主表与统计离线重建（输出至独立目录，不改写封存文件）
python quantum_testgen_bench/run_exp1_v3_faithful_patch.py --report-only --out-dir _verify_exp1

# 2. 实验二 Unseen-20 6 臂主表、B6 预算对齐/插件、跨 Agent 插件与 200 轮对齐离线核验
python quantum_testgen_bench/run_exp2_eval.py --exp2-dir quantum_testgen_bench/exp2_unseen20_v2 --mode qsemcov_ladder --report-only --out-dir _verify_exp2
python quantum_testgen_bench/run_exp2_b6_fair_and_plugin.py --report-only
python quantum_testgen_bench/run_exp2_agent_plugins.py --report-only
python quantum_testgen_bench/run_exp2_win_agents_200t.py --preflight-only

# 3. 实验二 11 臂 / 15 臂综合汇总重建
python quantum_testgen_bench/summarize_full_unseen20_11arms.py
python quantum_testgen_bench/summarize_full_unseen20_15arms.py

# 4. Q-SemCov 单元测试（0-API）
pytest quantum_testgen_bench/test_qsemcov.py
```

---

## 附录 A：`Unseen-20` 20 模块 × 全部 21 臂逐模块 `QTM_*` 击杀矩阵

> 列名缩写：`Ex4` = `BASE_Extra4`，`G2` = `G2_clean_fresh`，`FCG` = `FixedContract_EqGate`，`NoObs` = `QSemCov_NoObs_SameBudget`，`NoEq` = `QSemCov_no_EqGate`，`Full` = `QSemCov_Full`，`B5_200` = `B5_swe_agent_200t`，`B7_200` = `B7_claude_code_200t`，`B6_BM` = `B6_BudgetMatched`，`B6` = `B6_deepseek_harness`，`B6+Q` = `B6_plus_QSemCov`，`B7p+Q` = `B7_200t_plus_QSemCov`，`B8+Q` = `B8_plus_QSemCov`。每格为 `击杀数/该模块QTM总数`（完整呈现全部 21 臂 × 20 模块 = 420 格，零省略）。

| 模块（简写） | 总 `QTM` | `BASE` | `Ex4` | `G2` | `FCG` | `NoObs` | `NoEq` | **`Full`** | `B2` | `B3` | `B9` | `B10` | `B5` | `B5_200` | `B7` | `B7_200` | `B8` | `B6_BM` | `B6` | **`B6+Q`** | **`B7p+Q`** | **`B8+Q`** |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `stabilizerstate` | 2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 1/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 | 2/2 | 1/2 | 0/2 | 2/2 | **2/2** | **2/2** | 1/2 |
| `quadratic_form` | 5 | 1/5 | 1/5 | 2/5 | 1/5 | 3/5 | 3/5 | 1/5 | 0/5 | 0/5 | 2/5 | 0/5 | 1/5 | 0/5 | 3/5 | 4/5 | 3/5 | 3/5 | 4/5 | **4/5** | **4/5** | 3/5 |
| `kraus` | 5 | 2/5 | 3/5 | 3/5 | 3/5 | 4/5 | 5/5 | **5/5** | 2/5 | 3/5 | 5/5 | 4/5 | 0/5 | 0/5 | 1/5 | 5/5 | 4/5 | 2/5 | 4/5 | 4/5 | **5/5** | **5/5** |
| `qsd` | 10 | 6/10 | 6/10 | 6/10 | 10/10 | 6/10 | 6/10 | 7/10 | 8/10 | 10/10 | 0/10 | 6/10 | 6/10 | 0/10 | 6/10 | 10/10 | 10/10 | 10/10 | 10/10 | **10/10** | **10/10** | **10/10** |
| `pauli_evolution` | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | **2/2** | **2/2** | **2/2** |
| `wigner` | 10 | 1/10 | 1/10 | 4/10 | 5/10 | 7/10 | 8/10 | 9/10 | 2/10 | 3/10 | 3/10 | 4/10 | 2/10 | 0/10 | 0/10 | 0/10 | 5/10 | 2/10 | 9/10 | 9/10 | **10/10** | 9/10 |
| `distributions` | 5 | 0/5 | 0/5 | 4/5 | 4/5 | 3/5 | 4/5 | **4/5** | 0/5 | 2/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 2/5 | 2/5 | 4/5 | 0/5 | **4/5** | **4/5** | **4/5** |
| `measurement` | 3 | 1/3 | 1/3 | 1/3 | 2/3 | 1/3 | 3/3 | **3/3** | 1/3 | 1/3 | 3/3 | 1/3 | 1/3 | 3/3 | 1/3 | 1/3 | 2/3 | 2/3 | 3/3 | **3/3** | **3/3** | **3/3** |
| `correlation` | 7 | 5/7 | 5/7 | 5/7 | 5/7 | 5/7 | 7/7 | 5/7 | 5/7 | 1/7 | 5/7 | 5/7 | 0/7 | 0/7 | 5/7 | 7/7 | 5/7 | 7/7 | 7/7 | **7/7** | 0/7† | 5/7 |
| `rouchon` | 4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 2/4 | 0/4 | 0/4 | 3/4 | 3/4 | 1/4 | 4/4 | **4/4** | 3/4 | 3/4 |
| `conversion` | 5 | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 | 5/5 | **5/5** | 0/5 | 2/5 | 3/5 | 4/5 | 4/5 | 5/5 | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 | **5/5** |
| `parametric_ops_single_qubit` | 10 | 2/10 | 2/10 | 2/10 | 2/10 | 2/10 | 4/10 | 7/10 | 2/10 | 2/10 | 4/10 | 2/10 | 0/10 | 9/10 | 2/10 | 9/10 | 2/10 | 1/10 | 9/10 | **9/10** | **9/10** | 2/10 |
| `controlled_decompositions` | 9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | **9/9** | 6/9 | 6/9 | 6/9 | 7/9 | 5/9* | 0/9 | 0/9 | 0/9 | 0/9 | 4/9 | 9/9 | **9/9** | **9/9** | **9/9** |
| `tapering` | 4 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 | 3/4 | 1/4 | 2/4 | 1/4 | 2/4 | 2/4 | 2/4 | **3/4** | **3/4** |
| `channel` | 5 | 4/5 | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 | **5/5** | 4/5 | 4/5 | 2/5 | 4/5 | 4/5 | 5/5 | 4/5 | 4/5 | 5/5 | 4/5 | 5/5 | **5/5** | 4/5 | **5/5** |
| `measures` | 3 | 1/3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | **3/3** | 1/3 | 3/3 | 0/3 | 0/3 | 0/3 | 1/3 | 1/3 | 2/3 | 1/3 | 0/3 | 1/3 | **3/3** | **3/3** | **3/3** |
| `phased_x_z_gate` | 10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 5/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | **9/10** | **9/10** | **9/10** |
| `quantum_shannon_decomposition` | 10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | **10/10** | 5/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | **10/10** | **10/10** | **10/10** |
| `xeb_fitting` | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | **2/2** | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | **2/2** | **2/2** | **2/2** |
| `route_circuit_cqc` | 3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | **3/3** | 3/3 | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 | 0/3 | 3/3** | 3/3 | 3/3 | 3/3 | **3/3** | **3/3**\*\* | **3/3** |
| **合计（微观）** | **114** | **63** | **64** | **75** | **80** | **80** | **90** | **91** | **53** | **63** | **56** | **61** | **52** | **54** | **51** | **79** | **74** | **72** | **99** | **105** | **99** | **96** |

> *注*：\* `B5_swe_agent`（30 轮）在 `controlled_decompositions` 上的 `5/9*` 存在 `1/20` 上游测试文件窥视记录（详见第 3.3 节）；\*\* `B7_claude_code_200t` 与 `B7_200t_plus_QSemCov` 在 `route_circuit_cqc` 上的 `3/3**` 来自 `B7_ROUTE_CQC_AUDIT.json` / `B7_PLUGIN_ROUTE_CQC_AUDIT.json`（仅排除经典死循环变异 `M017_CLS_LCR_L425`，全部 3 个量子变异完整通过严格评分）；† `B7_200t_plus_QSemCov` 在 `correlation` 上的 `0/7†` 系新增 `map='parallel'` 测试触发 Windows 3× 隔离复验抖动（`STATISTICAL_FLAKY`，详见第 4.6(4) 节）。
