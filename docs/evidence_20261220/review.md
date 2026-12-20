# QuProbe 投稿前审查｜将 FSE 复盘落到 TOSEM 稿件

审查对象为本地 tosem_paper 草稿及 exp2_unseen20_v2 历史封存结果。输入材料是两篇 FSE 投稿的复盘文本，未独立阅读六份原始评审。这里不更改实验记录或论文，未纳入正在补跑的开发实验。

## 1. 优先改稿的三件事

**统一效率分母。** 表 tab3_unseen20_main 的注释采用跨模块检出总数除以单模块平均成本，06_evaluation 第 13 行却将其写成每十万 token 的检出数。20 个模块 Full 总用量 2,272,336，91 × 100,000 / 2,272,336 = 4.005，按两位小数列为 4.00（直接从原值四舍五入）。80.1 不能用于这一单位。各臂重算全量总成本，说明失败任务、共享 BASE 和无法计量时的处理。全为 20 个模块且均同口径时次序不变。主表 ACH 110.5k 小于 Full 的 113.6k，删除比全部对照节省 2.0–4.3 倍的笼统说法。

**区分统计单位。** 05_setup 的 Holm-4 / Holm-10 与 06_evaluation 的 Holm-14 要逐项对到预先定义的比较族。以下 p 和区间来自封存报告，脚本独立重算原始计数，未重估区间。Full 对 NoObs 的模块级宏平均差 +8.33 个百分点，配对 bootstrap 95% 区间为 [−0.5, 18.0]，Wilcoxon p=0.085938，7 胜 12 平 1 负。变异体级微平均差 +9.65 个百分点，14 比 3，精确 McNemar p=0.0127。两者回答不同问题。同一模块的多个变异可能共享测试，不能据后者宣称跨模块稳定显著。建议替换 RQ3 的强因果结论。

**恢复 P3 与 All 的边界。** Full 的 P3 为 1/223，All 为 147/475。06_evaluation 第 15 行中转译重写 3/158 是全套件口径，QSD 的 P3 重写为 1/91。Full 和 no-EqGate 的 P3 分别只有四个模块触发。QSD 占 Full 的 187/223，去除后 Full 0/36，对照 22/49。两臂触发集合不同，不能按检查次数配对。变异检出 6 胜 5 负、p=1 并不证明没有损失。用同一批门控前候选追踪通过、被拒、修复、丢弃，再由独立评估器检查保留的检出与误报。结构契约有争议时单列，零触发注明不适用。

## 2. 直接回应最强替代解释

在 Full 和 NoObs 的 114 个量子变异体中，用模块名和变异体 ID 配对，并核对算子和行号。按两组 passing-only 的 is_line_covered 划分。

|目标行覆盖|变异体数|双方检出|仅 Full|仅 NoObs|均未检出|
|---|---:|---:|---:|---:|---:|
|两组均覆盖|100|77|8|3|12|
|仅 Full 覆盖|11|0|6|0|5|
|仅 NoObs 覆盖|0|0|0|0|0|
|均未覆盖|3|0|0|0|3|

新增检出的 14 个中有 6 个涉及额外的行覆盖，其中 5 个在 PennyLane 同一个模块。剩余 8 个双方均执行到该行。三例退化也在共同覆盖范围内。行覆盖是干预后的变量，这个分解不能识别纯断言效应。建议对共同覆盖且结果不同的 11 个实例，人工复核输入、传播到输出的差异、首个失败断言及可能的异常。记录未确认案例，避免把执行行等同于执行完整表达式。

建议写法

> Across 114 quantum-specific mutants, Full detected 91 and NoObs detected 80. Of the 14 mutants detected only by Full, six occurred on lines covered only by Full and eight on lines covered by both suites. NoObs alone detected three mutants, all on lines covered by both suites. The module-level estimate was less precise (mean difference 8.33 percentage points, 95% CI −0.5 to 18.0). These results motivate examining input selection and oracle behavior at jointly covered sites.

## 3. 冻结边界与交付

- 在开发日志中分开历史封存版本、查看失败后的提示调整和新留出集。原有 20 模块可做历史复算与开发分析。新版不能把已指导调参的模块再称为未见。实验时未注入变异体和开发时是否看过评分应分别报告。
- 已有 NoObs、额外调用、固定清单等对照。先复核共享 BASE、模型版本、实际调用和门控是否一致。当前新增提示实验两组都开观察器，不能用它回答动态观测本身是否有效。固定同一个候选集评估 EqGate 可减少额外生成成本。
- tab5 已有控制行覆盖和分支覆盖的相关分析。建议加入测试规模和成本敏感性分析，按模块重采样，区分对检出率的预测信息与干预作用。不要把 261 行视为 261 个独立项目。
- 真实缺陷按 tab6 的 44 个已合并案例为主，46 个为敏感性分析。240 秒重放为 17/44 对 13/44，4 胜 0 负，p=0.125。分别列出时间限制、有效套件分母、排除原因及独立判断记录。
- 11_data_availability 仍有匿名链接占位符，不能据此断言仓库不可达。发布前从匿名干净环境复算主表、生成图和逐例记录。区分离线重算与付费再生成。披露学校网关模型别名、异常调用及未计量成本。

## 复核入口

本目录 audit.py 使用 Python 标准库，依赖相邻 QuProbe/quantum_testgen_bench/exp2_unseen20_v2 中 runs_deepseek 以及 ablation_pure_feedback 两个原始目录。运行 python audit.py 会重建本目录两份 CSV，不请求模型，不改封存结果。module_audit.csv 给出 20 模块的检出、触发和成本，qtm_changes.csv 给出 17 个差异变异体。统计对照见同一数据目录的 UNSEEN20_15ARM_MASTER_SUMMARY.json 和 ablation_pure_feedback/PURE_FEEDBACK_ABLATION_REPORT.md。本文不等同于完整的匿名复现包。
