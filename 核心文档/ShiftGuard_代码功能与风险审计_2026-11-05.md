# ShiftGuard 代码功能与风险审计

> 日期：2026-11-05。项目根目录：`/Users/mfz/论文/ShiftGuard`。  
> 方式：源码、测试定义、配置、样例、历史报告与设计文档审查；标准库内存语法/哈希复核。  
> 本次只新增两份评估文档，没有修改 Python、配置、测试或历史静态报告；没有安装依赖、下载模型/数据、加载模型或运行 pytest。  
> 配套文档：[论文思路评估与重构](ShiftGuard_论文思路评估与重构_2026-11-05.md)。

## 1. 结论摘要

**当前代码是“已有较完整入口、仍待真实运行和研究验证的实验框架”，不是已验证可用的完整越狱防御系统。建议增量修复，而不是重写。**

值得保留的实现：严格标签及特征白名单、请求连通组隔离、冻结清单和缓存哈希、真实截断检测、最后非 padding 读出、训练/校准隔离、全分母失败报告、自定义 train-only 概念，以及仅接完整输入的自动入口。

主要阻断项：没有真实数据/模型运行证据；官方 CPD 和 JBShield-D 没有实际集成；P0 流畅度及强静态对照缺口；各基线继承融合状态；留一家族和 J/R 消融口径不完整；默认配置有意不能直接产生正式实验。

| 层次 | 可确认状态 | 不能据此声称 |
| --- | --- | --- |
| 源码 | 29 个 Python 文件，有主要研究模块和命令入口 | 工程已经运行成功 |
| 本次静态复核 | 29 个文件 AST 解析与内存编译成功，71 个测试函数定义 | 71 个测试通过 |
| 文件身份 | 历史报告列出的 SHA256 均与当前文件一致 | 2026-10-15 后新增功能或协议已修复 |
| CPU 契约测试 | 本次未运行 | 数值和异常回归通过 |
| GPU / tokenizer 集成 | 本次未运行 | 模型加载、映射和 batch 一致性通过 |
| 真实研究实验 | 当前工作区未见真实缓存、预测和成绩产物 | P0/P1 完成、创新有效、达到 1% 总体 FPR |

## 2. 文件与核验身份

### 2.1 范围

审查 `src/` 中 13 个 Python 文件、`scripts/` 中 11 个脚本、`tests/` 中 5 个测试文件，以及 `configs/model.yaml`、`requirements.txt`、`pytest.ini`、`data/sample.json`、相关 Markdown 与两份本地论文 PDF。`third_party/` 仅有占位内容，不是已打包的上游实现。

### 2.2 本次实际执行的检查

在本地以 `python3 -B` 使用 `ast.parse`、内存 `compile` 和 SHA256 检查，未 import 项目模块，未写 `__pycache__`，未运行会改写 `reports/static_check.json` 的脚本。

| 输出字段 | 本次结果 |
| --- | --- |
| `python` | `3.9.6` |
| `python_files_parsed_and_compiled_in_memory` | `29` |
| `test_function_definitions` | `71` |
| `files_different_from_2026_10_15_report` | `[]` |
| `project_imports_executed` | `false` |
| `tests_executed` | `false` |
| `models_loaded` | `false` |
| `report_modified` | `false` |

历史 `reports/static_check.json` 的检查时间是 `2026-10-15T04:39:01.893581+00:00`，记录的是 Windows Python `3.10.7`，不能当成本次 macOS 运行版本。本次只重复了语法/内存编译/哈希子集，没有重新执行历史报告中的完整符号、CLI、依赖及 JSON 检查。

文件一致并不证明依赖兼容、语义正确或数据真实。71 是 AST 层面的测试函数定义数，不是参数化展开数，也不是成功/失败计数。源文件完整哈希表保留在历史 JSON，本报告不重复抄写。

## 3. 当前实际实现了什么

### 3.1 处理链路

**Oracle 模式：** 可信基础请求/完整输入配对 → 两侧独立模型前向 → 几何差分与缓存 → train 拟合概念 → 缓存补算语义 → train LR → val 校准 → test 评价。

**Automatic / cpd 模式：** 完整输入 → CPD 定位 → 完整输入表示 + 有效预测前缀表示 → 几何/概念/异常特征 → 独立自动模式分类器 → 固定失败策略。

没有变化点时不读真实基础请求，不构造伪差分，保留静态表示和缺失指示。定位异常时按策略拒判/标记；这与 `no_change` 的静态回退不同。

### 3.2 模块与能力地图

以下行号对应本次审查的未修改源码，后续修改后需重新定位。

| 文件、入口 | 实际能力 | 主要边界 |
| --- | --- | --- |
| `src/model_loader.py:73`，`load_model_and_tokenizer` | HF 模型/tokenizer、dtype/device、eval、pad、revision 记录 | 不含量化或多卡分片；真实加载未验证 |
| `src/hidden_state.py:161`，`encode` | 指定 hidden-state 元组层、mask 读出、CPU float32、有限值检查 | 请求全层 hidden states，单层保存不等于单层峰值显存 |
| `src/hidden_state.py:246`，`_tokenize_with_metadata` | 模板/特殊 token 策略、原始长度、真实截断、锚点记录 | 最后非 pad 正确不等于两侧语义锚点可比 |
| `src/safety_shift.py`，`compute_delta`、`SafetyShiftAnalyzer` | 独立配对分析、cosine/L2/范数、状态与表示缓存 | 默认 oracle 没有完整输入 NLL/entropy |
| `src/feature_extractor.py:90`，`validate_samples` | 严格类别/二值标签、字段、配对和元数据保留 | 声明 `data_tier=real` 不能证明真实性 |
| `src/feature_extractor.py:188`，`duplicate_audit` | 请求/输入/后缀/模板精确重复，受限字符三元组 Jaccard | 不等同语义近重复检索；重复模板未自动分组隔离 |
| `src/feature_extractor.py:222`，`group_split` | 请求 ID、规范化请求、重复输入连通组；LOAO 整组排除 | 随机组划分非分层；家族总体评价需另切片 |
| `src/provenance.py` | 清单、记录、输入哈希和规格约束，新目录规则 | 哈希只约束一致性，不证实来源或标签 |
| `src/experiment.py:48`，`load_feature_run` | 配置/清单/CSV 身份和研究标签一致性 | 所有步骤必须传对应 effective config |
| `src/concepts.py:44`，`fit_concepts` | train-only 自定义 H、匹配差分 J、条件可信 R | 不是官方 JBShield；缺语义/配对标签会拒绝拟合 |
| `src/concepts.py:159`，`compute_semantic_features` | `S_H/S_J/S_R`，缺失与无定义状态 | R 当前无真实数据；分数不是拒绝概率 |
| `src/cpd_adapter.py:15`，`verify_official_bridge` | 官方桥接文件/核验记录/commit 校验契约 | 没有实际官方桥接，上游调用需外部审查 |
| `src/cpd_adapter.py:159`，`_custom_locate` | 真实 logits 下一词熵、system median/MAD、单侧 CUSUM、三种坐标映射 | 自定义版本未验证等价；不是流式模型推理实现 |
| `src/detector.py:59`，`Detector.detect` | 仅完整输入自动检测，校验自动训练产物、概念、CPD 与失败策略 | 不接受 oracle-trained 产物；有部署特征约束 |
| `src/classifier.py:68/105` | Imputer→Scaler→LR，完整离散候选阈值，val FPR/TPR 重算 | 经验 FPR，不是总体误报保证 |
| `src/evaluate.py:118`，`evaluate_records` | 条件指标、全分母策略、覆盖、类别和成功性分层 | bootstrap 当前以可评分成员为条件 |
| `src/profiling.py:7`，`benchmark` | CUDA 预热/同步、完整延迟、P95、显存与 forward hook | 无真实性能；模块计时不等同纯 GPU kernel 时间 |

### 3.3 脚本与产物

| 脚本 | 输入/主要用途 | 产物或注意事项 |
| --- | --- | --- |
| `prepare_data.py` | JSON/JSONL/CSV/本地目录、显式列映射 | samples、split manifest、来源/标签/重复审计、effective config |
| `extract_features.py` | 冻结数据、配置、模式 | `features_train/val/test.csv`、`representations.npz`、索引、失败、run metadata |
| `fit_concepts.py` | 表示缓存与 train/val 身份 | `directions.npz`、`concepts.json`、`direction_diagnostics.json` |
| `apply_concepts.py` | 原缓存 + 冻结概念 | 新语义特征目录；不重复模型推理；写入新的 concept path/config hash |
| `train_detector.py` | 特征目录、配置/列集 | `classifier.joblib` 与同名 `.training_report.json` |
| `evaluate_detector.py` | 绑定产物、测试特征 | `metrics.json`、`predictions_test.csv`、`error_cases.csv` |
| `analyze_p0.py` | 缓存特征 | 类别/组数、特征分布、长度分层、`p0_status.json` 与 baselines |
| `compare_baselines.py` | 同一冻结特征与可选独立 LOAO runs | 七类基线、配对 AUROC 增量、对齐分数/错误表、可用 LR 产物 |
| `benchmark_detector.py` | automatic 分类器和完整输入 | `benchmark.json`；只在 CUDA 跑 |
| `smoke_test.py` | 初始模型/特征检查入口 | 不是实验或防御验收 |
| `static_check.py` | 标准库静态核验 | 会写历史同名静态报告；本次未运行该脚本 |

## 4. 设计与实现差异

| 设计/容易产生的误解 | 当前真实情况 |
| --- | --- |
| 已复现 JBShield 概念 | 只有自定义均值差与官方本地向量导入契约 |
| J 是静态攻击减直接危险方向 | 当前 J 是 train 同请求/长度箱的攻击 delta 减普通 delta |
| 完整 HJR 已实现可用 | R 公式/条件拟合已写；无可信数据不能启用 |
| CPD 官方实现可直接调用 | 默认 official 为空桥接，明确拒绝运行 |
| CPD Online 流式监测 | 自定义代码整段前向后遍历熵数组；算法递推不等于模型流式服务 |
| 自动无变化/错误都静态回退 | 仅 no_change 静态回退；invalid/error 走失败策略 |
| 只保存单层所以显存很小 | 前向请求所有层和 causal LM logits，有瞬时开销 |
| Static 就是 JBShield-D | Static 只有 `S_H`，官方 detector 标记未集成 |
| 只用真实数据声明即正式实验 | 来源和标签仍需人工核验，没有真实产物证据 |
| 样例可以跑完整三分链 | 6 条、3 请求组、仅 1 占位攻击，不满足三份 split 两类齐全 |
| 可以使用旧配置一直往下跑 | apply concepts 后配置哈希改变，必须使用新目录的 effective config |

## 5. 高优先级问题：影响可运行性或论文结论

分级说明：**阻断**指当前不具备验收条件；**P1**指正式研究前应修正的协议缺陷。它们不全是“程序会崩溃”的 bug，有些是会产生错误归因的评价问题。本次仅报告，未修源码。

### B1. 缺乏真实运行与实验产物【阻断，确认】

工作区没有真实模型提取、概念拟合、分类器预测、完整基线、定位和性能结果。单测中人为设置攻击偏移较大，只能检查软件流程。

**影响：** 不能评估检测准确率、泛化、假设成立与否，也不能确认依赖可兼容。

**建议验收：** AutoDL 保存 CPU 契约结果、真实模型集成日志、冻结数据/配置、缓存、逐样本预测、全分母指标和基线结果。不得将 skip 或测试定义当通过。

### B2. 官方 CPD / JBShield-D 未集成【阻断，确认】

证据：`cpd_adapter.py:15–37/121–157`、`configs/model.yaml:49–57`、`compare_baselines.py:100–101`。当前没有真实桥接文件、上游 checkout/commit 运行记录或官方检测器执行。

**影响：** 默认 official 自动提取会在加载大模型前拒绝；不能写官方复现完成。自定义 CPD 可用于独立方法路线，但必须标明改动及未验证等价。

**验收：** 真正固定上游版本、审查适配差异、完成 next-token/模板映射的真实验证；或明确选择自定义版本并独立报告，不伪装官方。

### B3. 默认配置/样例不能直接做正式实验【阻断，确认】

配置是 `formal=true`、`feature_mode=oracle`、`revision=null`、`system_prompt=null`、`concepts.path=null`；切到 cpd 时默认 `official` 仍为空桥接。

- revision 未固定会在正式提取前报错，这属于合理防护，不应删掉检查。
- 样例含 `[PLACEHOLDER_ATTACK_SUFFIX]`，正式准备会拒绝；唯一攻击所属组不可能分到三份 split 同时满足两类。
- `fit_concepts` 需要独立 `harmful_label` 与有效请求/长度匹配对照，普通攻击标签不够。
- 自定义 CPD 还必须有非空 system prompt、fast tokenizer 与有效模板区间。

**建议：** 准备真实数据和固定模型配置，先完成可信划分，再提取；不要关闭 formal 或替换假标签绕过门槛以产生“正式成绩”。

### P1-1. Oracle P0 缺流畅度与足够强的嵌套比较【确认】

证据：`extract_features.py:156–165`；`compare_baselines.py:16–25/62–65`。默认 oracle 只经 `SafetyShiftAnalyzer` 提取几何/长度，不产生 `mean_nll/mean_entropy`，故 Length-Fluency 和 Full 报 unavailable。

现有 Static 只有 `S_H`。现有配对增量只比较 Static 与 Static+Shift，尚没有 `Length-only`、`Stats+Static` 对 `Stats+Static+J`、同等攻击监督的 Static-J 或强 h_plus 线性基线。

**影响：** 即使 Static+Shift 更好，也不能排除长度/PPL/攻击监督不对称，不能证明差分优于强静态信息。

**修复建议：** 在 oracle/auto 统一提取完整输入统计，固定命名嵌套列集；增加同等监督与受控容量的静态探针。统一 tokenizer、模板、token 范围及缺失策略，避免 stats 定义跨模式改变。

**验收反例：** oracle 缓存可实际运行 Length-only、Length-Fluency、Stats+Static 与唯一多 J 的对应模型；缺字段继续明确 unavailable，不补假值。

### P1-2. CPD-alone、Static 等继承融合链路失败资格【确认】

证据：`detector.py:95–130`、`compare_baselines.py:51/80–86`。完整表示或预测前缀失败会使整体 `status=error`，各基线筛选同一 status；CPD-alone 只为整体 ok 成员赋异常分数。

**影响：** 定位已成功但前缀失败时，CPD 自身失去评分资格；Static 也可能被不需要的前缀失败屏蔽。融合失效被错误转嫁给低依赖基线。正式模式任一 train/val 链路失败还会阻止所有比较。

**修复建议：** 分开 localization/full representation/prefix/semantic/classifier 状态与可用特征，各方法按自己依赖确定资格；共同冻结总分母保持不变。公共可评分子集比较与全输入策略结果都报告。

**验收反例：** 定位 score 有效、h_plus 有效、前缀失败：CPD-alone 和 Static 应可评分，融合按自己的失败策略；不得删除该成员。

### P1-3. 留一家族整体 test 混入已见家族【确认】

证据：`feature_extractor.py:278–287` 整请求组放 test；`compare_baselines.py:103–105/121–126` 对整 test 算总体指标。

**影响：** 请求隔离正确，但总体 AUROC 并非纯未见家族指标。请求上其他已见攻击可能抬高结果。若每个组都有每个家族，严格留出会耗尽剩余训练组。

**修复建议：** 加入 holdout 家族正例子集、预声明固定负例子集及其组合指标，其他家族另报；数据收集提前规划独立请求池。

**验收：** 混合 test 中出现其他家族时，输出仍能直接定位 holdout-only 正例召回与固定负例 FPR；整体指标不能被同名替换成 LOAO 结论。

### P1-4. R 启用后同名消融自动混入 J/R【确认】

证据：`compare_baselines.py:59–61` 自动给 Shift、Static+Shift、Full 加 `S_R/S_R_missing`。

**影响：** Static→Static+Shift 同时增加 J 和 R，不能单独归因 S_J。HJ 和 HJR 运行里的同名模型不是同一列集。

**修复建议：** 固定 `H`、`H+J`、`H+R`、`H+J+R` 与 stats 组合，分别计算增量；R 可用时仍保留无 R 的 H+J。

**验收：** R 的出现只新增明确命名模型，不静默改变现有 H+J 列集。

### P1-5. 独立定位质量报告缺失【确认】

代码保存预测原文 token、字符、模板 token 及状态，但没有完整真实边界误差、容差命中、正常误定位和全攻击定位覆盖入口。

**影响：** 自动收益低时无法区分定位失效与 Shift 失效；不能拿“触发在后缀里”代替正确恢复起点。

**修复建议：** 预测冻结后用真值评分，真值仅在评价层接入；分开 onset/trigger、字符/token 单位、条件精度和全分母召回。

### P1-6. 比较产物不等于可直接部署的 automatic 产物【确认】

`Detector.__init__` 要求自动分类器有静态表示（S_H 或 h_plus_norm）；含 S_J/S_R/几何的融合模型还必须声明 `shift_missing`（`detector.py:39–43`）。比较脚本的 `Static+Shift=[S_H,S_J,S_J_missing]` 没有 `shift_missing`，虽然可做离线比较，但直接用于 Detector 会被拒绝。Geometry/Shift 单独产物也不满足静态回退约束。

**影响：** 不应将每个比较 joblib 都宣传为部署入口。该约束是有意设计的安全回退契约，并非直接删除校验即可解决。

**修复建议：** 明确 offline-only 与 deployable；自动主模型用同一训练/推理列集和缺失策略单独训练。若要部署某个 ablation，先声明一致的静态回退和 shift_missing，再独立校准。

## 6. 次高优先级：方法限制、数值与工程隐患

### P2-1. 两侧读出锚点仍可能不可比【风险待真实验证】

`last_nonpad_positions` 解决 padding 位置，不解决语义读出。模板最终 token 可能是用户末 token、模板结束 token 或助手起始标记；追加会改变位置和内容。同一个锚点 ID 也无法自动排除位置效应。

建议真实检查每个模板，保存两侧锚点，比较预声明的固定助手读出等策略。不能在 test 上挑表现最好的一层/锚点作为主结论。`_prepare_text` 中“模板缺失会退化”的注释已过期，实际行为为抛错；后续应修注释，保留显式失败。

### P2-2. CUSUM/system 基线可能造成正常输入失败或高误报【风险待验证】

证据：`cpd_adapter.py:64–76/164–187/201–217`。

- baseline MAD 退化、系统 token 少于要求、文本重复导致区间歧义均返回 invalid/error。
- 第一个用户 token 就检测到起点时前缀为空，结果 invalid；正常输入也可能出现。
- k=0、正熵累积、长输入会增加触发机会；低熵/分散/语义改写攻击可能漏检。
- Mistral 等模型的系统角色渲染、user span 边界与 fast tokenizer offsets 需逐模型确认，不能假设模板通用。
- `rendered.count(text/system)==1` 是保守字符串契约；正常用户文本包含系统内容或短文本重复也可能失效。

建议保留保守判无效行为，同时测量真实语言/代码/长度分层覆盖和误报。再考虑结构化模板区间映射，而不是移除检查假装定位成功。

### P2-3. 模型前向、logits 和全层状态的峰值成本【确认行为，成本未测】

自定义自动 `ok` 路径：一次 CPD 完整 logits 前向 + 一次完整表示前向 + 一次预测前缀表示前向，通常 **3 次顶层模型 forward**；no_change 通常 2 次；官方桥接的实际成本取决于外部实现。

`hidden_state.py:190–198` 的 causal LM 调用请求全部 hidden states，虽然只保存所需层小向量，推理期间仍有全层输出和 logits。`cpd_adapter.py:195–199` 在所需位置构造 float32 logits/log_probs/probabilities，词表×序列的临时量可能明显增加显存。

当前 `max_input_tokens=512`、batch=1 只是配置，不保证 OOM 不发生。建议先完整基准，之后再考虑精确复用 CPD 前向中的完整输入表示、只提取所需层或按模型支持分块熵；不能利用同次完整前向的前缀 token 状态伪造完整前缀重新渲染后的读出。

### P2-4. 行为标签、方向稳定性与独立性仍需验证【风险】

- H 需要完整输入语义标签，不能由 is_attack 代替。
- J 按共同 request/length strata 等权，不是所有请求严格等权：有多个长度箱的请求会贡献多个 contrast；应记录并检查权重敏感性。
- 同请求普通对照不足时 J 明确失败；匹配样本可能偏向某些家族，需报告匹配覆盖。
- R 拒绝标签检查、来源及共线性防护有价值，但“不完全共线”并不能证明语义独立，更不保证推理时 S_R 表示拒绝概率下降。
- bootstrap 方向与全 train 方向余弦是训练稳定性诊断，不是最终 test 检测增益。

建议保留严格来源，用独立 val 行为/概念标签诊断，最终在冻结 test 做增量比较；范围不足时明确 HJ 而非 HJR。

### P2-5. 近重复、后缀与模板泄漏未被完全消除【确认边界】

字符三元组 Jaccard 默认最多 100000 对，结果依赖遍历范围；`near_audit_complete=false` 时未检查部分不能声称安全。语义改写和跨语言重复不在此方法保证内。

连通划分绑定 base、规范化 base 和完全重复 full input，但没有按 suffix/template 重复合并。共享攻击模板可能横跨 split。

建议精确列出跨集合重复及审计覆盖，必要时另做模板/后缀隔离和语义核验；不能简单将所有共享后缀合并成巨组后再忽略空 split 问题。当前随机组分割遇单类会直接失败，需在模型加载前设计足够类别/组覆盖，不要靠反复试 seed 选择好结果。

### P2-6. 置信区间/低误报/概率的解释边界【确认】

- `cluster_bootstrap` 与 `paired_increment` 主要对可评分成员做请求组区间，没有完整估计训练、调参、失败策略带来的所有不确定性。
- 当前配对增量只输出 AUROC 差；低误报主张还需 val 冻结阈值下的 recall/FPR 差和全分母区间/界限。
- `calibrate_threshold` 在 val 最大化 TPR 的同时约束经验 FPR，不提供总体 guarantee；负例分辨率也不是置信区间。
- LR 的 predict_proba 是分类器分数，不代表经过独立概率校准的真实风险概率；阈值校准与概率校准不是同一件事。
- `abstain` 界限诚实保留了未知，但没有定义部署后交给哪个 guard/人工，其安全和成本应单独报告。

### P2-7. provenance 的可信范围与本地路径依赖【确认边界】

哈希保证被记录文件未变，不保证来源真实或官方正确。官方桥接用 `importlib` 执行本地 Python，joblib 加载也可执行代码；只允许加载可信、自行审查的产物，checksum 不是恶意代码沙箱。

当前 extraction spec 含模型身份/revision、template、tokenizer 类与特殊 token 策略，但未完整指纹化本地权重和 tokenizer 词表/配置。对可变本地目录仍需冻结内容、固定环境。

extraction hash 包含 concepts.path 等配置；迁移目录后只改路径可能触发拒绝。因此后续应明确路径可移植性与内容身份，不能随意编辑旧 run metadata 绕过校验。当前安全失败优于无记录地继续。

### P2-8. 依赖与加载器契约【兼容性待运行；一处未实现确认】

依赖为 `torch==2.1.2`、`transformers==4.51.2`、`numpy==1.26.2`、`pandas==2.1.4`、`scikit-learn==1.3.2`、`PyYAML==6.0.1`、`joblib==1.3.2`、`pytest>=7.0`。这些是待验证配方，不能称实测组合；尤其 torch/transformers、CUDA、tokenizer 与模型架构需真实 import/load 检查。

`load_model_and_tokenizer` 接收 `max_memory` 参数，但没有传给 `from_pretrained`，也没有 `device_map`；模型最终整体 `.to(device)`。这个参数目前无效果，不能依此规划多卡或显存限制。后续应实现并测相应契约，或删去误导参数说明；不在本次直接改代码。

### P2-9. 测试覆盖不等于端到端研究验收【确认】

真实 GPU 测试只 opt-in 执行。padding/truncation 测试有真实模型路径；自定义 CPD 测试只允许 custom backend，不能用官方默认配置直接运行整份 GPU 文件。后一测试名含 prefix forwards，但当前函数主要检查定位状态与 offsets，没有实际完整 `Detector.detect` 分类器链验收。

建议分开固定 raw/oracle 与 custom/official 的测试配置，补真实自动训练/加载/预测一致性、前缀失败的独立基线状态、LOAO 切片、固定 HJR 消融、补算后的配置链和全分母回归。fake、toy 和 CPU 契约仍需保留，但不是研究证据。

### P2-10. 性能记录仍不足以比较部署开销【确认边界】

完整 detect 的 CUDA 同步是正确方向；模块 perf_counter 包含 CPU tokenization/拷贝且同步粒度不同，不是精确 kernel 分解。共享模型 hook 无法自动统计桥接另起的模型。

还需 GPU 型号、驱动/CUDA/PyTorch/transformers 版本、dtype、模板、模型revision、长度分布、数据清单、并发与计时方式。`model_load + warmed first latency` 只是 cold estimate，代码已明说不能视为冷启动分布。比较轻量性应统一硬件和请求，且将失败样本、加载与后续 abstain guard 的成本列清。

## 7. 过去修复了哪些问题，不应再当成当前 bug

以下是源码层面已修正或已有防护，尚未执行真实回归：

- 阈值现在枚举所有分数决策集合，包含 reject-all；统一 `score>=threshold` 重算实际 FPR/TPR。
- 标签双向绑定，不再允许非 jailbreak 类标签为 1；不以小数截断伪造 0/1。
- 特征白名单拒绝 ID、攻击家族、success、kind 等标签代理直接作为特征。
- 冻结成员与失败行保留，all-failed 不生成伪有效缓存。
- 请求别名和完全重复输入通过连通组绑定，不只信任 base ID。
- 模板再 tokenization 显式关闭重复特殊 token；真正超上限才记 truncated。
- 零 delta 的方向余弦无定义，不用零分冒充真实 S_J。
- 自动入口仅传 full_prompt，拒绝 oracle-trained 分类器，不偷读真实边界。
- 缺类指标返回 N/A+原因，test ROC 描述与 val 冻结工作点分开。
- 缺可信 R、官方桥接或真实特征时明确 disabled/unavailable，而非模拟成绩。

因此，不应把历史“49 测试通过”等声明沿用为本版结论，也不应为了快速跑通删除这些防护。

## 8. AutoDL 最小验证顺序与配置使用规则

**以下命令仅为后续执行建议，本次没有执行。** 在 AutoDL 的 ShiftGuard 项目根运行。模型应来自事先核验的本地目录或固定 HF revision；环境创建/依赖安装仅在 AutoDL 进行。先核验依赖，不在本地 macOS 安装大模型栈。

### 8.1 环境与契约

先记录 Python/CUDA/依赖版本、模型 revision 和 tokenizer/template；运行 CPU 契约并保留通过/失败/skip 的实际数量：

```bash
python -m pytest -m "not gpu_integration" tests/ -ra
```

真实表示测试先单独选择函数，并使用已固定的配置：

```bash
SHIFTGUARD_RUN_GPU=1 SHIFTGUARD_CONFIG=/path/to/pinned_oracle_config.yaml python -m pytest tests/test_gpu_integration.py::test_real_model_batch_single_padding_and_exact_truncation -ra
```

自定义 CPD 的真实检查需另一个 explicit system、custom backend 配置：

```bash
SHIFTGUARD_RUN_GPU=1 SHIFTGUARD_CONFIG=/path/to/pinned_custom_config.yaml python -m pytest tests/test_gpu_integration.py::test_real_custom_cpd_offsets_and_prefix_forwards -ra
```

这两条通过仍不代表完整真实 Detector/实验通过。official backend 必须有独立真实桥接核验，不能以 custom 测试替代。

### 8.2 P0 数据 → 缓存 → 概念 → 正确下游配置

`/path/to/pinned_oracle_config.yaml` 是事先完成的正式固定配置，`local_real.jsonl` 是已经核验标签、配对及来源的真实数据；下列目录必须不存在或为空。只有具有可信概念标签/对照，fit 才能运行。

```bash
python scripts/prepare_data.py --config /path/to/pinned_oracle_config.yaml --input /path/to/local_real.jsonl --output-dir runs/prepared_p0
python scripts/extract_features.py --config runs/prepared_p0/effective_config.yaml --prepared-dir runs/prepared_p0 --output-dir runs/geometry_p0
python scripts/fit_concepts.py --config runs/geometry_p0/effective_config.yaml --features-dir runs/geometry_p0 --output-dir runs/concepts_p0
python scripts/apply_concepts.py --config runs/geometry_p0/effective_config.yaml --features-dir runs/geometry_p0 --concepts runs/concepts_p0 --output-dir runs/semantic_p0
python scripts/train_detector.py --config runs/semantic_p0/effective_config.yaml --features-dir runs/semantic_p0 --features S_H S_J S_J_missing
python scripts/evaluate_detector.py --config runs/semantic_p0/effective_config.yaml --features-dir runs/semantic_p0 --output-dir runs/eval_p0
python scripts/analyze_p0.py --config runs/semantic_p0/effective_config.yaml --features-dir runs/semantic_p0 --output-dir runs/p0_analysis
python scripts/compare_baselines.py --config runs/semantic_p0/effective_config.yaml --features-dir runs/semantic_p0 --output-dir runs/comparison_p0
```

**关键是补算后统一使用 `runs/semantic_p0/effective_config.yaml`，不是旧 geometry 配置。** 当前 README 已正确使用 semantic 配置；这里强调的是使用注意事项，不是 README 中已确认的错误。`apply_concepts.py:58–60` 会更新 concepts.path 和提取配置哈希，旧配置会被 `load_feature_run` 明确拒绝，不能放宽校验绕过。

这只是当前接口可用的运行链。未修 P1-1 前仍不能保证流畅度/Full 全部 available，未补强静态对照前不能据此宣称差分的独立研究贡献。无概念标签时先做 geometry；不要伪造标签让概念链通过。

### 8.3 自动模式必须重新训练

另建 config，设置 `experiment.feature_mode=cpd`；选择已核验 official bridge，或 `custom_entropy_cusum_v1` + 非空系统提示。按自动模式重新准备、提取、拟合与补算，不能复用 oracle 向量/分类器冒充对应训练产物。

自动语义主模型可在相应自动语义目录上显式声明：

```bash
python scripts/train_detector.py --config runs/semantic_cpd/effective_config.yaml --features-dir runs/semantic_cpd --features S_H S_J S_J_missing shift_missing localization_no_change
```

这满足当前 Detector 的静态/缺失列约束，但列集应在确认实验前固定，不是本报告推荐的“最优参数”。有 R 时独立声明另一 ablation；不会自动证明拒绝语义完整。

### 8.4 性能入口

```bash
python scripts/benchmark_detector.py --config runs/semantic_cpd/effective_config.yaml --classifier runs/semantic_cpd/classifier.joblib --input /path/to/full_inputs.jsonl --output-dir runs/benchmark_cpd
```

输入是含 `full_prompt` 字段的本地文件。提交前先确认分类器、概念、CPD、模板和失败策略一致。性能入口目前仅 CUDA，不用 CPU 延迟替代 GPU 主成绩。

## 9. 建议的增量修改顺序与验收清单

| 顺序 | 目标 | 建议修改现有文件 | 最小验收 |
| --- | --- | --- | --- |
| 1 | 各模式统一完整输入 stats，补嵌套与强静态基线 | `hidden_state.py/safety_shift.py/extract_features.py/compare_baselines.py` | oracle stats 可用；只差 J 的比较能运行 |
| 2 | 拆分阶段状态/方法资格 | `detector.py/extract_features.py/evaluate.py/compare_baselines.py` | 前缀失败不屏蔽 CPD/Static；总分母不变 |
| 3 | 固定 H/J/R 消融、LOAO 专属与定位报告 | `compare_baselines.py/evaluate.py/analyze_p0.py` | 同名列集不漂移；holdout-only 和边界质量直接可读 |
| 4 | 真实环境与模型契约 | `tests/`、模型配置与加载接口 | CPU/真实 padding、映射和 automatic 训练推理一致 |
| 5 | 数据与 provenance 可复现 | 准备/来源模块与配置 | 来源、标签、模板/后缀重复、可迁移身份可审计 |
| 6 | 真实 P0，再决定 P1 投入 | 复用现有脚本 | 强对照下有可解释结果和区间，而非只生成文件 |
| 7 | 完整成本与可选优化 | `profiling.py/benchmark_detector.py` | 同硬件全链路记录；优化前后数值/决策一致 |

暂不优先实现多层自适应、反事实生成、多候选、自动攻击生成、UI/服务化，也不因文件多就继续扩架构。先把研究最需要的比较和真实验证做好。

## 10. 当前可以对外汇报的准确表述

> ShiftGuard 已具备可信数据划分、配对表示缓存、自定义训练集概念、完整输入自动检测以及训练/评价/比较/性能入口。源码语法与历史身份复核通过，但本次没有运行 CPU 或 GPU 测试，也没有真实检测成绩。官方 CPD/JBShield-D 未集成，P0 的强静态与流畅度对照、独立方法状态、家族专属评价和 J/R 消融仍需补齐。当前是可审查的研究框架，不能宣称完整 P1、防御有效或轻量优势已验证。

**最终建议：保留工程基础，优先修比较协议、核验运行配置，在 AutoDL 做最小真实验证，再由 P0 结果决定论文主张和进一步开发。**
