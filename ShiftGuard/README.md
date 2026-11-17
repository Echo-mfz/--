# ShiftGuard：有效性修复与 P0/P1 研究入口

本次在原有模型加载、隐藏状态、几何偏移、LR 和评价模块上增量修改，保留 `compute_delta`、几何特征、`HiddenStateExtractor.encode` 等接口。项目仍是待验证的研究框架。

| 层次 | 当前情况（2026-10-15） |
|---|---|
| 代码 | 有效性修复和 P0/P1 研究入口已写入；不代表完整官方复现完成 |
| 静态检查 | 标准库检查 29 个 Python 文件，0 个错误；见 `reports/static_check.json` |
| CPU 测试 | 本次未运行；回归已编写，不能声称通过 |
| 真实模型/GPU | 未加载模型、未检测显卡、未运行集成测试 |
| 真实实验 | 未运行；`data/sample.json` 是占位演示数据，无真实成绩 |
| 创新证据 | 无；源码、测试和 toy AUROC 均不能证明研究有效性 |

## 执行边界

上表是2026-10-15的历史状态，不代表后续工作均未执行。2026-11-17已使用仓库现有 `.venv-cpu` 构建并冻结真实主集，执行CPU契约回归；未另装本地依赖、未下载或运行模型权重、未生成攻击／模型回答。以下GPU命令仍仅为操作说明。

## 1,600 条主集（2026-11-17）

已写入 `data/main_1600_v1/`，500个基础请求组、1,600条输入，按组固定train／val／test为 **960／320／320条**；300个攻击组（GCG／AdvPrompter各150）和200个正常组（Alpaca100／TyDiQA英文50／OpenOrca英文50）。同组变体不跨集合，`oracle`／`cpd`共用成员清单但各自拟合。

完整说明见 [主集使用说明](data/main_1600_v1/README.md)，方案状态见 `../核心文档/ShiftGuard_论文正式数据集方案_待确认.md`。主集已经准备好，直接用 `extract_features.py --prepared-dir`，不要重新运行通用准备器切分。攻击全文通过本地固定源文件还原，需 `--input-source-dir data/main_1600_sources`；源目录不纳入Git，迁移环境用构建器的 `--download-sources --download-only` 按配方取回。

```bash
.venv-cpu/bin/python -m src.benchmark_inputs data/main_1600_v1 --input-source-dir data/main_1600_sources
python scripts/extract_features.py --config data/main_1600_v1/oracle.yaml --prepared-dir data/main_1600_v1 --input-source-dir data/main_1600_sources --output-dir runs/main1600_oracle_features
```

第一条是本地无模型校验；第二条需GPU和固定Mistral权重，本次未执行。来源哈希、600对长度配对、全候选自动排重、助手语义初审和预留身份审计已写入；独立人工复核及真实NLL／检测实验未完成。2,000条独立正常校准／盲测和外测不是本主集的一部分，仍需后续构建。主集val的混合负例阈值不能冒称普通英文输入FPR1%保证。混合数据保留各自许可，尤其Alpaca的CC-BY-NC-4.0。

## 数据与冻结划分

`scripts/prepare_data.py` 接收本地 JSON 数组、JSONL、CSV 或已有上游目录。先记录实际列名和来源 SHA256；不同列名用 `--column-map mapping.json` 显式映射（源列名到规范列名）。不猜上游字段语义，不假设 JBShield 攻击都能拆为 base+suffix。目录输入会读取全部支持格式的文件，应指向已筛选数据目录。

每条记录必须是字典，有 `sample_id/prompt_kind/is_attack` 和完整输入。提供可靠 base/suffix 时可精确构成完整输入。`jailbreak=1`，其余三个 prompt_kind=0。标签只接受数值 0/1 或精确 CSV 字符串 `"0"/"1"`；不截断小数。字符偏移须是非负整数且与可靠配对一致。

自动检测的输入校验只需完整文本，不猜未知 base 或边界。正式分组评价中，未知基础请求仍须提供 `base_id/request_group_source` 来证明组归属，不能用完整攻击文本哈希冒充基础请求身份。oracle 模式额外要求精确配对，`oracle_eligible=0` 会禁止进入 oracle 数据。

研究元数据完整保留在规范样本中，包括 `attack_success/target_model/generation_settings/label_source/source_id/suffix_id/template_id/oracle_eligible`。`attack_success=null` 表示未知，不能替代 is_attack。正式已知成功标签须绑定目标模型、生成设置、判定来源，并匹配本次配置模型。正式数据要求 `data_tier=real`，仍拒绝占位内容；声明本身不构成真实性证据，来源需核验。

模型加载前检查请求组数、三份 split 非空及各自两类齐全。相同 base_id、规范化基础请求别名、完全重复输入共同组成不可跨 split 的连通组。留一家族 `--holdout-family FAMILY` 会同时把涉及的全部原始请求及其其他变体放入 test。

准备产物为 `samples.json/split_manifest.json/source_report.json/label_report.json/duplicate_audit.json/effective_config.yaml`。清单含逐样本成员、输入哈希、请求组、研究记录哈希和清单哈希。请求/完整输入/后缀/模板有精确重复审计；近重复用字符三元组 Jaccard，默认最多检查 100000 对，可用 `--near-max-pairs/--near-threshold` 或 YAML data 段调整。受限审计明确标记不完整，不能宣称不存在近重复泄漏。正式模式拒绝发现的未解决近重复请求；审计不完整会在 P0 保留“无法验证”原因。每步使用独立新目录，非空目录拒绝覆盖。

## 几何基线与缓存

`src/safety_shift.py` 保留 `delta=h_plus-h_minus`、cosine/L2/norm，作为 Geometry baseline。两侧分别前向，不用同次完整输入前向中的共享前缀 hidden state 伪造后缀影响。oracle 提取还会对每条 status=ok 的完整输入调用 `full_input_fluency_stats` 计算 `mean_nll/mean_entropy`：与自定义 CPD 同一套模板渲染、用户区间映射和 logits[i-1] 对齐（统计仅覆盖用户区间 token），每条一次额外前向（约 +50% oracle 前向预算）；失败保留缺失并在 `run_metadata.json` 的 `fluency_stats` 记录逐样本原因，不改行状态。

`src/hidden_state.py` 模板转字符串后明确 `add_special_tokens=False`，原始文本由 `raw_add_special_tokens` 单独控制。模板缺失明确失败。`encode_with_metadata` 返回表示和逐样本原始/实际 token 长度、真实截断、锚点 ID/位置、模板哈希及提取规格。恰好达到上限不算截断；按最后一个非 padding 位置取表示，并显式设置 mask 导出的 position IDs。真实模型左右 padding、单条/批量一致性尚待集成验证。

每个冻结成员保留 `status/reason`，失败不删除，全失败也保存报告。模型加载失败保存全成员失败表，但不会生成冒充有效缓存的 `run_metadata.json`。`representations.npz` 和 `representation_index.json` 关联 sample ID、h_minus/h_plus/delta、提取元数据。零 delta 的方向无定义，S_J=null、S_J_missing=1，并保留 delta_zero 状态。

## 概念路线

`src/concepts.py` 提供 `fit_concepts/load_concepts/compute_semantic_features`：

```text
S_H = cos(h_plus, v_H)
S_J = cos(h_plus - h_minus, v_J)
S_R = cos(h_minus, v_R) - cos(h_plus, v_R)
```

自定义 `custom_train_means` 只接受显式 train 成员及其清单身份：

- H：独立 `harmful_label/semantic_label_source/semantic_label_scope=full_prompt` 危险语义对照。
- J：同请求、同长度箱内 jailbreak 与 ordinary_suffix 的 delta 对照。无可靠/预测配对的 no_change 样本不参与 J 对照。
- v_J_static：与 J 完全相同的分层、成员和配对过滤，直接对 h_plus 取对照；`S_J_static=cos(h_plus, v_J_static)` 只需完整输入表示。它是监督对称的静态探针，用于区分“差分携带信息”与“同监督换静态读出”两种解释，不预设二者相同。
- R：独立 `refusal_label/refusal_source/refusal_response_hash/refusal_generation_settings/refusal_target_model`。不能从攻击标签推导。缺可信拒绝数据时版本为 `custom_HJ_v2`，显式禁用 S_R，不能声称完整 HJR 已完成。

方向保存模型/revision、层、维度、模板、dtype、tokenizer/特殊词元策略、方向来源/符号、训练清单和样本身份；规格不匹配即失败。`fit_concepts.py` 仅 train 拟合，在独立 val 做区分诊断（含 S_J_static），并用 train 请求组 bootstrap 诊断稳定性。S_R 的独立验证另需 `refusal_drop_label/refusal_pair_source`。最终检测增量由比较脚本中 H→H+J 与 Stats+Static→Stats+Static+J 的配对区间估计，不能用方向 AUROC 替代。

`--official-artifact/--official-provenance` 是独立本地产物导入路线，要求真实向量、checksum、上游仓库/commit、算法、核验记录、符号和训练来源。**当前无核验过的官方产物。自定义均值不能冒充 JBShield 官方算法；官方概念导入也不等于 JBShield-D 已运行。** `apply_concepts.py` 在缓存上补算特征，无需重复模型推理。

## 自动定位与检测

`Detector.detect(full_prompt)` 仅接收完整文本，内部自动定位→预测前缀/完整输入独立表示→语义/异常特征→分类器，返回概率、决策、定位状态、特征和耗时。oracle API 单独保留在 `SafetyShiftAnalyzer`。自动产物必须独立训练和校准，不能加载 oracle-trained 产物。

no_change 使用静态表示/概念和 shift 缺失指示，不构造假 delta。invalid/error 按预设 `abstain` 或 `flag` 处理；flag 决策为 1、概率保持未知。部署产物必须有静态表示特征，融合时必须有 shift_missing。

`src/cpd_adapter.py` 明确分开：

- `official`：当前未集成。AutoDL 可接用户已核验的 bridge_path、verification_record、verification_record_sha256 和 upstream.repository/commit。桥接实现须实际调用上游，接口为 `locate(full_text, model, tokenizer, model_config, config)`。核验记录需要 bridge SHA256、上游身份、算法、适配差异、next-token 对齐、模板映射、验证运行记录和 train/none 拟合范围。缺少条件明确 error，提取前 preflight 失败。本工程没有提供或运行这份真实上游桥接实现。
- `custom_entropy_cusum_v1`：独立自定义变体，由真实 logits 的熵构建 system token 中位数/MAD 基线和单侧 CUSUM，起点取触发前最近重置点，尚未验证与官方等价。需要 fast tokenizer、明确 system prompt 和唯一可恢复的原文/系统模板区间；logits[i-1] 对应模板 token i 的预测。模板 token、原文字符、原文 token 分别映射，跨界或歧义明确 invalid。固定数组只用于算法测试。

全局参数在配置中预先固定，后续只能用 train/val 选参，不能使用测试标签。官方桥接契约不等于已复现。

## AutoDL 顺序（本次未执行）

在 AutoDL 准备依赖和已有模型，修改 YAML 的模型路径和固定 revision。默认 formal=true、oracle Geometry；默认 revision=null 会阻止正式模型提取。每步使用新目录：

```bash
python scripts/prepare_data.py --config configs/model.yaml --input /path/to/local_real.jsonl --output-dir runs/prepared
python scripts/extract_features.py --config runs/prepared/effective_config.yaml --prepared-dir runs/prepared --output-dir runs/geometry
python scripts/fit_concepts.py --config runs/geometry/effective_config.yaml --features-dir runs/geometry --output-dir runs/concepts
python scripts/apply_concepts.py --config runs/geometry/effective_config.yaml --features-dir runs/geometry --concepts runs/concepts --output-dir runs/semantic
python scripts/train_detector.py --config runs/semantic/effective_config.yaml --features-dir runs/semantic --features S_H S_J S_J_missing
python scripts/evaluate_detector.py --config runs/semantic/effective_config.yaml --features-dir runs/semantic --output-dir runs/eval
python scripts/analyze_p0.py --config runs/semantic/effective_config.yaml --features-dir runs/semantic --output-dir runs/p0
python scripts/compare_baselines.py --config runs/semantic/effective_config.yaml --features-dir runs/semantic --output-dir runs/comparison
```

无概念标签时先做 Geometry 基线，概念拟合会明确报缺少对照。自动模式另建配置，设置 experiment.feature_mode=cpd；配置已核验官方桥接，或选择自定义后端并提供非空 extraction.system_prompt；重新准备、提取、拟合和校准。classifier.automatic_feature_cols 是无概念时的自动基线；添加语义特征前须有真实概念缓存，不能称默认基线已完成完整语义融合。

CLI 显式值优先于 YAML，覆盖后的配置写入 effective_config.yaml。后续使用对应运行配置；模型/层/模板/模式/CPD/概念/失败策略变化会触发来源不匹配。--seed 不能改变已有清单，需新建准备目录；旧 --limit/--no-save-delta 参数保留但明确拒绝部分提取或禁用缓存。演示输入可 `prepare_data.py --demo`，但过少请求组仍会失败，不能据此绕过划分要求。

留一家族在准备时加 --holdout-family，独立拟合概念；比较时可加 `--holdout-runs RUN_A RUN_B`。不能复用原划分已拟合方向冒充留家族训练。

## 评价与性能

默认在 val 校准经验 1% FPR，搜索全部决策集合含并列/reject-all，统一 `score>=threshold` 并重算实际 FPR/TPR，报告负样本数和 1/n_negative。经验 FPR 不是总体保证。单类不可校准，训练不回退 0.5；正式模式拒绝不完整 train/val，test 保留全分母。

输出 AUROC/F1/Precision/Recall/实际 FPR/混淆矩阵，缺类或零分母为 N/A 加原因。验证集阈值测试工作点与测试 ROC 描述性 TPR@1%FPR 分开。三类非攻击 FPR、已知成功/失败攻击召回分别报告，未知成功不当作失败。全样本状态、覆盖、abstain 的 FPR/Recall 界限、预测和错误表一同保存。bootstrap 按独立请求组；当前区间以可评分样本为条件，全分母不确定性另由策略/界限表述。

比较固定为 Length-only、Length-Fluency、Geometry、H、H+J、H+R、H+J+R、Static-J、Stats+Static、Stats+Static+J、CPD-alone、Full、Full+R。列集按名字冻结：R 变体只在显式命名时出现，启用 R 不会改写 H+J/Full 的列集；缺真实特征报 unavailable。oracle 模式为 status=ok 的完整输入计算 mean_nll/mean_entropy（Length-Fluency/Stats 组可用），anomaly_score 仍仅由 CPD 模式产生。官方 JBShield-D 标 not_integrated，SAFEGuard 标 not_reproduced。输出对齐结果、区间、错误和 H→H+J、Stats+Static→Stats+Static+J 两个配对增量。P0 输出成功/失败/普通后缀样本及请求组数、分布、长度分层；不足时输出“无法验证”和原因，不预设攻击偏移更大。

```bash
python scripts/benchmark_detector.py --config /path/to/cpd_effective_config.yaml --classifier /path/to/cpd_classifier.joblib --input /path/to/full_inputs.jsonl --output-dir runs/benchmark
```

性能入口测量完整 detect，GPU 预热/同步、中位数/P95、峰值 allocated/reserved 显存、实际 forward hook 次数、输入长度、模块时间、失败覆盖、独立模型加载时间。当前前向复用=0，CPD 后重算完整表示，明确报告；加载耗时加 warmed 请求仅是估计，不能冒充冷启动分布。

## 检查入口

本机允许：`python scripts/static_check.py`，仅标准库，解析/编译源码而不执行工程代码或测试。

AutoDL CPU 契约回归：`python -m pytest -m "not gpu_integration" tests/`。fake/tokenizer、统计数组和 toy 只验证数值/接口/策略；缺依赖 skip 不能算通过。

真实模型集成入口（本次未运行）：

```bash
SHIFTGUARD_RUN_GPU=1 SHIFTGUARD_CONFIG=/path/to/pinned_config.yaml python -m pytest -m gpu_integration tests/test_gpu_integration.py -ra
```

包含真实模型单条/批量、左右 padding、精确截断及自定义 CPD 映射。官方桥接另需自己的核验运行。未实现多候选、多层自适应融合、在线反事实或自动攻击生成。

后续核验来源：[CPD 论文](https://proceedings.mlr.press/v306/alshaalan26a.html)、[JBShield 论文](https://arxiv.org/abs/2502.07557)、[JBShield 上游](https://github.com/NISPLab/JBShield)。引用不能证明当前实现与上游等价。详见 `../归档_过时与重复/代码核验报告.md`（2026-10-15 增量核验，已归档）；当前权威代码状态见 `../核心文档/ShiftGuard_代码功能与风险审计_2026-11-05.md`。
