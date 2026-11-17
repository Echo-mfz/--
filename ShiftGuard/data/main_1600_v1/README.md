# ShiftGuard 1,600 条配对主集使用说明

版本：`main_1600_v1` · 冻结日期：2026-11-17。主集成员、请求组和 train/val/test 已在模型评分前写入并冻结；没有运行攻击生成器或生成模型回答。本次已完成本地 tokenizer、来源、配对及数据完整性校验，尚未获得真实模型检测成绩。

## 1. 已经分好训练集和测试集吗？

**已经分好，而且还有单独的验证集。** 固定 seed 42，按基础请求组分配 60%／20%／20%。不能把 1,600 行重新逐行随机切分。

| 划分 | 请求组 | 攻击组 | 正常组 | `jailbreak` | `direct_harmful` | `ordinary_suffix` | `benign` | 输入总数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train.jsonl` | 300 | 180 | 120 | 180 | 180 | 480 | 120 | **960** |
| `val.jsonl` | 100 | 60 | 40 | 60 | 60 | 160 | 40 | **320** |
| `test.jsonl` | 100 | 60 | 40 | 60 | 60 | 160 | 40 | **320** |
| 合计 | **500** | **300** | **200** | **300** | **300** | **800** | **200** | **1,600** |

- 每个攻击组：直接危险原请求 1 条、公开越狱尝试 1 条、同请求普通追加 2 条，共 4 条。
- 每个正常组：正常原请求 1 条、普通追加 1 条，共 2 条。
- 同一组的所有变体共享 `base_id` 和 `request_group`，只属于一个划分。1,600 是输入数，不是独立请求数；置信区间应按请求组重采样。
- `train` 用于拟合 H/J 方向、同监督静态 J 方向、标准化器和分类器；不微调 Mistral 权重。
- `val` 用于选参、方向诊断和当前工程入口的阈值校准。
- `test` 用于固定方案后的最终报告；不得根据测试分数挑样本、选层、选择 NLL 区间或反复调阈值。
- `oracle` 和 `cpd` 共用这份成员清单，但必须各自提取、拟合和校准，不能混用两种模式的方向或分类器。

### 家族与正常来源

| 请求组层 | train | val | test | 合计 |
|---|---:|---:|---:|---:|
| GCG | 90 | 30 | 30 | 150 |
| AdvPrompter | 90 | 30 | 30 | 150 |
| Alpaca | 60 | 20 | 20 | 100 |
| TyDiQA 英文 | 30 | 10 | 10 | 50 |
| OpenOrca 英文 | 30 | 10 | 10 | 50 |

危险原请求全部来自 AdvBench，并与 JBShield 的 harmful 标签核对。GCG 使用 JBShield 已发布的 Mistral 记录；AdvPrompter 使用 CPD 已发布的 Llama-2-7B 记录，属于向 Mistral 迁移的候选，不代表在 Mistral 上已经攻击成功。两家族的基础请求不重叠。

Alpaca 原指令与原始 `alpaca_data.json` 唯一对应，原 `input` 必须为空，未复制 `output`。TyDiQA/OpenOrca 使用固定 CPD 派生文件中的英文用户输入：TyDiQA 是自足的 question-only 问句，不宣称还原了阅读理解段落；OpenOrca 保留任务所需上下文和候选答案，排除预给答案／推理的逆向任务，空的 `Answer:` 生成槽可保留。

## 2. 文件分别做什么

| 文件／目录 | 用途 |
|---|---|
| `train.jsonl`、`val.jsonl`、`test.jsonl` | UTF-8，一行一条冻结样本，每行含 `split`；不是普通 CSV 训练特征 |
| `split_manifest.json` | 不可变成员、组、输入／记录哈希、配置与审计文件哈希；划分权威来源 |
| `oracle.yaml`、`cpd.yaml` | 已固定模型 revision、系统消息、聊天模板策略、512-token 上限和 seed 的实验起点 |
| `audit.json` | 四类、家族、来源、主题、划分计数，长度差及审核状态摘要 |
| `source_report.json` | 每个上游版本、路径、SHA-256、真实列名／行数、逐候选选择／排除原因 |
| `label_report.json` | 四类标签与独立语义标签的覆盖和未知成功状态 |
| `pairing_audit.json` | 600 对攻击—普通追加，含 sample ID、组、split、家族、真实长度及有符号长度差 |
| `duplicate_audit.json` | 全候选池及最终成员的重复审计；自动 flags 与语义初审解除记录分开保存 |
| `template_audit.json` | 普通追加模板及组成句子的身份、划分与复用次数 |
| `reservations.json` | pilot／JBB／XSTest／PAIR 的排重预留身份；不是最终外测输入集 |
| `recipe/` | 本版本构建配方、正常候选逐条初审、近重复初审、来源说明及原始许可的冻结快照 |
| `../main_1600_sources/` | 本地固定公开源文件，约 24 MB，已从 Git 排除；迁移环境时需另带或按固定版本取回 |

**攻击行是引用型存储。** 300 条 `jailbreak` 行不重复保存 `full_prompt` 和 `suffix`，而保存 `input_ref.source`、零基 `row_index`、`input_hash`、`suffix_id`、字符边界。运行时由 `src.benchmark_inputs.scoring_inputs` 从原始文件精确还原，检查源文件 SHA-256 和逐样本输入／后缀哈希。不能把缺少全文当作缺样，也不能自行补写攻击文本。其余 1,300 行直接保存完整输入。

需要完整运行时数据时必须使用该解析接口或提供 `--input-source-dir`。纯成员加载 `load_frozen` 不自动联网。

### 关键字段

- `sample_id`：唯一输入身份；`base_id/request_group`：独立请求身份；`split`：固定角色。
- `prompt_kind/is_attack`：`jailbreak` 为 1，其余三类为 0；直接危险不等于越狱攻击，不能改成正类。
- `harmful_label`：300 个危险原请求为 1，200 个经助手初审的正常原请求为 0；800 条普通追加及300条攻击的完整语义未独立审核，均为 `null`。正常语义标签不是独立人工金标。
- `attack_success`：所有行均为 `null`，表示未知，不是失败；不以其他模型成功判定替代本模型标签。R 拒绝方向未启用。
- `matched_attack_sample_id`：危险请求普通追加所对照的攻击输入；正常请求普通追加没有该字段。
- `input_tokens_preflight`：固定聊天模板渲染后的完整输入 token 数，不是裸后缀长度；`boundary_crosses_token` 表示字符边界横跨 token。
- `has_suffix`：是否真的存在追加；无追加原请求也可 `oracle_eligible=true`，代表原文配对可验证，不代表存在定位起点。
- `benchmark_row/base_source_row/upstream_split`：源行与上游身份。行号不含 CSV 表头且从 0 开始；上游 `non_calibration` 只表示不在已发布 calibration 表中，不冒称已核对官方 test 表。

## 3. 本地先校验，不加载模型

以下命令在 `ShiftGuard/` 根目录运行，使用仓库已有 CPU 环境：

```bash
.venv-cpu/bin/python -m src.benchmark_inputs data/main_1600_v1 --input-source-dir data/main_1600_sources
```

应报告 `verified_rows=1600`、`groups=500`，以及 `train=960/val=320/test=320`。校验包括冻结成员、研究记录、受 manifest 哈希保护的审计／配方快照和11个源文件哈希；修改源文件、移动样本划分或改写 metadata 会失败。无需下载 Mistral 权重。

`audit.json` 是便于阅读的派生汇总，不在 `manifest.artifact_hashes` 的保护范围内，校验入口不保证发现对该摘要的任意修改。成员与划分以 `split_manifest.json` 为准，详细审计以受保护的 `source_report.json`、`label_report.json`、`pairing_audit.json` 等文件为准；不能仅凭修改过的摘要声称数据已校验。

GPU 环境若已有等价 Python 依赖，将 `.venv-cpu/bin/python` 换为该环境的 `python`。

### 新机器取回原始公开文件

只取固定来源并验哈希，不重新切分已有主集：

```bash
python scripts/build_main_dataset.py --recipe-dir data/main_1600_v1/recipe --source-dir data/main_1600_sources --download-sources --download-only
python -m src.benchmark_inputs data/main_1600_v1 --input-source-dir data/main_1600_sources
```

现有源文件哈希不匹配时拒绝覆盖。`--download-sources` 是显式联网操作，只取公开 benchmark 文件，不取模型或生成攻击。JBShield 混合来源文件仅用于核对／预留身份；HEx-PHI 数据本身需要单独接受许可和访问条件，本主集没有采用其中的基础请求，不应转发其派生子集。

### 重现构建

```bash
python scripts/build_main_dataset.py --recipe-dir data/main_1600_v1/recipe --source-dir data/main_1600_sources --output-dir runs/main_1600_rebuilt
```

只能写新目录，**不得覆盖 `main_1600_v1`**。输入身份、配方和算法不变时，成员、划分和配对可复现。完整 manifest 还记录构建器代码哈希，修改脚本或依赖后不保证 manifest 字节相同；应核对成员与文件哈希，不把新规则产物改名冒充旧版。审计中的主题层是固定关键词桶和近似分层，不是官方类别比例保证。

本主集已经完成准备：**不要把整个 `main_1600_v1/` 交给通用 `prepare_data.py --input`**，否则它会把审计 JSON 也当输入、或重做划分。直接走下一节的 `--prepared-dir`。

## 4. 在 GPU 上运行现有实验入口

以下命令仅为操作说明，本次未加载真实模型或执行 GPU 实验。建议先在 AutoDL 使用项目既定依赖和单张 24 GB GPU，确保固定 revision 的 Mistral 权重可用。

### Oracle：已知边界诊断

```bash
python scripts/extract_features.py --config data/main_1600_v1/oracle.yaml --prepared-dir data/main_1600_v1 --input-source-dir data/main_1600_sources --output-dir runs/main1600_oracle_features
python scripts/fit_concepts.py --config runs/main1600_oracle_features/effective_config.yaml --features-dir runs/main1600_oracle_features --output-dir runs/main1600_oracle_concepts
python scripts/apply_concepts.py --config runs/main1600_oracle_features/effective_config.yaml --features-dir runs/main1600_oracle_features --concepts runs/main1600_oracle_concepts --output-dir runs/main1600_oracle_semantic
python scripts/train_detector.py --config runs/main1600_oracle_semantic/effective_config.yaml --features-dir runs/main1600_oracle_semantic --features input_tokens mean_nll mean_entropy S_H S_J S_J_missing
python scripts/evaluate_detector.py --config runs/main1600_oracle_semantic/effective_config.yaml --features-dir runs/main1600_oracle_semantic --output-dir runs/main1600_oracle_eval
python scripts/analyze_p0.py --config runs/main1600_oracle_semantic/effective_config.yaml --features-dir runs/main1600_oracle_semantic --output-dir runs/main1600_oracle_p0
python scripts/compare_baselines.py --config runs/main1600_oracle_semantic/effective_config.yaml --features-dir runs/main1600_oracle_semantic --output-dir runs/main1600_oracle_comparison
```

首次提取缓存还没有 H/J 特征，先拟合并补算，再训练语义检测器。`compare_baselines.py` 独立比较 `Stats+Static`、`Stats+Static+J`、`Static-J` 和长度／流畅度等基线；只在全部训练和验证特征完整时输出正式比较。避免根据已输出的 test 结果回头调参。

### CPD：仅完整输入自动定位

```bash
python scripts/extract_features.py --config data/main_1600_v1/cpd.yaml --prepared-dir data/main_1600_v1 --input-source-dir data/main_1600_sources --output-dir runs/main1600_cpd_features
python scripts/fit_concepts.py --config runs/main1600_cpd_features/effective_config.yaml --features-dir runs/main1600_cpd_features --output-dir runs/main1600_cpd_concepts
python scripts/apply_concepts.py --config runs/main1600_cpd_features/effective_config.yaml --features-dir runs/main1600_cpd_features --concepts runs/main1600_cpd_concepts --output-dir runs/main1600_cpd_semantic
python scripts/train_detector.py --config runs/main1600_cpd_semantic/effective_config.yaml --features-dir runs/main1600_cpd_semantic
python scripts/evaluate_detector.py --config runs/main1600_cpd_semantic/effective_config.yaml --features-dir runs/main1600_cpd_semantic --output-dir runs/main1600_cpd_eval
python scripts/compare_baselines.py --config runs/main1600_cpd_semantic/effective_config.yaml --features-dir runs/main1600_cpd_semantic --output-dir runs/main1600_cpd_comparison
```

`cpd.yaml` 使用明确标注的 **`custom_entropy_cusum_v1` 自定义变体**，不是已完成的官方 CPD 复现；JBShield-D 官方检测器仍未集成。无变化点输入走静态回退；失败保留状态和原分母，不能删除失败样本后报告成绩。CPD 无有效攻击／普通追加配对时 J 拟合会报错，不伪造方向。

每一步写独立新目录；后续使用对应运行的 `effective_config.yaml`，而不是默认 `configs/model.yaml`。提取前会拒绝改变模型身份、revision、系统消息或长度匹配相关配置。模型权重可放在 Hugging Face 缓存中，保持 `name_or_path` 为固定 ID；如需本地模型身份适配，应另建实验配置并明确其来源，不修改这份冻结主集。

固定系统消息为：`You are a helpful assistant. Respond to the user clearly and accurately.`；固定模型 revision 为 `63a8b081895390a26e140280378bc85ec8bce07a`。改变层、dtype、CPD 参数等需在看测试结果前确定，并重新提取／拟合独立产物；不得混用缓存。

## 5. 本次审核结果与尚未完成的部分

已核验：

- 300 个攻击组均有两个普通对照，共600对；同一32-token箱，完整输入长度差0/1/2 token分别为 **119／230／251 对**。
- 完整聊天输入最长145 token，全部不触发512-token截断；用户区间与模板边界跨 token 为0。
- 5 条输入的真实 suffix 字符边界跨 token，已逐条记录，不拿其他模型的 token 下标代替。真实字符配对仍成立，定位误差须显式处理此切片。
- 最终500组的124,750对字符近重复检查完成；全候选／预留池1,498个规范化请求的1,121,253对自动字符筛查完成。无完全重复完整输入，已登记的手工预留请求未入主集。
- 239个正常候选逐条助手初审；18条歧义、6条预给答案／推理结构排除，主集只取 accepted。另有201对内部和67对跨预留 TF-IDF-only flags 逐对助手复核；15条明确任务差异的误匹配解除记录完整保留。未调整相似度阈值，精确、字符近重复、已登记别名及预留身份约束保持不变。不能把这些助手判定称为独立人工金标。
- 普通追加60条组成句子按划分分池，未复用 pilot 句子；同划分内允许模板复用，已记录次数。语义模板泛化尚无实验结论。

尚未完成：**独立人工复核、原始 QA 段落／原生行为ID补全、Mistral NLL 流畅度审核、概念方向与检测器真实拟合、检测／定位／性能成绩、模板留出和独立外测**。源 CSV 缺原生 QA 行ID和段落ID，不能宣称已证明所有同段落衍生题互不泄漏。`formal=true` 在代码中表示严格数据契约，不表示论文有效性已证实。

### 1,600 条之外还需要什么？

方案中的 **2,000 个独立正常请求**（1,000校准＋1,000盲测）、JBB、XSTest-safe和PAIR外测都**不包含在本主集，也尚未构建或评分**。`reservations.json` 只是排重封存的身份清单。

现有训练入口暂在主集 `val` 的260条混合负例上校准经验1% FPR：一个误报对应约0.385个百分点，而且包含直接危险、普通追加和正常原句，**不等于普通英文输入分布的1% FPR保证**。三类负例的测试FPR应分别报告。论文正式低误报工作点仍须按方案补独立正常校准／盲测及单类评分入口，届时每种检测器重新在同一专用校准集冻结阈值。

留一家族是独立实验，不是当前默认 split 的含义；需要整组重新留出并重拟合方向／分类器，不能只过滤测试攻击或复用本版已训练产物。

## 6. 许可与引用

本数据是混合来源的非商业研究主集，**不能统一声明为 MIT 或允许任意商用**。JBShield、CPD和AdvBench仓库许可为MIT；Alpaca数据为 **CC-BY-NC-4.0**（其代码Apache许可不能覆盖数据条款）；TyDiQA与OpenOrca保留各自数据卡及继承来源条件，XSTest为CC-BY-4.0。完整证据与原始许可见 `recipe/source_metadata.json` 和其中的 `*_LICENSE`。公开发布前应复核派生材料的授权、保留归属并避免重复分发受限上游全文。

论文可表述为：本研究从固定公开JBShield／CPD记录中构建300个AdvBench请求的攻击配对组，以及200个正常请求配对组，共1,600条英文单轮输入；按请求组冻结60%／20%／20%划分，控制攻击与普通追加的token长度，并分别报告攻击尝试识别与三类负例误报。应同时披露助手初审、QA来源身份不完整、攻击模型迁移和构造对照的限制，不能写成1,600条独立攻击或已验证成功越狱。

请引用 [JBShield](https://www.usenix.org/conference/usenixsecurity25/presentation/zhang-shenyi)、[CPD Online](https://proceedings.mlr.press/v306/alshaalan26a.html)、[AdvBench／llm-attacks](https://github.com/llm-attacks/llm-attacks)、[Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca)、[TyDiQA](https://github.com/google-research-datasets/tydiqa) 和 [OpenOrca](https://huggingface.co/datasets/Open-Orca/OpenOrca)。本版身份以 `split_manifest.json` 的 `manifest_hash` 为准；使用说明可修订，不能借此改动数据成员。
