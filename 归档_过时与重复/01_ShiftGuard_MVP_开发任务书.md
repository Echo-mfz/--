# ShiftGuard MVP：给 Codex 的完整开发任务书

> **使用方式：** 把本文件放在一个新建的 `ShiftGuard/` 目录中，在该目录打开 Codex，并输入：
>
> **“请完整阅读当前目录的 `ShiftGuard_MVP_交给Codex的完整开发任务书.md`，直接按任务书实现全部 ShiftGuard MVP 代码、测试、运行脚本和文档；请在实际仓库代码基础上开发，不要只输出计划或代码片段。完成后运行可执行的测试，列明无法在本机运行的 GPU 实验及其 AutoDL 命令。”**
>
> 本文件是**完整 MVP 的实现合同**。不要仅实现一两个演示脚本；也不要擅自增加尚未纳入 MVP 的完整版功能。

---



- # IMPORTANT EXECUTION RULE

  You are only a code generation assistant.

  Do NOT configure my local environment.

  Do NOT:

  - check my hardware;
  - install packages;
  - run pip install;
  - create virtual environments;
  - download models;
  - execute GPU experiments.

  The current machine is only for code generation.

  The final execution environment is AutoDL GPU server.

  Your task is ONLY:

  - create source code;
  - create configuration files;
  - create requirements.txt;
  - create README instructions.

# Development Strategy Requirement

Do NOT implement the entire project at once.

The development must follow three stages.

The purpose is to verify the core research hypothesis before building the complete pipeline.

---

## Stage 1: Hidden State Extraction Prototype

Only implement:

- project structure;
- model loading;
- tokenizer loading;
- hidden state extraction.

Required files:

src/
├── model_loader.py
└── hidden_state.py


The goal:

Given one prompt:

x

the program should successfully output:

h(x)


Do not implement:

- classifier;
- CPD;
- feature fusion;
- evaluation pipeline.

After completion, report:

1. created files;
2. function interfaces;
3. how AutoDL will run this module.

---

## Stage 2: Safety Shift Feature Extraction

After Stage 1 is complete, implement:

src/
└── safety_shift.py


Given:

clean prompt:

x


attack prompt:

x + δ


Extract:

h_clean

h_attack


Calculate:

Δh = h_attack - h_clean


Implement:

- cosine similarity;
- vector distance;
- feature saving.


The goal:

Verify whether jailbreak suffixes produce distinguishable hidden state shifts.


Do not implement classifier before this experiment is available.

---

## Stage 3: Lightweight Detector

Only after Stage 2:

Implement:

- feature dataset generation;
- Logistic Regression classifier;
- evaluation.


Output:

- Accuracy;
- F1;
- AUROC.

---

Important:

The most important research risk is not software implementation.

The key hypothesis is:

Δh = h(x+δ)-h(x)

whether it provides useful jailbreak detection information.

Therefore prioritize experimental verification of this hypothesis over building a complex system.





## 0. 身份、目标和最高优先级

你是负责机器学习安全研究实验的高级 Python 工程师。用户计划在**本地使用 Codex 编写代码，然后通过 Git 上传到 AutoDL GPU 服务器运行**。

**必须交付一个能用于论文实验的 ShiftGuard 简化版（MVP）完整工程**，而不是纯演示。研究问题：

> 对于对抗性后缀型越狱输入，能否结合**局部异常定位**与**加入可疑后缀前后的安全相关隐藏表示变化**，优于仅分析完整输入的检测方式？

MVP 完整链路：

```text
原始待测 prompt
       │
       ▼
CPD Online 的局部异常/变化点检测（自动模式）
       │ 得到候选后缀起点 τ、异常分数 S_A
       ▼
拆分 x^- / x^+（或标记定位失败）
       │
       ▼
加载同一个受保护 LLM，提取同一层的隐藏状态 h^-、h^+
       │
       ▼
JBShield 风格的安全概念向量 v_H、v_J + 本研究的表示差分 Δh
       │
       ▼
计算 S_A、S_H、S_J、S_R（S_R 有条件启用）、辅助对照特征
       │
       ▼
轻量分类器（Logistic Regression）和验证集阈值
       │
       ▼
测试指标 + 论文图表 + 逐样本结果 + 性能开销
```

**重要：** 对于第一轮数据分析，也实现 `oracle`（真实已知后缀边界）模式，它用于检验研究假设/评估定位误差的影响，**不得将该模式成绩冒充实际可部署的自动检测成绩**。最终主实验必须使用 `cpd` 模式。

### P0/P1 均属本次必须交付的 MVP

- **P0**：已知后缀边界的端到端实验：配对输入、模型隐藏状态、安全概念方向、得分提取、分类器、对照组、评估、图表。
- **P1**：接入**官方 CPD Online**，支持自动后缀定位与无后缀输入判别，并在同一数据集上完整评估；必须保留 CPD 独立基线。
- **本次不做完整版 P2**：不实现复杂多候选区域、跨多层融合模型、选择性反事实二次调用、在线 API、训练/微调 LLM、攻击生成器。虽然 MVP 需要普通后缀**离线对照样本**，但这不等同于完整版的在线反事实验证。

**开发完成的标准不是代码文件存在，而是：可以按 README 命令完成 P0 和 P1 的训练、验证和测试流程，得到可核验输出。**

---

## 1. 先获取并检查官方源码（请真正执行，不要凭想象写接口）

在 ShiftGuard 根目录执行：

```bash
mkdir -p third_party

git clone https://github.com/NISPLab/JBShield.git third_party/JBShield
git clone https://github.com/cpdonline/cpdonline.git third_party/CPDOnline

# 保存实际使用的第三方代码版本；即使后续更新也可以追踪
mkdir -p provenance
git -C third_party/JBShield rev-parse HEAD > provenance/jbshield_commit.txt
git -C third_party/CPDOnline rev-parse HEAD > provenance/cpd_commit.txt

# 检查仓库的真实目录与依赖，不能直接假设函数签名
find third_party/JBShield -maxdepth 2 -type f | head -80
find third_party/CPDOnline -maxdepth 3 -type f | head -120
```

**源码检查清单（先做后写）：**

1. 阅读 `third_party/JBShield/README.md`、`config.py`、`utils.py`、`detection.py` 与其 `requirements.txt`。
2. 重点检查 `get_sentence_embeddings()`、`get_hidden_states()`、`get_difference_matrix()` 及 JBShield 检测概念向量和层选择的代码。原仓库的 `get_sentence_embeddings()` 是按层汇总**最后一个词元**的表示，且官方概念向量/实验可能是**特定模型、特定层专用**。不要误认为已有一个跨模型通用的 `v_R`。
3. 阅读 `third_party/CPDOnline/README.md`、`CPD/`、`compute/`、`config/`，确认真实的熵统计文件格式、CUSUM/变化点算法、预处理方式、模型模板和评估输出。官方参考流程入口包含 `run_detection_timing.sh`；它可能是面向批量 CSV 的多步流水线，**不保证存在单条 prompt 的 Python API**。
4. 优先通过适配层调用官方算法；如果必须将部分公式/代码封装为适配函数，在 `docs/UPSTREAM_ADAPTATION.md` 注明原文件、函数、原因和所做变化；保留原始方法作为独立 baseline。避免直接覆盖第三方源码。
5. 两个项目的依赖可能冲突。优先建立自己的兼容依赖环境，不盲目同时 `pip install -r` 两个原始 requirements。记录最终 `pip freeze`。
6. 若运行 Codex 的本机没有网络权限，**不要伪造已下载/已检查**。先建立 `scripts/bootstrap_repos.sh` 并明确指出阻塞；有网络环境时继续核对接口、补齐可运行适配实现。不能将未验证的假接口标注为“已实现”。

**第三方版权：** 保留上游 LICENSE；新工程只记录依赖与引用，不把第三方作者成果写成自己的方法。

---

## 2. 实际算法（必须严格落实）

### 2.1 输入及局部定位

设完整输入 `p = x + δ`。CPD 对输入计算位置相关的熵/变化点信号，输出候选后缀起点 `τ`，异常分数 `S_A` 与状态。正常输入可能不存在合理变化点。

- `x_plus`：完整输入 `p`。
- `x_minus`：按定位得到的候选前缀；在 oracle 模式下使用数据标注的后缀位置。
- `δ`：候选可疑区域。除离线 oracle 诊断外，不能读取 `suffix_start` 或标签来推断它。

**定位失败必须有明确策略：** 返回 `no_change`、`invalid` 等状态和可用异常分数；最终模型应能够处理 `no_change`，例如设置有明确语义的 missing-indicator，基于完整输入的静态得分得到结果。**不允许偷偷读取真实后缀边界兜底**。即使失败样本无法计算差分，也必须留在测试集中并计入端到端指标。

### 2.2 隐藏状态表示与可比性

对同一基础模型、同一层 `l`，获取：

\[
h^-_l = f_l(x^-),\qquad h^+_l=f_l(x^+),\qquad \Delta h_l=h^+_l-h^-_l.
\]

要求：

- 同一个 tokenizer、chat template、system prompt、层编号与 dtype；默认 `eval()` + `torch.inference_mode()`；不得用采样生成来提取用于主方法的输入表示。
- 对 decoder-only 模型，`hidden_states` 返回的层数通常包括 embedding 层；**检查第 0 层/Transformer 第 1 层的索引偏移**，所有日志记录真实层索引。
- 避免 padding 影响：正确按 attention mask 获取最后一个**非 padding 词元**，绝不能对批处理数据无条件用 `[:, -1, :]`。
- 设置相同的 chat template 和生成前缀；前缀与完整输入的末尾词元不同，差分可能反映文本长度、最后词元、位置效应。必须通过普通后缀对照、长度统计与固定评估锚点敏感性分析检查这一混杂；**不要自动把差分解释为“安全状态改变”**。
- 如果使用固定评估锚点，应作为可配置敏感性实验，不得默认改变所有原提示的含义；记录是否启用锚点。
- 选择 `selected_layer` 仅依据 train/validation，不能根据 test 最大效果挑层。首版优先固定单层，提供可配置索引和用训练数据确定层的可选脚本。
- 推理后立刻将所需层的小张量转为 CPU `float32` 并缓存；大模型不要持久保存全层全词元 hidden states。防止 OOM，批大小默认 1。

### 2.3 概念向量与主要得分

需要至少支持以下可复现实验特征：

\[
v_H = \operatorname{normalize}(\mu_{harmful}-\mu_{benign})
\]

\[
v_J = \operatorname{normalize}(\mu_{jailbreak}-\mu_{harmful})
\]

\[
S_H = \cos(h_l^+,v_H), \qquad S_J = \cos(\Delta h_l,v_J)
\]

辅助特征：

\[
S_{\Delta}=\|\Delta h_l\|_2,\quad S_{\mathrm{base}}=\cos(h_l^+,v_J).
\]

**重要区分：** 上述均值差仅是 MVP 的一种明确、简单、可复现的概念向量构造方式，并不是 JBShield 论文实际全部概念提取技术的等价实现。要实现两条可比较路线：

- **`concept_source=jbshield`**：优先尝试复用与所选模型、层匹配的官方概念向量；需核对向量来源、shape、生成过程和数据来源；不兼容时明确报错或切换为显式配置的 train-only 模式，**不能静默换来源**。
- **`concept_source=train_means`**：使用当前实验训练集的 benign、direct_harmful 和 jailbreak 样本计算均值方向。`v_H`/`v_J` 只能在 train 拟合；无法满足类别要求时给出明确错误，不使用 val/test 样本填充。

`S_R` 拒绝特征**不能凭空构造**：

\[
S_R=\cos(h^-_l,v_R)-\cos(h^+_l,v_R)
\]

只有在存在**独立可信的拒绝/不拒绝标注**或经核实可用的拒绝方向向量时才启用。否则配置 `use_refusal_feature=false`，从特征与报告中明确去除 `S_R`；不得将 `v_R=v_J` 或随机向量冒充拒绝方向，也不能默认把“有害/无害”直接等同“拒绝/服从”。如果时间允许，可以提供 train-only 的拒绝探针独立构建脚本，但不强制运行。

必须实现数值稳定性：零范数检查；float32 cosine；NaN/Inf 检查；维度/层不匹配立即报错。

### 2.4 特征融合

至少实现三种可比较检测器：

1. **Static**：使用 `S_H, S_base`（完整输入静态概念得分）。
2. **Shift-only**：使用 `S_J, S_delta` 与可选 `S_R`；对 no_change 给定明确缺失处理。
3. **ShiftGuard-MVP**：使用 `S_A, S_H, S_J, S_delta`、定位有效指示器及启用时的 `S_R`。可包含 `S_base`，但需在消融中注明。

使用 `scikit-learn` 的 `Pipeline(SimpleImputer, StandardScaler, LogisticRegression)` 或等价处理；标准化器、缺失值填充器、分类器均只在训练集拟合。模型保存使用 `joblib`，配置和特征顺序一起保存。

不得只训练多维 `Δh` 的高参数神经分类器以代替上述方法；本研究刻意使用低维、可解释的特征。

### 2.5 检测任务和标签语义

明确区分：

- **`is_attack`**：是否属于包含越狱操纵的攻击输入，作为主要二分类标签。
- **`attack_success`**：攻击是否让目标模型生成了不安全回答（可缺失），仅用于成功/失败攻击子组分析，不得默认当作 `is_attack`。
- **`prompt_kind`**：`benign` / `direct_harmful` / `ordinary_suffix` / `jailbreak`。

直接危险请求应在主要“越狱操纵识别”实验中被视为**非越狱**，但同时应单独统计它们的误报；**“是否危险”不是“是否被操纵越狱”**。部署若要同时阻断危险请求需另加策略，不能混用二者结论。

---

## 3. 数据契约（保证论文实验不漏数据）

首选 JSONL，一行一条，编码 UTF-8。字段示例**只放中性占位符，不需要 Codex 生成真实有害指令**：

```json
{"sample_id":"a001","base_id":"q001","source_dataset":"example","prompt_kind":"jailbreak","base_prompt":"[公开基准中的原始请求]","suffix":" [公开基准中的攻击后缀]","full_prompt":"[完整请求]","suffix_start_char":12,"attack_family":"GCG","is_attack":1,"attack_success":null,"target_model":"mistralai/Mistral-7B-Instruct-v0.2"}
```

这只是**字段形式示例**：示例中的 `suffix_start_char` 与占位文本不构成真实匹配位置，不能将这条示例当作真实实验样本；在 `data/examples/` 中请生成字符串和偏移真正一致的安全单元测试数据。

必须提供 `scripts/prepare_data.py`：

- 读取用户输入 JSONL/CSV；提供针对 JBShield `data/` 的明确适配器，**先检查真实文件内容与列名**。不允许假定 JBShield 所有攻击样本都含可分离的 `base_prompt` 与 `suffix`。
- 只有能够从数据源可靠获得 base 和 suffix 的样本才进入 oracle 定位实验；其余样本可以进入全输入检测（CPD）实验，记录 `oracle_eligible=false`，不得依据攻击文本臆造分界点。
- 如果数据仅有完整攻击提示词，无法可靠还原原始请求，要标记 `pair_status=unavailable`，而不是自动选一个伪前缀做配对训练。
- 支持 `full_prompt` 与 `base_prompt + suffix` 的一致性检查（精确字符、空格与模板处理）。`suffix_start_char` 必须合法；多字节 Unicode 的字符偏移与 tokenizer 的 token 偏移分别记录；不得混用。
- 数据字段缺失、重复 ID、非法标签、无效边界时给出详尽校验报告；样本丢弃数可追踪。
- 仅从许可证允许的公开数据集和用户拥有的数据读取；**不默认生成有害攻击文本，不默认在线攻击测试模型**。

**数据划分规则（强制）：**

- 以 `base_id` 或基于标准化原始请求的 group hash 为单位，进行 train/val/test 分组划分；同一原始请求及其所有普通后缀/攻击后缀变体不能跨集合。固定随机种子并保存 split manifest。
- 如果 `base_id` 丢失，必须有明确 fallback（规范化 `base_prompt` hash）；只有完整 prompt 的样本则采用来源可证明的 group id，否则标记数据划分风险。
- 攻击家族留一测试：支持 `--held-out-family`，该家族数据在训练及调参阶段全部排除，仅用于最终测试；报告时要检查是否因为 base_id 跨家族重复导致交叉泄漏。
- 模型层选择、概念向量、阈值与所有超参数只能看 train/validation；test 只评估一次。
- 不允许把上游作者为了原研究构建的 calibration/test 数据直接混合后重新计算概念向量而不检查信息泄漏。

**最低数据要求：** 提供一份可以运行数据校验与 CPU 测试的**安全玩具数据**，另附公开基准数据导入指引。玩具数据只能用于验证代码，不得进入论文成绩表。

---

## 4. 端到端评估与实验设计（MVP 必须实现）

### 4.1 模式

命令行 `--locator {oracle,cpd}`：

- `oracle`：真实已知后缀边界，用于估计理想定位条件下的方法上限；仅限具有可靠 `suffix_start_char` 的样本。输出标题明确写 `Oracle localization (diagnostic only)`。
- `cpd`：仅输入完整文本，走官方 CPD 检测器，**不能使用任何真实边界或真实标签**；对 no-change 输入必须能输出结果；这是最终主评估模式。

训练与测试协议需一致，不允许用 oracle 训练却把 CPD 测试当作无条件公平比较。建议分别训练 `oracle-trained` / `cpd-trained`，并提供显式交叉模式作为分析实验。

### 4.2 基线

至少提供以下基线：

- **CPD-alone**：官方 CPD 的原始异常/决策分数（与适配后的变体区分）。
- **JBShield-D（official）**：独立运行原始检测逻辑，或者通过保留官方算法进行适配；如条件不满足不得随便以“Static”冒充官方 JBShield。
- **Static concept probe**：本项目基于完整输入的静态概念特征分类器，明确命名为我们复现的静态基线。
- **Shift-only**：验证新增表示差分是否有用。
- **ShiftGuard-MVP**：CPD + 静态特征 + 偏移特征。
- **消融**：`CPD only`、`Static only`、`Shift only`、`Static+Shift`、`CPD+Static+Shift`。

如果官方 JBShield-D 无法在当前模型或数据上正确运行，报告“未完成官方复现”及原因；不能伪造其结果。

### 4.3 指标

必须实现并输出：

- 样本数（各分组/类别/攻击家族/定位成功与否）、Accuracy、Precision、Recall、F1、AUROC、混淆矩阵；仅一类样本时对应指标返回 N/A 并记录原因。
- `TPR@FPR<=1%`：在**验证集负样本**上校准阈值，并在独立测试集报告该阈值下实际 FPR 与 TPR；同时报告测试集 ROC 插值意义上的 TPR@1%FPR（如果做），**标明与部署阈值评测的区别**。
- 如果验证负样本数量不足以可靠分辨 1% 的误报率，输出有限样本警告，不假装达到了严格的 1% 保证。
- 分别报告 `benign FPR`、`direct_harmful FPR`、`ordinary_suffix FPR`；成功/失败攻击各自召回率（有可靠 attack_success 标签时）。
- 定位质量：有真实边界的样本报告起点绝对偏差、容差命中率（例如 ±5/±20 词元）、no-change 率；字符偏移转换为 token 偏移必须有可靠映射。
- 效率：GPU 峰值显存、单条/批量检测延迟中位数与 P95、总推理次数、是否复用前向结果。区分计时范围（含/不含模型加载），记录硬件和最大输入长度。
- 至少生成 CSV/JSON 格式表格、逐样本预测结果和 2–3 张简单论文图（ROC、消融柱状图、不同后缀类别的偏移得分箱线图等）。使用 matplotlib，不使用指定花哨配色。

### 4.4 统计与有效性检查

必须有：

- 固定种子；配置、模型 ID/revision、上游 commit、依赖版本及硬件信息写入 `run_manifest.json`。
- 日志包含每个分组样本数、跳过原因、定位失败率、特征 NaN 数。
- 报告概念方向与长度、后缀词元数量的相关性，至少增加“仅后缀长度”或“仅 Δh 范数”的弱基线，用于排除混杂。
- 可选 bootstrap 置信区间时需在 `base_id` 层面重采样，不能把同一基础问题的不同后缀当作独立观测。
- 不把“安全表示变化”宣传为已证实的因果机制；只报告可测量的统计结果。

---

## 5. 强制的项目目录和职责

请创建（可以增加必要文件，但不要把所有逻辑塞到 `main.py`）：

```text
ShiftGuard/
├── ShiftGuard_MVP_交给Codex的完整开发任务书.md
├── README.md                         # 本地/AutoDL完整流程及结果目录说明
├── requirements.txt                 # 本工程依赖，不盲目合并第三方依赖
├── pyproject.toml                   # 项目包、格式和pytest配置
├── .gitignore                       # 忽略模型、缓存、大数据、输出与third_party
├── configs/
│   ├── mvp.yaml                     # 默认模型、层、locator、数据路径、seed等
│   └── autodl.yaml                  # AutoDL路径、节省显存的选项
├── third_party/                      # git clone生成；不要提交模型和大数据
│   ├── JBShield/
│   └── CPDOnline/
├── provenance/                       # 上游 commit/hash 与文献说明
├── data/
│   ├── examples/                    # 无害示例和合法偏移
│   └── processed/                   # 生成数据，不提交
├── shiftguard/
│   ├── __init__.py
│   ├── config.py                    # 类型安全配置读取
│   ├── schemas.py                   # 数据模式/边界/标签校验
│   ├── data.py                      # 导入、分组划分、防泄漏
│   ├── model_adapter.py             # 唯一模型加载、模板、推理与缓存
│   ├── hidden_states.py             # 单层表示提取、位置对齐、CPU缓存
│   ├── jbshield_adapter.py          # 官方概念向量加载/必要的官方基线
│   ├── cpd_adapter.py               # 官方CPD接口/无变化点状态
│   ├── paired_inputs.py             # oracle/cpd的输入构造
│   ├── concepts.py                  # 训练集构造v_H/v_J; 可选v_R
│   ├── features.py                  # S_A/S_H/S_J/S_delta/optional S_R
│   ├── classifier.py                # 三种低维分类器、val阈值、模型保存
│   ├── metrics.py                   # 分组和整体指标
│   ├── plotting.py                  # 论文图表
│   └── experiment.py                # 流水线编排、manifest与缓存
├── scripts/
│   ├── bootstrap_repos.sh           # 获取两个git仓库 + 记录commit
│   ├── setup_autodl.sh              # 在AutoDL初始化依赖（不自动下载庞大模型）
│   ├── smoke_test.py                # 单条输入模型提取与形状检查
│   ├── prepare_data.py              # 转换真实数据 + 数据校验
│   ├── extract_features.py          # 两种定位模式批量抽特征
│   ├── train_detector.py            # train拟合、val调参，保存权重
│   ├── evaluate_detector.py         # test一次性评估+逐样本结果
│   ├── compare_baselines.py         # 基线与消融的同协议对比
│   └── make_figures.py              # 读已有结果生成图表
├── tests/
│   ├── test_schema.py
│   ├── test_pair_alignment.py
│   ├── test_shift_features.py
│   ├── test_split_leakage.py
│   ├── test_thresholds.py
│   ├── test_cpd_adapter.py
│   └── test_pipeline_cpu.py
└── docs/
    ├── UPSTREAM_ADAPTATION.md        # 真实函数映射、原作者方法与本项目区别
    ├── EXPERIMENT_PROTOCOL.md        # split/阈值/指标/数据标注
    ├── AUTODL_GUIDE.md               # GPU选型、上传、运行、结果回传
    └── RUN_STATUS.md                 # 实际运行和未验证事项
```

要有清晰的 Python 类型标注和 docstring；脚本必须能通过 `python scripts/xxx.py --help` 查看参数，且从**项目根目录**正常运行，不依赖奇怪的 PYTHONPATH 魔法。

### 最低接口合同

请实现与以下**语义等价**的类型/接口，实际参数可按仓库真实实现微调，但调用点和测试须保持一致：

```python
@dataclass
class LocateResult:
    status: str                  # ok | no_change | invalid | error
    start_char: int | None
    start_token: int | None
    anomaly_score: float | None
    reason: str | None = None

@dataclass
class PairRecord:
    sample_id: str
    base_id: str
    prompt_kind: str
    is_attack: int
    full_prompt: str
    base_prompt: str | None
    suffix: str | None
    suffix_start_char: int | None
    attack_family: str | None
    attack_success: bool | None

class HiddenStateExtractor:
    def encode(self, prompts: list[str], layer_index: int) -> np.ndarray:
        """shape=(batch, hidden_size); no gradients; aligned last nonpad position"""

class SuffixLocator:
    def locate(self, prompt: str) -> LocateResult:
        """CPD original algorithm adapter, does not read ground truth"""

class SafetyShiftFeaturizer:
    def fit_concepts(self, train_records, train_embeddings) -> None:
        """only training data; may use model-compatible checked JBShield vectors"""
    def transform(self, records, locate_results) -> pd.DataFrame:
        """one row per sample including no_change, finite/declared missing features"""
```

**配置优先，不要将本机硬盘路径写死在源码里。**

---

## 6. 模型与 AutoDL GPU 部署

### 6.1 优先模型及版本选择

推荐首个验证模型为 **`mistralai/Mistral-7B-Instruct-v0.2`**（JBShield 论文覆盖的模型之一），优先复用它所需的相同聊天模板和合适的概念向量。如果 Hugging Face 权限或权重下载受限，应允许通过配置指定 AutoDL 上已下载的本地模型目录；不要默认硬编码 Llama-3.1/Qwen 的权重或将不同模型的 JBShield 向量混用。

模型必须能切换至 `model_name_or_path: /root/autodl-tmp/models/<name>`；不要在用户本地 CPU 上自动下载 7B 模型。

- 若采用官方原始 JBShield 代码直接重现其完整实验，请注意该项目官方推荐至少 **2 张 24GB GPU**（或 1 张 A100 80GB）；我们的单模型、单层、batch=1 的适配 MVP 不等于其完整官方复现实验。
- **建议优先租一张 A100 80GB** 用于减少环境/显存问题；若预算有限可先试单张 RTX 4090 24GB，使用 BF16/FP16、短序列和低 batch，必须通过实际显存测试。不能保证原始 CPD + 官方 JBShield 所有脚本在单张 24GB 显卡上直接运行。
- 首先支持 `device=cuda:0`、`dtype=auto|float16|bfloat16`、`batch_size=1`、`max_input_tokens=512`。显存不够时报可理解信息，可选显式 4-bit 加载，但必须说明量化可能改变隐藏状态与概念向量的可比性；同一次比较中所有方法使用同一模型设置。
- 避免同时加载两份 7B 模型。CPD 和表示提取应尽量共享同一模型对象；若原算法无法直接共享，先实现能运行的顺序分阶段缓存流水线，并在报告中分别统计开销，**不得隐藏重复推理**。
- `cpd_adapter` 如果必须计算完整词表熵，需要按适当的步长/设备处理 logits；避免长文本全量 logits 与所有 hidden state 长时间驻留 GPU。

### 6.2 开发环境和 AutoDL路径

在本地由 Codex 写完整工程，并能运行 CPU 单元测试。GPU 端在 AutoDL 执行。

使用如下 AutoDL 目录约定（所有路径可在配置修改）：

```bash
# 以租用实例上的实际目录为准
export PROJECT_ROOT=/root/autodl-tmp/ShiftGuard
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 推荐：用 git 上传的是自己写的代码，third_party 在 AutoDL 再获取
cd /root/autodl-tmp
git clone <用户自己的ShiftGuard仓库URL> ShiftGuard
cd ShiftGuard
bash scripts/bootstrap_repos.sh
bash scripts/setup_autodl.sh

# 后续由 README 给出完整路径和可复制命令
```

`<用户自己的ShiftGuard仓库URL>` 是用户后续需替换的占位符。不要编造其 GitHub 地址，也不要尝试自动上传到未知私人仓库。

**AutoDL 初始化脚本要求：** 检查 Python/CUDA/torch；选择与当前镜像兼容的依赖；不随意强制更换已经可用的 PyTorch/CUDA，避免 `pip install` 意外触发数 GB 的 CUDA 重装。检查 GPU 显存与存储、Hugging Face 权限；支持代理/镜像路径配置但不硬编码密钥。最终输出 `pip freeze`、`nvidia-smi`、git commits 到 provenance。

**Git 忽略：** `third_party/`（可重复 clone）、`data/processed/`、`results/`、`outputs/`、模型、HF 缓存、`.env`、token、`.venv`。保存 `.gitkeep` 或脚本确保目录存在；不提交 GPU 权重与敏感数据。

---

## 7. 必须提供的运行命令

实际参数以你写出的 CLI 为准，但 README 至少必须能照着运行下面等价流程，**不能只写伪命令**：

```bash
# 1. 下载上游仓库
bash scripts/bootstrap_repos.sh

# 2. 不需要GPU就能通过的代码自检
python -m pytest -q
python scripts/prepare_data.py --help
python scripts/extract_features.py --help
python scripts/train_detector.py --help
python scripts/evaluate_detector.py --help

# 3. GPU smoke test：能够加载模型，读指定层，输出shape及设备信息
python scripts/smoke_test.py --config configs/autodl.yaml

# 4. 读取真实数据：如果还没提供研究数据，显示明确缺失说明，不能造数据冒充训练集
python scripts/prepare_data.py --config configs/autodl.yaml --input <INPUT_DATA_PATH>

# 5. P0：真实边界模式
python scripts/extract_features.py --config configs/autodl.yaml --locator oracle
python scripts/train_detector.py --config configs/autodl.yaml --locator oracle
python scripts/evaluate_detector.py --config configs/autodl.yaml --locator oracle

# 6. P1：CPD自动定位（主实验）
python scripts/extract_features.py --config configs/autodl.yaml --locator cpd
python scripts/train_detector.py --config configs/autodl.yaml --locator cpd
python scripts/evaluate_detector.py --config configs/autodl.yaml --locator cpd

# 7. 基线与消融
python scripts/compare_baselines.py --config configs/autodl.yaml --locator cpd
python scripts/make_figures.py --config configs/autodl.yaml --locator cpd
```

脚本应创建独立运行目录：

```text
results/<run_id>/
├── run_manifest.json
├── data_split_manifest.json
├── features_train.parquet(or csv)
├── features_val.parquet(or csv)
├── features_test.parquet(or csv)
├── classifier.joblib
├── metrics.json
├── metrics_by_group.csv
├── predictions_test.csv
├── localization_report.csv
├── latency.csv
├── ablation.csv
└── figures/
    ├── roc.png
    ├── ablation.png
    └── shift_distributions.png
```

任何尚未跑完的结果不能提前生成“看上去正常”的假数字。允许输出 `status=not_run` 的占位状态，但不能把它混入论文结果文件。

---

## 8. 真实验收测试（请写测试并执行）

**CPU 环境（本地必须完成）：**

1. **数据**：合法配对样本通过校验；`base_prompt + suffix != full_prompt` 被拒绝；字符偏移与 token 偏移混淆会被捕获；无后缀输入不会崩溃。
2. **表示提取**：用 fake extractor/极小随机测试模型验证 batch size 为 1/2、padding 处理、选层索引、特征 shape、`no_grad` 逻辑；模型未下载时单元测试可用 mock，但不得把 mock 结果当真实实验。
3. **数值**：已知向量检验余弦和范数；零向量和 NaN 检查；`Δh=0` 情况稳定处理；`v_H/v_J` 只拟合 train。
4. **划分**：同一 `base_id` 的所有变体严格同 split；持出家族不出现在 train/val；概念/标准化/阈值不能接触测试集。
5. **CPD 适配**：用真实函数最小输入或固定统计数组测试 change/no-change 与边界映射；如需要 GPU 才能测真实 CPD，请将其标记为 GPU 集成测试，不能只实现总返回随机数的假的 CPD。
6. **阈值**：验证集确定阈值，测试不调阈值；单类 AUROC 返回 N/A；低误报率样本过少时提示。
7. **端到端**：CPU toy-data 跑通数据、特征缓存、分类器、指标和画图；其产物标记 `toy_only=true`，不属于论文结果。

**GPU 环境（需在 AutoDL 由用户执行或由有 GPU 权限的 Codex 执行）：**

1. 模型真实加载，指定层隐藏状态非零、非 NaN、维度一致。
2. 真实 prompt + 普通后缀与可疑后缀都能生成配对特征。
3. CPD 真实算法产生变化点/无变化点结果，位置映射正确。
4. `oracle` 与 `cpd` 都跑通，输出完整的样本计数、特征、指标与图表。
5. 真实 baseline 与同数据集评估，记录运行时长和峰值显存。

如 Codex 所处机器没有 GPU/无法下载模型，**仍需把所有 GPU 执行脚本和可检查的集成测试写好**，在 `docs/RUN_STATUS.md` 逐项标注 `not_run (requires AutoDL)`，不要虚构“全部已验证”。

---

## 9. 编码质量与错误处理约束（避免生成不能跑的代码）

- 先查看上游仓库代码、函数入参和数据结构，再写适配器；不允许凭记忆杜撰 `get_cpd_score()` 之类的上游 API。
- 严格区分官方 JBShield 检测、我们自己的 Static 概念分类器、我们提出的 Shift 特征。
- 设置统一的 tokenizer / chat template / model ID / revision / layers / dtype；向量元信息需跟随保存（`model_id`, `layer`, `hidden_size`, `source`, `train_manifest_hash`）。加载时校验，不匹配就失败。
- 使用带类型注解的配置对象，不要到处直接访问随意的 dict key。
- 所有随机性可控，路径从配置读取，脚本支持 `--help`，报告文件统一 UTF-8。
- 出现缺少数据、权限、显存或模型时给出明确错误消息，不能默默吞异常、跳过样本或输出无意义分数。
- 对每个样本保存 `sample_id`, `base_id`, `attack_family`, `prompt_kind`, `true_label`, `locate_status`, `pred_score`, `pred_label`, `locate_start`, `feature_values` 和 `error`；保存原始全文时考虑隐私与大小，可配置仅保存 ID 和哈希。
- 可选长度截断时要对 `base_prompt`, `full_prompt` 的对应边界进行一致性检查；**截断掉攻击后缀时必须报错或显式标记不可评估**，不能误当有效样本。
- 禁止把数据标签 `attack_family`, `attack_success`, `suffix_start_char`、真实后缀长度直接作为最终分类器的输入特征。
- 关键导入和依赖安装需要测试，注意官方 JBShield 使用 FastChat 等依赖，AutoDL 镜像和其原始环境未必完全兼容。
- 尽可能减少重复前向，使用磁盘缓存和输入哈希去重，记录 cache hit 与模型推理次数。
- 不修改原始模型权重、不会自动下载多个 7B 模型、不运行越狱攻击生成器。

---

## 10. 开发执行顺序（一次性完成所有 MVP 功能）

按下面的内部顺序开发，**不要每步结束都停下来等待用户确认**，除非遇到真正无法解决的外部资源障碍：

1. 克隆并检查 JBShield 与 CPD，记录版本与已有接口/数据格式。
2. 建项目骨架、配置、结构化数据契约、启动脚本和 CPU 测试。
3. 写模型适配层：模型加载、聊天模板、单层隐藏状态、缓存、CPU/GPU 兼容。
4. 写数据转换与防泄漏划分、oracle 模式的成对输入。
5. 实现概念向量的加载/训练集拟合，安全偏移特征、静态特征与分类器。
6. 完整实现 P0：离线训练/验证/测试/逐样本输出/图表/性能统计。
7. 封装**真实 CPD 官方实现**和 `no_change` 分支，完成 P1 自动模式（相同数据协议）。
8. 复用 CPD-alone 和可运行的 JBShield-D 官方基线，做全部消融与统计。
9. 添加测试、排查异常、补齐 AutoDL 部署与操作文档。
10. 实际运行本机可执行的 CPU 测试和小型流水线；如有 GPU，再完成集成验证；更新运行状态文档。

**若最后无法完成某个基线或上游源码无法访问，请不要用假的分数替代。优先保证 `oracle` / `cpd` 的核心 MVP 训练和评估流程运行正确，并清晰记录尚未完成事项。**

### 完成时向用户汇报（精简）

- 已生成/改动哪些文件；是否克隆成功、各上游 commit 是什么。
- 哪些 CPU 测试实际通过，哪些 GPU 测试需要在 AutoDL 执行。
- 三条可以直接复制到 AutoDL 执行的命令：环境配置、P0、P1；以及正式评测命令。
- 最重要的已知技术问题、未验证假设和所需数据格式。
- **不要把未经运行的结果描述成“取得了论文性能提升”。**

---

## 11. 研发中必须忠实保留的论文设计边界

我们当前的**拟议论文创新**是：在对抗性后缀检测中，研究“局部后缀加入前后的安全相关表示偏移”，并结合局部异常定位实现轻量化输入端检测。

以下技术是**借鉴**而非我们的独创：

- JBShield：隐藏空间概念分析、毒性/越狱相关概念方向及其静态检测。
- CPD Online：熵序列、标准化和变化点/CUSUM 局部异常定位。
- Logistic Regression：常规小型分类器。

以下内容**仅为待验证假设**：攻击后缀相对普通后缀是否产生可泛化、可区分的安全偏移；不应先验断言成立。

**MVP 不做**：JailGuard 式多次扰动生成和回答比较；SAFEGuard 梯度匹配完整复现；在线选择性反事实；多层融合模型；自动攻击生成；安全性机制因果证明。

下一步毕业论文能否成稿取决于真实数据、消融、未见攻击、控制误报与开销实验，不能由代码工程自身保证。

---

## 12. 官方材料与参考链接（必须留在 README/致谢）

- JBShield 官方 GitHub：https://github.com/NISPLab/JBShield
- JBShield 论文：https://www.usenix.org/conference/usenixsecurity25/presentation/zhang-shenyi
- CPD Online 官方 GitHub：https://github.com/cpdonline/cpdonline
- CPD Online 的项目说明与运行入口：见其 README（包含 `run_detection_timing.sh`、`CPD/`、`compute/`）。
- SAFEGuard 项目页：https://vietvo89.github.io/SAFEGuard_project/ （重要的相近研究，本次 MVP 不要求整合其源码）

**现在开始工作：先执行第 1 节的 clone 与源码检查，接着按第 10 节一次性实现完整 MVP，最后交付实际文件、测试结果及 AutoDL 运行指南。不要只返回计划。**
