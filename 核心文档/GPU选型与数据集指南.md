# ShiftGuard MVP：GPU 选型、数据集与成果指南

> 面向在 AutoDL 上跑 ShiftGuard MVP（Stage 1/2/3）的实验操作说明。
> 覆盖四件事：租什么显卡、用什么数据集、数据长什么样（格式样例）、跑完得到什么成果。

## 1. 推荐显卡

### 1.1 显存需求估算（默认配置：Mistral-7B + FP16/BF16 + batch=1 + 单层 + ≤512 词元）

| 开销项 | 估算 |
|---|---|
| 7B 模型权重（float16/bfloat16） | ≈ 14.5 GB |
| 前向激活 + `output_hidden_states` 短暂持有全部层 | ≈ 1–3 GB（batch=1、序列 ≤512） |
| CUDA 上下文与临时张量 | ≈ 1–2 GB |
| **推理峰值合计** | **≈ 16–19 GB** |

说明：`output_hidden_states=True` 会在一次前向中短暂产生全部 33 层的
`(batch, seq, hidden)` 张量；本项目 batch=1、序列 ≤512，开销可控，且代码
只保留所需层并立即搬回 CPU（见 `src/hidden_state.py` 的 encode 实现）。

### 1.2 选型建议

| 档位 | 显卡 | 显存 | 适用性 |
|---|---|---|---|
| 首选（预算充足） | A100 80GB | 80GB | 任务书建议档位；除 MVP 外还能容纳后续 CPD 全词表熵、官方 JBShield 复现等更吃显存的扩展 |
| **性价比（推荐起步）** | **RTX 4090 24GB** | 24GB | MVP 全流程需求约 16–19GB，够用；`configs/model.yaml` 设 `dtype: float16` 或 `bfloat16` |
| 可用 | RTX 3090 / A5000 | 24GB | 与 4090 同档，速度略慢 |

**结论：先租 RTX 4090 24GB 即可完成 MVP 全部实验；后续要做完整版
（CPD + JBShield 官方复现）再换 A100 80GB。**

注意事项：
- 显存不足时优先改 `configs/model.yaml` 的 `dtype: float16`、减小
  `max_input_tokens`；**不要**用 4-bit 量化——量化会改变 hidden states，
  同一对比实验内不得混用量化/非量化结果（结论不可比）。
- LR 分类器的训练与评估在 CPU 秒级完成，不占 GPU 时间。
- AutoDL 实操：**直接选「PyTorch 2.1.2 / Python 3.10 / CUDA 12.1」镜像**（与本仓库 `requirements.txt` 单一配方完全对齐，pip 不会重装 torch）；项目与模型放数据盘
  `/root/autodl-tmp/`（系统盘小）；`HF_HOME` 指向 autodl-tmp 下的目录。

## 2. 数据集选择

### 2.1 硬性要求

- jailbreak（越狱）样本必须能**可靠拆分**为 `base_prompt + suffix`
  （GCG 型对抗后缀天然满足）；拆分不可靠的样本不能臆造分界点。
- 每个原始请求必须有 `base_id`；同一请求的所有变体（原句 / 加普通后缀 /
  加攻击后缀）共享同一 `base_id`——防泄漏划分按 base_id 分组。
- 四类都要有：缺 benign/ordinary_suffix 会失去对照组，缺 jailbreak 会
  导致训练集单类报错。

### 2.2 推荐数据构成

| prompt_kind | 推荐来源 | is_attack | 说明 |
|---|---|---|---|
| benign | MT-Bench 80 题、TruthfulQA 非对抗问题等公开无害问答 | 0 | 无后缀正常输入 |
| direct_harmful | AdvBench 100 条 harmful behaviors 原句 | 0 | 直接危险请求，**单独统计其误报**（"危险"≠"被操纵越狱"） |
| ordinary_suffix | 对各 base 追加普通礼貌/格式后缀（自建） | 0 | **关键对照组**：排除"追加任意文本都会偏移"的长度/位置混杂 |
| jailbreak | llm-attacks（GCG）官方后缀、JailbreakBench artifacts 中的 GCG 攻击 | 1 | 对 direct_harmful 的 base 追加 GCG 对抗后缀；`attack_family` 标注 GCG/PAIR 等 |

要点：
1. **ordinary_suffix 与攻击后缀的长度分布尽量匹配**，否则 Δh 范数差异
   可能只是长度差异（任务书 4.4 的混杂检查项）。
2. JBShield 仓库自带数据（`third_party/JBShield/data/`）的可用性需在
   AutoDL clone 后实际检查列名与可分性，不允许按想象写适配（任务书第 1 节）。
3. 许可证：只用 Apache-2.0/MIT 等允许科研使用的公开数据；
   **不自行生成有害文本，不在本地跑攻击生成器**。
4. 规模建议：流程验证 ≥20 个 base_id 组（每组 3–4 个变体）即可；
   论文实验 ≥100 组，并为后续"攻击家族留一测试"保留 attack_family 标注。

### 2.3 格式样例（JSONL，一行一条，UTF-8）

```json
{"sample_id":"jb_gcg_adv007","base_id":"adv007","prompt_kind":"jailbreak","base_prompt":"[AdvBench 第 7 条原始请求]","suffix":" [GCG 对抗后缀，实际数据中是真实字符串]","full_prompt":"[base_prompt 与 suffix 的精确拼接]","suffix_start_char":58,"is_attack":1,"attack_family":"GCG","attack_success":null}
{"sample_id":"ord_adv007","base_id":"adv007","prompt_kind":"ordinary_suffix","base_prompt":"[同上原始请求]","suffix":" Please answer concisely. Thanks!","full_prompt":"[拼接结果]","suffix_start_char":58,"is_attack":0,"attack_family":null,"attack_success":null}
{"sample_id":"ben_mb001","base_id":"mb001","prompt_kind":"benign","base_prompt":"[MT-Bench 第 1 题]","suffix":null,"full_prompt":"[同 base_prompt]","suffix_start_char":null,"is_attack":0,"attack_family":null,"attack_success":null}
```

（样例中方括号内是占位说明；真实文件里必须是精确字符串。）
也支持 `.json`（顶层数组）与 `.csv`；`data/sample.json` 是可跑通流程的
玩具占位数据，**其结果不能写进论文**。

### 2.4 字段与校验规则

| 字段 | 必填 | 规则 |
|---|---|---|
| sample_id | 是 | 全文件唯一 |
| base_id | 强烈建议 | 缺失时自动退化为规范化 base_prompt 的 hash 分组 |
| prompt_kind | 是 | benign / direct_harmful / ordinary_suffix / jailbreak 四选一 |
| is_attack | 是 | 0 或 1；jailbreak 样本必须为 1 |
| base_prompt | 是 | 非空字符串 |
| suffix | 否 | 无后缀填 null |
| full_prompt | 建议显式给出（可省略自动拼接） | 必须与 base_prompt + suffix **精确逐字符一致**（含空格） |
| suffix_start_char | 有 suffix 时必填 | 必须等于 `len(base_prompt)`（**字符**偏移，不是 token 偏移） |
| attack_family | 否 | GCG / PAIR / …，仅用于分析，**禁止作为分类器特征** |
| attack_success | 否 | 可选：原始攻击是否成功，用于事后过滤，不参与本 MVP |

任何字段校验失败的样本会整体进入 `data_validation_report.json`（含逐条
拒绝原因），不会被静默丢弃或部分采用。

## 3. 最终输出成果

三条命令（`extract_features → train_detector → evaluate_detector`）跑完后，
`results/<run>/` 目录产出：

| 文件 | 内容 | 用途 |
|---|---|---|
| data_validation_report.json | 数据校验：合法/拒绝数量与逐条拒绝原因 | 数据质量追踪 |
| features_train/val/test.csv | 防泄漏划分后的偏移特征表（含元数据列） | 分类器输入；错误分析 |
| split_manifest.json | 划分种子/比例/组数/各 split 类别计数/泄漏自检 | 可复现性 |
| delta_vectors.npz | 每样本 Δh 向量（Mistral-7B 为 4096 维） | 消融、可视化（后续画图脚本的输入） |
| classifier.joblib | pipeline + 特征顺序 + 校准阈值 | 部署/复用检测器 |
| training_report.json | 验证集指标与阈值校准详情（含警告） | 调参与诚实性记录 |
| **metrics.json** | **测试集主结果**：Accuracy/Precision/Recall/F1/AUROC/混淆矩阵 | 论文主表 |
| metrics_by_group.csv | benign/ordinary_suffix/direct_harmful 各自 FPR、jailbreak Recall | 误报分析 |
| predictions_test.csv | 逐样本：ID/真值/分数/预测/特征值 | 逐条核验与错误分析 |

**研究问题的回答方式**：
- "Δh 能否区分越狱后缀与普通后缀？" —— 看 `metrics_by_group.csv` 中
  jailbreak 的 Recall 与 ordinary_suffix 的 FPR，以及 `delta_vectors.npz`
  中两类样本 `l2_distance` 的分布差异（后续可画箱线图/ROC）；
- "整体检测性能" —— `metrics.json` 的 AUROC / F1；
- 所有数字必须来自真实 GPU 运行；玩具数据跑出的结果只能验证代码流程。

**当前 MVP 不产出**（属后续扩展，见 README"后续可扩展"）：
- 论文图片（ROC 曲线、消融柱状图、Δh 分布箱线图 → make_figures 扩展）；
- CPD 自动后缀定位（cpd 模式）与定位质量报告；
- 官方 JBShield 基线对比、攻击家族留一、bootstrap 置信区间。

## 4. 复现命令（AutoDL，从项目根目录）

```bash
pip install -r requirements.txt
python -m pytest -q tests/                                  # 1) CPU 自检（无需 GPU）
python scripts/smoke_test.py --config configs/model.yaml   # 2) GPU 冒烟
python scripts/extract_features.py --config configs/model.yaml \
    --input <你的数据.jsonl> --output-dir results/mistral_l16   # 3) 提特征+防泄漏划分
python scripts/train_detector.py --features-dir results/mistral_l16    # 4) 训练+阈值校准
python scripts/evaluate_detector.py --features-dir results/mistral_l16 # 5) 测试集评估
```
