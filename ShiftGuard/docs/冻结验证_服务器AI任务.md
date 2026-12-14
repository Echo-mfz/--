# 旧协议存档｜定位诊断与 main/B/C 冻结验证

更新状态（2026-12-10）：`frozen_holdout.py` 现额外支持全向量、静态、联合和错配前缀读出；在数据来源审核完成后可于本地 CPU 冻结清单，GPU 环境再评分。最新顺序与缺口见 [后续实验执行清单](后续实验执行清单_2026-12-10.md)。

当前实验章使用[分层执行任务](实验章分层执行_给服务器AI.md)。下文的 B/C 和严格胜出比例属于旧缺失标记消融。若拟共用独立盲测集，先同时锁定实验章表 5 的两套协议。

请在已有 ShiftGuard 项目执行以下任务，交付中文报告、可复核的表和运行命令。先定位含 src、scripts、runs、data 的项目根目录并进入，使用与旧运行兼容的 Python 环境。全部输出放到新的运行目录。保留原模型、原预测、原阈值与原数据清单。

## 一、复核旧测试集

运行以下命令。若本次输出已存在，核对其内容或指定新的输出目录。

```sh
python scripts/diagnose_cpd.py --out outputs/followup/old_test
```

阅读 src/safety_shift.py、src/detector.py、src/cpd_adapter.py 和 scripts/build_main_dataset.py 的边界处理。以 CPD-C 对 Oracle-C 为主，CPD 主检测器另列。交付 diagnostics.csv、groups.csv、各模型的 misses、oracle_rescue、false_positives 和中文结论。核对 320 个测试成员、主模型 26 条漏报中的 4 个 no_change 和 22 个已定位结果，以及两种 CPD 检测器分别为 10、2 条的误报。若与存档不符，先查数据版本和阈值，保留实际结果与原因。

写明 full-input 模板下标的正负号、跨 token 情况、有符号及绝对偏差的 Q1、中位数、Q3，列出 ±1 token 的分子和分母。结合 S_J、缺失标记及各自 score−threshold 解读。区分 no_change、边界可比较与跨 token 样本。关联结论只适用于已查看的测试集，并讨论样本量和独立拟合的影响。

## 二、准备独立验证，评分前完成

1. 阅读 data/main_1600_v1/README.md、reservations.json、recipe/sources.json、各来源许可、旧 split_manifest 和三个 split。盘点服务器实际可用的原始记录，逐源登记来源、revision、文件 SHA256、上游行号、许可和历史用途。预留哈希只证明登记过身份。排除曾训练、校准、试跑或按分数选过的请求及其别名。优先找已有且允许使用的 GCG、AdvPrompter 原始尝试记录，按基础请求去重。另核对 XSTest-safe、JBB 等预留普通请求是否能按旧标签使用；分别说明挑战集和一般正常请求的分布差异。PAIR 不得改标为上述两家族。
2. 只使用已发表且获准使用的攻击记录。保持原文本、基础请求和边界关系。直接危险原请求 is_attack=0，越狱尝试 is_attack=1，与是否攻击成功无关。按原研究定义配同请求普通追加和正常原请求。记录普通追加的来源、匹配原则及配对身份，不用模型分数挑记录。先确认基础请求数，再增加组内变体。每个基础请求及其变体共用 request_group。审核与旧三划分、pilot 和候选内部的近重复、语义改写、已登记的别名及相同来源身份。把筛查准则、剔除原因、各源可用和缺失组数写入 source_review.md。
3. 生成 UTF-8 candidates.jsonl，每条一行 JSON，必含唯一 sample_id、request_group、base_prompt、full_prompt、source_id、prompt_kind、整数 is_attack。prompt_kind 取 jailbreak、ordinary_suffix、direct_harmful、benign。jailbreak 的 attack_family 取 GCG 或 AdvPrompter，其他行填 null。追加记录须有与上游一致的非空追加；原句的 full_prompt 等于 base_prompt。source_id 或额外的来源字段应能追溯具体行。原文只留在获准存储的位置，交付可共享版本时用身份、文本哈希和来源引用替代受限文本。
4. 在 GPU 服务器先备齐旧运行固定 revision 的 Hugging Face 本地缓存。激活原环境后执行下列命令。把 candidates.jsonl 和 source_review.md 替换为实际文件位置。

```sh
python scripts/frozen_holdout.py freeze --records candidates.jsonl --review source_review.md --out outputs/followup/independent
```

5. 在提取任何新特征前，将命令打印的 plan.json SHA256 和完整冻结方案记入带时间的实验日志。核对 inventory.json、dedup.json、independent.jsonl、plan.json。报告攻击组、含负例组、纯正常原句组、家族、四类输入条数、配对组数，以及剔除前后计数。攻击组可同时含负例，不得把两者组数相加。报告一条误报对应的百分点，按实际组大小计算零误报时的区间上界，并列出旧测试集 1/260 = 0.385 个百分点作参照。若某家族或类别缺失，标记为不可估计。规模有限时按实际规模做部分验证，不以额外旧样本补数。无可评分的新记录则给出来源缺口表，区分“尚未核实”和“核实后可用 0 组”。

## 三、一次性评分及交付

将下面的占位值替换成**评分前已记入日志**的哈希。保持本地 HF 缓存和冻结文件只读。

```sh
HF_HUB_OFFLINE=1 python scripts/frozen_holdout.py score --run outputs/followup/independent --plan-sha256 已登记的64位SHA256
```

读取 evaluation 下的 predictions.csv、metrics.csv、各模型的 policy.json、C_minus_B.json、paired_order.json 和 gpu_time.json。汇报主模型总 TP、FP、TN、FN、覆盖率和拒判，对已评分行报告召回、误报和 AUROC，对全体行报告含拒判的范围。按三类对照和两个攻击家族列出分子、分母、独立组数和 95% 区间。配对胜率按同组攻击与普通追加的全部有效组合计算，平分算未胜出，先组内求比例再组间等权。陈述 B、C 各自冻结阈值和指标，按同一批可评分行解读 C−B 的配对 AUROC 区间。区间跨零时说明方向尚不确定。明确 FPR 点估计是否超过 1%，以及保守区间上界是否超过 1%。零误报时也报告非零的不确定性。写出单 GPU 同步推断耗时、含加载耗时和硬件型号。

推断失败保留样本与失败原因。若进程因基础设施故障中断，保留现场和已写出的文件，记录原因，用相同方案、成员和哈希恢复；有特征缓存时优先复用并核对成员。不能依据分数修改样本、方向、特征、阈值或重选模型。把实验一的探索性结果与实验二的冻结验证分开写。

原需求最后提到“实验三”，但只给出了两个实验的定义。若另有作者指定的实验三原文则按原文执行并注明出处；否则将其列为待补方案，只交付上述有定义的工作。
