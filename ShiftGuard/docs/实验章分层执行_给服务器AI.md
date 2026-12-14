# 可直接发给服务器 AI 的任务

更新状态（2026-12-10）：本地已完成的部分及最新待办以 [后续实验执行清单](后续实验执行清单_2026-12-10.md) 为准；下文保留原始服务器执行说明。

请按项目根目录旁的《核心文档/ShiftGuard_实验章规划_CCF-A对标版.md》和《核心文档/ShiftGuard_当前模型实验结果与后续安排.md》推进实验。**本次先完成 Mistral-7B-Instruct-v0.2 在现有 main_1600_v1 上的缺项**。下文按先后顺序执行。

## 1. 核对 CPU 结果

进入含 `src/`、`data/`、`runs/` 的 ShiftGuard 目录。激活项目 Python 环境。本地复现环境为 Python 3.9、NumPy 1.26.2、pandas 2.1.4、scikit-learn 1.3.2、SciPy 1.13.1（绘图用 SciPy ≥1.11）。需要两个 `runs/main1600_{cpd,oracle}_2026-11-18` 的 semantic/concepts 缓存、旧评估、CPD 的 p0/baselines、旧 `j_missing_ablation_2026-11-18` 和冻结的数据目录。上传 Git 仓库时要单独确认服务器已有被忽略的 runs 文件。

优先读取 `reports/chapter_current/`。如要复现，在一个新的输出目录运行：

```sh
python -m pytest -q tests/test_chapter.py
python scripts/chapter_current.py --out outputs/chapter_mistral_cpu
```

以 protocol.json 的 manifest 哈希、实际特征列、表 2A 的 30 个正常成员和每行各自的阈值为准。抽查逐样本分数、训练组与测试组互斥、两种模式完整向量一致、错配前缀来自训练侧其他组。用 table3_deltas.csv 中 second 减 first 读取主对比：static → both。旧缺失消融的 B→C 用原名称单列。图 1 和表 3 的组内胜率并列计半胜。若结果不同，保留现场，按成员、缓存哈希、sklearn 版本、特征顺序逐项定位。

## 2. 优先完成现有模型的 GPU 补项

在有固定 revision 权重和原始授权输入的 CUDA 环境执行。以下命令使用仓库中已交付的 CPU 结果；如果使用刚重跑的产物，统一把 chapter-run 改成 outputs/chapter_mistral_cpu。确认该目录包含 protocol.json 和 full_vector.joblib。input-source-dir 指向原数据 README 说明的哈希固定的公开文件。输出目录不能与既有运行共用。

```sh
HF_HUB_OFFLINE=1 python scripts/chapter_gpu.py ppl --chapter-run reports/chapter_current --input-source-dir data/main_1600_sources --out outputs/chapter_mistral_ppl
HF_HUB_OFFLINE=1 python scripts/chapter_gpu.py timing --chapter-run reports/chapter_current --input-source-dir data/main_1600_sources --out outputs/chapter_mistral_cost
```

比较同一 token 范围重算的全局 PPL 与旧缓存的全局 PPL，按 sample_id 核对差异。核对窗口定义（16 token，步长 1，取最大窗口均值 NLL 的指数）。记录 val 阈值、表 2A/2B 分母、失败原因与指标。成本表从三份 timing.json 提取相同输入的端到端 P50、P95、每条前向次数的分布、实测峰值 allocated 显存和成功/尝试条数；注明型号、精度、warmup 和计时是否含加载。另记本次作业实际占卡起止时间。缺模型、缺原始输入或显存不足时写出具体文件、版本和影响的表格行。

接下来核验官方 CPD Online 和 JBShield-D 的作者实现、支持模型和校准数据。优先在作者支持的配置上核对输出，再单列 Mistral 移植改动。记录版本、许可证、输入角色、额外训练/校准信息、是否知道家族、输出是连续分数还是离散决策，以及源码/权重能否取得。统一输入成员、只用训练/验证侧配置；无法复现的方法列明具体原因，离散方法仅报原生工作点。将本地 CPD、同方向静态行、完整向量探针和官方行保留各自名称。

## 3. 盘点后续数据，先交付清单

当前轮只做数据盘点和协议登记。分别统计可用的新基础请求组、家族、自然普通追加、直接危险和正常原句。登记来源行、许可、上游模型及哈希，排查 pilot、旧 train/val/test 和全部基线校准成员的精确/近重复。说明哪些身份仅在 reservations.json 中登记、哪些有可用原文、哪些仍缺许可或人工核验。把 1,000 正常校准、1,000 正常盲测和独立攻击列成三个独立来源台账，报告实际缺口。

正式外测先补齐全向量与同方向读出的在线打分和冻结哈希，核验旧缓存分数一致；面板 I 使用旧阈值，面板 II 仅在另设的正常校准池选择阈值。若共用盲测，先锁定两套协议、成员、失败策略、D−B、半胜计分及置信区间。现有 frozen_holdout.py 实现旧 main/B/C 的单面板协议。第二模型按 Llama-2-7B-Chat 独立拟合，排在 Mistral 的缺项与外测登记之后。

本轮交付一页中文进度表，逐项标记“缓存已复现 / GPU 本次实测 / 仅有代码 / 缺输入或授权 / 尚未开展”，附命令、输出目录、实际分母。所有 main1600 测试结果均标为已查看测试集上的开发证据。不要因正式外测缺数据而搁置当前模型可以完成的工作。
