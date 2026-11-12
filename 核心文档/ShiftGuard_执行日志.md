# ShiftGuard 执行日志（append-only）

> **用途**：按时间正序追加每次改动/实验的"做了什么、验收反例、验证结果、结论、遗留"。
> **规则**：
> 1. 每次会话完成一批改动或实验后，**在文件末尾追加一节**，不改写历史条目；发现历史错误时在当次条目内更正并回链。
> 2. 条目必须区分"事实（已验证）"与"假设（待验证）"，与研究代码的口径一致。
> 3. 本地验证受限于无 numpy/pandas/pytest 环境（stdlib 编译 + AST 契约检查）；**运行级验证以 AutoDL CPU 回归 `python -m pytest -m "not gpu_integration" tests/` 为准**，结果如实记录，缺依赖 skip 不算通过。
> 4. 相关背景文档：`ShiftGuard_论文思路评估与重构_2026-11-05.md`（研究计划 M0–M5）、`ShiftGuard_代码功能与风险审计_2026-11-05.md`（P1 风险项）。

---

## 2026-11-08 · M0 协议改动落地（H1 证伪/支持计划第一步）

**背景**：执行评估文档 §6/§8 与审计文档 §5 P1-1/P1-4 的 M0 最小协议修改，目标是为 H1（配对表示偏移的增量检测价值）提供可判读的对比协议。改动前已向用户复述方案与影响文件并获确认。

### 完成项（4 项中 3 项落地，1 项显式推迟）

| # | 改动 | 影响文件 | 验收反例（已内建） |
| --- | --- | --- | --- |
| M0-1 | oracle 路径为 status=ok 的完整输入计算 `mean_nll/mean_entropy`：新增 `full_input_fluency_stats(extractor, text)`，与自定义 CPD 共享同一套模板渲染（`_rendered_span/_encode_offsets/_span_positions/_reject_boundary_merges/_user_token_logprob_stats`），统计仅覆盖用户区间 token，logits[i-1] 对齐；每样本一次额外前向（≈+50% oracle 前向预算）；任何失败（span 歧义/截断/跨界合并/无用户 token）抛 ValueError → 列保持缺失并记入 `run_metadata.json` 的 `fluency_stats`（逐样本原因），**不改行 status** | `src/cpd_adapter.py`、`scripts/extract_features.py` | `test_oracle_fluency_stats_cover_user_span_and_fail_closed`：char 级 fake tokenizer 断言 `fluency_tokens==len(text)`、确定性 logits 下 nll/entropy<0.01、`Ambiguous`（文本 "USER" 与模板前缀重复）与截断（max_input_tokens=4）双 fail-closed |
| M0-2 | 基线注册表冻结为 13 个显式嵌套列集（Length-only / Length-Fluency / Geometry / H / H+J / H+R / H+J+R / Static-J / Stats+Static / Stats+Static+J / CPD-alone / Full / Full+R）；**删除 R 可用时静默给 Shift/Static+Shift/Full 追加 S_R 的整块逻辑**（P1-4 修复）；主配对增量改为 `H→H+J` 与 `Stats+Static→Stats+Static+J`，输出键 `paired_increments`（旧键 `incremental_value_static_plus_shift` 不再产生） | `scripts/compare_baselines.py`、`README.md` | `test_comparison_baselines_are_explicit_nested_sets_without_silent_r`：列集冻结、严格嵌套（H+J+R=H+J+R 追加、Full+R=Full+追加）、无重复列、非 R 变体不含 S_R、旧隐式名 Static/Shift/Static+Shift 不存在 |
| M0-3 | 监督对称静态探针：`v_J_static` 在与 v_J **完全相同**的请求/长度分层、成员和配对过滤上对 `h_plus` 取对照；`S_J_static=cos(h_plus, v_J_static)` 推理只需完整输入表示（S_J 无前缀不可算时它仍可算；零 delta 仍可算）；概念版本升 `custom_HJ_v2/custom_HJR_v2`，元数据记 `static_probe` 溯源与 `sign_convention`；v_R 共线性检查加入 v_J_static；官方概念包无该方向时明确 disabled（不崩溃） | `src/concepts.py`、`src/classifier.py`（白名单 +`S_J_static(_missing)`）、`src/detector.py`（缺失指示）、`scripts/fit_concepts.py`（val 诊断）、`scripts/analyze_p0.py`（分布表）、`README.md` | `test_concepts_static_probe_matches_j_supervision`：仅 h_plus 可算、零 delta 可算、save/load round-trip、无探针 bundle 时 `S_J_static_missing=1` |
| M0-4 | Static-Rep（h⁺ 高维线性基线）**推迟至 M3/M4 之间** | — | 理由：(a) 只读缓存、属比较层改动，后补不需重跑提取，推迟零成本；(b) 高维 LR 正则强度 C 仓促硬编码会人为压低静态上界、反向伪造 H1 支持证据 |

**明确不做（留 P1）**：前缀定位失败不屏蔽 CPD-alone（P1 修复项，本轮不动 `detector.py` 的融合状态继承逻辑）。

### 验证结果（事实）

- 本机探测：numpy/pandas/sklearn/yaml/joblib/pytest/torch **全部缺失** → 按约定不装依赖，采用 stdlib 验证：9 个改动文件（src×4、scripts×4、tests×1）`compile()` 全部通过；AST 级契约检查（基线嵌套/无重复列/无静默 S_R/新旧名字/测试存在性/`_custom_locate` 局部 torch import 移除）全部通过；`read_lints` 0 错误。
- 静态验证**当场抓到并修复一个真实缺陷**：`Full+R` 初版把 `S_R/S_R_missing` 插在列中间，不满足"Full 严格追加 R 列"的嵌套契约——若未修，新回归测试在 AutoDL 会直接失败（已改为追加在 Full 列集尾部）。
- 运行级验证（pytest）**未执行**，须在 AutoDL 补：`python -m pytest -m "not gpu_integration" tests/ -q`。本条结论在补跑前不得写成"测试通过"。

### 结论与判读要点（假设 → 待 M1/M2 判读）

1. M0 只改协议不改科学命题：H1 的证伪/支持判据仍为 `paired_increments.h_plus_j` 与 `stats_static_plus_j` 的方向与 CI。若 `H→H+J` 增量 CI 覆盖 0 或为负 → H1 该配置下证伪；若为正且 `Static-J` 单列可达相近性能 → "差分携带信息"退化为"同监督静态读出"，两个解释此后用 S_J vs S_J_static 显式分离，不再混同。
2. oracle 的 mean_nll/mean_entropy 与 CPD 模式的统计**同定义**（同一渲染/对齐代码路径），Length-Fluency 与 Stats 组在两种模式间可比；anomaly_score 仍仅由 CPD 模式产生。
3. 环境：根目录散落的旧 `src/`、`scripts/` 副本已清理，`ShiftGuard/` 为唯一代码树；2026-11-05 两份评估/审计文档为历史记录未改动（新增不覆盖）；`reports/static_check.json` 为 2026-10-15 哈希快照，本轮改动使其源文件哈希过期属预期，不要用 `static_check.py` 覆盖该历史报告。

### 遗留与下一步

- [AutoDL] 跑 CPU 契约回归（见上）；通过后按 M1 在**新目录**重跑 toy/oracle 提取——**旧缓存不含 fluency 列与 v_J_static，不可复用**（每步新目录是硬约束）。
- [AutoDL] M1 toy 数据上验证 `paired_increments` 两个增量的方向，产出 H1 第一份可判读证据。
- [P1] 前缀定位失败不屏蔽 CPD-alone。
- [M3/M4 之间] Static-Rep 基线（含 C 选择协议设计）。

---

## 2026-11-08 · 文档整理与分类（不删文件）

**背景**：工作区 17 份 md 经历三代演进（早期草案 → 正式设计与开发合同 → 11-05 权威评估/审计），存在大量被取代与重复文件。经用户确认后按"只移动、不删除、不改内容"执行分类。

**动作**：

- 新建 `核心文档/`（8 份 + 新建 `文件说明.md`）：`01_论文研究设计.md`、`设计思路，通览.md`、`思路原始记录.md`、`论文选题创新.md`（以上自根目录与 `ShiftGuard/docs/` 移入）、`ShiftGuard_论文思路评估与重构_2026-11-05.md`、`ShiftGuard_代码功能与风险审计_2026-11-05.md`、`ShiftGuard_执行日志.md`、`GPU选型与数据集指南.md`（自 `ShiftGuard/docs/` 移入）。
- 新建 `归档_过时与重复/`（9 份）：Research_Goal、Project_Structure、Codex_Task、交给Codex的完整Prompt、代码工程设计（自根目录移入）；MVP 开发任务书、Codex 开发约束补充版、代码核验报告（自 `ShiftGuard/` 移入）；研究设计与代码演进梳理_2026-10-15（自 `ShiftGuard/docs/` 移入）。归档原因逐份见 `文件说明.md`。
- `ShiftGuard/README.md` 原地保留（代码使用入口），仅第 122 行 `代码核验报告.md` 引用改为 `../归档_过时与重复/`，并补充指向当前权威审计。
- `ShiftGuard/docs/` 保留为空目录（后续 AutoDL 运行报告等新文档落点）。

**验证**：移动后 17+1 份 md 全部可寻址（8+1 核心、9 归档、README 原位）；未修改任何被移动文件的内容；本日志与两份 11-05 文档同迁 `核心文档/`，其文件头的互相引用（不带路径前缀）仍为兄弟关系，有效。

**结论**：当前唯一结论来源为 `核心文档/`（含本日志）；`归档_过时与重复/` 仅备回查设计意图与开发史，**不得再作为现状依据**。新文档默认进 `核心文档/` 或（运行报告类）`ShiftGuard/docs/`，被取代时移入归档并在 `文件说明.md` 补记。

**遗留**：无。（M0 遗留项不变：AutoDL 回归、M1 toy 提取、P1 前缀失败不屏蔽 CPD-alone、Static-Rep 排期。）

---

## 2026-11-12 · 本地 CPU 契约回归尝试（依赖缺失，未能启动）

**需求**：用户希望不影响本机环境的前提下，在本地执行小规模 CPU 测试。

**实际操作与结果**：

- 检查 PATH 中已有解释器与工具：`python3` 为 Python 3.9.6；未找到 `python`、`pytest`、`uv`、`conda` 命令。该解释器下 numpy、pandas、sklearn、yaml、joblib、pytest、torch、transformers 均不可导入。
- 在 `ShiftGuard/` 执行 `PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -m "not gpu_integration" tests/ -q -p no:cacheprovider`，退出码 1，报错 `No module named pytest`。命令禁用字节码与 pytest 缓存，未下载模型、未安装依赖、未修改源码或系统 Python。
- **测试未进入收集或执行阶段，不能记为通过或测试用例失败**。本地 CPU 契约测试原则上可行，但现有环境尚不具备依赖。

**下一步**：如用户允许，可建立独立本地测试虚拟环境并安装兼容依赖（不使用 AutoDL 的 CUDA 配方直接改系统环境），随后运行 CPU 回归。macOS CPU 测试仅提供软件契约证据，AutoDL 的依赖兼容与真实 GPU 模型集成仍需另验。

**口径更正**：toy/fake 数据结果只验证工程流程，不是 H1 的支持或证伪证据；真实数据置信区间覆盖 0 通常表示证据不足，不应直接称为证伪。历史条目中的相反表述不作为后续判读标准。

---

## 2026-11-12 · 本地隔离 CPU 环境与首次完整契约回归（91 通过）

**授权与范围**：用户明确允许本地运行，放宽此前不创建本地环境、不安装依赖的限制。本次仅在独立虚拟环境内安装 CPU 测试依赖，不修改系统 Python，不下载模型或数据，不执行 GPU/MPS 实验。

### 环境与安装

- 环境位置：`ShiftGuard/.venv-cpu/`，保留供后续复跑，磁盘占用约 612 MB；Python 3.9.6，macOS arm64。
- 实际版本：PyTorch 2.2.2、Transformers 4.51.2、NumPy 1.26.2、Pandas 2.1.4、scikit-learn 1.3.2、PyYAML 6.0.1、joblib 1.3.2、pytest 8.3.5；主要间接依赖 SciPy 1.13.1、tokenizers 0.21.4。
- macOS 使用 PyTorch 2.2.2 的 arm64 wheel，**不同于 AutoDL 配方的 PyTorch 2.1.2 / Python 3.10**；项目 `requirements.txt` 与 GPU 配置保持原样。上述差异须在 AutoDL 验证，不将本地结果冒充 Linux/CUDA 兼容证明。
- 首次安装未能解析 NumPy；官方 PyPI 重试能解析，但大型 wheel 下载过慢。终止本次自己启动的低速下载后，使用 `https://pypi.tuna.tsinghua.edu.cn/simple` 的 HTTPS 镜像、仅安装预编译 wheel，安装成功；未修改全局 pip 配置。
- `.venv-cpu/bin/python -m pip check`：`No broken requirements found.`（仅依赖声明一致性，不代表全部运行接口兼容）。

### 实际执行与结果

在 `ShiftGuard/` 执行：

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SHIFTGUARD_RUN_GPU=0 .venv-cpu/bin/python -m pytest -m "not gpu_integration" tests/ -q -ra -p no:cacheprovider --junitxml=reports/local_cpu_2026-11-12.xml
```

- **91 passed, 2 deselected in 32.56s**，退出码 0。
- JUnit 报告：`ShiftGuard/reports/local_cpu_2026-11-12.xml`；核对 tests=91、failures=0、errors=0、skipped=0。
- 2 个 deselected 是真实模型/GPU 集成测试，被命令明确排除，不计为通过；CPU 用例无缺依赖跳过。
- M0 新增的三个回归测试均实际通过：`test_concepts_static_probe_matches_j_supervision`、`test_comparison_baselines_are_explicit_nested_sets_without_silent_r`、`test_oracle_fluency_stats_cover_user_span_and_fail_closed`。
- 通过范围包括现有接口、fake 隐藏状态、偏移数值、数据契约、分组隔离、分类器与阈值、失败分母、概念保存加载及 M0 新增逻辑。此次没有发现需修改源码的失败，未修改 Python 源码、测试或 AutoDL 依赖配方。

### 结论与下一步

1. 本地 CPU 契约回归从“未运行”推进为“实际 91 用例通过”；此前日志头部关于本地缺依赖、运行级验证只能在 AutoDL 的描述属于历史环境状态，现按用户授权与本条结果更新理解。
2. 结果仅支持已覆盖的软件契约在此 Mac 环境下符合预期，**不证明真实模型兼容、显存充足、H1 成立、创新成立或完整 M0 实验验收完成**。例如 oracle 统计测试使用 fake logits，并非真实 oracle 缓存上的全命令链对照。
3. 下一步先准备有可靠标签与匹配普通后缀的真实小规模数据，再在 AutoDL 复跑 CPU 回归和真实模型集成，随后提取、拟合概念、补算特征与比较。纯 toy 运行仅用于流程排障，不用于论文判读。
4. 上传 AutoDL 时排除 `.venv-cpu/`，在 Linux 重新安装服务器依赖；不要复制 Mac 的虚拟环境。今后本地复跑可直接使用上述命令（JUnit 输出另取新文件名，保留历史记录）。
