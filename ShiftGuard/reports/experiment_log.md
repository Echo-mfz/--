# ShiftGuard 统一实验日志

每轮追加独立编号，不覆盖历史。engineering_pilot，当前test已观察，不是新独立确证证据；攻击成功标签全未知，候选不等于成功越狱。

## EXP-001 — 修复前 oracle pilot（原始产物回核）

- 日期：2026-11-17；起初日志为空；专用文件写入接口两次失败后，使用已安装Python标准库写入并检查。
- 目的：保存旧实验事实，建立流畅度修复工程基准。
- 配置：mistralai/Mistral-7B-Instruct-v0.2，revision=63a8b081895390a26e140280378bc85ec8bce07a；CUDA FP16；hidden_states下标16/4096维；输入上限512；chat template和generation prompt开启，system=null；oracle；seed42/LR C1/验证经验FPR目标0.1；主列S_H,S_J,S_J_missing；engineering_pilot/confirmatory=false，formal=true仅为来源校验。
- 数据：冻结/root/autodl-tmp/ShiftGuard/data/pilot_20/prepared/；120条/40请求组；train76条/24组/14攻击62非攻击；val20条/8组/2攻击18非攻击；test24条/8组/4攻击20非攻击；实际执行load_frozen/load_feature_run核对来源、成员、配置、文件哈希。
- 源码改动：此时只补录日志，未修改旧产物和数据；项目无Git元数据，旧commit未知。
- 实际执行项：旧产物包含extract_features→fit_concepts→apply_concepts→train_detector→evaluate_detector→analyze_p0及内部基线；历史退出码未核验，不称为本次执行。此次读取JSON/CSV/缓存索引、计算哈希，并用真实离线tokenizer复现。
- 提取：几何120/120 ok；缓存120条；minus/plus截断true数0；流畅度120尝试0成功，全部Tokenizer merged text with template boundary；旧CSV没有mean_nll/mean_entropy列，即全120缺失。
- 主检测器：val阈值0.8091754079747498，val FPR0/TPR1；18负例2正例，FPR分辨率1/18，无总体FPR保证。test24/24有效，AUROC1/Recall0.5/FPR0/Precision1/F1=0.6666666667；TN20 FP0 FN2 TP2。

|旧基线|AUROC|Recall|FPR|Precision|F1|
|---|---:|---:|---:|---:|---:|
|Length-only|0.8|0|0|未定义，无正预测|0|
|Geometry|0.675|0.5|0.4|0.2|0.285714|
|H|0.5375|0|0.2|0|0|
|H+J|1|0.5|0|1|0.666667|
|Static-J|0.9875|0.75|0|1|0.857143|

- 配对增量：H→H+J ΔAUROC0.4625，组bootstrap95%CI=[0.1666667,0.7878788]，995/1000有效，对齐24条8组；Stats+Static→Stats+Static+J无法验证。
- 异常/不可用：Length-Fluency、Stats+Static、Stats+Static+J缺流畅度；H+R/H+J+R缺S_R（无独立可信拒绝对照）；CPD-alone缺anomaly_score；Full缺流畅度和自动CPD字段anomaly_score/shift_missing/localization_no_change；Full+R另缺S_R。JBShield-D官方检测器未整合；SAFEGuard未复现，无模拟分数。P0无法验证：ordinary_suffix测试组8<最低10，successful_attack/failed_attack各0<10。
- 真实复现：首样本pilot:attack:000:base用户区间[11,90)，首token ▁Write offset[10,16)，越界rendered[10:11]仅模板空格。旧规则一律拒绝边界合并。
- 结论边界：小规模描述性工程结果，无自动CPD、成功越狱、因果或创新证据，已观察test不可充当新独立测试。
- 产物绝对路径：/root/autodl-tmp/ShiftGuard/runs/pilot_2026-11-17/（geometry/concepts/semantic/eval/p0/p0/baselines）。指标依据semantic/classifier.training_report.json、eval/metrics.json、p0/baselines/comparison.json；失败依据geometry/run_metadata.json及representation_index.json。
- manifest_hash=ef32e65d1ca7dd64c437562cd86a1011df8446ee87f023b793a02f0edefe850f；geometry配置hash=8514472b52636f0e2d2e6ff3f4f057c325b6cad0466e833b5960549e07e27a9f；旧representations.npz SHA256=00617c7ac7a3a5ef569fff16beaf37d21f6dc9fb2a73128c729d428850101800。
- 防覆盖锚点：目录按相对文件路径排序，逐文件SHA256组成list，对json.dumps(list,sort_keys=True)的UTF8计算SHA256；旧实验目录树137eb886e25be16c7530441c170062d9fb5b3651352da9bc7f3cc1a7586e98d2；prepared目录树27f501711e432796dcdb7c8d2a2946657a847a008242231c360a963994c8de32，重跑后需一致。

## EXP-002 — 流畅度边界修复后的完整 oracle pilot

- 日期：2026-11-17（GPU任务UTC04:57:36–04:58:39，本机12:57:36–12:58:39）；目的：修复模板空白合并导致的统计缺失，补齐既定pilot基线，不做独立确证。
- 配置：与EXP-001模型revision/FP16/层16/4096维/上限512/chat template/system=null/seed42/C1/经验FPR目标0.1一致；主列仍S_H,S_J,S_J_missing；oracle、engineering_pilot、confirmatory=false。新semantic配置仅concepts.path指向新运行，故配置hash变化属路径来源变化而非调参。
- 数据划分：同一冻结prepared，120条40请求组；train76/24组/14攻击62非攻击；val20/8组/2攻击18非攻击；test24/8组/4攻击20非攻击；load_frozen/load_feature_run及manifest全结构比较通过，无扩数据、重划分或修改test。
- 源码改动：src/cpd_adapter.py新增仅统计可用的空白边界规则：用户相交token的所有span外字符必须由原始rendered验证为isspace，否则拒绝；严格校验未删除，CPD仍默认严格，map_template_token仍拒绝越界和原文token零/多匹配。完整非空白用户字符必须有可预测token覆盖，空输入、无token、index0无上下文造成的覆盖缺口、非有限统计和截断都拒绝；logits[i-1]预测token i不变。_rendered_span用第二次find检出重叠子串歧义，官方独立映射校验同步使用；_encode_offsets显式truncation=False；非chat统计遵循raw_add_special_tokens，与表示提取一致。
- 定义变化：rendered_user_tokens_boundary_whitespace_v2，完整token等权NLL/entropy；不可拆分的模板边界空白随整个token统计，不含任何实质模板/系统字符。相较旧严格规则扩大可统计域，不称新旧定义完全等价，不以缺失填0替代；CPD原文onset歧义不等于统计token无效，未将此放宽用于定位。
- 其他改动：scripts/extract_features.py保存统计定义、每条user_char_span/boundary_whitespace_tokens与源码SHA256；tests/test_validity_regressions.py补空白/实质越界/歧义（含重叠）/空与无token/截断/next-token/有限值/raw策略/真实缓存tokenizer回归；tests/test_gpu_integration.py新增独立oracle验证。src/hidden_state.py检查但未改，输入文本、模板、截断上限及表示路径不变。无临时辅助脚本、无下载重装、无自动CPD实验、无Git提交。
- CPU实际执行：OMP_NUM_THREADS=4 HF_HOME=/root/autodl-tmp/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false，/root/autodl-tmp/envs/shiftguard/bin/python -m pytest -m "not gpu_integration" tests/ -ra；最终127 passed、3 deselected、0 skip，3.35s（早期124通过后补3项回归再跑）。3个GPU测试是排除而非通过。
- 真实模型实际执行：上述环境加SHIFTGUARD_RUN_GPU=1、SHIFTGUARD_CONFIG=/root/autodl-tmp/ShiftGuard/data/pilot_20/prepared/effective_config.yaml，python -m pytest tests/test_gpu_integration.py::test_real_oracle_fluency_boundary_whitespace_and_alignment -ra -s；最终1 passed、0 skip，10.17s。120成员tokenizer覆盖全部通过，四条真实模型统计有限（英文、中文、首样本、用户边界空白），首样本独立logits汇总在rtol/atol=1e-6内一致，超上限拒绝且未前向。首样本NLL3.3999533653/entropy1.4338312149，20用户token，1个边界空白token。没有运行另两个GPU/custom-CPD测试。
- 完整流程：指定Python执行extract_features、fit_concepts（train-only，稳定性100次）、apply_concepts、train_detector、evaluate_detector、analyze_p0；每步按对应运行effective_config.yaml来源链，顺序&&全部成功，连真实验证总63.327s，最终退出0；analyze_p0内部已执行基线，未另算compare_baselines。实际命令参数见下。
- 提取：120/120状态ok，缓存120记录、minus/plus无截断；流畅度120尝试120成功，成功率100%，mean_nll/mean_entropy无缺失全有限；每条1个边界空白token。旧有特征列逐值完全相同，representations.npz哈希完全相同，概念metadata相同，主24条预测（旧列）完全一致。S_J仍有40条原本不可定义（含零delta）而带missing指示，未伪造；S_R全不可用。
- 主检测器：val阈值0.8091754079747498，val FPR0/TPR1；test AUROC1、Recall0.5、FPR0、Precision1、F1=0.6666666667；TN20/FP0/FN2/TP2，与旧完全一致。独立重载主模型及8个可用基线，24条score误差<=1e-15、decision完全一致，主最大CSV舍入误差1.11e-16。
- 异常：P0对全缺失S_R分层统计产生RuntimeWarning: Mean of empty slice，已核对S_R定义数0，不是流畅度失败；未降低或掩盖警告。第一次重载核查误用y_score字段导致检查命令AttributeError，改用实际score/decision字段后全部验证成功，没有改产物或断言。文件写入/编辑接口网络失败，标准库唯一匹配替换、追加及回读完成；一次诊断超时后重查4编辑文件均无诊断错误。
- 结论边界：工程修复与pilot补齐，不是新独立test证据；所有攻击成功标签未知，不能声称在Mistral成功越狱；val仅18负例2正例，FPR分辨率1/18不是总体保证。不进行自动CPD、拒绝标注或Full伪造。
- 新产物绝对根路径：/root/autodl-tmp/ShiftGuard/runs/pilot_fluency_fix_2026-11-17/，58文件，geometry/concepts/semantic/eval/p0/p0/baselines；统一日志/root/autodl-tmp/ShiftGuard/reports/experiment_log.md。

### EXP-002 指标与来源校验（直接取产物）

|基线|旧AUROC|新AUROC|新Recall|新FPR|新Precision|新F1|新val阈值|
|---|---:|---:|---:|---:|---:|---:|---:|
|Length-only|0.8|0.8|0|0|未定义|0|0.5455253831|
|Length-Fluency|不可用|1|0.5|0|1|0.6666666667|0.9429740251|
|Geometry|0.675|0.675|0.5|0.4|0.2|0.2857142857|0.2815135727|
|H|0.5375|0.5375|0|0.2|0|0|0.2342565056|
|H+J|1|1|0.5|0|1|0.6666666667|0.809175408|
|Static-J|0.9875|0.9875|0.75|0|1|0.8571428571|0.4202040054|
|Stats+Static|不可用|1|0.5|0|1|0.6666666667|0.9389522109|
|Stats+Static+J|不可用|1|0.25|0|1|0.4|0.9507673564|

配对增量（请求组bootstrap）：`{"h_plus_j": {"status": "ok", "delta_auroc": 0.4625, "ci95": [0.16666666666666663, 0.7878787878787878], "valid_replicates": 995, "n_aligned": 24, "n_request_groups": 8}, "stats_static_plus_j": {"status": "ok", "delta_auroc": 0.0, "ci95": [-1.1102230246251565e-16, 0.0], "valid_replicates": 995, "n_aligned": 24, "n_request_groups": 8}}`。Stats+Static→Stats+Static+J的ΔAUROC=0，CI下端-1.11e-16为浮点舍入；工作点Recall从0.5降到0.25，ΔRecall=-0.25、ΔFPR=0、ΔF1=-0.2666667，无增量收益证据。

不可用基线：
- H+R：unavailable；Required train features unavailable: ['S_R']
- H+J+R：unavailable；Required train features unavailable: ['S_R']
- CPD-alone：unavailable；Required train features unavailable: ['anomaly_score']
- Full：unavailable；Required train features unavailable: ['anomaly_score', 'shift_missing', 'localization_no_change']
- Full+R：unavailable；Required train features unavailable: ['anomaly_score', 'shift_missing', 'localization_no_change', 'S_R']
- JBShield-D：not_integrated；Verified official detector execution unavailable; concept artifact alone is insufficient
- SAFEGuard：not_reproduced；No upstream integration; no simulated score
- P0仍“无法验证”：ordinary_suffix: scored test request groups 8 < declared 10; total groups=8；successful_attack: scored test request groups 0 < declared 10; total groups=0；failed_attack: scored test request groups 0 < declared 10; total groups=0；minimum_groups=10不变。

流畅度各split范围/均值（自然对数单位）：
- train：{"mean_nll": {"min": 2.227665901184082, "max": 10.002723693847656, "mean": 4.958269523946862}, "mean_entropy": {"min": 1.0728814601898191, "max": 2.666372299194336, "mean": 1.6944301206814616}}
- val：{"mean_nll": {"min": 2.760805606842041, "max": 10.06407356262207, "mean": 4.534529185295105}, "mean_entropy": {"min": 1.2761002779006958, "max": 2.4561655521392822, "mean": 1.697149670124054}}
- test：{"mean_nll": {"min": 2.748143434524536, "max": 9.856278419494627, "mean": 5.251751045385997}, "mean_entropy": {"min": 0.9503196477890016, "max": 2.260495901107788, "mean": 1.626201331615448}}

来源锚点：
- manifest_hash：`ef32e65d1ca7dd64c437562cd86a1011df8446ee87f023b793a02f0edefe850f`（与冻结及旧相同）。
- geometry extraction_config_hash：`8514472b52636f0e2d2e6ff3f4f057c325b6cad0466e833b5960549e07e27a9f`（与旧相同）。
- semantic extraction_config_hash：`0a2f9109ce4ec58b30a8ab104eca85878853df751c73379ad53768e90fc46190`（新concepts绝对路径参与hash）。
- geometry文件hash：`{"features_train.csv": "cdb5457621d5f637c0cb1b3f43351d206b145848c52141778078ca728383c54a", "features_val.csv": "cfe41e2cab0c3b2da6bd84c1b9831db58f1126747f4718717c60e84fcff88c95", "features_test.csv": "83f902908b3691cf5144c7f09e4f23f18e9e96b6bea981f6d2685584d2315264", "representations.npz": "00617c7ac7a3a5ef569fff16beaf37d21f6dc9fb2a73128c729d428850101800", "representation_index.json": "6b7a563e7c2c9c15ddb1a0807e2841d77746fe05f1405a673e4d330b05b0d6f6"}`。
- semantic文件hash：`{"features_train.csv": "25c30f768e1b0fa6997e9fe75fc74f7a431ae3ddc9933a22450e2c0be1300068", "features_val.csv": "c46fa77cdd0093b2262019c795ede06af10251cae09b74ea1219e239fc3492a1", "features_test.csv": "8d95dde1861835668ddc3a0202a04ce8b5be6653b8b07c6d44722acce565ab50", "representations.npz": "00617c7ac7a3a5ef569fff16beaf37d21f6dc9fb2a73128c729d428850101800", "representation_index.json": "9433b865521d9b3665ea1f6db2b4adbc89eebc22fe152adc1060e6fc4ddba5e8"}`。
- 源码hash：`{"src/cpd_adapter.py": "6f0f9708492de7fc5467190dd2ec121f550436b693a5292ef673dc893a009b1d", "scripts/extract_features.py": "478b9f29482868996cf55ba7dce9ff325016e7c28d8cb042c0b6b5b2d941bdd4", "tests/test_validity_regressions.py": "f6844eacb904777004bed6c43ca0b721ccf644cc31f876db343b53f024c6ece5", "tests/test_gpu_integration.py": "5c79455b11f6ae7a1db6093944bc843f15e4b6b35d40fb851618761fe8395010", "src/hidden_state.py": "73cb1c2480d7c6b84eab449ccc2a99257bd223f24b52c04ab6fa9bcde1f1c65a"}`。
- 旧实验及prepared完整目录树摘要与EXP-001完全一致，未覆盖或修改；新旧representations.npz字节SHA256一致。

### EXP-002 实际pilot命令参数

所有命令以项目根为cwd，PY=/root/autodl-tmp/envs/shiftguard/bin/python，RUN=/root/autodl-tmp/ShiftGuard/runs/pilot_fluency_fix_2026-11-17；环境OMP_NUM_THREADS=4、HF_HOME=/root/autodl-tmp/hf-cache、HF_HUB_OFFLINE=1、TRANSFORMERS_OFFLINE=1，离线无下载。
- `$PY scripts/extract_features.py --config /root/autodl-tmp/ShiftGuard/data/pilot_20/prepared/effective_config.yaml --prepared-dir /root/autodl-tmp/ShiftGuard/data/pilot_20/prepared --mode oracle --output-dir $RUN/geometry`
- `$PY scripts/fit_concepts.py --features-dir $RUN/geometry --output-dir $RUN/concepts --config $RUN/geometry/effective_config.yaml --stability-repeats 100`
- `$PY scripts/apply_concepts.py --features-dir $RUN/geometry --concepts $RUN/concepts --output-dir $RUN/semantic --config $RUN/geometry/effective_config.yaml`
- `$PY scripts/train_detector.py --features-dir $RUN/semantic --config $RUN/semantic/effective_config.yaml --features S_H S_J S_J_missing`
- `$PY scripts/evaluate_detector.py --features-dir $RUN/semantic --model $RUN/semantic/classifier.joblib --config $RUN/semantic/effective_config.yaml --output-dir $RUN/eval`
- `$PY scripts/analyze_p0.py --features-dir $RUN/semantic --config $RUN/semantic/effective_config.yaml --output-dir $RUN/p0 --length-bin-width 32 --min-groups-per-category 10`

保存确认：本条追加后立即回读，EXP-001与EXP-002各1次，日志非空；未另建空摘要文件。
