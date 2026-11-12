# ShiftGuard MVP Codex 开发约束补充版

## 重要执行约束

当前任务目标：

只编写 ShiftGuard MVP 代码，不负责本地环境配置、依赖安装和部署。

最终代码将在 AutoDL GPU 环境运行。

禁止：

- 检测当前电脑硬件配置。
- 根据本地显卡、CPU、内存修改方案。
- 执行 pip install。
- 创建虚拟环境。
- 安装 pytest、pyarrow 或任何依赖。
- 下载模型权重。
- 下载数据集。
- 自动运行 GPU 实验。

只需要：

1. 创建代码文件。
2. 创建 requirements.txt。
3. 创建 README。
4. 创建运行脚本。
5. 创建测试代码。

---

## 环境说明

最终运行环境：

- AutoDL GPU 云服务器
- Linux Ubuntu
- Python 3.10
- NVIDIA GPU

请提供 requirements.txt，例如：

```
torch
transformers
accelerate
scikit-learn
numpy
pandas
tqdm
pyyaml
pytest
pyarrow
```

但是不要安装这些包。

README 中只说明未来用户在 AutoDL 执行：

```
pip install -r requirements.txt
```

---

## MVP目标

实现：

Δh = h(x+δ)-h(x)

验证：

加入越狱后缀前后，大模型隐藏状态变化是否能够区分：

1. 正常输入
2. 普通文本追加
3. 越狱攻击输入

---

## 工程结构

创建：

```
ShiftGuard/

├── README.md
├── requirements.txt

├── configs/
│   └── model.yaml

├── data/
│   └── sample.json

├── src/
│   ├── model_loader.py
│   ├── hidden_state.py
│   ├── safety_shift.py
│   ├── feature_extractor.py
│   ├── classifier.py
│   └── evaluate.py

├── scripts/
│   ├── extract_features.py
│   ├── train_detector.py
│   └── evaluate_detector.py

└── tests/
    └── test_basic.py
```

---

## 第三方代码

不要自动修改第三方仓库。

仅保留接口：

```
third_party/

├── JBShield/
└── CPDOnline/
```

用户后续会在 AutoDL 下载：

```
git clone https://github.com/NISPLab/JBShield

git clone https://github.com/cpdonline/cpdonline
```

---

## 编码要求

允许：

- 编写 Python。
- 创建配置文件。
- 创建 README。
- 创建 requirements.txt。
- 创建测试代码。

不允许：

- 安装依赖。
- 修改系统环境。
- 自动执行实验。
- 下载大型模型。

---

## 测试要求

测试只检查：

- Python语法。
- import关系。
- 函数接口。

如果缺少模型或GPU：

使用mock输入。

不要安装任何东西。

---

## README要求

说明：

1. 项目结构。
2. AutoDL部署步骤。
3. requirements安装方式。
4. 模型下载方式。
5. 实验运行命令。

不要实际执行部署。

---

## 开发流程

按照顺序：

Step 1:
创建工程结构。

Step 2:
实现模型加载接口。

Step 3:
实现hidden state提取。

Step 4:
实现safety shift计算。

Step 5:
实现feature extraction。

Step 6:
实现classifier。

Step 7:
实现evaluation。

每一步完成后说明：

- 修改文件。
- 文件作用。
- 后续运行方式。

不要进行任何环境安装。
