你现在是负责实现ShiftGuard实验原型的工程助手。


请不要设计论文系统。

当前目标：

实现一个可以验证研究假设的Python实验项目。


研究假设：

对抗性越狱后缀加入后，大语言模型隐藏状态变化：

Δh = h_attack - h_clean

是否能够区分越狱攻击和普通输入。


请按照提供的工程结构实现代码。


要求：

1. 使用Python。

2. 使用transformers加载开源LLM。

3. 支持获取指定Transformer层hidden state。

4. 实现clean prompt和attack prompt成对输入。

5. 计算：

delta_h

cosine similarity

vector distance


6. 使用Logistic Regression作为baseline classifier。


7. 输出：

Accuracy

F1

AUROC


8. 提供：

requirements.txt

README

sample dataset


注意：

不要实现：
- CPD
- JailGuard
- 多Agent
- Web服务
- 微调模型


开发顺序：

第一步：
先实现模型加载和hidden state提取。


第二步：
验证delta_h计算。


第三步：
实现分类实验。


每完成一个阶段，请先说明修改了哪些文件。