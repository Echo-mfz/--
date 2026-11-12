# ShiftGuard 简化版研究目标

## 目标

实现一个用于验证大模型越狱检测假设的实验原型。

核心假设：

成功越狱攻击加入的对抗性后缀，会导致模型隐藏状态产生不同于普通文本追加的安全状态偏移。


## 核心公式

给定：

clean prompt:

x

attack prompt:

x + δ


分别提取隐藏状态：

h_clean = f(x)

h_attack = f(x+δ)


计算：

Δh = h_attack - h_clean


研究：

Δh 是否能够区分：

1. 正常请求
2. 普通后缀
3. 越狱攻击后缀


## 第一阶段只实现：

- 模型加载
- hidden state 提取
- paired prompt 构造
- hidden state difference计算
- 简单分类实验


## 暂时不要实现：

- CPD自动后缀定位
- JailGuard反事实验证
- 多层复杂分析
- 在线服务接口
- 大模型训练