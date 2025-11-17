# 联邦学习与异构差分隐私 - PFA 算法实现

基于 PyTorch 和 Opacus 的联邦学习框架，实现了 **投影式联邦平均（PFA, Projected Federated Averaging）** 算法，支持异构差分隐私保护。

## 🌟 核心特性

- ✅ **三种聚合算法**：FedAvg、WeiAvg、PFA（投影式联邦平均）
- ✅ **异构差分隐私**：支持混合高斯分布的隐私预算分配
- ✅ **Opacus 集成**：自动梯度裁剪和噪声注入
- ✅ **优化的 PFA 实现**：使用 rank-1 投影避免构造大规模协方差矩阵
- ✅ **完整的训练历史**：自动保存准确率曲线和训练日志
- ✅ **GPU 加速**：支持 CUDA 训练

## 📁 项目结构

```
model/
├── main.py           # 主程序入口，配置参数和流程控制
├── server.py         # 联邦学习服务器，实现多种聚合算法
├── client.py         # 客户端，支持 DP 和非 DP 训练
├── projected.py      # PFA 算法核心实现（优化版）
├── cnn.py            # CNN 模型定义（MNIST 手写数字识别）
├── federated_model.pth        # 训练后的全局模型
└── accuracy_curve.png         # 训练精度曲线图
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install torch torchvision numpy matplotlib opacus
```

### 2. 运行训练

```bash
cd model
python main.py
```

### 3. 查看结果

程序会自动输出：
- 每轮的训练进度和测试准确率
- 训练历史表格
- 精度曲线图 `accuracy_curve.png`
- 全局模型文件 `federated_model.pth`

## ⚙️ 配置参数

在 `main.py` 中修改以下参数：

### 联邦学习参数
```python
NUM_CLIENTS = 10              # 客户端总数
NUM_ROUNDS = 100              # 全局通信轮数
FRAC_CLIENTS = 0.8            # 每轮参与的客户端比例
LOCAL_ITERATIONS = 100        # 客户端本地迭代次数
BATCH_SIZE = 8                # 批次大小
LEARNING_RATE = 0.01          # 学习率
```

### 算法选择
```python
METHOD = 3                    # 1: FedAvg, 2: WeiAvg, 3: PFA
DP = True                     # 是否使用差分隐私
Gauss = True                  # 是否使用异构隐私预算
```

### 差分隐私参数
```python
TARGET_EPSILON = 3.0          # 隐私预算（同构模式）
TARGET_DELTA = 1e-5           # 失败概率
MAX_GRAD_NORM = 1.0           # 梯度裁剪阈值
NOISE_MULTIPLIER = 1.1        # 噪声乘数
```

### 异构隐私预算（混合高斯分布）
```python
# 私有客户端（80%）：强隐私保护
Gauss_pri_mean = 3.0          # 均值
Gauss_pri_var = 0.01          # 方差

# 公共客户端（20%）：弱隐私保护
Gauss_pub_mean = 10.0         # 均值
Gauss_pub_var = 0.1           # 方差
```

## 🎯 PFA 算法原理

### 算法概述

PFA（Projected Federated Averaging）是一种针对异构差分隐私的联邦学习聚合算法，核心思想是：

1. **客户端划分**：根据隐私预算 ε 将客户端分为 public（高 ε）和 private（低 ε）两类
2. **投影聚合**：将 private 客户端的更新投影到 public 客户端更新张成的子空间
3. **加权组合**：按隐私预算加权组合 public 和 private 的更新

### 优化实现

本项目使用 **rank-1 投影** 避免构造 p×p 的协方差矩阵（p 为模型参数量）：

```python
# 传统方法（内存密集）
Σ = Δx̄(pub) · Δx̄(pub)^T    # [p, p] 矩阵
V_k = top_k_eigenvectors(Σ)
Δx̂(pri) = V_k V_k^T Δx̄(pri)

# 优化方法（解析计算）
α = (Δx̄(pub)^T Δx̄(pri)) / ||Δx̄(pub)||^2
Δx̂(pri) = α · Δx̄(pub)       # 直接计算，无需构造大矩阵
```

**优势**：
- 内存占用：O(p) vs O(p²)
- 计算复杂度：O(p) vs O(p³)
- 数值稳定性更好

### 算法流程

```
1. 服务器选择部分客户端参与训练
2. 服务器发送全局模型参数
3. 客户端本地训练（使用 Opacus 进行 DP 训练）
4. 服务器收集客户端更新 Δx^m = w_local - w_global
5. PFA 聚合：
   a. 按 ε 中位数划分 public/private 客户端
   b. 计算 Δx̄(pub) = Σ (ε_i / Σε_pub) · Δx^i
   c. 计算 Δx̄(pri) = Σ (ε_j / Σε_pri) · Δx^j
   d. 投影：Δx̂(pri) = proj_{span(Δx̄(pub))}(Δx̄(pri))
   e. 组合：Δx̄ = (Σε_pub/Σε_all)·Δx̄(pub) + (Σε_pri/Σε_all)·Δx̂(pri)
6. 更新全局模型：w_global ← w_global + Δx̄
7. 在测试集上评估模型
```

## 📊 实验结果

### 默认配置（100 轮训练）

```
配置：
- 客户端数量: 10
- 每轮参与: 80%
- 本地迭代: 100
- 差分隐私: 是（异构）
- 聚合算法: PFA

结果：
- 最终测试准确率: 87.65%
- 最终测试损失: 0.5261
- 训练时间: ~20 分钟（CPU）
```

### 训练曲线

程序会自动生成 `accuracy_curve.png`，展示准确率随通信轮次的变化：

- 前 20 轮：快速上升（25% → 70%）
- 20-50 轮：稳定提升（70% → 82%）
- 50-100 轮：缓慢收敛（82% → 87.65%）

## 🔬 核心模块说明

### 1. `main.py` - 主程序

- 配置所有超参数
- 生成异构隐私预算（混合高斯分布）
- 创建客户端和服务器
- 启动训练并保存结果

### 2. `server.py` - 服务器

**核心方法**：
- `select_clients()`: 随机选择客户端
- `send_model()`: 分发全局模型参数
- `fedavg()`: FedAvg 聚合算法
- `train()`: 主训练循环
- `state_to_vec()` / `vec_to_state()`: 参数向量化工具

**聚合算法切换**：
```python
if self.method == 1:
    aggregated_weights = self.fedavg(...)      # FedAvg
elif self.method == 3:
    delta_global = projected.pfa_from_updates(...)  # PFA
    aggregated_weights = self.vec_to_state(...)
```

### 3. `client.py` - 客户端

**核心方法**：
- `local_train()`: 自动选择 DP 或非 DP 训练
- `local_train_dp()`: 使用 Opacus 的差分隐私训练
- `local_train_nodp()`: 标准 SGD 训练

**Opacus 集成**：
```python
model, optimizer, train_loader = self.privacy_engine.make_private(
    module=model,
    optimizer=optimizer,
    data_loader=self.train_loader,
    noise_multiplier=self.noise_multiplier,
    max_grad_norm=self.max_grad_norm,
)
```

### 4. `projected.py` - PFA 算法

**核心函数**：`pfa_from_updates(updates, epsilons, k=1)`

**输入**：
- `updates`: [K, p] 客户端更新向量
- `epsilons`: [K] 客户端隐私预算

**输出**：
- `delta_global`: [p] 聚合后的全局更新

**特殊处理**：
- 当 public 或 private 为空时，退化为 WeiAvg
- 当 Δx̄(pub) 为零向量时，退化为 WeiAvg

### 5. `cnn.py` - CNN 模型

简单的 CNN 架构用于 MNIST：
```
Conv2d(1, 32) → ReLU → MaxPool
Conv2d(32, 64) → ReLU → MaxPool
Flatten → FC(3136, 128) → ReLU
FC(128, 10)
```

## 💡 使用示例

### 示例 1：标准 FedAvg（无差分隐私）

```python
DP = False
METHOD = 1
```

### 示例 2：同构差分隐私 + FedAvg

```python
DP = True
Gauss = False
METHOD = 1
TARGET_EPSILON = 3.0
```

### 示例 3：异构差分隐私 + PFA（推荐）

```python
DP = True
Gauss = True
METHOD = 3
Gauss_pri_mean = 3.0    # 私有客户端
Gauss_pub_mean = 10.0   # 公共客户端
```

### 示例 4：更多客户端

```python
NUM_CLIENTS = 50
FRAC_CLIENTS = 0.2      # 每轮选 10 个
```

## 📈 性能对比

| 算法 | 差分隐私 | 100 轮准确率 | 隐私预算 |
|------|---------|-------------|---------|
| FedAvg | 否 | ~97% | ∞ |
| FedAvg | 是（同构 ε=3） | ~92% | 3.0 |
| PFA | 是（异构） | ~87.65% | 混合 |

**说明**：
- PFA 在异构隐私预算下权衡了隐私和准确率
- 私有客户端（80%）使用强隐私保护（ε≈3）
- 公共客户端（20%）使用弱隐私保护（ε≈10）

## 🔧 高级配置

### 调整隐私预算分布

修改 `generate_mixed_gaussian()` 中的参数：

```python
ratio = 8  # 私有:公共 = 8:2

# 更强的隐私保护
Gauss_pri_mean = 1.0    # 降低私有客户端 ε
Gauss_pri_var = 0.001   # 减小方差

# 更弱的隐私保护
Gauss_pub_mean = 15.0   # 提高公共客户端 ε
```

### 修改投影维度

在 `server.py` 第 158 行：

```python
delta_global = projected.pfa_from_updates(
    updates=updates_tensor, 
    epsilons=epsilons, 
    k=5  # 增加投影维度（当前实现为 k=1）
)
```

**注意**：当前 `projected.py` 使用优化的 rank-1 投影，等价于 k=1。如需支持 k>1，需修改为 SVD 实现。

### 自定义数据分布

实现 `create_clients_non_iid()` 函数：

```python
def create_clients_non_iid(train_dataset, num_clients):
    # 按类别分配数据，模拟非独立同分布
    # 例如：客户端 0 主要包含数字 0-1
    #      客户端 1 主要包含数字 2-3
    pass
```

## 🐛 常见问题

### 1. 内存不足

**问题**：训练大模型时内存溢出

**解决**：
- 减小 `BATCH_SIZE`
- 减少 `NUM_CLIENTS` 或 `FRAC_CLIENTS`
- 使用 GPU 训练

### 2. Opacus 警告

**警告**：`Ignoring drop_last as it is not compatible with DPDataLoader`

**说明**：这是 Opacus 的正常行为，不影响训练

### 3. 准确率低

**可能原因**：
- 隐私预算过小（ε < 1）
- 本地迭代次数不足
- 学习率不合适

**解决**：
- 增加 `TARGET_EPSILON` 或 `Gauss_pri_mean`
- 增加 `LOCAL_ITERATIONS`
- 调整 `LEARNING_RATE`

### 4. 训练速度慢

**优化方案**：
- 使用 GPU：确保安装 CUDA 版本的 PyTorch
- 减少 `NUM_ROUNDS` 进行快速测试
- 减少 `LOCAL_ITERATIONS`

## 📚 参考文献

1. **FedAvg 算法**  
   McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data", AISTATS 2017

2. **差分隐私**  
   Dwork et al., "The Algorithmic Foundations of Differential Privacy", 2014

3. **Opacus 库**  
   https://opacus.ai/

4. **投影式联邦平均**  
   相关论文中的异构差分隐私聚合方法


