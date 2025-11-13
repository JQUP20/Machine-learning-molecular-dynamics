# 机器学习与深度学习快速入门

## 1. 机器学习常见概念与分类

### 1.1 什么是机器学习？

机器学习（Machine Learning, ML）是一种让计算机从数据中学习规律和模式的方法，而不需要显式编程。

**核心思想**: 通过大量数据训练模型，使其能够对新数据进行预测或决策。

### 1.2 机器学习的分类

#### 监督学习（Supervised Learning）
- **定义**: 从标注数据中学习输入到输出的映射关系
- **任务类型**:
  - 回归（Regression）: 预测连续值，如能量、力
  - 分类（Classification）: 预测离散标签，如晶体结构类型

- **示例**:
  ```python
  # 回归示例：预测能量
  输入: 原子坐标 → 输出: 系统能量

  # 分类示例：识别晶体结构
  输入: 原子排列 → 输出: FCC/BCC/HCP
  ```

#### 无监督学习（Unsupervised Learning）
- **定义**: 从未标注数据中发现隐藏的模式和结构
- **任务类型**:
  - 聚类（Clustering）: 将相似数据分组
  - 降维（Dimensionality Reduction）: 提取主要特征

- **示例**:
  ```python
  # 聚类示例：发现构型簇
  输入: 大量构型 → 输出: 构型分类（平衡态、过渡态等）

  # 降维示例：简化描述符
  输入: 高维描述符 → 输出: 低维表示
  ```

#### 强化学习（Reinforcement Learning）
- **定义**: 通过与环境交互，学习最优决策策略
- **应用**: 分子设计、反应路径搜索
- **不是本课程重点**

### 1.3 核心概念

#### 训练集、验证集、测试集

```
总数据集
├── 训练集（Train Set, 70-80%）
│   └── 用于训练模型参数
├── 验证集（Validation Set, 10-15%）
│   └── 用于调整超参数和模型选择
└── 测试集（Test Set, 10-15%）
    └── 用于最终评估模型性能
```

**重要**: 测试集在训练过程中完全不可见！

#### 过拟合与欠拟合

```
欠拟合（Underfitting）     最佳拟合（Just Right）    过拟合（Overfitting）
模型太简单                 模型复杂度适中            模型太复杂
训练误差大                 训练和测试误差都小        训练误差小，测试误差大
高偏差                     平衡                      高方差

解决方案:                  -                         解决方案:
- 增加模型复杂度           -                         - 增加训练数据
- 增加特征                 -                         - 正则化（L1/L2）
- 减少正则化               -                         - Dropout
                                                      - Early stopping
```

## 2. 机器学习的发展历史与通用近似定理

### 2.1 发展历史

```
1943   McCulloch-Pitts神经元模型
1958   Perceptron（感知机）
1986   反向传播算法（Backpropagation）
1989   卷积神经网络（CNN）雏形
1997   LSTM（长短期记忆网络）
2006   深度学习复兴（Hinton等）
2012   AlexNet ImageNet突破
2014   GAN（生成对抗网络）
2017   Transformer架构
2018   BERT、GPT系列
2020   GPT-3、AlphaFold 2
2023   ChatGPT、GPT-4
```

### 2.2 通用近似定理（Universal Approximation Theorem）

**定理**: 一个具有足够多神经元的单隐层前馈神经网络可以以任意精度逼近任何连续函数。

**数学表述**:
```
对于任何连续函数 f: ℝⁿ → ℝᵐ
存在神经网络 NN(x; θ)
使得 |NN(x; θ) - f(x)| < ε  对所有 x
```

**实际意义**:
- **理论保证**: 神经网络理论上可以学习任何函数
- **实践挑战**: 但需要足够的数据和合适的架构
- **深度优势**: 深层网络通常比浅层网络更高效

**在力场中的应用**:
```
原子坐标 → 神经网络 → 势能面
{r₁, r₂, ..., rₙ} → NN → E(r₁, r₂, ..., rₙ)
```

## 3. 神经网络对GPU的依赖

### 3.1 为什么需要GPU？

#### CPU vs GPU 架构对比

```
CPU（中央处理器）               GPU（图形处理器）
├── 核心数: 4-64                ├── 核心数: 数千个
├── 单核性能: 强                ├── 单核性能: 弱
├── 适合: 串行计算              ├── 适合: 并行计算
└── 延迟: 低                    └── 吞吐量: 高

神经网络训练的特点：
✓ 大量矩阵运算（可并行）
✓ 相同操作重复多次
✓ 对延迟不敏感
→ 完美适合GPU!
```

#### 性能对比

| 操作 | CPU时间 | GPU时间 | 加速比 |
|------|---------|---------|--------|
| 矩阵乘法 (1024×1024) | 100 ms | 2 ms | 50× |
| 卷积操作 | 200 ms | 3 ms | 67× |
| DeePMD训练（1 epoch） | 2小时 | 5分钟 | 24× |

### 3.2 GPU加速原理

**矩阵乘法示例**:
```python
# CPU: 串行计算
C = A @ B  # 按顺序计算每个元素
for i in range(n):
    for j in range(m):
        C[i,j] = sum(A[i,:] * B[:,j])

# GPU: 并行计算
C = A @ B  # 所有元素同时计算！
# 每个GPU核心负责一个或多个元素
# 成千上万个元素并行计算
```

### 3.3 深度学习框架的GPU支持

#### PyTorch示例
```python
import torch

# 检查GPU可用性
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 将模型和数据移到GPU
model = MyNeuralNetwork().to(device)
data = data.to(device)

# 训练会自动在GPU上进行
output = model(data)
```

#### 性能监控
```bash
# 监控GPU使用情况
nvidia-smi

# 实时监控
watch -n 1 nvidia-smi
```

## 4. 神经网络基本概念

### 4.1 神经元（Neuron）

单个神经元的计算过程：

```
输入 → 线性变换 → 激活函数 → 输出

数学表达:
z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
a = σ(z)

其中:
- x: 输入
- w: 权重
- b: 偏置
- σ: 激活函数
- a: 输出
```

**代码实现**:
```python
import numpy as np

def neuron(x, w, b, activation='relu'):
    """单个神经元"""
    z = np.dot(w, x) + b

    if activation == 'relu':
        return max(0, z)
    elif activation == 'sigmoid':
        return 1 / (1 + np.exp(-z))
    elif activation == 'tanh':
        return np.tanh(z)
```

### 4.2 激活函数（Activation Functions）

激活函数引入非线性，使网络能够学习复杂函数。

#### 常用激活函数

```python
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-5, 5, 100)

# 1. ReLU (Rectified Linear Unit) - 最常用
relu = np.maximum(0, x)
# 优点: 计算简单，缓解梯度消失
# 缺点: 死亡ReLU问题

# 2. Sigmoid
sigmoid = 1 / (1 + np.exp(-x))
# 优点: 输出(0,1)，可解释为概率
# 缺点: 梯度消失严重

# 3. Tanh
tanh = np.tanh(x)
# 优点: 输出(-1,1)，零中心
# 缺点: 梯度消失

# 4. LeakyReLU
leaky_relu = np.where(x > 0, x, 0.01 * x)
# 优点: 解决死亡ReLU问题

# 5. ELU (Exponential Linear Unit)
elu = np.where(x > 0, x, np.exp(x) - 1)
# 优点: 负值输出，更平滑

# 6. Swish (SiLU)
swish = x * sigmoid
# 优点: 最新研究表明性能优秀
```

**选择建议**:
- **默认选择**: ReLU（简单高效）
- **循环网络**: Tanh
- **二分类输出**: Sigmoid
- **多分类输出**: Softmax

### 4.3 损失函数（Loss Function）

损失函数衡量模型预测与真实值的差距。

#### 回归任务

**均方误差（MSE）**:
```python
def mse_loss(y_pred, y_true):
    """均方误差"""
    return np.mean((y_pred - y_true)**2)

# DeePMD中的能量损失
loss_energy = mse_loss(E_pred, E_dft)
```

**平均绝对误差（MAE）**:
```python
def mae_loss(y_pred, y_true):
    """平均绝对误差"""
    return np.mean(np.abs(y_pred - y_true))
```

**Huber损失**（对异常值鲁棒）:
```python
def huber_loss(y_pred, y_true, delta=1.0):
    """Huber损失"""
    error = y_pred - y_true
    is_small_error = np.abs(error) <= delta
    squared_loss = 0.5 * error**2
    linear_loss = delta * (np.abs(error) - 0.5 * delta)
    return np.where(is_small_error, squared_loss, linear_loss).mean()
```

#### 分类任务

**交叉熵损失**:
```python
def cross_entropy_loss(y_pred, y_true):
    """交叉熵损失"""
    return -np.sum(y_true * np.log(y_pred + 1e-8))
```

#### DeePMD中的损失函数

```python
# 多任务损失
total_loss = w_energy * loss_energy + \
             w_force * loss_force + \
             w_virial * loss_virial

其中:
- loss_energy: 能量均方误差
- loss_force: 力均方误差
- loss_virial: 维里均方误差
- w_*: 各项权重
```

### 4.4 反向传播与梯度下降

#### 梯度下降原理

```
目标: 最小化损失函数 L(θ)

更新规则:
θ_new = θ_old - η * ∂L/∂θ

其中:
- θ: 模型参数（权重和偏置）
- η: 学习率（步长）
- ∂L/∂θ: 损失对参数的梯度
```

**梯度下降类型**:

```python
# 1. 批量梯度下降（Batch GD）
for epoch in range(num_epochs):
    grad = compute_gradient(all_data)
    params -= learning_rate * grad
# 优点: 准确  缺点: 慢

# 2. 随机梯度下降（SGD）
for epoch in range(num_epochs):
    for sample in data:
        grad = compute_gradient(sample)
        params -= learning_rate * grad
# 优点: 快  缺点: 震荡

# 3. 小批量梯度下降（Mini-batch GD）
for epoch in range(num_epochs):
    for batch in data_loader:
        grad = compute_gradient(batch)
        params -= learning_rate * grad
# 平衡: 最常用！
```

#### 反向传播算法（Backpropagation）

**核心**: 链式法则计算梯度

```
前向传播: 输入 → 隐层1 → 隐层2 → ... → 输出 → 损失
反向传播: 损失 ← 隐层N ← ... ← 隐层2 ← 隐层1 ← 输入

数学:
∂L/∂w₁ = ∂L/∂a₂ * ∂a₂/∂z₂ * ∂z₂/∂a₁ * ∂a₁/∂z₁ * ∂z₁/∂w₁
```

**PyTorch自动微分**:
```python
import torch

# PyTorch自动计算梯度！
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x.sum()**2

y.backward()  # 自动反向传播
print(x.grad)  # 梯度已计算好
```

### 4.5 优化器（Optimizers）

改进的梯度下降算法：

#### SGD with Momentum
```python
# 累积历史梯度，加速收敛
v = β * v + (1-β) * grad
params -= learning_rate * v
```

#### Adam（最常用）
```python
# 自适应学习率
m = β₁ * m + (1-β₁) * grad          # 一阶矩估计
v = β₂ * v + (1-β₂) * grad²         # 二阶矩估计
params -= learning_rate * m / (√v + ε)

# PyTorch使用
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

#### 学习率调度

```python
# 1. 阶梯衰减
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=30, gamma=0.1
)

# 2. 余弦退火
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=100
)

# 3. 指数衰减
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer, gamma=0.95
)
```

### 4.6 正则化技术

#### L1和L2正则化

```python
# L2正则化（权重衰减）
loss_total = loss + λ * Σ(w²)

# PyTorch实现
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4  # L2正则化
)
```

#### Dropout

```python
# 训练时随机丢弃神经元
import torch.nn as nn

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(100, 50)
        self.dropout = nn.Dropout(0.5)  # 50%丢弃率
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)  # 仅在训练时有效
        x = self.fc2(x)
        return x
```

#### Batch Normalization

```python
# 归一化每层的输入
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(100, 50)
        self.bn1 = nn.BatchNorm1d(50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)  # 归一化
        x = F.relu(x)
        x = self.fc2(x)
        return x
```

### 4.7 残差连接（Residual Connections）

**核心思想**: 学习残差而非直接映射

```python
# 普通网络
y = F(x)

# 残差网络
y = F(x) + x  # 跳跃连接（Skip Connection）
```

**优势**:
- 解决梯度消失问题
- 允许训练更深的网络
- 更容易优化

**PyTorch实现**:
```python
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        residual = x
        out = F.relu(self.fc1(x))
        out = self.fc2(out)
        out += residual  # 残差连接
        out = F.relu(out)
        return out
```

## 5. 经典深度神经网络架构

### 5.1 ANN（人工神经网络/全连接网络）

**结构**: 输入层 → 隐层 → 输出层

```python
import torch.nn as nn

class ANN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ANN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# DeePMD使用类似结构
model = ANN(input_size=256, hidden_size=128, output_size=1)
```

**应用**: DeePMD力场、通用函数逼近

### 5.2 CNN（卷积神经网络）

**核心**: 局部连接 + 权值共享

```python
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
```

**应用**: 图像识别、晶体结构分类、电子密度预测

### 5.3 RNN（循环神经网络）

**核心**: 处理序列数据，具有记忆

```python
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RNN, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, hidden = self.rnn(x)
        out = self.fc(out[:, -1, :])  # 取最后时间步
        return out
```

**LSTM（长短期记忆网络）**:
```python
class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, (hidden, cell) = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out
```

**应用**: 轨迹预测、反应路径、时间序列分析

### 5.4 Transformer

**核心**: 自注意力机制（Self-Attention）

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.ReLU(),
            nn.Linear(4*d_model, d_model)
        )

    def forward(self, x):
        # 自注意力
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)

        # 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x
```

**应用**: 蛋白质结构预测（AlphaFold）、分子性质预测

### 5.5 ResNet（残差网络）

**核心**: 残差连接解决梯度消失

```python
class ResNet(nn.Module):
    def __init__(self):
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 4)
        self.fc = nn.Linear(128, 1000)

    def _make_layer(self, in_channels, out_channels, num_blocks):
        layers = []
        for _ in range(num_blocks):
            layers.append(ResidualBlock(in_channels, out_channels))
        return nn.Sequential(*layers)
```

**应用**: 深度网络训练、复杂函数学习

## 6. 相关学习资源推荐

### 6.1 在线课程

#### 初学者
1. **吴恩达机器学习** (Coursera)
   - 经典入门课程
   - 数学要求低
   - [链接](https://www.coursera.org/learn/machine-learning)

2. **Fast.ai深度学习**
   - 代码优先，快速上手
   - [链接](https://www.fast.ai/)

#### 进阶
1. **斯坦福CS231n** (CNN for Visual Recognition)
   - 深度卷积网络
   - [链接](http://cs231n.stanford.edu/)

2. **斯坦福CS224n** (NLP with Deep Learning)
   - Transformer架构
   - [链接](http://web.stanford.edu/class/cs224n/)

### 6.2 书籍推荐

1. **《深度学习》** - Goodfellow, Bengio, Courville
   - 深度学习圣经
   - 理论全面
   - [免费在线版](https://www.deeplearningbook.org/)

2. **《动手学深度学习》** - 李沐等
   - PyTorch/TensorFlow代码实现
   - 中文友好
   - [链接](https://zh.d2l.ai/)

3. **《神经网络与深度学习》** - 邱锡鹏
   - 国内教材
   - 系统全面

### 6.3 实践平台

1. **Kaggle**
   - 数据科学竞赛
   - 免费GPU
   - [链接](https://www.kaggle.com/)

2. **Google Colab**
   - 免费Jupyter + GPU
   - [链接](https://colab.research.google.com/)

3. **PyTorch Tutorials**
   - 官方教程
   - [链接](https://pytorch.org/tutorials/)

### 6.4 科学ML资源

1. **DeepMind Blog**
   - AlphaFold等前沿工作
   - [链接](https://deepmind.com/blog)

2. **Papers with Code**
   - 最新论文+代码
   - [链接](https://paperswithcode.com/)

3. **DeepModeling**
   - DeePMD等科学ML工具
   - [链接](https://github.com/deepmodeling)

## 7. PyTorch与TensorFlow对比

### 7.1 发展现状

| 框架 | 开发者 | 发布年份 | 主要特点 |
|------|--------|---------|----------|
| **PyTorch** | Meta (Facebook) | 2016 | 动态图、灵活、研究友好 |
| **TensorFlow** | Google | 2015 | 静态图→动态图、生产部署强 |

### 7.2 语法对比

#### 基本操作

**PyTorch**:
```python
import torch

# 创建张量
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

# 运算
z = x + y
print(z)

# GPU
device = torch.device('cuda')
x = x.to(device)
```

**TensorFlow**:
```python
import tensorflow as tf

# 创建张量
x = tf.constant([1.0, 2.0, 3.0])
y = tf.constant([4.0, 5.0, 6.0])

# 运算
z = x + y
print(z)

# GPU（自动管理）
```

#### 定义模型

**PyTorch**:
```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = MyModel()
```

**TensorFlow**:
```python
import tensorflow as tf

class MyModel(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.fc1 = tf.keras.layers.Dense(20, activation='relu')
        self.fc2 = tf.keras.layers.Dense(1)

    def call(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return x

model = MyModel()
```

#### 训练循环

**PyTorch**（显式）:
```python
for epoch in range(num_epochs):
    for batch in data_loader:
        # 前向传播
        outputs = model(batch)
        loss = criterion(outputs, targets)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**TensorFlow**（高级API）:
```python
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.fit(
    train_data,
    epochs=num_epochs,
    validation_data=val_data
)
```

### 7.3 选择建议

**选择PyTorch如果**:
- ✅ 进行学术研究
- ✅ 需要灵活性和可定制性
- ✅ 喜欢Python式编程
- ✅ 使用DeePMD等工具（PyTorch后端）

**选择TensorFlow如果**:
- ✅ 需要生产部署（TF Serving）
- ✅ 使用TPU训练
- ✅ 需要移动端部署（TF Lite）
- ✅ 偏好高级API（Keras）

### 7.4 DeePMD的选择

**DeePMD-kit支持**:
- ✅ TensorFlow（主要后端，1.x和2.x）
- ✅ PyTorch（新增支持）

**推荐**: 从TensorFlow开始，因为文档和示例更完善。

## 总结

本章介绍了机器学习和深度学习的基础知识：

1. ✅ 机器学习的分类和核心概念
2. ✅ 神经网络的工作原理
3. ✅ GPU加速的重要性
4. ✅ 经典深度学习架构
5. ✅ PyTorch和TensorFlow的使用
6. ✅ 丰富的学习资源

下一章将介绍如何将这些技术应用到科学领域，特别是机器学习力场的设计。

