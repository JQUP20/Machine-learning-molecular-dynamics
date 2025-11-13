# 图神经网络与消息传递神经网络

## 目录

1. [图神经网络基础](#1-图神经网络基础)
2. [消息传递神经网络 (MPNN)](#2-消息传递神经网络-mpnn)
3. [不变性消息传递神经网络](#3-不变性消息传递神经网络)
4. [晶体图卷积神经网络 (CGCNN)](#4-晶体图卷积神经网络-cgcnn)
5. [MPNN的一般框架](#5-mpnn的一般框架)
6. [SchNet模型](#6-schnet模型)
7. [DimeNet++模型](#7-dimenet模型)

---

## 1. 图神经网络基础

### 1.1 为什么需要图神经网络?

分子和材料本质上是**图结构**:
- **节点(Nodes)**: 原子
- **边(Edges)**: 化学键或原子间相互作用
- **图属性**: 分子性质(能量、力、电荷分布等)

传统的神经网络(如CNN、RNN)难以直接处理这种不规则的图结构数据。

### 1.2 图神经网络的发展历程

```
1997-2005: 早期GNN概念提出
2009: 谱图卷积理论发展
2016: 图卷积网络(GCN)兴起
2017: 消息传递神经网络(MPNN)统一框架
2018-至今: 等变GNN、Transformer-based GNN等
```

### 1.3 图的数学表示

对于一个分子图 G = (V, E):
- V = {v₁, v₂, ..., vₙ}: 节点集合(原子)
- E = {e₁, e₂, ..., eₘ}: 边集合(键)

**节点特征矩阵**: X ∈ ℝⁿˣᵈ
- 每个原子的特征: 原子类型、电荷、坐标等

**邻接矩阵**: A ∈ ℝⁿˣⁿ
- Aᵢⱼ = 1 如果原子i和j之间有键
- Aᵢⱼ = 0 否则

---

## 2. 消息传递神经网络 (MPNN)

### 2.1 MPNN的核心思想

**消息传递**是图神经网络的核心机制,类似于原子间的信息交换:

1. **消息构造**: 每个原子从邻居处收集信息
2. **消息聚合**: 整合来自所有邻居的信息
3. **节点更新**: 基于聚合的消息更新原子的表示

### 2.2 MPNN的数学框架

对于第 t 层的节点 i:

**消息传递阶段**:
```
hᵢᵗ⁺¹ = U(hᵢᵗ, Σⱼ∈N(i) M(hᵢᵗ, hⱼᵗ, eᵢⱼ))
```

其中:
- hᵢᵗ: 节点 i 在第 t 层的隐藏状态
- M(): 消息函数
- U(): 更新函数
- N(i): 节点 i 的邻居集合
- eᵢⱼ: 边特征(如原子间距离)

**读出阶段**(预测分子性质):
```
ŷ = R({hᵢᵀ | i ∈ V})
```

R() 是读出函数,通常使用求和或平均池化。

### 2.3 MPNN的优势

1. **排列不变性**: 对原子顺序不敏感
2. **灵活性**: 可以处理任意大小的分子
3. **可解释性**: 消息传递过程对应物理直觉
4. **泛化能力**: 在不同系统间迁移学习

---

## 3. 不变性消息传递神经网络

### 3.1 什么是不变性?

**不变性(Invariance)**: 输出不随输入的某种变换而改变

对于分子系统,我们需要:
- **平移不变性**: E(r₁+t, r₂+t, ...) = E(r₁, r₂, ...)
- **旋转不变性**: E(R·r₁, R·r₂, ...) = E(r₁, r₂, ...)
- **排列不变性**: E(rᵨ₍₁₎, rᵨ₍₂₎, ...) = E(r₁, r₂, ...)

其中 R 是旋转矩阵,t 是平移向量,π 是排列。

### 3.2 为什么需要不变性?

物理定律告诉我们:
- 分子的能量不应该依赖于它在空间中的位置(平移不变)
- 分子的能量不应该依赖于坐标系的选择(旋转不变)
- 分子的能量不应该依赖于原子的标记顺序(排列不变)

### 3.3 如何实现不变性?

**使用不变特征**:
- 原子间距离: dᵢⱼ = ||rᵢ - rⱼ||
- 键角: θᵢⱼₖ = arccos((rᵢⱼ · rᵢₖ)/(||rᵢⱼ|| ||rᵢₖ||))
- 二面角: 描述四个原子的空间关系

这些特征在平移和旋转下保持不变。

---

## 4. 晶体图卷积神经网络 (CGCNN)

### 4.1 CGCNN简介

CGCNN是第一个广泛应用于材料科学的图神经网络(Xie & Grossman, 2018)。

**特点**:
- 专门为晶体材料设计
- 使用原子类型和原子间距离作为输入
- 通过图卷积层学习原子环境
- 可预测多种材料性质(形成能、带隙等)

### 4.2 CGCNN的结构

```
输入: 晶体结构 (原子坐标 + 晶胞参数)
  ↓
原子特征初始化 (one-hot编码或可学习嵌入)
  ↓
卷积层1: 消息传递 + 聚合
  ↓
卷积层2: 消息传递 + 聚合
  ↓
...
  ↓
卷积层N: 消息传递 + 聚合
  ↓
池化层: 聚合所有原子特征
  ↓
全连接层: 预测材料性质
```

### 4.3 卷积操作

对于原子 i:

```python
# 消息构造
mᵢⱼ = σ(W₁ · [hᵢ, hⱼ, g(dᵢⱼ)])

# 消息聚合
mᵢ = Σⱼ∈N(i) mᵢⱼ

# 节点更新
hᵢ' = hᵢ + σ(W₂ · mᵢ)
```

其中:
- g(dᵢⱼ): 距离的高斯展开
- σ: 激活函数(如Sigmoid或Softplus)
- W₁, W₂: 可学习权重矩阵

### 4.4 CGCNN的应用

- **材料发现**: 筛选高性能材料
- **性质预测**: 形成能、弹性模量、热导率等
- **缺陷工程**: 预测缺陷对性质的影响

---

## 5. MPNN的一般框架

### 5.1 标准MPNN流程

```python
# 伪代码
class MPNN(nn.Module):
    def __init__(self):
        self.message_fn = MessageFunction()
        self.update_fn = UpdateFunction()
        self.readout_fn = ReadoutFunction()

    def forward(self, graph):
        # 初始化节点特征
        h = initialize_node_features(graph)

        # 消息传递T步
        for t in range(T):
            # 对每条边计算消息
            messages = {}
            for edge in graph.edges:
                i, j = edge.nodes
                messages[i] += self.message_fn(h[i], h[j], edge.attr)

            # 更新节点特征
            for node in graph.nodes:
                h[node] = self.update_fn(h[node], messages[node])

        # 读出层
        output = self.readout_fn(h)
        return output
```

### 5.2 关键组件设计

#### 5.2.1 消息函数 M()

常见选择:
- **简单加权**: M(hᵢ, hⱼ, eᵢⱼ) = W · [hᵢ, hⱼ, eᵢⱼ]
- **边网络**: M(hᵢ, hⱼ, eᵢⱼ) = EdgeNN(hᵢ, hⱼ, eᵢⱼ)
- **注意力机制**: M(hᵢ, hⱼ, eᵢⱼ) = αᵢⱼ · hⱼ

#### 5.2.2 聚合函数 AGG()

- **求和**: AGG = Σⱼ mᵢⱼ (最常用)
- **平均**: AGG = (1/|N(i)|) Σⱼ mᵢⱼ
- **最大值**: AGG = maxⱼ mᵢⱼ
- **注意力加权**: AGG = Σⱼ αᵢⱼ mᵢⱼ

#### 5.2.3 更新函数 U()

- **GRU**: hᵢᵗ⁺¹ = GRU(hᵢᵗ, mᵢ)
- **残差连接**: hᵢᵗ⁺¹ = hᵢᵗ + MLP(mᵢ)
- **简单MLP**: hᵢᵗ⁺¹ = MLP([hᵢᵗ, mᵢ])

#### 5.2.4 读出函数 R()

- **求和池化**: y = MLP(Σᵢ hᵢ)
- **Set2Set**: 更复杂的排列不变聚合
- **注意力池化**: y = MLP(Σᵢ αᵢ hᵢ)

---

## 6. SchNet模型

### 6.1 SchNet简介

SchNet (Schütt et al., 2017)是第一个成功的**连续滤波**图神经网络,专为分子和材料设计。

**核心创新**:
1. 使用连续滤波而非离散边
2. 原子间作用建模为距离的连续函数
3. 保证平移和旋转不变性

### 6.2 SchNet架构

```
输入: 原子类型 Z 和 3D坐标 R
  ↓
原子嵌入: hᵢ⁰ = Embedding(Zᵢ)
  ↓
交互模块1: 基于距离的消息传递
  ↓
交互模块2: 基于距离的消息传递
  ↓
...
  ↓
交互模块N: 基于距离的消息传递
  ↓
原子级输出: 原子能量 Eᵢ
  ↓
分子级输出: E = Σᵢ Eᵢ (总能量)
```

### 6.3 连续滤波卷积

SchNet的核心是**cfconv**(continuous-filter convolution):

```
hᵢ' = Σⱼ≠ᵢ hⱼ ⊙ W(dᵢⱼ)
```

其中滤波器 W(d) 使用**径向基函数**(RBF)展开:

```
W(d) = MLP(RBF(d))
RBF(d) = [exp(-γ(d - μ₁)²), exp(-γ(d - μ₂)²), ..., exp(-γ(d - μₖ)²)]
```

### 6.4 交互模块详解

```python
class InteractionBlock(nn.Module):
    def __init__(self, n_features, n_rbf):
        self.linear1 = nn.Linear(n_features, n_features)
        self.cfconv = CFConv(n_features, n_rbf)
        self.linear2 = nn.Linear(n_features, n_features)
        self.linear3 = nn.Linear(n_features, n_features)

    def forward(self, h, distances, neighbors):
        # 1. 通过全连接层
        v = self.linear1(h)

        # 2. 连续滤波卷积
        v = self.cfconv(v, distances, neighbors)

        # 3. 门控机制
        v = self.linear2(v)
        v = v * torch.sigmoid(self.linear3(h))

        # 4. 残差连接
        h = h + v
        return h
```

### 6.5 SchNet的特点

**优点**:
- ✓ 端到端可微
- ✓ 保证物理不变性
- ✓ 可以处理任意大小的分子
- ✓ 训练相对高效

**局限**:
- ✗ 只使用距离信息,忽略角度
- ✗ 不具有等变性(无法预测力)
- ✗ 表达能力受限于标量特征

### 6.6 应用示例

SchNet在以下数据集上表现优异:
- **QM9**: 13万小分子,多种量子化学性质
- **MD17**: 分子动力学轨迹,能量和力预测
- **Materials Project**: 晶体材料性质

---

## 7. DimeNet++模型

### 7.1 DimeNet++简介

DimeNet++ (Klicpera et al., 2020)是DimeNet的改进版,引入了**方向信息**。

**核心思想**: 不仅使用距离,还使用**键角**来传递消息。

### 7.2 为什么需要角度信息?

距离本身不足以完全描述分子结构:
- 例: H₂O的键长相同,但键角决定了其性质
- 三维构象异构体: 距离相似但角度不同

### 7.3 DimeNet++架构

```
输入: 原子类型 Z 和 3D坐标 R
  ↓
计算: 距离 dᵢⱼ 和 键角 θᵢⱼₖ
  ↓
原子嵌入 + 距离嵌入 + 角度嵌入
  ↓
方向性消息传递块1
  ↓
方向性消息传递块2
  ↓
...
  ↓
输出层: 能量预测
```

### 7.4 方向性消息传递

DimeNet++使用**三元组**(i, j, k)来传递消息:

```
mⱼᵢ = Σₖ≠ⱼ W(dᵢⱼ, θᵢⱼₖ) · hₖ
```

关键是如何编码角度信息θᵢⱼₖ。

### 7.5 球谐基函数

**球谐函数**(Spherical Harmonics)是球面上的正交基函数,用于展开角度依赖。

数学形式:
```
Yₗᵐ(θ, φ) = Nₗᵐ Pₗᵐ(cos θ) eⁱᵐᶠ
```

其中:
- l: 角量子数(决定形状)
- m: 磁量子数(-l ≤ m ≤ l)
- Pₗᵐ: 关联勒让德多项式
- Nₗᵐ: 归一化常数

**可视化**:
- Y₀⁰: 球对称(s轨道)
- Y₁⁰, Y₁±¹: 哑铃形(p轨道)
- Y₂⁰, Y₂±¹, Y₂±²: 更复杂形状(d轨道)

### 7.6 DimeNet++中的角度嵌入

使用**球贝塞尔基**(Spherical Bessel Basis):

```python
def spherical_bessel_basis(angles, n_basis):
    """
    angles: 键角 [N, ]
    returns: [N, n_basis]
    """
    # 在[0, π]区间展开
    n = torch.arange(1, n_basis + 1)
    return torch.sin(n * angles.unsqueeze(-1)) / angles.unsqueeze(-1)
```

完整的角度嵌入:

```python
def angle_embedding(d_ij, d_jk, theta_ijk, rbf_basis, sbf_basis):
    """
    d_ij, d_jk: 距离
    theta_ijk: 键角
    """
    # 径向基函数
    rbf_ij = rbf_basis(d_ij)  # [N, n_rbf]
    rbf_jk = rbf_basis(d_jk)  # [N, n_rbf]

    # 球贝塞尔基
    sbf = sbf_basis(theta_ijk)  # [N, n_sbf]

    # 组合: 外积后通过MLP
    embedding = MLP(rbf_ij, rbf_jk, sbf)
    return embedding
```

### 7.7 DimeNet++的改进

相比原始DimeNet:

1. **效率提升**:
   - 使用残差连接减少层数
   - 优化的角度嵌入计算
   - 速度提升2-3倍

2. **性能提升**:
   - 更深的网络(6层 → 4层但更宽)
   - 改进的训练策略
   - 更好的泛化能力

### 7.8 DimeNet++的特点

**优点**:
- ✓ 考虑角度信息,表达能力更强
- ✓ 在QM9等基准上SOTA性能
- ✓ 物理上更合理

**局限**:
- ✗ 计算复杂度高(O(N³)三元组)
- ✗ 仍然是标量不变模型,无法预测矢量性质
- ✗ 对大系统计算昂贵

---

## 8. 不变模型对比总结

| 模型 | 输入特征 | 消息传递 | 复杂度 | 应用场景 |
|------|---------|---------|--------|---------|
| **CGCNN** | 距离 | 简单卷积 | O(N²) | 晶体性质预测 |
| **SchNet** | 距离 | 连续滤波 | O(N²) | 分子能量预测 |
| **DimeNet++** | 距离+角度 | 方向性传递 | O(N³) | 高精度分子性质 |

### 8.1 选择指南

- **需要快速训练/推理**: SchNet
- **需要高精度**: DimeNet++
- **处理晶体材料**: CGCNN
- **需要预测力**: 等变模型(见下一章)

---

## 9. 代码实践指南

### 9.1 PyTorch Geometric实现

```python
import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data

class SimpleGNN(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='add')  # 使用求和聚合
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )

    def forward(self, x, edge_index, edge_attr):
        # x: 节点特征 [N, in_channels]
        # edge_index: 边索引 [2, E]
        # edge_attr: 边特征 [E, edge_dim]
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        # x_i: 目标节点特征
        # x_j: 源节点特征
        # 构造消息
        msg = torch.cat([x_i, x_j], dim=-1)
        return self.mlp(msg)

    def update(self, aggr_out):
        # 更新节点特征
        return aggr_out

# 使用示例
model = SimpleGNN(in_channels=64, out_channels=64)

# 构造分子图
data = Data(
    x=node_features,      # [N, 64]
    edge_index=edge_idx,  # [2, E]
    edge_attr=edge_feat,  # [E, edge_dim]
    pos=positions         # [N, 3]
)

output = model(data.x, data.edge_index, data.edge_attr)
```

### 9.2 实践建议

1. **数据预处理**:
   - 归一化坐标和能量
   - 预计算距离和角度
   - 使用邻居列表加速

2. **训练技巧**:
   - 使用较小的学习率(1e-4)
   - 梯度裁剪防止爆炸
   - 验证集早停

3. **评估指标**:
   - MAE(平均绝对误差)
   - RMSE(均方根误差)
   - 相对误差

---

## 10. 参考文献

### 关键论文

1. **MPNN框架**:
   - Gilmer et al., "Neural Message Passing for Quantum Chemistry" (ICML 2017)

2. **CGCNN**:
   - Xie & Grossman, "Crystal Graph Convolutional Neural Networks" (PRL 2018)

3. **SchNet**:
   - Schütt et al., "SchNet: A continuous-filter convolutional neural network" (NeurIPS 2017)

4. **DimeNet++**:
   - Klicpera et al., "Fast and Uncertainty-Aware Directional Message Passing" (NeurIPS 2020)

### 推荐阅读

- Battaglia et al., "Relational inductive biases" (2018) - GNN综述
- Bronstein et al., "Geometric Deep Learning" (2021) - 几何深度学习
- Sanchez-Lengeling & Aspuru-Guzik, "Inverse molecular design" (Science 2018)

---

## 11. 总结

**不变消息传递神经网络**为分子和材料建模提供了强大工具:

1. **核心思想**: 通过图结构和消息传递捕获原子间相互作用
2. **物理正确性**: 保证平移、旋转、排列不变性
3. **从简单到复杂**: CGCNN → SchNet → DimeNet++
4. **应用广泛**: 性质预测、材料筛选、药物发现

**下一步**: 等变模型能够预测矢量和张量性质(如力、偶极矩),为分子动力学模拟开启新可能!
