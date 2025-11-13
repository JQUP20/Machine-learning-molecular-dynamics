# 等变神经网络模型

## 目录

1. [等变性的概念](#1-等变性的概念)
2. [等变性 vs 不变性](#2-等变性-vs-不变性)
3. [群论基础](#3-群论基础)
4. [等变消息传递神经网络](#4-等变消息传递神经网络)
5. [PaiNN模型](#5-painn模型)
6. [NequIP模型](#6-nequip模型)
7. [Allegro模型](#7-allegro模型)
8. [等变模型对比](#8-等变模型对比)

---

## 1. 等变性的概念

### 1.1 什么是等变性?

**等变性(Equivariance)**: 输出随输入的变换而**协变**

数学定义:
```
如果 f(T(x)) = T(f(x))
则称 f 对变换 T 是等变的
```

### 1.2 物理直觉

考虑原子受力 F:
- 如果旋转分子,力的方向也应该相应旋转
- 如果平移分子,力的大小和方向应该不变

```
旋转分子:
  R(坐标) → R(力)
  ✓ 这是等变的

平移分子:
  坐标 + t → 力不变
  ✓ 这是不变的
```

### 1.3 为什么需要等变性?

**问题**: 不变模型(如SchNet)只能预测标量性质

```
SchNet(坐标) → 能量 (标量)  ✓
SchNet(坐标) → 力 (矢量)    ✗ 不行!
```

**原因**: 标量不变网络丢失了方向信息

**解决方案**: 等变网络保持方向信息

```
等变GNN(坐标) → 能量 (标量)    ✓
等变GNN(坐标) → 力 (矢量)      ✓
等变GNN(坐标) → 应力张量 (张量) ✓
```

---

## 2. 等变性 vs 不变性

### 2.1 核心区别

| 性质 | 不变性 | 等变性 |
|------|--------|--------|
| **定义** | f(T(x)) = f(x) | f(T(x)) = T(f(x)) |
| **输出变换** | 不变 | 协变 |
| **可预测性质** | 标量 | 标量+矢量+张量 |
| **典型模型** | SchNet, DimeNet++ | PaiNN, NequIP, Allegro |
| **应用** | 能量预测 | 能量+力预测 |

### 2.2 数学示例

**标量(不变)**:
```
能量: E(R·r) = E(r)
例: E = 100 eV (旋转后仍是100 eV)
```

**矢量(等变)**:
```
力: F(R·r) = R·F(r)
例: F = [1, 0, 0] N
     旋转90°后: F' = [0, 1, 0] N
```

**张量(等变)**:
```
应力: σ(R·r) = R·σ(r)·Rᵀ
```

### 2.3 实际应用

**分子动力学模拟**:
- 需要预测力来驱动原子运动
- 力必须是等变的,否则违反物理定律
- 等变模型可以直接预测力,不需要能量微分

**优势**:
```
不变模型: E → ∇E (数值微分,有噪声)
等变模型: 直接预测 F (更准确!)
```

---

## 3. 群论基础

### 3.1 为什么需要群论?

群论是描述对称性的数学语言,等变网络的理论基础。

### 3.2 群的定义

**群(Group)** G 是一个集合配合一个运算·,满足:

1. **封闭性**: ∀ g₁, g₂ ∈ G, g₁·g₂ ∈ G
2. **结合律**: (g₁·g₂)·g₃ = g₁·(g₂·g₃)
3. **单位元**: ∃ e ∈ G, 使得 e·g = g·e = g
4. **逆元**: ∀ g ∈ G, ∃ g⁻¹ ∈ G, 使得 g·g⁻¹ = e

### 3.3 物理中的群

#### 3.3.1 欧几里得群 E(3)

**定义**: 3D空间中保持距离的变换
- 平移: r → r + t
- 旋转: r → R·r (R是旋转矩阵)

**记号**: E(3) = SO(3) ⋉ ℝ³
- SO(3): 旋转群(Special Orthogonal)
- ℝ³: 平移群
- ⋉: 半直积

#### 3.3.2 旋转群 SO(3)

**定义**: 3D旋转矩阵的集合
```
SO(3) = {R ∈ ℝ³ˣ³ | RᵀR = I, det(R) = 1}
```

**例子**:
```python
# 绕z轴旋转θ
R_z(θ) = [[cos θ, -sin θ, 0],
          [sin θ,  cos θ, 0],
          [0,      0,     1]]
```

### 3.4 群表示论

**表示(Representation)**: 群元素到矩阵的映射

```
ρ: G → GL(V)
满足: ρ(g₁·g₂) = ρ(g₁)·ρ(g₂)
```

**例子**:
- 标量: ρ(R) = 1 (1×1矩阵,不变表示)
- 矢量: ρ(R) = R (3×3旋转矩阵)
- 2阶张量: ρ(R) = R ⊗ R

### 3.5 不可约表示

**可约 vs 不可约**:
- 可约表示: 可以分解成更简单的表示
- 不可约表示: 不能进一步分解的"原子"表示

**SO(3)的不可约表示**:
```
l = 0: 标量 (1维)          - s轨道
l = 1: 矢量 (3维)          - p轨道
l = 2: 5维张量             - d轨道
l = 3: 7维张量             - f轨道
...
一般: (2l+1)维
```

**球谐函数**: SO(3)不可约表示的基函数
```
Yₗᵐ(θ, φ), m = -l, ..., l
```

### 3.6 等变网络的群论视角

**等变层**需要满足:
```
Layer(ρ(g)·x) = ρ(g)·Layer(x)
```

**关键思想**:
- 将特征分解为不可约表示
- 对每个 l 通道分别处理
- 保证操作在表示间的正确性

---

## 4. 等变消息传递神经网络

### 4.1 等变MPNN的挑战

**标准MPNN**: 只处理标量特征
```
hᵢ ← Σⱼ MLP([hᵢ, hⱼ, ||rᵢ - rⱼ||])
```

**等变MPNN**: 需要处理矢量/张量特征
```
sᵢ, vᵢ ← Message(sⱼ, vⱼ, rᵢⱼ)  # s: 标量, v: 矢量
```

### 4.2 等变操作的构造

#### 4.2.1 允许的操作

**标量特征**:
- ✓ 加法/乘法
- ✓ MLP
- ✓ 任意非线性

**矢量特征**:
- ✓ 矢量和: v₁ + v₂
- ✓ 标量乘矢量: s · v
- ✓ 叉积: v₁ × v₂
- ✗ 直接非线性: σ(v) (破坏等变性!)

#### 4.2.2 耦合标量和矢量

**从矢量到标量** (不变):
```
v → ||v||     # 模长
v → ||v||²    # 模方
```

**从标量和矢量到矢量** (等变):
```
(s, v) → s · v              # 标量缩放
(s, v) → MLP(s) · v         # 学习的缩放
(s, v, rᵢⱼ) → MLP(s) · rᵢⱼ  # 方向性消息
```

### 4.3 等变网络的一般框架

```python
class EquivariantGNN(nn.Module):
    def __init__(self):
        self.layers = nn.ModuleList([
            EquivariantLayer() for _ in range(n_layers)
        ])

    def forward(self, s, v, edges, positions):
        """
        s: 标量特征 [N, F_s]
        v: 矢量特征 [N, F_v, 3]
        edges: 边索引 [2, E]
        positions: 原子坐标 [N, 3]
        """
        for layer in self.layers:
            s, v = layer(s, v, edges, positions)

        # 输出
        energy = global_add_pool(s)      # 标量输出
        forces = -torch.sum(v, dim=1)    # 矢量输出
        return energy, forces
```

### 4.4 两种主要方法

#### 4.4.1 方法1: 显式矢量 (PaiNN)

**思路**: 显式维护矢量通道
```
特征 = (s, v)
s ∈ ℝᶠ: 标量通道
v ∈ ℝᶠˣ³: 矢量通道
```

**优点**: 简单直观,易于实现
**缺点**: 只能到l=1,无法表示高阶张量

#### 4.4.2 方法2: 不可约表示 (NequIP, Allegro)

**思路**: 用球谐函数表示特征
```
特征 = ⊕ₗ fₗ ⊗ Yₗ
f₀ ∈ ℝᶠ⁰: l=0通道(标量)
f₁ ∈ ℝᶠ¹ˣ³: l=1通道(矢量)
f₂ ∈ ℝᶠ²ˣ⁵: l=2通道(张量)
...
```

**优点**: 可以表示任意阶张量,表达能力强
**缺点**: 实现复杂,计算开销大

---

## 5. PaiNN模型

### 5.1 PaiNN简介

**PaiNN** (Polarizable Atom Interaction Neural Network, Schütt et al., 2021)

**核心思想**:
- 同时维护标量和矢量特征
- 通过简单的等变操作更新特征
- 轻量级,适合实际应用

### 5.2 PaiNN架构

```
输入: 原子类型 Z, 坐标 R
  ↓
初始化:
  sᵢ = Embedding(Zᵢ)  # 标量特征
  vᵢ = 0              # 矢量特征初始为0
  ↓
消息传递层 × N:
  ├─ 消息模块: 更新 s, v (等变)
  └─ 更新模块: 混合 s, v (等变)
  ↓
输出层:
  ├─ 能量: E = Σᵢ MLP(sᵢ)
  └─ 力: Fᵢ = MLP(sᵢ) · vᵢ
```

### 5.3 消息模块

**目标**: 从邻居传递信息到中心原子

```python
def message_module(s_i, s_j, v_j, r_ij):
    """
    s_i: 中心原子标量 [F_s]
    s_j: 邻居原子标量 [F_s]
    v_j: 邻居原子矢量 [F_v, 3]
    r_ij: 相对位置矢量 [3]
    """
    # 1. 计算距离和方向
    d_ij = torch.norm(r_ij)
    dir_ij = r_ij / d_ij

    # 2. 径向基函数编码距离
    rbf = rbf_basis(d_ij)  # [n_rbf]

    # 3. 标量消息
    phi = MLP([s_i, s_j, rbf])  # [3 * F_s]
    split_phi = torch.split(phi, F_s, dim=-1)
    ds_i = split_phi[0]         # 标量更新

    # 4. 矢量消息
    dv_i = split_phi[1] * dir_ij  # 方向性消息
    dv_i += split_phi[2] * v_j    # 来自邻居的矢量

    return ds_i, dv_i
```

**关键**:
- `split_phi[1] * dir_ij`: 等变 (标量乘方向)
- `split_phi[2] * v_j`: 等变 (标量乘矢量)

### 5.4 更新模块

**目标**: 混合标量和矢量通道

```python
def update_module(s, v):
    """
    s: 标量特征 [F_s]
    v: 矢量特征 [F_v, 3]
    """
    # 1. 矢量模长 (不变量)
    v_norm = torch.norm(v, dim=-1)  # [F_v]

    # 2. 用不变量更新标量
    mlp_input = torch.cat([s, v_norm], dim=-1)
    a_sv, a_vv, a_ss = torch.split(MLP(mlp_input), F_s, dim=-1)

    # 3. 更新
    ds = a_ss * s  # 标量自更新
    dv = a_vv * v  # 矢量自更新 (等变)

    # 4. 标量-矢量耦合 (等变)
    dv += a_sv.unsqueeze(-1) * v

    s = s + ds
    v = v + dv
    return s, v
```

**关键**:
- 使用 `v_norm` 从矢量提取不变信息
- 所有矢量操作都是标量乘法,保证等变性

### 5.5 PaiNN的数学表示

**消息传递**:
```
Δsᵢ = Σⱼ φˢ(sᵢ, sⱼ, dᵢⱼ)
Δvᵢ = Σⱼ φᵛ¹(sᵢ, sⱼ, dᵢⱼ) · r̂ᵢⱼ + φᵛ²(sᵢ, sⱼ, dᵢⱼ) · vⱼ
```

**特征更新**:
```
sᵢ ← sᵢ + U_s(sᵢ, ||vᵢ||) · sᵢ
vᵢ ← vᵢ + U_v(sᵢ, ||vᵢ||) · vᵢ
```

所有操作都保证 SE(3) 等变性。

### 5.6 PaiNN的特点

**优点**:
- ✓ 实现简单,代码清晰
- ✓ 计算高效 (O(N²))
- ✓ 可以直接预测力
- ✓ 性能优于SchNet

**局限**:
- ✗ 只能表示到l=1(矢量)
- ✗ 无法表示高阶张量(l≥2)
- ✗ 角度信息隐式编码

### 5.7 应用场景

- **分子动力学**: 直接预测力驱动模拟
- **构象搜索**: 优化分子几何结构
- **反应路径**: 寻找过渡态
- **材料设计**: 预测晶体稳定性

---

## 6. NequIP模型

### 6.1 NequIP简介

**NequIP** (Neural Equivariant Interatomic Potentials, Batzner et al., Nature Comm. 2022)

**核心思想**:
- 使用 SE(3)-等变神经网络
- 基于 e3nn 库(E(3) Equivariant Neural Networks)
- 通过不可约表示实现等变性

### 6.2 不可约表示回顾

NequIP 使用**球张量**(Spherical Tensors)表示特征:

```
特征 = {f⁽⁰⁾, f⁽¹⁾, f⁽²⁾, ...}
```

其中:
- f⁽⁰⁾ ∈ ℝᶠ⁰: 标量 (2×0+1=1维)
- f⁽¹⁾ ∈ ℝᶠ¹ˣ³: 矢量 (2×1+1=3维)
- f⁽²⁾ ∈ ℝᶠ²ˣ⁵: 秩-2张量 (2×2+1=5维)

**旋转变换**:
```
f⁽ˡ⁾(R·r) = D⁽ˡ⁾(R) · f⁽ˡ⁾(r)
```

D⁽ˡ⁾(R) 是 Wigner D-矩阵。

### 6.3 NequIP架构

```
输入: Z, R
  ↓
节点嵌入:
  h = {h⁽⁰⁾, h⁽¹⁾, h⁽²⁾, ...}
  ↓
边嵌入(球谐函数):
  Y(r̂ᵢⱼ) = {Y₀(r̂ᵢⱼ), Y₁(r̂ᵢⱼ), Y₂(r̂ᵢⱼ), ...}
  ↓
等变交互层 × N:
  ├─ 边特征: eᵢⱼ = φ(dᵢⱼ) ⊗ Y(r̂ᵢⱼ)
  ├─ 消息: mᵢⱼ = eᵢⱼ ⊗ hⱼ (张量积)
  └─ 聚合: hᵢ' = hᵢ + Σⱼ mᵢⱼ
  ↓
输出:
  E = Σᵢ Linear(h⁽⁰⁾ᵢ)
  Fᵢ = -∂E/∂rᵢ (自动微分)
```

### 6.4 张量积操作

**张量积**(Tensor Product)是等变网络的核心运算。

#### 6.4.1 球谐函数张量积

```
Y_l1 ⊗ Y_l2 = Σ_l Y_l
其中 |l1 - l2| ≤ l ≤ l1 + l2
```

**例子**:
```
Y₀ ⊗ Y₁ = Y₁         # 标量 × 矢量 = 矢量
Y₁ ⊗ Y₁ = Y₀ ⊕ Y₁ ⊕ Y₂  # 矢量 × 矢量 = 标量 + 矢量 + 张量
```

#### 6.4.2 特征张量积

```python
def tensor_product(f1, f2):
    """
    f1: {f1⁽⁰⁾, f1⁽¹⁾, ...}
    f2: {f2⁽⁰⁾, f2⁽¹⁾, ...}
    returns: {out⁽⁰⁾, out⁽¹⁾, ...}
    """
    output = {}
    for l1, feat1 in f1.items():
        for l2, feat2 in f2.items():
            for l in range(abs(l1-l2), l1+l2+1):
                # Clebsch-Gordan系数耦合
                output[l] += clebsch_gordan(feat1, feat2, l)
    return output
```

### 6.5 等变消息传递

**完整流程**:

1. **边嵌入**:
   ```python
   # 径向函数
   radial = MLP(rbf(d_ij))  # [F_radial]

   # 球谐函数
   spherical = SphericalHarmonics(r_ij / d_ij, l_max)
   # {Y₀, Y₁, Y₂, ...}

   # 组合
   edge_feat = {}
   for l in range(l_max + 1):
       edge_feat[l] = radial * spherical[l]
   ```

2. **消息构造** (张量积):
   ```python
   message = tensor_product(edge_feat, h_j)
   ```

3. **消息聚合**:
   ```python
   h_i_new = {}
   for l in range(l_max + 1):
       h_i_new[l] = h_i[l] + sum(message[l] for j in neighbors(i))
   ```

### 6.6 输出层

**能量预测**:
```python
E = torch.sum(Linear(h[0]))  # 只使用标量通道
```

**力预测** (通过自动微分):
```python
E.backward()
F = -grad(E, positions)
```

或直接从矢量通道:
```python
F_i = Linear_v(h[1]_i)  # 使用l=1通道
```

### 6.7 NequIP的特点

**优点**:
- ✓ 完全等变,可表示任意阶张量
- ✓ 数据效率高 (少量数据即可训练)
- ✓ 泛化能力强
- ✓ Nature Communications论文验证

**局限**:
- ✗ 实现复杂,依赖e3nn库
- ✗ 计算开销较大
- ✗ 需要仔细调参

### 6.8 典型超参数

```yaml
# 模型架构
l_max: 2                    # 最大角动量
num_features: 32            # 特征维度
num_layers: 4               # 交互层数

# 径向基函数
r_max: 5.0                  # 截断半径(Å)
num_basis: 8                # 径向基数量

# 训练
learning_rate: 0.005
batch_size: 5
max_epochs: 1000

# 损失函数权重
energy_weight: 1.0
force_weight: 100.0         # 力通常权重更大
```

---

## 7. Allegro模型

### 7.1 Allegro简介

**Allegro** (Musaelian et al., Nature Comm. 2023)

**核心创新**:
- 基于NequIP,但引入**多体相关**
- 使用张量积构造高阶相互作用
- 同时高效和高精度

### 7.2 从NequIP到Allegro

**NequIP**: 主要捕获两体和三体相互作用
```
消息: mᵢⱼ = φ(dᵢⱼ) · Y(r̂ᵢⱼ) ⊗ hⱼ
```

**Allegro**: 显式构造多体描述符
```
多体描述符: Aᵢ = Σⱼₖ (Y(r̂ᵢⱼ) ⊗ Y(r̂ᵢₖ)) · φ(dᵢⱼ, dᵢₖ)
```

### 7.3 多体张量积

#### 7.3.1 两体描述符

标准的径向-角度嵌入:
```
Aᵢ⁽²⁾ = Σⱼ φ(dᵢⱼ) · Y(r̂ᵢⱼ)
```

#### 7.3.2 三体描述符

```
Aᵢ⁽³⁾ = Σⱼₖ φ(dᵢⱼ, dᵢₖ, θⱼᵢₖ) · (Y(r̂ᵢⱼ) ⊗ Y(r̂ᵢₖ))
```

张量积捕获角度信息:
```
Y₁(r̂ᵢⱼ) ⊗ Y₁(r̂ᵢₖ) = Y₀ ⊕ Y₁ ⊕ Y₂
```

Y₀部分编码角度θⱼᵢₖ!

### 7.4 Allegro架构

```
输入: Z, R
  ↓
初始嵌入:
  h = one_hot(Z)
  ↓
第1层: 两体交互
  A⁽²⁾ = Σⱼ φ(dᵢⱼ) · Y(r̂ᵢⱼ) ⊗ h⁽⁰⁾ⱼ
  h' = MLP(A⁽²⁾)
  ↓
第2层: 多体交互
  A⁽³⁾ = Σⱼₖ φ(dᵢⱼ, dᵢₖ) · (Y(r̂ᵢⱼ) ⊗ Y(r̂ᵢₖ) ⊗ h'ⱼ ⊗ h'ₖ)
  h'' = MLP(A⁽³⁾)
  ↓
输出:
  E = Σᵢ Linear(h''⁽⁰⁾ᵢ)
```

### 7.5 高效计算

**挑战**: 三体项复杂度 O(N³)

**解决方案**:
1. **张量积缓存**: 预计算并重用Y ⊗ Y
2. **稀疏邻居列表**: 只考虑截断半径内
3. **分层截断**: 两体用大半径,三体用小半径

```python
# 伪代码
def allegro_layer(h, positions, r_max_2body=5.0, r_max_3body=3.5):
    # 两体贡献 (长程)
    neighbors_2 = get_neighbors(positions, r_max_2body)
    A_2body = compute_two_body(h, neighbors_2)

    # 三体贡献 (短程)
    neighbors_3 = get_neighbors(positions, r_max_3body)
    A_3body = compute_three_body(h, neighbors_3)

    # 组合
    h_new = MLP(A_2body + A_3body)
    return h_new
```

### 7.6 训练策略

**数据增强**:
```python
# 随机旋转
R = random_rotation_matrix()
positions_aug = positions @ R.T
forces_aug = forces @ R.T
```

**损失函数**:
```python
loss = (
    w_e * MSE(E_pred, E_true) +
    w_f * MSE(F_pred, F_true) +
    w_s * MSE(S_pred, S_true)  # 应力(可选)
)
```

典型权重: w_e=1, w_f=100, w_s=1000

**学习率调度**:
```python
# 余弦退火
scheduler = CosineAnnealingLR(
    optimizer,
    T_max=max_epochs,
    eta_min=1e-6
)
```

### 7.7 Allegro的特点

**优点**:
- ✓ 显式多体相关,表达能力极强
- ✓ 在多个基准上SOTA
- ✓ 与LAMMPS深度集成
- ✓ 适合材料和催化系统

**局限**:
- ✗ 训练成本高
- ✗ 超参数敏感
- ✗ 需要大量训练数据

### 7.8 典型应用

**Nature Communications案例**:
- **水系统**: 准确描述氢键网络
- **催化剂**: 捕获表面吸附
- **合金**: 复杂化学环境
- **高压相变**: 准确预测结构变化

---

## 8. 等变模型对比

### 8.1 模型总结

| 模型 | 表示方法 | 最大l | 多体 | 复杂度 | 精度 | 速度 |
|------|---------|-------|------|--------|------|------|
| **SchNet** | 标量 | 0 | 隐式 | O(N²) | ★★★☆☆ | ★★★★★ |
| **DimeNet++** | 标量+角度 | 0 | 三体 | O(N³) | ★★★★☆ | ★★★☆☆ |
| **PaiNN** | 标量+矢量 | 1 | 隐式 | O(N²) | ★★★★☆ | ★★★★☆ |
| **NequIP** | 不可约表示 | 2 | 隐式 | O(N²) | ★★★★★ | ★★★☆☆ |
| **Allegro** | 不可约表示 | 2 | 显式 | O(N³)* | ★★★★★ | ★★★★☆ |

*通过优化实际接近O(N²)

### 8.2 详细对比

#### 8.2.1 表达能力

```
SchNet:        ─────── (只有标量)
DimeNet++:     ─────── (标量+角度编码)
PaiNN:         ══════ (标量+矢量,l≤1)
NequIP:        ≡≡≡≡≡≡ (任意l)
Allegro:       ≡≡≡≡≡≡+ (任意l+显式多体)
```

#### 8.2.2 数据效率

**小数据集 (< 1000样本)**:
1. NequIP (最佳)
2. Allegro
3. PaiNN
4. DimeNet++
5. SchNet

**大数据集 (> 10000样本)**:
- 差距缩小,所有模型都能达到高精度

#### 8.2.3 推理速度

**CPU单核 (相对SchNet)**:
- SchNet: 1.0×
- PaiNN: 1.2×
- DimeNet++: 3.5×
- NequIP: 2.0×
- Allegro: 2.5×

**GPU加速比**:
- 不变模型: 5-10×
- 等变模型: 10-20× (张量运算更适合GPU)

### 8.3 应用场景选择

#### 场景1: 快速筛选大量分子
**推荐**: SchNet
- 理由: 最快,精度足够

#### 场景2: 分子动力学模拟
**推荐**: PaiNN 或 NequIP
- 理由: 可直接预测力,精度高

#### 场景3: 催化反应研究
**推荐**: Allegro
- 理由: 多体相关重要,需要最高精度

#### 场景4: 蛋白质折叠
**推荐**: PaiNN
- 理由: 系统大,需要速度和精度平衡

#### 场景5: 高压材料
**推荐**: Allegro 或 NequIP
- 理由: 极端条件,需要强表达能力

### 8.4 训练数据需求

**相对数据量** (达到相同精度):
```
Allegro:   ████░░░░░░  (最少,~500-1000)
NequIP:    █████░░░░░  (很少,~1000-2000)
PaiNN:     ███████░░░  (中等,~2000-5000)
DimeNet++: █████████░  (较多,~5000-10000)
SchNet:    ██████████  (最多,~10000+)
```

**原因**: 等变性提供了强先验,减少需要学习的模式

---

## 9. 实践建议

### 9.1 模型选择流程图

```
开始
  ↓
是否需要预测力? ──否→ 不变模型(SchNet/DimeNet++)
  ↓ 是
是否数据充足? ──否→ NequIP/Allegro(数据高效)
  ↓ 是
系统是否很大? ──是→ PaiNN(速度快)
  ↓ 否
是否需要最高精度? ──是→ Allegro
  ↓ 否
NequIP (平衡之选)
```

### 9.2 调参建议

#### PaiNN
```python
{
    "hidden_channels": 128,      # 特征维度
    "num_layers": 3,             # 3-5层通常最佳
    "num_rbf": 20,               # 径向基函数数量
    "cutoff": 5.0,               # 截断半径
    "lr": 5e-4,                  # 学习率
}
```

#### NequIP
```python
{
    "l_max": 2,                  # 1或2,更高增益小
    "num_features": 32,          # 较小即可
    "num_layers": 4,             # 3-5层
    "r_max": 5.0,
    "lr": 0.005,                 # 可以稍大
}
```

#### Allegro
```python
{
    "l_max": 2,
    "num_layers": 2,             # 2-3层(已经很强)
    "env_embed_multiplicity": 32,
    "two_body_cutoff": 5.0,
    "three_body_cutoff": 4.0,    # 小于two_body
    "lr": 0.002,
}
```

### 9.3 训练技巧

1. **数据预处理**:
   ```python
   # 归一化能量
   E_mean = energies.mean()
   E_std = energies.std()
   energies_norm = (energies - E_mean) / E_std
   ```

2. **力权重**:
   ```python
   # 力损失通常需要更大权重
   loss = 1.0 * energy_loss + 100.0 * force_loss
   ```

3. **学习率预热**:
   ```python
   # 前几个epoch使用小学习率
   if epoch < 10:
       lr = base_lr * (epoch + 1) / 10
   ```

4. **梯度裁剪**:
   ```python
   torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
   ```

---

## 10. 参考文献

### 关键论文

1. **群论与等变神经网络**:
   - Cohen & Welling, "Group Equivariant CNNs" (ICML 2016)
   - Kondor & Trivedi, "On the Generalization of Equivariance" (NeurIPS 2018)
   - Weiler et al., "3D Steerable CNNs" (NeurIPS 2018)

2. **PaiNN**:
   - Schütt et al., "Equivariant message passing for the prediction of tensorial properties and molecular spectra" (ICML 2021)

3. **NequIP**:
   - Batzner et al., "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials" (Nature Communications 2022)

4. **Allegro**:
   - Musaelian et al., "Learning local equivariant representations for large-scale atomistic dynamics" (Nature Communications 2023)

5. **e3nn库**:
   - Geiger & Smidt, "e3nn: Euclidean Neural Networks" (2022)
   - 文档: https://docs.e3nn.org/

### 综述文章

- Bronstein et al., "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges" (2021)
- Unke et al., "Machine Learning Force Fields" (Chemical Reviews 2021)
- Friederich et al., "Machine-learned potentials for next-generation matter simulations" (Nature Materials 2021)

---

## 11. 总结

### 关键要点

1. **等变性是关键**:
   - 预测矢量性质(力)必须使用等变模型
   - 等变性提供强物理先验,提高数据效率

2. **两种实现路径**:
   - **显式矢量** (PaiNN): 简单,高效,适合l≤1
   - **不可约表示** (NequIP/Allegro): 复杂,强大,任意l

3. **性能-效率权衡**:
   - PaiNN: 快速,适合大系统
   - NequIP: 数据高效,适合小数据集
   - Allegro: 最高精度,适合难问题

4. **实际应用**:
   - 所有模型都已成功用于分子动力学
   - 与LAMMPS等软件集成良好
   - 正在革命化材料和药物发现

### 未来方向

- **更高效的等变操作**: 降低计算开销
- **长程相互作用**: 结合等变性和注意力机制
- **预训练模型**: 大规模预训练+迁移学习
- **不确定性量化**: 可靠的误差估计
- **可解释性**: 理解等变特征的物理意义

等变神经网络为分子模拟带来了革命性突破,使得**从头计算精度**和**分子动力学速度**的结合成为可能!
