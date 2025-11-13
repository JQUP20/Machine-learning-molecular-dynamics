# 科学领域的机器学习模型

## 1. AI模型在科学领域需要遵守的物理约束

### 1.1 为什么需要物理约束？

传统机器学习模型（如预测房价）不需要遵守特定的物理定律，但科学领域的ML模型必须：

```
传统ML                     科学ML
预测房价 ✓                 预测能量 ✓
违反物理定律 ✓            违反物理定律 ✗
数据驱动 ✓                 数据驱动 + 物理约束 ✓
黑盒模型 ✓                 可解释性重要 ✓
```

**核心原因**: 科学模型的预测必须在物理上合理，否则无法应用于实际问题。

### 1.2 主要物理约束

#### (1) 能量守恒

```python
# 系统总能量应保持不变（孤立系统）
E_total(t) = E_kinetic(t) + E_potential(t) = constant

# ML力场必须保证:
E_system = Σ E_atom_i
```

#### (2) 力与能量的关系

```python
# 力是能量对坐标的负梯度
F_i = -∂E/∂r_i

# ML模型必须满足:
F_predicted = -gradient(E_predicted)
```

**DeePMD的实现**:
```python
# 自动微分确保一致性
E = model(positions)
F = -torch.autograd.grad(E, positions)[0]
```

#### (3) 广延性（Extensivity）

```python
# 能量应与系统大小成正比
E(N atoms) = N × E(1 atom)

# 实现方式:
E_total = Σ E_atom_i  # 原子能量求和
```

### 1.3 对称性约束

#### (1) 平移不变性（Translational Invariance）

```python
# 系统平移不改变能量
E({r_i}) = E({r_i + δ})

实现: 使用相对坐标而非绝对坐标
描述符 = f(r_ij)  # 原子间距离
而非: f(r_i)      # 绝对坐标
```

#### (2) 旋转不变性（Rotational Invariance）

```python
# 系统旋转不改变能量
E({r_i}) = E({R · r_i})  # R是旋转矩阵

实现: 使用标量描述符（距离、角度）
或构建旋转等变特征
```

#### (3) 置换不变性（Permutation Invariance）

```python
# 交换同种原子不改变能量
对于Cu原子: E(Cu_1, Cu_2, ...) = E(Cu_2, Cu_1, ...)

实现: 对原子贡献求和
E_total = Σ_i E_i
E_i = NN(descriptor_i)
```

#### (4) 镜像对称性（Reflection Symmetry）

```python
# 非手性系统的镜像具有相同能量
E({r_i}) = E({-r_i})

注意: 手性分子不满足此对称性！
```

### 1.4 对称性的重要性

**不满足对称性的后果**:
```
❌ 能量预测不一致
❌ 力不守恒
❌ MD模拟不稳定
❌ 违反物理定律
❌ 泛化能力差
```

**满足对称性的好处**:
```
✅ 减少所需训练数据
✅ 提高泛化能力
✅ 物理上合理
✅ MD模拟稳定
✅ 可解释性强
```

## 2. 高效描述局部环境的方法

### 2.1 为什么需要局部环境描述？

```
原子环境 → 描述符 → 神经网络 → 原子能量

直接使用坐标的问题:
❌ 维度不固定（邻居数量变化）
❌ 不满足对称性
❌ 计算效率低

使用描述符:
✅ 固定维度
✅ 满足对称性
✅ 高效计算
```

### 2.2 方法分类

```
局部环境描述方法
├── 基于核方法（Kernel-based）
│   ├── SOAP (Smooth Overlap of Atomic Positions)
│   ├── GAP (Gaussian Approximation Potentials)
│   └── 特点: 数学严格，但计算昂贵
│
└── 基于深度神经网络（DNN-based）
    ├── 基于描述符
    │   ├── Behler-Parrinello (BPNN/HDNNP)
    │   ├── DeePMD (Deep Potential)
    │   └── ANI (Atomic Network)
    │
    └── 基于图神经网络
        ├── SchNet
        ├── NequIP (E(3)-equivariant)
        ├── MACE
        └── PaiNN
```

### 2.3 基于描述符的方法

#### Behler-Parrinello描述符

**径向对称函数（Radial Symmetry Functions）**:
```python
# G1: 简单求和
G1_i = Σ_j f_c(r_ij)

# G2: 高斯展开
G2_i = Σ_j exp(-η(r_ij - R_s)²) · f_c(r_ij)

其中:
- r_ij: 原子i和j之间的距离
- f_c: 截断函数（确保局域性）
- η, R_s: 可调参数
```

**角度对称函数（Angular Symmetry Functions）**:
```python
# G4: 三体角度项
G4_i = 2^(1-ζ) Σ_j,k (1 + λ·cos(θ_ijk))^ζ ·
       exp(-η(r_ij² + r_ik² + r_jk²)) · f_c(r_ij) · f_c(r_ik) · f_c(r_jk)

其中:
- θ_ijk: 原子j-i-k之间的夹角
- ζ, λ: 可调参数
```

**截断函数**:
```python
f_c(r) = {
    0.5 · [cos(π·r/r_c) + 1]  if r < r_c
    0                          if r ≥ r_c
}
```

#### DeePMD描述符

**核心思想**: 使用深度学习自动学习描述符

**平滑版本（se_e2_a）**:
```python
1. 选择局部环境
   neighbors = select_neighbors(atom_i, r_cut)

2. 构建距离矩阵
   R_ij = r_j - r_i  # 相对位置向量

3. 平滑函数
   s(r) = 1/r · f_c(r)

4. 平滑距离矩阵
   s_ij = s(|R_ij|) · R_ij

5. 嵌入网络学习描述符
   D_i = EmbeddingNet(s_ij)
```

**特点**:
- ✅ 自动学习最优描述符
- ✅ 端到端训练
- ✅ 高效计算
- ✅ 满足对称性

### 2.4 基于图神经网络的方法

#### 核心概念

```python
分子作为图:
- 节点: 原子（特征: 原子类型、坐标）
- 边: 化学键或距离阈值内的原子对

消息传递:
for layer in layers:
    # 1. 消息生成
    m_ij = message(h_i, h_j, e_ij)

    # 2. 消息聚合
    m_i = aggregate({m_ij for j in neighbors(i)})

    # 3. 节点更新
    h_i = update(h_i, m_i)
```

#### SchNet示例

```python
class SchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(num_atoms, hidden_dim)
        self.interactions = nn.ModuleList([
            InteractionBlock() for _ in range(num_layers)
        ])
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, atoms, positions, neighbors):
        # 初始嵌入
        h = self.embedding(atoms)

        # 消息传递
        for interaction in self.interactions:
            h = interaction(h, positions, neighbors)

        # 预测原子能量
        E_atoms = self.output(h)
        E_total = E_atoms.sum()

        return E_total
```

### 2.5 方法对比

| 方法 | 描述符设计 | 数据效率 | 计算速度 | 准确性 |
|------|-----------|---------|---------|--------|
| BPNN | 手工设计 | 中等 | 快 | 高 |
| DeePMD | 自动学习 | 中等 | 很快 | 很高 |
| SchNet | 端到端 | 高 | 中等 | 高 |
| NequIP | 等变 | 很高 | 慢 | 很高 |
| MACE | 等变+高阶 | 最高 | 慢 | 最高 |

## 3. 机器学习力场的开篇工作：HDNNP (BPNN)

### 3.1 历史背景

**开创性工作** (Behler & Parrinello, 2007):
- 第一个成功的高维神经网络势（HDNNP）
- 解决了维度灾难问题
- 奠定了ML力场的基础

**核心创新**:
1. 局部能量分解
2. 原子中心对称函数
3. 独立的原子神经网络

### 3.2 HDNNP模型架构

```
            Atom-centered Symmetry Functions
                         ↓
    ┌────────────────────────────────────────────┐
    │  原子1   原子2   ...   原子N               │
    │   ↓       ↓             ↓                  │
    │  G_1     G_2    ...    G_N (描述符)        │
    │   ↓       ↓             ↓                  │
    │  NN_Cu   NN_Cu  ...   NN_Ni (原子网络)     │
    │   ↓       ↓             ↓                  │
    │  E_1     E_2    ...    E_N (原子能量)      │
    └────────────────────────────────────────────┘
                         ↓
                    E_total = Σ E_i
```

### 3.3 数学表述

```python
# 1. 局部环境描述
G_i = {G1_i, G2_i, ..., G4_i, G5_i}  # 对称函数

# 2. 神经网络预测原子能量
E_i = NN_element(G_i)

# 3. 总能量
E_total = Σ_i E_i

# 4. 力的计算
F_i = -∂E_total/∂r_i
```

### 3.4 训练过程

```python
# 损失函数
Loss = w_E · MSE(E_pred, E_DFT) + w_F · MSE(F_pred, F_DFT)

# 训练循环
for epoch in range(num_epochs):
    for batch in data_loader:
        # 前向传播
        G = compute_symmetry_functions(positions)
        E_atoms = neural_network(G)
        E_total = E_atoms.sum()
        F = -grad(E_total, positions)

        # 计算损失
        loss_E = mse(E_total, E_ref)
        loss_F = mse(F, F_ref)
        loss = w_E * loss_E + w_F * loss_F

        # 反向传播
        loss.backward()
        optimizer.step()
```

### 3.5 HDNNP的优缺点

**优点**:
- ✅ 首次实现DFT精度的MD模拟
- ✅ 满足物理对称性
- ✅ 计算效率高（比DFT快10^6倍）
- ✅ 可扩展到大系统

**缺点**:
- ❌ 对称函数需要手工调参
- ❌ 超参数（η, R_s, ζ等）敏感
- ❌ 描述符维度高
- ❌ 训练数据需求大

### 3.6 HDNNP的发展

```
2007  Behler-Parrinello HDNNP (原始版本)
       ↓
2011  多元素系统扩展
       ↓
2015  第四代对称函数
       ↓
2017  wACSF (weighted ACSF)
       ↓
2018  DeePMD (自动学习描述符)
       ↓
2020  图神经网络方法
```

## 4. DeePMD系列详解

### 4.1 DeePMD的核心思想

**突破**: 不再手工设计对称函数，而是让神经网络自动学习最优描述符。

```
HDNNP:  坐标 → 手工对称函数 → 神经网络 → 能量
DeePMD: 坐标 → 嵌入网络（学习描述符）→ 拟合网络 → 能量
```

### 4.2 DeePMD模型架构

```
输入: 原子坐标 {r_1, r_2, ..., r_N}
         ↓
   [局部环境构建]
         ↓
    距离矩阵 R_ij
         ↓
   [平滑处理]
         ↓
    平滑矩阵 s_ij = 1/r_ij · f_c(r_ij) · R_ij
         ↓
   [嵌入网络] (自动学习描述符)
         ↓
    描述符 D_i
         ↓
   [拟合网络] (预测能量)
         ↓
    原子能量 E_i
         ↓
    总能量 E = Σ E_i
```

### 4.3 数学细节

#### (1) 局部环境构建

```python
# 截断半径内的邻居
neighbors_i = {j : |r_ij| < r_cut}

# 相对位置矩阵
R_ij = r_j - r_i  # shape: (N_neighbors, 3)
```

#### (2) 平滑函数

```python
# 平滑截断函数
def f_c(r, r_cut):
    """确保在r_cut处光滑截断"""
    if r < r_cut:
        return 1/r
    else:
        return 0

# 更常用的光滑函数
def smooth_cutoff(r, r_cut, r_smooth=0.5):
    """从r_smooth开始平滑过渡到r_cut"""
    if r < r_smooth:
        return 1/r
    elif r < r_cut:
        u = (r - r_smooth) / (r_cut - r_smooth)
        s = u**3 * (-6*u**2 + 15*u - 10) + 1
        return s / r
    else:
        return 0
```

#### (3) 嵌入网络

```python
class EmbeddingNet(nn.Module):
    """学习原子环境的描述符"""
    def __init__(self, M1=25, M2=50):
        super().__init__()
        self.fc1 = nn.Linear(4, M1)  # 4 = (x,y,z,1/r)
        self.fc2 = nn.Linear(M1, M2)
        self.fc3 = nn.Linear(M2, M2)

    def forward(self, s_ij):
        """
        输入: s_ij shape (N_atoms, N_neighbors, 4)
        输出: D_i shape (N_atoms, M2)
        """
        # 对每个邻居应用网络
        G = torch.tanh(self.fc1(s_ij))
        G = torch.tanh(self.fc2(G))
        G = torch.tanh(self.fc3(G))

        # 聚合邻居贡献（满足置换不变性）
        D = G.mean(dim=1)  # 或 sum
        return D
```

#### (4) 拟合网络

```python
class FittingNet(nn.Module):
    """从描述符预测原子能量"""
    def __init__(self, M2=50, M3=100):
        super().__init__()
        self.fc1 = nn.Linear(M2, M3)
        self.fc2 = nn.Linear(M3, M3)
        self.fc3 = nn.Linear(M3, 1)

    def forward(self, D):
        """
        输入: D shape (N_atoms, M2)
        输出: E shape (N_atoms, 1)
        """
        x = torch.tanh(self.fc1(D))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x
```

### 4.4 DeePMD的描述符类型

#### (1) se_e2_a (Smooth Edition, 2-body, type embedded)

**最常用的描述符**

```python
特点:
- 只考虑两体相互作用
- 平滑版本
- 每种元素独立嵌入
- 最快，适合大多数系统

适用:
✓ 金属、合金
✓ 简单分子
✓ 离子晶体
```

#### (2) se_e2_r (type one-side)

```python
特点:
- 中心原子类型嵌入
- 邻居原子不分类型
- 更适合多元素系统

适用:
✓ 复杂合金
✓ 多元化合物
```

#### (3) se_e3 (包含三体角度信息)

```python
特点:
- 包含三体角度项
- 更高精度
- 计算更昂贵

适用:
✓ 共价键系统
✓ 水、有机分子
✓ 需要角度信息的体系
```

#### (4) hybrid (混合描述符)

```python
特点:
- 结合多种描述符
- 灵活性最高
- 可针对不同原子类型使用不同描述符

示例:
"descriptor": {
    "type": "hybrid",
    "list": [
        {"type": "se_e2_a", ...},  # 用于金属原子
        {"type": "se_e3", ...}     # 用于水分子
    ]
}
```

### 4.5 描述符对比

| 描述符 | 精度 | 速度 | 数据需求 | 适用体系 |
|--------|------|------|----------|----------|
| se_e2_a | 高 | 快 | 中等 | 金属、简单分子 |
| se_e2_r | 高 | 快 | 少 | 多元素系统 |
| se_e3 | 很高 | 中等 | 多 | 共价体系、水 |
| hybrid | 最高 | 慢 | 多 | 复杂异质系统 |

## 5. DeePMD的压缩原理

### 5.1 为什么需要模型压缩？

```
问题:
- 训练好的模型可能很大（数百MB）
- 推理速度受限于模型大小
- 内存占用高

目标:
- 减小模型尺寸（5-10×）
- 加速推理（2-3×）
- 保持精度（<1% 损失）
```

### 5.2 DeePMD压缩方法

#### 核心思想: 知识蒸馏（Knowledge Distillation）

```
大模型（教师）→ 预测 → 训练数据
                ↓
小模型（学生）← 学习 ← 教师的预测
```

#### 压缩流程

```python
1. 训练大模型（教师模型）
   teacher_model = train_large_model(data)

2. 生成预测数据
   E_teacher, F_teacher = teacher_model(structures)

3. 训练小模型（学生模型）
   student_model = train_small_model(
       structures,
       targets=E_teacher  # 使用教师预测
   )

4. 微调（可选）
   student_model = finetune(student_model, real_data)
```

### 5.3 压缩配置示例

```json
{
    "model": {
        "descriptor": {
            "type": "se_e2_a",
            "sel": [60, 60],
            "neuron": [25, 50, 100],  # 教师：更宽
            "axis_neuron": 12
        },
        "fitting_net": {
            "neuron": [240, 240, 240]  # 教师：更深
        }
    }
}

# 压缩后
{
    "model": {
        "descriptor": {
            "type": "se_e2_a",
            "sel": [60, 60],
            "neuron": [10, 20, 40],    # 学生：更窄
            "axis_neuron": 4
        },
        "fitting_net": {
            "neuron": [120, 120]       # 学生：更浅
        }
    }
}
```

### 5.4 压缩命令

```bash
# 1. 训练大模型
dp train input_large.json

# 2. 冻结模型
dp freeze -o graph_large.pb

# 3. 压缩模型
dp compress -i graph_large.pb -o graph_compressed.pb

# 4. 测试压缩模型
dp test -m graph_compressed.pb -s /path/to/data -n 100
```

### 5.5 压缩效果

**典型压缩结果**:

| 指标 | 原始模型 | 压缩模型 | 改进 |
|------|----------|----------|------|
| 模型大小 | 50 MB | 8 MB | 6.25× |
| 推理速度 | 100 ns/step | 45 ns/step | 2.2× |
| 能量误差 | 1 meV/atom | 1.2 meV/atom | +0.2 |
| 力误差 | 30 meV/Å | 35 meV/Å | +5 |

**结论**: 模型大小和速度显著提升，精度损失很小。

### 5.6 压缩的最佳实践

```python
# 1. 先训练高精度大模型
# 2. 确保大模型收敛良好
# 3. 使用充足的训练数据进行压缩
# 4. 压缩后在验证集上测试
# 5. 如果精度下降过多，增大学生模型或使用更多数据
```

## 6. DP-GEN工作原理

### 6.1 主动学习（Active Learning）

**核心思想**: 自动选择最有信息量的数据进行DFT计算

```
传统方法:
人工选择构型 → DFT计算 → 训练模型 → 手动迭代

DP-GEN:
初始模型 → MD探索 → 自动选择构型 → DFT计算 → 更新模型 → 循环
```

### 6.2 DP-GEN工作流程

```
┌─────────────────────────────────────────┐
│  1. 初始化 (Init)                       │
│  - 生成初始构型                         │
│  - 进行少量DFT计算                      │
│  - 训练初始模型                         │
└──────────────┬──────────────────────────┘
               ↓
┌─────────────────────────────────────────┐
│  2. 迭代循环 (Iteration)                │
│                                         │
│  ┌──────────────────────────────┐      │
│  │ a. 训练 (Train)              │      │
│  │ - 并行训练4个模型            │      │
│  │ - 得到模型委员会             │      │
│  └──────────┬───────────────────┘      │
│             ↓                          │
│  ┌──────────────────────────────┐      │
│  │ b. 探索 (Explore)            │      │
│  │ - 使用模型做LAMMPS MD        │      │
│  │ - 在不同温度/压力条件下探索  │      │
│  └──────────┬───────────────────┘      │
│             ↓                          │
│  ┌──────────────────────────────┐      │
│  │ c. 标注 (Label)              │      │
│  │ - 筛选候选构型               │      │
│  │ - 提交DFT任务                │      │
│  │ - 收集DFT结果                │      │
│  └──────────┬───────────────────┘      │
│             ↓                          │
│  ┌──────────────────────────────┐      │
│  │ d. 判断收敛                  │      │
│  │ - 检查模型不确定性           │      │
│  │ - 未收敛→下一轮迭代          │      │
│  │ - 已收敛→完成                │      │
│  └──────────────────────────────┘      │
└─────────────────────────────────────────┘
```

### 6.3 模型委员会（Model Committee）

**关键创新**: 训练多个模型评估不确定性

```python
# 训练4个模型（不同初始化）
models = [model_1, model_2, model_3, model_4]

# 对每个构型预测
E = [model(structure) for model in models]

# 计算不确定性
uncertainty = std(E)  # 标准差

# 决策
if uncertainty > threshold_high:
    # 不确定性太高，模型不可靠，需要DFT计算
    submit_to_DFT(structure)
elif uncertainty < threshold_low:
    # 模型很确定，可信
    accurate_region.append(structure)
else:
    # 候选区域
    candidate.append(structure)
```

### 6.4 构型筛选策略

```python
# 模型偏差（Model Deviation）
f_max_deviation = max_over_atoms(std([F_model_i for i in 1..4]))

# 分类
if f_max_deviation < f_trust_lo:
    # 准确区域（Accurate）
    状态 = "ACCURATE"
    action = "继续MD"

elif f_trust_lo <= f_max_deviation < f_trust_hi:
    # 候选区域（Candidate）
    状态 = "CANDIDATE"
    action = "加入候选池"

else:  # f_max_deviation >= f_trust_hi
    # 失败区域（Failed）
    状态 = "FAILED"
    action = "立即终止MD，标记为失败"
```

### 6.5 DP-GEN的优势

**相比人工生成训练集**:

| 方面 | 人工方法 | DP-GEN |
|------|---------|--------|
| 效率 | 低（需要经验判断）| 高（自动化）|
| 覆盖度 | 有限 | 全面 |
| 数据质量 | 依赖经验 | 自动优化 |
| 迭代周期 | 周-月 | 天 |
| 可重复性 | 低 | 高 |

**数据效率**:
```
传统方法: 10,000-50,000 DFT计算
DP-GEN:    1,000-5,000 DFT计算 (5-10× 减少)
```

### 6.6 收敛标准

**判断DP-GEN是否收敛**:

1. **候选构型比例**:
   ```python
   ratio_candidate = N_candidate / N_total
   if ratio_candidate < 0.03:  # 少于3%
       converged = True
   ```

2. **失败构型**:
   ```python
   if N_failed == 0:  # 没有失败构型
       converged = True
   ```

3. **模型一致性**:
   ```python
   model_consistency = mean(uncertainty)
   if model_consistency < threshold:
       converged = True
   ```

4. **连续迭代无新数据**:
   ```python
   if N_new_DFT[-3:] == [0, 0, 0]:  # 连续3轮无新数据
       converged = True
   ```

## 总结

本章介绍了科学领域机器学习的核心内容：

1. ✅ **物理约束**: 能量守恒、对称性
2. ✅ **描述符方法**: HDNNP、DeePMD、图神经网络
3. ✅ **HDNNP**: 开创性的ML力场
4. ✅ **DeePMD**: 自动学习描述符，多种描述符类型
5. ✅ **模型压缩**: 知识蒸馏，提升效率
6. ✅ **DP-GEN**: 主动学习自动生成训练数据

下一步将进入实践环节，学习如何使用DeePMD和DP-GEN进行实际训练。

## 推荐阅读

### DeePMD论文
1. Zhang, L., et al. (2018). "End-to-end Symmetry Preserving Inter-atomic Potential Energy Model." NeurIPS.
2. Zhang, L., et al. (2018). "Deep Potential Molecular Dynamics." Physical Review Letters.
3. Wang, H., et al. (2018). "DeePMD-kit: A deep learning package for many-body potential energy representation and molecular dynamics." Computer Physics Communications.

### DP-GEN论文
1. Zhang, Y., et al. (2020). "DP-GEN: A concurrent learning platform for the generation of reliable deep learning based potential energy models." Computer Physics Communications.

### 其他ML力场
1. Behler, J., & Parrinello, M. (2007). "Generalized neural-network representation of high-dimensional potential-energy surfaces." Physical Review Letters.
2. Schütt, K. T., et al. (2017). "SchNet." NeurIPS.
3. Batzner, S., et al. (2022). "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials." Nature Communications.

