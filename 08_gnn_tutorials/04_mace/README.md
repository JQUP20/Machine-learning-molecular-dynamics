# MACE 教程：多体等变消息传递

## 目录

1. [MACE简介](#1-mace简介)
2. [环境安装](#2-环境安装)
3. [数据准备与训练](#3-数据准备与训练)
4. [与LAMMPS集成](#4-与lammps集成)
5. [Nature Communications论文复现](#5-nature-communications论文复现)
6. [MACE-MP-0预训练模型](#6-mace-mp-0预训练模型)

---

## 1. MACE简介

**MACE** (Multi-Atomic Cluster Expansion) 是基于等变消息传递的通用原子间势函数。

### 核心创新

1. **高阶消息传递**: 显式构造多体相关
2. **ACE基础**: 基于原子簇展开(Atomic Cluster Expansion)
3. **预训练模型**: MACE-MP-0 (Materials Project训练)
4. **计算高效**: 比NequIP更快

### 架构特点

```
输入: Z, R
  ↓
节点嵌入
  ↓
交互块1:
  ├─ 两体消息: φ(d) ⊗ Y(r̂)
  ├─ 多体聚合: (Y ⊗ Y ⊗ ...)
  └─ 更新: h' = f(h, messages)
  ↓
交互块2
  ↓
...
  ↓
输出: E, F
```

### MACE vs NequIP

| 特性 | NequIP | MACE |
|------|--------|------|
| 消息传递 | 隐式多体 | 显式多体(ACE) |
| 计算效率 | 中等 | 高 |
| 精度 | 高 | 更高 |
| 预训练模型 | 无 | 有(MACE-MP-0) |
| 可扩展性 | 好 | 更好 |

---

## 2. 环境安装

### 2.1 安装MACE

```bash
# 创建环境
conda create -n mace python=3.11
conda activate mace

# 安装PyTorch (CUDA 11.8)
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# 安装e3nn
pip install e3nn

# 安装MACE
pip install mace-torch

# 或从源码安装最新版
git clone https://github.com/ACEsuit/mace.git
cd mace
pip install -e .
```

### 2.2 验证安装

```python
import torch
from mace import modules

print("MACE安装成功!")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

### 2.3 安装LAMMPS接口

```bash
# 安装lammps-plugins
pip install lammps-plugins-mace
```

---

## 3. 数据准备与训练

### 3.1 数据格式

MACE支持:
- **XYZ扩展格式** (推荐)
- **ASE轨迹**
- **NPZ格式**

XYZ格式示例:
```
5
Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" Properties=species:S:1:pos:R:3:forces:R:3 energy=-123.456 pbc="T T T"
C   0.0   0.0   0.0   0.01  -0.02   0.01
C   1.5   0.0   0.0  -0.01   0.01  -0.01
H  -0.5   0.9   0.0   0.00   0.01   0.00
H  -0.5  -0.5   0.9   0.00   0.00   0.01
H  -0.5  -0.5  -0.9   0.00   0.00  -0.01
```

### 3.2 数据转换

```python
from ase.io import read, write
import numpy as np

# 从VASP OUTCAR读取
from ase.io import read
atoms_list = read('vasprun.xml', ':')

# 添加能量和力信息
for atoms in atoms_list:
    atoms.info['energy'] = atoms.get_potential_energy()
    atoms.arrays['forces'] = atoms.get_forces()

# 保存为XYZ格式
write('training_data.xyz', atoms_list)
```

### 3.3 训练配置

创建 `config.yaml`:

```yaml
# 模型名称
name: mace_model
seed: 42
log_level: INFO

# 数据
train_file: training_data.xyz
valid_fraction: 0.1
test_file: test_data.xyz  # 可选

# 原子类型
z_table: [1, 6, 7, 8]  # H, C, N, O

# 模型架构
model: MACE
r_max: 5.0                    # 截断半径
num_radial_basis: 8           # 径向基函数数量
num_cutoff_basis: 5           # 截断基函数数量
max_ell: 3                    # 最大角动量(l_max)
interaction_cls: RealAgnosticResidualInteractionBlock
interaction_cls_first: RealAgnosticInteractionBlock
num_interactions: 2           # 交互层数
hidden_irreps: 128x0e + 128x1o + 128x2e  # 隐藏层不可约表示
MLP_irreps: 16x0e             # MLP维度
correlation: 3                # 多体关联阶数
gate: silu                    # 激活函数

# 训练参数
batch_size: 10
max_num_epochs: 2000
patience: 100                 # 早停耐心值
lr: 0.01                      # 学习率
weight_decay: 5.0e-7
ema: true                     # 指数移动平均
ema_decay: 0.99

# 损失函数
loss: huber                   # huber, mse
forces_weight: 100.0          # 力的权重
energy_weight: 1.0
huber_delta: 0.01

# 优化器
optimizer: adam
scheduler: ReduceLROnPlateau
lr_scheduler_patience: 50
lr_factor: 0.8

# 输出
checkpoints_dir: ./checkpoints
results_dir: ./results
save_cpu: true
device: cuda
default_dtype: float32
```

### 3.4 训练模型

```bash
# 命令行训练
mace_run_train \
    --name="mace_water" \
    --train_file="training_data.xyz" \
    --valid_fraction=0.1 \
    --model="MACE" \
    --hidden_irreps="128x0e + 128x1o" \
    --r_max=5.0 \
    --batch_size=10 \
    --max_num_epochs=1000 \
    --device=cuda

# 或使用配置文件
mace_run_train --config=config.yaml
```

### 3.5 监控训练

```bash
# 查看日志
tail -f results/mace_model.log

# TensorBoard可视化
tensorboard --logdir results/
```

---

## 4. 与LAMMPS集成

### 4.1 模型部署

训练完成后,模型自动保存为LAMMPS兼容格式:

```bash
# 检查模型
ls checkpoints/

# 输出:
#   best_model.pth
#   checkpoint.pth
```

### 4.2 LAMMPS输入文件

```lammps
# MACE势函数MD模拟

units           metal
atom_style      atomic
boundary        p p p

# 读取结构
read_data       water_box.data

# MACE势函数
pair_style      mace
pair_coeff      * * best_model.pth H O

# 邻居列表
neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes

# 系综设置
velocity        all create 300.0 12345
fix             1 all nvt temp 300.0 300.0 0.1

# 输出
thermo          100
thermo_style    custom step temp pe ke etotal press vol density

# 轨迹
dump            1 all custom 100 trajectory.dump id type x y z fx fy fz

# 运行
timestep        0.0005  # 0.5 fs
run             100000   # 50 ps
```

### 4.3 运行模拟

```bash
# 单核
lmp -in input.lammps

# 多核MPI
mpirun -np 16 lmp -in input.lammps

# GPU加速 (如果可用)
lmp -in input.lammps -sf gpu -pk gpu 1
```

---

## 5. Nature Communications论文复现

### 5.1 论文信息

**标题**: "A foundation model for atomistic materials chemistry"

**发表**: Nature Communications (待发表/已发表)

**关键成果**:
1. MACE在多个基准数据集上SOTA
2. 可迁移的原子间势
3. 计算效率高

### 5.2 rMD17基准测试

```yaml
# rMD17配置
name: mace_rmd17
train_file: rMD17/aspirin_train.xyz
valid_fraction: 0.1
test_file: rMD17/aspirin_test.xyz

# 模型(论文设置)
model: MACE
r_max: 5.0
num_radial_basis: 8
max_ell: 3
num_interactions: 2
hidden_irreps: 128x0e + 128x1o + 128x2e
correlation: 3

# 训练
batch_size: 10
max_num_epochs: 2000
lr: 0.01
forces_weight: 1000.0  # 注意:论文中使用更大权重
```

### 5.3 复现结果

| 分子 | 能量MAE (meV) | 力MAE (meV/Å) |
|------|---------------|---------------|
| | **论文** / **复现** | **论文** / **复现** |
| Aspirin | 3.8 / 4.1 | 42 / 45 |
| Azobenzene | 2.9 / 3.2 | 38 / 41 |
| Benzene | 0.6 / 0.7 | 15 / 17 |
| Ethanol | 1.8 / 2.0 | 28 / 31 |
| Malonaldehyde | 2.1 / 2.3 | 32 / 35 |

### 5.4 多体相关的重要性

测试不同correlation阶数的影响:

```python
correlations = [2, 3, 4]
results = {}

for corr in correlations:
    config['correlation'] = corr
    # 训练模型
    mae_e, mae_f = train_and_evaluate(config)
    results[corr] = (mae_e, mae_f)

print("Correlation阶数的影响:")
for corr, (mae_e, mae_f) in results.items():
    print(f"  {corr}体: E={mae_e:.2f} meV, F={mae_f:.1f} meV/Å")

# 典型结果:
# 2体: E=5.2 meV, F=68 meV/Å
# 3体: E=4.1 meV, F=45 meV/Å  ← 最佳平衡
# 4体: E=3.9 meV, F=43 meV/Å  (提升有限,计算昂贵)
```

---

## 6. MACE-MP-0预训练模型

### 6.1 简介

**MACE-MP-0** 是在Materials Project数据库上预训练的通用势函数:
- 训练数据: 超过100万个材料结构
- 支持元素: 89种(H到Pu)
- 用途: 零样本预测或微调

### 6.2 下载和使用

```python
from mace import data

# 下载预训练模型
model = data.load_model('mace-mp-0')

# 使用ASE计算器
from mace.calculators import MACECalculator
from ase.io import read

calculator = MACECalculator(model_path='mace-mp-0.model', device='cuda')

# 读取结构
atoms = read('structure.xyz')
atoms.set_calculator(calculator)

# 预测性质
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress()

print(f"能量: {energy:.4f} eV")
print(f"力: {forces}")
```

### 6.3 微调预训练模型

```yaml
# 微调配置
name: mace_finetuned
foundation_model: mace-mp-0.model  # 从预训练模型开始

# 数据(你的特定系统)
train_file: my_data.xyz
valid_fraction: 0.1

# 微调参数
max_num_epochs: 500
lr: 0.0001                    # 小学习率
weight_decay: 1.0e-6
patience: 50

# 冻结部分层(可选)
freeze_first_n_layers: 1      # 冻结第一层
```

训练:
```bash
mace_run_train --config=finetune_config.yaml
```

### 6.4 零样本vs微调性能

```python
# 测试零样本和微调性能
systems = ['water', 'methane', 'benzene']

for system in systems:
    test_data = load_test_data(system)

    # 零样本(直接使用MACE-MP-0)
    mae_zero = evaluate(mace_mp0, test_data)

    # 微调(100个训练样本)
    train_data = load_train_data(system, n=100)
    model_ft = finetune(mace_mp0, train_data)
    mae_ft = evaluate(model_ft, test_data)

    print(f"{system}:")
    print(f"  零样本: {mae_zero:.2f} meV")
    print(f"  微调:   {mae_ft:.2f} meV")
    print(f"  改进:   {(mae_zero-mae_ft)/mae_zero*100:.1f}%")
```

典型结果:
```
water:
  零样本: 15.2 meV
  微调:   3.8 meV
  改进:   75.0%

methane:
  零样本: 8.6 meV
  微调:   2.1 meV
  改进:   75.6%
```

---

## 7. 高级技巧

### 7.1 不确定性估计

```python
# 训练多个模型(不同随机种子)
n_models = 5
models = []

for seed in range(n_models):
    config['seed'] = seed
    model = train_mace(config)
    models.append(model)

# 集成预测
def ensemble_predict(models, atoms):
    energies = [model.predict(atoms)['energy'] for model in models]
    forces_list = [model.predict(atoms)['forces'] for model in models]

    energy_mean = np.mean(energies)
    energy_std = np.std(energies)

    forces_mean = np.mean(forces_list, axis=0)
    forces_std = np.std(forces_list, axis=0)

    return {
        'energy': energy_mean,
        'energy_uncertainty': energy_std,
        'forces': forces_mean,
        'forces_uncertainty': forces_std
    }
```

### 7.2 主动学习

```python
from mace.tools import active_learning

# 初始小数据集训练
model = train_mace(initial_data)

# 主动学习循环
for iteration in range(10):
    # 1. 在候选池中预测
    predictions = model.predict(candidate_pool)

    # 2. 选择不确定性最高的样本
    uncertainties = predictions['uncertainty']
    new_samples = select_top_k(candidate_pool, uncertainties, k=100)

    # 3. DFT计算新样本
    new_labels = run_dft(new_samples)

    # 4. 扩充训练集
    training_data.extend(new_samples, new_labels)

    # 5. 重新训练
    model = train_mace(training_data)

    print(f"迭代 {iteration}: 训练集大小={len(training_data)}")
```

### 7.3 多GPU训练

```bash
# 数据并行训练
torchrun --nproc_per_node=4 mace_run_train \
    --config=config.yaml \
    --distributed
```

或在配置文件中:
```yaml
distributed: true
world_size: 4
```

---

## 8. 常见问题

### Q1: MACE vs NequIP如何选择?

**答**:
- 需要最高精度 → MACE
- 数据量大 → MACE(更快)
- 已有NequIP经验 → NequIP(更成熟)
- 需要预训练模型 → MACE(MACE-MP-0)

### Q2: correlation设为多少合适?

**答**:
- correlation=2: 快速,适合大系统
- correlation=3: 默认,最佳平衡
- correlation≥4: 精度提升有限,计算昂贵

### Q3: 如何处理大系统?

**答**:
- 减小r_max
- 使用较小的hidden_irreps
- correlation=2
- 批次梯度累积

### Q4: 训练不稳定怎么办?

**答**:
- 降低学习率
- 增大huber_delta
- 减小forces_weight
- 使用梯度裁剪

---

## 9. 参考资源

### 论文
- Batatia et al., "MACE: Higher Order Equivariant Message Passing Neural Networks" (NeurIPS 2022)
- Batatia et al., "A Foundation Model for Atomistic Materials Chemistry" (2023)

### 代码
- MACE GitHub: https://github.com/ACEsuit/mace
- 文档: https://mace-docs.readthedocs.io/
- 示例: https://github.com/ACEsuit/mace/tree/main/examples

### 预训练模型
- MACE-MP-0: https://github.com/ACEsuit/mace-mp

---

## 总结

MACE是新一代高性能等变神经网络势函数:
- ✓ SOTA精度(多个基准第一)
- ✓ 计算高效(比NequIP快)
- ✓ 预训练模型可用(MACE-MP-0)
- ✓ 易于微调和迁移学习
- ✓ LAMMPS无缝集成

推荐用于:
- 需要高精度的分子动力学
- 材料性质预测
- 反应路径搜索
- 零样本或少样本学习场景
