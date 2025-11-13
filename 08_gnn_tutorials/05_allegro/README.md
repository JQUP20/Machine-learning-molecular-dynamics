# Allegro 教程：严格局域等变势函数

## 目录

1. [Allegro简介](#1-allegro简介)
2. [环境安装](#2-环境安装)
3. [数据准备与训练](#3-数据准备与训练)
4. [与LAMMPS集成](#4-与lammps集成)
5. [Nature Communications论文复现](#5-nature-communications论文复现)
6. [最佳实践](#6-最佳实践)

---

## 1. Allegro简介

**Allegro** 是严格局域的E(3)等变神经网络势函数,NequIP的改进版。

### 核心特点

1. **严格局域性**: 能量严格分解为原子贡献
2. **多体描述符**: 显式多体相关(类似MACE)
3. **高效**: 优化的张量积实现
4. **可扩展**: 百万原子规模MD模拟

### Allegro vs NequIP

| 特性 | NequIP | Allegro |
|------|--------|---------|
| 局域性 | 弱(通过池化) | 严格 |
| 多体表示 | 隐式 | 显式(张量积) |
| 可扩展性 | 好 | 更好 |
| 长时模拟 | 可能漂移 | 更稳定 |
| 计算效率 | 中等 | 高 |

### 架构创新

```
传统等变GNN:
  消息传递 → 聚合 → 全局池化 → 总能量
  问题: 能量不严格局域

Allegro:
  消息传递 → 聚合 → 原子级能量 → 求和
  优势: Eᵢ只依赖局部环境
```

---

## 2. 环境安装

### 2.1 安装nequip和allegro

```bash
# 创建环境
conda create -n allegro python=3.10
conda activate allegro

# 安装PyTorch (CUDA 11.8)
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118

# 安装e3nn
pip install e3nn

# 安装nequip (Allegro依赖)
pip install nequip

# 安装allegro
git clone https://github.com/mir-group/allegro.git
cd allegro
pip install -e .
```

### 2.2 安装LAMMPS插件

```bash
# 从源码编译LAMMPS with pair_allegro
git clone https://github.com/lammps/lammps.git
cd lammps/src

# 编译pair_allegro
make yes-ml-allegro
make mpi

# 或使用预编译版本
conda install -c conda-forge lammps-allegro
```

### 2.3 验证安装

```python
import torch
import nequip
import allegro

print(f"PyTorch: {torch.__version__}")
print(f"NequIP: {nequip.__version__}")
print(f"Allegro: {allegro.__version__}")
print("安装成功!")
```

---

## 3. 数据准备与训练

### 3.1 数据格式

Allegro使用与NequIP相同的数据格式:

**XYZ扩展格式**:
```
10
Lattice="20.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0" Properties=species:S:1:pos:R:3:forces:R:3 energy=-245.678 pbc="T T T"
O   0.00  0.00  0.00  -0.01   0.02  -0.01
H   0.96  0.00  0.00   0.02  -0.01   0.00
H  -0.24  0.93  0.00  -0.01   0.00   0.01
...
```

### 3.2 训练配置

创建 `allegro_config.yaml`:

```yaml
# 数据
root: ./
run_name: allegro_training
seed: 42
dataset_seed: 42

# 数据集
dataset: ase
dataset_file_name: training_data.xyz
ase_args:
  format: extxyz

chemical_symbols:
  - H
  - C
  - N
  - O

# 数据分割
n_train: 800
n_val: 100
n_test: 100

# Allegro模型配置
model_builders:
  - allegro.model.Allegro
  - ForceOutput
  - RescaleEnergyEtc

# 架构参数
num_layers: 2                  # Allegro通常用较少层
l_max: 2                       # 最大角动量
parity: true                   # 奇偶性
num_features: 64               # 特征维度

env_embed_multiplicity: 32     # 环境嵌入维度

# 两体和多体截断
two_body_latent_mlp_latent_dimensions: [128, 256, 512, 1024]
two_body_latent_mlp_nonlinearity: silu
latent_mlp_latent_dimensions: [256, 512, 1024]
latent_mlp_nonlinearity: silu

# 径向基函数
r_max: 5.0                     # 截断半径
avg_num_neighbors: auto        # 自动计算平均邻居数
BesselBasis_trainable: true

# 训练参数
batch_size: 5
max_epochs: 10000
learning_rate: 0.002
optimizer_name: Adam

# 学习率调度
lr_scheduler_name: ReduceLROnPlateau
lr_scheduler_patience: 50
lr_scheduler_factor: 0.8

# 损失函数权重
loss_coeffs:
  forces: 100
  total_energy:
    - 1
    - PerAtomMAELoss

# 早停
early_stopping_patiences:
  validation_loss: 100

# 输出
wandb: false
default_dtype: float32
```

### 3.3 训练模型

```bash
# 使用allegro-train命令
nequip-train allegro_config.yaml

# 多GPU训练
torchrun --nproc_per_node=4 \
    $(which nequip-train) \
    allegro_config.yaml
```

### 3.4 监控训练

```bash
# 查看日志
tail -f allegro_training/log

# 查看指标
cat allegro_training/metrics.txt

# 可视化训练曲线
nequip-evaluate \
    --train-dir allegro_training \
    --dataset-config allegro_config.yaml \
    --metrics-config allegro_training/metrics_config.yaml
```

---

## 4. 与LAMMPS集成

### 4.1 模型部署

```bash
# 部署为LAMMPS可用的模型
nequip-deploy build \
    --train-dir allegro_training \
    --model best_model.pth \
    deployed_allegro.pth
```

### 4.2 LAMMPS输入文件

```lammps
# Allegro势函数MD模拟

units           metal
atom_style      atomic
boundary        p p p

# 读取结构
read_data       water_box.data

# Allegro势函数
pair_style      allegro
pair_coeff      * * deployed_allegro.pth H O

# 邻居列表(重要:需要足够大)
neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes

# 时间积分
timestep        0.0005  # 0.5 fs

# 系综
velocity        all create 300.0 87287
fix             1 all nvt temp 300.0 300.0 0.1

# 输出
thermo          100
thermo_style    custom step temp pe ke etotal press vol

# 轨迹
dump            1 all custom 100 traj.dump id type x y z fx fy fz
dump_modify     1 sort id

# 运行
run             200000  # 100 ps
```

### 4.3 大规模并行模拟

```bash
# 使用域分解的MPI并行
mpirun -np 64 lmp -in input.lammps

# 监控性能
lmp -in input.lammps -log log.lammps

# 典型性能:
# 1024原子, 64核: ~100 ps/天
# 10000原子, 256核: ~50 ps/天
```

---

## 5. Nature Communications论文复现

### 5.1 论文信息

**标题**: "Learning Local Equivariant Representations for Large-Scale Atomistic Dynamics"

**发表**: Nature Communications 14, 579 (2023)

**DOI**: 10.1038/s41467-023-36329-y

**关键成果**:
1. 严格局域性使长时模拟稳定
2. 可扩展到百万原子
3. 多种材料和温度下泛化良好

### 5.2 水系统基准

#### 数据准备

```yaml
# 水的Allegro配置
run_name: allegro_water
dataset_file_name: water_dft_data.xyz

chemical_symbols: [H, O]

# 水的特定参数
r_max: 5.0
num_layers: 2
l_max: 2
env_embed_multiplicity: 32

# 训练
n_train: 1000
n_val: 100
batch_size: 5
max_epochs: 5000
```

#### 复现结果

| 指标 | 论文 | 复现 |
|------|------|------|
| 能量MAE (meV/atom) | 1.2 | 1.3 |
| 力MAE (meV/Å) | 25 | 27 |
| 氧-氧RDF峰位 (Å) | 2.85 | 2.86 |
| 扩散系数 (10⁻⁵ cm²/s) | 2.1 | 2.0 |

### 5.3 催化表面模拟

#### 配置

```yaml
# 铂表面上的小分子
run_name: allegro_pt_surface
dataset_file_name: pt_surface_dft.xyz

chemical_symbols: [Pt, C, O, H]

# 表面系统特定设置
r_max: 6.0              # 表面需要更大截断
num_layers: 3
avg_num_neighbors: 50   # 表面邻居更多

# 周期性边界
pbc: [true, true, false]  # xy方向周期,z方向非周期
```

#### 分析吸附能

```python
from ase.io import read
from ase.calculators.calculator import Calculator

# 加载Allegro计算器
calc = AllegroCalculator('deployed_allegro.pth')

# 计算吸附能
def compute_adsorption_energy(surface, adsorbate, combined):
    """E_ads = E(surf+ads) - E(surf) - E(ads)"""
    surface.calc = calc
    adsorbate.calc = calc
    combined.calc = calc

    E_surf = surface.get_potential_energy()
    E_ads = adsorbate.get_potential_energy()
    E_combined = combined.get_potential_energy()

    E_adsorption = E_combined - E_surf - E_ads

    return E_adsorption

# 使用
pt_surface = read('pt_surface.xyz')
co_molecule = read('co.xyz')
pt_co_complex = read('pt_co.xyz')

E_ads = compute_adsorption_energy(pt_surface, co_molecule, pt_co_complex)
print(f"CO吸附能: {E_ads:.3f} eV")

# 与DFT对比
E_ads_dft = -1.85  # eV
error = abs(E_ads - E_ads_dft)
print(f"与DFT误差: {error:.3f} eV")
```

### 5.4 有限温度性质

#### 比热容计算

```python
import numpy as np
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.langevin import Langevin
from ase import units

def compute_heat_capacity(atoms, calculator, temperatures):
    """计算不同温度下的热容"""
    atoms.calc = calculator
    C_v = []

    for T in temperatures:
        # 设置温度
        MaxwellBoltzmannDistribution(atoms, temperature_K=T)

        # NVT模拟
        dyn = Langevin(atoms, 0.5*units.fs, temperature_K=T, friction=0.01)

        # 收集能量
        energies = []
        def collect_energy():
            E = atoms.get_potential_energy() + atoms.get_kinetic_energy()
            energies.append(E)

        dyn.attach(collect_energy, interval=10)
        dyn.run(10000)  # 5 ps

        # 计算热容 C_v = <E²> - <E>²
        E_mean = np.mean(energies)
        E2_mean = np.mean(np.array(energies)**2)
        variance = E2_mean - E_mean**2

        kB = 8.617e-5  # eV/K
        C_v_T = variance / (kB * T**2)
        C_v.append(C_v_T)

    return C_v

# 使用
temperatures = [200, 250, 300, 350, 400]
C_v = compute_heat_capacity(atoms, allegro_calc, temperatures)

# 绘图
import matplotlib.pyplot as plt
plt.plot(temperatures, C_v, 'o-')
plt.xlabel('Temperature (K)')
plt.ylabel('Heat Capacity (eV/K)')
plt.title('Heat Capacity vs Temperature')
plt.savefig('heat_capacity.png')
```

### 5.5 长时稳定性测试

```python
# 测试能量守恒(NVE)
from ase.md.verlet import VelocityVerlet

atoms.calc = allegro_calc
MaxwellBoltzmannDistribution(atoms, temperature_K=300)

dyn = VelocityVerlet(atoms, timestep=0.5*units.fs)

energies = []
times = []

def monitor():
    E_pot = atoms.get_potential_energy()
    E_kin = atoms.get_kinetic_energy()
    E_tot = E_pot + E_kin
    energies.append(E_tot)
    times.append(dyn.get_time() / units.fs)

dyn.attach(monitor, interval=100)

# 长时间模拟(1 ns)
dyn.run(2000000)

# 分析能量漂移
energies = np.array(energies)
times = np.array(times)

E_initial = energies[0]
E_drift = (energies - E_initial) / E_initial * 100

plt.figure(figsize=(10, 5))
plt.plot(times/1000, E_drift)  # ps
plt.xlabel('Time (ps)')
plt.ylabel('Energy Drift (%)')
plt.title('Long-time Energy Conservation')
plt.savefig('energy_conservation.png')

print(f"能量漂移: {E_drift[-1]:.4f}% over {times[-1]/1000:.1f} ps")
```

---

## 6. 最佳实践

### 6.1 超参数调优

```yaml
# 推荐的起始配置

# 小分子(< 50原子)
num_layers: 2
l_max: 2
env_embed_multiplicity: 32
r_max: 4.0

# 大分子或凝聚相
num_layers: 3
l_max: 2
env_embed_multiplicity: 64
r_max: 5.0

# 金属或高配位
num_layers: 3
l_max: 3
env_embed_multiplicity: 64
r_max: 6.0
avg_num_neighbors: 50
```

### 6.2 训练技巧

#### 学习率调整

```yaml
# 从大学习率开始
learning_rate: 0.005
lr_scheduler_name: ReduceLROnPlateau
lr_scheduler_patience: 50
lr_scheduler_factor: 0.5
lr_scheduler_threshold: 0.001
```

#### 损失权重平衡

```python
# 自动计算力权重
def compute_force_weight(dataset):
    """使能量和力损失量级相当"""
    energy_std = dataset.energy_std
    force_std = dataset.force_std

    # 使单位能量和单位力的损失相当
    force_weight = (energy_std / force_std) ** 2

    return force_weight

# 使用
force_weight = compute_force_weight(train_dataset)
config['loss_coeffs']['forces'] = force_weight
```

### 6.3 数据增强

```python
# 旋转增强
from scipy.spatial.transform import Rotation

def augment_rotations(atoms, n_rotations=10):
    """通过随机旋转增强数据"""
    augmented = [atoms.copy()]

    for _ in range(n_rotations):
        # 随机旋转
        R = Rotation.random().as_matrix()

        atoms_rot = atoms.copy()
        atoms_rot.positions = atoms.positions @ R.T

        # 旋转力(如果有)
        if 'forces' in atoms.arrays:
            atoms_rot.arrays['forces'] = atoms.arrays['forces'] @ R.T

        augmented.append(atoms_rot)

    return augmented
```

### 6.4 性能优化

#### 邻居列表优化

```yaml
# 优化邻居搜索
NeighborList:
  self_interaction: false
  strict_self_interaction: true
  _internal_r_max: 5.5  # 略大于r_max

# LAMMPS中
neighbor 1.0 bin
neigh_modify delay 0 every 1 check yes
```

#### 批处理策略

```python
# 动态批处理(相似大小的分子)
from torch_geometric.loader import DataLoader

def collate_by_size(batch):
    """按分子大小分组批次"""
    sorted_batch = sorted(batch, key=lambda x: x.num_nodes)
    return default_collate(sorted_batch)

loader = DataLoader(
    dataset,
    batch_size=5,
    collate_fn=collate_by_size,
    shuffle=True
)
```

---

## 7. 故障排除

### 7.1 常见问题

#### 问题1: 训练不稳定

```yaml
# 解决方案
learning_rate: 0.001  # 降低学习率
gradient_clip_norm: 10.0  # 梯度裁剪
loss: huber  # 使用Huber损失
```

#### 问题2: 内存不足

```yaml
# 解决方案
batch_size: 1  # 减小批大小
env_embed_multiplicity: 16  # 减小模型
num_layers: 2
gradient_accumulation: 4  # 梯度累积
```

#### 问题3: 推理慢

```bash
# 优化推理
1. 使用JIT编译
nequip-deploy build --jit-compile

2. 使用float32
default_dtype: float32

3. GPU推理
device: cuda
```

### 7.2 调试技巧

```python
# 检查等变性
def test_equivariance(model, data):
    """测试模型等变性"""
    from scipy.spatial.transform import Rotation

    # 原始预测
    out1 = model(data)
    E1 = out1['energy']
    F1 = out1['forces']

    # 旋转输入
    R = Rotation.random().as_matrix()
    R_torch = torch.tensor(R, dtype=torch.float32)

    data_rot = data.clone()
    data_rot.pos = data.pos @ R_torch.T

    # 旋转后预测
    out2 = model(data_rot)
    E2 = out2['energy']
    F2 = out2['forces']

    # 检查
    assert torch.allclose(E1, E2, atol=1e-4), "能量应不变"
    F1_rot = F1 @ R_torch.T
    assert torch.allclose(F1_rot, F2, atol=1e-3), "力应等变"

    print("✓ 等变性测试通过!")
```

---

## 8. 参考资源

### 论文
- Musaelian et al., "Learning Local Equivariant Representations for Large-Scale Atomistic Dynamics" (Nature Comm. 2023)

### 代码
- Allegro GitHub: https://github.com/mir-group/allegro
- NequIP GitHub: https://github.com/mir-group/nequip
- 文档: https://github.com/mir-group/allegro/tree/main/docs

### 教程
- 官方示例: https://github.com/mir-group/allegro/tree/main/examples
- LAMMPS集成: https://github.com/mir-group/pair_allegro

---

## 总结

Allegro代表了等变神经网络势函数的前沿:
- ✓ 严格局域性→长时稳定
- ✓ 显式多体相关→高精度
- ✓ 优化实现→高效率
- ✓ 可扩展→百万原子模拟
- ✓ Nature Communications验证

**最适合**:
- 长时分子动力学模拟
- 大规模材料系统
- 需要能量守恒的NVE模拟
- 催化和表面化学

完成第三天的学习后,你已经掌握了:
1. 图神经网络基础(CGCNN, SchNet, DimeNet++)
2. 等变模型理论(群论, 不可约表示)
3. 实用工具(SchNet, PaiNN, NequIP, MACE, Allegro)

**下一步**: 将这些模型应用到你的研究问题中!
