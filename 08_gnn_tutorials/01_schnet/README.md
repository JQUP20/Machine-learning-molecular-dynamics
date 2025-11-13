# SchNet 教程：从基础到分子动力学

## 目录

1. [SchNetPack 简介](#1-schnetpack-简介)
2. [环境安装](#2-环境安装)
3. [QM9数据集准备](#3-qm9数据集准备)
4. [训练SchNet模型](#4-训练schnet模型)
5. [模型评估](#5-模型评估)
6. [分子动力学模拟](#6-分子动力学模拟)
7. [性质计算](#7-性质计算)

---

## 1. SchNetPack 简介

**SchNetPack** 是一个用于深度学习分子和材料性质的工具包。

### 特点

- 实现了 SchNet、PaiNN 等多种模型
- 与 ASE 无缝集成
- 支持分子动力学模拟
- 提供预训练模型
- 易于扩展和自定义

### 架构图

```
SchNetPack
├── data/              # 数据加载和预处理
├── representation/    # SchNet等模型实现
├── atomistic/        # 原子性质预测
├── transform/        # 数据变换
└── md/               # 分子动力学
```

---

## 2. 环境安装

### 2.1 安装依赖

```bash
# 创建conda环境
conda create -n schnet python=3.10
conda activate schnet

# 安装PyTorch (根据CUDA版本选择)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# 安装SchNetPack
pip install schnetpack

# 安装其他依赖
pip install ase matplotlib numpy scipy h5py

# 可选: 安装Jupyter用于交互式开发
pip install jupyter
```

### 2.2 验证安装

```python
import torch
import schnetpack as spk
from ase import Atoms

print(f"PyTorch version: {torch.__version__}")
print(f"SchNetPack version: {spk.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

---

## 3. QM9数据集准备

### 3.1 QM9数据集简介

**QM9**是最常用的分子性质基准数据集:
- 包含 ~134,000 个有机小分子
- 每个分子最多9个重原子(C, N, O, F)
- 包含19种量子化学性质

**性质包括**:
- 偶极矩 (μ)
- 极化率 (α)
- HOMO/LUMO能级
- 能隙 (ε_gap)
- 零点振动能 (ZPVE)
- 内能 (U), 焓 (H), 自由能 (G)
- 热容 (C_v)

### 3.2 数据集下载

使用提供的脚本:

```bash
python download_qm9.py
```

脚本内容见 `download_qm9.py`

### 3.3 数据集探索

```python
# 加载数据集
from schnetpack.datasets import QM9

# 下载并加载
qm9_data = QM9(
    './qm9_data',
    download=True,
    remove_uncharacterized=True
)

print(f"数据集大小: {len(qm9_data)}")
print(f"可用性质: {qm9_data.available_properties}")

# 查看单个样本
sample = qm9_data[0]
print("\n样本结构:")
for key, value in sample.items():
    print(f"  {key}: {value.shape if hasattr(value, 'shape') else value}")
```

输出:
```
数据集大小: 130831
可用性质: ['energy_U0', 'energy_U', 'enthalpy_H', 'free_energy', 'heat_capacity', ...]

样本结构:
  _atomic_numbers: torch.Size([5])
  _positions: torch.Size([5, 3])
  energy_U0: torch.Size([1])
  dipole_moment: torch.Size([1])
  ...
```

### 3.4 数据可视化

```python
import matplotlib.pyplot as plt
import numpy as np

# 提取能量分布
energies = [qm9_data[i]['energy_U0'].item() for i in range(1000)]

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(energies, bins=50)
plt.xlabel('Energy (eV)')
plt.ylabel('Count')
plt.title('Energy Distribution')

# 查看分子大小分布
sizes = [len(qm9_data[i]['_atomic_numbers']) for i in range(1000)]
plt.subplot(1, 2, 2)
plt.hist(sizes, bins=range(1, 10))
plt.xlabel('Number of Atoms')
plt.ylabel('Count')
plt.title('Molecule Size Distribution')
plt.tight_layout()
plt.savefig('qm9_statistics.png')
```

---

## 4. 训练SchNet模型

### 4.1 配置训练参数

创建配置文件 `config.yaml`:

```yaml
# 数据
data:
  dataset: qm9
  datapath: ./qm9_data
  split: [0.8, 0.1, 0.1]  # 训练/验证/测试
  batch_size: 32
  num_workers: 4
  property: energy_U0      # 预测的性质

# 模型
model:
  name: schnet
  n_atom_basis: 128        # 原子特征维度
  n_interactions: 6        # 交互模块数量
  cutoff: 5.0              # 截断半径 (Å)
  n_filters: 128           # 滤波器数量
  n_gaussians: 50          # 径向基函数数量

# 训练
training:
  max_epochs: 300
  learning_rate: 0.0001
  lr_patience: 25          # 学习率衰减的耐心值
  lr_decay: 0.5
  checkpoint_interval: 10
  model_path: ./models/schnet_qm9

# 硬件
device: cuda              # 或 cpu
```

### 4.2 训练脚本

完整脚本见 `train_schnet.py`

关键代码:

```python
import schnetpack as spk
import schnetpack.transform as trn
import torch
import torch.nn as nn

# 1. 加载数据
qm9 = spk.datasets.QM9('./qm9_data', download=True)

# 2. 数据分割
train_idx = list(range(0, 100000))
val_idx = list(range(100000, 110000))
test_idx = list(range(110000, 130831))

train_data = torch.utils.data.Subset(qm9, train_idx)
val_data = torch.utils.data.Subset(qm9, val_idx)
test_data = torch.utils.data.Subset(qm9, test_idx)

# 3. 数据加载器
train_loader = spk.AtomsLoader(train_data, batch_size=32, shuffle=True)
val_loader = spk.AtomsLoader(val_data, batch_size=32)

# 4. 构建模型
cutoff = 5.0
n_atom_basis = 128

representation = spk.representation.SchNet(
    n_atom_basis=n_atom_basis,
    n_interactions=6,
    cutoff=cutoff,
    n_filters=128,
    n_gaussians=50
)

# 输出模块(预测能量)
output_module = spk.atomistic.Atomwise(
    n_in=n_atom_basis,
    property='energy_U0',
    n_layers=2
)

# 完整模型
model = spk.model.AtomisticModel(representation, [output_module])

# 5. 损失函数和优化器
loss = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# 6. 训练循环
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

for epoch in range(300):
    model.train()
    train_loss = 0.0

    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}

        # 前向传播
        pred = model(batch)

        # 计算损失
        loss_value = loss(pred['energy_U0'], batch['energy_U0'])

        # 反向传播
        optimizer.zero_grad()
        loss_value.backward()
        optimizer.step()

        train_loss += loss_value.item()

    # 验证
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            pred = model(batch)
            val_loss += loss(pred['energy_U0'], batch['energy_U0']).item()

    print(f"Epoch {epoch}: Train Loss = {train_loss/len(train_loader):.4f}, "
          f"Val Loss = {val_loss/len(val_loader):.4f}")
```

### 4.3 运行训练

```bash
python train_schnet.py
```

预期输出:
```
Epoch 0: Train Loss = 0.0234, Val Loss = 0.0189
Epoch 1: Train Loss = 0.0145, Val Loss = 0.0132
...
Epoch 299: Train Loss = 0.0012, Val Loss = 0.0015
```

### 4.4 监控训练

```python
# 绘制训练曲线
import matplotlib.pyplot as plt

# 假设保存了损失历史
train_losses = [...]  # 从日志中提取
val_losses = [...]

plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.yscale('log')
plt.legend()
plt.grid()
plt.savefig('training_curve.png')
```

---

## 5. 模型评估

### 5.1 加载训练好的模型

```python
import torch
import schnetpack as spk

# 加载模型
model = torch.load('./models/schnet_qm9/best_model.pth')
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
```

### 5.2 预测精度评估

完整脚本见 `evaluate_schnet.py`

```python
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

def evaluate_model(model, test_loader, property_name='energy_U0'):
    """评估模型在测试集上的性能"""
    predictions = []
    targets = []

    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            # 预测
            pred = model(batch)

            predictions.append(pred[property_name].cpu().numpy())
            targets.append(batch[property_name].cpu().numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    # 计算指标
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(np.mean((predictions - targets)**2))
    r2 = r2_score(targets, predictions)

    print(f"测试集性能:")
    print(f"  MAE:  {mae:.4f} eV")
    print(f"  RMSE: {rmse:.4f} eV")
    print(f"  R²:   {r2:.4f}")

    return predictions, targets

# 运行评估
predictions, targets = evaluate_model(model, test_loader)
```

预期输出:
```
测试集性能:
  MAE:  0.0142 eV
  RMSE: 0.0231 eV
  R²:   0.9987
```

### 5.3 误差分析

```python
import matplotlib.pyplot as plt

# 预测 vs 真实值
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(targets, predictions, alpha=0.5, s=1)
plt.plot([targets.min(), targets.max()],
         [targets.min(), targets.max()], 'r--', lw=2)
plt.xlabel('True Energy (eV)')
plt.ylabel('Predicted Energy (eV)')
plt.title('Prediction vs True')

# 误差分布
errors = predictions - targets
plt.subplot(1, 2, 2)
plt.hist(errors, bins=100)
plt.xlabel('Prediction Error (eV)')
plt.ylabel('Count')
plt.title(f'Error Distribution (MAE={np.abs(errors).mean():.4f} eV)')

plt.tight_layout()
plt.savefig('evaluation_results.png')
```

### 5.4 原子受力预测

SchNet本身不直接预测力,但可以通过能量自动微分:

```python
def predict_forces(model, batch):
    """通过能量梯度计算力"""
    # 需要坐标梯度
    positions = batch['_positions'].requires_grad_(True)

    # 预测能量
    energy = model(batch)['energy_U0'].sum()

    # 计算力 F = -∇E
    forces = -torch.autograd.grad(energy, positions, create_graph=False)[0]

    return forces

# 示例
batch = next(iter(test_loader))
batch = {k: v.to(device) for k, v in batch.items()}
forces = predict_forces(model, batch)
print(f"原子受力形状: {forces.shape}")  # [n_atoms, 3]
```

---

## 6. 分子动力学模拟

### 6.1 SchNetPack + ASE

SchNetPack与ASE集成,可以用训练好的模型进行MD模拟。

```python
from ase import Atoms
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase import units
from schnetpack.interfaces import SpkCalculator

# 1. 加载模型作为计算器
calculator = SpkCalculator(
    model_file='./models/schnet_qm9/best_model.pth',
    neighbor_list='ase',
    energy_key='energy_U0',
    force_key='forces',
    device='cuda'
)

# 2. 构建分子(以乙烷为例)
positions = [
    [0.0, 0.0, 0.0],      # C
    [1.5, 0.0, 0.0],      # C
    [-0.5, 1.0, 0.0],     # H
    [-0.5, -0.5, 0.9],    # H
    [-0.5, -0.5, -0.9],   # H
    [2.0, 0.5, 0.9],      # H
    [2.0, 0.5, -0.9],     # H
    [2.0, -1.0, 0.0],     # H
]
symbols = 'C2H6'

atoms = Atoms(symbols, positions=positions)
atoms.set_calculator(calculator)

# 3. 设置初始速度
temperature = 300  # K
MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

# 4. 创建MD模拟器
dyn = Langevin(
    atoms,
    timestep=1.0 * units.fs,
    temperature_K=temperature,
    friction=0.01
)

# 5. 运行模拟
from ase.io.trajectory import Trajectory

traj = Trajectory('ethane_md.traj', 'w', atoms)
dyn.attach(traj.write, interval=10)

print("开始分子动力学模拟...")
dyn.run(steps=1000)  # 1 ps
print("模拟完成!")
```

### 6.2 轨迹分析

完整脚本见 `run_md_simulation.py`

```python
from ase.io import read

# 读取轨迹
traj = read('ethane_md.traj', ':')

# 提取能量
energies = [atoms.get_potential_energy() for atoms in traj]

# 计算键长
def get_bond_length(atoms, i, j):
    return atoms.get_distance(i, j)

bond_lengths = [get_bond_length(atoms, 0, 1) for atoms in traj]  # C-C键

# 绘图
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# 能量
axes[0].plot(energies)
axes[0].set_xlabel('Time step')
axes[0].set_ylabel('Energy (eV)')
axes[0].set_title('Potential Energy')

# 键长
axes[1].plot(bond_lengths)
axes[1].set_xlabel('Time step')
axes[1].set_ylabel('Bond Length (Å)')
axes[1].set_title('C-C Bond Length')

plt.tight_layout()
plt.savefig('md_analysis.png')
```

### 6.3 可视化轨迹

```python
from ase.visualize import view

# 在notebook中可视化
view(traj)

# 或导出为动画
from ase.io import write
write('ethane_md.gif', traj, interval=50)
```

---

## 7. 性质计算

### 7.1 径向分布函数 (RDF)

完整脚本见 `compute_rdf.py`

```python
import numpy as np
from ase.io import read

def compute_rdf(trajectory, atom_types=['C', 'C'], r_max=5.0, n_bins=100):
    """
    计算径向分布函数

    参数:
        trajectory: ASE轨迹对象
        atom_types: 原子对类型 [type1, type2]
        r_max: 最大距离
        n_bins: 距离bin数量
    """
    bins = np.linspace(0, r_max, n_bins)
    dr = bins[1] - bins[0]
    rdf = np.zeros(n_bins - 1)

    for atoms in trajectory:
        # 获取指定类型的原子索引
        indices1 = [i for i, sym in enumerate(atoms.get_chemical_symbols())
                   if sym == atom_types[0]]
        indices2 = [i for i, sym in enumerate(atoms.get_chemical_symbols())
                   if sym == atom_types[1]]

        # 计算距离
        for i in indices1:
            for j in indices2:
                if i != j:
                    d = atoms.get_distance(i, j, mic=True)
                    if d < r_max:
                        bin_idx = int(d / dr)
                        if bin_idx < len(rdf):
                            rdf[bin_idx] += 1

    # 归一化
    n_frames = len(trajectory)
    n_pairs = len(indices1) * len(indices2)
    volume = atoms.get_volume()
    density = n_pairs / volume

    for i in range(len(rdf)):
        r = (i + 0.5) * dr
        shell_volume = 4 * np.pi * r**2 * dr
        rdf[i] /= (n_frames * n_pairs * density * shell_volume)

    r_values = bins[:-1] + dr / 2
    return r_values, rdf

# 使用示例
traj = read('ethane_md.traj', ':')
r, g_r = compute_rdf(traj, atom_types=['C', 'H'])

plt.figure(figsize=(8, 5))
plt.plot(r, g_r)
plt.xlabel('Distance (Å)')
plt.ylabel('g(r)')
plt.title('Radial Distribution Function (C-H)')
plt.grid()
plt.savefig('rdf.png')
```

### 7.2 扩散系数

```python
def compute_msd(trajectory):
    """计算均方位移 (MSD)"""
    positions = np.array([atoms.get_positions() for atoms in trajectory])
    n_frames, n_atoms, _ = positions.shape

    # 计算相对于初始位置的位移
    displacements = positions - positions[0]

    # MSD
    msd = np.mean(np.sum(displacements**2, axis=2), axis=1)

    return msd

def compute_diffusion_coefficient(trajectory, timestep=1.0):
    """
    从MSD计算扩散系数

    D = lim(t→∞) MSD(t) / (6t)
    """
    msd = compute_msd(trajectory)
    time = np.arange(len(msd)) * timestep  # fs

    # 线性拟合后半段
    start_idx = len(msd) // 2
    fit = np.polyfit(time[start_idx:], msd[start_idx:], 1)
    D = fit[0] / 6  # Å²/fs

    # 转换单位到 cm²/s
    D_cm2_s = D * 1e-16 / 1e-15  # Å²/fs -> cm²/s

    return D_cm2_s, msd, time

# 使用
D, msd, time = compute_diffusion_coefficient(traj, timestep=1.0)
print(f"扩散系数: {D:.2e} cm²/s")

# 绘图
plt.figure(figsize=(8, 5))
plt.plot(time, msd)
plt.xlabel('Time (fs)')
plt.ylabel('MSD (Å²)')
plt.title(f'Mean Square Displacement (D = {D:.2e} cm²/s)')
plt.grid()
plt.savefig('msd.png')
```

---

## 8. 进阶话题

### 8.1 迁移学习

使用QM9预训练模型对新数据集微调:

```python
# 加载预训练模型
pretrained_model = torch.load('schnet_qm9.pth')

# 修改输出层(如果性质不同)
pretrained_model.output_modules[0] = spk.atomistic.Atomwise(
    n_in=128,
    property='new_property',
    n_layers=2
)

# 冻结底层参数
for param in pretrained_model.representation.parameters():
    param.requires_grad = False

# 微调
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, pretrained_model.parameters()),
    lr=1e-4
)
```

### 8.2 多性质预测

同时预测多个性质:

```python
# 多个输出模块
output_energy = spk.atomistic.Atomwise(n_in=128, property='energy')
output_dipole = spk.atomistic.DipoleMoment(n_in=128)

model = spk.model.AtomisticModel(
    representation,
    [output_energy, output_dipole]
)

# 多任务损失
def multitask_loss(pred, target):
    loss_energy = F.mse_loss(pred['energy'], target['energy'])
    loss_dipole = F.mse_loss(pred['dipole_moment'], target['dipole_moment'])
    return loss_energy + 0.1 * loss_dipole  # 加权
```

### 8.3 不确定性估计

使用集成模型:

```python
# 训练多个模型
models = [train_schnet() for _ in range(5)]

# 预测
predictions = [model(batch)['energy_U0'] for model in models]
mean_pred = torch.stack(predictions).mean(dim=0)
std_pred = torch.stack(predictions).std(dim=0)

print(f"预测: {mean_pred[0]:.4f} ± {std_pred[0]:.4f} eV")
```

---

## 9. 常见问题

### Q1: 训练很慢怎么办?

**解决方案**:
- 使用GPU: `device='cuda'`
- 增大batch_size
- 减少n_interactions
- 使用混合精度训练

### Q2: 内存不足?

**解决方案**:
- 减小batch_size
- 减小n_atom_basis
- 使用梯度累积
- 清理不需要的中间结果

### Q3: 预测精度不理想?

**解决方案**:
- 增加训练数据
- 增大模型容量(n_atom_basis, n_interactions)
- 调整学习率
- 使用数据增强(旋转、平移)

### Q4: 如何处理大分子?

**解决方案**:
- 增大cutoff范围
- 使用邻居列表加速
- 考虑使用PaiNN等更高效模型

---

## 10. 参考资源

### 官方文档
- SchNetPack: https://schnetpack.readthedocs.io/
- ASE: https://wiki.fysik.dtu.dk/ase/

### 论文
- Schütt et al., "SchNet: A continuous-filter convolutional neural network" (NeurIPS 2017)
- Schütt et al., "SchNet - A deep learning architecture for molecules and materials" (JCP 2018)

### 代码示例
- 官方GitHub: https://github.com/atomistic-machine-learning/schnetpack
- Tutorials: https://schnetpack.readthedocs.io/en/stable/tutorials/

---

## 总结

本教程涵盖了SchNet的完整工作流程:
1. ✓ 数据准备 (QM9)
2. ✓ 模型训练
3. ✓ 性能评估
4. ✓ 分子动力学模拟
5. ✓ 性质计算

**下一步**: 学习PaiNN模型,体会等变网络的优势!
