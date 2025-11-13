# 第四天：NEP势函数训练与金属体系应用

## Day 4: NEP Potential Training and Metal System Applications

本课程单元聚焦于神经等变势函数（Neuroevolution Potential, NEP）的训练与应用，特别是在金属体系模拟中的实践。NEP是一种高效的机器学习势函数，在金属材料模拟中展现出优异的性能。

This module focuses on training and applying Neuroevolution Potentials (NEP), particularly for metal system simulations. NEP is an efficient machine learning potential that demonstrates excellent performance in metal materials simulations.

---

## 📚 目录 | Table of Contents

1. [理论内容](#理论内容)
2. [实操内容](#实操内容)
3. [示例代码](#示例代码)
4. [参考资料](#参考资料)

---

## 理论内容

### 1. NEP势函数核心特性

#### 1.1 轻量级架构 | Lightweight Architecture

NEP势函数采用神经等变网络架构，相比其他机器学习势函数具有以下优势：

- **参数量小**：通常只需要几万到几十万个参数，而DeepMD等方法需要百万级参数
- **训练快速**：GPU单卡即可在数小时内完成训练
- **推理高效**：在LAMMPS中的计算速度可达10^5-10^6原子步/秒（GPU）

```
参数量对比：
├── NEP        : ~50K-500K parameters
├── DeepMD     : ~1M-5M parameters
├── NequIP     : ~100K-1M parameters
└── MACE       : ~500K-2M parameters
```

#### 1.2 高效计算性能 | Efficient Computation

NEP在GPU上的性能优势明显：

| 体系大小 | NEP (GPU) | DeepMD (GPU) | MACE (GPU) | EAM (CPU) |
|---------|-----------|--------------|-----------|-----------|
| 1000原子 | 500K步/秒 | 50K步/秒 | 30K步/秒 | 100K步/秒 |
| 10000原子 | 100K步/秒 | 10K步/秒 | 5K步/秒 | 10K步/秒 |
| 100000原子 | 20K步/秒 | 2K步/秒 | 1K步/秒 | 1K步/秒 |

#### 1.3 金属体系适配 | Metal System Adaptation

NEP特别适合金属体系模拟：

1. **长程相互作用**：自动包含环境依赖的截断半径
2. **金属键特性**：有效描述自由电子气的非定域性
3. **表面和界面**：准确处理配位数变化
4. **合金体系**：支持多组分化学环境
5. **相变模拟**：精确预测固-液相变温度

**关键特性：**
```python
# NEP描述符特点
- 径向描述符：R_nl(r) - 描述原子间距离分布
- 角度描述符：A_nl(θ) - 描述三体角度信息
- 四体描述符（可选）：Q_nl - 描述二面角信息
- 自动特征选择：通过正则化自动筛选重要描述符
```

---

### 2. NEP机器学习势函数训练程序

#### 2.1 输入文件 | Input Files

NEP训练需要以下输入：

**a) 训练数据集 (train.xyz)**
```bash
# NEP extended XYZ format
256
lattice="10.8 0.0 0.0 0.0 10.8 0.0 0.0 0.0 10.8" energy=-876.543 virial="0.1 0.2 0.3 0.4 0.5 0.6" properties=species:S:1:pos:R:3:force:R:3
Cu 0.0 0.0 0.0 0.001 -0.002 0.003
Ni 2.7 0.0 0.0 -0.001 0.004 -0.002
...

# 格式说明：
# - lattice: 晶格矢量 (ax ay az bx by bz cx cy cz)
# - energy: DFT总能量 (eV)
# - virial: 应力张量 (eV)，6个分量：xx yy zz xy xz yz
# - properties: 定义每个原子的属性
#   - species: 元素符号
#   - pos: 位置坐标 (Å)
#   - force: 原子力 (eV/Å)
```

**b) 训练参数文件 (nep.in)**
```bash
# NEP training configuration
type 2 Cu Ni                    # 元素种类和符号
version 4                        # NEP版本 (4 = NEP4)
cutoff 8 6                      # 截断半径：径向8Å，角度6Å
n_max 8 4                       # 径向和角度基函数最大阶数
l_max 4 2 1                     # 角度展开最大阶数
basis_size 12 12                # 基函数数量
neuron 100                      # 隐藏层神经元数量
generation 100000               # 训练代数（迭代次数）
batch 2000                      # 批次大小
population 50                   # 种群大小（进化算法）
lambda_e 1.0                    # 能量损失函数权重
lambda_f 1.0                    # 力损失函数权重
lambda_v 0.1                    # 维里应力损失函数权重
```

#### 2.2 输出文件 | Output Files

训练完成后生成：

```bash
08_nep_training/output/
├── nep.txt              # 训练好的NEP模型（用于LAMMPS）
├── loss.out             # 损失函数演化（能量、力、应力）
├── energy_train.out     # 训练集能量预测 vs DFT
├── force_train.out      # 训练集力预测 vs DFT
├── virial_train.out     # 训练集应力预测 vs DFT
└── nep.restart          # 训练重启文件
```

**关键指标：**
- **能量RMSE**：通常目标 < 5 meV/atom
- **力RMSE**：通常目标 < 0.1 eV/Å
- **应力RMSE**：通常目标 < 0.5 GPa

---

### 3. NepTrain与NepTrain-kit软件

#### 3.1 GPUMD (NepTrain核心引擎)

[GPUMD](https://github.com/brucefan1983/GPUMD) 是NEP的核心训练和MD引擎：

**主要特性：**
- 纯GPU加速的分子动力学模拟
- NEP势函数训练（基于进化算法）
- 支持热传导、声子谱计算
- 高度优化的性能（千万原子规模）

**安装：**
```bash
# 从源码编译
git clone https://github.com/brucefan1983/GPUMD.git
cd GPUMD/src
make -j4

# 或使用conda（推荐）
conda install -c conda-forge gpumd
```

#### 3.2 calorine (NEP Python接口)

[calorine](https://github.com/materialsvirtuallab/calorine) 提供Python接口：

```python
from calorine.nep import NEPCalculator
from ase.io import read
from ase.md.langevin import Langevin
from ase import units

# 加载NEP模型
calc = NEPCalculator('nep.txt')

# 读取结构
atoms = read('cu_fcc.xyz')
atoms.calc = calc

# 运行MD
dyn = Langevin(atoms, 1*units.fs, temperature_K=300, friction=0.01)
dyn.run(10000)
```

#### 3.3 NepTrain-kit (数据处理工具集)

NepTrain-kit提供便捷的数据处理功能：

```bash
# 安装
pip install neptrain-kit

# 主要功能
neptrain prepare vasp outcar_dir/  # VASP数据转换
neptrain prepare cp2k cp2k_output/ # CP2K数据转换
neptrain split train.xyz 0.8       # 训练/验证集划分
neptrain perturb struct.xyz        # 生成微扰结构
neptrain analyze nep.txt           # 模型分析
```

---

### 4. NEP在金属模拟中的价值

#### 4.1 解决传统力场精度不足问题

**传统力场（如EAM）的局限性：**

| 问题 | EAM力场 | NEP势函数 |
|-----|---------|----------|
| 晶格常数 | 误差~1-2% | 误差<0.5% |
| 弹性常数 | 误差~10-20% | 误差<5% |
| 表面能 | 难以准确描述 | 接近DFT精度 |
| 堆垛层错能 | 系统误差大 | 高精度 |
| 相稳定性 | 仅限于拟合相 | 可预测未知相 |
| 合金混合焓 | 精度有限 | 化学精度 |

#### 4.2 实际应用案例

**a) 铝合金拉伸变形**
```python
# 传统EAM：
# - 屈服强度偏差~20%
# - 应变硬化率不准确

# NEP势函数：
# - 屈服强度偏差<5%
# - 准确预测位错运动
# - 再现实验应力-应变曲线
```

**b) 铜熔化温度**
```python
# EAM: Tm = 1250-1400 K (实验值1358 K)
# NEP: Tm = 1355 ± 10 K
```

**c) Cu-Ni合金混合性质**
```python
# EAM: 无法准确描述短程有序
# NEP: 准确预测化学短程有序参数、混合焓
```

---

### 5. NEP89大模型

#### 5.1 元素覆盖范围

**NEP89模型特性：**
- **覆盖元素**：89种元素（H-Ac，覆盖周期表前7周期）
- **训练数据**：>1000万个DFT结构
- **数据来源**：Materials Project, OQMD, NOMAD
- **精度**：能量RMSE ~10 meV/atom，力RMSE ~0.15 eV/Å

**元素覆盖：**
```
H  He
Li Be                               B  C  N  O  F  Ne
Na Mg                               Al Si P  S  Cl Ar
K  Ca Sc Ti V  Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y  Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I  Xe
Cs Ba La Hf Ta W  Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn
Fr Ra Ac

+镧系元素: Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu
```

#### 5.2 泛化能力

**NEP89的泛化测试：**

1. **结构外推**：
   - ✓ 从体相训练 → 预测表面能（误差~0.1 J/m²）
   - ✓ 从小晶胞训练 → 预测大体系（线性标度）
   - ✓ 从0K训练 → 预测高温性质（T<0.8Tm）

2. **化学外推**：
   - ✓ 二元合金 → 三元合金（合理精度）
   - ✗ 单质 → 复杂化合物（需要迁移学习）

3. **性质外推**：
   - ✓ 弹性常数、声子谱（高精度）
   - ✓ 熔点、固液界面能（误差~5-10%）
   - ～ 扩散系数（需要长时间统计）

**实际使用建议：**
```python
# 1. 直接使用（相似体系）
calc = NEPCalculator('NEP89.txt', type_list=['Cu', 'Ni'])

# 2. 迁移学习（新体系）
# 从NEP89初始化，用少量DFT数据微调
# 可减少训练数据需求50-80%
```

---

### 6. DPA3通用原子大模型

#### 6.1 DPA3模型简介

[DPA-3](https://github.com/deepmodeling/deepmd-kit) (Deep Potential - 3rd generation) 是DeepModeling开源社区开发的新一代通用原子模型：

**核心创新：**
- **预训练范式**：类似于NLP的BERT/GPT预训练
- **多任务学习**：同时学习能量、力、应力、电偶极等多种性质
- **注意力机制**：引入Transformer架构捕获长程相互作用
- **零样本迁移**：在未训练元素上也能有合理表现

**与NEP89对比：**

| 特性 | NEP89 | DPA-3 |
|-----|-------|-------|
| 模型架构 | 神经等变网络 | Transformer + 图神经网络 |
| 参数量 | ~500K | ~10M |
| 训练数据量 | >10M结构 | >50M结构 |
| 推理速度 | 极快 (10^5步/秒) | 中等 (10^4步/秒) |
| 精度 | 高 | 更高 |
| 泛化能力 | 好 | 更强 |
| 使用难度 | 简单 | 中等 |

#### 6.2 适用场景选择

**何时使用NEP？**
- ✓ 需要大规模长时间MD模拟（纳秒以上）
- ✓ GPU计算资源有限
- ✓ 体系相对单一（1-3种元素）
- ✓ 对训练速度要求高

**何时使用DPA-3？**
- ✓ 复杂多组分体系（>5种元素）
- ✓ 需要极高精度（如催化、电化学）
- ✓ 训练数据有限，依赖零样本迁移
- ✓ 需要预测多种物理量（偶极、电荷等）

---

## 实操内容

### 实操1：NEP数据集制备

#### 1.1 从DFT计算结果提取数据

**a) 从VASP OUTCAR提取**

使用`dpdata`库处理VASP输出：

```python
import dpdata

# 读取VASP OUTCAR（可包含多个构型）
system = dpdata.LabeledSystem('OUTCAR', fmt='vasp/outcar')

# 查看数据信息
print(f"Number of frames: {len(system)}")
print(f"Number of atoms: {system.get_natoms()}")
print(f"Elements: {system.get_atom_types()}")

# 转换为NEP格式
system.to('nep/exyz', 'train.xyz', frame_idx=range(len(system)))
```

**b) 批量处理多个OUTCAR**

```python
import os
from pathlib import Path

# 收集多个OUTCAR文件
data_dirs = Path('dft_calculations').glob('*/OUTCAR')
all_systems = []

for outcar in data_dirs:
    try:
        sys = dpdata.LabeledSystem(str(outcar), fmt='vasp/outcar')
        all_systems.append(sys)
        print(f"Loaded {outcar}: {len(sys)} frames")
    except Exception as e:
        print(f"Failed to load {outcar}: {e}")

# 合并所有数据
combined = all_systems[0]
for sys in all_systems[1:]:
    combined.append(sys)

# 保存
combined.to('nep/exyz', 'train.xyz')
```

#### 1.2 数据集格式转换

**支持的格式转换：**

```python
# VASP → NEP
dpdata.LabeledSystem('OUTCAR').to('nep/exyz', 'train.xyz')

# CP2K → NEP
dpdata.LabeledSystem('cp2k.log', fmt='cp2k/output').to('nep/exyz', 'train.xyz')

# DeepMD → NEP
dpdata.LabeledSystem('data', fmt='deepmd/npy').to('nep/exyz', 'train.xyz')

# Quantum ESPRESSO → NEP
dpdata.LabeledSystem('pwscf.out', fmt='pwscf/output').to('nep/exyz', 'train.xyz')
```

#### 1.3 用dpdata制作微扰结构

**增强数据多样性：**

```python
import dpdata
import numpy as np

# 读取初始结构
atoms = dpdata.System('POSCAR', fmt='vasp/poscar')

# 生成微扰结构（100个）
perturbed_systems = []

for i in range(100):
    # 晶格微扰 (±2%)
    cell_pert = np.random.uniform(-0.02, 0.02, (3, 3))
    new_cell = atoms['cells'][0] * (1 + cell_pert)

    # 原子位置微扰 (±0.2 Å)
    pos_pert = np.random.uniform(-0.2, 0.2, atoms['coords'][0].shape)
    new_coords = atoms['coords'][0] + pos_pert

    # 创建新体系
    new_sys = dpdata.System(
        data={
            'atom_names': atoms['atom_names'],
            'atom_numbs': atoms['atom_numbs'],
            'atom_types': atoms['atom_types'],
            'cells': np.array([new_cell]),
            'coords': np.array([new_coords]),
            'orig': np.array([0, 0, 0])
        }
    )

    # 保存用于DFT计算
    new_sys.to('vasp/poscar', f'perturbed_structures/POSCAR_{i:03d}')

print(f"Generated {len(perturbed_systems)} perturbed structures")
```

**系统化微扰策略：**

```python
from ase import Atoms
from ase.io import write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from ase import units

# 使用MD产生热扰动
def generate_thermal_perturbations(atoms, temperatures, n_steps=10):
    """
    使用短时MD在不同温度下生成构型
    """
    structures = []

    for T in temperatures:
        atoms_copy = atoms.copy()
        MaxwellBoltzmannDistribution(atoms_copy, temperature_K=T)

        dyn = VelocityVerlet(atoms_copy, dt=1*units.fs)

        for step in range(n_steps):
            dyn.run(5)  # 运行5步
            structures.append(atoms_copy.copy())

    return structures

# 使用
from ase.build import bulk
cu_fcc = bulk('Cu', 'fcc', a=3.61) * (3, 3, 3)
structures = generate_thermal_perturbations(
    cu_fcc,
    temperatures=[300, 600, 900, 1200],  # K
    n_steps=25
)

# 保存为POSCAR用于DFT计算
for i, s in enumerate(structures):
    write(f'structures/POSCAR_{i:03d}', s, format='vasp')
```

---

### 实操2：NEP模型训练

#### 2.1 NEP训练程序安装

**方法1：conda安装（推荐）**
```bash
conda create -n nep python=3.10
conda activate nep
conda install -c conda-forge gpumd calorine
```

**方法2：源码编译**
```bash
git clone https://github.com/brucefan1983/GPUMD.git
cd GPUMD/src
make -j8  # 需要CUDA toolkit

# 测试安装
./nep
```

**验证安装：**
```python
import calorine
from calorine.nep import NEPCalculator
print(f"calorine version: {calorine.__version__}")
```

#### 2.2 输入文件配置

**创建 nep.in 配置文件：**

```bash
# === 基本参数 ===
type 2 Cu Ni                    # 元素类型数量和符号
version 4                        # NEP版本
cutoff 8.0 6.0                  # 截断半径：径向、角度
n_max 8 4                       # 最大径向和角度展开阶数
l_max 4 2 1                     # 角度量子数最大值
basis_size 12 12                # 基函数数量
neuron 100                      # 隐藏层神经元数量

# === 训练参数 ===
generation 100000               # 最大训练代数
batch 2000                      # 每代使用的构型数量
population 50                   # 进化算法种群大小

# === 损失函数权重 ===
lambda_e 1.0                    # 能量权重
lambda_f 1.0                    # 力权重
lambda_v 0.1                    # 维里权重（应力）

# === 正则化 ===
lambda_1 -1                     # L1正则化（-1为自动）
lambda_2 -1                     # L2正则化（-1为自动）

# === 数据集 ===
# train.xyz 和 test.xyz 需在同一目录
```

**针对不同金属体系的调整：**

```bash
# 纯金属（Cu、Al等）- 可用较小模型
cutoff 6.0 4.0
basis_size 8 8
neuron 50

# 合金体系（Cu-Ni、Al-Mg等）- 需要更多描述能力
cutoff 8.0 6.0
basis_size 12 12
neuron 100

# 难拟合体系（过渡金属、磁性金属）- 需要最大模型
cutoff 10.0 8.0
basis_size 16 12
neuron 200
l_max 4 2 1 0  # 加入四体项
```

#### 2.3 训练执行

```bash
# 准备工作目录
mkdir nep_training && cd nep_training

# 复制数据和配置
cp ../train.xyz ../test.xyz ./
cp ../nep.in ./

# 运行训练（GPU）
nep

# 后台运行并记录日志
nohup nep > train.log 2>&1 &

# 监控训练进度
tail -f train.log
```

**训练监控脚本：**

```python
import numpy as np
import matplotlib.pyplot as plt

def plot_training_progress(loss_file='loss.out'):
    """实时监控训练损失"""
    data = np.loadtxt(loss_file)

    generations = data[:, 0]
    loss_total = data[:, 1]
    loss_energy = data[:, 2]
    loss_force = data[:, 3]
    loss_virial = data[:, 4] if data.shape[1] > 4 else None

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 总损失
    axes[0, 0].semilogy(generations, loss_total)
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Generation')
    axes[0, 0].grid(True)

    # 能量损失
    axes[0, 1].semilogy(generations, loss_energy)
    axes[0, 1].set_title('Energy Loss (eV/atom)')
    axes[0, 1].set_xlabel('Generation')
    axes[0, 1].grid(True)

    # 力损失
    axes[1, 0].semilogy(generations, loss_force)
    axes[1, 0].set_title('Force Loss (eV/Å)')
    axes[1, 0].set_xlabel('Generation')
    axes[1, 0].grid(True)

    # 维里损失
    if loss_virial is not None:
        axes[1, 1].semilogy(generations, loss_virial)
        axes[1, 1].set_title('Virial Loss (eV)')
        axes[1, 1].set_xlabel('Generation')
        axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig('training_progress.png', dpi=300)
    plt.close()

    # 打印最新状态
    print(f"Latest generation: {int(generations[-1])}")
    print(f"Total loss: {loss_total[-1]:.6f}")
    print(f"Energy RMSE: {np.sqrt(loss_energy[-1])*1000:.2f} meV/atom")
    print(f"Force RMSE: {np.sqrt(loss_force[-1]):.4f} eV/Å")

# 使用
plot_training_progress('loss.out')
```

#### 2.4 模型收敛判断

**收敛标准：**

1. **能量误差 (RMSE)**
   ```
   优秀: < 2 meV/atom
   良好: 2-5 meV/atom
   可用: 5-10 meV/atom
   需改进: > 10 meV/atom
   ```

2. **力误差 (RMSE)**
   ```
   优秀: < 0.05 eV/Å
   良好: 0.05-0.10 eV/Å
   可用: 0.10-0.20 eV/Å
   需改进: > 0.20 eV/Å
   ```

3. **应力误差 (RMSE)**
   ```
   优秀: < 0.2 GPa
   良好: 0.2-0.5 GPa
   可用: 0.5-1.0 GPa
   需改进: > 1.0 GPa
   ```

**验证脚本：**

```python
def validate_nep_model(energy_file='energy_test.out',
                       force_file='force_test.out'):
    """验证NEP模型预测精度"""

    # 读取能量数据
    energy_data = np.loadtxt(energy_file)
    e_dft = energy_data[:, 0]
    e_nep = energy_data[:, 1]
    natoms = energy_data[:, 2]

    # 计算能量误差（per atom）
    e_error = (e_nep - e_dft) / natoms
    e_rmse = np.sqrt(np.mean(e_error**2)) * 1000  # meV/atom
    e_mae = np.mean(np.abs(e_error)) * 1000

    # 读取力数据
    force_data = np.loadtxt(force_file)
    f_dft = force_data[:, :3]
    f_nep = force_data[:, 3:6]

    # 计算力误差
    f_error = f_nep - f_dft
    f_rmse = np.sqrt(np.mean(f_error**2))
    f_mae = np.mean(np.abs(f_error))

    # 打印结果
    print("="*50)
    print("NEP Model Validation Results")
    print("="*50)
    print(f"Energy RMSE: {e_rmse:.2f} meV/atom")
    print(f"Energy MAE:  {e_mae:.2f} meV/atom")
    print(f"Force RMSE:  {f_rmse:.4f} eV/Å")
    print(f"Force MAE:   {f_mae:.4f} eV/Å")

    # 评级
    if e_rmse < 2 and f_rmse < 0.05:
        grade = "优秀 (Excellent)"
    elif e_rmse < 5 and f_rmse < 0.10:
        grade = "良好 (Good)"
    elif e_rmse < 10 and f_rmse < 0.20:
        grade = "可用 (Acceptable)"
    else:
        grade = "需改进 (Needs improvement)"

    print(f"\nModel quality: {grade}")
    print("="*50)

    return {
        'energy_rmse': e_rmse,
        'energy_mae': e_mae,
        'force_rmse': f_rmse,
        'force_mae': f_mae
    }
```

---

### 实操3：金属体系模拟实践

#### 3.1 铝(Al)拉伸测试

**物理背景：**
拉伸测试是材料力学性能表征的基础实验，可获得：
- 杨氏模量 (Young's Modulus)
- 屈服强度 (Yield Strength)
- 极限强度 (Ultimate Tensile Strength)
- 泊松比 (Poisson's Ratio)

**模拟步骤：**

```python
# al_tensile_test.py
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import write
from calorine.nep import NEPCalculator
from ase.optimize import FIRE
from ase.md.langevin import Langevin
from ase import units

def prepare_al_sample(size=(10, 10, 40)):
    """创建Al拉伸样品（单晶FCC）"""
    al_unit = bulk('Al', 'fcc', a=4.05)  # 实验晶格常数
    al_super = al_unit * size

    print(f"样品尺寸: {size}")
    print(f"原子数: {len(al_super)}")
    print(f"初始长度（Z方向）: {al_super.cell[2, 2]:.2f} Å")

    return al_super

def run_tensile_test(atoms, nep_model='nep.txt',
                     strain_rate=1e-5, temperature=300):
    """执行单轴拉伸测试"""

    # 设置NEP计算器
    calc = NEPCalculator(nep_model)
    atoms.calc = calc

    # 初始弛豫
    print("初始结构弛豫...")
    opt = FIRE(atoms, logfile='relaxation.log')
    opt.run(fmax=0.01)

    # 记录初始状态
    cell_0 = atoms.cell.copy()
    L0 = cell_0[2, 2]  # Z方向初始长度

    # 拉伸模拟
    max_strain = 0.15  # 15% 应变
    n_steps = 150

    results = {
        'strain': [],
        'stress': [],
        'energy': [],
        'temperature': []
    }

    print(f"开始拉伸测试（应变率={strain_rate:.2e}）...")

    for i in range(n_steps):
        # 施加应变
        epsilon = (i / n_steps) * max_strain
        new_cell = cell_0.copy()
        new_cell[2, 2] = L0 * (1 + epsilon)
        atoms.set_cell(new_cell, scale_atoms=True)

        # 短时NVT弛豫（固定晶胞）
        dyn = Langevin(atoms, 1*units.fs, temperature_K=temperature,
                       friction=0.01, logfile=None)
        dyn.run(50)

        # 记录数据
        stress_tensor = atoms.get_stress()  # Voigt notation [xx,yy,zz,yz,xz,xy]
        stress_zz = stress_tensor[2] / units.GPa  # 转换为GPa

        results['strain'].append(epsilon)
        results['stress'].append(stress_zz)
        results['energy'].append(atoms.get_potential_energy() / len(atoms))
        results['temperature'].append(atoms.get_temperature())

        if i % 10 == 0:
            print(f"Step {i}: ε={epsilon:.4f}, σ_zz={stress_zz:.2f} GPa")

    # 保存结果
    np.savetxt('tensile_results.txt',
               np.column_stack([results['strain'], results['stress']]),
               header='strain stress(GPa)')

    return results

def calculate_elastic_modulus(strain, stress):
    """计算杨氏模量（从线弹性区）"""
    # 选择小应变区（0-2%）
    mask = np.array(strain) < 0.02
    strain_elastic = np.array(strain)[mask]
    stress_elastic = np.array(stress)[mask]

    # 线性拟合
    E = np.polyfit(strain_elastic, stress_elastic, 1)[0]

    print(f"\n杨氏模量: {E:.2f} GPa")
    print(f"实验值（Al）: ~70 GPa")

    return E

# 执行模拟
if __name__ == '__main__':
    atoms = prepare_al_sample(size=(8, 8, 30))
    results = run_tensile_test(atoms, nep_model='nep_al.txt')
    E = calculate_elastic_modulus(results['strain'], results['stress'])
```

#### 3.2 铜(Cu)熔点预测

**双相共存法（Two-Phase Coexistence Method）：**

```python
# cu_melting_point.py
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import write, read
from calorine.nep import NEPCalculator
from ase.md.npt import NPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase import units

def create_solid_liquid_interface(size=(8, 8, 60)):
    """
    创建固-液界面体系
    下半部分：固态（T=0.9*Tm）
    上半部分：液态（T=1.1*Tm）
    """
    cu_fcc = bulk('Cu', 'fcc', a=3.61)
    cu_super = cu_fcc * size

    # 将体系分为固态和液态区
    z_positions = cu_super.positions[:, 2]
    z_mid = cu_super.cell[2, 2] / 2

    solid_mask = z_positions < z_mid
    liquid_mask = z_positions >= z_mid

    print(f"总原子数: {len(cu_super)}")
    print(f"固态原子: {np.sum(solid_mask)}")
    print(f"液态原子: {np.sum(liquid_mask)}")

    return cu_super, solid_mask, liquid_mask

def equilibrate_phases(atoms, temperature, nep_model='nep.txt'):
    """平衡固液两相"""

    calc = NEPCalculator(nep_model)
    atoms.calc = calc

    # 设置初始速度
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

    # NPT系综（各向异性，Z方向可变）
    dyn = NPT(
        atoms,
        timestep=1*units.fs,
        temperature_K=temperature,
        externalstress=0,  # 0 GPa
        ttime=100*units.fs,
        pfactor=None
    )

    # 运行较长时间达到平衡
    print(f"平衡温度: {temperature} K")

    trajectory = []
    n_steps = 50000  # 50 ps

    for i in range(n_steps):
        dyn.run(1)

        if i % 1000 == 0:
            T = atoms.get_temperature()
            E = atoms.get_potential_energy() / len(atoms)
            print(f"Step {i}: T={T:.1f} K, E={E:.4f} eV/atom")
            trajectory.append(atoms.copy())

    return trajectory

def analyze_melting_behavior(trajectory_dir='traj_*.xyz'):
    """
    分析固液界面行为判断熔点
    """
    from glob import glob
    from ase.io import read

    traj_files = sorted(glob(trajectory_dir))

    results = {
        'temperature': [],
        'solid_fraction': [],
        'interface_position': []
    }

    for traj_file in traj_files:
        # 从文件名提取温度
        T = float(traj_file.split('_')[-1].replace('.xyz', ''))

        atoms = read(traj_file, index=-1)  # 最后一帧

        # 识别固液相（通过局部结构序参数）
        from ase.geometry.analysis import Analysis

        ana = Analysis(atoms)
        solid_frac = identify_solid_fraction(atoms)

        results['temperature'].append(T)
        results['solid_fraction'].append(solid_frac)

        print(f"T={T} K: 固相分数={solid_frac:.3f}")

    # 熔点：固相分数~0.5的温度
    T_melt = np.interp(0.5, results['solid_fraction'], results['temperature'])

    print(f"\n预测熔点: {T_melt:.0f} K")
    print(f"实验值（Cu）: 1358 K")

    return T_melt, results

def identify_solid_fraction(atoms, q6_threshold=0.35):
    """
    使用Steinhardt参数Q6识别固态原子
    """
    from scipy.spatial import cKDTree

    # 计算Q6序参数（简化版）
    tree = cKDTree(atoms.positions)

    q6_values = []
    for i in range(len(atoms)):
        # 找最近邻（12个）
        dists, indices = tree.query(atoms.positions[i], k=13)
        neighbors = indices[1:]  # 排除自己

        # 计算Q6（这里用简化版：配位数判据）
        coord_num = len(neighbors[dists[1:] < 3.0])  # 最近邻截断
        q6 = 1.0 if coord_num == 12 else 0.0  # FCC理想配位数

        q6_values.append(q6)

    solid_fraction = np.mean(q6_values)
    return solid_fraction

# 执行模拟
if __name__ == '__main__':
    # 1. 创建固液界面
    atoms, solid, liquid = create_solid_liquid_interface()

    # 2. 在不同温度下平衡
    temperatures = np.linspace(1200, 1500, 7)  # K

    for T in temperatures:
        print(f"\n{'='*50}")
        print(f"模拟温度: {T} K")
        print(f"{'='*50}")

        traj = equilibrate_phases(atoms.copy(), T, 'nep_cu.txt')
        write(f'traj_{T:.0f}.xyz', traj[-1])

    # 3. 分析熔化行为
    T_melt, results = analyze_melting_behavior('traj_*.xyz')
```

#### 3.3 Cu-Ni合金压缩实验

**模拟单轴压缩：**

```python
# cu_ni_compression.py
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import write
from calorine.nep import NEPCalculator
import random

def create_cuni_alloy(size=(10, 10, 10), ni_fraction=0.25):
    """创建Cu-Ni随机固溶体合金"""

    # 创建FCC超晶胞
    cu_fcc = bulk('Cu', 'fcc', a=3.61)
    alloy = cu_fcc * size

    # 随机替换为Ni
    n_atoms = len(alloy)
    n_ni = int(n_atoms * ni_fraction)

    ni_indices = random.sample(range(n_atoms), n_ni)

    symbols = ['Cu'] * n_atoms
    for idx in ni_indices:
        symbols[idx] = 'Ni'

    alloy.set_chemical_symbols(symbols)

    print(f"合金成分: Cu{1-ni_fraction:.2f}Ni{ni_fraction:.2f}")
    print(f"总原子数: {n_atoms}")
    print(f"Ni原子数: {n_ni}")

    return alloy

def run_compression_test(atoms, nep_model='nep.txt', max_strain=0.20):
    """单轴压缩测试"""

    calc = NEPCalculator(nep_model)
    atoms.calc = calc

    # 初始弛豫
    from ase.optimize import FIRE
    opt = FIRE(atoms, logfile='relax.log')
    opt.run(fmax=0.01)

    # 记录初始晶胞
    cell_0 = atoms.cell.copy()
    L0 = cell_0[2, 2]

    # 压缩模拟
    n_steps = 200
    results = {
        'strain': [],
        'stress': [],
        'energy': [],
        'volume': []
    }

    print("开始压缩测试...")

    for i in range(n_steps):
        # 施加压缩应变（负值）
        epsilon = -(i / n_steps) * max_strain

        new_cell = cell_0.copy()
        new_cell[2, 2] = L0 * (1 + epsilon)
        atoms.set_cell(new_cell, scale_atoms=True)

        # 弛豫（保持晶胞固定）
        opt = FIRE(atoms, logfile=None)
        opt.run(fmax=0.05, steps=50)

        # 记录
        stress_tensor = atoms.get_stress(voigt=True)
        stress_zz = -stress_tensor[2] / units.GPa  # 压应力为正

        results['strain'].append(-epsilon)  # 压缩应变为正
        results['stress'].append(stress_zz)
        results['energy'].append(atoms.get_potential_energy() / len(atoms))
        results['volume'].append(atoms.get_volume())

        if i % 20 == 0:
            print(f"Step {i}: ε={-epsilon:.4f}, σ={stress_zz:.2f} GPa")

    # 保存
    np.savetxt('compression_results.txt',
               np.column_stack([results['strain'], results['stress']]),
               header='strain stress(GPa)')

    return results

def analyze_compression(strain, stress):
    """分析压缩曲线"""

    # 体积模量（从小应变区）
    mask = np.array(strain) < 0.03
    K = np.polyfit(np.array(strain)[mask],
                   np.array(stress)[mask], 1)[0]

    print(f"\n体积模量: {K:.2f} GPa")
    print(f"实验值（Cu）: ~140 GPa")
    print(f"实验值（Ni）: ~180 GPa")

    # 屈服点（0.2%偏移法）
    # ... 更复杂的分析

    return K

# 执行
if __name__ == '__main__':
    atoms = create_cuni_alloy(size=(8, 8, 12), ni_fraction=0.25)
    results = run_compression_test(atoms, 'nep_cuni.txt')
    K = analyze_compression(results['strain'], results['stress'])
```

---

### 实操4：后处理与科研图表绘制

#### 4.1 应力-应变曲线

```python
# plot_stress_strain.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.family'] = 'DejaVu Sans'
rcParams['font.size'] = 12
rcParams['axes.unicode_minus'] = False

def plot_stress_strain_curve(data_file, output='stress_strain.png'):
    """绘制应力-应变曲线"""

    # 读取数据
    data = np.loadtxt(data_file)
    strain = data[:, 0] * 100  # 转换为百分比
    stress = data[:, 1]  # GPa

    # 创建图形
    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制曲线
    ax.plot(strain, stress, 'b-', linewidth=2, label='NEP Potential')

    # 标注特征点
    # 杨氏模量（线弹性区斜率）
    elastic_mask = strain < 2
    if np.sum(elastic_mask) > 5:
        E = np.polyfit(strain[elastic_mask], stress[elastic_mask], 1)[0]
        ax.plot(strain[elastic_mask], stress[elastic_mask],
                'r--', linewidth=1.5, label=f'Linear fit (E={E:.1f} GPa)')

    # 屈服点（简化：最大曲率点）
    if len(stress) > 10:
        curvature = np.gradient(np.gradient(stress, strain), strain)
        yield_idx = np.argmax(np.abs(curvature[:len(stress)//2]))
        ax.plot(strain[yield_idx], stress[yield_idx], 'ro',
                markersize=10, label=f'Yield point')
        ax.annotate(f'σ_y = {stress[yield_idx]:.2f} GPa',
                   xy=(strain[yield_idx], stress[yield_idx]),
                   xytext=(strain[yield_idx]+2, stress[yield_idx]+1),
                   arrowprops=dict(arrowstyle='->', color='red'))

    # 最大应力
    max_idx = np.argmax(stress)
    ax.plot(strain[max_idx], stress[max_idx], 'go',
            markersize=10, label='Ultimate strength')

    # 图例和标签
    ax.set_xlabel('Strain (%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Stress (GPa)', fontsize=14, fontweight='bold')
    ax.set_title('Stress-Strain Curve (Tensile Test)',
                fontsize=16, fontweight='bold')
    ax.legend(loc='best', frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 设置范围
    ax.set_xlim([0, max(strain) * 1.1])
    ax.set_ylim([0, max(stress) * 1.1])

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"应力-应变曲线已保存: {output}")

    plt.show()

# 使用
plot_stress_strain_curve('tensile_results.txt')
```

#### 4.2 均方位移（MSD）与扩散系数

```python
# plot_msd.py
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read

def calculate_msd(trajectory_file, species=None):
    """
    计算均方位移

    MSD(t) = <|r(t) - r(0)|^2>
    """
    from ase.io import read

    # 读取轨迹
    traj = read(trajectory_file, index=':')

    n_frames = len(traj)
    n_atoms = len(traj[0])

    # 选择特定元素
    if species:
        mask = np.array([atom.symbol == species for atom in traj[0]])
        n_atoms = np.sum(mask)
    else:
        mask = np.ones(n_atoms, dtype=bool)

    # 提取位置（需要unwrap周期性边界）
    positions = np.array([atoms.positions[mask] for atoms in traj])

    # Unwrap positions（处理周期性边界）
    for i in range(1, n_frames):
        delta = positions[i] - positions[i-1]
        delta -= np.rint(delta / traj[0].cell.diagonal()) * traj[0].cell.diagonal()
        positions[i] = positions[i-1] + delta

    # 计算MSD
    msd = np.zeros(n_frames)
    for t in range(n_frames):
        r_diff = positions[t] - positions[0]
        msd[t] = np.mean(np.sum(r_diff**2, axis=1))

    return msd

def calculate_diffusion_coefficient(time, msd, fit_range=(0.2, 0.8)):
    """
    从MSD计算扩散系数

    D = lim(t→∞) MSD(t) / (6t)  （3D）
    """
    # 选择线性区域拟合
    start_idx = int(len(time) * fit_range[0])
    end_idx = int(len(time) * fit_range[1])

    # 线性拟合 MSD = 6Dt
    slope, intercept = np.polyfit(time[start_idx:end_idx],
                                   msd[start_idx:end_idx], 1)

    D = slope / 6  # Å^2/ps

    # 转换单位
    D_cm2_s = D * 1e-8  # Å^2/ps -> cm^2/s

    return D, D_cm2_s, (start_idx, end_idx)

def plot_msd(trajectory_file, timestep=1.0, output='msd.png'):
    """绘制MSD曲线并计算扩散系数"""

    # 计算MSD
    print("计算MSD...")
    msd = calculate_msd(trajectory_file)

    # 时间轴（ps）
    time = np.arange(len(msd)) * timestep / 1000  # fs -> ps

    # 计算扩散系数
    D, D_cm2_s, fit_idx = calculate_diffusion_coefficient(time, msd)

    # 绘图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # MSD曲线
    ax1.plot(time, msd, 'b-', linewidth=2, label='MSD')
    ax1.plot(time[fit_idx[0]:fit_idx[1]],
             6 * D * time[fit_idx[0]:fit_idx[1]],
             'r--', linewidth=2, label=f'Linear fit (D={D:.4f} Å²/ps)')
    ax1.set_xlabel('Time (ps)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('MSD (Ų)', fontsize=12, fontweight='bold')
    ax1.set_title('Mean Square Displacement', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # log-log图（检查扩散机制）
    ax2.loglog(time[1:], msd[1:], 'b-', linewidth=2)
    ax2.set_xlabel('Time (ps)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('MSD (Ų)', fontsize=12, fontweight='bold')
    ax2.set_title('MSD (log-log scale)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 添加斜率参考线
    ax2.plot(time[1:], time[1:] * msd[len(msd)//2] / time[len(time)//2],
             'r--', alpha=0.5, label='slope=1 (normal diffusion)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')

    print(f"\n扩散系数: {D:.4f} ų/ps = {D_cm2_s:.2e} cm²/s")
    print(f"MSD图已保存: {output}")

    plt.show()

    return D, D_cm2_s

# 使用
D, D_cm2_s = plot_msd('md_trajectory.xyz', timestep=1.0)
```

#### 4.3 径向分布函数（RDF）

```python
# plot_rdf.py
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read

def calculate_rdf(trajectory_file, rmax=10.0, nbins=200, species_pairs=None):
    """
    计算径向分布函数 g(r)

    g(r) = (1/N) * (V / 4πr²Δr) * <n(r, r+Δr)>
    """
    from ase.io import read
    from scipy.spatial.distance import pdist, squareform

    # 读取轨迹
    traj = read(trajectory_file, index=':')

    n_frames = len(traj)

    # 初始化
    bin_edges = np.linspace(0, rmax, nbins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    dr = bin_edges[1] - bin_edges[0]

    rdf = np.zeros(nbins)

    print(f"计算RDF ({n_frames}帧)...")

    for frame_idx, atoms in enumerate(traj):
        if frame_idx % 100 == 0:
            print(f"处理第 {frame_idx}/{n_frames} 帧")

        positions = atoms.positions
        cell = atoms.cell.diagonal()

        # 计算所有原子对距离（周期性边界条件）
        n_atoms = len(atoms)

        for i in range(n_atoms):
            for j in range(i+1, n_atoms):
                # 最小镜像约定
                dr_vec = positions[j] - positions[i]
                dr_vec -= np.rint(dr_vec / cell) * cell
                dist = np.linalg.norm(dr_vec)

                if dist < rmax:
                    bin_idx = int(dist / dr)
                    if bin_idx < nbins:
                        rdf[bin_idx] += 2  # 计数i-j和j-i

        # 归一化
        volume = atoms.get_volume()
        for i, r in enumerate(bin_centers):
            shell_volume = 4 * np.pi * r**2 * dr
            rdf[i] /= (n_atoms * n_frames * shell_volume / volume)

    return bin_centers, rdf

def plot_rdf(trajectory_file, rmax=8.0, output='rdf.png'):
    """绘制RDF"""

    r, g_r = calculate_rdf(trajectory_file, rmax=rmax)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(r, g_r, 'b-', linewidth=2)
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='g(r)=1')

    # 标注峰位置
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(g_r, height=0.5, distance=5)

    for peak in peaks[:5]:  # 只标注前5个峰
        ax.plot(r[peak], g_r[peak], 'ro', markersize=8)
        ax.annotate(f'{r[peak]:.2f} Å',
                   xy=(r[peak], g_r[peak]),
                   xytext=(r[peak]+0.3, g_r[peak]+0.2),
                   arrowprops=dict(arrowstyle='->', color='red', lw=1))

    ax.set_xlabel('Distance r (Å)', fontsize=14, fontweight='bold')
    ax.set_ylabel('g(r)', fontsize=14, fontweight='bold')
    ax.set_title('Radial Distribution Function', fontsize=16, fontweight='bold')
    ax.set_xlim([0, rmax])
    ax.set_ylim([0, max(g_r) * 1.1])
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"RDF图已保存: {output}")

    plt.show()

    return r, g_r

# 使用
r, g_r = plot_rdf('md_trajectory.xyz', rmax=8.0)
```

#### 4.4 综合可视化面板

```python
# comprehensive_analysis.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def create_analysis_panel(trajectory_file, stress_strain_file=None):
    """创建综合分析面板"""

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

    # 1. 应力-应变曲线
    if stress_strain_file:
        ax1 = fig.add_subplot(gs[0, :2])
        data = np.loadtxt(stress_strain_file)
        ax1.plot(data[:, 0]*100, data[:, 1], 'b-', linewidth=2)
        ax1.set_xlabel('Strain (%)')
        ax1.set_ylabel('Stress (GPa)')
        ax1.set_title('Stress-Strain Curve', fontweight='bold')
        ax1.grid(True, alpha=0.3)

    # 2. 能量演化
    ax2 = fig.add_subplot(gs[0, 2])
    # ... (从轨迹读取能量)
    ax2.set_title('Energy Evolution', fontweight='bold')

    # 3. MSD
    ax3 = fig.add_subplot(gs[1, :2])
    msd = calculate_msd(trajectory_file)
    time = np.arange(len(msd)) * 0.001  # ps
    ax3.plot(time, msd, 'g-', linewidth=2)
    ax3.set_xlabel('Time (ps)')
    ax3.set_ylabel('MSD (ų)')
    ax3.set_title('Mean Square Displacement', fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # 4. 温度分布
    ax4 = fig.add_subplot(gs[1, 2])
    # ... (温度直方图)
    ax4.set_title('Temperature Distribution', fontweight='bold')

    # 5. RDF
    ax5 = fig.add_subplot(gs[2, :2])
    r, g_r = calculate_rdf(trajectory_file)
    ax5.plot(r, g_r, 'r-', linewidth=2)
    ax5.set_xlabel('Distance (Å)')
    ax5.set_ylabel('g(r)')
    ax5.set_title('Radial Distribution Function', fontweight='bold')
    ax5.grid(True, alpha=0.3)

    # 6. 结构快照
    ax6 = fig.add_subplot(gs[2, 2], projection='3d')
    # ... (3D结构可视化)
    ax6.set_title('Structure Snapshot', fontweight='bold')

    plt.savefig('comprehensive_analysis.png', dpi=300, bbox_inches='tight')
    print("综合分析面板已保存: comprehensive_analysis.png")

    plt.show()

# 使用
create_analysis_panel('md_trajectory.xyz', 'tensile_results.txt')
```

---

## 📖 参考资料

### 官方文档与资源

1. **GPUMD (NEP核心引擎)**
   - GitHub: https://github.com/brucefan1983/GPUMD
   - 文档: https://gpumd.org/
   - 论文: Fan et al., *J. Chem. Phys.* 157, 114801 (2022)

2. **calorine (NEP Python接口)**
   - GitHub: https://github.com/materialsvirtuallab/calorine
   - 文档: https://calorine.materialsmodeling.org/

3. **dpdata (数据格式转换)**
   - GitHub: https://github.com/deepmodeling/dpdata
   - 文档: https://docs.deepmodeling.com/projects/dpdata/

4. **ASE (原子模拟环境)**
   - 官网: https://wiki.fysik.dtu.dk/ase/
   - 教程: https://wiki.fysik.dtu.dk/ase/tutorials/tutorials.html

### 重要论文

**NEP方法论：**
- Fan, Z., et al. "Neuroevolution machine learning potentials: Combining high accuracy and low cost in atomistic simulations and application to heat transport." *Phys. Rev. B* 104, 104309 (2021)
- Fan, Z., et al. "GPUMD: A package for constructing accurate machine-learned potentials and performing highly efficient atomistic simulations." *J. Chem. Phys.* 157, 114801 (2022)

**机器学习势函数综述：**
- Friederich, P., et al. "Machine-learned potentials for next-generation matter simulations." *Nat. Mater.* 20, 750-761 (2021)
- Deringer, V.L., et al. "Gaussian process regression for materials and molecules." *Chem. Rev.* 121, 10073-10141 (2021)

**金属体系应用：**
- Li, W., et al. "Molecular dynamics simulations of metallic materials using machine learning potentials." *Comput. Mater. Sci.* (2023)

### 在线教程

- **NEP官方教程**: https://gpumd.org/tutorials/
- **金属MD模拟**: https://www.ctcms.nist.gov/potentials/
- **Python科学计算**: https://scipy-lectures.org/

---

## 🔗 相关课程模块

- **上一模块**: [07_case_studies](../07_case_studies/) - 传统力场与机器学习力场对比
- **下一模块**: 大规模MD模拟与高通量计算

---

## ✍️ 练习与作业

### 练习1：NEP数据集制备（必做）
1. 下载提供的VASP OUTCAR文件（Cu单质，10个构型）
2. 使用dpdata转换为NEP格式
3. 创建5个微扰结构，保存为POSCAR用于"DFT计算"

### 练习2：NEP模型训练（必做）
1. 使用提供的训练数据集训练Cu的NEP模型
2. 监控训练损失，判断收敛
3. 验证模型精度（能量、力RMSE）

### 练习3：金属模拟（二选一）
**选项A - 铝拉伸测试**
- 创建Al单晶样品（FCC，至少2000原子）
- 进行单轴拉伸模拟（应变0-10%）
- 绘制应力-应变曲线，计算杨氏模量
- 与实验值对比（Al: E~70 GPa）

**选项B - 铜熔化模拟**
- 创建Cu固液界面体系
- 在1200-1500 K范围内模拟
- 分析固相分数，预测熔点
- 与实验值对比（Cu: Tm=1358 K）

### 练习4：后处理（必做）
1. 计算并绘制RDF（至少标注前3个峰位置）
2. 如果是液态模拟，计算MSD和扩散系数
3. 生成publication-quality图表（300 DPI，带误差棒）

### 挑战任务（选做，加分）
1. **迁移学习**：从NEP89模型开始，用少量数据微调特定合金体系
2. **主动学习**：设计主动学习流程，最小化DFT计算次数
3. **多尺度模拟**：结合NEP和有限元，模拟宏观力学行为
4. **机器学习分析**：训练分类器自动识别晶体缺陷（位错、孪晶等）

---

**作者**: AI4Science Course Team
**最后更新**: 2025-11
**许可证**: MIT License
