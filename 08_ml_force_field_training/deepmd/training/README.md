# DeePMD 训练教程

## 1. 数据准备

### 1.1 数据格式要求

DeePMD使用NumPy格式存储训练数据。标准目录结构：

```
data/
├── training_data/
│   ├── set.000/
│   │   ├── box.npy          # 模拟盒子 (nframes, 9)
│   │   ├── coord.npy        # 原子坐标 (nframes, natoms*3)
│   │   ├── energy.npy       # 系统能量 (nframes, 1)
│   │   ├── force.npy        # 原子受力 (nframes, natoms*3)
│   │   ├── virial.npy       # 维里张量 (nframes, 9) [可选]
│   │   └── type.raw         # 原子类型 (natoms)
│   └── set.001/
│       └── ...
└── validation_data/
    └── set.000/
        └── ...
```

### 1.2 数据格式说明

#### type.raw
```bash
# 原子类型文件（整数，每行一个或空格分隔）
# 0代表第一种元素，1代表第二种元素，依此类推
# 例如：Cu-Ni系统，Cu=0, Ni=1
0 0 0 0 1 1 1 1  # 4个Cu原子，4个Ni原子
```

#### box.npy
```python
# 盒子向量 (nframes, 9)
# 每一行: [a_x, a_y, a_z, b_x, b_y, b_z, c_x, c_y, c_z]
# 正交盒子示例:
box = np.array([[10.0, 0, 0, 0, 10.0, 0, 0, 0, 10.0]])
```

#### coord.npy
```python
# 原子坐标 (nframes, natoms*3)
# 格式: [x1, y1, z1, x2, y2, z2, ..., xn, yn, zn]
coord = np.array([[0.0, 0.0, 0.0, 2.5, 0.0, 0.0, ...]])
```

#### energy.npy
```python
# 系统总能量 (nframes, 1)
energy = np.array([[-123.456]])  # eV
```

#### force.npy
```python
# 原子受力 (nframes, natoms*3)
# 格式同coord
force = np.array([[0.1, -0.2, 0.3, ...]])  # eV/Å
```

### 1.3 从VASP输出转换

#### 使用dpdata库

```python
import dpdata

# 读取VASP OUTCAR
system = dpdata.LabeledSystem('OUTCAR', fmt='vasp/outcar')

# 转换为DeePMD格式
system.to('deepmd/npy', 'data/training_data/set.000')

# 批量处理多个OUTCAR
import glob
import os

for i, outcar in enumerate(glob.glob('calc_*/OUTCAR')):
    sys = dpdata.LabeledSystem(outcar, fmt='vasp/outcar')
    sys.to('deepmd/npy', f'data/training_data/set.{i:03d}')
```

#### 转换脚本示例

```python
#!/usr/bin/env python
"""convert_vasp_to_deepmd.py"""

import dpdata
import argparse
from pathlib import Path

def convert_vasp_data(vasp_dir, output_dir, train_ratio=0.8):
    """
    将VASP计算结果转换为DeePMD格式

    Args:
        vasp_dir: VASP计算目录（包含OUTCAR）
        output_dir: 输出目录
        train_ratio: 训练集比例
    """
    # 读取所有数据
    multi_systems = dpdata.MultiSystems()

    for outcar in Path(vasp_dir).rglob('OUTCAR'):
        try:
            sys = dpdata.LabeledSystem(str(outcar), fmt='vasp/outcar')
            if len(sys) > 0:
                multi_systems.append(sys)
                print(f"Loaded {len(sys)} frames from {outcar}")
        except Exception as e:
            print(f"Error loading {outcar}: {e}")

    print(f"Total frames: {multi_systems.get_nframes()}")

    # 分割训练集和验证集
    train_size = int(multi_systems.get_nframes() * train_ratio)
    train_data = multi_systems[:train_size]
    valid_data = multi_systems[train_size:]

    # 保存
    train_data.to('deepmd/npy', f'{output_dir}/training_data', set_size=500)
    valid_data.to('deepmd/npy', f'{output_dir}/validation_data', set_size=100)

    print(f"Training: {train_data.get_nframes()} frames")
    print(f"Validation: {valid_data.get_nframes()} frames")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('vasp_dir', help='VASP数据目录')
    parser.add_argument('output_dir', help='输出目录')
    parser.add_argument('--ratio', type=float, default=0.8, help='训练集比例')

    args = parser.parse_args()
    convert_vasp_data(args.vasp_dir, args.output_dir, args.ratio)
```

使用：
```bash
python convert_vasp_to_deepmd.py /path/to/vasp/data ./deepmd_data --ratio 0.8
```

## 2. 输入文件配置（input.json）

### 2.1 完整示例

```json
{
    "model": {
        "type_map": ["Cu", "Ni"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [60, 60],
            "rcut_smth": 0.50,
            "rcut": 6.00,
            "neuron": [25, 50, 100],
            "resnet_dt": false,
            "axis_neuron": 12,
            "seed": 1
        },
        "fitting_net": {
            "neuron": [240, 240, 240],
            "resnet_dt": true,
            "seed": 1
        }
    },
    "learning_rate": {
        "type": "exp",
        "start_lr": 0.001,
        "stop_lr": 3.51e-8,
        "decay_steps": 5000
    },
    "loss": {
        "type": "ener",
        "start_pref_e": 0.02,
        "limit_pref_e": 1,
        "start_pref_f": 1000,
        "limit_pref_f": 1,
        "start_pref_v": 0,
        "limit_pref_v": 0
    },
    "training": {
        "training_data": {
            "systems": ["data/training_data/"],
            "batch_size": "auto"
        },
        "validation_data": {
            "systems": ["data/validation_data/"],
            "batch_size": 1,
            "numb_btch": 10
        },
        "numb_steps": 1000000,
        "seed": 1,
        "disp_file": "lcurve.out",
        "disp_freq": 1000,
        "save_freq": 10000
    }
}
```

### 2.2 参数详解

#### model部分

**type_map** (列表):
```json
"type_map": ["Cu", "Ni"]
```
- 定义元素类型映射
- 顺序必须与`type.raw`中的索引对应
- 0→Cu, 1→Ni

**descriptor** (字典):

```json
"descriptor": {
    "type": "se_e2_a",       // 描述符类型
    "sel": [60, 60],         // 每种元素的最大邻居数 [Cu邻居, Ni邻居]
    "rcut_smth": 0.50,       // 平滑截断开始距离 (Å)
    "rcut": 6.00,            // 截断半径 (Å)
    "neuron": [25, 50, 100], // 嵌入网络各层神经元数
    "resnet_dt": false,      // 是否使用残差连接
    "axis_neuron": 12,       // 轴神经元数（用于角度信息）
    "seed": 1                // 随机种子
}
```

**选择sel的经验**:
```python
# 计算邻居数统计
import dpdata
sys = dpdata.LabeledSystem('data/training_data/set.000', fmt='deepmd/npy')

# 检查最大邻居数
dp neighbor-stat -s data/training_data/ -r 6.0

# 输出示例:
# min_nbor_dist: 2.234
# max_nbor_size: [45, 52]  # 建议设置为 [50, 60]
```

**描述符类型对比**:

| 类型 | 速度 | 精度 | 适用体系 |
|------|------|------|----------|
| se_e2_a | 快 | 高 | 金属、简单分子 |
| se_e2_r | 快 | 高 | 多元素系统 |
| se_e3 | 中 | 很高 | 水、共价体系 |
| hybrid | 慢 | 最高 | 复杂异质系统 |

**fitting_net** (字典):

```json
"fitting_net": {
    "neuron": [240, 240, 240],  // 拟合网络各层神经元数
    "resnet_dt": true,          // 使用残差连接
    "seed": 1
}
```

**网络大小选择**:
```
小系统（<10种元素）:  [120, 120, 120]
中等系统（10-50种元素）: [240, 240, 240]
大系统（>50种元素）:   [360, 360, 360]
```

#### learning_rate部分

```json
"learning_rate": {
    "type": "exp",           // 指数衰减
    "start_lr": 0.001,       // 初始学习率
    "stop_lr": 3.51e-8,      // 最终学习率
    "decay_steps": 5000      // 衰减步数
}
```

**学习率策略**:
```python
# 指数衰减
lr(t) = start_lr * (stop_lr / start_lr)^(t / decay_steps)

# 在t=0: lr = 0.001
# 在t=5000: lr ≈ 3.51e-8
```

**推荐设置**:
- 小数据集（<1000帧）: start_lr=0.001, decay_steps=10000
- 中数据集（1000-10000帧）: start_lr=0.001, decay_steps=50000
- 大数据集（>10000帧）: start_lr=0.001, decay_steps=100000

#### loss部分

```json
"loss": {
    "type": "ener",
    "start_pref_e": 0.02,    // 能量损失初始权重
    "limit_pref_e": 1,       // 能量损失最终权重
    "start_pref_f": 1000,    // 力损失初始权重
    "limit_pref_f": 1,       // 力损失最终权重
    "start_pref_v": 0,       // 维里损失初始权重
    "limit_pref_v": 0        // 维里损失最终权重
}
```

**损失函数**:
```python
Loss = pref_e * |E_pred - E_DFT|² +
       pref_f * |F_pred - F_DFT|² +
       pref_v * |V_pred - V_DFT|²
```

**权重调整策略**:
```python
# 权重随训练进度线性变化
pref(t) = start_pref + (limit_pref - start_pref) * min(t/total_steps, 1)

# 初期（t=0）:
#   pref_e = 0.02 (能量权重低)
#   pref_f = 1000 (力权重高) → 优先学习力

# 后期（t=total_steps）:
#   pref_e = 1 (能量权重增加)
#   pref_f = 1 (力权重降低) → 平衡能量和力
```

**推荐设置**:

| 场景 | start_pref_e | limit_pref_e | start_pref_f | limit_pref_f |
|------|--------------|--------------|--------------|--------------|
| 标准 | 0.02 | 1.0 | 1000 | 1.0 |
| 重视能量 | 0.1 | 2.0 | 1000 | 0.5 |
| 重视力 | 0.01 | 0.5 | 2000 | 2.0 |

#### training部分

```json
"training": {
    "training_data": {
        "systems": ["data/training_data/"],  // 训练数据路径
        "batch_size": "auto"                  // 自动批量大小
    },
    "validation_data": {
        "systems": ["data/validation_data/"], // 验证数据路径
        "batch_size": 1,
        "numb_btch": 10                       // 验证批次数
    },
    "numb_steps": 1000000,    // 总训练步数
    "seed": 1,
    "disp_file": "lcurve.out", // 学习曲线输出文件
    "disp_freq": 1000,         // 显示频率
    "save_freq": 10000         // 保存频率
}
```

**batch_size选择**:
```python
# 自动模式（推荐）
"batch_size": "auto"  # DeePMD自动选择最优批量大小

# 手动设置
"batch_size": 4  # 小GPU（<8GB）
"batch_size": 8  # 中GPU（8-16GB）
"batch_size": 16 # 大GPU（>16GB）
```

**训练步数估算**:
```python
# 经验公式
numb_steps = numb_frames * 200  # 每帧约需200步

# 示例
# 5000帧数据 → 1,000,000步
# 1000帧数据 → 200,000步
```

## 3. 训练执行

### 3.1 基本训练

```bash
# 单GPU训练
dp train input.json

# 指定GPU
CUDA_VISIBLE_DEVICES=0 dp train input.json

# 后台运行
nohup dp train input.json > train.log 2>&1 &

# 监控训练
tail -f train.log
```

### 3.2 多GPU训练

```bash
# 使用horovod（4个GPU）
horovodrun -np 4 dp train input.json

# 指定GPU
horovodrun -np 2 -H localhost:2 dp train input.json

# 跨节点训练
horovodrun -np 8 -H node1:4,node2:4 dp train input.json
```

### 3.3 从检查点重启

```bash
# 训练会自动保存检查点: model.ckpt-*
# 重启训练（从最新检查点）
dp train input.json --restart model.ckpt

# 从特定检查点
dp train input.json --restart model.ckpt-100000

# 微调（使用已有模型）
dp train input.json --init-model frozen_model.pb
```

### 3.4 训练监控

#### 查看学习曲线

```bash
# lcurve.out文件内容
# step rmse_e rmse_f rmse_v lr
# 1000 0.0123 0.456 0.0 0.001
# 2000 0.0089 0.321 0.0 0.0009
# ...

# 绘制学习曲线
python plot_learning_curve.py lcurve.out
```

#### plot_learning_curve.py

```python
#!/usr/bin/env python
import numpy as np
import matplotlib.pyplot as plt

def plot_learning_curve(lcurve_file):
    """绘制学习曲线"""
    data = np.loadtxt(lcurve_file)
    step = data[:, 0]
    rmse_e = data[:, 1]
    rmse_f = data[:, 2]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # 能量误差
    ax1.plot(step, rmse_e, label='Energy RMSE')
    ax1.set_xlabel('Training Steps')
    ax1.set_ylabel('Energy RMSE (eV/atom)')
    ax1.set_yscale('log')
    ax1.legend()
    ax1.grid(True)

    # 力误差
    ax2.plot(step, rmse_f, label='Force RMSE', color='orange')
    ax2.set_xlabel('Training Steps')
    ax2.set_ylabel('Force RMSE (eV/Å)')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('learning_curve.png', dpi=300)
    print("学习曲线已保存至 learning_curve.png")

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python plot_learning_curve.py lcurve.out")
    else:
        plot_learning_curve(sys.argv[1])
```

## 4. 模型冻结与测试

### 4.1 冻结模型

```bash
# 将检查点转换为可用于推理的frozen graph
dp freeze -o frozen_model.pb

# 从特定检查点冻结
dp freeze -c model.ckpt-1000000 -o frozen_model.pb
```

### 4.2 测试模型

```bash
# 在测试集上评估
dp test -m frozen_model.pb -s data/test_data/ -n 100

# 输出示例:
# Energy MAE: 0.0012 eV/atom
# Energy RMSE: 0.0023 eV/atom
# Force MAE: 0.045 eV/Å
# Force RMSE: 0.067 eV/Å
```

### 4.3 详细测试

```bash
# 生成详细预测结果
dp test -m frozen_model.pb -s data/test_data/ -n 100 -d detail

# 生成文件:
# - detail.e.out: 能量预测详情
# - detail.f.out: 力预测详情
# - detail.v.out: 维里预测详情
```

### 4.4 可视化预测结果

```python
#!/usr/bin/env python
"""plot_predictions.py"""

import numpy as np
import matplotlib.pyplot as plt

def plot_predictions(detail_file, quantity='energy'):
    """绘制预测vs真实值"""
    data = np.loadtxt(detail_file)
    true_val = data[:, 0]
    pred_val = data[:, 1]

    plt.figure(figsize=(8, 8))
    plt.scatter(true_val, pred_val, alpha=0.5, s=10)

    # 理想线
    min_val = min(true_val.min(), pred_val.min())
    max_val = max(true_val.max(), pred_val.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal')

    plt.xlabel(f'DFT {quantity}')
    plt.ylabel(f'DeePMD {quantity}')
    plt.title(f'{quantity.capitalize()} Prediction')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')

    # 计算统计量
    mae = np.mean(np.abs(true_val - pred_val))
    rmse = np.sqrt(np.mean((true_val - pred_val)**2))
    plt.text(0.05, 0.95, f'MAE: {mae:.4f}\nRMSE: {rmse:.4f}',
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.savefig(f'{quantity}_prediction.png', dpi=300)
    print(f'{quantity}预测图已保存')

if __name__ == '__main__':
    plot_predictions('detail.e.out', 'energy')
    plot_predictions('detail.f.out', 'force')
```

## 5. 模型压缩

### 5.1 压缩流程

```bash
# 1. 训练大模型（已完成）
# frozen_model.pb

# 2. 创建压缩配置
cat > compress.json << EOF
{
    "model": {
        "descriptor": {
            "neuron": [10, 20, 40],     # 更小的网络
            "axis_neuron": 4
        },
        "fitting_net": {
            "neuron": [120, 120]        # 更浅的网络
        }
    },
    "training": {
        "training_data": {
            "systems": ["data/training_data/"],
            "batch_size": "auto"
        },
        "numb_steps": 100000,
        "disp_freq": 1000,
        "save_freq": 10000
    }
}
EOF

# 3. 执行压缩
dp compress -i frozen_model.pb -o compressed_model.pb -t compress.json

# 4. 测试压缩模型
dp test -m compressed_model.pb -s data/test_data/ -n 100
```

### 5.2 压缩效果对比

```bash
# 模型大小
ls -lh frozen_model.pb compressed_model.pb

# 示例输出:
# frozen_model.pb:     52M
# compressed_model.pb:  8M  (6.5× smaller)
```

## 6. 常见问题与调试

### 6.1 训练不收敛

**症状**: 损失不下降或震荡

**解决**:
```json
// 1. 降低学习率
"learning_rate": {
    "start_lr": 0.0001,  // 从0.001降到0.0001
    "decay_steps": 20000
}

// 2. 增加批量大小
"batch_size": 8  // 从auto改为固定值

// 3. 检查数据质量
// 移除异常构型、确保DFT收敛
```

### 6.2 力的误差过大

**症状**: Force RMSE > 100 meV/Å

**解决**:
```json
// 1. 增大力权重
"loss": {
    "start_pref_f": 2000,  // 从1000增加到2000
    "limit_pref_f": 2
}

// 2. 使用se_e3描述符（包含角度信息）
"descriptor": {
    "type": "se_e3"
}

// 3. 增加网络容量
"fitting_net": {
    "neuron": [360, 360, 360]
}
```

### 6.3 内存不足（OOM）

**症状**: `CUDA out of memory`

**解决**:
```bash
# 1. 减小批量大小
"batch_size": 2

# 2. 限制GPU内存增长
export TF_FORCE_GPU_ALLOW_GROWTH=true

# 3. 使用梯度累积
"training": {
    "gradient_accumulation_steps": 4
}

# 4. 使用CPU训练（最后手段）
CUDA_VISIBLE_DEVICES="" dp train input.json
```

### 6.4 检查点损坏

**症状**: `Corrupted checkpoint file`

**解决**:
```bash
# 1. 从之前的检查点重启
dp train input.json --restart model.ckpt-900000

# 2. 如果所有检查点都损坏，从头训练
rm -rf model.ckpt*
dp train input.json
```

## 7. 训练最佳实践

### 7.1 数据质量检查清单

- [ ] DFT计算已收敛
- [ ] 无异常结构（原子过近）
- [ ] 能量和力的单位正确
- [ ] 覆盖目标温度/压力范围
- [ ] 训练/验证集划分合理（8:2）
- [ ] 数据多样性（不同构型）

### 7.2 超参数调优顺序

1. **描述符**: 选择合适的类型和截断半径
2. **网络大小**: 从小网络开始，逐步增大
3. **学习率**: 使用标准值(0.001)，观察收敛
4. **损失权重**: 根据需求调整能量/力权重
5. **训练步数**: 确保完全收敛

### 7.3 收敛标准

```python
# 能量误差目标
Energy RMSE < 1-5 meV/atom  # 优秀
Energy RMSE < 10 meV/atom   # 良好
Energy RMSE > 20 meV/atom   # 需要改进

# 力误差目标
Force RMSE < 50 meV/Å   # 优秀
Force RMSE < 100 meV/Å  # 良好
Force RMSE > 200 meV/Å  # 需要改进
```

## 下一步

完成训练后，可以：
1. 使用LAMMPS进行MD模拟（见`../examples/`）
2. 使用DP-GEN进行主动学习（见`../../dpgen/`）
3. 压缩模型提升性能
4. 应用到实际科研问题

