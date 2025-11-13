# DP-GEN 工作流程详解

## 1. DP-GEN 简介

DP-GEN (Deep Potential GENerator) 是一个基于主动学习的工具，用于自动生成高质量的机器学习力场训练数据。

### 1.1 核心优势

```
传统方法                      DP-GEN
─────────────────────────────────────────────
人工选择构型                  自动探索构型空间
→ 依赖经验                    → 系统化、无偏
→ 可能遗漏重要区域            → 全面覆盖

需要大量DFT计算               智能筛选DFT计算
→ 10,000-50,000 构型         → 1,000-5,000 构型
→ 计算成本高                  → 计算成本低 (5-10× 减少)

迭代周期长                    自动化迭代
→ 周-月                       → 天
→ 重复性差                    → 高度可重复
```

### 1.2 工作原理

```
┌───────────────────────────────────────────────┐
│  初始化阶段 (init)                            │
│  1. 准备初始结构 (bulk, surf, mol)           │
│  2. 进行少量DFT计算 (~50-100个)              │
│  3. 训练初始模型                              │
└─────────────────┬─────────────────────────────┘
                  ↓
┌───────────────────────────────────────────────┐
│  迭代阶段 (每轮包含4步)                       │
│                                               │
│  ┌──────────────────────────────────┐        │
│  │ 1. train (训练)                  │        │
│  │ - 训练4个模型（模型委员会）      │        │
│  │ - 使用所有历史数据               │        │
│  │ - 评估训练误差                   │        │
│  └────────────┬─────────────────────┘        │
│               ↓                              │
│  ┌──────────────────────────────────┐        │
│  │ 2. model_devi (模型偏差)        │        │
│  │ - LAMMPS MD with 4 models       │        │
│  │ - 不同T/P条件探索                │        │
│  │ - 计算模型预测的标准差           │        │
│  │ - 筛选候选构型                   │        │
│  └────────────┬─────────────────────┘        │
│               ↓                              │
│  ┌──────────────────────────────────┐        │
│  │ 3. fp (第一性原理)               │        │
│  │ - 对候选构型进行DFT计算          │        │
│  │ - 提交到计算集群                 │        │
│  │ - 收集能量和力                   │        │
│  └────────────┬─────────────────────┘        │
│               ↓                              │
│  ┌──────────────────────────────────┐        │
│  │ 4. 收敛判断                      │        │
│  │ - 候选构型比例 < 3%?             │        │
│  │ - 模型不确定性下降?              │        │
│  │ - Yes → 完成                     │        │
│  │ - No → 下一轮迭代                │        │
│  └──────────────────────────────────┘        │
└───────────────────────────────────────────────┘
```

## 2. 安装配置

### 2.1 安装DP-GEN

```bash
# 使用pip安装
conda create -n dpgen python=3.10
conda activate dpgen
pip install dpgen

# 验证安装
dpgen -h
```

### 2.2 依赖软件

```bash
# DeePMD-kit (必需)
pip install deepmd-kit[gpu,lmp]

# LAMMPS (必需)
# 已随DeePMD安装

# VASP (必需，需要license)
# 或 CP2K, Gaussian, PWSCF等DFT软件

# dpdata (推荐)
pip install dpdata
```

## 3. 配置文件详解

DP-GEN使用两个JSON配置文件：
- `param.json`: 工作流参数
- `machine.json`: 计算资源配置

### 3.1 param.json 完整示例

```json
{
  "type_map": ["Cu", "Ni"],
  "mass_map": [63.546, 58.693],

  "_comment": "初始化配置",
  "init_data_prefix": "/path/to/init/data",
  "init_data_sys": ["init/data/sys1", "init/data/sys2"],

  "sys_configs": [
    ["/path/to/POSCAR_Cu"],
    ["/path/to/POSCAR_CuNi"]
  ],
  "sys_batch_size": [1, 1],

  "_comment": "DeePMD模型配置",
  "default_training_param": {
    "model": {
      "type_map": ["Cu", "Ni"],
      "descriptor": {
        "type": "se_e2_a",
        "sel": [60, 60],
        "rcut_smth": 0.50,
        "rcut": 6.00,
        "neuron": [25, 50, 100],
        "axis_neuron": 12
      },
      "fitting_net": {
        "neuron": [240, 240, 240],
        "resnet_dt": true
      }
    },
    "learning_rate": {
      "type": "exp",
      "start_lr": 0.001,
      "stop_lr": 3.51e-8,
      "decay_steps": 5000
    },
    "loss": {
      "start_pref_e": 0.02,
      "limit_pref_e": 1,
      "start_pref_f": 1000,
      "limit_pref_f": 1
    },
    "training": {
      "numb_steps": 400000,
      "disp_freq": 1000,
      "save_freq": 10000
    }
  },

  "_comment": "LAMMPS探索配置",
  "model_devi_dt": 0.002,
  "model_devi_skip": 0,
  "model_devi_f_trust_lo": 0.05,
  "model_devi_f_trust_hi": 0.15,
  "model_devi_e_trust_lo": 10000000.0,
  "model_devi_e_trust_hi": 10000000.0,
  "model_devi_clean_traj": true,
  "model_devi_jobs": [
    {
      "sys_idx": [0],
      "temps": [100, 300, 500],
      "press": [1.0],
      "trj_freq": 10,
      "nsteps": 2000,
      "ensemble": "nvt",
      "_idx": "00"
    },
    {
      "sys_idx": [1],
      "temps": [300, 600, 900],
      "press": [1.0, 100.0],
      "trj_freq": 10,
      "nsteps": 3000,
      "ensemble": "npt",
      "_idx": "01"
    }
  ],

  "_comment": "DFT计算配置",
  "fp_style": "vasp",
  "shuffle_poscar": false,
  "fp_task_max": 50,
  "fp_task_min": 10,
  "fp_pp_path": "/path/to/vasp/potcar",
  "fp_pp_files": ["POTCAR_Cu", "POTCAR_Ni"],
  "fp_params": {
    "ecut": 520,
    "ediff": 1e-6,
    "kspacing": 0.16,
    "kgamma": false,
    "npar": 4,
    "kpar": 1,
    "nelm": 100,
    "ismear": 1,
    "sigma": 0.2,
    "isym": 0,
    "lreal": "Auto",
    "lwave": false,
    "lcharg": false,
    "addgrid": true
  }
}
```

### 3.2 param.json 参数详解

#### 基本参数

```json
{
  "type_map": ["Cu", "Ni"],     // 元素类型
  "mass_map": [63.546, 58.693], // 原子质量（用于MD）

  // 初始数据（可选）
  "init_data_prefix": "/path/to/init/data",
  "init_data_sys": ["sys1", "sys2"],

  // 初始结构
  "sys_configs": [
    ["/path/to/POSCAR_Cu"],     // 系统1的初始结构
    ["/path/to/POSCAR_CuNi"]    // 系统2的初始结构
  ],
  "sys_batch_size": [1, 1]      // 每个系统生成的变体数量
}
```

#### 模型偏差参数（关键！）

```json
{
  "model_devi_dt": 0.002,           // MD时间步长 (ps)
  "model_devi_skip": 0,             // 跳过前N帧

  // 力偏差阈值（最重要的参数）
  "model_devi_f_trust_lo": 0.05,    // 下限 (eV/Å)
  "model_devi_f_trust_hi": 0.15,    // 上限 (eV/Å)

  // 能量偏差阈值（通常设为很大）
  "model_devi_e_trust_lo": 10000000.0,
  "model_devi_e_trust_hi": 10000000.0,

  "model_devi_clean_traj": true     // 清理轨迹文件节省空间
}
```

**阈值选择原则**:

```python
# 力偏差 f_max_devi = max(std(F_4models))

if f_max_devi < f_trust_lo:
    # 准确区域：模型很确定
    status = "ACCURATE"
    action = "继续MD，不需要DFT"

elif f_trust_lo <= f_max_devi < f_trust_hi:
    # 候选区域：模型不太确定
    status = "CANDIDATE"
    action = "加入候选池，可能需要DFT"

else:  # f_max_devi >= f_trust_hi
    # 失败区域：模型完全不确定
    status = "FAILED"
    action = "终止MD，标记为失败"
```

**推荐阈值**:

| 体系类型 | f_trust_lo | f_trust_hi | 说明 |
|----------|------------|------------|------|
| 金属（FCC） | 0.05 | 0.15 | 标准设置 |
| 金属（BCC） | 0.08 | 0.20 | 稍高 |
| 共价体系 | 0.10 | 0.25 | 更高阈值 |
| 分子体系 | 0.15 | 0.30 | 最高阈值 |

#### MD探索任务配置

```json
{
  "model_devi_jobs": [
    {
      "sys_idx": [0],              // 使用sys_configs中的第0个系统
      "temps": [100, 300, 500],    // 温度列表 (K)
      "press": [1.0],              // 压力列表 (bar)
      "trj_freq": 10,              // 轨迹保存频率
      "nsteps": 2000,              // MD步数
      "ensemble": "nvt",           // 系综 (nvt, npt, nve)
      "_idx": "00"                 // 任务索引（自定义）
    },
    {
      "sys_idx": [1],
      "temps": [300, 600, 900],
      "press": [1.0, 100.0],
      "trj_freq": 10,
      "nsteps": 3000,
      "ensemble": "npt",
      "_idx": "01"
    }
  ]
}
```

**任务设计原则**:

1. **温度范围**: 覆盖目标应用范围 ± 30%
   ```python
   # 如果目标温度是300K
   temps = [200, 300, 400, 500]  # 覆盖更宽范围
   ```

2. **压力范围**: 根据应用场景
   ```python
   # 常压应用
   press = [1.0]

   # 高压应用
   press = [1.0, 10.0, 100.0, 1000.0]
   ```

3. **MD步数**: 平衡探索与计算成本
   ```python
   # 初始轮次：短模拟，快速探索
   nsteps = 1000-2000

   # 后期轮次：长模拟，细致探索
   nsteps = 5000-10000
   ```

#### DFT计算配置

```json
{
  "fp_style": "vasp",              // DFT软件: vasp, cp2k, pwscf, gaussian
  "shuffle_poscar": false,         // 是否打乱原子顺序
  "fp_task_max": 50,               // 每轮最多DFT任务数
  "fp_task_min": 10,               // 每轮最少DFT任务数

  // VASP POTCAR路径
  "fp_pp_path": "/path/to/vasp/potcar",
  "fp_pp_files": ["POTCAR_Cu", "POTCAR_Ni"],

  // VASP参数（INCAR）
  "fp_params": {
    "ecut": 520,                   // 截断能 (eV)
    "ediff": 1e-6,                 // 能量收敛 (eV)
    "kspacing": 0.16,              // k点间距
    "ismear": 1,                   // 展宽方法
    "sigma": 0.2,                  // 展宽宽度
    "lreal": "Auto",               // 实空间投影
    "lwave": false,                // 不输出波函数
    "lcharg": false                // 不输出电荷密度
  }
}
```

**VASP参数推荐**:

| 参数 | 金属 | 半导体 | 分子 |
|------|------|--------|------|
| ecut | 400-500 | 500-600 | 400-500 |
| ediff | 1e-6 | 1e-6 | 1e-7 |
| kspacing | 0.16 | 0.12 | 0.20 |
| ismear | 1 (Methfessel-Paxton) | 0 (Gaussian) | 0 |

### 3.3 machine.json 配置

```json
{
  "api_version": "1.0",

  "_comment": "训练任务资源",
  "train": [
    {
      "machine": {
        "hostname": "localhost",
        "port": 22,
        "username": "your_username",
        "work_path": "/home/user/dpgen_workdir/train"
      },
      "resources": {
        "number_node": 1,
        "cpu_per_node": 8,
        "gpu_per_node": 1,
        "queue_name": "gpu",
        "group_size": 4,
        "custom_flags": ["#SBATCH --gres=gpu:1"]
      },
      "command": "dp",
      "python": "python"
    }
  ],

  "_comment": "MD探索任务资源",
  "model_devi": [
    {
      "machine": {
        "hostname": "localhost",
        "port": 22,
        "username": "your_username",
        "work_path": "/home/user/dpgen_workdir/model_devi"
      },
      "resources": {
        "number_node": 1,
        "cpu_per_node": 16,
        "gpu_per_node": 1,
        "queue_name": "gpu",
        "group_size": 10,
        "custom_flags": ["#SBATCH --gres=gpu:1"]
      },
      "command": "lmp",
      "python": "python"
    }
  ],

  "_comment": "DFT计算任务资源",
  "fp": [
    {
      "machine": {
        "hostname": "hpc.cluster.edu",
        "port": 22,
        "username": "your_username",
        "work_path": "/scratch/user/dpgen/fp"
      },
      "resources": {
        "number_node": 1,
        "cpu_per_node": 32,
        "gpu_per_node": 0,
        "queue_name": "normal",
        "group_size": 5,
        "custom_flags": [
          "#SBATCH --time=24:00:00",
          "#SBATCH --mem=64G"
        ]
      },
      "command": "mpirun -n 32 vasp_std",
      "python": "python"
    }
  ]
}
```

### 3.4 跨分区任务提交

**场景**: 训练和探索在本地GPU，DFT在远程HPC

```json
{
  "train": [{
    "machine": {
      "hostname": "local.workstation",  // 本地工作站
      "work_path": "/home/user/train"
    },
    "resources": {
      "gpu_per_node": 1
    }
  }],

  "fp": [{
    "machine": {
      "hostname": "remote.hpc.edu",     // 远程HPC
      "username": "hpc_username",
      "work_path": "/scratch/hpc_user/fp"
    },
    "resources": {
      "cpu_per_node": 64,
      "queue_name": "large"
    }
  }]
}
```

## 4. 运行DP-GEN

### 4.1 初始化

```bash
# 创建工作目录
mkdir dpgen_work
cd dpgen_work

# 准备配置文件
# - param.json
# - machine.json
# - 初始结构文件

# 初始化（生成初始训练数据）
dpgen init_bulk param.json machine.json

# 或使用已有数据初始化
dpgen init_reaction param.json machine.json
```

### 4.2 运行主循环

```bash
# 自动运行所有迭代
dpgen run param.json machine.json

# 或分步运行
dpgen run param.json machine.json --stage 0  # 只运行init
dpgen run param.json machine.json --stage 1  # 只运行iter.000001
```

### 4.3 监控进度

```bash
# 查看当前状态
dpgen show param.json

# 输出示例:
# Current iteration: 00003
# train: finished
# model_devi: running (45/120 tasks)
# fp: pending

# 检查日志
tail -f dpgen.log

# 检查模型偏差统计
cat iter.000003/02.model_devi/model_devi.out
```

### 4.4 收敛判断

```bash
# 检查候选构型比例
python check_convergence.py

# check_convergence.py:
import glob
import numpy as np

for iter_dir in sorted(glob.glob('iter.*')):
    devi_file = f'{iter_dir}/02.model_devi/model_devi.out'
    if not os.path.exists(devi_file):
        continue

    data = np.loadtxt(devi_file)
    total = len(data)
    candidate = np.sum((data[:, 4] >= f_trust_lo) & (data[:, 4] < f_trust_hi))
    failed = np.sum(data[:, 4] >= f_trust_hi)

    ratio_candidate = candidate / total * 100
    ratio_failed = failed / total * 100

    print(f'{iter_dir}: Candidate={ratio_candidate:.2f}%, Failed={ratio_failed:.2f}%')

    if ratio_candidate < 3.0 and ratio_failed == 0:
        print(f'收敛于 {iter_dir}!')
        break
```

## 5. 常用命令与技巧

### 5.1 暂停与重启

```bash
# 暂停（Ctrl+C或kill进程）
# DP-GEN会在当前阶段结束后停止

# 重启（从上次中断处继续）
dpgen run param.json machine.json
```

### 5.2 手动干预

```bash
# 跳过某个失败的任务
rm iter.000003/02.model_devi/task.0042

# 手动添加DFT数据
cp -r /path/to/extra/data iter.000003/03.fp/data.additional

# 强制重新运行某个阶段
rm iter.000003/.train_finished
dpgen run param.json machine.json
```

### 5.3 数据分析

```bash
# 统计总DFT计算数
find . -name OUTCAR | wc -l

# 检查训练误差
for d in iter.*/00.train/000; do
    echo $d
    tail -1 $d/lcurve.out
done

# 提取最终模型
cp iter.XXXXXX/00.train/000/frozen_model.pb final_model.pb
```

## 6. 收敛标准参考

### 6.1 不同体系的收敛标准

| 体系类型 | 候选比例 | 迭代轮数 | DFT构型数 |
|----------|----------|----------|-----------|
| 简单金属（Cu） | < 2% | 3-5 | 500-1500 |
| 合金（CuNi） | < 3% | 5-8 | 1000-3000 |
| 复杂合金 | < 5% | 8-12 | 2000-5000 |
| 分子体系 | < 3% | 5-10 | 1000-4000 |

### 6.2 收敛检查清单

- [ ] 候选构型比例 < 3%
- [ ] 失败构型数量 = 0
- [ ] 连续2-3轮无新增DFT数据
- [ ] 模型误差稳定（不再下降）
- [ ] 覆盖目标温度/压力范围
- [ ] MD模拟稳定（无异常爆炸）

## 7. 最佳实践

### 7.1 初始数据准备

```bash
# 1. 准备多种构型
- 平衡态结构
- 微扰结构（±5% 晶格常数）
- 不同成分比例
- 表面、界面结构（如需要）

# 2. 初始DFT计算
- 50-100个构型
- 覆盖基本相空间
- 确保DFT收敛良好
```

### 7.2 阈值调整策略

```python
# 初期（iter 0-2）：宽松阈值，快速探索
f_trust_lo = 0.10
f_trust_hi = 0.30

# 中期（iter 3-6）：标准阈值
f_trust_lo = 0.05
f_trust_hi = 0.15

# 后期（iter 7+）：严格阈值，精细优化
f_trust_lo = 0.03
f_trust_hi = 0.10
```

### 7.3 计算资源优化

```bash
# 并行化
- 训练：4个模型并行
- MD探索：每个温度/压力组合一个任务
- DFT：批量提交（group_size=5-10）

# 负载均衡
- 训练：GPU节点
- MD：GPU节点（可选）
- DFT：CPU节点
```

## 8. 故障排除

### 8.1 训练失败

**症状**: `train_finished` 未生成

**检查**:
```bash
cd iter.XXXXXX/00.train/000
cat train.log
```

**解决**: 检查DeePMD输入文件、GPU可用性

### 8.2 MD爆炸

**症状**: 大量FAILED构型

**原因**: 模型不准确，无法描述该构型

**解决**:
- 降低温度
- 缩短MD时间
- 增加初始训练数据

### 8.3 DFT不收敛

**症状**: VASP计算失败

**解决**:
```bash
# 调整VASP参数
"fp_params": {
    "ediff": 1e-5,      # 放宽收敛
    "nelm": 200,        # 增加迭代次数
    "algo": "Fast"      # 更换算法
}
```

## 总结

DP-GEN通过主动学习自动化了ML力场的训练数据生成过程，显著提高了效率和质量。关键点：

1. ✅ **理解模型偏差**: 掌握阈值设置
2. ✅ **合理设计探索任务**: 覆盖目标相空间
3. ✅ **监控收敛**: 及时调整策略
4. ✅ **优化计算资源**: 并行化与负载均衡
5. ✅ **耐心与经验**: 初次使用需要多次尝试

