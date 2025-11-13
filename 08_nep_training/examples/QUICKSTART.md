# NEP Training Quick Start Guide

## 快速开始指南

本指南帮助你快速上手NEP势函数训练和金属体系模拟。

---

## 前置要求 | Prerequisites

### 必需 (Required)
```bash
# Python环境
python >= 3.8
numpy
matplotlib
ase >= 3.22

# 安装依赖
pip install numpy matplotlib ase scipy
```

### 推荐 (Recommended)
```bash
# NEP训练和计算
conda install -c conda-forge gpumd calorine

# 或者从源码编译GPUMD
git clone https://github.com/brucefan1983/GPUMD.git
```

### 可选 (Optional)
```bash
# 数据处理
pip install dpdata

# 增强可视化
pip install plotly ovito
```

---

## 5分钟快速开始 | 5-Minute Quick Start

### 1. 准备初始结构

```bash
# 创建简单的Al FCC结构
python -c "
from ase.build import bulk
from ase.io import write

al = bulk('Al', 'fcc', a=4.05) * (4, 4, 4)
write('Al_structure.xyz', al)
print('✓ Al structure created')
"
```

### 2. 生成训练数据的微扰结构

```bash
cd dataset_preparation/

python generate_perturbations.py \
    --input ../examples/Al_structure.xyz \
    --method random \
    --n_structures 50 \
    --output perturbed/ \
    --displacement 0.2 \
    --strain 0.02
```

**说明**：这会生成50个微扰结构，保存为VASP POSCAR格式。
**下一步**：用这些结构运行DFT计算（VASP, CP2K, 等）

### 3. 转换DFT数据为NEP格式

```bash
# 假设你已经运行了DFT计算，现在转换OUTCAR
python convert_vasp_to_nep.py \
    --input_dir path/to/vasp/calculations/ \
    --output all_data.xyz \
    --split \
    --train_ratio 0.8
```

**输出**：
- `train.xyz` - 训练集（80%）
- `test.xyz` - 测试集（20%）

### 4. 训练NEP模型

```bash
cd ../training/

# 将数据复制到训练目录
cp ../dataset_preparation/train.xyz .
cp ../dataset_preparation/test.xyz .

# 使用提供的配置文件
cp nep_al.in nep.in

# 开始训练（需要GPUMD/nep可执行文件）
nep

# 在另一个终端监控训练
python monitor_training.py --continuous --interval 10
```

**训练时间**：
- 小数据集（~100结构）：10-30分钟
- 中等数据集（~1000结构）：1-3小时
- 大数据集（>10000结构）：数小时到1天

### 5. 运行金属模拟

训练完成后，使用NEP模型运行模拟：

#### 选项A：铝拉伸测试

```bash
cd ../metal_simulations/al_tensile/

python tensile_test.py \
    --nep_model ../../training/nep.txt \
    --size 8 8 24 \
    --max_strain 0.15 \
    --n_steps 100 \
    --temperature 300
```

**输出**：
- `tensile_results.txt` - 应力-应变数据
- `stress_strain.png` - 应力-应变曲线
- `tensile_trajectory.traj` - MD轨迹

#### 选项B：Cu-Ni合金压缩

```bash
cd ../cu_ni_compression/

python compression_test.py \
    --nep_model ../../training/nep.txt \
    --size 8 8 10 \
    --ni_fraction 0.25 \
    --max_strain 0.20 \
    --n_steps 150
```

### 6. 后处理与可视化

```bash
cd ../../visualization/

# 计算RDF
python plot_rdf.py \
    --traj ../metal_simulations/al_tensile/tensile_trajectory.traj \
    --rmax 8.0 \
    --output rdf.png \
    --mark_peaks

# 生成综合分析图表
python comprehensive_plots.py \
    --stress_strain ../metal_simulations/al_tensile/tensile_results.txt \
    --traj ../metal_simulations/al_tensile/tensile_trajectory.traj \
    --title "Al Tensile Test Analysis" \
    --output comprehensive_analysis.png
```

---

## 常见问题 | FAQ

### Q1: 没有DFT计算数据怎么办？

**A**: 可以使用示例计算器（如EMT）进行演示：

```python
from ase.calculators.emt import EMT

atoms.calc = EMT()  # 替代NEPCalculator
```

但EMT精度有限，仅用于测试流程。

### Q2: 训练损失不收敛？

**A**: 尝试以下调整：

```bash
# 在nep.in中调整参数
generation 200000    # 增加训练代数
batch 4000          # 增加批次大小
neuron 150          # 增加神经元数量
lambda_e 2.0        # 增大能量权重
```

### Q3: 如何判断模型质量？

**A**: 检查以下指标：

```
能量RMSE:
  优秀: < 2 meV/atom
  良好: 2-5 meV/atom
  可用: 5-10 meV/atom

力RMSE:
  优秀: < 0.05 eV/Å
  良好: 0.05-0.10 eV/Å
  可用: 0.10-0.20 eV/Å
```

使用 `monitor_training.py` 实时查看这些指标。

### Q4: GPU加速？

**A**: GPUMD原生支持GPU：

```bash
# 自动使用可用的GPU
nep

# 指定GPU
export CUDA_VISIBLE_DEVICES=0
nep
```

### Q5: 模拟太慢？

**A**: 优化建议：

1. **减小体系尺寸**（测试时）
   ```python
   --size 6 6 15  # 而不是 10 10 40
   ```

2. **减少MD步数**
   ```python
   --n_steps 50  # 而不是 200
   --equilibration 20  # 而不是 100
   ```

3. **降低输出频率**
   ```python
   traj.attach(write, interval=100)  # 每100步保存一次
   ```

### Q6: 如何扩展到其他金属？

**A**: 修改元素符号和晶格参数：

```python
# 例如：从Al改为Cu
from ase.build import bulk

cu = bulk('Cu', 'fcc', a=3.61)  # Cu的晶格常数
# 其余代码类似
```

训练时在 `nep.in` 中修改：
```bash
type 1 Cu  # 单质铜
```

---

## 完整工作流示例 | Full Workflow Script

运行提供的完整示例脚本：

```bash
cd examples/
bash full_workflow_example.sh
```

这会执行整个流程（使用EMT计算器演示）：
1. ✓ 生成微扰结构
2. ✓ 模拟训练过程
3. ✓ 运行Al拉伸测试
4. ✓ 运行Cu-Ni压缩测试
5. ✓ 生成所有可视化图表

---

## 推荐学习路径 | Recommended Learning Path

### 初学者 (Beginner)
1. 阅读 `../README.md` 理论部分
2. 运行 `full_workflow_example.sh`
3. 修改简单参数（尺寸、应变）重新运行
4. 学习可视化脚本

### 中级 (Intermediate)
1. 使用真实DFT数据训练NEP
2. 优化训练参数达到高精度
3. 扩展到不同金属和合金
4. 实现自定义分析脚本

### 高级 (Advanced)
1. 主动学习工作流
2. 多组分复杂合金
3. 与有限元多尺度耦合
4. 机器学习缺陷识别

---

## 获取帮助 | Getting Help

### 查看帮助信息
```bash
python script_name.py --help
```

### 文档资源
- **GPUMD官方文档**: https://gpumd.org/
- **ASE教程**: https://wiki.fysik.dtu.dk/ase/
- **本课程主README**: `../README.md`

### 常见问题
- 检查Python版本：`python --version`
- 检查包安装：`pip list | grep ase`
- 检查GPU可用：`nvidia-smi`（如果有GPU）

---

## 下一步 | Next Steps

完成快速开始后，你可以：

1. **深入学习理论**
   - 阅读主README的理论章节
   - 研究NEP描述符数学形式
   - 理解进化算法训练机制

2. **实践项目**
   - 预测不同合金的力学性能
   - 研究温度对材料性质的影响
   - 模拟位错运动和塑性变形

3. **方法对比**
   - NEP vs DeepMD
   - NEP vs MACE
   - ML势函数 vs 传统EAM

4. **发表科研论文**
   - 使用本模块工具开展研究
   - 生成publication-quality图表
   - 引用GPUMD和相关文献

---

**祝学习顺利！Good luck with your research!**

如有问题，欢迎在GitHub提issue或联系课程团队。
