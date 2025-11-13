# 第二天：机器学习力场的模型设计

## 课程概览

本课程模块涵盖机器学习力场的理论基础和实践操作，重点介绍DeePMD-kit和DP-GEN工具的使用。

## 目录结构

```
08_ml_force_field_training/
├── theory/                          # 理论内容
│   ├── 01_ml_dl_basics.md          # 机器学习与深度学习快速入门
│   └── 02_scientific_ml.md         # 科学领域的机器学习模型
├── deepmd/                          # DeePMD实践教程
│   ├── installation/                # 安装指南
│   ├── training/                    # 训练教程
│   ├── analysis/                    # 分析工具
│   └── examples/                    # 完整示例
└── dpgen/                           # DP-GEN教程
    ├── installation/                # 安装指南
    ├── workflow/                    # 工作流程
    └── examples/                    # 示例项目
```

## 学习目标

### 理论部分

1. **机器学习与深度学习基础**
   - 掌握机器学习的基本概念和分类
   - 理解神经网络的工作原理
   - 了解经典深度学习架构
   - 掌握PyTorch和TensorFlow的使用

2. **科学领域的机器学习**
   - 理解物理约束和对称性
   - 掌握局部环境描述方法
   - 深入理解HDNNP和DeePMD模型
   - 了解模型压缩原理

### 实践部分

1. **DeePMD-kit使用**
   - 完成离线安装和环境配置
   - 理解输入文件和超参数设置
   - 掌握训练、测试和模型压缩
   - 结合LAMMPS进行MD模拟

2. **DP-GEN工作流**
   - 理解主动学习原理
   - 掌握DP-GEN的配置和使用
   - 学会跨分区任务提交
   - 了解收敛标准和最佳实践

## 快速开始

### 环境准备

```bash
# 创建conda环境
conda create -n deepmd python=3.10
conda activate deepmd

# 安装DeePMD-kit
pip install deepmd-kit[gpu]  # GPU版本
# 或
pip install deepmd-kit[cpu]  # CPU版本

# 安装DP-GEN
pip install dpgen
```

### 运行第一个示例

```bash
# 1. DeePMD训练示例
cd deepmd/examples/water
dp train input.json

# 2. 使用LAMMPS进行MD模拟
cd ../../examples/water_md
lmp -in in.lammps

# 3. DP-GEN主动学习示例
cd ../../../dpgen/examples/simple
dpgen init_bulk param.json machine.json
```

## 课程时间安排

### 上午（理论课，3-4小时）

- **09:00-10:30** 机器学习与深度学习快速入门
  - 机器学习基本概念
  - 神经网络原理
  - 经典深度学习架构

- **10:30-10:45** 休息

- **10:45-12:00** 科学领域的机器学习
  - 物理约束和对称性
  - HDNNP和DeePMD模型
  - 描述符方法

### 下午（实操课，4-5小时）

- **14:00-15:30** DeePMD-kit实践
  - 安装和配置
  - 输入文件详解
  - 模型训练和测试

- **15:30-15:45** 休息

- **15:45-17:00** 高级应用
  - 模型压缩
  - LAMMPS集成
  - 数据后处理

- **17:00-18:00** DP-GEN工作流
  - 主动学习原理
  - 配置文件详解
  - 实际案例演示

## 前置要求

### 必需知识
- Linux基本命令
- Python编程基础
- 分子动力学基础概念

### 推荐背景
- 量子化学/DFT计算经验
- PyTorch或TensorFlow使用经验
- LAMMPS使用经验

## 学习资源

### 官方文档
- [DeePMD-kit Documentation](https://docs.deepmodeling.com/projects/deepmd/)
- [DP-GEN Documentation](https://docs.deepmodeling.com/projects/dpgen/)
- [DeepModeling Community](https://github.com/deepmodeling)

### 推荐论文
1. Zhang, L., et al. (2018). "End-to-end Symmetry Preserving Inter-atomic Potential Energy Model." NeurIPS.
2. Zhang, Y., et al. (2020). "DP-GEN: A concurrent learning platform for the generation of reliable deep learning based potential energy models." Computer Physics Communications.
3. Zhang, L., et al. (2018). "Deep Potential Molecular Dynamics: A Scalable Model with the Accuracy of Quantum Mechanics." Physical Review Letters.

### 在线教程
- [DeepModeling Tutorials](https://tutorials.deepmodeling.com/)
- [Bohrium Notebook Examples](https://bohrium.dp.tech/)

## 常见问题

### Q1: DeePMD和传统力场有什么区别？
**A:** DeePMD结合了量子力学的精度和经典力场的速度，通过神经网络学习DFT数据，达到接近DFT的精度但速度快10,000倍。

### Q2: 需要多少训练数据？
**A:** 通常需要1,000-10,000个构型，具体取决于系统复杂度。使用DP-GEN可以自动生成训练数据。

### Q3: 训练需要多长时间？
**A:** 在单个GPU上，通常需要几小时到一天。使用多GPU可以显著加速。

### Q4: 如何判断模型是否收敛？
**A:** 检查训练和验证集的误差曲线，能量误差应小于1-5 meV/atom，力误差小于50 meV/Å。

### Q5: 模型压缩有什么用？
**A:** 压缩可以减小模型大小5-10倍，加速推理速度，同时保持精度基本不变。

## 实践项目

### 项目1: 水分子体系
- 训练水分子的DeePMD模型
- 运行液态水的MD模拟
- 计算径向分布函数和扩散系数

### 项目2: 金属合金
- 使用DP-GEN为Cu-Ni合金生成训练数据
- 训练高精度力场
- 研究合金的相变行为

### 项目3: 有机分子
- 训练小分子药物的力场
- 进行构象搜索
- 计算自由能

## 进阶话题

### 高级功能
- 多任务学习（能量、力、偶极矩等）
- 模型微调（fine-tuning）
- 不确定性量化
- 长程静电相互作用

### 性能优化
- 多GPU并行训练
- 混合精度训练
- 模型剪枝和量化
- LAMMPS性能调优

## 下一步学习

完成本模块后，建议：

1. 阅读DeePMD系列论文
2. 实践更复杂的体系
3. 参与DeepModeling社区
4. 尝试其他ML力场（NequIP, MACE等）
5. 应用到实际研究问题

## 获取帮助

- GitHub Issues: [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit/issues)
- GitHub Issues: [DP-GEN](https://github.com/deepmodeling/dpgen/issues)
- Discussions: [DeepModeling Community](https://github.com/orgs/deepmodeling/discussions)
- Email: deepmd@deepmodeling.org

## 贡献

欢迎提供反馈和改进建议！

