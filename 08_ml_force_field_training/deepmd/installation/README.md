# DeePMD-kit 离线安装指南

## 1. 在线安装（推荐）

### 1.1 使用pip安装

```bash
# 创建conda环境
conda create -n deepmd python=3.10
conda activate deepmd

# GPU版本（推荐）
pip install deepmd-kit[gpu,cu12,lmp,ipi]

# CPU版本
pip install deepmd-kit[cpu,lmp,ipi]

# 验证安装
dp --version
```

### 1.2 使用conda安装

```bash
# 创建环境
conda create -n deepmd -c conda-forge deepmd-kit lammps horovod
conda activate deepmd

# 验证
dp --version
lmp -help
```

## 2. 离线安装

### 2.1 准备离线包

在有网络的机器上：

```bash
# 1. 创建环境并安装
conda create -n deepmd python=3.10
conda activate deepmd
pip install deepmd-kit[gpu,cu12]

# 2. 导出环境
conda env export > deepmd_environment.yml
pip list --format=freeze > requirements.txt

# 3. 下载所有包
mkdir deepmd_offline
pip download -r requirements.txt -d deepmd_offline/

# 4. 打包传输
tar -czf deepmd_offline.tar.gz deepmd_offline/ requirements.txt deepmd_environment.yml
```

### 2.2 在离线机器上安装

```bash
# 1. 解压
tar -xzf deepmd_offline.tar.gz

# 2. 创建conda环境
conda create -n deepmd python=3.10
conda activate deepmd

# 3. 离线安装
pip install --no-index --find-links=deepmd_offline/ -r requirements.txt

# 4. 验证
dp --version
```

## 3. 从源码编译（高级）

### 3.1 准备依赖

```bash
# 安装编译依赖
conda create -n deepmd-build python=3.10
conda activate deepmd-build
conda install cmake gcc_linux-64 gxx_linux-64

# 安装Python依赖
pip install tensorflow numpy
```

### 3.2 克隆源码

```bash
# 克隆DeePMD-kit
git clone --recursive https://github.com/deepmodeling/deepmd-kit.git
cd deepmd-kit

# 切换到稳定版本
git checkout v2.2.7
git submodule update --init --recursive
```

### 3.3 编译C++库

```bash
# 创建构建目录
mkdir build
cd build

# 配置（GPU版本）
cmake -DUSE_CUDA_TOOLKIT=TRUE \
      -DCMAKE_INSTALL_PREFIX=/path/to/install \
      ..

# 编译
make -j8

# 安装
make install
```

### 3.4 安装Python接口

```bash
cd ..
pip install .
```

## 4. Docker安装

```bash
# 拉取官方镜像
docker pull deepmodeling/deepmd-kit:latest

# 运行容器
docker run -it --gpus all deepmodeling/deepmd-kit:latest bash

# 或挂载本地目录
docker run -it --gpus all -v /path/to/data:/workspace deepmodeling/deepmd-kit:latest bash
```

## 5. 安装LAMMPS插件

### 5.1 使用预编译LAMMPS

```bash
# 已包含在pip安装中
pip install deepmd-kit[gpu,lmp]

# 验证
lmp -help
```

### 5.2 编译LAMMPS with DeePMD

```bash
# 1. 下载LAMMPS
git clone -b stable https://github.com/lammps/lammps.git
cd lammps

# 2. 配置DeePMD插件
mkdir build
cd build
cmake -D PKG_DEEPMD=ON \
      -D DEEPMD_ROOT=/path/to/deepmd/install \
      ../cmake

# 3. 编译
make -j8

# 4. 安装
sudo make install
```

## 6. 验证安装

### 6.1 检查DeePMD

```bash
# 版本信息
dp --version

# 应该输出类似:
# DeePMD-kit version: 2.2.7

# 检查GPU支持
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# 检查CUDA
python -c "import tensorflow as tf; print(tf.test.is_built_with_cuda())"
```

### 6.2 检查LAMMPS

```bash
# LAMMPS版本
lmp -help

# 检查DeePMD插件
lmp -help | grep deepmd

# 应该看到:
# pair_style deepmd
```

### 6.3 运行测试

```bash
# 下载测试数据
wget https://github.com/deepmodeling/deepmd-kit/raw/master/examples/water/se_e2_a/input.json
wget https://github.com/deepmodeling/deepmd-kit/raw/master/examples/water/data/data_0/set.000.tar.gz
tar -xzf set.000.tar.gz

# 快速训练测试（1 step）
dp train input.json --skip-neighbor-stat --init-frz-model

# 如果能运行没有错误，说明安装成功！
```

## 7. 常见问题

### 7.1 CUDA版本不匹配

**问题**: TensorFlow找不到GPU

**解决**:
```bash
# 检查CUDA版本
nvidia-smi

# 安装匹配的TensorFlow
# CUDA 11.2
pip install tensorflow==2.10.0

# CUDA 11.8
pip install tensorflow==2.12.0

# CUDA 12.x
pip install tensorflow==2.15.0
```

### 7.2 找不到libcudart.so

**问题**: `libcudart.so.11.0: cannot open shared object file`

**解决**:
```bash
# 添加CUDA库路径
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# 永久添加到 ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### 7.3 ImportError: No module named 'tensorflow'

**问题**: TensorFlow未安装

**解决**:
```bash
# 安装TensorFlow
pip install tensorflow==2.12.0  # GPU版本
# 或
pip install tensorflow-cpu==2.12.0  # CPU版本
```

### 7.4 LAMMPS pair_style deepmd not found

**问题**: LAMMPS未编译DeePMD插件

**解决**:
```bash
# 重新安装包含LAMMPS的版本
pip uninstall deepmd-kit
pip install deepmd-kit[gpu,lmp]
```

## 8. 性能优化

### 8.1 多GPU训练

```bash
# 使用horovod进行多GPU训练
pip install horovod

# 训练
horovodrun -np 4 dp train input.json
```

### 8.2 混合精度训练

在`input.json`中添加：

```json
{
    "model": {
        "type_map": ["Cu", "Ni"],
        "use_mixed_precision": true
    }
}
```

### 8.3 优化TensorFlow设置

```bash
# 限制GPU内存增长
export TF_FORCE_GPU_ALLOW_GROWTH=true

# 设置线程数
export OMP_NUM_THREADS=4
```

## 9. 卸载

```bash
# 卸载pip安装的DeePMD
pip uninstall deepmd-kit

# 删除conda环境
conda deactivate
conda env remove -n deepmd

# 删除编译的文件
rm -rf /path/to/deepmd/install
```

## 10. 推荐配置

### 10.1 工作站（单GPU）

```bash
# 硬件
- GPU: NVIDIA RTX 3090 / 4090
- RAM: 32 GB+
- CPU: 8核+

# 软件
conda create -n deepmd python=3.10
pip install deepmd-kit[gpu,cu12,lmp]
```

### 10.2 HPC集群（多GPU）

```bash
# 模块加载
module load cuda/12.0
module load python/3.10

# 安装
pip install --user deepmd-kit[gpu,cu12]
pip install --user horovod
```

### 10.3 开发环境

```bash
# 安装开发依赖
pip install deepmd-kit[gpu,lmp,test,docs]

# 安装预提交钩子
pre-commit install
```

## 11. 资源链接

- **官方文档**: https://docs.deepmodeling.com/projects/deepmd/
- **GitHub**: https://github.com/deepmodeling/deepmd-kit
- **示例**: https://github.com/deepmodeling/deepmd-kit/tree/master/examples
- **论坛**: https://github.com/orgs/deepmodeling/discussions

## 12. 快速参考

```bash
# 常用命令
dp train input.json              # 训练
dp freeze -o graph.pb            # 冻结模型
dp test -m graph.pb -s data/     # 测试
dp compress -i graph.pb -o compressed.pb  # 压缩

# LAMMPS使用
lmp -in in.lammps               # 运行MD

# 多GPU训练
horovodrun -np 4 dp train input.json
```

