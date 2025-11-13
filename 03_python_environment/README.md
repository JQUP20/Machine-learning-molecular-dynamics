# Python Environment Setup for Scientific Computing

## Table of Contents

1. [Anaconda/Miniconda Overview](#anacondaminiconda-overview)
2. [Installation](#installation)
3. [Conda Commands](#conda-commands)
4. [Environment Management](#environment-management)
5. [Python IDE: PyCharm](#python-ide-pycharm)
6. [PyTorch and GPU Computing](#pytorch-and-gpu-computing)
7. [Best Practices](#best-practices)

---

## Anaconda/Miniconda Overview

### What is Conda?

**Conda** is a package and environment manager that:
- Creates isolated Python environments
- Installs packages from multiple channels
- Manages dependencies automatically
- Works across platforms (Linux, macOS, Windows)
- Handles non-Python dependencies (C libraries, CUDA, etc.)

### Anaconda vs. Miniconda

| Feature | Anaconda | Miniconda |
|---------|----------|-----------|
| Size | ~3 GB | ~400 MB |
| Pre-installed packages | 250+ scientific packages | Minimal (conda, Python, pip) |
| Best for | Beginners, data science | HPC, custom environments |
| Recommendation | Local computer | HPC clusters |

**For scientific computing**: Miniconda is recommended (smaller, faster, more control)

---

## Installation

### Installing Miniconda on Linux

```bash
# Download Miniconda installer (Linux x86_64)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# Or use curl
curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# Verify checksum (optional but recommended)
sha256sum Miniconda3-latest-Linux-x86_64.sh

# Run installer
bash Miniconda3-latest-Linux-x86_64.sh

# Follow prompts:
# - Accept license: yes
# - Installation location: default (~/ miniconda3) or custom
# - Initialize conda: yes (adds to ~/.bashrc)

# Reload shell configuration
source ~/.bashrc

# Verify installation
conda --version
python --version
```

### Post-Installation Configuration

```bash
# Update conda
conda update -n base conda

# Configure conda
conda config --set auto_activate_base false  # Don't auto-activate base

# Add conda-forge channel (community-maintained packages)
conda config --add channels conda-forge
conda config --set channel_priority strict

# Show configuration
conda config --show
```

---

## Conda Commands

### Essential Conda Commands

#### `conda create` - Create New Environment

```bash
# Create environment with specific Python version
conda create -n myenv python=3.10

# Create with specific packages
conda create -n scientific python=3.10 numpy scipy matplotlib

# Create from file
conda create -n myenv --file requirements.txt

# Create with specific Python version and packages
conda create -n ml_env python=3.10 numpy pandas scikit-learn jupyter

# Create in specific location
conda create -p /path/to/env python=3.10
```

#### `conda activate` - Activate Environment

```bash
# Activate environment
conda activate myenv

# Deactivate current environment
conda deactivate

# Check current environment
conda info --envs
# or
conda env list
```

#### `conda install` - Install Packages

```bash
# Install single package
conda install numpy

# Install specific version
conda install numpy=1.24.0

# Install multiple packages
conda install numpy scipy matplotlib pandas

# Install from specific channel
conda install -c conda-forge ase

# Install in specific environment (without activating)
conda install -n myenv numpy

# Update package
conda update numpy

# Update all packages in environment
conda update --all
```

#### `conda info` - Environment Information

```bash
# Show conda information
conda info

# List environments
conda info --envs
conda env list

# Show environment details
conda list  # packages in current environment
conda list -n myenv  # packages in specific environment

# Search for package
conda search package_name

# Check specific package
conda list | grep numpy
```

#### `conda remove` - Remove Packages/Environments

```bash
# Remove package
conda remove numpy

# Remove package from specific environment
conda remove -n myenv numpy

# Remove environment
conda remove -n myenv --all
conda env remove -n myenv

# Clean up unused packages and caches
conda clean --all
```

#### `conda env` - Environment Operations

```bash
# Export environment to file
conda env export > environment.yml
conda env export -n myenv > environment.yml

# Export without version numbers (more portable)
conda env export --from-history > environment.yml

# Create environment from file
conda env create -f environment.yml

# Update environment from file
conda env update -f environment.yml

# Clone environment
conda create -n newenv --clone oldenv

# List all environments
conda env list
```

---

## Environment Management

### Creating Environment for AI4Science

#### Method 1: Command-line

```bash
# Create comprehensive environment
conda create -n ai4science python=3.10 \
    numpy scipy matplotlib pandas \
    jupyter ipython \
    scikit-learn \
    pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia \
    ase gpaw \
    mdtraj mdanalysis \
    -c conda-forge

# Activate
conda activate ai4science

# Install additional packages with pip (if not in conda)
pip install deepmd-kit nequip mace-torch
```

#### Method 2: Environment File

Create `environment.yml`:

```yaml
name: ai4science
channels:
  - pytorch
  - nvidia
  - conda-forge
  - defaults
dependencies:
  - python=3.10

  # Core scientific stack
  - numpy>=1.24
  - scipy>=1.10
  - matplotlib>=3.7
  - pandas>=2.0

  # Jupyter
  - jupyter
  - jupyterlab
  - ipython
  - ipykernel

  # Machine learning
  - scikit-learn
  - pytorch>=2.0
  - torchvision
  - torchaudio
  - pytorch-cuda=11.8

  # Molecular simulation
  - ase
  - mdtraj
  - mdanalysis
  - openbabel

  # Visualization
  - seaborn
  - plotly
  - py3dmol

  # Utilities
  - tqdm
  - pyyaml
  - h5py
  - netcdf4

  # Development
  - pytest
  - black
  - flake8

  # Pip packages (not in conda)
  - pip
  - pip:
      - deepmd-kit
      - nequip
      - mace-torch
      - e3nn
      - torch-geometric
```

Create environment:
```bash
conda env create -f environment.yml
conda activate ai4science
```

### Environment for Different Tasks

#### 1. LAMMPS Analysis Environment

`lammps_analysis.yml`:
```yaml
name: lammps_analysis
channels:
  - conda-forge
dependencies:
  - python=3.10
  - numpy
  - scipy
  - matplotlib
  - pandas
  - mdtraj
  - mdanalysis
  - ovito
  - jupyter
  - seaborn
```

#### 2. Machine Learning Force Fields

`ml_potentials.yml`:
```yaml
name: ml_potentials
channels:
  - pytorch
  - nvidia
  - conda-forge
dependencies:
  - python=3.10
  - pytorch>=2.0
  - pytorch-cuda=11.8
  - ase
  - numpy
  - scipy
  - matplotlib
  - pip:
      - deepmd-kit
      - nequip
      - mace-torch
      - e3nn
```

#### 3. VASP Analysis

`vasp_analysis.yml`:
```yaml
name: vasp_analysis
channels:
  - conda-forge
dependencies:
  - python=3.10
  - pymatgen
  - ase
  - numpy
  - scipy
  - matplotlib
  - pandas
  - jupyter
  - pip:
      - vasppy
      - sumo
```

---

## Python IDE: PyCharm

### Why PyCharm for Scientific Computing?

- **Debugger**: Step through code, inspect variables
- **Code completion**: Faster coding
- **Integrated terminal**: Run commands without switching windows
- **Git integration**: Version control
- **Jupyter support**: Run notebooks
- **Remote development**: Work on HPC clusters

### Installation

#### PyCharm Community Edition (Free)

**Linux**:
```bash
# Download from JetBrains website
# Or use snap
sudo snap install pycharm-community --classic

# Or use conda
conda install -c conda-forge pycharm-community
```

### Setting Up PyCharm with Conda Environment

1. **Open Project**:
   - File → Open → Select your project directory

2. **Configure Python Interpreter**:
   - File → Settings → Project → Python Interpreter
   - Click gear icon → Add
   - Select "Conda Environment"
   - Choose "Existing environment"
   - Navigate to: `~/miniconda3/envs/ai4science/bin/python`
   - Click OK

3. **Verify Environment**:
   - Open Python Console (bottom toolbar)
   - Check imports:
   ```python
   import numpy
   import torch
   import ase
   print(torch.cuda.is_available())
   ```

### PyCharm Essential Features

#### Debugging

1. **Set Breakpoint**: Click left margin next to line number
2. **Run Debugger**: Click bug icon or Shift+F9
3. **Debug Controls**:
   - Step Over (F8): Execute current line
   - Step Into (F7): Enter function call
   - Resume (F9): Continue to next breakpoint
4. **Inspect Variables**: Hover over variable or check Variables pane

#### Code Navigation

```
Ctrl+B      : Go to definition
Ctrl+Alt+B  : Go to implementation
Ctrl+N      : Find class
Ctrl+Shift+N: Find file
Ctrl+F      : Find in file
Ctrl+Shift+F: Find in project
Alt+F7      : Find usages
```

#### Refactoring

```
Shift+F6    : Rename
Ctrl+Alt+M  : Extract method
Ctrl+Alt+V  : Extract variable
Ctrl+Alt+L  : Reformat code
```

### Example: Debugging MD Simulation

Create `debug_example.py`:

```python
import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from ase import units

def setup_system():
    """Create a simple FCC aluminum system"""
    # Create 4x4x4 supercell
    a = 4.05  # Lattice constant for Al
    atoms = Atoms('Al4',
                  positions=[[0, 0, 0],
                             [a/2, a/2, 0],
                             [a/2, 0, a/2],
                             [0, a/2, a/2]],
                  cell=[a, a, a],
                  pbc=True)

    atoms = atoms.repeat((4, 4, 4))
    return atoms

def run_md(atoms, temperature=300, steps=100):
    """Run MD simulation"""
    # Set calculator
    atoms.calc = EMT()

    # Set initial velocities
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

    # Create MD object
    dyn = VelocityVerlet(atoms, timestep=1.0 * units.fs)

    # Storage for trajectory
    energies = []
    temperatures = []

    def collect_data():
        """Callback to collect data"""
        energies.append(atoms.get_potential_energy())
        temperatures.append(atoms.get_temperature())

        # Set breakpoint here to inspect during simulation
        if len(energies) % 10 == 0:
            print(f"Step {len(energies)}: E={energies[-1]:.3f} eV, "
                  f"T={temperatures[-1]:.1f} K")

    # Attach callback
    dyn.attach(collect_data, interval=1)

    # Run MD
    dyn.run(steps)

    return energies, temperatures

if __name__ == "__main__":
    # Setup
    atoms = setup_system()
    print(f"Created system with {len(atoms)} atoms")

    # Run MD (set breakpoint on next line)
    energies, temps = run_md(atoms, temperature=300, steps=100)

    # Analyze
    print(f"Average temperature: {np.mean(temps):.1f} K")
    print(f"Average energy: {np.mean(energies):.3f} eV")
```

**Debugging Workflow**:
1. Set breakpoint at `energies, temps = run_md(...)`
2. Run debugger
3. When stopped, inspect `atoms` object
4. Step into `run_md` function
5. Watch `energies` and `temperatures` lists grow
6. Inspect values in Variables pane

---

## PyTorch and GPU Computing

### Installing PyTorch with CUDA Support

#### Check NVIDIA GPU

```bash
# Check if NVIDIA GPU available
nvidia-smi

# Note CUDA version (e.g., CUDA 11.8)
```

#### Install PyTorch

**Method 1: Conda (Recommended)**

```bash
# For CUDA 11.8
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# For CUDA 12.1
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# CPU only
conda install pytorch torchvision torchaudio cpuonly -c pytorch
```

**Method 2: Pip**

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Verifying GPU Setup

Create `test_gpu.py`:

```python
import torch
import numpy as np

def check_gpu():
    """Check GPU availability and information"""
    print("=" * 50)
    print("PyTorch GPU Check")
    print("=" * 50)

    # PyTorch version
    print(f"PyTorch version: {torch.__version__}")

    # CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")

    if cuda_available:
        # CUDA version
        print(f"CUDA version: {torch.version.cuda}")

        # Number of GPUs
        n_gpus = torch.cuda.device_count()
        print(f"Number of GPUs: {n_gpus}")

        # GPU details
        for i in range(n_gpus):
            print(f"\nGPU {i}:")
            print(f"  Name: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")

        # Current GPU
        current_device = torch.cuda.current_device()
        print(f"\nCurrent GPU: {current_device}")

    print("=" * 50)
    return cuda_available

def gpu_benchmark():
    """Simple GPU vs CPU benchmark"""
    if not torch.cuda.is_available():
        print("No GPU available for benchmark")
        return

    print("\nRunning GPU benchmark...")

    # Matrix size
    n = 5000

    # CPU computation
    print(f"Matrix multiplication ({n}x{n}) on CPU...")
    a_cpu = torch.randn(n, n)
    b_cpu = torch.randn(n, n)

    import time
    start = time.time()
    c_cpu = torch.matmul(a_cpu, b_cpu)
    cpu_time = time.time() - start
    print(f"  Time: {cpu_time:.3f} seconds")

    # GPU computation
    print(f"Matrix multiplication ({n}x{n}) on GPU...")
    a_gpu = torch.randn(n, n, device='cuda')
    b_gpu = torch.randn(n, n, device='cuda')

    # Warm up
    _ = torch.matmul(a_gpu, b_gpu)
    torch.cuda.synchronize()

    start = time.time()
    c_gpu = torch.matmul(a_gpu, b_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"  Time: {gpu_time:.3f} seconds")

    print(f"\nSpeedup: {cpu_time/gpu_time:.1f}x")

def example_neural_network():
    """Example neural network training on GPU"""
    import torch.nn as nn
    import torch.optim as optim

    print("\nTraining simple neural network on GPU...")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Define model
    class SimpleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(100, 256)
            self.fc2 = nn.Linear(256, 256)
            self.fc3 = nn.Linear(256, 10)
            self.relu = nn.ReLU()

        def forward(self, x):
            x = self.relu(self.fc1(x))
            x = self.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    # Create model and move to GPU
    model = SimpleNet().to(device)

    # Dummy data
    x = torch.randn(32, 100).to(device)  # batch of 32
    y = torch.randint(0, 10, (32,)).to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters())

    # Training loop
    model.train()
    for epoch in range(10):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

        if epoch % 2 == 0:
            print(f"  Epoch {epoch}: Loss = {loss.item():.4f}")

    print("Training complete!")

if __name__ == "__main__":
    # Check GPU
    has_gpu = check_gpu()

    # Benchmark
    if has_gpu:
        gpu_benchmark()
        example_neural_network()
```

Run:
```bash
python test_gpu.py
```

### Best Practices for GPU Computing

#### 1. Move Data to GPU

```python
# Create tensor on GPU directly
x = torch.randn(100, 100, device='cuda')

# Move existing tensor to GPU
x_cpu = torch.randn(100, 100)
x_gpu = x_cpu.to('cuda')
# or
x_gpu = x_cpu.cuda()

# Move back to CPU
x_back = x_gpu.cpu()
```

#### 2. Use Mixed Precision Training

```python
from torch.cuda.amp import autocast, GradScaler

# Create scaler
scaler = GradScaler()

# Training loop
for batch in data_loader:
    optimizer.zero_grad()

    # Enable autocasting
    with autocast():
        output = model(batch)
        loss = criterion(output, target)

    # Scale loss and backprop
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

#### 3. Clear GPU Memory

```python
# Delete tensors
del x_gpu

# Clear cache
torch.cuda.empty_cache()

# Monitor memory
print(torch.cuda.memory_allocated() / 1e9, "GB allocated")
print(torch.cuda.memory_reserved() / 1e9, "GB reserved")
```

---

## Best Practices

### Environment Management

1. **One environment per project**: Avoid conflicts
2. **Use environment files**: `environment.yml` for reproducibility
3. **Version control environment files**: Commit to git
4. **Regular updates**: Keep packages updated
5. **Clean unused environments**: Save disk space

### Example Workflow

```bash
# Start new project
mkdir my_project
cd my_project

# Create environment
conda create -n my_project python=3.10
conda activate my_project

# Install packages as needed
conda install numpy scipy matplotlib
pip install special-package

# Export environment
conda env export > environment.yml

# Version control
git init
echo "environment.yml" >> .gitignore  # Don't commit (too specific)
git add .
git commit -m "Initial commit"

# Share with collaborators
# They can recreate with:
# conda env create -f environment.yml
```

### Troubleshooting

#### Problem: Conda is slow

```bash
# Use mamba (faster conda)
conda install -n base mamba -c conda-forge

# Use mamba instead of conda
mamba install numpy
mamba create -n myenv python=3.10
```

#### Problem: Package conflicts

```bash
# Create fresh environment
conda create -n clean_env python=3.10

# Install from environment file with pip
conda create -n myenv python=3.10
conda activate myenv
pip install -r requirements.txt
```

#### Problem: Wrong Python version

```bash
# Check Python
which python
python --version

# Make sure environment is activated
conda activate myenv

# Check environment
conda info --envs
```

---

## Summary

### Key Commands Cheat Sheet

```bash
# Environment Management
conda create -n myenv python=3.10
conda activate myenv
conda deactivate
conda env list
conda env remove -n myenv

# Package Management
conda install package
conda install -c conda-forge package
conda update package
conda remove package
conda list

# Environment Export/Import
conda env export > environment.yml
conda env create -f environment.yml

# Cleaning
conda clean --all

# Info
conda info
conda search package
```

### Next Steps

1. Create your first conda environment
2. Install PyTorch and test GPU
3. Set up PyCharm with conda interpreter
4. Practice debugging with provided examples
5. Create environment files for your projects

---

## Additional Resources

- **Conda Documentation**: https://docs.conda.io/
- **PyTorch Tutorials**: https://pytorch.org/tutorials/
- **PyCharm Documentation**: https://www.jetbrains.com/pycharm/learn/
- **CUDA Setup**: https://docs.nvidia.com/cuda/
