# VASP Tutorial and Automation

## Introduction to VASP

**VASP** (Vienna Ab initio Simulation Package) is a leading DFT code for:
- Electronic structure calculations
- Total energy calculations
- Geometry optimization
- Molecular dynamics
- Materials properties

**Note**: VASP requires a license. This tutorial assumes you have access.

## Key Input Files

### 1. POSCAR - Structure
```
Cu FCC
3.615
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Cu
1
Direct
0.0 0.0 0.0
```

### 2. INCAR - Calculation Parameters
```
# Basic settings
SYSTEM = Cu bulk
PREC = Accurate
ENCUT = 400
EDIFF = 1E-5
ISMEAR = 1
SIGMA = 0.2

# Electronic minimization
ALGO = Fast
NELM = 100

# Ionic relaxation
NSW = 100
IBRION = 2
ISIF = 3
EDIFFG = -0.01
```

### 3. KPOINTS - k-point mesh
```
Automatic mesh
0
Monkhorst-Pack
8 8 8
0 0 0
```

### 4. POTCAR - Pseudopotentials
```bash
# Concatenate PAW potentials
cat ~/vasp_potentials/PAW_PBE/Cu/POTCAR > POTCAR
```

## Quick Start with ASE

```python
from ase.build import bulk
from ase.calculators.vasp import Vasp
from ase.io import write

# Create structure
atoms = bulk('Cu', 'fcc', a=3.6)

# Setup VASP calculator
calc = Vasp(
    xc='PBE',
    encut=400,
    kpts=(8, 8, 8),
    ismear=1,
    sigma=0.2,
    ediff=1e-5,
    ibrion=2,
    nsw=100,
    isif=3
)

atoms.calc = calc

# Run calculation
energy = atoms.get_potential_energy()
forces = atoms.get_forces()

print(f"Energy: {energy:.3f} eV")
```

## VASPKIT for Workflow Automation

**VASPKIT** is a pre- and post-processing tool for VASP.

### Installation
```bash
# Download from https://vaspkit.com
wget https://vaspkit.com/download/vaspkit.1.3.5.linux.x64.tar.gz
tar -xzf vaspkit.1.3.5.linux.x64.tar.gz
export PATH=$PATH:/path/to/vaspkit
```

### Common Tasks

```bash
# Generate KPOINTS
vaspkit
# Select: 1 (KPOINTS), then specify density

# Analyze band structure
vaspkit
# Select: 2 (Band), then options

# Calculate DOS
vaspkit
# Select: 11 (DOS)
```

## Python Automation Example

See `automation/vasp_workflow.py` for complete automation script.

## Resources

- **VASP Wiki**: https://www.vasp.at/wiki/
- **VASPKIT**: https://vaspkit.com/
- **ASE-VASP**: https://wiki.fysik.dtu.dk/ase/ase/calculators/vasp.html
