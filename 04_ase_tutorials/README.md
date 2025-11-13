# ASE (Atomic Simulation Environment) Tutorial

## Table of Contents

1. [Introduction to ASE](#introduction-to-ase)
2. [Installation](#installation)
3. [Basic Concepts](#basic-concepts)
4. [Building Structures](#building-structures)
5. [File I/O](#file-io)
6. [Calculators](#calculators)
7. [Optimization and MD](#optimization-and-md)
8. [Integration with VASP](#integration-with-vasp)
9. [Advanced Examples](#advanced-examples)

---

## Introduction to ASE

### What is ASE?

**ASE (Atomic Simulation Environment)** is a Python library for working with atoms in simulations.

**Key Features**:
- Build atomic structures programmatically
- Read/write various file formats (CIF, POSCAR, XYZ, etc.)
- Interface with quantum chemistry codes (VASP, GPAW, Quantum ESPRESSO)
- Run structure optimization and molecular dynamics
- Analyze trajectories and properties

**Why ASE?**:
- Pythonic and easy to use
- Well-documented and maintained
- Extensive format support
- Calculator-agnostic design
- Active community

---

## Installation

```bash
# With conda (recommended)
conda install -c conda-forge ase

# With pip
pip install ase

# With visualization tools
conda install -c conda-forge ase ase-gui

# Verify installation
python -c "import ase; print(ase.__version__)"
```

---

## Basic Concepts

### The `Atoms` Object

The fundamental object in ASE is `Atoms`, which represents a collection of atoms.

```python
from ase import Atoms
import numpy as np

# Create atoms object
atoms = Atoms('H2O',
              positions=[[0, 0, 0],
                        [0, 0, 1],
                        [0, 1, 0]])

# Key attributes
print(atoms.get_chemical_symbols())  # ['H', 'H', 'O']
print(atoms.get_positions())         # Array of positions
print(atoms.get_atomic_numbers())    # [1, 1, 8]
print(len(atoms))                    # 3

# Modify atoms
atoms.set_positions(new_positions)
atoms.set_cell([10, 10, 10])  # Set unit cell
atoms.set_pbc([True, True, True])  # Periodic boundary conditions
```

### Key Attributes and Methods

```python
# Geometry
atoms.get_positions()      # Atomic positions
atoms.get_cell()          # Unit cell
atoms.get_pbc()           # Periodic boundary conditions
atoms.get_volume()        # Cell volume
atoms.get_distances(0, 1) # Distance between atoms

# Atomic properties
atoms.get_chemical_symbols()
atoms.get_atomic_numbers()
atoms.get_masses()

# Modification
atoms.set_positions(positions)
atoms.set_cell(cell)
atoms.set_pbc(pbc)
atoms.set_calculator(calc)

# Manipulation
atoms.rotate(angle, 'z')   # Rotate
atoms.translate([1, 0, 0]) # Translate
atoms.center()             # Center in cell
atoms.repeat((2, 2, 2))    # Create supercell
```

---

## Building Structures

### Method 1: Manual Construction

```python
from ase import Atoms

# Simple molecule
h2o = Atoms('H2O',
            positions=[[0.0, 0.0, 0.0],
                      [0.0, 0.0, 1.0],
                      [0.0, 1.0, 0.0]])

# With cell and periodic boundaries
atoms = Atoms('Cu',
              positions=[[0, 0, 0]],
              cell=[3.6, 3.6, 3.6],
              pbc=True)
```

### Method 2: Crystal Lattices

```python
from ase.build import bulk, fcc111, molecule

# Bulk crystals
cu_fcc = bulk('Cu', 'fcc', a=3.6)
si_diamond = bulk('Si', 'diamond', a=5.43)
nacl = bulk('NaCl', 'rocksalt', a=5.64)

# Supercells
cu_supercell = cu_fcc.repeat((4, 4, 4))
print(f"Supercell has {len(cu_supercell)} atoms")

# Surfaces
slab = fcc111('Cu', size=(4, 4, 3), a=3.6, vacuum=10.0)
```

### Method 3: Molecules from Database

```python
from ase.build import molecule

# Common molecules
h2o = molecule('H2O')
ch4 = molecule('CH4')
benzene = molecule('C6H6')
co2 = molecule('CO2')

# Center in box
h2o.center(vacuum=5.0)
```

### Method 4: From Lattice Parameters

```python
from ase import Atoms
from ase.build import bulk
import numpy as np

def create_fcc_lattice(element, a, size=(1, 1, 1)):
    """Create FCC lattice with given lattice constant"""
    atoms = bulk(element, 'fcc', a=a)
    atoms = atoms.repeat(size)
    return atoms

def create_hcp_lattice(element, a, c, size=(1, 1, 1)):
    """Create HCP lattice"""
    atoms = bulk(element, 'hcp', a=a, c=c)
    atoms = atoms.repeat(size)
    return atoms

# Examples
al_fcc = create_fcc_lattice('Al', a=4.05, size=(3, 3, 3))
mg_hcp = create_hcp_lattice('Mg', a=3.21, c=5.21, size=(3, 3, 3))
```

---

## File I/O

### Reading Structures

ASE supports many file formats:

```python
from ase.io import read, write

# Read single structure
atoms = read('structure.cif')
atoms = read('POSCAR')  # VASP
atoms = read('structure.xyz')
atoms = read('geometry.in')  # FHI-aims

# Read trajectory (multiple structures)
traj = read('trajectory.xyz', index=':')  # All frames
traj = read('trajectory.xyz', index=-1)   # Last frame
traj = read('trajectory.xyz', index='0:10:2')  # Frames 0-10, step 2

# Read specific format
atoms = read('structure.dat', format='vasp')
```

### Writing Structures

```python
from ase.io import write

# Write single structure
write('output.cif', atoms)
write('POSCAR', atoms)  # VASP
write('output.xyz', atoms)

# Write with format specification
write('output.dat', atoms, format='vasp')

# Write trajectory
write('trajectory.xyz', list_of_atoms)

# Append to trajectory
write('trajectory.xyz', atoms, append=True)

# Write with options
write('POSCAR', atoms, vasp5=True, direct=True)
```

### Supported Formats

| Format | Extension | Read | Write | Description |
|--------|-----------|------|-------|-------------|
| CIF | .cif | ✓ | ✓ | Crystallographic Information File |
| VASP | POSCAR, CONTCAR | ✓ | ✓ | VASP structure |
| XYZ | .xyz | ✓ | ✓ | Simple Cartesian format |
| PDB | .pdb | ✓ | ✓ | Protein Data Bank |
| JSON | .json | ✓ | ✓ | ASE JSON format |
| Gaussian | .com, .log | ✓ | ✓ | Gaussian input/output |
| Quantum ESPRESSO | .in, .out | ✓ | ✓ | QE input/output |

---

## Calculators

ASE uses "calculators" to compute energies and forces. Calculators interface with various quantum chemistry codes.

### EMT Calculator (Built-in, for testing)

```python
from ase.calculators.emt import EMT
from ase.build import bulk

# Create structure
atoms = bulk('Cu', 'fcc', a=3.6).repeat((2, 2, 2))

# Attach calculator
atoms.calc = EMT()

# Calculate properties
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress()

print(f"Energy: {energy:.3f} eV")
print(f"Forces shape: {forces.shape}")
```

### VASP Calculator

```python
from ase.calculators.vasp import Vasp

# Create VASP calculator
calc = Vasp(
    xc='PBE',           # Exchange-correlation functional
    encut=400,          # Plane-wave cutoff (eV)
    kpts=(4, 4, 4),     # k-point mesh
    ismear=1,           # Smearing method
    sigma=0.2,          # Smearing width
    algo='Fast',        # Algorithm
    ediff=1e-5,         # Electronic convergence
    nsw=0,              # Ionic steps (0 = single point)
    ibrion=-1,          # No ionic relaxation
    lwave=False,        # Don't write WAVECAR
    lcharg=False,       # Don't write CHGCAR
)

# Attach to atoms
atoms.calc = calc

# Calculate (runs VASP)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```

### GPAW Calculator (DFT in Python)

```python
from gpaw import GPAW, PW

# Create GPAW calculator
calc = GPAW(
    mode=PW(400),       # Plane-wave mode, 400 eV cutoff
    xc='PBE',
    kpts=(4, 4, 4),
    txt='gpaw.txt'
)

atoms.calc = calc
energy = atoms.get_potential_energy()
```

---

## Optimization and MD

### Structure Optimization

```python
from ase.optimize import BFGS, LBFGS, FIRE
from ase.build import bulk
from ase.calculators.emt import EMT

# Create structure (slightly distorted)
atoms = bulk('Cu', 'fcc', a=3.6).repeat((2, 2, 2))
atoms.rattle(stdev=0.1)  # Add random displacements

# Attach calculator
atoms.calc = EMT()

# Optimize with BFGS
opt = BFGS(atoms, trajectory='opt.traj', logfile='opt.log')
opt.run(fmax=0.01)  # Run until forces < 0.01 eV/Å

print(f"Optimized energy: {atoms.get_potential_energy():.3f} eV")
```

### Molecular Dynamics

```python
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from ase.md import MDLogger
from ase import units
from ase.io import Trajectory

# Setup system
atoms = bulk('Cu', 'fcc', a=3.6).repeat((3, 3, 3))
atoms.calc = EMT()

# Set initial temperature
MaxwellBoltzmannDistribution(atoms, temperature_K=300)

# Create MD object
dyn = VelocityVerlet(atoms, timestep=1.0 * units.fs)

# Attach trajectory writer
traj = Trajectory('md.traj', 'w', atoms)
dyn.attach(traj.write, interval=10)

# Attach logger
logger = MDLogger(dyn, atoms, 'md.log', header=True, mode='w')
dyn.attach(logger, interval=10)

# Run MD
dyn.run(steps=1000)

print("MD simulation complete!")
```

---

## Integration with VASP

### Example: Single Point Energy Calculation

See `examples/vasp_single_point.py` for complete example.

### Example: Structure Relaxation

See `examples/vasp_relaxation.py` for complete example.

### Example: Band Structure Calculation

See `examples/vasp_bands.py` for complete example.

---

## Advanced Examples

### Creating Alloys

```python
import numpy as np
from ase.build import bulk

def create_random_alloy(elements, composition, lattice='fcc', a=3.6, size=(4, 4, 4)):
    """
    Create random alloy

    Args:
        elements: List of element symbols
        composition: List of fractions (should sum to 1)
        lattice: Crystal structure
        a: Lattice constant
        size: Supercell size
    """
    # Create base lattice
    atoms = bulk(elements[0], lattice, a=a)
    atoms = atoms.repeat(size)

    # Randomly assign elements
    n_atoms = len(atoms)
    symbols = []

    for i, elem in enumerate(elements):
        n_elem = int(composition[i] * n_atoms)
        symbols.extend([elem] * n_elem)

    # Fill remaining with first element
    while len(symbols) < n_atoms:
        symbols.append(elements[0])

    # Randomize
    np.random.shuffle(symbols)
    atoms.set_chemical_symbols(symbols)

    return atoms

# Create Cu-Ni alloy (50-50)
alloy = create_random_alloy(['Cu', 'Ni'], [0.5, 0.5], size=(4, 4, 4))
```

### Creating Surfaces with Adsorbates

```python
from ase.build import fcc111, add_adsorbate

# Create surface
slab = fcc111('Cu', size=(4, 4, 3), a=3.6, vacuum=10.0)

# Add adsorbate (CO molecule)
from ase.build import molecule
co = molecule('CO')
add_adsorbate(slab, co, height=2.0, position='fcc')
```

### Creating Nanoparticles

```python
from ase.cluster import FaceCenteredCubic

# Create nanoparticle
surfaces = [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
layers = [3, 4, 3]
nanoparticle = FaceCenteredCubic('Cu', surfaces, layers, latticeconstant=3.6)

print(f"Nanoparticle has {len(nanoparticle)} atoms")
```

---

## Summary

ASE is a powerful tool for:
- Building atomic structures programmatically
- Converting between file formats
- Interfacing with quantum chemistry codes
- Running simulations and analysis

### Next Steps

1. Try the example scripts in `examples/`
2. Build your own structures
3. Practice file format conversions
4. Set up VASP integration
5. Explore the ASE documentation

---

## Resources

- **Official Documentation**: https://wiki.fysik.dtu.dk/ase/
- **Tutorials**: https://wiki.fysik.dtu.dk/ase/tutorials/tutorials.html
- **Database**: https://cmr.fysik.dtu.dk/
