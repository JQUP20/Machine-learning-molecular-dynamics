# LAMMPS Basics Tutorial

## Table of Contents

1. [Introduction to LAMMPS](#introduction-to-lammps)
2. [Installation](#installation)
3. [Input File Structure](#input-file-structure)
4. [Domain Decomposition](#domain-decomposition)
5. [Running LAMMPS](#running-lammps)
6. [Example Simulations](#example-simulations)

---

## Introduction to LAMMPS

### What is LAMMPS?

**LAMMPS** (Large-scale Atomic/Molecular Massively Parallel Simulator) is a classical molecular dynamics code for:
- Materials modeling
- Soft matter simulations
- Coarse-grained systems
- Mesoscale problems

### Key Features

- **Highly Parallel**: Scales to millions of processors
- **Flexible**: Supports many force fields and particle types
- **Extensible**: Easy to add new features
- **Well-Documented**: Extensive manual and examples
- **Free**: Open-source (GPL license)

### Development History

- **1995**: Started at Sandia National Laboratories
- **2000s**: Continuous development and improvement
- **2010s**: GPU acceleration, ML potential support
- **2020s**: Enhanced ML integration, modernization

### Why LAMMPS?

| Feature | LAMMPS | Other MD Codes |
|---------|--------|----------------|
| **Scalability** | Excellent | Varies |
| **Force Fields** | Extensive | Limited |
| **ML Potentials** | Full support | Limited |
| **Community** | Large, active | Smaller |
| **Cost** | Free | Often commercial |

---

## Installation

### Pre-compiled Binaries

```bash
# Ubuntu/Debian
sudo apt-get install lammps

# Conda (recommended for users)
conda install -c conda-forge lammps

# Check installation
lmp -help
```

### Compile from Source

```bash
# Download
git clone -b stable https://github.com/lammps/lammps.git lammps
cd lammps

# Create build directory
mkdir build
cd build

# Configure with CMake
cmake ../cmake \
  -DCMAKE_INSTALL_PREFIX=$HOME/.local \
  -DBUILD_MPI=yes \
  -DPKG_MOLECULE=yes \
  -DPKG_MANYBODY=yes \
  -DPKG_KSPACE=yes \
  -DPKG_PYTHON=yes \
  -DPKG_ML-SNAP=yes \
  -DPKG_ML-PACE=yes

# Compile
make -j 4

# Install
make install

# Test
lmp -help
```

### Verify Installation

```bash
# Check version
lmp -help | grep Version

# Check available packages
lmp -help | grep -A 100 "Installed packages"

# Run test
cd ../examples/melt
lmp -in in.melt
```

---

## Input File Structure

### Basic Structure

LAMMPS input files consist of commands that:
1. Initialize the simulation
2. Define the system
3. Setup the force field
4. Run the simulation
5. Output results

### Example Input File

```lammps
# Copper FCC MD simulation

# 1. Initialization
units           metal
atom_style      atomic
dimension       3
boundary        p p p

# 2. Atom Definition
lattice         fcc 3.615
region          box block 0 10 0 10 0 10
create_box      1 box
create_atoms    1 box

# 3. Force Field
pair_style      eam
pair_coeff      * * Cu_u3.eam

# 4. Settings
mass            1 63.546

# 5. Compute and Output
compute         ke all ke/atom
compute         pe all pe/atom

thermo          100
thermo_style    custom step temp pe ke etotal press vol

dump            1 all custom 100 dump.lammpstrj id type x y z

# 6. Run
velocity        all create 300.0 12345
fix             1 all nvt temp 300.0 300.0 0.1
timestep        0.001
run             10000
```

### Command Categories

#### 1. Initialization Commands

```lammps
# Units (metal: eV, Å, ps, K)
units           metal
# or: real, lj, si, cgs, electron, micro, nano

# Atom style
atom_style      atomic
# or: charge, molecular, full, bond, angle, etc.

# Boundary conditions
boundary        p p p  # periodic in all directions
# or: f (fixed), s (shrink-wrapped), m (shrink-wrapped with minimum)

# Dimension
dimension       3  # or 2 for 2D
```

#### 2. Atom Definition

```lammps
# Method 1: Lattice
lattice         fcc 3.615 orient x 1 0 0 orient y 0 1 0 orient z 0 0 1
region          box block 0 10 0 10 0 10
create_box      1 box
create_atoms    1 box

# Method 2: Read data file
read_data       data.lammps

# Method 3: Read restart file
read_restart    restart.*.lammps
```

#### 3. Force Field

```lammps
# Pair potentials
pair_style      eam/alloy
pair_coeff      * * CuNi.eam.alloy Cu Ni

# Or Lennard-Jones
pair_style      lj/cut 2.5
pair_coeff      1 1 1.0 1.0 2.5

# Or Tersoff
pair_style      tersoff
pair_coeff      * * SiC.tersoff Si C

# Modify pair settings
pair_modify     shift yes mix arithmetic

# Neighbor list
neighbor        0.3 bin
neigh_modify    every 1 delay 0 check yes
```

#### 4. Groups and Regions

```lammps
# Define region
region          hot block 0 5 INF INF INF INF

# Define group
group           mobile type 1
group           hot region hot
group           boundary subtract all mobile

# Group operations
group           alloy union type1 type2
```

#### 5. Fixes (Time Integration, Constraints)

```lammps
# NVE (constant energy)
fix             1 all nve

# NVT (constant temperature)
fix             1 all nvt temp 300.0 300.0 0.1

# NPT (constant pressure and temperature)
fix             1 all npt temp 300.0 300.0 0.1 iso 0.0 0.0 1.0

# Langevin dynamics
fix             1 all langevin 300.0 300.0 0.1 12345

# Deformation
fix             1 all deform 1 x scale 1.1 remap x
```

#### 6. Computes (Property Calculations)

```lammps
# Temperature
compute         T all temp

# Potential energy per atom
compute         pe all pe/atom

# Kinetic energy
compute         ke all ke

# Stress
compute         stress all stress/atom NULL

# RDF
compute         rdf all rdf 100 1 1

# Mean squared displacement
compute         msd all msd
```

#### 7. Output

```lammps
# Thermodynamic output
thermo          100
thermo_style    custom step temp pe ke etotal press vol lx ly lz

# Dump trajectory
dump            1 all custom 100 dump.lammpstrj id type x y z vx vy vz
dump_modify     1 sort id

# Dump image
dump            2 all image 1000 image.*.jpg type type &
                axes yes 0.8 0.02 view 60 30
dump_modify     2 pad 5

# Restart files
restart         10000 restart.*.lammps

# Custom output
fix             out all ave/time 100 1 100 c_T c_pe file output.dat
```

#### 8. Run Commands

```lammps
# Set timestep
timestep        0.001  # 1 fs in metal units

# Run for N steps
run             100000

# Run until condition
run             100000 upto

# Minimize energy
minimize        1.0e-4 1.0e-6 1000 10000
# minimize etol ftol maxiter maxeval
```

---

## Domain Decomposition

### Parallel Computing in LAMMPS

LAMMPS uses **spatial domain decomposition** for parallelization:
- Simulation box divided into sub-domains
- Each processor owns one sub-domain
- Processors communicate atom data at boundaries

### How Domain Decomposition Works

```
Original Box           Decomposed (4 processors)
┌──────────┐          ┌─────┬─────┐
│          │          │  P0 │ P1  │
│          │    →     ├─────┼─────┤
│          │          │  P2 │ P3  │
└──────────┘          └─────┴─────┘
```

### Decomposition Strategies

```lammps
# Let LAMMPS decide (usually optimal)
# No command needed, automatic

# Force specific decomposition
processors      4 2 1  # 4 in x, 2 in y, 1 in z
# Total = 4 × 2 × 1 = 8 processors

# Load balancing
balance         1.0 shift xyz 10 1.0
# or
fix             bal all balance 1000 1.0 shift xyz
```

### Communication Patterns

**Ghost atoms**: Atoms near sub-domain boundaries
- Owned by one processor
- Communicated to neighbors as "ghost" atoms
- Updated each timestep

**Cutoff distance**: Determines ghost atom region
- Typically pair potential cutoff + skin distance
- Larger cutoff = more communication

### Optimizing Parallel Performance

#### 1. Processor Grid

```bash
# Good: Balanced decomposition
mpirun -np 8 lmp -in in.script -var procs "2 2 2"

# Bad: Unbalanced decomposition
mpirun -np 8 lmp -in in.script -var procs "8 1 1"
```

**Rule of thumb**: Keep sub-domains as cubic as possible

#### 2. Load Balancing

```lammps
# Dynamic load balancing
fix             bal all balance 1000 1.0 shift xyz

# For non-uniform systems
fix             bal all balance 1000 1.0 rcb
```

#### 3. Communication Efficiency

```lammps
# Increase communication efficiency
comm_modify     mode single cutoff 2.5 vel yes

# Use binning for neighbor lists
neighbor        1.0 bin
neigh_modify    every 1 delay 5 check yes
```

### Scaling Example

Typical scaling for well-balanced system:

| Processors | Atoms/Processor | Speed (steps/s) | Efficiency |
|------------|-----------------|-----------------|------------|
| 1 | 10,000 | 100 | 100% |
| 4 | 2,500 | 380 | 95% |
| 16 | 625 | 1,400 | 88% |
| 64 | 156 | 4,800 | 75% |

---

## Running LAMMPS

### Serial Execution

```bash
# Basic run
lmp -in in.script

# With screen output
lmp -in in.script -log log.lammps -screen output.txt

# With variables
lmp -in in.script -var temp 300 -var press 0
```

### Parallel Execution (MPI)

```bash
# Run on 4 processors
mpirun -np 4 lmp -in in.script

# Run on multiple nodes (HPC)
mpirun -np 64 -npernode 16 lmp -in in.script

# With specific decomposition
mpirun -np 8 lmp -in in.script -var px 2 -var py 2 -var pz 2
```

### GPU Acceleration

```bash
# With GPU package
mpirun -np 4 lmp -in in.script -sf gpu -pk gpu 1

# With KOKKOS
mpirun -np 4 lmp -k on g 1 -sf kk -in in.script
```

### Job Submission (SLURM)

```bash
#!/bin/bash
#SBATCH --job-name=lammps_md
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=24
#SBATCH --time=24:00:00
#SBATCH --output=lammps_%j.out

module load lammps

mpirun lmp -in in.script
```

---

## Example Simulations

### Example 1: Copper Melting

See `examples/01_cu_melt.in`

### Example 2: NaCl Crystal

See `examples/02_nacl_crystal.in`

### Example 3: Lennard-Jones Liquid

See `examples/03_lj_liquid.in`

### Example 4: Alloy Simulation

See `examples/04_cu_ni_alloy.in`

---

## Common Input File Patterns

### Pattern 1: Energy Minimization

```lammps
# Read structure
read_data       structure.data

# Define force field
pair_style      eam/alloy
pair_coeff      * * potential.eam.alloy Cu

# Minimize
minimize        1.0e-4 1.0e-6 1000 10000

# Write result
write_data      minimized.data
```

### Pattern 2: Heating and Equilibration

```lammps
# Initialize
read_data       structure.data
pair_style      eam/alloy
pair_coeff      * * potential.eam.alloy Cu

# Heat from 0 to 300 K
velocity        all create 0.1 12345
fix             1 all nvt temp 0.1 300.0 0.1
run             10000
unfix           1

# Equilibrate at 300 K
fix             1 all nvt temp 300.0 300.0 0.1
run             50000
```

### Pattern 3: Production Run

```lammps
# After equilibration...

# Production NVT
reset_timestep  0
fix             1 all nvt temp 300.0 300.0 0.1

# Enhanced output
dump            1 all custom 100 prod.lammpstrj id type x y z
thermo          100

# Compute properties
compute         msd all msd
compute         rdf all rdf 100

fix             msd_out all ave/time 100 1 100 c_msd[*] file msd.dat

run             1000000
```

---

## Troubleshooting

### Common Errors

**Error: "Lost atoms"**
```
Solution:
- Reduce timestep
- Check for overlapping atoms
- Ensure proper minimization
```

**Error: "Bond atoms missing"**
```
Solution:
- Check atom IDs in data file
- Ensure molecule info is correct
- Use correct atom_style
```

**Error: "Out of range atoms"**
```
Solution:
- Check simulation box size
- Verify boundary conditions
- Ensure atoms are inside box
```

### Performance Issues

**Slow performance:**
```lammps
# Check neighbor list
neigh_modify    every 1 delay 5 check yes

# Optimize communication
comm_modify     mode single cutoff 2.5

# Balance load
fix             bal all balance 1000 1.0 shift xyz
```

---

## Best Practices

1. **Always minimize first**: Avoid high forces
2. **Equilibrate before production**: Let system relax
3. **Check energy conservation**: For NVE runs
4. **Use appropriate timestep**: Typically 0.001-0.002 for metals
5. **Save restart files**: For continuation
6. **Monitor output**: Check for anomalies
7. **Use version control**: Track input file changes

---

## Resources

- **LAMMPS Documentation**: https://docs.lammps.org/
- **Examples**: https://github.com/lammps/lammps/tree/master/examples
- **Forum**: https://matsci.org/lammps
- **Workshops**: https://www.lammps.org/workshops.html

---

## Summary

LAMMPS is a powerful, flexible MD code with:
- Excellent parallel scaling
- Extensive force field support
- ML potential integration
- Active development and community

**Next Steps**:
1. Run example simulations
2. Try different force fields
3. Analyze trajectories
4. Explore advanced features
