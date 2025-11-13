# Case Study: Traditional Force Field Simulation

## Overview

This case study demonstrates molecular dynamics simulation of a Cu-Ni alloy system using traditional empirical potentials (EAM).

## Objectives

1. Build Cu-Ni alloy structure
2. Run MD simulation with EAM potential
3. Analyze structural properties
4. Compute thermodynamic properties
5. Compare with ML force field approach

## System Setup

### Composition
- Cu₀.₇₅Ni₀.₂₅ random solid solution
- FCC lattice
- 4×4×4 supercell (256 atoms)

### Force Field
- EAM (Embedded Atom Method) potential
- Developed by Voter and Chen for Cu-Ni system
- Parameterized from experimental data

## Files

- `01_build_structure.py`: Create alloy structure
- `02_run_lammps.in`: LAMMPS input file
- `03_analyze_results.py`: Post-processing and analysis

## Workflow

### Step 1: Build Structure

```python
# Run structure builder
python 01_build_structure.py
```

This creates:
- `cu_ni_alloy.data`: LAMMPS data file
- `cu_ni_alloy.cif`: Structure file

### Step 2: Run LAMMPS Simulation

```bash
# Serial
lmp -in 02_run_lammps.in

# Parallel (4 cores)
mpirun -np 4 lmp -in 02_run_lammps.in
```

Simulation protocol:
1. Energy minimization
2. Equilibration at 300 K (NVT, 20 ps)
3. Production run (NVT, 100 ps)

### Step 3: Analyze Results

```python
# Run analysis
python 03_analyze_results.py
```

Computes:
- Radial distribution function (RDF)
- Mean squared displacement (MSD)
- Diffusion coefficient
- Energy evolution
- Temperature distribution

## Expected Results

### Radial Distribution Function
- First peak at ~2.5 Å (nearest neighbors)
- Second peak at ~3.6 Å (second shell)
- Cu-Cu, Ni-Ni, and Cu-Ni partial RDFs

### Energetics
- Equilibration energy: ~-3.5 eV/atom
- Small fluctuations in NVT ensemble
- Negative mixing energy (favors mixing)

### Dynamics
- Diffusion coefficient: ~10⁻⁹ cm²/s at 300 K
- Solid-state diffusion (small MSD)

## Advantages of EAM

1. **Fast**: ~100-1000 MD steps per second
2. **Well-tested**: Decades of validation
3. **Reliable**: Good for equilibrium properties
4. **Interpretable**: Clear physical meaning

## Limitations

1. **Fixed parameters**: Cannot adapt to new environments
2. **Transferability**: Limited to training conditions
3. **Accuracy**: ~0.1-1.0 eV/atom errors typical
4. **No reactions**: Bonds cannot break/form (unless ReaxFF)

## Comparison with ML Force Fields

See `../ml_forcefield/` for ML-based simulation of same system.

| Property | EAM | ML Potential |
|----------|-----|--------------|
| Speed | Very fast | Fast |
| Accuracy | Good | Excellent |
| Transferability | Limited | Better |
| Training | Not needed | Required |

## References

1. Voter, A. F., & Chen, S. P. (1987). Accurate interatomic potentials for Ni, Al and Ni₃Al. MRS Online Proceedings Library, 82, 175.

2. Foiles, S. M., Baskes, M. I., & Daw, M. S. (1986). Embedded-atom-method functions for the fcc metals Cu, Ag, Au, Ni, Pd, Pt, and their alloys. Physical Review B, 33(12), 7983.

## Next Steps

1. Run the simulation
2. Analyze results
3. Compare with ML force field case study
4. Explore temperature dependence
5. Study different compositions
