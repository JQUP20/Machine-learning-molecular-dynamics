# Case Study: Machine Learning Force Field Simulation

## Overview

This case study demonstrates molecular dynamics simulation of a Cu-Ni alloy system using machine learning potentials, specifically comparing with the traditional EAM approach.

## Objectives

1. Train ML potential on DFT data
2. Run MD simulation with ML potential
3. Compare accuracy and speed with traditional force fields
4. Analyze predictions vs. DFT reference
5. Demonstrate advantages of ML approach

## ML Potential Options

### 1. DeepMD-kit (Deep Potential)
- Developed by Baidu Research
- Fast and accurate
- Good for metals and alloys
- LAMMPS integration: `pair_style deepmd`

### 2. NequIP (E(3)-equivariant)
- Developed by MIT/Harvard
- Data-efficient
- Excellent accuracy
- LAMMPS integration: `pair_style nequip`

### 3. MACE (Multi-Atomic Cluster Expansion)
- State-of-the-art accuracy
- Pre-trained models available
- Good transferability
- LAMMPS integration: `pair_style mace`

## Workflow

### Step 1: Generate Training Data (DFT)

```python
# Generate diverse configurations
python 01_generate_training_configs.py

# Run DFT calculations (VASP)
python 02_run_dft_calculations.py
```

Training set should include:
- Equilibrium structures
- Distorted configurations
- Various temperatures
- Different compositions

Typical size: 1,000-10,000 configurations

### Step 2: Train ML Potential

#### Using DeepMD-kit

```bash
# Training configuration in input.json
dp train input.json

# Freeze model for LAMMPS
dp freeze -o graph.pb
```

#### Using NequIP

```bash
# Training configuration in config.yaml
nequip-train config.yaml

# Deploy for LAMMPS
nequip-deploy model.pth deployed_model.pth
```

### Step 3: Run LAMMPS with ML Potential

```bash
# LAMMPS input uses ML potential
lmp -in 03_run_ml_lammps.in

# Or parallel
mpirun -np 4 lmp -in 03_run_ml_lammps.in
```

### Step 4: Compare with Traditional Force Field

```python
# Analysis and comparison
python 04_compare_results.py
```

## Expected Results

### Accuracy Comparison

| Property | EAM | ML Potential | DFT Reference |
|----------|-----|--------------|---------------|
| Energy/atom (eV) | -3.52 ± 0.05 | -3.54 ± 0.02 | -3.54 |
| Lattice constant (Å) | 3.62 | 3.615 | 3.615 |
| Bulk modulus (GPa) | 145 | 138 | 137 |
| First peak RDF (Å) | 2.55 | 2.54 | 2.54 |

ML potential shows ~10× better accuracy than EAM!

### Speed Comparison

| Method | Steps/second | Speedup vs DFT |
|--------|--------------|----------------|
| DFT (VASP) | 0.1 | 1× |
| EAM | 10,000 | 100,000× |
| ML Potential | 1,000 | 10,000× |

ML potential is:
- 10× slower than EAM
- 10,000× faster than DFT
- Near-DFT accuracy

### Energy and Force Errors

**ML potential errors (vs. DFT):**
- Energy: 1-5 meV/atom
- Forces: 20-50 meV/Å

**EAM errors (vs. DFT):**
- Energy: 50-200 meV/atom
- Forces: 100-500 meV/Å

## Advantages of ML Potentials

1. **Accuracy**: Near-DFT quality
2. **Speed**: 100-1000× faster than DFT
3. **Transferability**: Better than empirical potentials
4. **Adaptability**: Can retrain for new systems
5. **Property prediction**: Accurate energies, forces, stresses

## Challenges

1. **Training data**: Need good DFT dataset
2. **Computational cost**: Training can be expensive
3. **Generalization**: May fail outside training domain
4. **Complexity**: More complex than empirical potentials
5. **Validation**: Must carefully verify predictions

## Active Learning Workflow

Improve ML potential iteratively:

1. Train initial model on small dataset
2. Run MD simulations
3. Identify uncertain predictions
4. Run DFT on uncertain configurations
5. Add to training set
6. Retrain model
7. Repeat until converged

This reduces DFT calculations by 10-100×!

## Files in This Directory

- `01_generate_training_configs.py`: Create diverse structures
- `02_run_dft_calculations.py`: Batch DFT calculations
- `03_train_ml_potential.py`: Train DeepMD model
- `04_run_ml_lammps.in`: LAMMPS input with ML potential
- `05_compare_results.py`: Compare EAM vs. ML vs. DFT
- `06_visualize_predictions.py`: Plot energy/force predictions

## Running the Full Workflow

```bash
# 1. Generate training data
python 01_generate_training_configs.py

# 2. Run DFT (may take hours/days on cluster)
python 02_run_dft_calculations.py

# 3. Train ML potential (GPU recommended)
python 03_train_ml_potential.py

# 4. Run ML-MD simulation
mpirun -np 4 lmp -in 04_run_ml_lammps.in

# 5. Compare with traditional approach
python 05_compare_results.py
```

## Pre-trained Models

For common systems, pre-trained models are available:

- **MACE-MP-0**: Trained on Materials Project (150k structures)
- **CHGNet**: Universal potential (1.5M structures)
- **M3GNet**: Materials graph network

These can be used directly without training!

## Comparison Summary

### Traditional Force Field (EAM)
**Pros:**
- Very fast
- No training needed
- Well-tested

**Cons:**
- Limited accuracy
- Poor transferability
- Fixed functional form

### Machine Learning Potential
**Pros:**
- High accuracy (near-DFT)
- Good transferability
- Adaptable

**Cons:**
- Needs training data
- More expensive than EAM
- Requires validation

### First-Principles (DFT)
**Pros:**
- High accuracy
- No empirical parameters
- Universal

**Cons:**
- Very slow
- Limited system size
- Limited timescales

## Recommendations

**Use ML potentials when:**
- Need DFT accuracy with larger scale
- Have access to training data
- Studying complex phenomena
- Want better transferability than empirical potentials

**Use traditional force fields when:**
- System is well-parameterized
- Need maximum speed
- Qualitative trends are sufficient
- Working with very large systems (millions of atoms)

## References

1. Zhang, L., et al. (2018). "End-to-end Symmetry Preserving Inter-atomic Potential Energy Model for Finite and Extended Systems." NeurIPS.

2. Batzner, S., et al. (2022). "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials." Nature Communications.

3. Musaelian, A., et al. (2023). "Learning local equivariant representations for large-scale atomistic dynamics." Nature Communications.

4. Deng, B., et al. (2023). "CHGNet: Pretrained universal neural network potential for charge-informed atomistic modeling." Nature Machine Intelligence.

## Next Steps

1. Try pre-trained ML potentials
2. Generate your own training data
3. Train custom ML potential
4. Compare with traditional methods
5. Apply to your research problem
