# AI4Science: Machine Learning Molecular Dynamics

A comprehensive course on AI for Science with focus on molecular dynamics simulations, combining traditional computational chemistry methods with modern machine learning approaches.

## Course Overview

This repository contains theoretical materials, practical tutorials, and case studies covering:

- **AI4Science Paradigms**: From big data to AI-driven scientific discovery
- **Molecular Dynamics Fundamentals**: Classical and quantum approaches
- **Machine Learning Force Fields**: Modern ML methods for molecular simulation
- **Practical Tools**: LAMMPS, VASP, ASE, and Python-based workflows

## Repository Structure

```
├── 01_theory/                          # Theoretical foundations
│   ├── 01_four_paradigms/             # Scientific research paradigms
│   ├── 02_ai4science_overview/        # AI4Science applications
│   ├── 03_molecular_dynamics/         # MD and quantum chemistry basics
│   ├── 04_graph_neural_networks/      # Graph neural networks and MPNN
│   └── 05_equivariant_models/         # Equivariant neural networks
├── 02_linux_basics/                    # Linux and HPC fundamentals
├── 03_python_environment/              # Python, Anaconda, PyTorch setup
├── 04_ase_tutorials/                   # Atomic Simulation Environment
├── 05_lammps_tutorials/                # LAMMPS molecular dynamics
│   ├── basics/                        # Introduction and input files
│   ├── analysis/                      # RDF, diffusion, visualization
│   └── ml_potentials/                 # Machine learning force fields
├── 06_vasp_tutorials/                  # VASP quantum chemistry
├── 07_case_studies/                    # Comparative case studies
│   ├── traditional_forcefield/        # Classical force field approach
│   └── ml_forcefield/                 # Machine learning approach
├── 08_gnn_tutorials/                   # Graph neural network tutorials
│   ├── 01_schnet/                     # SchNet: Continuous-filter CNN
│   ├── 02_painn/                      # PaiNN: Equivariant message passing
│   ├── 03_nequip/                     # NequIP: E(3)-equivariant networks
│   ├── 04_mace/                       # MACE: Multi-body equivariant
│   └── 05_allegro/                    # Allegro: Strictly local potentials
├── scripts/                            # Utility and automation scripts
├── data/                               # Example structures and datasets
└── visualization/                      # Analysis and plotting tools
```

## Quick Start

### 1. Environment Setup

```bash
# Create conda environment
conda create -n ai4science python=3.10
conda activate ai4science

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Example Simulations

```bash
# Traditional force field with LAMMPS
cd 07_case_studies/traditional_forcefield
python run_simulation.py

# Machine learning force field
cd ../ml_forcefield
python run_ml_simulation.py
```

### 3. Analyze Results

```bash
# Generate visualizations
cd ../../visualization
python analyze_trajectories.py
python plot_results.py
```

## Course Modules

### Theory Modules

1. **Four Paradigms of Scientific Research** (`01_theory/01_four_paradigms/`)
   - Empirical, theoretical, computational, and data-driven science
   - AI4Science revolution: DeepMind, Microsoft Research, Meta FAIR

2. **Molecular Dynamics Fundamentals** (`01_theory/03_molecular_dynamics/`)
   - Classical MD and quantum chemistry methods
   - DFT functionals and basis sets
   - Force fields: empirical vs. first-principles vs. machine learning

3. **Graph Neural Networks** (`01_theory/04_graph_neural_networks/`)
   - Message passing neural networks (MPNN)
   - Invariant GNNs: SchNet, DimeNet++, CGCNN
   - Continuous-filter convolutions and directional message passing
   - Spherical harmonics and angular information

4. **Equivariant Neural Networks** (`01_theory/05_equivariant_models/`)
   - Equivariance vs. invariance
   - Group theory fundamentals for ML
   - Irreducible representations and E(3) equivariance
   - Equivariant models: PaiNN, NequIP, MACE, Allegro

### Practical Modules

3. **Linux & HPC Basics** (`02_linux_basics/`)
   - Essential commands: ls, cd, cp, mv, cat, vim
   - HPC cluster usage and job submission

4. **Python Environment** (`03_python_environment/`)
   - Anaconda virtual environments
   - PyCharm IDE and debugging
   - PyTorch GPU training

5. **ASE - Atomic Simulation Environment** (`04_ase_tutorials/`)
   - Structure building and manipulation
   - CIF file generation
   - Integration with VASP and GPAW

6. **LAMMPS** (`05_lammps_tutorials/`)
   - Input file syntax and best practices
   - Domain decomposition for parallel computing
   - Trajectory analysis: RDF, MSD, diffusion coefficients
   - ML potential integration

7. **VASP** (`06_vasp_tutorials/`)
   - DFT calculations with VASP
   - VASPKIT for workflow automation
   - Python-based job submission and analysis

### Case Studies

8. **Alloy System Simulations** (`07_case_studies/`)
   - Traditional force fields (EAM, MEAM)
   - Machine learning potentials (DeepMD, NequIP, MACE)
   - Comparative analysis and visualization

### Machine Learning Modules

9. **Graph Neural Network Tutorials** (`08_gnn_tutorials/`)
   - **SchNet** (`01_schnet/`): QM9 dataset training, model evaluation, MD simulations
   - **PaiNN** (`02_painn/`): Equivariant message passing, force prediction, SchNet comparison
   - **NequIP** (`03_nequip/`): E(3)-equivariant networks, LAMMPS integration, Nature paper reproduction
   - **MACE** (`04_mace/`): Multi-body equivariant potentials, foundation models, fine-tuning
   - **Allegro** (`05_allegro/`): Strictly local potentials, large-scale MD, stability analysis

## Key Features

- **Hands-on Examples**: Working code for all major tools
- **Reproducible Workflows**: Complete simulation pipelines
- **Modern ML Methods**: Integration of latest ML force fields
- **Visualization Tools**: Publication-quality plotting scripts
- **Automation Scripts**: Batch processing and analysis

## Requirements

### Software Dependencies

- Python 3.10+
- PyTorch 2.0+
- ASE (Atomic Simulation Environment)
- NumPy, SciPy, Matplotlib
- MDTraj, MDAnalysis
- Seaborn, Plotly (for visualization)

### Optional (for full functionality)

- LAMMPS (for MD simulations)
- VASP (for DFT calculations, requires license)
- VASPKIT (for VASP workflow automation)

### Machine Learning Potentials

- **SchNetPack**: SchNet and PaiNN models
- **e3nn**: E(3)-equivariant neural networks library
- **NequIP**: E(3)-equivariant graph neural networks
- **MACE**: Multi-body atomic cluster expansion
- **Allegro**: Strictly local equivariant potentials

## Learning Path

### Beginners
1. Start with `02_linux_basics/` and `03_python_environment/`
2. Work through `04_ase_tutorials/` for structure manipulation
3. Try basic LAMMPS examples in `05_lammps_tutorials/basics/`

### Intermediate
1. Complete LAMMPS tutorials including analysis
2. Explore VASP tutorials for quantum chemistry
3. Run traditional force field case study

### Advanced
1. Study graph neural networks theory (`01_theory/04_graph_neural_networks/`)
2. Learn equivariant models (`01_theory/05_equivariant_models/`)
3. Train SchNet and PaiNN on QM9 dataset
4. Implement NequIP/MACE/Allegro for MD simulations
5. Compare traditional vs. ML approaches across different systems
6. Develop custom analysis and visualization tools

### Expert
1. Reproduce Nature Communications results with NequIP/MACE/Allegro
2. Fine-tune foundation models (MACE-MP-0) for specific systems
3. Implement active learning workflows
4. Scale to large systems (>10000 atoms) with Allegro
5. Contribute to open-source ML potential development

## Contributing

This is an educational resource. Contributions, corrections, and improvements are welcome!

## Resources

### AI4Science References
- Google DeepMind: AlphaFold, GNoME materials discovery
- Microsoft Research: AI4Science initiative
- Meta FAIR: OpenFold, ESM protein models

### Software Documentation
- [LAMMPS Documentation](https://docs.lammps.org/)
- [VASP Wiki](https://www.vasp.at/wiki/)
- [ASE Documentation](https://wiki.fysik.dtu.dk/ase/)
- [PyTorch Documentation](https://pytorch.org/docs/)

## License

MIT License - See LICENSE file for details

## Citation

If you use these materials in your research or teaching, please cite:

```bibtex
@misc{ai4science_md_course,
  title={AI4Science: Machine Learning Molecular Dynamics Course},
  author={Course Materials},
  year={2025},
  url={https://github.com/JQUP20/Machine-learning-molecular-dynamics}
}
```

## Contact

For questions, issues, or suggestions, please open an issue on GitHub.
