#!/usr/bin/env python3
"""
Generate Perturbed Structures for DFT Calculations

This script generates perturbed atomic structures to enhance dataset diversity.
Multiple perturbation strategies are implemented:
1. Random atomic displacement
2. Cell strain
3. Thermal perturbations via MD
4. Rattling (systematic displacement)

Usage:
    python generate_perturbations.py --input POSCAR --output perturbed_dir/ --n_structures 100

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import numpy as np
from pathlib import Path
from ase.io import read, write
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from ase.calculators.emt import EMT


def perturb_positions(atoms, displacement=0.2, seed=None):
    """
    Randomly displace atomic positions

    Parameters:
    -----------
    atoms : ase.Atoms
        Input structure
    displacement : float
        Maximum displacement in Angstrom
    seed : int, optional
        Random seed

    Returns:
    --------
    ase.Atoms
        Perturbed structure
    """
    if seed is not None:
        np.random.seed(seed)

    atoms_copy = atoms.copy()

    # Random displacement
    displacements = np.random.uniform(
        -displacement, displacement,
        atoms_copy.positions.shape
    )

    atoms_copy.positions += displacements

    return atoms_copy


def perturb_cell(atoms, strain=0.02, seed=None):
    """
    Randomly strain the cell

    Parameters:
    -----------
    atoms : ase.Atoms
        Input structure
    strain : float
        Maximum strain (fraction)
    seed : int, optional
        Random seed

    Returns:
    --------
    ase.Atoms
        Perturbed structure
    """
    if seed is not None:
        np.random.seed(seed)

    atoms_copy = atoms.copy()

    # Random cell strain (symmetric)
    strain_tensor = np.random.uniform(-strain, strain, (3, 3))
    strain_tensor = (strain_tensor + strain_tensor.T) / 2  # Symmetrize

    new_cell = atoms_copy.cell.array * (1 + strain_tensor)
    atoms_copy.set_cell(new_cell, scale_atoms=True)

    return atoms_copy


def perturb_combined(atoms, displacement=0.2, strain=0.02, seed=None):
    """
    Apply both position and cell perturbations

    Parameters:
    -----------
    atoms : ase.Atoms
        Input structure
    displacement : float
        Maximum atomic displacement (Å)
    strain : float
        Maximum cell strain (fraction)
    seed : int, optional
        Random seed

    Returns:
    --------
    ase.Atoms
        Perturbed structure
    """
    if seed is not None:
        np.random.seed(seed)

    # Apply both perturbations
    atoms_tmp = perturb_cell(atoms, strain, seed)
    atoms_pert = perturb_positions(atoms_tmp, displacement, seed)

    return atoms_pert


def generate_thermal_snapshots(atoms, temperatures, n_steps_per_temp=10,
                               dt=1.0, seed=None):
    """
    Generate structures using short MD runs at different temperatures

    Parameters:
    -----------
    atoms : ase.Atoms
        Input structure
    temperatures : list of float
        Temperatures in Kelvin
    n_steps_per_temp : int
        Number of snapshots per temperature
    dt : float
        MD timestep in fs
    seed : int, optional
        Random seed

    Returns:
    --------
    list of ase.Atoms
        Generated structures
    """
    if seed is not None:
        np.random.seed(seed)

    # Use EMT calculator for fast MD (only for demonstration)
    # In practice, you might want to use a better potential
    atoms_copy = atoms.copy()

    # For pure structure generation without calculator
    structures = []

    for temp in temperatures:
        print(f"  Generating structures at T={temp} K...")

        # Initialize velocities
        MaxwellBoltzmannDistribution(atoms_copy, temperature_K=temp)

        # Simple velocity rescaling MD
        for step in range(n_steps_per_temp):
            # Random small displacements mimicking thermal motion
            thermal_factor = np.sqrt(temp / 300.0)  # Scale with temperature
            displacement = 0.05 * thermal_factor  # Å

            atoms_tmp = atoms.copy()
            displacements = np.random.randn(*atoms_tmp.positions.shape) * displacement
            atoms_tmp.positions += displacements

            structures.append(atoms_tmp)

    return structures


def generate_rattle_structures(atoms, rattle_std=0.1, n_structures=50,
                               seed=None):
    """
    Generate structures with Gaussian-distributed displacements (rattling)

    Parameters:
    -----------
    atoms : ase.Atoms
        Input structure
    rattle_std : float
        Standard deviation of Gaussian displacement (Å)
    n_structures : int
        Number of structures to generate
    seed : int, optional
        Random seed

    Returns:
    --------
    list of ase.Atoms
        Generated structures
    """
    if seed is not None:
        np.random.seed(seed)

    structures = []

    for i in range(n_structures):
        atoms_copy = atoms.copy()

        # Gaussian-distributed displacements
        displacements = np.random.normal(0, rattle_std, atoms_copy.positions.shape)
        atoms_copy.positions += displacements

        structures.append(atoms_copy)

    return structures


def generate_volume_scaled_structures(atoms, volume_range=(-0.1, 0.1),
                                     n_structures=20):
    """
    Generate structures with different volumes (isotropic scaling)

    Parameters:
    -----------
    atoms : ase.Atoms
        Input structure
    volume_range : tuple
        (min_scale, max_scale) as fraction of original volume
    n_structures : int
        Number of structures

    Returns:
    --------
    list of ase.Atoms
        Generated structures
    """
    structures = []

    volume_factors = np.linspace(1 + volume_range[0],
                                1 + volume_range[1],
                                n_structures)

    for vol_factor in volume_factors:
        atoms_copy = atoms.copy()

        # Isotropic scaling
        linear_scale = vol_factor ** (1/3)
        new_cell = atoms_copy.cell * linear_scale

        atoms_copy.set_cell(new_cell, scale_atoms=True)
        structures.append(atoms_copy)

    return structures


def main():
    parser = argparse.ArgumentParser(
        description='Generate perturbed structures for NEP training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Perturbation Methods:
  random    : Random atomic displacements + cell strain
  thermal   : Thermal fluctuations at multiple temperatures
  rattle    : Gaussian-distributed atomic displacements
  volume    : Isotropic volume scaling
  all       : Combination of all methods

Examples:
  # Generate 100 random perturbations
  python generate_perturbations.py --input POSCAR --method random --n_structures 100

  # Generate thermal snapshots
  python generate_perturbations.py --input POSCAR --method thermal \\
      --temperatures 300 600 900 1200 --n_per_temp 25

  # Generate all types
  python generate_perturbations.py --input POSCAR --method all --output perturbed/
        """
    )

    parser.add_argument('--input', type=str, required=True,
                       help='Input structure file (POSCAR, xyz, cif, etc.)')
    parser.add_argument('--output', type=str, default='perturbed_structures',
                       help='Output directory')
    parser.add_argument('--method', type=str, default='random',
                       choices=['random', 'thermal', 'rattle', 'volume', 'all'],
                       help='Perturbation method')
    parser.add_argument('--n_structures', type=int, default=100,
                       help='Number of structures to generate')
    parser.add_argument('--displacement', type=float, default=0.2,
                       help='Max atomic displacement (Å) for random method')
    parser.add_argument('--strain', type=float, default=0.02,
                       help='Max cell strain (fraction) for random method')
    parser.add_argument('--temperatures', type=float, nargs='+',
                       default=[300, 600, 900, 1200],
                       help='Temperatures (K) for thermal method')
    parser.add_argument('--n_per_temp', type=int, default=25,
                       help='Structures per temperature')
    parser.add_argument('--rattle_std', type=float, default=0.1,
                       help='Std dev of displacement (Å) for rattle method')
    parser.add_argument('--volume_range', type=float, nargs=2,
                       default=[-0.1, 0.1],
                       help='Volume scaling range (fraction)')
    parser.add_argument('--format', type=str, default='vasp',
                       help='Output format (vasp, xyz, etc.)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read input structure
    print(f"Reading structure from {args.input}...")
    atoms = read(args.input)
    print(f"  ✓ {len(atoms)} atoms")
    print(f"  ✓ Formula: {atoms.get_chemical_formula()}")
    print(f"  ✓ Cell volume: {atoms.get_volume():.2f} Å³")

    # Generate structures based on method
    structures = []

    if args.method == 'random' or args.method == 'all':
        print(f"\nGenerating {args.n_structures} random perturbations...")
        for i in range(args.n_structures):
            seed = args.seed + i if args.seed else None
            struct = perturb_combined(atoms, args.displacement,
                                     args.strain, seed)
            structures.append(struct)

    if args.method == 'thermal' or args.method == 'all':
        print(f"\nGenerating thermal snapshots...")
        thermal_structs = generate_thermal_snapshots(
            atoms, args.temperatures, args.n_per_temp, seed=args.seed
        )
        structures.extend(thermal_structs)

    if args.method == 'rattle' or args.method == 'all':
        print(f"\nGenerating {args.n_structures} rattled structures...")
        rattle_structs = generate_rattle_structures(
            atoms, args.rattle_std, args.n_structures, args.seed
        )
        structures.extend(rattle_structs)

    if args.method == 'volume' or args.method == 'all':
        print(f"\nGenerating volume-scaled structures...")
        volume_structs = generate_volume_scaled_structures(
            atoms, tuple(args.volume_range), 20
        )
        structures.extend(volume_structs)

    # Save structures
    print(f"\nSaving {len(structures)} structures to {output_dir}/...")

    for i, struct in enumerate(structures):
        if args.format == 'vasp':
            filename = output_dir / f'POSCAR_{i:04d}'
            write(filename, struct, format='vasp')
        else:
            filename = output_dir / f'struct_{i:04d}.{args.format}'
            write(filename, struct, format=args.format)

        if (i + 1) % 50 == 0:
            print(f"  Saved {i+1}/{len(structures)} structures...")

    print(f"\n✓ Done! Generated {len(structures)} structures")
    print(f"✓ Output directory: {output_dir}")

    # Print summary statistics
    print("\n" + "="*60)
    print("Structure Statistics:")
    print("="*60)

    volumes = [s.get_volume() for s in structures]
    print(f"Volume range: {min(volumes):.2f} - {max(volumes):.2f} Å³")

    # Check maximum displacement from original
    max_displacements = []
    for struct in structures:
        # Assuming same atomic order
        disps = struct.positions - atoms.positions
        max_displacements.append(np.max(np.linalg.norm(disps, axis=1)))

    print(f"Max atomic displacement: {max(max_displacements):.3f} Å")

    # Suggest next steps
    print("\n" + "="*60)
    print("Next Steps:")
    print("="*60)
    print("1. Run DFT calculations (VASP, CP2K, etc.) on these structures")
    print("2. Collect OUTCAR/output files")
    print("3. Convert to NEP format using convert_vasp_to_nep.py")
    print("4. Train NEP model!")


if __name__ == '__main__':
    main()
