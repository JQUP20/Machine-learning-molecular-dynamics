#!/usr/bin/env python3
"""
Aluminum Tensile Test Simulation using NEP Potential

This script performs a uniaxial tensile test on aluminum single crystal
to extract mechanical properties:
- Young's modulus
- Yield strength
- Ultimate tensile strength
- Stress-strain curve

Usage:
    python tensile_test.py --nep_model nep_al.txt --size 10 10 40
    python tensile_test.py --nep_model nep_al.txt --max_strain 0.15

Requirements:
    - calorine (NEP calculator)
    - ASE
    - numpy, matplotlib

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import numpy as np
from pathlib import Path

# ASE imports
from ase import Atoms, units
from ase.build import bulk
from ase.io import write, read, Trajectory
from ase.optimize import FIRE
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

# Visualization
import matplotlib.pyplot as plt
from matplotlib import rcParams

# NEP calculator (will try to import)
try:
    from calorine.calculators import NEPCalculator
    HAS_NEP = True
except ImportError:
    print("Warning: calorine not installed. Using EMT calculator for demonstration.")
    from ase.calculators.emt import EMT
    HAS_NEP = False


# Set plotting style
rcParams['font.size'] = 12
rcParams['axes.labelsize'] = 14
rcParams['axes.titlesize'] = 16


def create_al_sample(size=(10, 10, 40), lattice_constant=4.05):
    """
    Create aluminum tensile test sample

    Parameters:
    -----------
    size : tuple
        Supercell size (nx, ny, nz)
        - nz should be largest (tensile direction)
    lattice_constant : float
        Al lattice constant in Angstrom (exp: 4.05 Å)

    Returns:
    --------
    ase.Atoms
        Al sample structure
    """
    print("Creating Al sample...")
    print(f"  Supercell size: {size}")
    print(f"  Lattice constant: {lattice_constant} Å")

    # Create FCC aluminum
    al_unit = bulk('Al', 'fcc', a=lattice_constant)
    al_super = al_unit * size

    n_atoms = len(al_super)
    dimensions = al_super.cell.diagonal()

    print(f"  ✓ Total atoms: {n_atoms}")
    print(f"  ✓ Dimensions: {dimensions[0]:.2f} × {dimensions[1]:.2f} × {dimensions[2]:.2f} Å")
    print(f"  ✓ Initial length (Z): {dimensions[2]:.2f} Å")

    return al_super


def relax_structure(atoms, fmax=0.01, max_steps=1000):
    """Relax the initial structure"""
    print("\nRelaxing initial structure...")

    opt = FIRE(atoms, logfile='relaxation.log')
    opt.run(fmax=fmax, steps=max_steps)

    print(f"  ✓ Converged in {opt.get_number_of_steps()} steps")
    print(f"  ✓ Final energy: {atoms.get_potential_energy()/len(atoms):.4f} eV/atom")

    return atoms


def run_tensile_test(atoms, nep_model='nep.txt', max_strain=0.15,
                    n_steps=150, temperature=300, equilibration_steps=50):
    """
    Perform uniaxial tensile test

    Parameters:
    -----------
    atoms : ase.Atoms
        Initial structure
    nep_model : str
        Path to NEP model file
    max_strain : float
        Maximum engineering strain (0.15 = 15%)
    n_steps : int
        Number of strain increments
    temperature : float
        Temperature in Kelvin
    equilibration_steps : int
        MD steps for equilibration at each strain

    Returns:
    --------
    dict
        Results dictionary with strain, stress, energy, etc.
    """
    print("\n" + "="*70)
    print("Starting Tensile Test")
    print("="*70)

    # Set up calculator
    if HAS_NEP and Path(nep_model).exists():
        print(f"Using NEP potential: {nep_model}")
        calc = NEPCalculator(nep_model)
    else:
        print("Using EMT calculator (demonstration mode)")
        calc = EMT()

    atoms.calc = calc

    # Relax initial structure
    atoms = relax_structure(atoms)

    # Record initial cell
    cell_0 = atoms.cell.copy()
    L0 = cell_0[2, 2]  # Initial length in Z direction

    print(f"\nTensile test parameters:")
    print(f"  Maximum strain: {max_strain*100:.1f}%")
    print(f"  Strain increments: {n_steps}")
    print(f"  Strain per step: {max_strain/n_steps*100:.3f}%")
    print(f"  Temperature: {temperature} K")
    print(f"  Equilibration steps: {equilibration_steps}")

    # Storage for results
    results = {
        'strain': [],
        'stress': [],           # Stress in tensile direction (GPa)
        'stress_tensor': [],    # Full stress tensor
        'energy': [],           # eV/atom
        'temperature': [],      # K
        'volume': [],           # Å³
        'length': []            # Length in tensile direction
    }

    # Create trajectory file
    traj = Trajectory('tensile_trajectory.traj', 'w')

    print("\n" + "="*70)
    print("Applying tensile strain...")
    print("="*70)

    for i in range(n_steps + 1):
        # Calculate current strain
        epsilon = (i / n_steps) * max_strain

        # Apply strain (uniaxial in Z direction)
        new_cell = cell_0.copy()
        new_cell[2, 2] = L0 * (1 + epsilon)
        atoms.set_cell(new_cell, scale_atoms=True)

        # Equilibrate with short NVT MD
        if equilibration_steps > 0:
            MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

            dyn = Langevin(
                atoms,
                timestep=1.0 * units.fs,
                temperature_K=temperature,
                friction=0.01,
                logfile=None
            )
            dyn.run(equilibration_steps)
        else:
            # Just minimize
            opt = FIRE(atoms, logfile=None)
            opt.run(fmax=0.05, steps=50)

        # Calculate stress
        stress_tensor = atoms.get_stress(voigt=True)  # [xx, yy, zz, yz, xz, xy]
        stress_zz = stress_tensor[2] / units.GPa  # Convert to GPa

        # Record data
        results['strain'].append(epsilon)
        results['stress'].append(stress_zz)
        results['stress_tensor'].append(stress_tensor / units.GPa)
        results['energy'].append(atoms.get_potential_energy() / len(atoms))
        results['temperature'].append(atoms.get_temperature())
        results['volume'].append(atoms.get_volume())
        results['length'].append(atoms.cell[2, 2])

        # Save to trajectory
        traj.write(atoms)

        # Print progress
        if i % (n_steps // 10) == 0:
            print(f"  Step {i:4d}/{n_steps}  |  "
                  f"ε = {epsilon:6.4f}  |  "
                  f"σ_zz = {stress_zz:8.2f} GPa  |  "
                  f"E = {results['energy'][-1]:8.4f} eV/atom  |  "
                  f"T = {results['temperature'][-1]:6.1f} K")

    traj.close()

    print("\n✓ Tensile test completed!")
    print(f"✓ Trajectory saved to tensile_trajectory.traj")

    # Convert to numpy arrays
    for key in results:
        results[key] = np.array(results[key])

    # Save raw data
    np.savetxt(
        'tensile_results.txt',
        np.column_stack([results['strain'], results['stress']]),
        header='strain stress(GPa)',
        fmt='%.6f'
    )

    print(f"✓ Results saved to tensile_results.txt")

    return results


def analyze_mechanical_properties(strain, stress):
    """
    Extract mechanical properties from stress-strain curve

    Returns:
    --------
    dict
        Dictionary with Young's modulus, yield stress, etc.
    """
    print("\n" + "="*70)
    print("Analyzing Mechanical Properties")
    print("="*70)

    properties = {}

    # 1. Young's Modulus (from linear elastic region, typically ε < 0.02)
    elastic_mask = strain < 0.02
    if np.sum(elastic_mask) > 5:
        # Linear fit: σ = E * ε
        E_fit = np.polyfit(strain[elastic_mask], stress[elastic_mask], 1)
        E = E_fit[0]
        properties['youngs_modulus'] = E

        print(f"\nYoung's Modulus:")
        print(f"  Calculated: {E:.2f} GPa")
        print(f"  Experimental (Al): ~70 GPa")
        print(f"  Error: {abs(E - 70)/70 * 100:.1f}%")
    else:
        print("Warning: Not enough data in elastic region")
        properties['youngs_modulus'] = None

    # 2. Yield Strength (0.2% offset method)
    if properties['youngs_modulus'] is not None:
        offset_strain = 0.002
        offset_line = properties['youngs_modulus'] * (strain - offset_strain)

        # Find intersection
        diff = stress - offset_line
        if np.any(diff > 0):
            yield_idx = np.where(diff > 0)[0][0]
            yield_stress = stress[yield_idx]
            yield_strain = strain[yield_idx]

            properties['yield_stress'] = yield_stress
            properties['yield_strain'] = yield_strain

            print(f"\nYield Strength (0.2% offset):")
            print(f"  σ_y = {yield_stress:.2f} GPa")
            print(f"  ε_y = {yield_strain*100:.2f}%")
        else:
            properties['yield_stress'] = None
            properties['yield_strain'] = None

    # 3. Ultimate Tensile Strength
    uts_idx = np.argmax(stress)
    properties['uts'] = stress[uts_idx]
    properties['uts_strain'] = strain[uts_idx]

    print(f"\nUltimate Tensile Strength:")
    print(f"  σ_uts = {properties['uts']:.2f} GPa")
    print(f"  ε_uts = {properties['uts_strain']*100:.2f}%")

    # 4. Fracture strain (if stress drops)
    if len(stress) > uts_idx + 5:
        # Check if stress drops significantly
        if stress[-1] < 0.8 * properties['uts']:
            properties['fracture_strain'] = strain[-1]
            print(f"\nFracture Strain: {properties['fracture_strain']*100:.1f}%")
        else:
            properties['fracture_strain'] = None
            print(f"\nNote: No clear fracture observed (max strain reached)")
    else:
        properties['fracture_strain'] = None

    print("="*70)

    return properties


def plot_stress_strain_curve(strain, stress, properties, output='stress_strain.png'):
    """Plot publication-quality stress-strain curve"""

    fig, ax = plt.subplots(figsize=(10, 7))

    # Convert strain to percentage
    strain_pct = strain * 100

    # Main curve
    ax.plot(strain_pct, stress, 'b-', linewidth=2.5, label='NEP Potential')

    # Annotate key features
    # 1. Linear elastic region
    elastic_mask = strain < 0.02
    if np.sum(elastic_mask) > 5:
        ax.plot(strain_pct[elastic_mask], stress[elastic_mask],
               'r--', linewidth=2, alpha=0.7,
               label=f"Elastic region (E={properties['youngs_modulus']:.1f} GPa)")

    # 2. Yield point
    if properties.get('yield_stress') is not None:
        ax.plot(properties['yield_strain']*100, properties['yield_stress'],
               'go', markersize=12, label='Yield point', zorder=5)
        ax.annotate(f"σ_y = {properties['yield_stress']:.2f} GPa",
                   xy=(properties['yield_strain']*100, properties['yield_stress']),
                   xytext=(properties['yield_strain']*100 + 1, properties['yield_stress'] + 0.5),
                   arrowprops=dict(arrowstyle='->', color='green', lw=2),
                   fontsize=12, fontweight='bold')

    # 3. Ultimate tensile strength
    ax.plot(properties['uts_strain']*100, properties['uts'],
           'rs', markersize=12, label='Ultimate strength', zorder=5)
    ax.annotate(f"σ_uts = {properties['uts']:.2f} GPa",
               xy=(properties['uts_strain']*100, properties['uts']),
               xytext=(properties['uts_strain']*100 - 2, properties['uts'] + 0.5),
               arrowprops=dict(arrowstyle='->', color='red', lw=2),
               fontsize=12, fontweight='bold')

    # Labels and formatting
    ax.set_xlabel('Engineering Strain (%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Engineering Stress (GPa)', fontsize=14, fontweight='bold')
    ax.set_title('Uniaxial Tensile Test - Aluminum (FCC)',
                fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')

    ax.set_xlim([0, strain_pct.max() * 1.05])
    ax.set_ylim([0, stress.max() * 1.1])

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"\n✓ Stress-strain curve saved to {output}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Al tensile test simulation with NEP potential',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--nep_model', type=str, default='nep_al.txt',
                       help='Path to NEP model file')
    parser.add_argument('--size', type=int, nargs=3, default=[8, 8, 30],
                       help='Supercell size (nx ny nz)')
    parser.add_argument('--lattice', type=float, default=4.05,
                       help='Al lattice constant (Å)')
    parser.add_argument('--max_strain', type=float, default=0.15,
                       help='Maximum strain (default: 0.15 = 15%%)')
    parser.add_argument('--n_steps', type=int, default=150,
                       help='Number of strain increments')
    parser.add_argument('--temperature', type=float, default=300,
                       help='Temperature (K)')
    parser.add_argument('--equilibration', type=int, default=50,
                       help='MD steps for equilibration at each strain')
    parser.add_argument('--output', type=str, default='stress_strain.png',
                       help='Output plot filename')

    args = parser.parse_args()

    print("="*70)
    print("Aluminum Tensile Test Simulation")
    print("="*70)

    # Create sample
    atoms = create_al_sample(
        size=tuple(args.size),
        lattice_constant=args.lattice
    )

    # Run tensile test
    results = run_tensile_test(
        atoms,
        nep_model=args.nep_model,
        max_strain=args.max_strain,
        n_steps=args.n_steps,
        temperature=args.temperature,
        equilibration_steps=args.equilibration
    )

    # Analyze properties
    properties = analyze_mechanical_properties(
        results['strain'],
        results['stress']
    )

    # Plot
    plot_stress_strain_curve(
        results['strain'],
        results['stress'],
        properties,
        output=args.output
    )

    print("\n" + "="*70)
    print("Simulation Complete!")
    print("="*70)
    print(f"Output files:")
    print(f"  - tensile_results.txt")
    print(f"  - tensile_trajectory.traj")
    print(f"  - {args.output}")
    print("="*70)


if __name__ == '__main__':
    main()
