#!/usr/bin/env python3
"""
Cu-Ni Alloy Uniaxial Compression Test

Simulates compression of Cu-Ni random solid solution alloy to study:
- Bulk modulus
- Compressive strength
- Alloy strengthening effects

Usage:
    python compression_test.py --nep_model nep_cuni.txt --ni_fraction 0.25
    python compression_test.py --nep_model nep_cuni.txt --max_strain 0.20

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import numpy as np
import random
from pathlib import Path

from ase import Atoms, units
from ase.build import bulk
from ase.io import write, Trajectory
from ase.optimize import FIRE

import matplotlib.pyplot as plt
from matplotlib import rcParams

# NEP calculator
try:
    from calorine.calculators import NEPCalculator
    HAS_NEP = True
except ImportError:
    from ase.calculators.emt import EMT
    HAS_NEP = False

rcParams['font.size'] = 12


def create_cuni_alloy(size=(10, 10, 10), ni_fraction=0.25,
                     lattice_constant=3.61, seed=42):
    """
    Create Cu-Ni random solid solution alloy

    Parameters:
    -----------
    size : tuple
        Supercell size
    ni_fraction : float
        Fraction of Ni atoms (0-1)
    lattice_constant : float
        Lattice constant (Å) - using Cu value
    seed : int
        Random seed

    Returns:
    --------
    ase.Atoms
        Cu-Ni alloy structure
    """
    print("Creating Cu-Ni alloy...")
    print(f"  Supercell size: {size}")
    print(f"  Ni fraction: {ni_fraction*100:.1f}%")

    if seed is not None:
        random.seed(seed)

    # Create FCC base structure
    cu_fcc = bulk('Cu', 'fcc', a=lattice_constant)
    alloy = cu_fcc * size

    n_atoms = len(alloy)
    n_ni = int(n_atoms * ni_fraction)

    # Randomly replace Cu with Ni
    ni_indices = random.sample(range(n_atoms), n_ni)

    symbols = ['Cu'] * n_atoms
    for idx in ni_indices:
        symbols[idx] = 'Ni'

    alloy.set_chemical_symbols(symbols)

    # Count final composition
    n_cu = symbols.count('Cu')
    n_ni = symbols.count('Ni')

    print(f"  ✓ Total atoms: {n_atoms}")
    print(f"  ✓ Cu atoms: {n_cu} ({n_cu/n_atoms*100:.1f}%)")
    print(f"  ✓ Ni atoms: {n_ni} ({n_ni/n_atoms*100:.1f}%)")
    print(f"  ✓ Formula: Cu{n_cu}Ni{n_ni}")
    print(f"  ✓ Cell volume: {alloy.get_volume():.2f} Å³")

    return alloy


def run_compression_test(atoms, nep_model='nep.txt', max_strain=0.20,
                         n_steps=200):
    """
    Perform uniaxial compression test

    Parameters:
    -----------
    atoms : ase.Atoms
        Initial alloy structure
    nep_model : str
        NEP model path
    max_strain : float
        Maximum compressive strain
    n_steps : int
        Number of compression steps

    Returns:
    --------
    dict
        Results dictionary
    """
    print("\n" + "="*70)
    print("Starting Compression Test")
    print("="*70)

    # Set calculator
    if HAS_NEP and Path(nep_model).exists():
        print(f"Using NEP potential: {nep_model}")
        calc = NEPCalculator(nep_model)
    else:
        print("Using EMT calculator (demonstration)")
        calc = EMT()

    atoms.calc = calc

    # Initial relaxation
    print("\nRelaxing initial structure...")
    opt = FIRE(atoms, logfile='relaxation.log')
    opt.run(fmax=0.01, steps=500)
    print(f"  ✓ Energy: {atoms.get_potential_energy()/len(atoms):.4f} eV/atom")

    # Record initial cell
    cell_0 = atoms.cell.copy()
    L0 = cell_0[2, 2]  # Z-direction length

    print(f"\nCompression parameters:")
    print(f"  Maximum strain: {max_strain*100:.1f}%")
    print(f"  Steps: {n_steps}")
    print(f"  Strain per step: {max_strain/n_steps*100:.3f}%")

    # Results storage
    results = {
        'strain': [],
        'stress': [],          # Compressive stress (positive)
        'energy': [],
        'volume': [],
        'bulk_modulus': []     # Instantaneous bulk modulus
    }

    # Trajectory
    traj = Trajectory('compression_trajectory.traj', 'w')

    print("\n" + "="*70)
    print("Applying compressive strain...")
    print("="*70)

    for i in range(n_steps + 1):
        # Compressive strain (negative engineering strain)
        epsilon = -(i / n_steps) * max_strain

        # Apply uniaxial compression
        new_cell = cell_0.copy()
        new_cell[2, 2] = L0 * (1 + epsilon)
        atoms.set_cell(new_cell, scale_atoms=True)

        # Relax at fixed cell
        opt = FIRE(atoms, logfile=None)
        opt.run(fmax=0.05, steps=100)

        # Calculate stress
        stress_tensor = atoms.get_stress(voigt=True)  # [xx,yy,zz,yz,xz,xy]
        stress_zz = -stress_tensor[2] / units.GPa  # Compressive stress (positive)

        # Calculate bulk modulus (K = -V dP/dV ≈ stress/strain)
        if abs(epsilon) > 1e-6:
            bulk_mod = stress_zz / abs(epsilon)
        else:
            bulk_mod = 0

        # Record
        results['strain'].append(-epsilon)  # Store as positive compression
        results['stress'].append(stress_zz)
        results['energy'].append(atoms.get_potential_energy() / len(atoms))
        results['volume'].append(atoms.get_volume())
        results['bulk_modulus'].append(bulk_mod)

        # Save trajectory
        traj.write(atoms)

        # Progress
        if i % (n_steps // 10) == 0:
            print(f"  Step {i:4d}/{n_steps}  |  "
                  f"ε = {-epsilon:6.4f}  |  "
                  f"σ = {stress_zz:8.2f} GPa  |  "
                  f"K = {bulk_mod:8.1f} GPa  |  "
                  f"E = {results['energy'][-1]:8.4f} eV/atom")

    traj.close()

    print("\n✓ Compression test completed!")

    # Convert to arrays
    for key in results:
        results[key] = np.array(results[key])

    # Save data
    np.savetxt(
        'compression_results.txt',
        np.column_stack([results['strain'], results['stress']]),
        header='strain stress(GPa)',
        fmt='%.6f'
    )

    print(f"✓ Results saved to compression_results.txt")
    print(f"✓ Trajectory saved to compression_trajectory.traj")

    return results


def analyze_compression(strain, stress, volume):
    """
    Analyze compression test results

    Returns:
    --------
    dict
        Mechanical properties
    """
    print("\n" + "="*70)
    print("Analyzing Mechanical Properties")
    print("="*70)

    properties = {}

    # 1. Bulk modulus from small strain region (< 3%)
    small_strain_mask = strain < 0.03
    if np.sum(small_strain_mask) > 5:
        K = np.polyfit(strain[small_strain_mask],
                      stress[small_strain_mask], 1)[0]

        properties['bulk_modulus'] = K

        print(f"\nBulk Modulus (from linear fit):")
        print(f"  K = {K:.2f} GPa")
        print(f"  Experimental Cu: ~140 GPa")
        print(f"  Experimental Ni: ~180 GPa")
        print(f"  Expected for Cu₀.₇₅Ni₀.₂₅: ~150 GPa")

    # 2. Maximum stress
    max_stress_idx = np.argmax(stress)
    properties['max_stress'] = stress[max_stress_idx]
    properties['max_stress_strain'] = strain[max_stress_idx]

    print(f"\nMaximum Compressive Stress:")
    print(f"  σ_max = {properties['max_stress']:.2f} GPa")
    print(f"  at ε = {properties['max_stress_strain']*100:.1f}%")

    # 3. Volume change
    V0 = volume[0]
    V_final = volume[-1]
    volume_change = (V_final - V0) / V0 * 100

    properties['volume_change'] = volume_change

    print(f"\nVolume Change:")
    print(f"  ΔV/V₀ = {volume_change:.2f}%")

    print("="*70)

    return properties


def plot_compression_curve(strain, stress, properties,
                           ni_fraction=0.25, output='compression_curve.png'):
    """Plot stress-strain curve for compression"""

    fig, ax = plt.subplots(figsize=(10, 7))

    strain_pct = strain * 100

    # Main curve
    ax.plot(strain_pct, stress, 'b-', linewidth=2.5,
           label=f'Cu-Ni Alloy ({ni_fraction*100:.0f}% Ni)')

    # Linear region
    small_strain_mask = strain < 0.03
    if np.sum(small_strain_mask) > 5:
        K = properties.get('bulk_modulus', None)
        if K:
            ax.plot(strain_pct[small_strain_mask], stress[small_strain_mask],
                   'r--', linewidth=2, alpha=0.7,
                   label=f'Linear fit (K={K:.1f} GPa)')

    # Maximum stress
    if 'max_stress' in properties:
        max_idx = np.argmax(stress)
        ax.plot(strain_pct[max_idx], stress[max_idx],
               'ro', markersize=12, label='Maximum stress', zorder=5)
        ax.annotate(f"{properties['max_stress']:.2f} GPa",
                   xy=(strain_pct[max_idx], stress[max_idx]),
                   xytext=(strain_pct[max_idx]-2, stress[max_idx]+0.5),
                   arrowprops=dict(arrowstyle='->', color='red', lw=2),
                   fontsize=12, fontweight='bold')

    # Formatting
    ax.set_xlabel('Compressive Strain (%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Compressive Stress (GPa)', fontsize=14, fontweight='bold')
    ax.set_title(f'Uniaxial Compression Test - Cu-Ni Alloy ({ni_fraction*100:.0f}% Ni)',
                fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')

    ax.set_xlim([0, strain_pct.max() * 1.05])
    ax.set_ylim([0, stress.max() * 1.1])

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"\n✓ Compression curve saved to {output}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Cu-Ni alloy compression test with NEP',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--nep_model', type=str, default='nep_cuni.txt',
                       help='Path to NEP model')
    parser.add_argument('--size', type=int, nargs=3, default=[8, 8, 12],
                       help='Supercell size')
    parser.add_argument('--ni_fraction', type=float, default=0.25,
                       help='Ni fraction (0-1)')
    parser.add_argument('--max_strain', type=float, default=0.20,
                       help='Maximum compression strain')
    parser.add_argument('--n_steps', type=int, default=200,
                       help='Number of compression steps')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for alloy generation')
    parser.add_argument('--output', type=str, default='compression_curve.png',
                       help='Output plot')

    args = parser.parse_args()

    print("="*70)
    print("Cu-Ni Alloy Compression Test")
    print("="*70)

    # Create alloy
    atoms = create_cuni_alloy(
        size=tuple(args.size),
        ni_fraction=args.ni_fraction,
        seed=args.seed
    )

    # Run compression
    results = run_compression_test(
        atoms,
        nep_model=args.nep_model,
        max_strain=args.max_strain,
        n_steps=args.n_steps
    )

    # Analyze
    properties = analyze_compression(
        results['strain'],
        results['stress'],
        results['volume']
    )

    # Plot
    plot_compression_curve(
        results['strain'],
        results['stress'],
        properties,
        ni_fraction=args.ni_fraction,
        output=args.output
    )

    print("\n" + "="*70)
    print("Simulation Complete!")
    print("="*70)
    print("Output files:")
    print("  - compression_results.txt")
    print("  - compression_trajectory.traj")
    print(f"  - {args.output}")
    print("="*70)


if __name__ == '__main__':
    main()
