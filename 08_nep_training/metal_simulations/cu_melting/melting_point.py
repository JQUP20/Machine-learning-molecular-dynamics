#!/usr/bin/env python3
"""
Copper Melting Point Prediction using Two-Phase Coexistence Method

This script uses the two-phase method to predict the melting point of copper:
1. Create solid-liquid interface
2. Equilibrate at different temperatures
3. Analyze interface motion to determine melting point

Usage:
    python melting_point.py --nep_model nep_cu.txt --temp_range 1200 1500 7

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import numpy as np
from pathlib import Path

from ase import Atoms, units
from ase.build import bulk
from ase.io import write, read, Trajectory
from ase.md.npt import NPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

import matplotlib.pyplot as plt
from matplotlib import rcParams

# NEP calculator
try:
    from calorine.calculators import NEPCalculator
    HAS_NEP = True
except ImportError:
    print("Warning: calorine not available. Using EMT.")
    from ase.calculators.emt import EMT
    HAS_NEP = False

rcParams['font.size'] = 12


def create_solid_liquid_interface(size=(8, 8, 60), lattice_constant=3.61,
                                   melt_temperature=1400):
    """
    Create Cu solid-liquid coexistence system

    The system is divided into:
    - Lower half: Solid (well-ordered FCC)
    - Upper half: Liquid (high-temperature randomized)

    Parameters:
    -----------
    size : tuple
        Supercell size (nx, ny, nz), nz should be large
    lattice_constant : float
        Cu lattice constant (Å)
    melt_temperature : float
        Temperature for initial liquid phase generation (K)

    Returns:
    --------
    ase.Atoms
        Solid-liquid interface system
    """
    print("Creating solid-liquid interface system...")
    print(f"  Size: {size}")
    print(f"  Lattice constant: {lattice_constant} Å")

    # Create FCC Cu
    cu_fcc = bulk('Cu', 'fcc', a=lattice_constant)
    cu_super = cu_fcc * size

    n_atoms = len(cu_super)
    z_mid = cu_super.cell[2, 2] / 2

    # Identify solid and liquid regions
    z_positions = cu_super.positions[:, 2]
    solid_mask = z_positions < z_mid
    liquid_mask = z_positions >= z_mid

    print(f"  Total atoms: {n_atoms}")
    print(f"  Solid atoms: {np.sum(solid_mask)}")
    print(f"  Liquid atoms: {np.sum(liquid_mask)}")

    # Perturb liquid region to break crystal order
    liquid_indices = np.where(liquid_mask)[0]
    for idx in liquid_indices:
        # Random displacement
        cu_super.positions[idx] += np.random.uniform(-0.3, 0.3, 3)

    print(f"  ✓ Solid-liquid interface created")

    return cu_super


def run_coexistence_simulation(atoms, temperature, nep_model='nep.txt',
                               n_steps=50000, timestep=1.0):
    """
    Run NPT MD simulation at given temperature

    Parameters:
    -----------
    atoms : ase.Atoms
        Initial structure
    temperature : float
        Temperature (K)
    nep_model : str
        NEP model path
    n_steps : int
        Number of MD steps
    timestep : float
        Timestep (fs)

    Returns:
    --------
    Trajectory
        Saved trajectory
    """
    print(f"\nRunning coexistence simulation at T = {temperature} K...")

    # Set calculator
    if HAS_NEP and Path(nep_model).exists():
        calc = NEPCalculator(nep_model)
    else:
        calc = EMT()

    atoms.calc = calc

    # Initialize velocities
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

    # NPT dynamics
    dyn = NPT(
        atoms,
        timestep=timestep * units.fs,
        temperature_K=temperature,
        externalstress=0.0,  # 0 bar
        ttime=100 * units.fs,
        pfactor=None
    )

    # Trajectory
    traj_file = f'coexistence_{temperature:.0f}K.traj'
    traj = Trajectory(traj_file, 'w', atoms)

    # Attach trajectory writer
    dyn.attach(traj.write, interval=100)

    # Run MD
    print(f"  Running {n_steps} steps ({n_steps*timestep/1000:.1f} ps)...")

    for i in range(n_steps // 1000):
        dyn.run(1000)

        if (i+1) % 10 == 0:
            T = atoms.get_temperature()
            E = atoms.get_potential_energy() / len(atoms)
            print(f"    Step {(i+1)*1000:5d}/{n_steps}: T={T:.1f} K, E={E:.4f} eV/atom")

    traj.close()

    print(f"  ✓ Simulation complete: {traj_file}")

    return traj_file


def analyze_phase_fractions(traj_file, n_analyze=20):
    """
    Analyze solid fraction evolution

    Uses a simple coordination-based order parameter
    """
    print(f"\nAnalyzing {traj_file}...")

    traj = read(traj_file, index=':')

    # Analyze last n_analyze frames
    frames_to_analyze = traj[-n_analyze:]

    solid_fractions = []

    for atoms in frames_to_analyze:
        solid_frac = calculate_solid_fraction(atoms)
        solid_fractions.append(solid_frac)

    avg_solid_frac = np.mean(solid_fractions)
    std_solid_frac = np.std(solid_fractions)

    print(f"  Solid fraction: {avg_solid_frac:.3f} ± {std_solid_frac:.3f}")

    return avg_solid_frac, std_solid_frac


def calculate_solid_fraction(atoms, cutoff=3.0, coord_threshold=10):
    """
    Calculate solid fraction using coordination number

    FCC crystals have 12 nearest neighbors
    Liquid has fewer and more variable coordination
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(atoms.positions, boxsize=atoms.cell.diagonal())

    n_solid = 0
    n_total = len(atoms)

    for i in range(n_total):
        # Find neighbors within cutoff
        indices = tree.query_ball_point(atoms.positions[i], cutoff)

        # Coordination number (excluding self)
        coord = len(indices) - 1

        # Classify as solid if coordination ~ 12
        if coord >= coord_threshold:
            n_solid += 1

    solid_fraction = n_solid / n_total

    return solid_fraction


def determine_melting_point(temperatures, solid_fractions):
    """
    Determine melting point from solid fraction vs temperature

    Melting point ≈ temperature where solid_fraction = 0.5
    """
    print("\n" + "="*70)
    print("Determining Melting Point")
    print("="*70)

    # Interpolate to find T where solid_frac = 0.5
    if min(solid_fractions) < 0.5 < max(solid_fractions):
        T_melt = np.interp(0.5, solid_fractions[::-1], temperatures[::-1])

        print(f"\nPredicted melting point: {T_melt:.0f} K")
        print(f"Experimental value (Cu): 1358 K")
        print(f"Error: {abs(T_melt - 1358):.0f} K ({abs(T_melt-1358)/1358*100:.1f}%)")
    else:
        print("\nWarning: Could not determine melting point!")
        print("Solid fraction range does not cross 0.5")
        print("Suggestions:")
        print("  - Expand temperature range")
        print("  - Run longer simulations for better equilibration")
        T_melt = None

    print("="*70)

    return T_melt


def plot_melting_curve(temperatures, solid_fractions, T_melt=None,
                       output='melting_curve.png'):
    """Plot solid fraction vs temperature"""

    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot data
    ax.plot(temperatures, solid_fractions, 'bo-', markersize=10,
           linewidth=2, label='Simulation data')

    # Melting point line
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5,
              label='Solid fraction = 0.5')

    # Mark predicted melting point
    if T_melt is not None:
        ax.axvline(x=T_melt, color='red', linestyle='--', linewidth=2,
                  label=f'T_melt = {T_melt:.0f} K (predicted)')

    # Experimental melting point
    ax.axvline(x=1358, color='green', linestyle=':', linewidth=2,
              label='T_melt = 1358 K (experimental)')

    # Formatting
    ax.set_xlabel('Temperature (K)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Solid Fraction', fontsize=14, fontweight='bold')
    ax.set_title('Copper Melting Point - Two-Phase Coexistence Method',
                fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3)

    ax.set_ylim([-0.05, 1.05])

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"\n✓ Melting curve saved to {output}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Cu melting point prediction using NEP',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--nep_model', type=str, default='nep_cu.txt',
                       help='Path to NEP model')
    parser.add_argument('--size', type=int, nargs=3, default=[8, 8, 60],
                       help='Supercell size (nx ny nz)')
    parser.add_argument('--temp_range', type=float, nargs=3,
                       default=[1200, 1500, 7],
                       help='Temperature range: start end n_points')
    parser.add_argument('--n_steps', type=int, default=50000,
                       help='MD steps per temperature')
    parser.add_argument('--timestep', type=float, default=1.0,
                       help='MD timestep (fs)')

    args = parser.parse_args()

    print("="*70)
    print("Copper Melting Point Prediction")
    print("Two-Phase Coexistence Method")
    print("="*70)

    # Generate temperature points
    T_start, T_end, n_temps = args.temp_range
    temperatures = np.linspace(T_start, T_end, int(n_temps))

    print(f"\nTemperatures to simulate: {temperatures}")

    # Create initial structure
    atoms_initial = create_solid_liquid_interface(
        size=tuple(args.size)
    )

    # Run simulations at each temperature
    results = {
        'temperatures': [],
        'solid_fractions': [],
        'solid_frac_errors': []
    }

    for T in temperatures:
        print("\n" + "="*70)
        print(f"Temperature: {T:.0f} K")
        print("="*70)

        # Make a copy for this temperature
        atoms = atoms_initial.copy()

        # Run simulation
        traj_file = run_coexistence_simulation(
            atoms, T,
            nep_model=args.nep_model,
            n_steps=args.n_steps,
            timestep=args.timestep
        )

        # Analyze
        solid_frac, solid_err = analyze_phase_fractions(traj_file)

        results['temperatures'].append(T)
        results['solid_fractions'].append(solid_frac)
        results['solid_frac_errors'].append(solid_err)

    # Convert to arrays
    temperatures = np.array(results['temperatures'])
    solid_fractions = np.array(results['solid_fractions'])

    # Determine melting point
    T_melt = determine_melting_point(temperatures, solid_fractions)

    # Plot
    plot_melting_curve(temperatures, solid_fractions, T_melt,
                      output='melting_curve.png')

    # Save results
    np.savetxt(
        'melting_results.txt',
        np.column_stack([temperatures, solid_fractions]),
        header='temperature(K) solid_fraction',
        fmt='%.2f %.4f'
    )

    print("\n" + "="*70)
    print("Simulation Complete!")
    print("="*70)
    print("Output files:")
    print("  - coexistence_*.traj  (MD trajectories)")
    print("  - melting_results.txt")
    print("  - melting_curve.png")
    print("="*70)


if __name__ == '__main__':
    main()
