#!/usr/bin/env python3
"""
Mean Square Displacement (MSD) and Diffusion Coefficient Calculator

Calculates MSD(t) and extracts diffusion coefficients from MD trajectories.
Supports:
- Total MSD
- Per-species MSD (for alloys)
- Einstein relation: D = lim(t→∞) MSD/(6t)

Usage:
    python plot_msd.py --traj trajectory.xyz --timestep 1.0 --temperature 1000
    python plot_msd.py --traj traj.traj --species Cu Ni --timestep 2.0

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pathlib import Path

from ase.io import read

rcParams['font.size'] = 12


def unwrap_positions(positions_wrapped, cell):
    """
    Unwrap positions across periodic boundaries

    Parameters:
    -----------
    positions_wrapped : np.array
        Wrapped positions (n_frames, n_atoms, 3)
    cell : np.array
        Cell dimensions (3,)

    Returns:
    --------
    positions_unwrapped : np.array
        Unwrapped positions
    """
    n_frames, n_atoms, _ = positions_wrapped.shape

    positions_unwrapped = np.zeros_like(positions_wrapped)
    positions_unwrapped[0] = positions_wrapped[0]

    for i in range(1, n_frames):
        delta = positions_wrapped[i] - positions_wrapped[i-1]

        # Apply minimum image convention to detect jumps
        delta -= np.rint(delta / cell) * cell

        # Accumulate unwrapped positions
        positions_unwrapped[i] = positions_unwrapped[i-1] + delta

    return positions_unwrapped


def calculate_msd(atoms_list, species=None, unwrap=True):
    """
    Calculate mean square displacement

    MSD(t) = <|r(t) - r(0)|²>

    Parameters:
    -----------
    atoms_list : list of ase.Atoms
        Trajectory
    species : str, optional
        Calculate MSD for specific species
    unwrap : bool
        Whether to unwrap periodic boundaries

    Returns:
    --------
    msd : np.array
        MSD at each time step (Ų)
    """
    print(f"Calculating MSD...")
    print(f"  Frames: {len(atoms_list)}")

    if species:
        print(f"  Species: {species}")

    n_frames = len(atoms_list)

    # Get atom indices
    if species:
        mask = np.array([atom.symbol == species for atom in atoms_list[0]])
        n_atoms = np.sum(mask)
        print(f"  Selected atoms: {n_atoms}")
    else:
        mask = np.ones(len(atoms_list[0]), dtype=bool)
        n_atoms = len(atoms_list[0])
        print(f"  Total atoms: {n_atoms}")

    # Extract positions
    positions = np.array([atoms.positions[mask] for atoms in atoms_list])

    # Unwrap if requested
    if unwrap:
        print("  Unwrapping positions...")
        cell = atoms_list[0].cell.diagonal()
        positions = unwrap_positions(positions, cell)

    # Calculate MSD
    print("  Computing MSD...")
    msd = np.zeros(n_frames)

    for t in range(n_frames):
        displacement = positions[t] - positions[0]
        msd[t] = np.mean(np.sum(displacement**2, axis=1))

        if t % (n_frames // 10) == 0:
            print(f"    Progress: {t}/{n_frames}")

    print(f"  ✓ MSD calculated")

    return msd


def calculate_diffusion_coefficient(time, msd, fit_range=(0.2, 0.8),
                                    temperature=None):
    """
    Calculate diffusion coefficient from MSD

    Einstein relation (3D): MSD = 6Dt
    Therefore: D = slope / 6

    Parameters:
    -----------
    time : np.array
        Time array (ps)
    msd : np.array
        MSD array (Ų)
    fit_range : tuple
        Fraction of data to use for linear fit
    temperature : float, optional
        Temperature (K) for reporting

    Returns:
    --------
    D : float
        Diffusion coefficient (cm²/s)
    fit_indices : tuple
        (start_idx, end_idx) used for fitting
    """
    print("\n" + "="*70)
    print("Calculating Diffusion Coefficient")
    print("="*70)

    # Select linear region
    start_idx = int(len(time) * fit_range[0])
    end_idx = int(len(time) * fit_range[1])

    time_fit = time[start_idx:end_idx]
    msd_fit = msd[start_idx:end_idx]

    # Linear fit: MSD = 6Dt
    slope, intercept = np.polyfit(time_fit, msd_fit, 1)

    # D in Ų/ps
    D_angstrom_ps = slope / 6

    # Convert to cm²/s
    # 1 Ų/ps = 1e-16 m²/(1e-12 s) = 1e-4 m²/s = 1e-4 cm²/s
    D_cm2_s = D_angstrom_ps * 1e-4

    print(f"\nLinear fit range: {time_fit[0]:.2f} - {time_fit[-1]:.2f} ps")
    print(f"Slope: {slope:.4f} Ų/ps")
    print(f"Intercept: {intercept:.4f} Ų")

    print(f"\nDiffusion coefficient:")
    print(f"  D = {D_angstrom_ps:.4e} Ų/ps")
    print(f"  D = {D_cm2_s:.4e} cm²/s")

    if temperature:
        print(f"\nAt T = {temperature} K")

    print("="*70)

    return D_cm2_s, D_angstrom_ps, (start_idx, end_idx)


def plot_msd(time, msd, D=None, fit_indices=None, species=None,
            temperature=None, output='msd.png'):
    """
    Plot MSD with diffusion coefficient annotation

    Parameters:
    -----------
    time : np.array
        Time (ps)
    msd : np.array
        MSD (Ų)
    D : float, optional
        Diffusion coefficient (Ų/ps)
    fit_indices : tuple, optional
        (start, end) indices used for linear fit
    species : str, optional
        Species name for labeling
    temperature : float, optional
        Temperature (K)
    output : str
        Output filename
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Linear plot
    if species:
        label = f"MSD ({species})"
    else:
        label = "MSD"

    ax1.plot(time, msd, 'b-', linewidth=2, label=label)

    # Show linear fit region
    if D is not None and fit_indices is not None:
        start, end = fit_indices
        time_fit = time[start:end]
        msd_fit = 6 * D * time_fit

        ax1.plot(time_fit, msd_fit, 'r--', linewidth=2,
                label=f'Linear fit: D = {D:.4e} Ų/ps')

    ax1.set_xlabel('Time (ps)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('MSD (Ų)', fontsize=14, fontweight='bold')

    title = 'Mean Square Displacement'
    if temperature:
        title += f' (T = {temperature} K)'

    ax1.set_title(title, fontsize=16, fontweight='bold')
    ax1.legend(loc='best', fontsize=11, frameon=True, shadow=True)
    ax1.grid(True, alpha=0.3)

    # Log-log plot (to check diffusion mechanism)
    ax2.loglog(time[1:], msd[1:], 'b-', linewidth=2)

    # Reference lines for different mechanisms
    time_ref = time[1:]
    # Normal diffusion: MSD ∝ t^1
    msd_ref_normal = time_ref * msd[len(msd)//2] / time[len(time)//2]
    ax2.plot(time_ref, msd_ref_normal, 'r--', alpha=0.5,
            linewidth=1.5, label='Slope = 1 (normal diffusion)')

    # Subdiffusion: MSD ∝ t^0.5
    msd_ref_sub = np.sqrt(time_ref) * msd[len(msd)//2] / np.sqrt(time[len(time)//2])
    ax2.plot(time_ref, msd_ref_sub, 'g--', alpha=0.5,
            linewidth=1.5, label='Slope = 0.5 (subdiffusion)')

    # Superdiffusion: MSD ∝ t^2
    if time[-1] > time[0]:
        scale = msd[len(msd)//2] / (time[len(time)//2]**2)
        msd_ref_super = time_ref**2 * scale
        # Only plot if reasonable
        if msd_ref_super[-1] < msd[-1] * 100:
            ax2.plot(time_ref, msd_ref_super, 'm--', alpha=0.5,
                    linewidth=1.5, label='Slope = 2 (ballistic)')

    ax2.set_xlabel('Time (ps)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('MSD (Ų)', fontsize=14, fontweight='bold')
    ax2.set_title('MSD (log-log scale)', fontsize=16, fontweight='bold')
    ax2.legend(loc='best', fontsize=10, frameon=True)
    ax2.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"\n✓ MSD plot saved to {output}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Calculate MSD and diffusion coefficient',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--traj', type=str, required=True,
                       help='Trajectory file')
    parser.add_argument('--timestep', type=float, required=True,
                       help='MD timestep (fs)')
    parser.add_argument('--temperature', type=float,
                       help='Temperature (K)')
    parser.add_argument('--species', type=str, nargs='+',
                       help='Calculate MSD for specific species')
    parser.add_argument('--fit_range', type=float, nargs=2,
                       default=[0.2, 0.8],
                       help='Fraction range for linear fit')
    parser.add_argument('--output', type=str, default='msd.png',
                       help='Output plot filename')
    parser.add_argument('--skip', type=int, default=1,
                       help='Use every nth frame')
    parser.add_argument('--no_unwrap', action='store_true',
                       help='Do not unwrap periodic boundaries')

    args = parser.parse_args()

    print("="*70)
    print("MSD and Diffusion Coefficient Calculator")
    print("="*70)

    # Read trajectory
    print(f"\nReading trajectory: {args.traj}")
    traj = read(args.traj, index=f'::{args.skip}')

    if not isinstance(traj, list):
        traj = [traj]

    print(f"  ✓ Loaded {len(traj)} frames")

    # Time array
    time = np.arange(len(traj)) * args.timestep * args.skip / 1000  # ps

    print(f"  ✓ Total time: {time[-1]:.2f} ps")
    print(f"  ✓ Time resolution: {time[1]-time[0]:.4f} ps")

    # Calculate MSD
    if args.species:
        # Per-species MSD
        for species in args.species:
            print(f"\n{'='*70}")
            print(f"Species: {species}")
            print(f"{'='*70}")

            msd = calculate_msd(traj, species=species,
                              unwrap=not args.no_unwrap)

            # Calculate D
            D_cm2_s, D_ang_ps, fit_idx = calculate_diffusion_coefficient(
                time, msd,
                fit_range=tuple(args.fit_range),
                temperature=args.temperature
            )

            # Plot
            output = f"msd_{species}.png"
            plot_msd(time, msd, D=D_ang_ps, fit_indices=fit_idx,
                    species=species, temperature=args.temperature,
                    output=output)

            # Save data
            np.savetxt(
                f'msd_{species}.txt',
                np.column_stack([time, msd]),
                header=f'time(ps) msd(Angstrom^2) D={D_cm2_s:.4e}cm^2/s',
                fmt='%.6f'
            )

    else:
        # Total MSD
        msd = calculate_msd(traj, unwrap=not args.no_unwrap)

        # Calculate D
        D_cm2_s, D_ang_ps, fit_idx = calculate_diffusion_coefficient(
            time, msd,
            fit_range=tuple(args.fit_range),
            temperature=args.temperature
        )

        # Plot
        plot_msd(time, msd, D=D_ang_ps, fit_indices=fit_idx,
                temperature=args.temperature, output=args.output)

        # Save data
        np.savetxt(
            'msd.txt',
            np.column_stack([time, msd]),
            header=f'time(ps) msd(Angstrom^2) D={D_cm2_s:.4e}cm^2/s',
            fmt='%.6f'
        )

    print("\n" + "="*70)
    print("MSD calculation complete!")
    print("="*70)


if __name__ == '__main__':
    main()
