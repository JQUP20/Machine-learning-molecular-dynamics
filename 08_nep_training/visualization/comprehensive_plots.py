#!/usr/bin/env python3
"""
Comprehensive Publication-Quality Plots for Metal Simulations

Creates multi-panel figures combining:
- Stress-strain curves
- Energy evolution
- Temperature distribution
- RDF
- MSD
- Structural snapshots

Usage:
    python comprehensive_plots.py --traj trajectory.traj --stress_strain results.txt
    python comprehensive_plots.py --config plot_config.yaml

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import rcParams
from pathlib import Path

from ase.io import read

# Set publication style
rcParams['font.family'] = 'sans-serif'
rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 12
rcParams['axes.titlesize'] = 13
rcParams['xtick.labelsize'] = 10
rcParams['ytick.labelsize'] = 10
rcParams['legend.fontsize'] = 9
rcParams['figure.dpi'] = 150


def load_data(data_dict):
    """Load data from files specified in dictionary"""
    loaded = {}

    for key, filepath in data_dict.items():
        if filepath and Path(filepath).exists():
            try:
                loaded[key] = np.loadtxt(filepath)
                print(f"  ✓ Loaded {key}: {filepath}")
            except Exception as e:
                print(f"  ✗ Failed to load {key}: {e}")
                loaded[key] = None
        else:
            loaded[key] = None

    return loaded


def create_6_panel_figure(data_dict, title='Comprehensive Analysis',
                          output='comprehensive_analysis.png'):
    """
    Create 6-panel publication figure

    Panels:
    1. Stress-strain curve
    2. Energy evolution
    3. Temperature distribution
    4. RDF
    5. MSD
    6. Volume/structural property

    Parameters:
    -----------
    data_dict : dict
        Dictionary with data arrays
    title : str
        Figure title
    output : str
        Output filename
    """
    print(f"\nCreating 6-panel figure...")

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

    # Panel 1: Stress-Strain
    ax1 = fig.add_subplot(gs[0, 0])
    if data_dict.get('stress_strain') is not None:
        ss_data = data_dict['stress_strain']
        strain = ss_data[:, 0] * 100  # Convert to %
        stress = ss_data[:, 1]

        ax1.plot(strain, stress, 'b-', linewidth=2)
        ax1.set_xlabel('Strain (%)', fontweight='bold')
        ax1.set_ylabel('Stress (GPa)', fontweight='bold')
        ax1.set_title('(a) Stress-Strain Curve', fontweight='bold', loc='left')
        ax1.grid(True, alpha=0.3, linestyle='--')

        # Mark yield point (simple: max curvature)
        if len(stress) > 10:
            curvature = np.abs(np.gradient(np.gradient(stress, strain), strain))
            yield_idx = np.argmax(curvature[:len(stress)//2])
            ax1.plot(strain[yield_idx], stress[yield_idx], 'ro',
                    markersize=8, label='Yield point')
            ax1.legend()
    else:
        ax1.text(0.5, 0.5, 'No stress-strain data',
                ha='center', va='center', transform=ax1.transAxes)
        ax1.set_title('(a) Stress-Strain Curve', fontweight='bold', loc='left')

    # Panel 2: Energy Evolution
    ax2 = fig.add_subplot(gs[0, 1])
    if data_dict.get('energy') is not None:
        energy_data = data_dict['energy']
        if energy_data.ndim == 1:
            time = np.arange(len(energy_data))
            energy = energy_data
        else:
            time = energy_data[:, 0]
            energy = energy_data[:, 1]

        ax2.plot(time, energy, 'g-', linewidth=1.5)
        ax2.set_xlabel('Time (ps)', fontweight='bold')
        ax2.set_ylabel('Energy (eV/atom)', fontweight='bold')
        ax2.set_title('(b) Energy Evolution', fontweight='bold', loc='left')
        ax2.grid(True, alpha=0.3, linestyle='--')

        # Show energy drift
        if len(energy) > 100:
            energy_drift = (energy[-100:].mean() - energy[:100].mean())
            ax2.text(0.95, 0.95, f'Drift: {energy_drift:.2e} eV',
                    transform=ax2.transAxes, ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    fontsize=9)
    else:
        ax2.text(0.5, 0.5, 'No energy data',
                ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('(b) Energy Evolution', fontweight='bold', loc='left')

    # Panel 3: Temperature Distribution
    ax3 = fig.add_subplot(gs[0, 2])
    if data_dict.get('temperature') is not None:
        temp_data = data_dict['temperature']
        if temp_data.ndim == 1:
            temperatures = temp_data
        else:
            temperatures = temp_data[:, 1]

        ax3.hist(temperatures, bins=50, color='orange', alpha=0.7, edgecolor='black')
        ax3.axvline(temperatures.mean(), color='r', linestyle='--',
                   linewidth=2, label=f'Mean: {temperatures.mean():.1f} K')
        ax3.set_xlabel('Temperature (K)', fontweight='bold')
        ax3.set_ylabel('Frequency', fontweight='bold')
        ax3.set_title('(c) Temperature Distribution', fontweight='bold', loc='left')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
    else:
        ax3.text(0.5, 0.5, 'No temperature data',
                ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('(c) Temperature Distribution', fontweight='bold', loc='left')

    # Panel 4: RDF
    ax4 = fig.add_subplot(gs[1, 0])
    if data_dict.get('rdf') is not None:
        rdf_data = data_dict['rdf']
        r = rdf_data[:, 0]
        g_r = rdf_data[:, 1]

        ax4.plot(r, g_r, 'b-', linewidth=2)
        ax4.axhline(y=1.0, color='k', linestyle='--', alpha=0.5)
        ax4.set_xlabel('Distance r (Å)', fontweight='bold')
        ax4.set_ylabel('g(r)', fontweight='bold')
        ax4.set_title('(d) Radial Distribution Function', fontweight='bold', loc='left')
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim([0, r.max()])
    else:
        ax4.text(0.5, 0.5, 'No RDF data',
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('(d) Radial Distribution Function', fontweight='bold', loc='left')

    # Panel 5: MSD
    ax5 = fig.add_subplot(gs[1, 1])
    if data_dict.get('msd') is not None:
        msd_data = data_dict['msd']
        time = msd_data[:, 0]
        msd = msd_data[:, 1]

        ax5.plot(time, msd, 'purple', linewidth=2)

        # Linear fit for diffusion coefficient
        if len(time) > 20:
            fit_start = int(len(time) * 0.2)
            fit_end = int(len(time) * 0.8)
            slope = np.polyfit(time[fit_start:fit_end], msd[fit_start:fit_end], 1)[0]
            D = slope / 6  # 3D diffusion
            ax5.plot(time[fit_start:fit_end], slope * time[fit_start:fit_end],
                    'r--', linewidth=1.5, label=f'D = {D:.2e} Ų/ps')
            ax5.legend()

        ax5.set_xlabel('Time (ps)', fontweight='bold')
        ax5.set_ylabel('MSD (Ų)', fontweight='bold')
        ax5.set_title('(e) Mean Square Displacement', fontweight='bold', loc='left')
        ax5.grid(True, alpha=0.3)
    else:
        ax5.text(0.5, 0.5, 'No MSD data',
                ha='center', va='center', transform=ax5.transAxes)
        ax5.set_title('(e) Mean Square Displacement', fontweight='bold', loc='left')

    # Panel 6: Volume or other property
    ax6 = fig.add_subplot(gs[1, 2])
    if data_dict.get('volume') is not None:
        vol_data = data_dict['volume']
        if vol_data.ndim == 1:
            time = np.arange(len(vol_data))
            volume = vol_data
        else:
            time = vol_data[:, 0]
            volume = vol_data[:, 1]

        ax6.plot(time, volume, 'brown', linewidth=1.5)
        ax6.set_xlabel('Time (ps)', fontweight='bold')
        ax6.set_ylabel('Volume (ų)', fontweight='bold')
        ax6.set_title('(f) Cell Volume Evolution', fontweight='bold', loc='left')
        ax6.grid(True, alpha=0.3)

        # Volume change
        vol_change = (volume[-100:].mean() - volume[:100].mean()) / volume[:100].mean() * 100
        ax6.text(0.95, 0.95, f'ΔV/V₀: {vol_change:.2f}%',
                transform=ax6.transAxes, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
                fontsize=9)
    else:
        ax6.text(0.5, 0.5, 'No volume data',
                ha='center', va='center', transform=ax6.transAxes)
        ax6.set_title('(f) Cell Volume', fontweight='bold', loc='left')

    # Main title
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)

    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"  ✓ Figure saved to {output}")

    plt.close()


def create_trajectory_snapshots(traj_file, output='snapshots.png',
                                n_snapshots=6):
    """
    Create snapshots from trajectory at different times

    Parameters:
    -----------
    traj_file : str
        Trajectory file
    output : str
        Output filename
    n_snapshots : int
        Number of snapshots
    """
    try:
        from ase.visualize.plot import plot_atoms
    except ImportError:
        print("  Warning: Cannot create snapshots (ASE plot not available)")
        return

    print(f"\nCreating trajectory snapshots...")

    traj = read(traj_file, index=':')
    if not isinstance(traj, list):
        traj = [traj]

    # Select frames
    indices = np.linspace(0, len(traj)-1, n_snapshots, dtype=int)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, idx in enumerate(indices):
        ax = axes[i]
        atoms = traj[idx]

        try:
            plot_atoms(atoms, ax, radii=0.5, rotation=('10x,10y,0z'))
            ax.set_title(f'Frame {idx} (t = {idx/len(traj)*100:.1f}%)',
                        fontweight='bold')
        except Exception as e:
            ax.text(0.5, 0.5, f'Frame {idx}\n(visualization error)',
                   ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches='tight')
    print(f"  ✓ Snapshots saved to {output}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Create comprehensive publication-quality plots',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--stress_strain', type=str,
                       help='Stress-strain data file')
    parser.add_argument('--energy', type=str,
                       help='Energy evolution file')
    parser.add_argument('--temperature', type=str,
                       help='Temperature data file')
    parser.add_argument('--rdf', type=str,
                       help='RDF data file')
    parser.add_argument('--msd', type=str,
                       help='MSD data file')
    parser.add_argument('--volume', type=str,
                       help='Volume data file')
    parser.add_argument('--traj', type=str,
                       help='Trajectory file for snapshots')
    parser.add_argument('--title', type=str,
                       default='Comprehensive Molecular Dynamics Analysis',
                       help='Figure title')
    parser.add_argument('--output', type=str,
                       default='comprehensive_analysis.png',
                       help='Output filename')
    parser.add_argument('--snapshots', action='store_true',
                       help='Also create trajectory snapshots')

    args = parser.parse_args()

    print("="*70)
    print("Comprehensive Plot Generator")
    print("="*70)

    # Collect data
    print("\nLoading data files...")
    data_files = {
        'stress_strain': args.stress_strain,
        'energy': args.energy,
        'temperature': args.temperature,
        'rdf': args.rdf,
        'msd': args.msd,
        'volume': args.volume
    }

    data = load_data(data_files)

    # Create main figure
    create_6_panel_figure(data, title=args.title, output=args.output)

    # Create snapshots if requested
    if args.snapshots and args.traj:
        create_trajectory_snapshots(args.traj, output='trajectory_snapshots.png')

    print("\n" + "="*70)
    print("Plotting complete!")
    print("="*70)
    print(f"Output: {args.output}")

    if args.snapshots:
        print(f"Snapshots: trajectory_snapshots.png")


if __name__ == '__main__':
    main()
