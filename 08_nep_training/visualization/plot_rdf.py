#!/usr/bin/env python3
"""
Radial Distribution Function (RDF) Calculator and Plotter

Calculates and plots g(r) from MD trajectories with support for:
- Total RDF
- Partial RDFs (for alloys)
- Multiple trajectory comparison

Usage:
    python plot_rdf.py --traj trajectory.xyz --rmax 10.0
    python plot_rdf.py --traj traj.traj --species Cu Ni --partial

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pathlib import Path

from ase.io import read
from scipy.spatial.distance import pdist, squareform
from scipy.signal import find_peaks

rcParams['font.size'] = 12


def calculate_rdf(atoms_list, rmax=10.0, nbins=200, species_pair=None):
    """
    Calculate radial distribution function

    Parameters:
    -----------
    atoms_list : list of ase.Atoms
        Trajectory frames
    rmax : float
        Maximum distance (Å)
    nbins : int
        Number of bins
    species_pair : tuple, optional
        (species1, species2) for partial RDF

    Returns:
    --------
    r, g(r) : np.arrays
        Distance and RDF
    """
    print(f"Calculating RDF...")
    print(f"  Frames: {len(atoms_list)}")
    print(f"  r_max: {rmax} Å")
    print(f"  Bins: {nbins}")

    if species_pair:
        print(f"  Partial RDF: {species_pair[0]}-{species_pair[1]}")

    # Bin setup
    bin_edges = np.linspace(0, rmax, nbins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    dr = bin_edges[1] - bin_edges[0]

    rdf = np.zeros(nbins)
    n_pairs = 0

    for frame_idx, atoms in enumerate(atoms_list):
        if frame_idx % max(1, len(atoms_list)//10) == 0:
            print(f"  Processing frame {frame_idx}/{len(atoms_list)}...")

        positions = atoms.positions
        cell = atoms.cell.diagonal()

        # Select atoms for partial RDF
        if species_pair:
            species1, species2 = species_pair
            mask1 = np.array([atom.symbol == species1 for atom in atoms])
            mask2 = np.array([atom.symbol == species2 for atom in atoms])

            indices1 = np.where(mask1)[0]
            indices2 = np.where(mask2)[0]

            # Calculate distances between species1 and species2
            for i in indices1:
                for j in indices2:
                    if species1 == species2 and i >= j:
                        continue  # Avoid double counting

                    # Minimum image convention
                    dr_vec = positions[j] - positions[i]
                    dr_vec -= np.rint(dr_vec / cell) * cell
                    dist = np.linalg.norm(dr_vec)

                    if dist < rmax:
                        bin_idx = int(dist / dr)
                        if bin_idx < nbins:
                            rdf[bin_idx] += 1
                            n_pairs += 1

            # Normalization factor
            n1 = len(indices1)
            n2 = len(indices2) if species1 != species2 else len(indices2) - 1

        else:
            # Total RDF
            n_atoms = len(atoms)

            for i in range(n_atoms):
                for j in range(i+1, n_atoms):
                    # Minimum image convention
                    dr_vec = positions[j] - positions[i]
                    dr_vec -= np.rint(dr_vec / cell) * cell
                    dist = np.linalg.norm(dr_vec)

                    if dist < rmax:
                        bin_idx = int(dist / dr)
                        if bin_idx < nbins:
                            rdf[bin_idx] += 2  # Count both i-j and j-i
                            n_pairs += 2

    # Normalize
    volume = atoms_list[0].get_volume()
    n_atoms = len(atoms_list[0])
    n_frames = len(atoms_list)

    for i, r in enumerate(bin_centers):
        if r > 0:
            shell_volume = 4 * np.pi * r**2 * dr
            rdf[i] /= (n_atoms * n_frames * shell_volume / volume)

    print(f"  ✓ RDF calculated")

    return bin_centers, rdf


def plot_rdf(r, g_r, species_pair=None, output='rdf.png',
             mark_peaks=True, n_peaks=5):
    """
    Plot RDF with peak identification

    Parameters:
    -----------
    r : np.array
        Distance array
    g_r : np.array
        RDF values
    species_pair : tuple, optional
        Species pair for labeling
    output : str
        Output filename
    mark_peaks : bool
        Whether to mark and label peaks
    n_peaks : int
        Number of peaks to mark
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot RDF
    if species_pair:
        label = f"g$_{{{species_pair[0]}-{species_pair[1]}}}$(r)"
    else:
        label = "g(r)"

    ax.plot(r, g_r, 'b-', linewidth=2, label=label)

    # Reference line at g(r) = 1
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5,
              label='g(r) = 1 (ideal gas)')

    # Mark peaks
    if mark_peaks:
        peaks, properties = find_peaks(g_r, height=0.5, distance=5)

        # Sort by height and take top n_peaks
        peak_heights = g_r[peaks]
        top_peaks = peaks[np.argsort(peak_heights)[-n_peaks:]]

        for peak in top_peaks:
            ax.plot(r[peak], g_r[peak], 'ro', markersize=10, zorder=5)
            ax.annotate(
                f'{r[peak]:.2f} Å',
                xy=(r[peak], g_r[peak]),
                xytext=(r[peak] + 0.3, g_r[peak] + 0.2),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                fontsize=11,
                fontweight='bold'
            )

        # Calculate coordination number for first peak
        if len(top_peaks) > 0:
            first_peak_idx = peaks[np.argmin(r[peaks])]
            # Find first minimum after first peak
            min_after_peak = first_peak_idx + np.argmin(g_r[first_peak_idx:first_peak_idx+20])

            # Integrate to get coordination number
            r_cut = r[min_after_peak]
            mask = r <= r_cut
            coord_number = 4 * np.pi * np.trapz(r[mask]**2 * g_r[mask], r[mask])

            ax.text(
                0.95, 0.95,
                f'First shell coordination: {coord_number:.1f}',
                transform=ax.transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=12
            )

    # Formatting
    ax.set_xlabel('Distance r (Å)', fontsize=14, fontweight='bold')
    ax.set_ylabel('g(r)', fontsize=14, fontweight='bold')

    if species_pair:
        title = f'Partial Radial Distribution Function: {species_pair[0]}-{species_pair[1]}'
    else:
        title = 'Radial Distribution Function'

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')

    ax.set_xlim([0, r.max()])
    ax.set_ylim([0, g_r.max() * 1.1])

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"\n✓ RDF plot saved to {output}")

    plt.close()


def plot_multiple_rdf(rdf_dict, output='rdf_comparison.png'):
    """
    Plot multiple RDFs on same plot

    Parameters:
    -----------
    rdf_dict : dict
        {label: (r, g_r)} dictionary
    output : str
        Output filename
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = plt.cm.tab10(np.linspace(0, 1, len(rdf_dict)))

    for (label, (r, g_r)), color in zip(rdf_dict.items(), colors):
        ax.plot(r, g_r, linewidth=2, label=label, color=color)

    # Reference line
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5,
              label='g(r) = 1')

    ax.set_xlabel('Distance r (Å)', fontsize=14, fontweight='bold')
    ax.set_ylabel('g(r)', fontsize=14, fontweight='bold')
    ax.set_title('RDF Comparison', fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"\n✓ RDF comparison saved to {output}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Calculate and plot RDF from trajectory',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--traj', type=str, required=True,
                       help='Trajectory file (xyz, traj, etc.)')
    parser.add_argument('--rmax', type=float, default=10.0,
                       help='Maximum r (Å)')
    parser.add_argument('--nbins', type=int, default=200,
                       help='Number of bins')
    parser.add_argument('--partial', action='store_true',
                       help='Calculate partial RDFs for alloy')
    parser.add_argument('--species', type=str, nargs='+',
                       help='Species for partial RDF (e.g., Cu Ni)')
    parser.add_argument('--output', type=str, default='rdf.png',
                       help='Output filename')
    parser.add_argument('--skip', type=int, default=1,
                       help='Use every nth frame')
    parser.add_argument('--mark_peaks', action='store_true', default=True,
                       help='Mark peak positions')

    args = parser.parse_args()

    print("="*70)
    print("RDF Calculator")
    print("="*70)

    # Read trajectory
    print(f"\nReading trajectory: {args.traj}")
    traj = read(args.traj, index=f'::{args.skip}')

    if not isinstance(traj, list):
        traj = [traj]

    print(f"  ✓ Loaded {len(traj)} frames")

    # Calculate RDF
    if args.partial and args.species:
        # Calculate partial RDFs
        rdf_dict = {}

        # Get unique species pairs
        species_list = args.species
        for i, sp1 in enumerate(species_list):
            for sp2 in species_list[i:]:
                pair = (sp1, sp2)
                print(f"\nCalculating partial RDF: {sp1}-{sp2}")

                r, g_r = calculate_rdf(
                    traj,
                    rmax=args.rmax,
                    nbins=args.nbins,
                    species_pair=pair
                )

                label = f"{sp1}-{sp2}"
                rdf_dict[label] = (r, g_r)

                # Save individual plot
                plot_rdf(r, g_r, species_pair=pair,
                        output=f'rdf_{sp1}_{sp2}.png',
                        mark_peaks=args.mark_peaks)

        # Plot comparison
        if len(rdf_dict) > 1:
            plot_multiple_rdf(rdf_dict, output='rdf_comparison.png')

    else:
        # Total RDF
        r, g_r = calculate_rdf(traj, rmax=args.rmax, nbins=args.nbins)

        # Save data
        np.savetxt(
            'rdf_data.txt',
            np.column_stack([r, g_r]),
            header='r(Angstrom) g(r)',
            fmt='%.6f'
        )

        # Plot
        plot_rdf(r, g_r, output=args.output, mark_peaks=args.mark_peaks)

    print("\n" + "="*70)
    print("RDF calculation complete!")
    print("="*70)


if __name__ == '__main__':
    main()
