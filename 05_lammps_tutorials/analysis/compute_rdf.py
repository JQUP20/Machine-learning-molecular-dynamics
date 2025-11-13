#!/usr/bin/env python3
"""
LAMMPS Analysis: Radial Distribution Function (RDF)

Compute and plot radial distribution function from LAMMPS trajectory.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
import sys
import argparse


def compute_rdf(positions: np.ndarray, box_size: np.ndarray,
                r_max: float = 10.0, n_bins: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute radial distribution function g(r)

    Args:
        positions: Atomic positions, shape (n_atoms, 3)
        box_size: Box dimensions, shape (3,)
        r_max: Maximum distance for RDF
        n_bins: Number of bins

    Returns:
        r: Bin centers
        g_r: RDF values
    """
    n_atoms = len(positions)

    # Bin setup
    dr = r_max / n_bins
    r_bins = np.linspace(0, r_max, n_bins + 1)
    r = (r_bins[:-1] + r_bins[1:]) / 2
    hist = np.zeros(n_bins)

    # Compute pairwise distances with PBC
    for i in range(n_atoms):
        delta = positions - positions[i]
        delta = delta - box_size * np.round(delta / box_size)
        distances = np.sqrt(np.sum(delta**2, axis=1))
        distances = distances[distances > 1e-6]  # Exclude self
        hist_temp, _ = np.histogram(distances, bins=r_bins)
        hist += hist_temp

    # Normalize
    volume = np.prod(box_size)
    number_density = n_atoms / volume
    n_pairs = n_atoms * (n_atoms - 1) / 2
    shell_volumes = 4/3 * np.pi * (r_bins[1:]**3 - r_bins[:-1]**3)
    g_r = hist / (2 * n_pairs * shell_volumes * number_density)

    return r, g_r


def read_lammps_dump(filename: str, frame: int = -1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read LAMMPS dump file

    Args:
        filename: LAMMPS dump file
        frame: Frame to read (-1 for last)

    Returns:
        positions: Atomic positions
        box_size: Box dimensions
    """
    with open(filename, 'r') as f:
        lines = f.readlines()

    # Find timesteps
    timestep_lines = [i for i, line in enumerate(lines) if 'ITEM: TIMESTEP' in line]
    if frame == -1:
        frame_idx = len(timestep_lines) - 1
    else:
        frame_idx = frame

    start_line = timestep_lines[frame_idx]
    n_atoms = int(lines[start_line + 3])

    # Parse box bounds
    box_line_start = start_line + 5
    x_bounds = list(map(float, lines[box_line_start].split()))
    y_bounds = list(map(float, lines[box_line_start + 1].split()))
    z_bounds = list(map(float, lines[box_line_start + 2].split()))
    box_size = np.array([x_bounds[1] - x_bounds[0],
                        y_bounds[1] - y_bounds[0],
                        z_bounds[1] - z_bounds[0]])

    # Parse atoms
    atom_line_start = start_line + 9
    positions = []
    for i in range(n_atoms):
        parts = lines[atom_line_start + i].split()
        x, y, z = map(float, parts[2:5])
        positions.append([x, y, z])

    return np.array(positions), box_size


def plot_rdf(r: np.ndarray, g_r: np.ndarray, title: str = "Radial Distribution Function",
             save_file: str = None):
    """Plot RDF"""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(r, g_r, 'b-', linewidth=2)
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3, label='Ideal gas')
    ax.set_xlabel('Distance r (Å)', fontsize=12)
    ax.set_ylabel('g(r)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    if save_file:
        plt.savefig(save_file, dpi=300)
        print(f"Plot saved to {save_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Compute RDF from LAMMPS dump')
    parser.add_argument('dumpfile', help='LAMMPS dump file')
    parser.add_argument('-o', '--output', default='rdf.png', help='Output plot file')
    parser.add_argument('-f', '--frame', type=int, default=-1, help='Frame to analyze')
    parser.add_argument('--rmax', type=float, default=10.0, help='Maximum r value')
    parser.add_argument('--bins', type=int, default=200, help='Number of bins')

    args = parser.parse_args()

    print(f"Reading LAMMPS dump file: {args.dumpfile}")
    positions, box_size = read_lammps_dump(args.dumpfile, args.frame)
    print(f"Read {len(positions)} atoms, box size: {box_size}")

    print("\nComputing RDF...")
    r, g_r = compute_rdf(positions, box_size, r_max=args.rmax, n_bins=args.bins)

    # Find peaks
    peaks = []
    for i in range(1, len(g_r) - 1):
        if g_r[i] > g_r[i-1] and g_r[i] > g_r[i+1] and g_r[i] > 0.5:
            peaks.append((r[i], g_r[i]))

    print(f"\nFound {len(peaks)} peaks:")
    for i, (r_peak, g_peak) in enumerate(peaks[:5]):
        print(f"  Peak {i+1}: r = {r_peak:.3f} Å, g(r) = {g_peak:.3f}")

    # Plot
    plot_rdf(r, g_r, save_file=args.output)

    # Save data
    data_file = args.output.replace('.png', '.dat')
    np.savetxt(data_file, np.column_stack([r, g_r]),
               header='r(Angstrom)  g(r)', fmt='%.6f')
    print(f"Data saved to {data_file}")


if __name__ == "__main__":
    main()
