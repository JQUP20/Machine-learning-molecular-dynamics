#!/usr/bin/env python3
"""
LAMMPS Analysis: Radial Distribution Function (RDF)

Compute and plot radial distribution function from LAMMPS trajectory.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List
import sys


def compute_rdf(positions: np.ndarray, box_size: np.ndarray,
                r_max: float = 10.0, n_bins: int = 200,
                atom_types: np.ndarray = None,
                type1: int = None, type2: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute radial distribution function g(r)

    Args:
        positions: Atomic positions, shape (n_atoms, 3)
        box_size: Box dimensions, shape (3,)
        r_max: Maximum distance for RDF
        n_bins: Number of bins
        atom_types: Atom type for each atom, shape (n_atoms,)
        type1: First atom type to consider (None = all)
        type2: Second atom type to consider (None = all)

    Returns:
        r: Bin centers
        g_r: RDF values
    """
    n_atoms = len(positions)

    # Select atoms by type
    if atom_types is not None and type1 is not None:
        mask1 = atom_types == type1
        pos1 = positions[mask1]
    else:
        pos1 = positions

    if atom_types is not None and type2 is not None:
        mask2 = atom_types == type2
        pos2 = positions[mask2]
    else:
        pos2 = positions

    # Bin setup
    dr = r_max / n_bins
    r_bins = np.linspace(0, r_max, n_bins + 1)
    r = (r_bins[:-1] + r_bins[1:]) / 2
    hist = np.zeros(n_bins)

    # Compute distances with periodic boundary conditions
    for i, p1 in enumerate(pos1):
        # Distance to all atoms
        delta = pos2 - p1

        # Apply minimum image convention
        delta = delta - box_size * np.round(delta / box_size)

        # Compute distances
        distances = np.sqrt(np.sum(delta**2, axis=1))

        # Don't count self
        if type1 == type2 or (type1 is None and type2 is None):
            distances = distances[distances > 1e-6]

        # Bin distances
        hist_temp, _ = np.histogram(distances, bins=r_bins)
        hist += hist_temp

    # Normalize
    volume = np.prod(box_size)
    n1 = len(pos1)
    n2 = len(pos2)

    if type1 == type2 or (type1 is None and type2 is None):
        # Same type or all atoms
        n_pairs = n1 * (n1 - 1) / 2
        number_density = n1 / volume
    else:
        # Different types
        n_pairs = n1 * n2
        number_density = n2 / volume

    # Volume of spherical shells
    shell_volumes = 4/3 * np.pi * (r_bins[1:]**3 - r_bins[:-1]**3)

    # Normalize histogram
    g_r = hist / (n_pairs * shell_volumes * number_density)

    # For same type, we counted each pair once
    if type1 != type2 and type1 is not None and type2 is not None:
        g_r = g_r / 2

    return r, g_r


def read_lammps_dump(filename: str, frame: int = -1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read LAMMPS dump file

    Args:
        filename: LAMMPS dump file
        frame: Frame to read (-1 for last)

    Returns:
        positions: Atomic positions
        box_size: Box dimensions
        atom_types: Atom types
    """
    with open(filename, 'r') as f:
        lines = f.readlines()

    # Find timesteps
    timestep_lines = [i for i, line in enumerate(lines) if 'ITEM: TIMESTEP' in line]

    if frame == -1:
        frame_idx = len(timestep_lines) - 1
    else:
        frame_idx = frame

    if frame_idx >= len(timestep_lines):
        raise ValueError(f"Frame {frame} not found")

    start_line = timestep_lines[frame_idx]

    # Parse number of atoms
    n_atoms = int(lines[start_line + 3])

    # Parse box bounds
    box_line_start = start_line + 5
    x_bounds = list(map(float, lines[box_line_start].split()))
    y_bounds = list(map(float, lines[box_line_start + 1].split()))
    z_bounds = list(map(float, lines[box_line_start + 2].split()))

    box_size = np.array([
        x_bounds[1] - x_bounds[0],
        y_bounds[1] - y_bounds[0],
        z_bounds[1] - z_bounds[0]
    ])

    # Parse atoms
    atom_line_start = start_line + 9
    positions = []
    atom_types = []

    for i in range(n_atoms):
        parts = lines[atom_line_start + i].split()
        atom_id = int(parts[0])
        atom_type = int(parts[1])
        x, y, z = map(float, parts[2:5])

        positions.append([x, y, z])
        atom_types.append(atom_type)

    positions = np.array(positions)
    atom_types = np.array(atom_types)

    return positions, box_size, atom_types


def plot_rdf(r: np.ndarray, g_r: np.ndarray, title: str = "Radial Distribution Function",
             save_file: str = None):
    """
    Plot RDF

    Args:
        r: Distances
        g_r: RDF values
        title: Plot title
        save_file: File to save plot
    """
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
    else:
        plt.show()

    plt.close()


def main():
    """Main function"""
    # Example: Read LAMMPS dump and compute RDF
    if len(sys.argv) < 2:
        print("Usage: python compute_rdf.py <dump_file> [output.png]")
        print("\nExample with test data:")

        # Generate test data (FCC lattice)
        print("Generating test FCC lattice...")
        a = 3.6  # Lattice constant
        n = 5    # Supercell size

        # FCC basis
        basis = np.array([
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5]
        ])

        # Build supercell
        positions = []
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    for b in basis:
                        pos = (np.array([i, j, k]) + b) * a
                        positions.append(pos)

        positions = np.array(positions)
        box_size = np.array([n * a, n * a, n * a])
        atom_types = np.ones(len(positions), dtype=int)

        print(f"Created {len(positions)} atoms in box {box_size}")

    else:
        # Read from file
        dump_file = sys.argv[1]
        print(f"Reading LAMMPS dump file: {dump_file}")

        positions, box_size, atom_types = read_lammps_dump(dump_file)
        print(f"Read {len(positions)} atoms")
        print(f"Box size: {box_size}")

    # Compute RDF
    print("\nComputing RDF...")
    r, g_r = compute_rdf(positions, box_size, r_max=10.0, n_bins=200)

    # Find peaks
    peaks = []
    for i in range(1, len(g_r) - 1):
        if g_r[i] > g_r[i-1] and g_r[i] > g_r[i+1] and g_r[i] > 0.5:
            peaks.append((r[i], g_r[i]))

    print(f"\nFound {len(peaks)} peaks:")
    for i, (r_peak, g_peak) in enumerate(peaks[:5]):
        print(f"  Peak {i+1}: r = {r_peak:.3f} Å, g(r) = {g_peak:.3f}")

    # Integration to get coordination number
    dr = r[1] - r[0]
    number_density = len(positions) / np.prod(box_size)

    # First shell (up to first minimum after first peak)
    if len(peaks) > 0:
        r_first_peak = peaks[0][0]
        # Find first minimum after first peak
        idx_peak = np.argmin(np.abs(r - r_first_peak))
        idx_min = idx_peak
        for i in range(idx_peak + 1, len(g_r)):
            if g_r[i] < g_r[i-1]:
                idx_min = i
            else:
                break

        r_first_min = r[idx_min]

        # Integrate
        integrand = 4 * np.pi * r[:idx_min]**2 * g_r[:idx_min] * number_density
        coord_number = np.trapz(integrand, r[:idx_min])

        print(f"\nFirst coordination shell:")
        print(f"  Extends to r = {r_first_min:.3f} Å")
        print(f"  Coordination number = {coord_number:.1f}")

    # Plot
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'rdf.png'
    plot_rdf(r, g_r, save_file=output_file)

    # Save data
    data_file = output_file.replace('.png', '.dat')
    np.savetxt(data_file, np.column_stack([r, g_r]),
               header='r(Angstrom)  g(r)', fmt='%.6f')
    print(f"Data saved to {data_file}")


if __name__ == "__main__":
    main()
