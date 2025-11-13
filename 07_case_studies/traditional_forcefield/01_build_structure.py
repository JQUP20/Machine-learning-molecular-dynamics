#!/usr/bin/env python3
"""
Build Cu-Ni alloy structure for traditional force field simulation
"""

from ase.build import bulk
from ase.io import write
import numpy as np


def create_cu_ni_alloy(composition=0.75, size=(4, 4, 4), lattice_constant=3.615):
    """
    Create Cu-Ni random alloy

    Args:
        composition: Cu fraction (0-1)
        size: Supercell size
        lattice_constant: Lattice constant in Angstroms

    Returns:
        atoms: ASE Atoms object
    """
    print("=" * 60)
    print("Building Cu-Ni Alloy Structure")
    print("=" * 60)

    # Create Cu FCC lattice
    atoms = bulk('Cu', 'fcc', a=lattice_constant)
    atoms = atoms.repeat(size)

    n_atoms = len(atoms)
    n_cu = int(composition * n_atoms)
    n_ni = n_atoms - n_cu

    print(f"\nSystem details:")
    print(f"  Total atoms: {n_atoms}")
    print(f"  Cu atoms: {n_cu} ({composition*100:.1f}%)")
    print(f"  Ni atoms: {n_ni} ({(1-composition)*100:.1f}%)")
    print(f"  Lattice constant: {lattice_constant} Å")
    print(f"  Cell: {size[0]}×{size[1]}×{size[2]} supercell")

    # Randomly assign Cu and Ni
    symbols = ['Cu'] * n_cu + ['Ni'] * n_ni
    np.random.shuffle(symbols)
    atoms.set_chemical_symbols(symbols)

    # Calculate cell dimensions
    cell_lengths = atoms.cell.lengths()
    print(f"  Box dimensions: {cell_lengths[0]:.2f} × {cell_lengths[1]:.2f} × {cell_lengths[2]:.2f} Å")
    print(f"  Volume: {atoms.get_volume():.2f} Å³")
    print(f"  Density: {n_atoms/atoms.get_volume():.4f} atoms/Å³")

    return atoms


def write_lammps_data(atoms, filename='cu_ni_alloy.data'):
    """
    Write LAMMPS data file

    Args:
        atoms: ASE Atoms object
        filename: Output filename
    """
    from ase.io import write

    # LAMMPS data format
    write(filename, atoms, format='lammps-data', atom_style='atomic')
    print(f"\nLAMMPS data file written to: {filename}")


def main():
    """Main function"""
    # Build structure
    atoms = create_cu_ni_alloy(
        composition=0.75,  # 75% Cu, 25% Ni
        size=(4, 4, 4),
        lattice_constant=3.615
    )

    # Write files
    write('cu_ni_alloy.cif', atoms)
    print(f"CIF file written to: cu_ni_alloy.cif")

    write('cu_ni_alloy.xyz', atoms)
    print(f"XYZ file written to: cu_ni_alloy.xyz")

    write_lammps_data(atoms, 'cu_ni_alloy.data')

    # Print atomic positions for verification
    print("\nFirst 10 atoms:")
    print("  ID  Type  x(Å)      y(Å)      z(Å)")
    for i in range(min(10, len(atoms))):
        symbol = atoms.get_chemical_symbols()[i]
        pos = atoms.positions[i]
        print(f"  {i+1:3d}  {symbol:2s}   {pos[0]:8.4f}  {pos[1]:8.4f}  {pos[2]:8.4f}")

    print("\n" + "=" * 60)
    print("Structure building complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
