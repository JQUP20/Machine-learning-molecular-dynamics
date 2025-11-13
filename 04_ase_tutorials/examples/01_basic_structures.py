#!/usr/bin/env python3
"""
ASE Tutorial: Building Basic Structures

This script demonstrates various ways to create atomic structures using ASE.
"""

from ase import Atoms
from ase.build import bulk, fcc111, molecule, graphene_nanoribbon
from ase.io import write
import numpy as np


def create_bulk_structures():
    """Create various bulk crystal structures"""
    print("=" * 60)
    print("Creating Bulk Structures")
    print("=" * 60)

    # FCC metals
    cu = bulk('Cu', 'fcc', a=3.6)
    print(f"Cu FCC: {len(cu)} atoms, cell volume: {cu.get_volume():.2f} Å³")
    write('cu_fcc.cif', cu)

    # BCC metals
    fe = bulk('Fe', 'bcc', a=2.87)
    print(f"Fe BCC: {len(fe)} atoms, cell volume: {fe.get_volume():.2f} Å³")
    write('fe_bcc.cif', fe)

    # Diamond structure
    si = bulk('Si', 'diamond', a=5.43)
    print(f"Si diamond: {len(si)} atoms, cell volume: {si.get_volume():.2f} Å³")
    write('si_diamond.cif', si)

    # HCP metals
    mg = bulk('Mg', 'hcp', a=3.21, c=5.21)
    print(f"Mg HCP: {len(mg)} atoms, cell volume: {mg.get_volume():.2f} Å³")
    write('mg_hcp.cif', mg)

    # Rocksalt (NaCl)
    nacl = bulk('NaCl', 'rocksalt', a=5.64)
    print(f"NaCl: {len(nacl)} atoms, cell volume: {nacl.get_volume():.2f} Å³")
    write('nacl.cif', nacl)

    print("\nBulk structures saved as CIF files\n")


def create_supercells():
    """Create supercells from unit cells"""
    print("=" * 60)
    print("Creating Supercells")
    print("=" * 60)

    # Start with unit cell
    cu_unit = bulk('Cu', 'fcc', a=3.6)
    print(f"Cu unit cell: {len(cu_unit)} atoms")

    # Create supercells of different sizes
    sizes = [(2, 2, 2), (3, 3, 3), (4, 4, 4)]

    for size in sizes:
        supercell = cu_unit.repeat(size)
        print(f"Cu {size[0]}×{size[1]}×{size[2]} supercell: {len(supercell)} atoms")
        write(f'cu_supercell_{size[0]}x{size[1]}x{size[2]}.cif', supercell)

    # Non-cubic supercell
    cu_slab = cu_unit.repeat((4, 4, 1))
    print(f"Cu slab (4×4×1): {len(cu_slab)} atoms")
    write('cu_slab.cif', cu_slab)

    print("\nSupercells saved as CIF files\n")


def create_molecules():
    """Create common molecules"""
    print("=" * 60)
    print("Creating Molecules")
    print("=" * 60)

    molecules_list = ['H2O', 'CO2', 'CH4', 'NH3', 'C6H6', 'H2']

    for mol_name in molecules_list:
        mol = molecule(mol_name)
        print(f"{mol_name}: {len(mol)} atoms")

        # Center in box with vacuum
        mol.center(vacuum=5.0)

        # Save as XYZ and CIF
        write(f'{mol_name}.xyz', mol)
        write(f'{mol_name}.cif', mol)

    print("\nMolecules saved as XYZ and CIF files\n")


def create_surfaces():
    """Create surface slabs"""
    print("=" * 60)
    print("Creating Surface Slabs")
    print("=" * 60)

    # FCC (111) surface
    slab_111 = fcc111('Cu', size=(4, 4, 3), a=3.6, vacuum=10.0)
    print(f"Cu(111) slab: {len(slab_111)} atoms")
    print(f"  Cell dimensions: {slab_111.cell.lengths()}")
    write('cu_111_slab.cif', slab_111)

    # FCC (100) surface
    from ase.build import fcc100
    slab_100 = fcc100('Cu', size=(4, 4, 3), a=3.6, vacuum=10.0)
    print(f"Cu(100) slab: {len(slab_100)} atoms")
    write('cu_100_slab.cif', slab_100)

    # FCC (110) surface
    from ase.build import fcc110
    slab_110 = fcc110('Cu', size=(4, 4, 3), a=3.6, vacuum=10.0)
    print(f"Cu(110) slab: {len(slab_110)} atoms")
    write('cu_110_slab.cif', slab_110)

    print("\nSurface slabs saved as CIF files\n")


def create_nanostructures():
    """Create nanoparticles and nanostructures"""
    print("=" * 60)
    print("Creating Nanostructures")
    print("=" * 60)

    # Graphene
    from ase.build import graphene
    gr = graphene(size=(4, 4, 1), vacuum=5.0)
    print(f"Graphene sheet: {len(gr)} atoms")
    write('graphene.cif', gr)

    # Graphene nanoribbon
    gnr = graphene_nanoribbon(4, 6, type='armchair', vacuum=5.0)
    print(f"Graphene nanoribbon: {len(gnr)} atoms")
    write('graphene_nanoribbon.cif', gnr)

    # Nanotube
    from ase.build import nanotube
    cnt = nanotube(3, 3, length=4, vacuum=5.0)
    print(f"Carbon nanotube: {len(cnt)} atoms")
    write('carbon_nanotube.cif', cnt)

    # Nanoparticle
    from ase.cluster import FaceCenteredCubic
    surfaces = [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
    layers = [2, 3, 2]
    nanoparticle = FaceCenteredCubic('Cu', surfaces, layers, latticeconstant=3.6)
    print(f"Cu nanoparticle: {len(nanoparticle)} atoms")

    # Center in box
    nanoparticle.center(vacuum=5.0)
    write('cu_nanoparticle.cif', nanoparticle)

    print("\nNanostructures saved as CIF files\n")


def create_alloys():
    """Create random solid solutions and ordered alloys"""
    print("=" * 60)
    print("Creating Alloys")
    print("=" * 60)

    # Random alloy (solid solution)
    cu_base = bulk('Cu', 'fcc', a=3.6).repeat((4, 4, 4))
    n_atoms = len(cu_base)

    # Replace 25% with Ni
    n_ni = int(0.25 * n_atoms)
    indices = np.random.choice(n_atoms, n_ni, replace=False)

    symbols = np.array(['Cu'] * n_atoms)
    symbols[indices] = 'Ni'
    cu_base.set_chemical_symbols(symbols)

    print(f"Cu-Ni random alloy: {len(cu_base)} atoms")
    print(f"  Cu: {np.sum(symbols == 'Cu')} atoms ({np.sum(symbols == 'Cu')/n_atoms*100:.1f}%)")
    print(f"  Ni: {np.sum(symbols == 'Ni')} atoms ({np.sum(symbols == 'Ni')/n_atoms*100:.1f}%)")
    write('cu_ni_random_alloy.cif', cu_base)

    # Ordered L1₂ structure (Cu₃Au type)
    cu3au = bulk('Cu', 'fcc', a=3.6).repeat((2, 2, 2))
    symbols = np.array(cu3au.get_chemical_symbols())

    # Replace corner atoms with Au (1/4 of atoms in FCC)
    positions = cu3au.get_scaled_positions()
    corner_mask = np.all(np.abs(positions - np.round(positions)) < 0.01, axis=1)
    symbols[corner_mask] = 'Au'

    cu3au.set_chemical_symbols(symbols)
    print(f"\nCu₃Au ordered alloy (L1₂): {len(cu3au)} atoms")
    print(f"  Cu: {np.sum(symbols == 'Cu')} atoms")
    print(f"  Au: {np.sum(symbols == 'Au')} atoms")
    write('cu3au_ordered.cif', cu3au)

    print("\nAlloys saved as CIF files\n")


def main():
    """Run all structure creation examples"""
    print("\n" + "=" * 60)
    print("ASE Structure Building Examples")
    print("=" * 60 + "\n")

    create_bulk_structures()
    create_supercells()
    create_molecules()
    create_surfaces()
    create_nanostructures()
    create_alloys()

    print("=" * 60)
    print("All structures created successfully!")
    print("Check the current directory for CIF and XYZ files")
    print("=" * 60)


if __name__ == "__main__":
    main()
