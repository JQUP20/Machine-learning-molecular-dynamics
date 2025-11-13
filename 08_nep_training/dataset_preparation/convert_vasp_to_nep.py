#!/usr/bin/env python3
"""
VASP OUTCAR to NEP Format Converter

This script converts DFT calculation results from VASP OUTCAR format
to NEP extended XYZ format for training NEP potentials.

Usage:
    python convert_vasp_to_nep.py --input path/to/OUTCAR --output train.xyz
    python convert_vasp_to_nep.py --input_dir path/to/outcars/ --output train.xyz

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import os
from pathlib import Path
import dpdata
import numpy as np


def convert_single_outcar(outcar_path, output_path=None, append=False):
    """
    Convert a single VASP OUTCAR to NEP format

    Parameters:
    -----------
    outcar_path : str or Path
        Path to VASP OUTCAR file
    output_path : str or Path, optional
        Output NEP xyz file path
    append : bool
        Whether to append to existing file

    Returns:
    --------
    dpdata.LabeledSystem
        The converted system
    """
    try:
        # Load VASP OUTCAR
        print(f"Loading {outcar_path}...")
        system = dpdata.LabeledSystem(str(outcar_path), fmt='vasp/outcar')

        # Check if data is valid
        if len(system) == 0:
            print(f"Warning: No structures found in {outcar_path}")
            return None

        print(f"  ✓ Loaded {len(system)} frames")
        print(f"  ✓ {system.get_natoms()} atoms")
        print(f"  ✓ Elements: {system.get_atom_names()}")

        # Convert to NEP format if output specified
        if output_path:
            mode = 'a' if append else 'w'
            system.to('quip/gap/xyz', str(output_path),
                     frame_idx=range(len(system)))
            print(f"  ✓ Saved to {output_path} (mode: {mode})")

        return system

    except Exception as e:
        print(f"Error loading {outcar_path}: {e}")
        return None


def convert_directory(input_dir, output_path, pattern='OUTCAR'):
    """
    Convert all OUTCAR files in a directory to single NEP file

    Parameters:
    -----------
    input_dir : str or Path
        Directory containing OUTCAR files
    output_path : str or Path
        Output NEP xyz file path
    pattern : str
        Filename pattern to search for
    """
    input_dir = Path(input_dir)

    # Find all OUTCAR files
    outcar_files = list(input_dir.rglob(pattern))

    if not outcar_files:
        print(f"No {pattern} files found in {input_dir}")
        return

    print(f"Found {len(outcar_files)} OUTCAR files")
    print("="*60)

    all_systems = []
    total_frames = 0

    # Convert each file
    for i, outcar in enumerate(outcar_files, 1):
        print(f"\n[{i}/{len(outcar_files)}] Processing {outcar}")
        system = convert_single_outcar(outcar, output_path=None)

        if system is not None:
            all_systems.append(system)
            total_frames += len(system)

    if not all_systems:
        print("\nNo valid systems found!")
        return

    # Combine all systems
    print("\n" + "="*60)
    print("Combining all systems...")

    combined = all_systems[0]
    for sys in all_systems[1:]:
        combined.append(sys)

    print(f"✓ Total frames: {len(combined)}")
    print(f"✓ Total atoms: {combined.get_natoms()}")
    print(f"✓ Elements: {combined.get_atom_names()}")

    # Save combined data
    print(f"\nSaving to {output_path}...")
    combined.to('quip/gap/xyz', str(output_path))
    print(f"✓ Done! Dataset saved to {output_path}")

    # Print statistics
    print_dataset_statistics(combined)


def print_dataset_statistics(system):
    """Print detailed statistics about the dataset"""
    print("\n" + "="*60)
    print("Dataset Statistics:")
    print("="*60)

    # Energy statistics
    energies = system['energies']
    energies_per_atom = energies / system.get_natoms()

    print(f"\nEnergy (eV/atom):")
    print(f"  Mean:   {np.mean(energies_per_atom):.4f}")
    print(f"  Std:    {np.std(energies_per_atom):.4f}")
    print(f"  Min:    {np.min(energies_per_atom):.4f}")
    print(f"  Max:    {np.max(energies_per_atom):.4f}")

    # Force statistics
    forces = system['forces']
    force_norms = np.linalg.norm(forces, axis=2)

    print(f"\nForce magnitude (eV/Å):")
    print(f"  Mean:   {np.mean(force_norms):.4f}")
    print(f"  Std:    {np.std(force_norms):.4f}")
    print(f"  Max:    {np.max(force_norms):.4f}")

    # Virial/stress statistics (if available)
    if 'virials' in system:
        virials = system['virials']
        print(f"\nVirial (eV):")
        print(f"  Mean:   {np.mean(virials):.4f}")
        print(f"  Std:    {np.std(virials):.4f}")

    # Cell volume statistics
    cells = system['cells']
    volumes = np.linalg.det(cells)

    print(f"\nCell volume (Å³):")
    print(f"  Mean:   {np.mean(volumes):.2f}")
    print(f"  Std:    {np.std(volumes):.2f}")


def split_train_test(input_file, train_ratio=0.8, shuffle=True, seed=42):
    """
    Split NEP dataset into train and test sets

    Parameters:
    -----------
    input_file : str or Path
        Input NEP xyz file
    train_ratio : float
        Fraction of data for training
    shuffle : bool
        Whether to shuffle data before splitting
    seed : int
        Random seed for shuffling
    """
    print(f"Splitting {input_file}...")

    # Load system
    system = dpdata.LabeledSystem(str(input_file), fmt='quip/gap/xyz')
    n_frames = len(system)

    print(f"Total frames: {n_frames}")

    # Generate indices
    indices = np.arange(n_frames)
    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(indices)

    # Split
    n_train = int(n_frames * train_ratio)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    print(f"Train frames: {len(train_indices)}")
    print(f"Test frames:  {len(test_indices)}")

    # Save splits
    input_path = Path(input_file)
    train_file = input_path.parent / 'train.xyz'
    test_file = input_path.parent / 'test.xyz'

    system.sub_system(train_indices).to('quip/gap/xyz', str(train_file))
    system.sub_system(test_indices).to('quip/gap/xyz', str(test_file))

    print(f"✓ Train set saved to {train_file}")
    print(f"✓ Test set saved to {test_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Convert VASP OUTCAR to NEP format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert single OUTCAR
  python convert_vasp_to_nep.py --input OUTCAR --output train.xyz

  # Convert all OUTCARs in directory
  python convert_vasp_to_nep.py --input_dir calculations/ --output train.xyz

  # Split into train/test
  python convert_vasp_to_nep.py --input all_data.xyz --split --train_ratio 0.8
        """
    )

    parser.add_argument('--input', type=str,
                       help='Input OUTCAR file')
    parser.add_argument('--input_dir', type=str,
                       help='Input directory containing OUTCARs')
    parser.add_argument('--output', type=str, default='train.xyz',
                       help='Output NEP xyz file (default: train.xyz)')
    parser.add_argument('--pattern', type=str, default='OUTCAR',
                       help='Filename pattern to search (default: OUTCAR)')
    parser.add_argument('--split', action='store_true',
                       help='Split into train/test sets')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Train/test split ratio (default: 0.8)')
    parser.add_argument('--shuffle', action='store_true', default=True,
                       help='Shuffle before splitting')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for shuffling')

    args = parser.parse_args()

    # Validate inputs
    if not args.input and not args.input_dir:
        parser.error("Must specify either --input or --input_dir")

    # Convert
    if args.input:
        convert_single_outcar(args.input, args.output)
    elif args.input_dir:
        convert_directory(args.input_dir, args.output, args.pattern)

    # Split if requested
    if args.split and os.path.exists(args.output):
        split_train_test(args.output, args.train_ratio,
                        args.shuffle, args.seed)


if __name__ == '__main__':
    main()
