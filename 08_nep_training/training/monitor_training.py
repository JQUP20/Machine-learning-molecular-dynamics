#!/usr/bin/env python3
"""
NEP Training Monitor

This script monitors NEP training progress in real-time and generates
diagnostic plots.

Usage:
    python monitor_training.py --loss_file loss.out --interval 10
    python monitor_training.py --auto  # Auto-detect and continuous monitoring

Author: AI4Science Course Team
Date: 2025-11
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import time
from pathlib import Path
import sys

# Set plotting style
rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 12
rcParams['axes.titlesize'] = 14
rcParams['xtick.labelsize'] = 10
rcParams['ytick.labelsize'] = 10


def read_loss_file(loss_file):
    """Read NEP loss.out file"""
    try:
        data = np.loadtxt(loss_file)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        return data
    except Exception as e:
        print(f"Error reading {loss_file}: {e}")
        return None


def plot_training_progress(loss_file='loss.out', output='training_progress.png',
                          show=False):
    """
    Plot comprehensive training progress

    loss.out format:
    Generation | Total Loss | Energy Loss | Force Loss | Virial Loss (optional)
    """
    data = read_loss_file(loss_file)

    if data is None or len(data) == 0:
        print("No data to plot!")
        return

    generations = data[:, 0]
    loss_total = data[:, 1]
    loss_energy = data[:, 2]
    loss_force = data[:, 3]
    loss_virial = data[:, 4] if data.shape[1] > 4 else None

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))

    # 1. Total loss
    ax1 = plt.subplot(2, 3, 1)
    ax1.semilogy(generations, loss_total, 'b-', linewidth=1.5)
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Total Loss')
    ax1.set_title('Total Loss Evolution', fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Add convergence threshold line (example)
    if len(loss_total) > 100:
        final_avg = np.mean(loss_total[-100:])
        ax1.axhline(y=final_avg, color='r', linestyle='--',
                   alpha=0.5, label=f'Recent avg: {final_avg:.6f}')
        ax1.legend()

    # 2. Energy loss (RMSE)
    ax2 = plt.subplot(2, 3, 2)
    energy_rmse = np.sqrt(loss_energy) * 1000  # meV/atom
    ax2.semilogy(generations, energy_rmse, 'g-', linewidth=1.5)
    ax2.axhline(y=2, color='orange', linestyle='--', alpha=0.5,
               label='Target: 2 meV/atom')
    ax2.axhline(y=5, color='r', linestyle='--', alpha=0.5,
               label='Acceptable: 5 meV/atom')
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Energy RMSE (meV/atom)')
    ax2.set_title('Energy RMSE Evolution', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # 3. Force loss (RMSE)
    ax3 = plt.subplot(2, 3, 3)
    force_rmse = np.sqrt(loss_force)  # eV/Å
    ax3.semilogy(generations, force_rmse, 'r-', linewidth=1.5)
    ax3.axhline(y=0.05, color='orange', linestyle='--', alpha=0.5,
               label='Target: 0.05 eV/Å')
    ax3.axhline(y=0.10, color='r', linestyle='--', alpha=0.5,
               label='Acceptable: 0.10 eV/Å')
    ax3.set_xlabel('Generation')
    ax3.set_ylabel('Force RMSE (eV/Å)')
    ax3.set_title('Force RMSE Evolution', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # 4. Virial/Stress loss (if available)
    ax4 = plt.subplot(2, 3, 4)
    if loss_virial is not None:
        virial_rmse = np.sqrt(loss_virial)  # eV
        ax4.semilogy(generations, virial_rmse, 'm-', linewidth=1.5)
        ax4.set_xlabel('Generation')
        ax4.set_ylabel('Virial RMSE (eV)')
        ax4.set_title('Virial/Stress RMSE Evolution', fontweight='bold')
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Virial data not available',
                ha='center', va='center', transform=ax4.transAxes)
        ax4.axis('off')

    # 5. Loss improvement rate
    ax5 = plt.subplot(2, 3, 5)
    if len(loss_total) > 20:
        # Calculate moving average of loss improvement
        window = 1000
        if len(loss_total) > window:
            loss_smooth = np.convolve(loss_total, np.ones(window)/window, mode='valid')
            gen_smooth = generations[window-1:]
            improvement_rate = -np.gradient(loss_smooth)

            ax5.plot(gen_smooth, improvement_rate, 'c-', linewidth=1.5)
            ax5.axhline(y=0, color='k', linestyle='--', alpha=0.5)
            ax5.set_xlabel('Generation')
            ax5.set_ylabel('Loss Improvement Rate')
            ax5.set_title('Training Dynamics', fontweight='bold')
            ax5.grid(True, alpha=0.3)
        else:
            ax5.text(0.5, 0.5, 'Not enough data for improvement rate',
                    ha='center', va='center', transform=ax5.transAxes)
    else:
        ax5.text(0.5, 0.5, 'Not enough data',
                ha='center', va='center', transform=ax5.transAxes)

    # 6. Training summary text
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    # Calculate statistics
    latest_gen = int(generations[-1])
    latest_energy_rmse = energy_rmse[-1]
    latest_force_rmse = force_rmse[-1]

    # Determine quality
    if latest_energy_rmse < 2 and latest_force_rmse < 0.05:
        quality = "Excellent ✓"
        color = 'green'
    elif latest_energy_rmse < 5 and latest_force_rmse < 0.10:
        quality = "Good"
        color = 'orange'
    elif latest_energy_rmse < 10 and latest_force_rmse < 0.20:
        quality = "Acceptable"
        color = 'blue'
    else:
        quality = "Needs Improvement"
        color = 'red'

    summary_text = f"""
    Training Summary
    {'='*40}

    Latest Generation: {latest_gen:,}

    Current Performance:
    • Energy RMSE: {latest_energy_rmse:.2f} meV/atom
    • Force RMSE:  {latest_force_rmse:.4f} eV/Å
    """

    if loss_virial is not None:
        latest_virial_rmse = np.sqrt(loss_virial[-1])
        summary_text += f"    • Virial RMSE: {latest_virial_rmse:.4f} eV\n"

    summary_text += f"""
    Model Quality: {quality}

    Targets:
    • Energy: < 2 meV/atom (excellent)
    • Force:  < 0.05 eV/Å (excellent)

    Total training time: ~{latest_gen/10000:.1f}h (estimated)
    """

    ax6.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
            verticalalignment='center', color=color)

    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close()

    print(f"✓ Training progress plot saved to {output}")

    # Print terminal summary
    print("\n" + "="*60)
    print(f"Current Performance (Generation {latest_gen:,}):")
    print("="*60)
    print(f"Energy RMSE: {latest_energy_rmse:.2f} meV/atom")
    print(f"Force RMSE:  {latest_force_rmse:.4f} eV/Å")
    print(f"Model Quality: {quality}")
    print("="*60)


def plot_prediction_quality(energy_file='energy_train.out',
                           force_file='force_train.out',
                           output='prediction_quality.png'):
    """
    Plot NEP vs DFT predictions (parity plots)

    energy_train.out format: DFT_energy NEP_energy n_atoms
    force_train.out format: DFT_fx DFT_fy DFT_fz NEP_fx NEP_fy NEP_fz
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Energy parity plot
    if Path(energy_file).exists():
        energy_data = np.loadtxt(energy_file)
        e_dft = energy_data[:, 0]
        e_nep = energy_data[:, 1]
        natoms = energy_data[:, 2]

        # Per-atom energy
        e_dft_per_atom = e_dft / natoms
        e_nep_per_atom = e_nep / natoms

        # Calculate errors
        e_mae = np.mean(np.abs(e_nep_per_atom - e_dft_per_atom)) * 1000  # meV/atom
        e_rmse = np.sqrt(np.mean((e_nep_per_atom - e_dft_per_atom)**2)) * 1000

        # Plot
        ax = axes[0]
        ax.scatter(e_dft_per_atom, e_nep_per_atom, alpha=0.5, s=10)
        ax.plot([e_dft_per_atom.min(), e_dft_per_atom.max()],
               [e_dft_per_atom.min(), e_dft_per_atom.max()],
               'r--', linewidth=2, label='Perfect prediction')

        ax.set_xlabel('DFT Energy (eV/atom)', fontweight='bold')
        ax.set_ylabel('NEP Energy (eV/atom)', fontweight='bold')
        ax.set_title(f'Energy Parity Plot\nMAE={e_mae:.2f} meV/atom, RMSE={e_rmse:.2f} meV/atom',
                    fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    # Force parity plot
    if Path(force_file).exists():
        force_data = np.loadtxt(force_file)
        f_dft = force_data[:, :3]
        f_nep = force_data[:, 3:6]

        # Flatten to 1D
        f_dft_flat = f_dft.flatten()
        f_nep_flat = f_nep.flatten()

        # Calculate errors
        f_mae = np.mean(np.abs(f_nep_flat - f_dft_flat))
        f_rmse = np.sqrt(np.mean((f_nep_flat - f_dft_flat)**2))

        # Plot
        ax = axes[1]
        ax.scatter(f_dft_flat, f_nep_flat, alpha=0.3, s=5)
        ax.plot([f_dft_flat.min(), f_dft_flat.max()],
               [f_dft_flat.min(), f_dft_flat.max()],
               'r--', linewidth=2, label='Perfect prediction')

        ax.set_xlabel('DFT Force (eV/Å)', fontweight='bold')
        ax.set_ylabel('NEP Force (eV/Å)', fontweight='bold')
        ax.set_title(f'Force Parity Plot\nMAE={f_mae:.4f} eV/Å, RMSE={f_rmse:.4f} eV/Å',
                    fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Prediction quality plot saved to {output}")


def continuous_monitor(loss_file='loss.out', interval=10):
    """Continuously monitor training progress"""
    print(f"Monitoring {loss_file} (updating every {interval}s)...")
    print("Press Ctrl+C to stop")

    try:
        while True:
            if Path(loss_file).exists():
                plot_training_progress(loss_file, show=False)
                time.sleep(interval)
            else:
                print(f"Waiting for {loss_file}...")
                time.sleep(5)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")


def main():
    parser = argparse.ArgumentParser(
        description='Monitor NEP training progress',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--loss_file', type=str, default='loss.out',
                       help='Path to loss.out file')
    parser.add_argument('--energy_file', type=str, default='energy_train.out',
                       help='Path to energy prediction file')
    parser.add_argument('--force_file', type=str, default='force_train.out',
                       help='Path to force prediction file')
    parser.add_argument('--output', type=str, default='training_progress.png',
                       help='Output plot filename')
    parser.add_argument('--auto', action='store_true',
                       help='Auto-detect files in current directory')
    parser.add_argument('--continuous', action='store_true',
                       help='Continuously monitor (real-time updates)')
    parser.add_argument('--interval', type=int, default=10,
                       help='Update interval in seconds (for continuous mode)')
    parser.add_argument('--show', action='store_true',
                       help='Show plots interactively')

    args = parser.parse_args()

    if args.continuous:
        continuous_monitor(args.loss_file, args.interval)
    else:
        # Plot training progress
        if Path(args.loss_file).exists():
            plot_training_progress(args.loss_file, args.output, args.show)
        else:
            print(f"Loss file {args.loss_file} not found!")

        # Plot prediction quality if files exist
        if Path(args.energy_file).exists() or Path(args.force_file).exists():
            plot_prediction_quality(args.energy_file, args.force_file,
                                   'prediction_quality.png')


if __name__ == '__main__':
    main()
