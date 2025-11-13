#!/usr/bin/env python3
"""
Comprehensive visualization script for MD simulation results

Generates publication-quality plots for:
- Energy and force predictions
- Radial distribution functions
- Bond length/angle distributions
- Temperature evolution
- Energy conservation
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from typing import List, Tuple
import argparse

# Set publication-quality defaults
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.size'] = 11
mpl.rcParams['axes.linewidth'] = 1.0
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0


def plot_energy_force_parity(
    dft_energies: np.ndarray,
    ml_energies: np.ndarray,
    dft_forces: np.ndarray,
    ml_forces: np.ndarray,
    save_path: str = 'energy_force_parity.png'
):
    """
    Plot parity plots for energy and force predictions

    Args:
        dft_energies: DFT reference energies
        ml_energies: ML predicted energies
        dft_forces: DFT reference forces (flattened)
        ml_forces: ML predicted forces (flattened)
        save_path: Output file path
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Energy parity plot
    ax = axes[0]
    ax.scatter(dft_energies, ml_energies, alpha=0.5, s=20, edgecolors='none')

    # Add y=x line
    lims = [
        np.min([ax.get_xlim(), ax.get_ylim()]),
        np.max([ax.get_xlim(), ax.get_ylim()])
    ]
    ax.plot(lims, lims, 'k--', alpha=0.5, zorder=0, label='Perfect agreement')

    # Statistics
    mae_energy = np.mean(np.abs(dft_energies - ml_energies))
    rmse_energy = np.sqrt(np.mean((dft_energies - ml_energies)**2))

    ax.text(0.05, 0.95, f'MAE: {mae_energy*1000:.1f} meV/atom\nRMSE: {rmse_energy*1000:.1f} meV/atom',
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_xlabel('DFT Energy (eV/atom)')
    ax.set_ylabel('ML Energy (eV/atom)')
    ax.set_title('Energy Predictions')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Force parity plot
    ax = axes[1]
    # Subsample if too many points
    if len(dft_forces) > 10000:
        idx = np.random.choice(len(dft_forces), 10000, replace=False)
        dft_f = dft_forces[idx]
        ml_f = ml_forces[idx]
    else:
        dft_f = dft_forces
        ml_f = ml_forces

    ax.scatter(dft_f, ml_f, alpha=0.3, s=10, edgecolors='none')

    # Add y=x line
    lims = [
        np.min([ax.get_xlim(), ax.get_ylim()]),
        np.max([ax.get_xlim(), ax.get_ylim()])
    ]
    ax.plot(lims, lims, 'k--', alpha=0.5, zorder=0, label='Perfect agreement')

    # Statistics
    mae_force = np.mean(np.abs(dft_forces - ml_forces))
    rmse_force = np.sqrt(np.mean((dft_forces - ml_forces)**2))

    ax.text(0.05, 0.95, f'MAE: {mae_force*1000:.0f} meV/Å\nRMSE: {rmse_force*1000:.0f} meV/Å',
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_xlabel('DFT Force (eV/Å)')
    ax.set_ylabel('ML Force (eV/Å)')
    ax.set_title('Force Predictions')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Parity plots saved to {save_path}")
    plt.close()


def plot_rdf_comparison(
    r_values: np.ndarray,
    g_r_dict: dict,
    save_path: str = 'rdf_comparison.png'
):
    """
    Plot multiple RDFs for comparison

    Args:
        r_values: Distance values
        g_r_dict: Dictionary of {label: g(r)} pairs
        save_path: Output file path
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(g_r_dict)))

    for (label, g_r), color in zip(g_r_dict.items(), colors):
        ax.plot(r_values, g_r, label=label, linewidth=2, color=color)

    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Ideal gas')

    ax.set_xlabel('Distance r (Å)', fontsize=12)
    ax.set_ylabel('g(r)', fontsize=12)
    ax.set_title('Radial Distribution Function', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(r_values[0], r_values[-1])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"RDF comparison saved to {save_path}")
    plt.close()


def plot_energy_evolution(
    times: np.ndarray,
    energies_dict: dict,
    save_path: str = 'energy_evolution.png'
):
    """
    Plot energy evolution over time

    Args:
        times: Time values
        energies_dict: Dictionary of {label: energies} pairs
        save_path: Output file path
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(energies_dict)))

    # Absolute energy
    for (label, energies), color in zip(energies_dict.items(), colors):
        ax1.plot(times, energies, label=label, linewidth=1.5, color=color, alpha=0.8)

    ax1.set_xlabel('Time (ps)', fontsize=12)
    ax1.set_ylabel('Total Energy (eV)', fontsize=12)
    ax1.set_title('Energy Evolution', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Energy drift (relative to initial)
    for (label, energies), color in zip(energies_dict.items(), colors):
        drift = (energies - energies[0]) / np.abs(energies[0]) * 100
        ax2.plot(times, drift, label=label, linewidth=1.5, color=color, alpha=0.8)

    ax2.set_xlabel('Time (ps)', fontsize=12)
    ax2.set_ylabel('Energy Drift (%)', fontsize=12)
    ax2.set_title('Energy Conservation', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Energy evolution saved to {save_path}")
    plt.close()


def plot_temperature_distribution(
    temperatures: np.ndarray,
    target_temp: float = 300.0,
    save_path: str = 'temperature_distribution.png'
):
    """
    Plot temperature distribution and evolution

    Args:
        temperatures: Temperature time series
        target_temp: Target temperature
        save_path: Output file path
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Temperature vs time
    times = np.arange(len(temperatures))
    ax1.plot(times, temperatures, 'b-', linewidth=1, alpha=0.7)
    ax1.axhline(y=target_temp, color='r', linestyle='--',
                linewidth=2, label=f'Target: {target_temp} K')
    ax1.axhline(y=np.mean(temperatures), color='g', linestyle='--',
                linewidth=2, label=f'Mean: {np.mean(temperatures):.1f} K')

    ax1.set_xlabel('Time Step', fontsize=12)
    ax1.set_ylabel('Temperature (K)', fontsize=12)
    ax1.set_title('Temperature Evolution', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Temperature distribution
    ax2.hist(temperatures, bins=50, density=True, alpha=0.7,
             edgecolor='black', linewidth=0.5)
    ax2.axvline(x=target_temp, color='r', linestyle='--',
                linewidth=2, label=f'Target: {target_temp} K')
    ax2.axvline(x=np.mean(temperatures), color='g', linestyle='--',
                linewidth=2, label=f'Mean: {np.mean(temperatures):.1f} K')

    ax2.set_xlabel('Temperature (K)', fontsize=12)
    ax2.set_ylabel('Probability Density', fontsize=12)
    ax2.set_title('Temperature Distribution', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    # Add statistics
    stats_text = f'Std: {np.std(temperatures):.1f} K\n'
    stats_text += f'Min: {np.min(temperatures):.1f} K\n'
    stats_text += f'Max: {np.max(temperatures):.1f} K'
    ax2.text(0.95, 0.95, stats_text,
             transform=ax2.transAxes,
             fontsize=9,
             verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Temperature distribution saved to {save_path}")
    plt.close()


def plot_msd_and_diffusion(
    times: np.ndarray,
    msd: np.ndarray,
    temperature: float = 300.0,
    save_path: str = 'msd_diffusion.png'
):
    """
    Plot mean squared displacement and compute diffusion coefficient

    Args:
        times: Time values (ps)
        msd: MSD values (Å²)
        temperature: Temperature (K)
        save_path: Output file path
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # MSD vs time
    ax1.plot(times, msd, 'b-', linewidth=2)

    # Linear fit (diffusive regime)
    # Use middle 50% of data
    start_idx = len(times) // 4
    end_idx = 3 * len(times) // 4
    coeffs = np.polyfit(times[start_idx:end_idx], msd[start_idx:end_idx], 1)
    fit_line = np.polyval(coeffs, times)
    ax1.plot(times, fit_line, 'r--', linewidth=2, alpha=0.7,
             label=f'Linear fit: slope={coeffs[0]:.3f} Ų/ps')

    ax1.set_xlabel('Time (ps)', fontsize=12)
    ax1.set_ylabel('MSD (Ų)', fontsize=12)
    ax1.set_title('Mean Squared Displacement', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Diffusion coefficient: D = MSD / (6t)
    D = coeffs[0] / 6.0  # Å²/ps
    D_cm2s = D * 1e-8 * 1e12  # Convert to cm²/s

    # Log-log plot
    ax2.loglog(times[1:], msd[1:], 'b-', linewidth=2)
    ax2.loglog(times[1:], fit_line[1:], 'r--', linewidth=2, alpha=0.7)

    ax2.set_xlabel('Time (ps)', fontsize=12)
    ax2.set_ylabel('MSD (Ų)', fontsize=12)
    ax2.set_title('MSD (log-log scale)', fontsize=14)
    ax2.grid(True, alpha=0.3, which='both')

    # Add diffusion coefficient
    info_text = f'D = {D:.3e} Ų/ps\n'
    info_text += f'D = {D_cm2s:.3e} cm²/s\n'
    info_text += f'T = {temperature:.0f} K'
    ax2.text(0.05, 0.95, info_text,
             transform=ax2.transAxes,
             fontsize=10,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"MSD and diffusion saved to {save_path}")
    print(f"Diffusion coefficient: {D_cm2s:.3e} cm²/s")
    plt.close()


def example_usage():
    """Generate example plots with synthetic data"""
    print("Generating example visualizations with synthetic data...\n")

    # Example 1: Energy-force parity plots
    print("1. Energy and force parity plots...")
    n_points = 500
    dft_energies = np.random.normal(-3.5, 0.1, n_points)
    ml_energies = dft_energies + np.random.normal(0, 0.005, n_points)

    n_forces = n_points * 100
    dft_forces = np.random.normal(0, 0.5, n_forces)
    ml_forces = dft_forces + np.random.normal(0, 0.05, n_forces)

    plot_energy_force_parity(dft_energies, ml_energies,
                             dft_forces, ml_forces)

    # Example 2: RDF comparison
    print("2. RDF comparison...")
    r = np.linspace(0, 10, 200)
    g_dft = 1 + np.exp(-(r-2.5)**2/0.2) * 2 + np.exp(-(r-5.0)**2/0.5)
    g_ml = g_dft + np.random.normal(0, 0.05, len(r))
    g_eam = 1 + np.exp(-(r-2.6)**2/0.25) * 1.8 + np.exp(-(r-5.1)**2/0.6)

    plot_rdf_comparison(r, {'DFT': g_dft, 'ML': g_ml, 'EAM': g_eam})

    # Example 3: Energy evolution
    print("3. Energy evolution...")
    times = np.linspace(0, 100, 1000)
    e_nve = -3500 + np.cumsum(np.random.normal(0, 0.1, 1000))
    e_nvt = -3500 + np.random.normal(0, 5, 1000)

    plot_energy_evolution(times, {'NVE': e_nve, 'NVT': e_nvt})

    # Example 4: Temperature distribution
    print("4. Temperature distribution...")
    temperatures = np.random.normal(300, 20, 1000)
    plot_temperature_distribution(temperatures, target_temp=300)

    # Example 5: MSD and diffusion
    print("5. MSD and diffusion...")
    times_msd = np.linspace(0, 100, 500)
    msd = 0.5 * times_msd + np.random.normal(0, 0.5, len(times_msd))
    msd = np.maximum(msd, 0)  # MSD must be positive

    plot_msd_and_diffusion(times_msd, msd, temperature=300)

    print("\n" + "=" * 60)
    print("All example plots generated successfully!")
    print("=" * 60)


if __name__ == "__main__":
    example_usage()
