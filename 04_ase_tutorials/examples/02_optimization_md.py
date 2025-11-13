#!/usr/bin/env python3
"""
ASE Tutorial: Structure Optimization and Molecular Dynamics

This script demonstrates:
1. Structure relaxation with different optimizers
2. Molecular dynamics simulations
3. Trajectory analysis
"""

from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import BFGS, LBFGS, FIRE
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from ase.md.langevin import Langevin
from ase.md import MDLogger
from ase import units
from ase.io import read, write, Trajectory
import numpy as np
import matplotlib.pyplot as plt


def structure_optimization_example():
    """Demonstrate structure optimization"""
    print("=" * 60)
    print("Structure Optimization Example")
    print("=" * 60)

    # Create slightly distorted Cu FCC structure
    atoms = bulk('Cu', 'fcc', a=3.6).repeat((3, 3, 3))

    # Add random displacements
    atoms.rattle(stdev=0.05)
    print(f"Created distorted Cu structure with {len(atoms)} atoms")

    # Attach calculator (EMT for fast testing)
    atoms.calc = EMT()

    # Initial energy and forces
    e_initial = atoms.get_potential_energy()
    f_initial = atoms.get_forces()
    fmax_initial = np.sqrt((f_initial**2).sum(axis=1).max())

    print(f"\nInitial state:")
    print(f"  Energy: {e_initial:.3f} eV")
    print(f"  Max force: {fmax_initial:.3f} eV/Å")

    # Optimize with BFGS
    print(f"\nOptimizing with BFGS...")
    opt = BFGS(atoms, trajectory='optimization.traj', logfile='opt.log')
    opt.run(fmax=0.01)

    # Final energy and forces
    e_final = atoms.get_potential_energy()
    f_final = atoms.get_forces()
    fmax_final = np.sqrt((f_final**2).sum(axis=1).max())

    print(f"\nFinal state:")
    print(f"  Energy: {e_final:.3f} eV")
    print(f"  Max force: {fmax_final:.3f} eV/Å")
    print(f"  Energy change: {e_final - e_initial:.3f} eV")
    print(f"  Number of steps: {opt.nsteps}")

    # Save optimized structure
    write('cu_optimized.cif', atoms)
    print(f"\nOptimized structure saved to cu_optimized.cif")

    # Analyze optimization trajectory
    traj = read('optimization.traj', index=':')
    energies = [a.get_potential_energy() for a in traj]
    forces = [np.sqrt((a.get_forces()**2).sum(axis=1).max()) for a in traj]

    # Plot optimization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(energies, 'b-o', markersize=4)
    ax1.set_xlabel('Optimization Step')
    ax1.set_ylabel('Energy (eV)')
    ax1.set_title('Energy vs. Optimization Step')
    ax1.grid(True, alpha=0.3)

    ax2.plot(forces, 'r-o', markersize=4)
    ax2.set_xlabel('Optimization Step')
    ax2.set_ylabel('Max Force (eV/Å)')
    ax2.set_title('Max Force vs. Optimization Step')
    ax2.axhline(y=0.01, color='k', linestyle='--', label='Convergence threshold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')

    plt.tight_layout()
    plt.savefig('optimization_analysis.png', dpi=300)
    print(f"Optimization plot saved to optimization_analysis.png\n")
    plt.close()


def molecular_dynamics_nvt():
    """Run NVT molecular dynamics simulation"""
    print("=" * 60)
    print("NVT Molecular Dynamics Example")
    print("=" * 60)

    # Create Cu supercell
    atoms = bulk('Cu', 'fcc', a=3.6).repeat((4, 4, 4))
    print(f"Created Cu structure with {len(atoms)} atoms")

    # Attach calculator
    atoms.calc = EMT()

    # Set temperature
    temperature = 300  # Kelvin
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

    print(f"\nInitial temperature: {atoms.get_temperature():.1f} K")
    print(f"Initial kinetic energy: {atoms.get_kinetic_energy():.3f} eV")
    print(f"Initial potential energy: {atoms.get_potential_energy():.3f} eV")

    # Create Langevin dynamics (NVT ensemble)
    dyn = Langevin(
        atoms,
        timestep=1.0 * units.fs,
        temperature_K=temperature,
        friction=0.01  # friction coefficient
    )

    # Attach trajectory writer
    traj = Trajectory('md_nvt.traj', 'w', atoms)
    dyn.attach(traj.write, interval=10)

    # Attach logger
    logger = MDLogger(dyn, atoms, 'md_nvt.log',
                     header=True, stress=False,
                     peratom=False, mode='w')
    dyn.attach(logger, interval=10)

    # Store data for analysis
    times = []
    temps = []
    epots = []
    ekins = []
    etots = []

    def collect_data():
        times.append(dyn.get_time() / units.fs)
        temps.append(atoms.get_temperature())
        epot = atoms.get_potential_energy()
        ekin = atoms.get_kinetic_energy()
        epots.append(epot)
        ekins.append(ekin)
        etots.append(epot + ekin)

    dyn.attach(collect_data, interval=1)

    # Run MD
    print(f"\nRunning NVT MD for 1000 steps (1 ps)...")
    dyn.run(steps=1000)

    print(f"\nFinal temperature: {atoms.get_temperature():.1f} K")
    print(f"Average temperature: {np.mean(temps):.1f} K")
    print(f"Temperature std: {np.std(temps):.1f} K")

    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Temperature
    axes[0, 0].plot(times, temps, 'b-', alpha=0.7)
    axes[0, 0].axhline(y=temperature, color='r', linestyle='--',
                       label=f'Target: {temperature} K')
    axes[0, 0].set_xlabel('Time (fs)')
    axes[0, 0].set_ylabel('Temperature (K)')
    axes[0, 0].set_title('Temperature vs. Time')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Energies
    axes[0, 1].plot(times, np.array(epots) - epots[0], 'b-',
                   label='Potential', alpha=0.7)
    axes[0, 1].plot(times, np.array(ekins) - ekins[0], 'r-',
                   label='Kinetic', alpha=0.7)
    axes[0, 1].plot(times, np.array(etots) - etots[0], 'g-',
                   label='Total', alpha=0.7)
    axes[0, 1].set_xlabel('Time (fs)')
    axes[0, 1].set_ylabel('Energy - E(0) (eV)')
    axes[0, 1].set_title('Energy vs. Time')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Temperature histogram
    axes[1, 0].hist(temps, bins=30, density=True, alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(x=temperature, color='r', linestyle='--',
                       label=f'Target: {temperature} K')
    axes[1, 0].axvline(x=np.mean(temps), color='b', linestyle='--',
                       label=f'Mean: {np.mean(temps):.1f} K')
    axes[1, 0].set_xlabel('Temperature (K)')
    axes[1, 0].set_ylabel('Probability Density')
    axes[1, 0].set_title('Temperature Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Energy conservation (for NVE, would be flat)
    axes[1, 1].plot(times, etots, 'g-', alpha=0.7)
    axes[1, 1].set_xlabel('Time (fs)')
    axes[1, 1].set_ylabel('Total Energy (eV)')
    axes[1, 1].set_title('Total Energy vs. Time')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('md_nvt_analysis.png', dpi=300)
    print(f"MD analysis plot saved to md_nvt_analysis.png\n")
    plt.close()


def molecular_dynamics_nve():
    """Run NVE molecular dynamics simulation"""
    print("=" * 60)
    print("NVE Molecular Dynamics Example")
    print("=" * 60)

    # Create smaller system for faster execution
    atoms = bulk('Cu', 'fcc', a=3.6).repeat((3, 3, 3))
    print(f"Created Cu structure with {len(atoms)} atoms")

    # Attach calculator
    atoms.calc = EMT()

    # Set initial velocities
    MaxwellBoltzmannDistribution(atoms, temperature_K=300)

    # Create Verlet dynamics (NVE ensemble)
    dyn = VelocityVerlet(atoms, timestep=1.0 * units.fs)

    # Attach trajectory
    traj = Trajectory('md_nve.traj', 'w', atoms)
    dyn.attach(traj.write, interval=5)

    # Collect data
    times = []
    temps = []
    epots = []
    ekins = []
    etots = []

    def collect_data():
        times.append(dyn.get_time() / units.fs)
        temps.append(atoms.get_temperature())
        epot = atoms.get_potential_energy()
        ekin = atoms.get_kinetic_energy()
        epots.append(epot)
        ekins.append(ekin)
        etots.append(epot + ekin)

    dyn.attach(collect_data, interval=1)

    # Run MD
    print(f"\nRunning NVE MD for 500 steps...")
    dyn.run(steps=500)

    # Check energy conservation
    etot_drift = np.max(etots) - np.min(etots)
    print(f"\nTotal energy drift: {etot_drift:.6f} eV")
    print(f"Relative drift: {etot_drift/abs(np.mean(etots))*100:.4f} %")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(times, temps, 'b-', alpha=0.7)
    ax1.set_xlabel('Time (fs)')
    ax1.set_ylabel('Temperature (K)')
    ax1.set_title('Temperature vs. Time (NVE)')
    ax1.grid(True, alpha=0.3)

    ax2.plot(times, np.array(etots) - etots[0], 'g-', alpha=0.7)
    ax2.set_xlabel('Time (fs)')
    ax2.set_ylabel('Total Energy - E(0) (eV)')
    ax2.set_title('Energy Conservation (NVE)')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('md_nve_analysis.png', dpi=300)
    print(f"NVE analysis plot saved to md_nve_analysis.png\n")
    plt.close()


def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("ASE Optimization and MD Examples")
    print("=" * 60 + "\n")

    structure_optimization_example()
    molecular_dynamics_nvt()
    molecular_dynamics_nve()

    print("=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
