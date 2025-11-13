"""
使用SchNet模型进行分子动力学模拟

使用方法:
    python run_md_simulation.py --model_path ./models/schnet_qm9/best_model.pth
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.io import read, write
from ase.io.trajectory import Trajectory
from schnetpack.interfaces import SpkCalculator


def create_molecule(molecule_type='ethane'):
    """
    创建测试分子

    支持的分子:
        - ethane: 乙烷 C2H6
        - methane: 甲烷 CH4
        - water: 水 H2O
    """
    if molecule_type == 'ethane':
        atoms = Atoms(
            'C2H6',
            positions=[
                [0.0, 0.0, 0.0],     # C
                [1.54, 0.0, 0.0],    # C
                [-0.51, 0.89, 0.0],  # H
                [-0.51, -0.44, 0.89],# H
                [-0.51, -0.44, -0.89],# H
                [2.05, 0.44, 0.89],  # H
                [2.05, 0.44, -0.89], # H
                [2.05, -0.89, 0.0],  # H
            ]
        )
    elif molecule_type == 'methane':
        atoms = Atoms(
            'CH4',
            positions=[
                [0.0, 0.0, 0.0],      # C
                [0.63, 0.63, 0.63],   # H
                [-0.63, -0.63, 0.63], # H
                [-0.63, 0.63, -0.63], # H
                [0.63, -0.63, -0.63], # H
            ]
        )
    elif molecule_type == 'water':
        atoms = Atoms(
            'H2O',
            positions=[
                [0.0, 0.0, 0.0],      # O
                [0.96, 0.0, 0.0],     # H
                [-0.24, 0.93, 0.0],   # H
            ]
        )
    else:
        raise ValueError(f"不支持的分子类型: {molecule_type}")

    return atoms


def setup_calculator(model_path, device='cpu'):
    """
    设置SchNet计算器

    参数:
        model_path: 模型路径
        device: 计算设备
    """
    calculator = SpkCalculator(
        model_file=model_path,
        neighbor_list='ase',
        energy_key='energy_U0',
        force_key='forces',
        device=device
    )
    return calculator


def run_md(atoms, calculator, temperature=300, timestep=1.0,
           n_steps=1000, interval=10, trajectory_file='md.traj'):
    """
    运行分子动力学模拟

    参数:
        atoms: ASE Atoms对象
        calculator: 能量/力计算器
        temperature: 温度 (K)
        timestep: 时间步长 (fs)
        n_steps: 模拟步数
        interval: 轨迹保存间隔
        trajectory_file: 轨迹文件名
    """
    # 设置计算器
    atoms.set_calculator(calculator)

    # 初始化速度(Maxwell-Boltzmann分布)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

    # 创建Langevin动力学对象
    dyn = Langevin(
        atoms,
        timestep=timestep * units.fs,
        temperature_K=temperature,
        friction=0.01  # 摩擦系数 (1/fs)
    )

    # 设置轨迹记录
    traj = Trajectory(trajectory_file, 'w', atoms)
    dyn.attach(traj.write, interval=interval)

    # 能量和温度监控
    energies = []
    temperatures = []

    def monitor():
        E_pot = atoms.get_potential_energy()
        E_kin = atoms.get_kinetic_energy()
        T = atoms.get_temperature()

        energies.append([E_pot, E_kin, E_pot + E_kin])
        temperatures.append(T)

    dyn.attach(monitor, interval=interval)

    # 运行模拟
    print(f"开始MD模拟:")
    print(f"  分子: {atoms.get_chemical_formula()}")
    print(f"  温度: {temperature} K")
    print(f"  时间步长: {timestep} fs")
    print(f"  总步数: {n_steps}")
    print(f"  总时间: {n_steps * timestep / 1000:.2f} ps")
    print("-" * 60)

    dyn.run(steps=n_steps)

    print("\n模拟完成!")
    print(f"轨迹已保存到: {trajectory_file}")

    return np.array(energies), np.array(temperatures)


def analyze_trajectory(trajectory_file, output_dir='.'):
    """
    分析MD轨迹

    包括:
    1. 能量和温度随时间变化
    2. 键长变化
    3. 结构可视化
    """
    # 读取轨迹
    traj = read(trajectory_file, ':')
    n_frames = len(traj)

    print(f"\n分析轨迹: {n_frames} 帧")

    # 提取能量
    energies = np.array([atoms.get_potential_energy() for atoms in traj])

    # 提取温度
    temperatures = np.array([atoms.get_temperature() for atoms in traj])

    # 提取键长(以第一个键为例)
    if len(traj[0]) >= 2:
        bond_lengths = np.array([atoms.get_distance(0, 1) for atoms in traj])
    else:
        bond_lengths = None

    # 绘图
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 能量
    axes[0, 0].plot(energies, color='blue')
    axes[0, 0].set_xlabel('Time Step', fontsize=12)
    axes[0, 0].set_ylabel('Potential Energy (eV)', fontsize=12)
    axes[0, 0].set_title('Potential Energy vs Time', fontsize=14)
    axes[0, 0].grid(True, alpha=0.3)

    # 温度
    axes[0, 1].plot(temperatures, color='red')
    axes[0, 1].axhline(temperatures.mean(), color='black',
                       linestyle='--', label=f'Mean: {temperatures.mean():.1f} K')
    axes[0, 1].set_xlabel('Time Step', fontsize=12)
    axes[0, 1].set_ylabel('Temperature (K)', fontsize=12)
    axes[0, 1].set_title('Temperature vs Time', fontsize=14)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 键长
    if bond_lengths is not None:
        axes[1, 0].plot(bond_lengths, color='green')
        axes[1, 0].set_xlabel('Time Step', fontsize=12)
        axes[1, 0].set_ylabel('Bond Length (Å)', fontsize=12)
        axes[1, 0].set_title('Bond Length vs Time (atoms 0-1)', fontsize=14)
        axes[1, 0].grid(True, alpha=0.3)

    # 能量分布
    axes[1, 1].hist(energies, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(energies.mean(), color='red',
                       linestyle='--', linewidth=2,
                       label=f'Mean: {energies.mean():.4f} eV')
    axes[1, 1].set_xlabel('Potential Energy (eV)', fontsize=12)
    axes[1, 1].set_ylabel('Count', fontsize=12)
    axes[1, 1].set_title('Energy Distribution', fontsize=14)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/md_analysis.png', dpi=150, bbox_inches='tight')
    print(f"分析图表已保存到: {output_dir}/md_analysis.png")

    # 统计信息
    print("\n统计信息:")
    print(f"  平均能量: {energies.mean():.4f} ± {energies.std():.4f} eV")
    print(f"  平均温度: {temperatures.mean():.1f} ± {temperatures.std():.1f} K")
    if bond_lengths is not None:
        print(f"  平均键长: {bond_lengths.mean():.4f} ± {bond_lengths.std():.4f} Å")


def compute_rdf(trajectory_file, atom_pair=[0, 1], r_max=5.0, n_bins=100):
    """
    计算径向分布函数 (RDF)

    参数:
        trajectory_file: 轨迹文件
        atom_pair: 原子对类型(通过符号或索引)
        r_max: 最大距离
        n_bins: 距离bin数量
    """
    traj = read(trajectory_file, ':')

    bins = np.linspace(0, r_max, n_bins)
    dr = bins[1] - bins[0]
    rdf = np.zeros(n_bins - 1)

    # 如果atom_pair是符号,转换为索引
    if isinstance(atom_pair[0], str):
        symbols = traj[0].get_chemical_symbols()
        indices1 = [i for i, sym in enumerate(symbols) if sym == atom_pair[0]]
        indices2 = [i for i, sym in enumerate(symbols) if sym == atom_pair[1]]
    else:
        indices1 = [atom_pair[0]]
        indices2 = [atom_pair[1]]

    # 计算RDF
    for atoms in traj:
        for i in indices1:
            for j in indices2:
                if i != j:
                    d = atoms.get_distance(i, j)
                    if d < r_max:
                        bin_idx = int(d / dr)
                        if bin_idx < len(rdf):
                            rdf[bin_idx] += 1

    # 简单归一化
    rdf /= len(traj)

    r_values = bins[:-1] + dr / 2
    return r_values, rdf


def main():
    parser = argparse.ArgumentParser(description='Run MD simulation with SchNet')
    parser.add_argument('--model_path', type=str, required=True,
                       help='SchNet模型路径')
    parser.add_argument('--molecule', type=str, default='ethane',
                       choices=['ethane', 'methane', 'water'],
                       help='分子类型')
    parser.add_argument('--temperature', type=float, default=300,
                       help='温度 (K)')
    parser.add_argument('--timestep', type=float, default=1.0,
                       help='时间步长 (fs)')
    parser.add_argument('--n_steps', type=int, default=1000,
                       help='模拟步数')
    parser.add_argument('--interval', type=int, default=10,
                       help='轨迹保存间隔')
    parser.add_argument('--device', type=str, default='cpu',
                       help='计算设备')
    parser.add_argument('--output_dir', type=str, default='./md_results',
                       help='结果保存目录')

    args = parser.parse_args()

    # 创建输出目录
    import os
    os.makedirs(args.output_dir, exist_ok=True)

    # 创建分子
    atoms = create_molecule(args.molecule)
    print(f"创建分子: {atoms.get_chemical_formula()}")
    print(f"原子数: {len(atoms)}")

    # 设置计算器
    calculator = setup_calculator(args.model_path, args.device)

    # 运行MD
    trajectory_file = os.path.join(args.output_dir, 'md_trajectory.traj')
    energies, temperatures = run_md(
        atoms, calculator,
        temperature=args.temperature,
        timestep=args.timestep,
        n_steps=args.n_steps,
        interval=args.interval,
        trajectory_file=trajectory_file
    )

    # 分析轨迹
    analyze_trajectory(trajectory_file, args.output_dir)

    # 计算RDF
    if len(atoms) >= 2:
        r, g_r = compute_rdf(trajectory_file, atom_pair=[0, 1])
        plt.figure(figsize=(8, 5))
        plt.plot(r, g_r, linewidth=2)
        plt.xlabel('Distance (Å)', fontsize=12)
        plt.ylabel('g(r)', fontsize=12)
        plt.title('Radial Distribution Function', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.savefig(f'{args.output_dir}/rdf.png', dpi=150)
        print(f"RDF图已保存")

    print(f"\n所有结果已保存到: {args.output_dir}")


if __name__ == '__main__':
    main()
