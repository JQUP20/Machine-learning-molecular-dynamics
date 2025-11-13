#!/usr/bin/env python
"""
Plot DeePMD training learning curves

Usage:
    python plot_learning_curve.py lcurve.out
"""

import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys


def plot_learning_curve(lcurve_file, output='learning_curve.png'):
    """绘制DeePMD学习曲线"""

    try:
        # 读取数据
        # 格式: step, rmse_e_trn, rmse_e_val, rmse_f_trn, rmse_f_val, lr
        data = np.loadtxt(lcurve_file, comments='#')

        if data.ndim == 1:
            data = data.reshape(1, -1)

        step = data[:, 0]

        # 根据列数判断数据格式
        if data.shape[1] >= 6:
            rmse_e_trn = data[:, 1]
            rmse_e_val = data[:, 2]
            rmse_f_trn = data[:, 3]
            rmse_f_val = data[:, 4]
            lr = data[:, 5]
            has_val = True
        elif data.shape[1] >= 4:
            rmse_e_trn = data[:, 1]
            rmse_f_trn = data[:, 2]
            lr = data[:, 3]
            has_val = False
        else:
            print("Error: Unexpected lcurve.out format")
            return

    except Exception as e:
        print(f"Error reading {lcurve_file}: {e}")
        return

    # 创建图表
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    # 能量误差
    ax1 = axes[0]
    ax1.plot(step, rmse_e_trn, label='Training', linewidth=2)
    if has_val:
        ax1.plot(step, rmse_e_val, label='Validation', linewidth=2, linestyle='--')
    ax1.set_xlabel('Training Steps', fontsize=12)
    ax1.set_ylabel('Energy RMSE (eV/atom)', fontsize=12)
    ax1.set_yscale('log')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Energy Error vs Training Steps', fontsize=14, fontweight='bold')

    # 力误差
    ax2 = axes[1]
    ax2.plot(step, rmse_f_trn, label='Training', linewidth=2, color='orange')
    if has_val:
        ax2.plot(step, rmse_f_val, label='Validation', linewidth=2,
                 linestyle='--', color='red')
    ax2.set_xlabel('Training Steps', fontsize=12)
    ax2.set_ylabel('Force RMSE (eV/Å)', fontsize=12)
    ax2.set_yscale('log')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Force Error vs Training Steps', fontsize=14, fontweight='bold')

    # 学习率
    ax3 = axes[2]
    ax3.plot(step, lr, linewidth=2, color='green')
    ax3.set_xlabel('Training Steps', fontsize=12)
    ax3.set_ylabel('Learning Rate', fontsize=12)
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    ax3.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')

    # 添加最终误差信息
    final_e = rmse_e_trn[-1]
    final_f = rmse_f_trn[-1]
    info_text = f'Final Training Errors:\n'
    info_text += f'Energy: {final_e:.6f} eV/atom\n'
    info_text += f'Force: {final_f:.6f} eV/Å'

    if has_val:
        final_e_val = rmse_e_val[-1]
        final_f_val = rmse_f_val[-1]
        info_text += f'\n\nFinal Validation Errors:\n'
        info_text += f'Energy: {final_e_val:.6f} eV/atom\n'
        info_text += f'Force: {final_f_val:.6f} eV/Å'

    fig.text(0.02, 0.02, info_text, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"✓ Learning curve saved to {output}")

    # 打印统计信息
    print("\n=== Training Statistics ===")
    print(f"Total steps: {int(step[-1])}")
    print(f"Initial learning rate: {lr[0]:.6e}")
    print(f"Final learning rate: {lr[-1]:.6e}")
    print(f"\nFinal Training Errors:")
    print(f"  Energy RMSE: {final_e:.6f} eV/atom")
    print(f"  Force RMSE:  {final_f:.6f} eV/Å")

    if has_val:
        print(f"\nFinal Validation Errors:")
        print(f"  Energy RMSE: {final_e_val:.6f} eV/atom")
        print(f"  Force RMSE:  {final_f_val:.6f} eV/Å")


def main():
    parser = argparse.ArgumentParser(
        description='Plot DeePMD learning curves',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('lcurve_file', help='lcurve.out文件路径')
    parser.add_argument('-o', '--output', default='learning_curve.png',
                        help='输出图片文件名')

    args = parser.parse_args()

    if not args.lcurve_file:
        print("Usage: python plot_learning_curve.py lcurve.out")
        sys.exit(1)

    plot_learning_curve(args.lcurve_file, args.output)


if __name__ == '__main__':
    main()
