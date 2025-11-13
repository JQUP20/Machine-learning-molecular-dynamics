#!/usr/bin/env python
"""
Convert VASP OUTCAR files to DeePMD format

Usage:
    python convert_vasp_to_deepmd.py /path/to/vasp/data ./output_dir --ratio 0.8
"""

import dpdata
import argparse
import os
from pathlib import Path


def convert_vasp_data(vasp_dir, output_dir, train_ratio=0.8, set_size=500):
    """
    将VASP计算结果转换为DeePMD格式并分割训练/验证集

    Args:
        vasp_dir: VASP计算目录（包含OUTCAR文件）
        output_dir: 输出目录
        train_ratio: 训练集比例
        set_size: 每个set文件夹的帧数
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 读取所有VASP数据
    print(f"Searching for OUTCAR files in {vasp_dir}...")
    multi_systems = dpdata.MultiSystems()

    outcar_files = list(Path(vasp_dir).rglob('OUTCAR'))
    print(f"Found {len(outcar_files)} OUTCAR files")

    for outcar in outcar_files:
        try:
            sys = dpdata.LabeledSystem(str(outcar), fmt='vasp/outcar')
            if len(sys) > 0:
                multi_systems.append(sys)
                print(f"✓ Loaded {len(sys)} frames from {outcar}")
        except Exception as e:
            print(f"✗ Error loading {outcar}: {e}")

    total_frames = multi_systems.get_nframes()
    print(f"\nTotal frames loaded: {total_frames}")

    if total_frames == 0:
        print("No data loaded! Please check your VASP output files.")
        return

    # 分割训练集和验证集
    train_size = int(total_frames * train_ratio)
    train_data = multi_systems[:train_size]
    valid_data = multi_systems[train_size:]

    print(f"\nSplitting data:")
    print(f"  Training: {train_data.get_nframes()} frames ({train_ratio*100:.0f}%)")
    print(f"  Validation: {valid_data.get_nframes()} frames ({(1-train_ratio)*100:.0f}%)")

    # 保存为DeePMD格式
    train_dir = os.path.join(output_dir, 'training_data')
    valid_dir = os.path.join(output_dir, 'validation_data')

    print(f"\nSaving training data to {train_dir}...")
    train_data.to('deepmd/npy', train_dir, set_size=set_size)

    print(f"Saving validation data to {valid_dir}...")
    valid_data.to('deepmd/npy', valid_dir, set_size=set_size)

    print("\n✓ Conversion completed successfully!")
    print(f"\nYou can now train a DeePMD model using:")
    print(f"  dp train input.json")


def main():
    parser = argparse.ArgumentParser(
        description='Convert VASP OUTCAR to DeePMD format',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('vasp_dir', help='VASP数据目录（包含OUTCAR）')
    parser.add_argument('output_dir', help='DeePMD数据输出目录')
    parser.add_argument('--ratio', type=float, default=0.8,
                        help='训练集比例')
    parser.add_argument('--set-size', type=int, default=500,
                        help='每个set文件夹的帧数')

    args = parser.parse_args()

    # 验证输入
    if not os.path.exists(args.vasp_dir):
        print(f"Error: Directory {args.vasp_dir} does not exist!")
        return

    if args.ratio <= 0 or args.ratio >= 1:
        print(f"Error: ratio must be between 0 and 1!")
        return

    # 执行转换
    convert_vasp_data(
        args.vasp_dir,
        args.output_dir,
        args.ratio,
        args.set_size
    )


if __name__ == '__main__':
    main()
