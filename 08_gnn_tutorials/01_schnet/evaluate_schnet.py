"""
评估训练好的SchNet模型

使用方法:
    python evaluate_schnet.py --model_path ./models/schnet_qm9/best_model.pth
"""

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import schnetpack as spk
from schnetpack.datasets import QM9
from tqdm import tqdm


def evaluate_model(model, test_loader, device, property_name='energy_U0'):
    """
    在测试集上评估模型

    返回:
        predictions: 预测值数组
        targets: 真实值数组
        metrics: 评估指标字典
    """
    model.eval()
    predictions = []
    targets = []

    print("正在评估模型...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            # 转移到设备
            batch = {k: v.to(device) for k, v in batch.items()}

            # 预测
            pred = model(batch)

            predictions.append(pred[property_name].cpu().numpy())
            targets.append(batch[property_name].cpu().numpy())

    # 合并所有批次
    predictions = np.concatenate(predictions).flatten()
    targets = np.concatenate(targets).flatten()

    # 计算评估指标
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    r2 = r2_score(targets, predictions)

    # 相对误差
    mape = np.mean(np.abs((predictions - targets) / targets)) * 100

    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'R²': r2,
        'MAPE': mape
    }

    return predictions, targets, metrics


def print_metrics(metrics):
    """打印评估指标"""
    print("\n" + "=" * 60)
    print("测试集性能评估")
    print("=" * 60)
    for key, value in metrics.items():
        if key == 'MAPE':
            print(f"{key:10s}: {value:10.4f} %")
        else:
            print(f"{key:10s}: {value:10.6f}")
    print("=" * 60 + "\n")


def plot_predictions(predictions, targets, save_path='prediction_plot.png'):
    """
    绘制预测 vs 真实值图

    包括:
    1. 散点图(预测 vs 真实)
    2. 误差分布直方图
    """
    fig = plt.figure(figsize=(14, 5))

    # 子图1: 预测 vs 真实值
    ax1 = plt.subplot(1, 3, 1)
    ax1.scatter(targets, predictions, alpha=0.3, s=2)
    ax1.plot([targets.min(), targets.max()],
             [targets.min(), targets.max()],
             'r--', lw=2, label='Perfect Prediction')

    ax1.set_xlabel('True Value (eV)', fontsize=12)
    ax1.set_ylabel('Predicted Value (eV)', fontsize=12)
    ax1.set_title('Predictions vs True Values', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 子图2: 误差分布
    errors = predictions - targets
    ax2 = plt.subplot(1, 3, 2)
    ax2.hist(errors, bins=100, edgecolor='black', alpha=0.7)
    ax2.axvline(0, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('Prediction Error (eV)', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title(f'Error Distribution\nMAE = {np.abs(errors).mean():.4f} eV',
                  fontsize=14)
    ax2.grid(True, alpha=0.3)

    # 子图3: 累积分布
    ax3 = plt.subplot(1, 3, 3)
    abs_errors = np.abs(errors)
    sorted_errors = np.sort(abs_errors)
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100

    ax3.plot(sorted_errors, cumulative, linewidth=2)
    ax3.axvline(np.median(abs_errors), color='orange',
                linestyle='--', label=f'Median: {np.median(abs_errors):.4f} eV')
    ax3.axhline(90, color='green', linestyle='--', alpha=0.5)

    # 找到90%点
    idx_90 = np.searchsorted(cumulative, 90)
    error_90 = sorted_errors[idx_90]
    ax3.axvline(error_90, color='green', linestyle='--',
                label=f'90% < {error_90:.4f} eV')

    ax3.set_xlabel('Absolute Error (eV)', fontsize=12)
    ax3.set_ylabel('Cumulative Percentage (%)', fontsize=12)
    ax3.set_title('Cumulative Error Distribution', fontsize=14)
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"评估图表已保存到: {save_path}")


def analyze_errors_by_size(predictions, targets, test_loader):
    """
    按分子大小分析误差

    参数:
        predictions: 预测值
        targets: 真实值
        test_loader: 测试数据加载器
    """
    errors = np.abs(predictions - targets)

    # 提取分子大小
    molecule_sizes = []
    for batch in test_loader:
        n_atoms = batch['_atomic_numbers'].shape[1]  # 每个分子的原子数
        molecule_sizes.extend([n_atoms] * batch['_atomic_numbers'].shape[0])

    molecule_sizes = np.array(molecule_sizes[:len(errors)])

    # 按大小分组
    unique_sizes = np.unique(molecule_sizes)
    size_errors = {}

    for size in unique_sizes:
        mask = molecule_sizes == size
        size_errors[size] = errors[mask].mean()

    # 绘图
    plt.figure(figsize=(10, 5))
    sizes = list(size_errors.keys())
    mae_by_size = list(size_errors.values())

    plt.bar(sizes, mae_by_size, edgecolor='black', alpha=0.7)
    plt.xlabel('Number of Atoms', fontsize=12)
    plt.ylabel('Mean Absolute Error (eV)', fontsize=12)
    plt.title('Prediction Error vs Molecule Size', fontsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    plt.savefig('error_by_size.png', dpi=150)
    print("按分子大小的误差分析图已保存")


def main():
    parser = argparse.ArgumentParser(description='Evaluate SchNet model')
    parser.add_argument('--model_path', type=str, required=True,
                       help='训练好的模型路径')
    parser.add_argument('--datapath', type=str, default='./qm9_data',
                       help='QM9数据集路径')
    parser.add_argument('--property', type=str, default='energy_U0',
                       help='要评估的性质')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                       help='结果保存目录')

    args = parser.parse_args()

    # 创建输出目录
    import os
    os.makedirs(args.output_dir, exist_ok=True)

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载数据集
    print("正在加载数据集...")
    dataset = QM9(args.datapath, download=False, remove_uncharacterized=True)

    # 测试集索引(与训练时一致)
    n_total = len(dataset)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    test_idx = list(range(n_train + n_val, n_total))

    test_dataset = torch.utils.data.Subset(dataset, test_idx)
    test_loader = spk.AtomsLoader(test_dataset, batch_size=args.batch_size)

    print(f"测试集大小: {len(test_dataset)}")

    # 加载模型
    print(f"正在加载模型: {args.model_path}")

    # 需要先构建模型结构(根据训练时的配置)
    representation = spk.representation.SchNet(
        n_atom_basis=128,
        n_filters=128,
        n_interactions=6,
        cutoff=5.0,
        n_gaussians=50
    )

    output_module = spk.atomistic.Atomwise(
        n_in=128,
        property=args.property,
        n_layers=2,
        n_neurons=[128, 64]
    )

    model = spk.model.AtomisticModel(representation, [output_module])
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)

    # 评估模型
    predictions, targets, metrics = evaluate_model(
        model, test_loader, device, args.property
    )

    # 打印指标
    print_metrics(metrics)

    # 保存结果
    np.savez(
        os.path.join(args.output_dir, 'predictions.npz'),
        predictions=predictions,
        targets=targets,
        metrics=metrics
    )

    # 绘图
    plot_predictions(
        predictions, targets,
        os.path.join(args.output_dir, 'prediction_plot.png')
    )

    # 按分子大小分析误差
    # analyze_errors_by_size(predictions, targets, test_loader)

    print("\n评估完成!")
    print(f"结果已保存到: {args.output_dir}")


if __name__ == '__main__':
    main()
