"""
训练SchNet模型在QM9数据集上预测分子性质

使用方法:
    python train_schnet.py --property energy_U0 --epochs 100
"""

import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import schnetpack as spk
from schnetpack.datasets import QM9
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt


def setup_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Train SchNet on QM9')

    # 数据参数
    parser.add_argument('--datapath', type=str, default='./qm9_data',
                       help='QM9数据集路径')
    parser.add_argument('--property', type=str, default='energy_U0',
                       help='要预测的性质')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--split', type=float, nargs=3, default=[0.8, 0.1, 0.1],
                       help='训练/验证/测试集分割比例')

    # 模型参数
    parser.add_argument('--n_atom_basis', type=int, default=128,
                       help='原子特征维度')
    parser.add_argument('--n_filters', type=int, default=128,
                       help='滤波器数量')
    parser.add_argument('--n_interactions', type=int, default=6,
                       help='交互模块数量')
    parser.add_argument('--cutoff', type=float, default=5.0,
                       help='截断半径 (Å)')
    parser.add_argument('--n_gaussians', type=int, default=50,
                       help='径向基函数数量')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=300,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--lr_patience', type=int, default=25,
                       help='学习率衰减的耐心值')
    parser.add_argument('--lr_decay', type=float, default=0.5,
                       help='学习率衰减率')
    parser.add_argument('--device', type=str, default='cuda',
                       help='训练设备 (cuda/cpu)')

    # 输出参数
    parser.add_argument('--model_path', type=str, default='./models/schnet_qm9',
                       help='模型保存路径')
    parser.add_argument('--log_interval', type=int, default=10,
                       help='日志输出间隔')

    return parser.parse_args()


def load_data(args):
    """加载并分割QM9数据集"""
    print("正在加载QM9数据集...")

    # 下载/加载数据
    dataset = QM9(
        args.datapath,
        download=True,
        remove_uncharacterized=True
    )

    print(f"数据集大小: {len(dataset)}")
    print(f"可用性质: {dataset.available_properties}")

    # 数据分割
    n_total = len(dataset)
    n_train = int(args.split[0] * n_total)
    n_val = int(args.split[1] * n_total)

    train_idx = list(range(0, n_train))
    val_idx = list(range(n_train, n_train + n_val))
    test_idx = list(range(n_train + n_val, n_total))

    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    test_dataset = torch.utils.data.Subset(dataset, test_idx)

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}, 测试集: {len(test_dataset)}")

    # 数据加载器
    train_loader = spk.AtomsLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4
    )

    val_loader = spk.AtomsLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=4
    )

    test_loader = spk.AtomsLoader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=4
    )

    return train_loader, val_loader, test_loader


def build_model(args):
    """构建SchNet模型"""
    print("正在构建SchNet模型...")

    # SchNet表示
    representation = spk.representation.SchNet(
        n_atom_basis=args.n_atom_basis,
        n_filters=args.n_filters,
        n_interactions=args.n_interactions,
        cutoff=args.cutoff,
        n_gaussians=args.n_gaussians
    )

    # 输出模块(原子级预测后求和)
    output_module = spk.atomistic.Atomwise(
        n_in=args.n_atom_basis,
        property=args.property,
        n_layers=2,
        n_neurons=[args.n_atom_basis, args.n_atom_basis // 2]
    )

    # 完整模型
    model = spk.model.AtomisticModel(representation, [output_module])

    # 统计参数数量
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数数量: {n_params:,}")

    return model


def train_epoch(model, loader, optimizer, criterion, device, property_name):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="Training", leave=False):
        # 转移到设备
        batch = {k: v.to(device) for k, v in batch.items()}

        # 前向传播
        pred = model(batch)

        # 计算损失
        loss = criterion(pred[property_name], batch[property_name])

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


def validate(model, loader, criterion, device, property_name):
    """验证模型"""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            pred = model(batch)
            loss = criterion(pred[property_name], batch[property_name])
            total_loss += loss.item()
            n_batches += 1

    return total_loss / n_batches


def main():
    args = setup_args()

    # 创建输出目录
    os.makedirs(args.model_path, exist_ok=True)

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载数据
    train_loader, val_loader, test_loader = load_data(args)

    # 构建模型
    model = build_model(args)
    model.to(device)

    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=args.lr_decay,
        patience=args.lr_patience,
        verbose=True
    )

    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'lr': []
    }

    best_val_loss = float('inf')

    print("\n开始训练...")
    print("=" * 80)

    for epoch in range(args.epochs):
        # 训练
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion,
            device, args.property
        )

        # 验证
        val_loss = validate(model, val_loader, criterion, device, args.property)

        # 学习率调度
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        # 记录历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['lr'].append(current_lr)

        # 打印进度
        if (epoch + 1) % args.log_interval == 0:
            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"Train Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f} | "
                  f"LR: {current_lr:.6f}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                model.state_dict(),
                os.path.join(args.model_path, 'best_model.pth')
            )
            print(f"  → 保存最佳模型 (Val Loss: {val_loss:.6f})")

        # 定期保存检查点
        if (epoch + 1) % 50 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, os.path.join(args.model_path, f'checkpoint_epoch{epoch+1}.pth'))

    print("=" * 80)
    print("训练完成!")
    print(f"最佳验证损失: {best_val_loss:.6f}")

    # 测试集评估
    model.load_state_dict(torch.load(os.path.join(args.model_path, 'best_model.pth')))
    test_loss = validate(model, test_loader, criterion, device, args.property)
    print(f"测试集损失: {test_loss:.6f}")

    # 保存训练历史
    np.savez(
        os.path.join(args.model_path, 'training_history.npz'),
        train_loss=history['train_loss'],
        val_loss=history['val_loss'],
        lr=history['lr']
    )

    # 绘制训练曲线
    plot_training_curve(history, args.model_path)

    print(f"\n模型和训练历史已保存到: {args.model_path}")


def plot_training_curve(history, save_path):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].set_yscale('log')
    axes[0].legend()
    axes[0].grid(True)
    axes[0].set_title('Training and Validation Loss')

    # 学习率曲线
    axes[1].plot(history['lr'], color='orange')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Learning Rate')
    axes[1].set_yscale('log')
    axes[1].grid(True)
    axes[1].set_title('Learning Rate Schedule')

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_curve.png'), dpi=150)
    print("训练曲线已保存")


if __name__ == '__main__':
    main()
