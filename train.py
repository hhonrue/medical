"""
ResViT 图像转换训练脚本
CEUS to DWI 图像转换任务
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# 导入你的模型
from model3 import create_resvit_model


def save_test_results(model, test_loader, device, epoch, save_dir, num_samples=5):
    """保存测试结果的可视化图像"""
    model.eval()
    save_path = os.path.join(save_dir, f'epoch_{epoch}')
    os.makedirs(save_path, exist_ok=True)

    # 创建子文件夹
    input_dir = os.path.join(save_path, 'input')
    output_dir = os.path.join(save_path, 'output')
    target_dir = os.path.join(save_path, 'target')
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)

    saved_count = 0
    to_pil = transforms.ToPILImage()

    with torch.no_grad():
        for batch_idx, (source, target) in enumerate(test_loader):
            source = source.to(device)
            target = target.to(device)
            output = model(source)

            # 保存每张图像
            for i in range(source.size(0)):
                if saved_count >= num_samples:
                    break

                # 保存输入图像
                input_img = to_pil(source[i].cpu())
                input_img.save(os.path.join(input_dir, f'sample_{saved_count + 1}.png'))

                # 保存输出图像
                output_img = to_pil(torch.clamp(output[i].cpu(), 0, 1))
                output_img.save(os.path.join(output_dir, f'sample_{saved_count + 1}.png'))

                # 保存真实图像
                target_img = to_pil(target[i].cpu())
                target_img.save(os.path.join(target_dir, f'sample_{saved_count + 1}.png'))

                saved_count += 1

            if saved_count >= num_samples:
                break

    print(f"已保存 {saved_count} 组测试图像到: {save_path}")

class ImagePairDataset(Dataset):
    """图像对数据集加载器"""

    def __init__(self, data_dir, mode='train', transform=None):
        """
        Args:
            data_dir: 数据集根目录 (例如 'dataset')
            mode: 'train' 或 'test'
            transform: 图像变换
        """
        self.data_dir = data_dir
        self.mode = mode
        self.transform = transform

        # 设置源图像和目标图像路径
        self.source_dir = os.path.join(data_dir, mode, 'CEUS')
        self.target_dir = os.path.join(data_dir, mode, 'T2FS')

        # 获取所有图像文件名
        self.image_files = sorted([f for f in os.listdir(self.source_dir)
                                   if f.endswith(('.JPG', '.png', '.jpg','.jpeg'))])

        print(f"加载 {mode} 数据集: {len(self.image_files)} 张图像对")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # 读取源图像和目标图像
        source_path = os.path.join(self.source_dir, self.image_files[idx])
        target_path = os.path.join(self.target_dir, self.image_files[idx])

        source_img = Image.open(source_path).convert('RGB')
        target_img = Image.open(target_path).convert('RGB')

        if self.transform:
            source_img = self.transform(source_img)
            target_img = self.transform(target_img)

        return source_img, target_img


def calculate_psnr(img1, img2, max_value=1.0):
    """计算PSNR (Peak Signal-to-Noise Ratio)"""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(max_value / torch.sqrt(mse))
    return psnr.item()


def calculate_ssim(img1, img2, window_size=11, size_average=True):
    """
    计算SSIM (Structural Similarity Index)
    简化版本的SSIM实现
    """
    C1 = (0.01) ** 2
    C2 = (0.03) ** 2

    mu1 = torch.nn.functional.avg_pool2d(img1, window_size, 1, padding=window_size // 2)
    mu2 = torch.nn.functional.avg_pool2d(img2, window_size, 1, padding=window_size // 2)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.nn.functional.avg_pool2d(img1 * img1, window_size, 1, padding=window_size // 2) - mu1_sq
    sigma2_sq = torch.nn.functional.avg_pool2d(img2 * img2, window_size, 1, padding=window_size // 2) - mu2_sq
    sigma12 = torch.nn.functional.avg_pool2d(img1 * img2, window_size, 1, padding=window_size // 2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean().item()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    batch_count = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for source, target in pbar:
        source = source.to(device)
        target = target.to(device)

        # 前向传播
        optimizer.zero_grad()
        output = model(source)
        loss = criterion(output, target)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        batch_count += 1

        # 更新进度条
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    epoch_loss = running_loss / batch_count
    return epoch_loss


def validate(model, test_loader, criterion, device):
    """验证模型"""
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    batch_count = 0

    with torch.no_grad():
        for source, target in tqdm(test_loader, desc='Validating'):
            source = source.to(device)
            target = target.to(device)

            output = model(source)
            loss = criterion(output, target)

            # 计算指标
            total_loss += loss.item()

            # 计算PSNR和SSIM（批量处理）
            for i in range(output.size(0)):
                psnr = calculate_psnr(output[i], target[i])
                ssim = calculate_ssim(output[i:i + 1], target[i:i + 1])
                total_psnr += psnr
                total_ssim += ssim

            batch_count += source.size(0)

    avg_loss = total_loss / len(test_loader)
    avg_psnr = total_psnr / batch_count
    avg_ssim = total_ssim / batch_count

    return avg_loss, avg_psnr, avg_ssim


def save_checkpoint(model, optimizer, epoch, loss, save_path, is_best=False):
    """保存模型检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, save_path)
    if is_best:
        best_path = save_path.replace('.pth', '_best.pth')
        torch.save(checkpoint, best_path)
        print(f"保存最佳模型到: {best_path}")


def format_time(seconds):
    """格式化时间显示"""
    return str(timedelta(seconds=int(seconds)))


def main():
    # ==================== 配置参数 ====================
    # 数据集路径
    DATA_DIR = 'dataset_split'

    # 训练参数
    IMG_SIZE = 128
    BATCH_SIZE = 8
    NUM_EPOCHS = 100
    LEARNING_RATE = 2e-4
    TEST_INTERVAL = 10  # 每10个epoch测试一次
    SAVE_INTERVAL = 50  # 每10个epoch保存一次

    # 模型参数
    MODEL_NAME = 'b16'  # 'b16' 或 'l16'
    INPUT_CHANNELS = 3
    OUTPUT_CHANNELS = 3

    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建保存目录
    CHECKPOINT_DIR = 'checkpoints'
    RESULTS_DIR = 'test_results'  # 添加这一行
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)  # 添加这一行

    # ==================== 数据准备 ====================
    print("\n" + "=" * 60)
    print("准备数据集...")
    print("=" * 60)

    # 定义数据转换
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),  # 转换为[0, 1]范围
    ])

    # 创建数据集
    train_dataset = ImagePairDataset(DATA_DIR, mode='train', transform=transform)
    test_dataset = ImagePairDataset(DATA_DIR, mode='test', transform=transform)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"批次大小: {BATCH_SIZE}")
    print(f"训练批次数: {len(train_loader)}")

    # ==================== 模型创建 ====================
    print("\n" + "=" * 60)
    print("创建模型...")
    print("=" * 60)

    model = create_resvit_model(
        model_name=MODEL_NAME,
        input_dim=INPUT_CHANNELS,
        img_size=IMG_SIZE,
        output_dim=OUTPUT_CHANNELS,
        pretrained_path=None  # 如果有预训练权重，可以在这里指定路径
    )
    model = model.to(device)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"模型大小: {total_params * 4 / (1024 ** 2):.2f} MB")

    # ==================== 损失函数和优化器 ====================
    criterion = nn.L1Loss()  # L1损失
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 学习率调度器（可选）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )

    # ==================== 训练循环 ====================
    print("\n" + "=" * 60)
    print("开始训练...")
    print("=" * 60)

    best_psnr = 0.0
    train_losses = []
    val_losses = []
    val_psnrs = []
    val_ssims = []

    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start_time = time.time()

        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        train_losses.append(train_loss)

        # 计算剩余时间
        epoch_time = time.time() - epoch_start_time
        elapsed_time = time.time() - start_time
        avg_epoch_time = elapsed_time / epoch
        remaining_epochs = NUM_EPOCHS - epoch
        estimated_remaining_time = avg_epoch_time * remaining_epochs

        print(f"\nEpoch [{epoch}/{NUM_EPOCHS}] - 训练损失: {train_loss:.6f}")
        print(f"本轮用时: {format_time(epoch_time)} | "
              f"已用时间: {format_time(elapsed_time)} | "
              f"预计剩余: {format_time(estimated_remaining_time)}")

        if epoch % TEST_INTERVAL == 0 or epoch == NUM_EPOCHS:
            print(f"\n{'=' * 60}")
            print(f"Epoch {epoch} - 执行测试...")
            print(f"{'=' * 60}")

            val_loss, val_psnr, val_ssim = validate(model, test_loader, criterion, device)
            val_losses.append(val_loss)
            val_psnrs.append(val_psnr)
            val_ssims.append(val_ssim)

            print(f"验证结果:")
            print(f"  损失: {val_loss:.6f}")
            print(f"  PSNR: {val_psnr:.4f} dB")
            print(f"  SSIM: {val_ssim:.4f}")

            # 添加这一段：保存测试结果图像
            print(f"\n保存测试结果图像...")
            save_test_results(model, test_loader, device, epoch, RESULTS_DIR, num_samples=5)

            # 学习率调度
            scheduler.step(val_loss)

            # 保存最佳模型
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                save_path = os.path.join(CHECKPOINT_DIR, f'model_epoch_{epoch}.pth')
                save_checkpoint(model, optimizer, epoch, val_loss, save_path, is_best=True)
                print(f"✓ 新的最佳PSNR: {best_psnr:.4f} dB")

        # 定期保存检查点
        if epoch % SAVE_INTERVAL == 0:
            save_path = os.path.join(CHECKPOINT_DIR, f'model_epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, epoch, train_loss, save_path)
            print(f"✓ 保存检查点: {save_path}")

        print("-" * 60)

    # ==================== 训练完成 ====================
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"总训练时间: {format_time(total_time)}")
    print(f"最佳PSNR: {best_psnr:.4f} dB")
    print(f"模型保存在: {CHECKPOINT_DIR}/")

    # ==================== 绘制训练曲线 ====================
    print("\n生成训练曲线...")

    plt.figure(figsize=(15, 5))

    # 训练损失
    plt.subplot(1, 3, 1)
    plt.plot(range(1, len(train_losses) + 1), train_losses, 'b-', label='Train Loss')
    if val_losses:
        test_epochs = [i * TEST_INTERVAL for i in range(1, len(val_losses) + 1)]
        plt.plot(test_epochs, val_losses, 'r-', label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('L1 Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # PSNR
    plt.subplot(1, 3, 2)
    if val_psnrs:
        test_epochs = [i * TEST_INTERVAL for i in range(1, len(val_psnrs) + 1)]
        plt.plot(test_epochs, val_psnrs, 'g-', label='PSNR')
    plt.xlabel('Epoch')
    plt.ylabel('PSNR (dB)')
    plt.title('Validation PSNR')
    plt.legend()
    plt.grid(True)

    # SSIM
    plt.subplot(1, 3, 3)
    if val_ssims:
        test_epochs = [i * TEST_INTERVAL for i in range(1, len(val_ssims) + 1)]
        plt.plot(test_epochs, val_ssims, 'm-', label='SSIM')
    plt.xlabel('Epoch')
    plt.ylabel('SSIM')
    plt.title('Validation SSIM')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'training_curves.png'), dpi=150)
    print(f"训练曲线已保存到: {CHECKPOINT_DIR}/training_curves.png")

    # 保存训练历史
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_psnrs': val_psnrs,
        'val_ssims': val_ssims,
        'best_psnr': best_psnr
    }
    torch.save(history, os.path.join(CHECKPOINT_DIR, 'training_history.pth'))
    print(f"训练历史已保存到: {CHECKPOINT_DIR}/training_history.pth")


if __name__ == '__main__':
    main()