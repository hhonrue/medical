"""
ResViT 医学图像翻译测试脚本
评估指标：PSNR, SSIM, MAE, RMSE, FID Score
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
from scipy import linalg

from model3 import create_resvit_model
import matplotlib
matplotlib.use('Agg')  # 避免显示窗口
import matplotlib.cm as cm


def create_difference_heatmap(img1, img2):
    """
    创建输出与目标之间的差异热力图

    Args:
        img1: 生成的图像 tensor (C, H, W)
        img2: 目标图像 tensor (C, H, W)

    Returns:
        PIL Image: 差异热力图
    """
    # 计算绝对差异（转为灰度）
    diff = torch.abs(img1 - img2)
    diff_gray = torch.mean(diff, dim=0)  # (H, W)

    # 转为numpy
    diff_np = diff_gray.cpu().numpy()

    # 归一化到 [0, 1]
    diff_np = (diff_np - diff_np.min()) / (diff_np.max() - diff_np.min() + 1e-8)

    # 应用热力图colormap (jet colormap，蓝色=低差异，红色=高差异)
    colormap = cm.get_cmap('jet')
    diff_colored = colormap(diff_np)

    # 转换为 PIL Image (去掉 alpha 通道)
    diff_colored_rgb = (diff_colored[:, :, :3] * 255).astype(np.uint8)
    diff_pil = Image.fromarray(diff_colored_rgb)

    return diff_pil




# ===================== 评估指标 =====================
def calculate_chc(img1, img2):
    """
    计算CHC (Content Harmony Consistency) - 内容协调一致性
    基于多尺度特征的一致性评估

    Args:
        img1: 生成的图像 tensor (B, C, H, W)
        img2: 目标图像 tensor (B, C, H, W)

    Returns:
        CHC值 (0-1之间，越接近1越好)
    """

    def extract_features(img, scales=[1, 0.5, 0.25]):
        """提取多尺度特征"""
        features = []
        for scale in scales:
            if scale != 1:
                h, w = int(img.shape[2] * scale), int(img.shape[3] * scale)
                scaled_img = F.interpolate(img, size=(h, w), mode='bilinear', align_corners=False)
            else:
                scaled_img = img

            # 计算梯度特征
            grad_x = torch.abs(scaled_img[:, :, :, 1:] - scaled_img[:, :, :, :-1])
            grad_y = torch.abs(scaled_img[:, :, 1:, :] - scaled_img[:, :, :-1, :])

            features.append({
                'mean': torch.mean(scaled_img),
                'std': torch.std(scaled_img),
                'grad_x': torch.mean(grad_x),
                'grad_y': torch.mean(grad_y)
            })

        return features

    # 提取两个图像的多尺度特征
    feat1 = extract_features(img1)
    feat2 = extract_features(img2)

    # 计算特征一致性
    consistency_scores = []
    for f1, f2 in zip(feat1, feat2):
        # 均值一致性
        mean_consistency = 1 - torch.abs(f1['mean'] - f2['mean'])
        # 标准差一致性
        std_consistency = 1 - torch.abs(f1['std'] - f2['std'])
        # 梯度一致性
        grad_x_consistency = 1 - torch.abs(f1['grad_x'] - f2['grad_x'])
        grad_y_consistency = 1 - torch.abs(f1['grad_y'] - f2['grad_y'])

        # 综合一致性得分
        scale_score = (mean_consistency + std_consistency +
                       grad_x_consistency + grad_y_consistency) / 4
        consistency_scores.append(scale_score)

    # 多尺度平均
    chc = torch.mean(torch.stack(consistency_scores))
    return torch.clamp(chc, 0, 1).item()


def calculate_coy(img1, img2, num_bins=256):
    """
    计算CoY (Coverage-Y) - 覆盖度
    衡量生成图像的像素强度分布覆盖目标图像分布的程度

    Args:
        img1: 生成的图像 tensor (B, C, H, W)
        img2: 目标图像 tensor (B, C, H, W)
        num_bins: 直方图的bin数量

    Returns:
        CoY值 (0-1之间，越接近1表示覆盖度越好)
    """
    # 转换为灰度值 [0, 1]
    gray1 = torch.mean(img1, dim=1).flatten().cpu()
    gray2 = torch.mean(img2, dim=1).flatten().cpu()

    # 计算直方图
    hist1, bins1 = np.histogram(gray1.numpy(), bins=num_bins, range=(0, 1), density=True)
    hist2, bins2 = np.histogram(gray2.numpy(), bins=num_bins, range=(0, 1), density=True)

    # 归一化直方图
    hist1 = hist1 / (np.sum(hist1) + 1e-8)
    hist2 = hist2 / (np.sum(hist2) + 1e-8)

    # 计算覆盖度：生成图像在目标图像有值的bin上的覆盖情况
    target_nonzero = hist2 > 1e-6  # 目标图像有意义的bins

    if np.sum(target_nonzero) == 0:
        return 1.0

    # 在目标有值的地方，生成图像也有值的比例
    coverage = np.sum((hist1 > 1e-6) & target_nonzero) / np.sum(target_nonzero)

    # 同时考虑分布相似度（使用直方图交集）
    intersection = np.minimum(hist1, hist2)
    similarity = np.sum(intersection)

    # 综合覆盖度和相似度
    coy = 0.6 * coverage + 0.4 * similarity

    return float(np.clip(coy, 0, 1))


def calculate_psnr(img1, img2, max_value=1.0):
    """计算PSNR"""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(max_value / torch.sqrt(mse))
    return psnr.item()


def calculate_ssim(img1, img2, window_size=11):
    """计算SSIM"""
    C1 = (0.01) ** 2
    C2 = (0.03) ** 2

    mu1 = F.avg_pool2d(img1, window_size, 1, padding=window_size // 2)
    mu2 = F.avg_pool2d(img2, window_size, 1, padding=window_size // 2)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.avg_pool2d(img1 * img1, window_size, 1, padding=window_size // 2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 * img2, window_size, 1, padding=window_size // 2) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, 1, padding=window_size // 2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean().item()


def calculate_mae(img1, img2):
    """计算MAE (Mean Absolute Error)"""
    return torch.mean(torch.abs(img1 - img2)).item()


def calculate_rmse(img1, img2):
    """计算RMSE (Root Mean Square Error)"""
    mse = torch.mean((img1 - img2) ** 2)
    return torch.sqrt(mse).item()


class InceptionV3FeatureExtractor(torch.nn.Module):
    """使用InceptionV3提取特征用于FID计算"""

    def __init__(self):
        super(InceptionV3FeatureExtractor, self).__init__()
        try:
            from torchvision.models import inception_v3
            inception = inception_v3(pretrained=True, transform_input=False)

            # 提取到最后的avgpool之前
            self.feature_extractor = torch.nn.Sequential(
                inception.Conv2d_1a_3x3,
                inception.Conv2d_2a_3x3,
                inception.Conv2d_2b_3x3,
                torch.nn.MaxPool2d(kernel_size=3, stride=2),
                inception.Conv2d_3b_1x1,
                inception.Conv2d_4a_3x3,
                torch.nn.MaxPool2d(kernel_size=3, stride=2),
                inception.Mixed_5b,
                inception.Mixed_5c,
                inception.Mixed_5d,
                inception.Mixed_6a,
                inception.Mixed_6b,
                inception.Mixed_6c,
                inception.Mixed_6d,
                inception.Mixed_6e,
                inception.Mixed_7a,
                inception.Mixed_7b,
                inception.Mixed_7c,
                torch.nn.AdaptiveAvgPool2d(output_size=(1, 1))
            )

            self.available = True
        except Exception as e:
            print(f"Warning: Could not load InceptionV3 for FID calculation: {e}")
            self.available = False

    def forward(self, x):
        # InceptionV3需要299x299输入
        if x.shape[2] != 299 or x.shape[3] != 299:
            x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)

        # 归一化到[-1, 1]
        x = 2 * x - 1

        features = self.feature_extractor(x)
        return features.squeeze(-1).squeeze(-1)


def calculate_fid(real_features, fake_features):
    """
    计算FID (Frechet Inception Distance)

    Args:
        real_features: 真实图像的特征 (N, D)
        fake_features: 生成图像的特征 (N, D)
    """
    # 计算均值和协方差
    mu1 = np.mean(real_features, axis=0)
    sigma1 = np.cov(real_features, rowvar=False)

    mu2 = np.mean(fake_features, axis=0)
    sigma2 = np.cov(fake_features, rowvar=False)

    # 计算均值差的平方
    diff = mu1 - mu2

    # 计算协方差矩阵的平方根
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

    # 检查并修正虚数
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    # 计算FID
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)

    return fid


# ===================== 测试函数 =====================

def test_model(model, test_loader, device, save_dir, fid_extractor=None):
    """
    测试模型并计算所有指标

    Returns:
        results_dict: 包含所有指标的字典
        image_results: 每张图像的详细结果
    """
    model.eval()

    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    results_dir = os.path.join(save_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # 指标累加器
    total_psnr = 0
    total_ssim = 0
    total_mae = 0
    total_rmse = 0
    total_chc = 0  # 新增
    total_coy = 0  # 新增

    # 用于FID计算的特征
    real_features_list = []
    fake_features_list = []

    # 每张图像的结果
    image_results = []

    # PIL转换器
    to_pil = transforms.ToPILImage()

    print("\n" + "=" * 80)
    print("Testing model and computing metrics...")
    print("=" * 80)

    with torch.no_grad():
        for batch_idx, (source, target, filenames) in enumerate(tqdm(test_loader, desc='Testing')):
            source = source.to(device)
            target = target.to(device)

            # ResViT 模型推理 - 直接传入输入图像
            translated = model(source)

            # 提取FID特征
            if fid_extractor is not None and fid_extractor.available:
                real_feat = fid_extractor(target).cpu().numpy()
                fake_feat = fid_extractor(translated).cpu().numpy()
                real_features_list.append(real_feat)
                fake_features_list.append(fake_feat)

            # 计算每张图像的指标
            for i in range(source.size(0)):
                src_img = source[i:i + 1]
                tgt_img = target[i:i + 1]
                trans_img = translated[i:i + 1]
                filename = filenames[i]

                # 计算原有指标
                psnr = calculate_psnr(trans_img, tgt_img)
                ssim = calculate_ssim(trans_img, tgt_img)
                mae = calculate_mae(trans_img, tgt_img)
                rmse = calculate_rmse(trans_img, tgt_img)

                # 计算新增指标
                chc = calculate_chc(trans_img, tgt_img)
                coy = calculate_coy(trans_img, tgt_img)

                # 累加
                total_psnr += psnr
                total_ssim += ssim
                total_mae += mae
                total_rmse += rmse
                total_chc += chc  # 新增
                total_coy += coy  # 新增

                # 记录结果
                image_results.append({
                    'filename': filename,
                    'PSNR': psnr,
                    'SSIM': ssim,
                    'MAE': mae,
                    'RMSE': rmse,
                    'CHC': chc,  # 新增
                    'CoY': coy  # 新增
                })

                # 保存图像（横向拼接：输入、输出、目标、差异图）
                src_pil = to_pil(src_img.squeeze(0).cpu())
                trans_pil = to_pil(torch.clamp(trans_img.squeeze(0).cpu(), 0, 1))
                tgt_pil = to_pil(tgt_img.squeeze(0).cpu())

                # 创建差异热力图
                diff_pil = create_difference_heatmap(
                    torch.clamp(trans_img.squeeze(0), 0, 1),
                    tgt_img.squeeze(0)
                )

                # 创建拼接图像（4张图：输入、输出、目标、差异）
                width, height = src_pil.size
                result_img = Image.new('RGB', (width * 4, height))
                result_img.paste(src_pil, (0, 0))
                result_img.paste(trans_pil, (width, 0))
                result_img.paste(tgt_pil, (width * 2, 0))
                result_img.paste(diff_pil, (width * 3, 0))

                # 保存
                save_path = os.path.join(results_dir, filename)
                result_img.save(save_path)

    # 计算平均指标
    num_images = len(image_results)
    avg_psnr = total_psnr / num_images
    avg_ssim = total_ssim / num_images
    avg_mae = total_mae / num_images
    avg_rmse = total_rmse / num_images
    avg_chc = total_chc / num_images  # 新增
    avg_coy = total_coy / num_images  # 新增

    # 计算FID
    fid_score = None
    if fid_extractor is not None and fid_extractor.available and len(real_features_list) > 0:
        real_features = np.concatenate(real_features_list, axis=0)
        fake_features = np.concatenate(fake_features_list, axis=0)
        fid_score = calculate_fid(real_features, fake_features)

    results_dict = {
        'PSNR': avg_psnr,
        'SSIM': avg_ssim,
        'MAE': avg_mae,
        'RMSE': avg_rmse,
        'CHC': avg_chc,  # 新增
        'CoY': avg_coy,  # 新增
        'FID': fid_score if fid_score is not None else 'N/A'
    }

    return results_dict, image_results


def print_results(results_dict):
    """打印结果"""
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"PSNR:       {results_dict['PSNR']:.4f} dB")
    print(f"SSIM:       {results_dict['SSIM']:.4f}")
    print(f"MAE:        {results_dict['MAE']:.4f}")
    print(f"RMSE:       {results_dict['RMSE']:.4f}")
    print(f"CHC:        {results_dict['CHC']:.4f}")        # 新增
    print(f"CoY:        {results_dict['CoY']:.4f}")        # 新增
    print(f"FID Score:  {results_dict['FID']}")
    print("=" * 80)


def save_results_to_csv(image_results, save_dir):
    """保存详细结果到CSV"""
    df = pd.DataFrame(image_results)

    # 按SSIM降序排序
    df_sorted = df.sort_values(by='SSIM', ascending=False)

    # 保存
    csv_path = os.path.join(save_dir, 'detailed_results.csv')
    df_sorted.to_csv(csv_path, index=False, float_format='%.6f')

    print(f"\n✓ Detailed results saved to: {csv_path}")

    return df_sorted


def plot_metrics_distribution(image_results, save_dir):
    """绘制指标分布图"""
    df = pd.DataFrame(image_results)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # PSNR分布
    axes[0, 0].hist(df['PSNR'], bins=30, color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('PSNR (dB)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title(f'PSNR Distribution (Mean: {df["PSNR"].mean():.2f})')
    axes[0, 0].grid(True, alpha=0.3)

    # SSIM分布
    axes[0, 1].hist(df['SSIM'], bins=30, color='lightcoral', edgecolor='black')
    axes[0, 1].set_xlabel('SSIM')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title(f'SSIM Distribution (Mean: {df["SSIM"].mean():.4f})')
    axes[0, 1].grid(True, alpha=0.3)

    # MAE分布
    axes[1, 0].hist(df['MAE'], bins=30, color='lightgreen', edgecolor='black')
    axes[1, 0].set_xlabel('MAE')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title(f'MAE Distribution (Mean: {df["MAE"].mean():.4f})')
    axes[1, 0].grid(True, alpha=0.3)

    # RMSE分布
    axes[1, 1].hist(df['RMSE'], bins=30, color='plum', edgecolor='black')
    axes[1, 1].set_xlabel('RMSE')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title(f'RMSE Distribution (Mean: {df["RMSE"].mean():.4f})')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'metrics_distribution.png')
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"✓ Metrics distribution plot saved to: {plot_path}")


def print_ssim_ranking(df_sorted, top_n=10):
    """打印SSIM排名"""
    print("\n" + "=" * 80)
    print(f"TOP {top_n} IMAGES BY SSIM (Highest to Lowest)")
    print("=" * 80)
    print(f"{'Rank':<6} {'Filename':<40} {'SSIM':<10} {'PSNR':<10}")
    print("-" * 80)

    for idx, row in df_sorted.head(top_n).iterrows():
        rank = df_sorted.index.get_loc(idx) + 1
        print(f"{rank:<6} {row['filename']:<40} {row['SSIM']:<10.6f} {row['PSNR']:<10.4f}")

    print("=" * 80)

    print("\n" + "=" * 80)
    print(f"BOTTOM {top_n} IMAGES BY SSIM (Lowest to Highest)")
    print("=" * 80)
    print(f"{'Rank':<6} {'Filename':<40} {'SSIM':<10} {'PSNR':<10}")
    print("-" * 80)

    total = len(df_sorted)
    for idx, row in df_sorted.tail(top_n).iterrows():
        rank = df_sorted.index.get_loc(idx) + 1
        print(f"{rank:<6} {row['filename']:<40} {row['SSIM']:<10.6f} {row['PSNR']:<10.4f}")

    print("=" * 80)

# ===================== 数据集 =====================

class TestDataset(Dataset):
    """测试数据集"""

    def __init__(self, data_dir, img_size=128):
        self.source_dir = os.path.join(data_dir, 'CEUS')
        self.target_dir = os.path.join(data_dir, 'DWI')

        self.image_files = sorted([f for f in os.listdir(self.source_dir)
                                   if f.endswith(('.jpg', '.png', '.jpeg'))])

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

        print(f"Loaded test dataset: {len(self.image_files)} pairs")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        filename = self.image_files[idx]

        source_path = os.path.join(self.source_dir, filename)
        target_path = os.path.join(self.target_dir, filename)

        source_img = Image.open(source_path).convert('RGB')
        target_img = Image.open(target_path).convert('RGB')

        source_tensor = self.transform(source_img)
        target_tensor = self.transform(target_img)

        return source_tensor, target_tensor, filename

# ===================== 主函数 =====================

def main():
    # ==================== 配置参数 ====================
    # 数据集路径（修改这里）
    TEST_DATA_DIR = 'dataset_split/test'

    # 模型路径
    MODEL_PATH = '3T2FS/model_epoch_100.pth'

    # 输出目录
    OUTPUT_DIR = '3test_results_T2FS'

    # 模型参数
    MODEL_NAME = 'b16'  # 'b16' or 'l16'
    IMG_SIZE = 128
    BATCH_SIZE = 8

    # ==================== 检查路径 ====================
    if not os.path.exists(TEST_DATA_DIR):
        print(f"Error: Test data directory not found: {TEST_DATA_DIR}")
        print("Please set TEST_DATA_DIR to your test dataset path.")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model checkpoint not found: {MODEL_PATH}")
        print("Please train the model first or set MODEL_PATH to your checkpoint.")
        return

    # ==================== 设备配置 ====================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ==================== 创建输出目录 ====================
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ==================== 加载数据 ====================
    print("\n" + "=" * 80)
    print("Loading test dataset...")
    print("=" * 80)

    test_dataset = TestDataset(TEST_DATA_DIR, img_size=IMG_SIZE)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # ==================== 加载模型 ====================
    print("\n" + "=" * 80)
    print("Loading model...")
    print("=" * 80)

    # 创建模型
    model = create_resvit_model(
        model_name=MODEL_NAME,
        input_dim=3,
        img_size=IMG_SIZE,
        output_dim=3,
        pretrained_path=None
    )

    # 加载权重
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Model loaded from: {MODEL_PATH}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Loss: {checkpoint.get('loss', 'N/A')}")
    else:
        model.load_state_dict(checkpoint)
        print(f"✓ Model loaded from: {MODEL_PATH}")

    model = model.to(device)
    model.eval()

    # ==================== 初始化FID提取器 ====================
    print("\nInitializing FID feature extractor...")
    fid_extractor = InceptionV3FeatureExtractor()
    if fid_extractor.available:
        fid_extractor = fid_extractor.to(device)
        fid_extractor.eval()
        print("✓ FID feature extractor ready")
    else:
        print("✗ FID calculation will be skipped")
        fid_extractor = None

    # ==================== 测试模型 ====================
    results_dict, image_results = test_model(
        model, test_loader, device, OUTPUT_DIR, fid_extractor
    )

    # ==================== 打印结果 ====================
    print_results(results_dict)

    # ==================== 保存CSV ====================
    df_sorted = save_results_to_csv(image_results, OUTPUT_DIR)

    # ==================== 绘制分布图 ====================
    plot_metrics_distribution(image_results, OUTPUT_DIR)

    # ==================== 打印SSIM排名 ====================
    print_ssim_ranking(df_sorted, top_n=10)

    # ==================== 保存总结 ====================
    summary_path = os.path.join(OUTPUT_DIR, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ResViT Medical Image Translation - Test Results\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model: {MODEL_PATH}\n")
        f.write(f"Model Type: {MODEL_NAME}\n")
        f.write(f"Test Data: {TEST_DATA_DIR}\n")
        f.write(f"Number of Images: {len(image_results)}\n\n")
        f.write("AVERAGE METRICS:\n")
        f.write("-" * 80 + "\n")
        f.write(f"PSNR:       {results_dict['PSNR']:.4f} dB\n")
        f.write(f"SSIM:       {results_dict['SSIM']:.4f}\n")
        f.write(f"MAE:        {results_dict['MAE']:.4f}\n")
        f.write(f"RMSE:       {results_dict['RMSE']:.4f}\n")
        f.write(f"CHC:        {results_dict['CHC']:.4f}\n")  # 新增
        f.write(f"CoY:        {results_dict['CoY']:.4f}\n")  # 新增
        f.write(f"FID Score:  {results_dict['FID']}\n")
        f.write("=" * 80 + "\n")

    print(f"\n✓ Summary saved to: {summary_path}")

    # ==================== 完成 ====================
    print("\n" + "=" * 80)
    print("Testing completed successfully!")
    print("=" * 80)
    print(f"\nAll results saved to: {OUTPUT_DIR}/")
    print(f"  - Translated images: {OUTPUT_DIR}/results/")
    print(f"  - Detailed metrics:  {OUTPUT_DIR}/detailed_results.csv")
    print(f"  - Distribution plot: {OUTPUT_DIR}/metrics_distribution.png")
    print(f"  - Summary:           {OUTPUT_DIR}/summary.txt")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()