import sys
sys.path.append('..')
import os
import torch
import cv2
import numpy as np
import argparse
from tqdm import tqdm
from src.ccmnet.ccmnet import network
from src import dataset
import math

def compute_angular_error(pred, gt):
    """
    计算两张图像/向量图之间的像素级角误差
    Args:
        pred: [3, H, W] 或 [B, 3, H, W]
        gt:   [3, H, W] 或 [B, 3, H, W]
    Returns:
        error_map: [H, W] 或 [B, H, W] (Degree)
    """
    # 归一化
    pred = torch.nn.functional.normalize(pred, dim=-3) # 在 Channel 维度归一化
    gt = torch.nn.functional.normalize(gt, dim=-3)
    
    # 点积
    dot = torch.sum(pred * gt, dim=-3)
    dot = torch.clamp(dot, -1.0, 1.0)
    
    #反余弦 -> 角度
    angle = torch.acos(dot) * (180.0 / math.pi)
    return angle

def test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 加载模型
    print(f"Loading model from {args.model_path}...")
    net = network(input_size=64, cfe_feature_num=8, 
                  net_depth=args.net_depth, 
                  max_conv_depth=args.max_conv_depth,
                  device=device).to(device)
    
    checkpoint = torch.load(args.model_path, map_location=device)
    # 处理 DataParallel 的 state_dict (如果训练时用了多卡)
    state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
    net.load_state_dict(state_dict, strict=False) # strict=False 以防有一些未使用的旧参数
    net.eval()
    
    # 2. 数据加载
    test_files = dataset.Data.load_files(args.test_dir)
    # 测试时 load_hist=False, input_size 设为测试分辨率 (或者保持原始分辨率，batch_size=1)
    test_ds = dataset.Data(test_files, mode='testing', input_size=args.image_size) 
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1, shuffle=False)
    
    # 3. 评估循环
    errors = []
    save_dir = os.path.join('../results', args.model_name)
    os.makedirs(save_dir, exist_ok=True)
    
    print("Starting inference...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            img = batch['image'].to(device)
            gt_map = batch['gt_map'].to(device)
            cm1 = batch['cm1'].to(device)
            cm2 = batch['cm2'].to(device)
            fname = batch['file_name'][0]
            
            # Forward
            pred_map = net(img, cm1, cm2) # [1, 3, H, W]
            
            # 计算误差
            err_map = compute_angular_error(pred_map, gt_map) # [1, H, W]
            mean_err = torch.mean(err_map).item()
            median_err = torch.median(err_map).item()
            
            errors.append(mean_err)
            
            # 4. 可视化保存 (可选)
            if args.save_vis:
                # 将 Tensor 转回 numpy 图片格式
                # Pred Map (Visualize as sRGB for display, roughly)
                pred_vis = pred_map[0].permute(1, 2, 0).cpu().numpy()
                pred_vis = (pred_vis * 255).astype(np.uint8)
                pred_vis = cv2.cvtColor(pred_vis, cv2.COLOR_RGB2BGR)
                
                # Error Map (Heatmap)
                err_vis = err_map[0].cpu().numpy()
                err_vis = (err_vis / 20.0 * 255).clip(0, 255).astype(np.uint8) # 0-20度映射到0-255
                err_vis = cv2.applyColorMap(err_vis, cv2.COLORMAP_JET)
                
                # 原图
                img_vis = img[0].permute(1, 2, 0).cpu().numpy()
                img_vis = (img_vis * 255).astype(np.uint8)
                img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
                
                # 拼接: 原图 | 预测光照 | 误差热力图
                concat = np.hstack((img_vis, pred_vis, err_vis))
                cv2.imwrite(os.path.join(save_dir, fname), concat)

    # 5. 打印统计指标
    errors = np.array(errors)
    print("="*40)
    print(f"Model: {args.model_name}")
    print(f"Mean Angular Error:   {np.mean(errors):.4f}")
    print(f"Median Angular Error: {np.median(errors):.4f}")
    print(f"Worst 25%:            {np.mean(np.sort(errors)[-int(len(errors)*0.25):]):.4f}")
    print("="*40)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_dir', type=str, required=True, help="Path to test images")
    parser.add_argument('--model_path', type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument('--model_name', type=str, default='dense_ccmnet')
    parser.add_argument('--image_size', type=int, default=256, help="Inference size")
    parser.add_argument('--net_depth', type=int, default=4)
    parser.add_argument('--max_conv_depth', type=int, default=64)
    parser.add_argument('--save_vis', action='store_true', help="Save visualized results")
    
    args = parser.parse_args()
    test(args)