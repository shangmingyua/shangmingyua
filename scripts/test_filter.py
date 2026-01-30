import sys
import os
import re

# ==========================================
# 1. 路径修复 (必须在最前面)
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)
# ==========================================

import argparse
import json
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.ccmnet.ccmnet import network
from src import dataset


# -------------------------------------------------------------------------
# 辅助函数：黑名单加载
# -------------------------------------------------------------------------
def load_blacklist(root_dir):
    blacklist_configs = {
        'galaxy': os.path.join(root_dir, 'galaxy_blacklist.json'),
        'nikon': os.path.join(root_dir, 'nikon_blacklist.json')
    }
    bad_sources = {'galaxy': {}, 'nikon': {}}
    has_blacklist = False

    for cam_key, json_path in blacklist_configs.items():
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r') as f:
                    raw_list = json.load(f)
                for item in raw_list:
                    if '_' in item:
                        parts = item.split('_')
                        if len(parts) >= 2:
                            place_name = parts[0]
                            light_id = parts[1]
                            if place_name not in bad_sources[cam_key]:
                                bad_sources[cam_key][place_name] = set()
                            bad_sources[cam_key][place_name].add(light_id)
                has_blacklist = True
            except Exception as e:
                print(f"[Warning] Error loading blacklist {json_path}: {e}")
    return bad_sources if has_blacklist else None


# -------------------------------------------------------------------------
# 辅助函数：误差计算
# -------------------------------------------------------------------------
def angular_error_map(pred, gt):
    pred = nn.functional.normalize(pred, p=2, dim=1, eps=1e-8)
    gt = nn.functional.normalize(gt, p=2, dim=1, eps=1e-8)
    dot = torch.sum(pred * gt, dim=1)
    dot = torch.clamp(dot, -0.999999, 0.999999)
    angle = torch.acos(dot) * (180.0 / math.pi)
    return torch.clamp(angle, 0.0, 180.0)


# -------------------------------------------------------------------------
# 主测试函数
# -------------------------------------------------------------------------
def test_with_filter(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 加载模型
    print(f"Loading model from {args.checkpoint}...")
    net = network(input_size=64, cfe_feature_num=8, device=device).to(device)
    if args.use_multi_gpu:
        net = nn.DataParallel(net)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    if args.use_multi_gpu:
        net.module.load_state_dict(state_dict, strict=False)
    else:
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "") if k.startswith("module.") else k
            new_state_dict[name] = v
        net.load_state_dict(new_state_dict, strict=False)
    net.eval()

    # 2. 扫描文件 (修复：排除 gt_map 和 json)
    print(f"Scanning directory: {args.test_dir}")
    raw_files = [f for f in os.listdir(args.test_dir)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))
                 and not f.lower().endswith('_gt_map.png')]  # <--- 关键修复

    print(f"Found {len(raw_files)} raw images (GT maps excluded).")

    # 3. 关键词过滤 (e.g., 'galaxy')
    target_files = []
    if args.filter_keyword:
        print(f"Applying keyword filter: '{args.filter_keyword}'")
        for f in raw_files:
            if args.filter_keyword.lower() in f.lower():
                target_files.append(os.path.join(args.test_dir, f))
    else:
        target_files = [os.path.join(args.test_dir, f) for f in raw_files]

    # 4. 黑名单过滤 (修复：与训练保持一致)
    bad_sources = load_blacklist(project_root)
    final_files = []
    skipped_count = 0

    if bad_sources:
        print("Applying blacklist filter (Physical Bad Samples)...")
        pattern = re.compile(r'(Place\d+)_([123]+)')

        for fpath in target_files:
            fname = os.path.basename(fpath)
            should_drop = False

            # 判断相机类型
            cam_type = 'galaxy' if 'galaxy' in fname.lower() else ('nikon' if 'nikon' in fname.lower() else None)

            if cam_type and cam_type in bad_sources:
                clean_fname = fname.split('_sensorname_')[0] if '_sensorname_' in fname else fname
                match = pattern.search(clean_fname)
                if match:
                    place, lights = match.group(1), match.group(2)
                    if place in bad_sources[cam_type]:
                        for bad_light in bad_sources[cam_type][place]:
                            if bad_light in lights:
                                should_drop = True
                                break

            if should_drop:
                skipped_count += 1
            else:
                final_files.append(fpath)
    else:
        final_files = target_files

    print(f"Blacklist Skipped: {skipped_count}")
    print(f"Final Test Count:  {len(final_files)}")

    if len(final_files) == 0:
        print("No images left to test!")
        return

    # 5. 开始推理
    test_ds = dataset.Data(final_files, mode='testing', input_size=256)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    errors = []
    print("Starting inference...")

    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            img = batch['image'].to(device)
            gt_map = batch['gt_map'].to(device)
            cm1 = batch['cm1'].to(device)
            cm2 = batch['cm2'].to(device)

            img_input = torch.clamp(img, 1e-8, 1.0)
            img_input = torch.pow(img_input, 1.0 / 2.2)

            out = net(img_input, cm1, cm2)
            pred_map = out['final'] if isinstance(out, dict) else out

            err_map = angular_error_map(pred_map, gt_map)
            gt_norm = torch.norm(gt_map, dim=1)
            zero_mask = torch.isclose(gt_norm, torch.ones_like(gt_norm) * 1.732, atol=1e-3)

            valid_pixels = torch.sum((~zero_mask).float()) + 1e-8
            sum_error = torch.sum(err_map * (~zero_mask).float())
            avg_error = sum_error / valid_pixels

            errors.append(avg_error.item())

            if i % 100 == 0:
                print(f"Processed {i + 1}/{len(final_files)}", end='\r')

    # 6. 统计结果 (包含 Clean Mean)
    errors = np.array(errors)
    errors_sorted = np.sort(errors)
    n = len(errors)

    mean_err = np.mean(errors)
    median_err = np.median(errors)

    # 计算 Clean Mean (Top 80%) - 模拟训练时的剔除逻辑
    num_keep_80 = int(n * 0.8)
    clean_mean = np.mean(errors_sorted[:num_keep_80]) if num_keep_80 > 0 else mean_err
    clean_median = np.median(errors_sorted[:num_keep_80]) if num_keep_80 > 0 else median_err

    best_25 = np.mean(errors_sorted[:int(n * 0.25)])
    worst_25 = np.mean(errors_sorted[-int(n * 0.25):])

    print("\n" + "=" * 60)
    print(f"Test Summary (Filter: '{args.filter_keyword}')")
    print(f"Total Images Evaluated: {n}")
    print("-" * 30)
    print(f"Original Mean:   {mean_err:.4f}°  (All samples)")
    print(f"Original Median: {median_err:.4f}°  (All samples)")
    print("-" * 30)
    print(f"Clean Mean (80%):   {clean_mean:.4f}°  <-- Training Loss Metric")
    print(f"Clean Median (80%): {clean_median:.4f}°")
    print("-" * 30)
    print(f"Best 25% Mean:   {best_25:.4f}°")
    print(f"Worst 25% Mean:  {worst_25:.4f}°")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_dir', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--filter_keyword', type=str, default=None)
    parser.add_argument('--use_multi_gpu', action='store_true')
    args = parser.parse_args()

    test_with_filter(args)