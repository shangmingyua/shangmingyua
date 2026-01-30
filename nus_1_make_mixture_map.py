
import os
import cv2
import numpy as np
import argparse
from tqdm import tqdm
from glob import glob

CAMERAS = [
    'Canon EOS-1Ds Mark III',
    'Canon EOS 600D',
    'Fujifilm X-M1',
    'Nikon D5200',
    'Olympus E-PL6',
    'Panasonic Lumix DMC-GX1',
    'Samsung NX2000',
    'Sony SLT-A57'
]


def load_nus_gt(cam_raw_root, cam_name):
    """
    [Fixed] 读取 metadata.txt，自动适配 'color_checker' 前缀格式
    """
    gt_dict = {}
    txt_path = os.path.join(cam_raw_root, cam_name, 'metadata.txt')

    # 如果标准路径不存在，尝试搜索
    if not os.path.exists(txt_path):
        candidates = glob(os.path.join(cam_raw_root, cam_name, '*metadata*.txt'))
        if candidates:
            txt_path = candidates[0]
        else:
            print(f"[Warning] No metadata file found in {os.path.join(cam_raw_root, cam_name)}")
            return gt_dict

    print(f"Loading GT from: {txt_path}")

    success_count = 0
    with open(txt_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 4:
                continue

            # ================= [核心修复逻辑] =================
            # 判断是否包含 'color_checker' 前缀
            # 您的数据格式: color_checker NikonD40_0001.PNG R G B
            if parts[0] == 'color_checker':
                filename_str = parts[1]
                # RGB 通常在最后三列
                r_idx, g_idx, b_idx = -3, -2, -1
            else:
                # 标准格式: filename.png R G B
                filename_str = parts[0]
                r_idx, g_idx, b_idx = -3, -2, -1
            # =================================================

            # 获取文件名（去掉扩展名，统一用于匹配）
            filename = os.path.splitext(os.path.basename(filename_str))[0]

            try:
                r = float(parts[r_idx])
                g = float(parts[g_idx])
                b = float(parts[b_idx])

                # 归一化向量 (防止数值过大)
                illum = np.array([r, g, b], dtype=np.float32)
                illum = illum / (np.sum(illum) + 1e-8)
                gt_dict[filename] = illum
                success_count += 1
            except ValueError:
                continue

    # 打印调试信息
    if success_count > 0:
        first_key = list(gt_dict.keys())[0]
        print(f"  -> Successfully loaded {success_count} GTs. Sample Key: '{first_key}'")
    else:
        print(f"  -> [Error] GT Dict is empty! Check metadata format.")

    return gt_dict


def main(args):
    tiff_root = args.tiff_dir
    output_root = args.output_dir
    raw_dataset_root = args.raw_dir

    os.makedirs(output_root, exist_ok=True)

    for cam in CAMERAS:
        cam_tiff_dir = os.path.join(tiff_root, cam)

        if not os.path.exists(cam_tiff_dir):
            # print(f"Skipping {cam}, folder not found.")
            continue

        # 1. 加载 GT
        gt_dict = load_nus_gt(raw_dataset_root, cam)
        if not gt_dict:
            continue

        save_dir = os.path.join(output_root, cam)
        os.makedirs(save_dir, exist_ok=True)

        tiff_files = glob(os.path.join(cam_tiff_dir, '*.tiff'))
        if not tiff_files:
            print(f"No .tiff files in {cam_tiff_dir}")
            continue

        # [Debug] 打印第一个文件的匹配情况
        sample_file = os.path.basename(tiff_files[0])
        sample_name = os.path.splitext(sample_file)[0]
        first_gt_key = list(gt_dict.keys())[0] if gt_dict else "None"
        print(f"  -> Matching check: File '{sample_name}' vs GT Key '{first_gt_key}'")

        count_saved = 0
        # [Fixed] 增加 enumerate 以修复 'i' 未定义的问题
        for i, img_path in enumerate(tqdm(tiff_files, desc=f"Processing {cam}")):
            file_name = os.path.basename(img_path)
            name_no_ext = os.path.splitext(file_name)[0]

            # 2. 匹配逻辑
            gt_vec = None
            if name_no_ext in gt_dict:
                gt_vec = gt_dict[name_no_ext]
            else:
                # 模糊匹配 (应对比如大小写或轻微后缀差异)
                for k in gt_dict.keys():
                    if k in name_no_ext:  # 只要GT名字包含在文件名里
                        gt_vec = gt_dict[k]
                        break

            if gt_vec is None:
                # 如果第一张图就匹配失败，打印警告
                if count_saved == 0 and i == 0:
                    print(f"\n[Warning] Match failed for first image: {name_no_ext}")
                continue

            # 3. 创建 Map (512x512)
            H, W = 512, 512
            # OpenCV 使用 BGR，所以这里要翻转 RGB 的 GT
            bgr_vec = gt_vec[::-1]

            gt_map = np.ones((H, W, 3), dtype=np.float32)
            gt_map[:, :, 0] = bgr_vec[0]  # B
            gt_map[:, :, 1] = bgr_vec[1]  # G
            gt_map[:, :, 2] = bgr_vec[2]  # R

            # 4. 保存
            save_path = os.path.join(save_dir, name_no_ext + '_gt.tiff')
            cv2.imwrite(save_path, gt_map)
            count_saved += 1

        print(f"  -> Saved {count_saved}/{len(tiff_files)} GT maps for {cam}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tiff_dir', type=str, default='/mnt/sda2/SMY/nus/tiff')
    parser.add_argument('--raw_dir', type=str, default='/mnt/sda1/ZCB/dataset/NUS')
    parser.add_argument('--output_dir', type=str, default='/mnt/sda2/SMY/nus/gt_maps')
    args = parser.parse_args()
    main(args)

