import os
import cv2
import json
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

# [注意] 如果您发现预处理后的图片泛灰，请尝试将此值改为 2048 或 128
# 对于 NUS 数据集的 TIFF (通常是 Linear Raw)，通常黑电平已经被处理过或者是0
# 但如果 Nikon 图片异常，可以尝试调整这里
DEFAULT_BLACK_LEVEL = 0


def mask_mcc(img, coord_path):
    """
    [Final Fixed]
    1. 坐标顺序: Y, Y, X, X
    2. 坐标缩放: 乘以 2 (适配 Full-Size Raw)
    """
    if not os.path.exists(coord_path):
        return img

    H, W = img.shape[:2]

    # --- 情况 A: 处理 .txt 坐标文件 ---
    if coord_path.endswith('.txt'):
        try:
            with open(coord_path, 'r') as f:
                content = f.read().strip().replace(',', ' ')
                coords = list(map(float, content.split()))

            if len(coords) == 4:
                # [核心修正] 坐标乘以 2
                # NUS 坐标基于半尺寸图，而我们使用的是全尺寸图
                scale_ratio = 2.0
                coords = [c * scale_ratio for c in coords]

                # 解析顺序: y1, y2, x1, x2 (参考 Mat 代码逻辑)
                c1, c2, c3, c4 = map(int, coords)

                # 排序 min/max
                y_min = min(c1, c2)
                y_max = max(c1, c2)
                x_min = min(c3, c4)
                x_max = max(c3, c4)

                # 边界保护
                y_min = max(0, y_min)
                x_min = max(0, x_min)
                y_max = min(H, y_max)
                x_max = min(W, x_max)

                # 为了保险，适当扩大一点遮挡范围 (+10 像素)
                # 防止边缘溢出
                pad = 10
                y_min = max(0, y_min - pad)
                x_min = max(0, x_min - pad)
                y_max = min(H, y_max + pad)
                x_max = min(W, x_max + pad)

                # 执行遮挡
                img[y_min:y_max, x_min:x_max] = 0

            elif len(coords) >= 6:
                # 多边形也需要乘以 2
                coords = [c * 2.0 for c in coords]
                pts = np.array(coords).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(img, [pts], (0, 0, 0))

        except Exception as e:
            print(f"[Warn] Mask error: {coord_path} - {e}")

    # --- 情况 B: 处理图片掩码 ---
    elif coord_path.lower().endswith(('.png', '.jpg')):
        mask = cv2.imread(coord_path, 0)
        if mask is not None:
            # Mask 图片通常也是半尺寸的，需要放大 2 倍
            if mask.shape[0] < H // 1.5:  # 简单判断：如果 mask 高度远小于图片高度
                mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

            # 如果尺寸还是对不上(比如旋转问题)，尝试旋转
            if mask.shape != (H, W):
                # 尝试旋转
                if mask.shape == (W, H):
                    mask = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)
                # 再次检查并强行 resize
                if mask.shape != (H, W):
                    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

            img[mask > 10] = 0

    return img
def parse_filename(full_name):
    """
    从 "Camera Name_OriginalName" 格式中分离 Camera 和 OriginalName
    """
    for cam in CAMERAS:
        if full_name.startswith(cam):
            # 找到匹配的相机名后，剩下的部分去掉开头的下划线即为原文件名
            original_name = full_name[len(cam):].lstrip('_')
            return cam, original_name
    return "Unknown", full_name


def main(args):
    input_root = args.input_dir
    output_root = args.output_dir
    nus_raw_root = args.nus_root
    img_size = args.img_size

    os.makedirs(output_root, exist_ok=True)

    img_dir = os.path.join(input_root, 'images')
    gt_dir = os.path.join(input_root, 'gt_maps')

    # 支持 .tiff 读取，若上一步转为了 .png 也兼容
    img_files = glob(os.path.join(img_dir, '*.tiff'))
    if not img_files:
        img_files = glob(os.path.join(img_dir, '*.png'))

    print(f"Preprocessing {len(img_files)} images...")

    for img_path in tqdm(img_files):
        try:
            file_name = os.path.basename(img_path)
            name_no_ext = os.path.splitext(file_name)[0]

            # 1. 解析文件名
            cam_name, orig_name = parse_filename(name_no_ext)

            # 2. 读取 GT Map
            # 优先找 _gt.tiff (Float32)
            gt_path = os.path.join(gt_dir, name_no_ext + '_gt.tiff')
            if not os.path.exists(gt_path):
                # 兼容 _gt_map.png (UInt16)
                gt_path = os.path.join(gt_dir, name_no_ext + '_gt_map.png')
                if not os.path.exists(gt_path):
                    continue

            # 读取图像 (保留原始位深)
            img = cv2.imread(img_path, -1)
            gt_map = cv2.imread(gt_path, -1)

            if img is None or gt_map is None:
                continue

            # [黑电平处理]
            # 如果是 Nikon 等 Linear Raw，可能需要减去黑电平
            if DEFAULT_BLACK_LEVEL > 0:
                img = np.maximum(img.astype(np.float32) - DEFAULT_BLACK_LEVEL, 0)

            # 3. 定位 Coordinates 文件并屏蔽色卡
            if nus_raw_root:
                coord_dir = os.path.join(nus_raw_root, cam_name, 'coordinates')
                coord_path = None

                # [Fixed] 优先查找 _mask.png，因为 mask_mcc 对图片掩码的处理更鲁棒
                # 注意顺序：先找 png，后找 txt
                possible_exts = ['_mask.png', '.png', '.jpg', '_macbeth.txt', '.txt']
                for ext in possible_exts:
                    # 尝试多种命名组合 (NUS 数据集命名有时不统一)
                    candidates = [
                        os.path.join(coord_dir, orig_name + ext),
                        os.path.join(coord_dir, f"{cam_name}_{orig_name}{ext}")  # 有些数据集 mask 带相机名前缀
                    ]
                    for cand in candidates:
                        if os.path.exists(cand):
                            coord_path = cand
                            break
                    if coord_path:
                        break

                # 模糊匹配作为最后备选
                if coord_path is None and os.path.exists(coord_dir):
                    candidates = glob(os.path.join(coord_dir, f"*{orig_name}*"))
                    # 过滤掉文件夹，只保留文件
                    candidates = [c for c in candidates if os.path.isfile(c)]

                    # [Fixed] 排序：优先选 png (endswith 返回 True(1) 排后面? Sort key lambda x: 0 if png else 1)
                    candidates.sort(key=lambda x: 0 if x.lower().endswith('.png') else 1)

                    if candidates:
                        coord_path = candidates[0]

                if coord_path:
                    img = mask_mcc(img, coord_path)

            # 4. Resize
            img_resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            gt_resized = cv2.resize(gt_map, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

            # 5. 提取全局光照向量 (GT Vector)
            gt_vec = np.mean(gt_resized, axis=(0, 1))  # BGR mean
            gt_vec = gt_vec[::-1]  # 转为 RGB
            gt_vec = gt_vec / (np.sum(gt_vec) + 1e-8)  # 归一化

            # 构造 Metadata
            identity_cm = np.eye(3).flatten().tolist()
            metadata = {
                'file_name': file_name.replace('.tiff', '.png'),
                'cam_name': cam_name,
                'gt_ill': gt_vec.tolist(),
                'gt_map_path': file_name.replace('.tiff', '_gt.tiff'),
                'cm1': identity_cm,
                'cm2': identity_cm,
                'Light1': gt_vec.tolist(),
                'Light2': [0, 0, 0]
            }

            # 6. 保存
            # 图像统一保存为 PNG (如果是 float 数据需先转 uint16)
            if img_resized.dtype != np.uint16:
                img_resized = np.clip(img_resized, 0, 65535).astype(np.uint16)

            save_img_path = os.path.join(output_root, file_name.replace('.tiff', '.png'))
            save_gt_path = os.path.join(output_root, file_name.replace('.tiff', '_gt.tiff'))
            json_path = os.path.join(output_root, file_name.replace('.tiff', '_metadata.json'))

            cv2.imwrite(save_img_path, img_resized)
            cv2.imwrite(save_gt_path, gt_resized)

            with open(json_path, 'w') as f:
                json.dump(metadata, f, indent=4)

        except Exception as e:
            print(f"[Error] Processing {img_path}: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 请根据您的实际环境修改路径
    parser.add_argument('--input_dir', type=str, default='/mnt/sda2/SMY/nus/organized')
    parser.add_argument('--nus_root', type=str, default='/mnt/sda1/ZCB/dataset/NUS')
    parser.add_argument('--output_dir', type=str, default='/mnt/sda2/SMY/nus/final')
    parser.add_argument('--img_size', type=int, default=256)
    args = parser.parse_args()
    main(args)