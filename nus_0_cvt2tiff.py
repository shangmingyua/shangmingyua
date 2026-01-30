import rawpy
import cv2
import os
import numpy as np
from glob import glob
from tqdm import tqdm
import argparse

# NUS-8 数据集标准相机文件夹名称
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


def convert_one_image(raw_path, save_path):
    # 如果文件已存在，跳过
    # 【严重警告】修改代码后，必须手动删除旧的输出文件夹，否则这里会直接跳过！
    if os.path.exists(save_path):
        return

    try:
        with rawpy.imread(raw_path) as raw:
            # 线性处理：无白平衡、无自动亮度、线性Gamma、16位输出
            # [Final Fix 1] user_flip=None: 恢复自动旋转 (适配 NUS 坐标系)
            # [Final Fix 2] user_wb=[1,1,1,1]: 强制单位白平衡 (修复粉红色偏色问题)
            rgb = raw.postprocess(
                gamma=(1, 1),
                no_auto_bright=True,
                use_camera_wb=False,
                use_auto_wb=False,
                user_wb=[1.0, 1.0, 1.0, 1.0],  # <--- 关键修改：强制使用单位增益，保留原始绿色调
                user_sat=None,
                output_bps=16,
                user_flip=None  # 保持 None，利用 EXIF 自动旋转
            )
            # RGB -> BGR for OpenCV
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, bgr)
    except Exception as e:
        print(f"Error converting {raw_path}: {e}")


def main(args):
    input_root = args.input_dir
    output_root = args.output_dir

    # 打印提示，防止忘记删除旧文件
    if os.path.exists(output_root) and len(os.listdir(output_root)) > 0:
        print(f"!!! 警告: 输出目录 {output_root} 已存在且不为空。")
        print("!!! 您已修改了白平衡逻辑，请务必先执行 'rm -rf' 删除旧目录，否则代码不会生效！")
        # import time
        # time.sleep(5) # 给用户一点反应时间

    os.makedirs(output_root, exist_ok=True)

    for cam in CAMERAS:
        # 构建源目录：Input_Root / Camera Name / RAW
        cam_raw_dir = os.path.join(input_root, cam, 'RAW')

        if not os.path.exists(cam_raw_dir):
            print(f"Warning: RAW folder not found: {cam_raw_dir}")
            continue

        # 搜索常见的RAW格式
        extensions = ['*.CR2', '*.NEF', '*.RAF', '*.ORF', '*.RW2', '*.SRW', '*.ARW', '*.dng', '*.DNG']
        raw_files = []
        for ext in extensions:
            # 递归搜索
            raw_files.extend(glob(os.path.join(cam_raw_dir, '**', ext), recursive=True))

        # 输出目录: Output / Camera Name
        save_dir = os.path.join(output_root, cam)
        os.makedirs(save_dir, exist_ok=True)

        print(f"Processing {cam}: Found {len(raw_files)} images in {cam_raw_dir}")
        for raw_path in tqdm(raw_files):
            file_name = os.path.basename(raw_path)
            name_no_ext = os.path.splitext(file_name)[0]
            save_path = os.path.join(save_dir, name_no_ext + '.tiff')

            convert_one_image(raw_path, save_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 默认路径修改为您的指定路径
    parser.add_argument('--input_dir', type=str, default='/mnt/sda1/ZCB/dataset/NUS', help='NUS dataset root')
    parser.add_argument('--output_dir', type=str, default='/mnt/sda2/SMY/nus/tiff', help='Intermediate TIFF output')
    args = parser.parse_args()
    main(args)