import os
import shutil
import argparse
from tqdm import tqdm
from glob import glob


def main(args):
    tiff_source = args.tiff_dir
    gt_source = args.gt_dir
    output_root = args.output_dir

    img_dest = os.path.join(output_root, 'images')
    gt_dest = os.path.join(output_root, 'gt_maps')

    os.makedirs(img_dest, exist_ok=True)
    os.makedirs(gt_dest, exist_ok=True)

    cameras = [d for d in os.listdir(tiff_source) if os.path.isdir(os.path.join(tiff_source, d))]

    print("Organizing files...")
    for cam in cameras:
        cam_img_dir = os.path.join(tiff_source, cam)
        cam_gt_dir = os.path.join(gt_source, cam)

        gt_files = glob(os.path.join(cam_gt_dir, '*.tiff'))

        if not gt_files:
            continue

        for gt_path in tqdm(gt_files, desc=cam):
            gt_filename = os.path.basename(gt_path)
            name_no_ext = gt_filename.replace('_gt.tiff', '')

            img_filename = name_no_ext + '.tiff'
            img_path = os.path.join(cam_img_dir, img_filename)

            if not os.path.exists(img_path):
                continue

            # 构造新的文件名: Camera Name_Original Name
            new_name = f"{cam}_{name_no_ext}"

            # 复制/移动 Image
            shutil.copy(img_path, os.path.join(img_dest, new_name + '.tiff'))

            # 复制/移动 GT Map
            shutil.copy(gt_path, os.path.join(gt_dest, new_name + '_gt.tiff'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 更新默认路径
    parser.add_argument('--tiff_dir', type=str, default='/mnt/sda2/SMY/nus/tiff')
    parser.add_argument('--gt_dir', type=str, default='/mnt/sda2/SMY/nus/gt_maps')
    parser.add_argument('--output_dir', type=str, default='/mnt/sda2/SMY/nus/organized')
    args = parser.parse_args()
    main(args)