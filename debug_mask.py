import rawpy
import cv2
import numpy as np
import os

# 配置您的路径
raw_path = '/mnt/sda1/ZCB/dataset/NUS/Canon EOS 600D/RAW/Canon600D_0001.CR2'
txt_path = '/mnt/sda1/ZCB/dataset/NUS/Canon EOS 600D/coordinates/Canon600D_0001.txt'


def test_flip(flip_val, label):
    print(f"Testing user_flip={flip_val} ({label})...")
    with rawpy.imread(raw_path) as raw:
        # 读取图片
        rgb = raw.postprocess(user_flip=flip_val, no_auto_bright=True, use_camera_wb=False)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # 读取坐标
        with open(txt_path, 'r') as f:
            content = f.read().strip().replace(',', ' ')
            coords = list(map(float, content.split()))
            c1, c2, c3, c4 = map(int, coords)

        # 方案 A: 假设是 Y1, Y2, X1, X2 (参考代码逻辑)
        # 绿色框
        y_min_A, y_max_A = min(c1, c2), max(c1, c2)
        x_min_A, x_max_A = min(c3, c4), max(c3, c4)
        cv2.rectangle(bgr, (x_min_A, y_min_A), (x_max_A, y_max_A), (0, 255, 0), 10)

        # 方案 B: 假设是 X1, Y1, X2, Y2 (OpenCV 逻辑)
        # 蓝色框
        x_min_B, x_max_B = min(c1, c3), max(c1, c3)
        y_min_B, y_max_B = min(c2, c4), max(c2, c4)
        cv2.rectangle(bgr, (x_min_B, y_min_B), (x_max_B, y_max_B), (255, 0, 0), 10)

        # 保存调试图
        cv2.imwrite(f'debug_{label}.jpg', bgr)
        print(f"Saved debug_{label}.jpg")


# 测试两种旋转状态
test_flip(0, "flip0_Unrotated")  # 禁止旋转
test_flip(None, "flipNone_Auto")  # 自动旋转