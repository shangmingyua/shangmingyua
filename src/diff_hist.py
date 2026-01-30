import torch
import torch.nn as nn
import numpy as np


class DifferentiableHistogram(nn.Module):
    def __init__(self, nbins=64, hist_boundary=(-3.0, 3.0), sigma_scale=1.5):
        """
        真正可微的软直方图层 (Soft Histogram)

        Args:
            nbins: 直方图的分辨率 (H=W=nbins)
            hist_boundary: 统计范围 (min, max)，建议覆盖 Log-UV 空间范围
            sigma_scale: 控制高斯核的平滑程度。
                         sigma = bin_width * sigma_scale
                         值越大越平滑(梯度好)，值越小越尖锐(定位准)。推荐 1.0-2.0。
        """
        super(DifferentiableHistogram, self).__init__()
        self.nbins = nbins
        self.min_val = hist_boundary[0]
        self.max_val = hist_boundary[1]

        # 计算 Bin 的宽度
        self.bin_width = (self.max_val - self.min_val) / nbins

        # 定义高斯核的 Sigma
        self.sigma = self.bin_width * sigma_scale

        # 创建 Bin 中心点 (Anchors)
        # shape: [1, 1, nbins]用于广播
        centers = torch.linspace(self.min_val + self.bin_width / 2,
                                 self.max_val - self.bin_width / 2,
                                 nbins)
        self.register_buffer('centers', centers.view(1, 1, -1))

    def rgb_to_uv(self, img):
        """
        将 RGB 图像转换为 Log-Chroma (u, v) 坐标
        Args:
            img: [B, 3, H, W]
        Returns:
            uv: [B, H*W, 2]
            intensity: [B, H*W, 1] (用于直方图加权)
        """
        B, C, H, W = img.shape
        # Flatten spatial dims: [B, C, N] -> [B, N, C]
        img_flat = img.view(B, C, -1).permute(0, 2, 1)

        # 避免 Log(0)
        eps = 1e-8
        log_rgb = torch.log(img_flat + eps)

        # u = log(G) - log(R) = log(G/R)  (或者 R/G，视定义而定，这里保持一致性)
        # v = log(G) - log(B) = log(G/B)
        # 这里的定义应该与 get_illum_hist 中的一致
        # 通常 Log-Chromaticity: u = log(R/G), v = log(B/G)
        u = log_rgb[:, :, 0] - log_rgb[:, :, 1]  # log(R) - log(G)
        v = log_rgb[:, :, 2] - log_rgb[:, :, 1]  # log(B) - log(G)

        uv = torch.stack([u, v], dim=-1)  # [B, N, 2]

        # 计算亮度强度作为权重: sqrt(R^2+G^2+B^2)
        intensity = torch.norm(img_flat, dim=2, keepdim=True)  # [B, N, 1]

        return uv, intensity

    def forward(self, x):
        """
        Args:
            x: 输入数据
               - 情况A (图像): [B, 3, H, W] -> 会自动转为 UV 并加权
               - 情况B (坐标): [B, N, 2]    -> 直接计算，权重为 1
        Returns:
            hist: [B, nbins, nbins]
        """
        # 1. 预处理输入
        if x.dim() == 4:
            # 输入是图像 [B, 3, H, W]
            uv, weights = self.rgb_to_uv(x)
        else:
            # 输入是坐标 [B, N, 2] (来自 CCMNet CFE Branch)
            uv = x
            weights = torch.ones(uv.shape[0], uv.shape[1], 1, device=uv.device)

        # uv: [B, N, 2] -> u: [B, N, 1], v: [B, N, 1]
        u = uv[:, :, 0].unsqueeze(2)
        v = uv[:, :, 1].unsqueeze(2)

        # 2. 计算软分配 (Soft Assignment with Gaussian Kernel)
        # centers: [1, 1, nbins]
        # u - centers -> [B, N, nbins]

        # 计算距离平方
        u_dist_sq = (u - self.centers) ** 2
        v_dist_sq = (v - self.centers) ** 2  # 注意：这里假设 U 和 V 轴共享相同的 range

        # 高斯激活
        # weight: [B, N, nbins]
        u_weight = torch.exp(-0.5 * u_dist_sq / (self.sigma ** 2))
        v_weight = torch.exp(-0.5 * v_dist_sq / (self.sigma ** 2))

        # 3. 聚合直方图 (Matrix Multiplication)
        # 我们需要计算每个 Bin (i, j) 的值: sum_over_N ( weight * u_response_i * v_response_j )
        # 利用矩阵乘法加速:
        # (weights * v_weight)^T @ u_weight
        # [B, nbins, N] @ [B, N, nbins] -> [B, nbins, nbins]

        # 将强度权重融合进 v 分量 (或者 u 分量，数学上等价)
        v_weight_weighted = v_weight * weights

        # matmul: [B, nbins_v, N] @ [B, N, nbins_u] -> [B, nbins_v, nbins_u]
        # 注意 transpose(1, 2) 将 N 维度放到中间用于求和
        hist = torch.matmul(v_weight_weighted.transpose(1, 2), u_weight)

        # 4. 归一化 (Normalization)
        # 加上 eps 防止除零 (特别是在训练初期输入可能全黑)
        norm_factor = hist.sum(dim=(1, 2), keepdim=True) + 1e-8
        hist = torch.sqrt(hist / norm_factor)  # 使用 sqrt 压缩动态范围，类似直方图均衡化效果

        return hist


if __name__ == "__main__":
    # 测试代码
    # 1. 测试图像输入
    print("Testing Image Input...")
    img = torch.rand((2, 3, 256, 256)).cuda()
    layer = DifferentiableHistogram().cuda()
    hist_img = layer(img)
    print(f"Image Hist Shape: {hist_img.shape}, Grad: {hist_img.requires_grad}")

    # 2. 测试坐标输入 (模拟 CFE)
    print("Testing Coordinate Input...")
    coords = torch.randn((2, 100, 2)).cuda()  # 100个采样点
    coords.requires_grad = True
    hist_coords = layer(coords)
    print(f"Coords Hist Shape: {hist_coords.shape}, Grad: {hist_coords.requires_grad}")

    # 3. 反向传播测试
    loss = hist_coords.sum()
    loss.backward()
    print("Backward pass successful!")