import torch  # PyTorch 核心库
import torch.nn as nn  # 神经网络积木库


class DualPoolCoordAtt(nn.Module):
    """
    V2 纯净版双池化坐标注意力模块（DualPool-CoordAtt）
    基于 v2_exp1 负结果排错后的精准定型：
    1. 保留 mean + amax 双路池化：既保留全局平均，又把占图高 2.4% 的极细横裂峰值揪出来，且部署兼容性极佳；
    2. 保留中间压缩通道下限 16（比 V1 的 8 通道保留更多细裂缝纹理）；
    3. 移除导致“100 轮锁死在 0.12”的 alpha_logit 枷锁，恢复 0~1 全量程乘法门控，
       让注意力彻底醒过来，能像 V1 一样把背景树影与杂纹压到接近 0，守住精准率 P。
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        # 1. 中间压缩通道数（下限 16 通道，保留更多细小裂缝特征）
        mip = max(16, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0)  # 压缩融合纵横特征
        self.bn1 = nn.BatchNorm2d(mip)  # 批量归一化，让训练更稳
        self.act = nn.SiLU(inplace=True)  # YOLOv8 原生激活函数，导出 ONNX 完全兼容

        # 2. 分别生成纵向权重 a_h 和横向权重 a_w 的 1x1 卷积层
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x  # 保留原始特征图
        _, _, h, w = x.size()  # 取出特征图的高 h 和宽 w

        # 用 mean + amax 双路池化：既看整体背景，又把极细横向裂缝的最尖锐峰值一把揪出来
        x_h = x.mean(dim=3, keepdim=True) + x.amax(dim=3, keepdim=True)  # 沿宽度压扁 -> [B, C, H, 1]
        x_w = (x.mean(dim=2, keepdim=True) + x.amax(dim=2, keepdim=True)).permute(0, 1, 3, 2)  # 沿高度压扁 -> [B, C, W, 1]

        # 拼接后一起做特征压缩与融合，让纵横两个方向互通空间位置信息
        y = torch.cat([x_h, x_w], dim=2)  # 形状: [B, C, H+W, 1]
        y = self.act(self.bn1(self.conv1(y)))

        # 按原来的高 h 和宽 w 拆回纵向分支和横向分支
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # 转回 [B, C, 1, W]

        # 生成 0~1 全量程注意力权重直接乘回原特征，彻底释放背景抑制能力
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_h * a_w