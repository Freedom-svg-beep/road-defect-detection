import torch  # PyTorch 张量计算库
from ultralytics.utils.loss import BboxLoss  # Ultralytics 负责计算检测框位置损失的核心类

# 先备份 Ultralytics 原版的 _iou_and_dist 方法，方便复用它的第二返回值 target_dist
_ORIG_IOU_AND_DIST = BboxLoss._iou_and_dist


def compute_eiou(pred_boxes, target_boxes, eps=1e-7):
    """
    计算解耦宽高的 EIoU（Efficient IoU）
    输入 pred_boxes 和 target_boxes 均为 [N, 4] 的 [x1, y1, x2, y2] 坐标
    返回形状为 [N] 的 eiou 数值（越接近 1 表示框贴得越紧，对应损失为 1 - eiou）
    """
    # 1. 拆出预测框和真实框的左上角 (x1, y1) 与右下角 (x2, y2)
    px1, py1, px2, py2 = pred_boxes.unbind(-1)
    tx1, ty1, tx2, ty2 = target_boxes.unbind(-1)

    # 2. 计算交集面积 inter 与并集面积 union，算出基础重叠度 IoU
    inter_w = (torch.minimum(px2, tx2) - torch.maximum(px1, tx1)).clamp(min=0.0)
    inter_h = (torch.minimum(py2, ty2) - torch.maximum(py1, ty1)).clamp(min=0.0)
    inter = inter_w * inter_h

    pw = (px2 - px1).clamp(min=eps)  # 预测框宽度
    ph = (py2 - py1).clamp(min=eps)  # 预测框高度
    tw = (tx2 - tx1).clamp(min=eps)  # 真实框宽度
    th = (ty2 - ty1).clamp(min=eps)  # 真实框高度
    union = pw * ph + tw * th - inter + eps
    iou = inter / union

    # 3. 算出同时包住两个框的“最小外接大框”的宽 cw 和高 ch
    cw = (torch.maximum(px2, tx2) - torch.minimum(px1, tx1)).clamp(min=eps)
    ch = (torch.maximum(py2, ty2) - torch.minimum(py1, ty1)).clamp(min=eps)

    # 4. 第一把尺子：中心点距离惩罚（中心离得越远，扣分越多）
    pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
    tcx, tcy = (tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5
    center_pen = ((pcx - tcx).pow(2) + (pcy - tcy).pow(2)) / (cw.pow(2) + ch.pow(2) + eps)

    # 5. 第二、三把独立尺子：宽误差单独除以宽的平方，高误差单独除以高的平方
    # 关键：横向裂缝宽 122px、高仅 15px，拆开后纵向画胖/画偏再也不会被大宽度淹没！
    w_pen = (pw - tw).pow(2) / (cw.pow(2) + eps)
    h_pen = (ph - th).pow(2) / (ch.pow(2) + eps)

    # 6. 合成最终 EIoU（不做全班共享均值降权，避免把细薄横向裂缝误当离群样本放弃）
    return iou - center_pen - w_pen - h_pen


def enable_eiou_loss():
    """
    把 Ultralytics 的 BboxLoss._iou_and_dist 临时替换成 EIoU 版本（只影响本次运行，绝不改源码）
    """
    if getattr(BboxLoss, "_v2_eiou_patched", False):
        return  # 防止重复挂载

    def _eiou_and_dist(self, pred, target, anchors):
        # 复用原版算出第二个返回值 target_dist，保证与 Ultralytics 8.4.254 完全兼容
        _, target_dist = _ORIG_IOU_AND_DIST(self, pred, target, anchors)
        # 计算 EIoU 并用 unsqueeze(-1) 变成 [N_fg, 1]，与框架 weight 形状严格对齐
        eiou = compute_eiou(pred, target).unsqueeze(-1)
        return eiou, target_dist

    BboxLoss._iou_and_dist = _eiou_and_dist
    BboxLoss._v2_eiou_patched = True