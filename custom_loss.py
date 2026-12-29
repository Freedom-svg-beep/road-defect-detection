import torch
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.tal import bbox2dist


class WIoUBoxLoss:
    def __init__(self, alpha=1.9, delta=3.0, momentum=0.01):
        self.alpha = alpha
        self.delta = delta
        self.momentum = momentum
        self.iou_mean = 1.0

    def __call__(self, pred, target, eps=1e-7):
        x1, y1, x2, y2 = pred.unbind(-1)
        tx1, ty1, tx2, ty2 = target.unbind(-1)

        inter = (torch.min(x2, tx2) - torch.max(x1, tx1)).clamp(0) * (
            torch.min(y2, ty2) - torch.max(y1, ty1)
        ).clamp(0)
        w1, h1 = (x2 - x1).clamp(min=eps), (y2 - y1).clamp(min=eps)
        w2, h2 = (tx2 - tx1).clamp(min=eps), (ty2 - ty1).clamp(min=eps)
        union = w1 * h1 + w2 * h2 - inter + eps
        iou = (inter / union).clamp(0.0, 1.0)
        l_iou = 1.0 - iou

        dist2 = ((x1 + x2 - tx1 - tx2) ** 2 + (y1 + y2 - ty1 - ty2) ** 2) / 4.0
        cw = torch.max(x2, tx2) - torch.min(x1, tx1)
        ch = torch.max(y2, ty2) - torch.min(y1, ty1)
        c2 = (cw ** 2 + ch ** 2).detach() + eps
        r_wiou = torch.exp((dist2 / c2).clamp(max=10.0))

        if torch.is_grad_enabled() and l_iou.numel() > 0:
            self.iou_mean = (
                (1.0 - self.momentum) * self.iou_mean
                + self.momentum * l_iou.detach().mean().item()
            )

        beta = (l_iou.detach() / max(self.iou_mean, eps)).clamp(0.0, 10.0)
        r = beta / (self.delta * (self.alpha ** (beta - self.delta)))

        loss_wiou = r * r_wiou * l_iou
        return (1.0 - loss_wiou).unsqueeze(-1)


def enable_wiou():
    wiou_fn = WIoUBoxLoss()

    def _wiou_and_dist(self, pred, target, anchors):
        return wiou_fn(pred, target), bbox2dist(anchors, target)

    BboxLoss._iou_and_dist = _wiou_and_dist
