import sys  # 把项目根目录加入 Python 查找路径
from pathlib import Path  # 拼接文件路径
import cv2  # 用来做 Letterbox 缩放、叠加热力图、画框并拼 2x2 对比大图
import numpy as np  # 用来做数组运算和归一化
import torch  # 用来做反向梯度回传（Grad-CAM 的核心）
import ultralytics.nn.tasks as tasks  # 登记 V1 的 CoordAtt 和 V2 的 DualPoolCoordAtt
from ultralytics import YOLO  # 加载三个待对比的模型

# 1. 定位项目根目录，同时登记 V1 和 V2 两个自定义注意力模块（只读加载，绝不碰 V1 原文件）
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from custom_modules import CoordAtt
from v2.modules_v2 import DualPoolCoordAtt
tasks.CoordAtt = CoordAtt
tasks.DualPoolCoordAtt = DualPoolCoordAtt

# 2. 定义 3 个对比模型、原图目录和全新输出目录 v2/gradcam_heatmaps/（不覆盖旧图方便对比）
BASE_PT = ROOT_DIR / "runs" / "detect" / "baseline_v8n_fp32" / "weights" / "best.pt"
V1_PT = ROOT_DIR / "runs" / "detect" / "exp4_ca_wiou" / "weights" / "best.pt"
V2_PT = ROOT_DIR / "v2" / "runs_v2" / "v2_exp3_dualca_eiou" / "weights" / "best.pt"
IMG_DIR = ROOT_DIR / "dataset" / "valid" / "images"
LBL_DIR = ROOT_DIR / "dataset" / "valid" / "labels"
CASE_DIR = ROOT_DIR / "v2" / "lateral_cases"
OUT_DIR = ROOT_DIR / "v2" / "gradcam_heatmaps"
OUT_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
LAT_ID = 1  # 横向裂缝的类别编号是 1


# 3. 挑出和之前完全相同的 6 张横向裂缝翻车原图（方便前后对照验收）
def pick_target_images():
    imgs = []
    if CASE_DIR.exists():
        for p in sorted(CASE_DIR.glob("case_*.jpg")):
            parts = p.name.split("_", 2)
            if len(parts) == 3 and (IMG_DIR / parts[2]).exists():
                imgs.append(IMG_DIR / parts[2])
    if not imgs:
        for lbl in sorted(LBL_DIR.glob("*.txt")):
            if any(line.startswith("1 ") for line in lbl.read_text(encoding="utf-8").splitlines()):
                img_p = IMG_DIR / f"{lbl.stem}.jpg"
                if img_p.exists():
                    imgs.append(img_p)
            if len(imgs) >= 4:
                break
    return imgs


# 4. 读取单张图片的真实横向裂缝绿框（标准答案）
def load_lateral_gt(img_path, h, w):
    lbl_path = LBL_DIR / f"{img_path.stem}.txt"
    gts = []
    if not lbl_path.exists():
        return gts
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split()
        if len(p) >= 5 and int(p[0]) == LAT_ID:
            cx, cy, bw, bh = map(float, p[1:5])
            gts.append([int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)])
    return gts


# 5. 标准 YOLO Letterbox 预处理：等比缩放 + 边缘补灰，同时返回灰边尺寸方便后面精准裁回原图
def letterbox(img_bgr, new_shape=640, color=(114, 114, 114)):
    h, w = img_bgr.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (new_shape - nw) / 2, (new_shape - nh) / 2
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, right, top, bottom


# 6. 从 [1, 8, 8400] 解析出该模型正式检出的横向裂缝红框（映射回原图坐标）
def decode_lateral_boxes(raw_out, scale, pad_left, pad_top, orig_w, orig_h, conf_thres=0.35, iou_thres=0.45):
    preds = raw_out[0].T
    scores = preds[:, 4:].max(axis=1)
    cls_ids = preds[:, 4:].argmax(axis=1)
    mask = (scores >= conf_thres) & (cls_ids == LAT_ID)
    preds, scores = preds[mask], scores[mask]
    boxes = [[float(x - w / 2), float(y - h / 2), float(w), float(h)] for x, y, w, h in preds[:, :4]]
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, scores.tolist(), conf_thres, iou_thres)
    keep = np.array(keep).flatten().tolist() if len(keep) > 0 else []
    out_boxes = []
    for i in keep:
        x, y, w, h = boxes[i]
        x1 = int(max(0, min(orig_w, (x - pad_left) / scale)))
        y1 = int(max(0, min(orig_h, (y - pad_top) / scale)))
        x2 = int(max(0, min(orig_w, (x + w - pad_left) / scale)))
        y2 = int(max(0, min(orig_h, (y + h - pad_top) / scale)))
        out_boxes.append((float(scores[i]), [x1, y1, x2, y2]))
    return out_boxes


# 7. 加载纯 PyTorch 推理模型并关闭 inplace 开关，确保反向求梯度（Grad-CAM）100% 不报错
def load_gradcam_model(pt_path):
    nn_model = YOLO(str(pt_path)).model.float().to(DEVICE).eval()
    nn_model.model[-1].export = True  # 让检测头输出统一的 [1, 8, 8400] 张量
    for m in nn_model.modules():
        if hasattr(m, "inplace"):
            m.inplace = False  # 关闭原地改写，防止反向传播报版本冲突
    for p in nn_model.parameters():
        p.requires_grad_(True)  # 允许计算梯度用于 Grad-CAM 倒查
    return nn_model


# 8. 核心：类别定向 Grad-CAM（只顺着“横向裂缝”得分往回查 P3+P4 两层，树叶变冷蓝、真裂缝才发红）
def run_gradcam(nn_model, layer_pair, img_path, title):
    img_bgr = cv2.imread(str(img_path))
    orig_h, orig_w = img_bgr.shape[:2]
    lb_img, scale, left, right, top, bottom = letterbox(img_bgr, 640)
    img_rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB)
    img_pt = torch.from_numpy(img_rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(DEVICE)

    captured = {}
    handles = []
    for key, idx in zip(("p3", "p4"), layer_pair):
        def make_hook(k):
            def hook_fn(_, __, output):
                feat = output[0] if isinstance(output, (tuple, list)) else output
                feat.retain_grad()  # 告诉 PyTorch：反向传播时把这一层的梯度保留下来！
                captured[k] = feat
            return hook_fn
        handles.append(nn_model.model[idx].register_forward_hook(make_hook(key)))

    # 前向推理 + 基于实际捕获的 P3/P4 特征图尺寸动态计算锚点切片范围（如 640 输入为 80*80+40*40=8000）
    nn_model.zero_grad()
    out = nn_model(img_pt)  # 形状 [1, 8, total_anchors]
    p3_h, p3_w = captured["p3"].shape[2], captured["p3"].shape[3]
    p4_h, p4_w = captured["p4"].shape[2], captured["p4"].shape[3]
    p3_p4_anchors = p3_h * p3_w + p4_h * p4_w
    lat_scores = out[0, 4 + LAT_ID, :p3_p4_anchors]
    k_top = min(10, int(lat_scores.numel()))
    target_score = torch.topk(lat_scores, k=k_top).values.sum()
    target_score.backward()  # 顺藤摸瓜往回查：到底哪些像素帮模型认出了横向裂缝！

    for h in handles:
        h.remove()  # 立刻拆掉监听器

    # 分别计算 P3 和 P4 的 Grad-CAM，裁掉 Letterbox 灰边还原原图尺寸后融合
    cams = []
    for key in ("p3", "p4"):
        act = captured[key].detach()[0]       # 特征图 [C, H, W]
        grad = captured[key].grad.detach()[0] # 对应梯度 [C, H, W]
        weights = grad.mean(dim=(1, 2), keepdim=True)  # 每个通道对认出横向裂缝的贡献权重
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()  # 只保留正向贡献区域
        cam = cam / (cam.max() + 1e-8)
        cam_640 = cv2.resize(cam, (640, 640))
        cam_crop = cam_640[top : 640 - bottom, left : 640 - right]  # 裁掉灰边，像素级对齐原图
        cams.append(cv2.resize(cam_crop, (orig_w, orig_h)))

    fused_cam = 0.6 * cams[0] + 0.4 * cams[1]  # 细裂(P3)占 60% + 中裂(P4)占 40%
    fused_cam = fused_cam / (fused_cam.max() + 1e-8)
    heat = cv2.applyColorMap((fused_cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    vis = cv2.addWeighted(img_bgr, 0.58, heat, 0.42, 0)

    # 在同一张图上画出该模型正式检出的横向裂缝红框
    for conf, (x1, y1, x2, y2) in decode_lateral_boxes(out.detach().cpu().numpy(), scale, left, top, orig_w, orig_h):
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, f"lat {conf:.2f}", (x1, max(25, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.rectangle(vis, (0, 0), (orig_w, 34), (20, 20, 20), -1)
    cv2.putText(vis, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    return vis


def main():
    imgs = pick_target_images()
    print(f"准备用横向裂缝定向 Grad-CAM 生成 {len(imgs)} 张 2x2 对比大片...")
    m_base = load_gradcam_model(BASE_PT)
    m_v1 = load_gradcam_model(V1_PT)
    m_v2 = load_gradcam_model(V2_PT)

    for idx, img_path in enumerate(imgs, 1):
        raw = cv2.imread(str(img_path))
        h, w = raw.shape[:2]
        gt_vis = raw.copy()
        for x1, y1, x2, y2 in load_lateral_gt(img_path, h, w):
            cv2.rectangle(gt_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(gt_vis, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(gt_vis, "Ground Truth (Green = Lateral)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)

        # 基线 P3/P4 是第 15/18 层；V1 和 V2 注意力出口 P3/P4 是第 22/23 层
        p_base = run_gradcam(m_base, (15, 18), img_path, "V1 Baseline Grad-CAM (Lat=0.583)")
        p_v1 = run_gradcam(m_v1, (22, 23), img_path, "V1 exp4 Grad-CAM (Lat=0.574)")
        p_v2 = run_gradcam(m_v2, (22, 23), img_path, "V2 Champion Grad-CAM (Lat=0.611)")

        grid = np.vstack([np.hstack([gt_vis, p_base]), np.hstack([p_v1, p_v2])])
        out_path = OUT_DIR / f"gradcam_compare_{idx}.jpg"
        cv2.imwrite(str(out_path), grid)
        print("已保存:", out_path)


if __name__ == "__main__":
    main()