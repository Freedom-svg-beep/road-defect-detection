import sys  # 把项目根目录加入查找路径
from pathlib import Path  # 用来拼接路径
import cv2  # 用来在翻车图上画绿/红/黄框并保存，方便肉眼看病根
import numpy as np  # 用来做坐标排序和统计中位数
import torch  # 检测 RTX 4060 显卡是否可用
import ultralytics.nn.tasks as tasks  # 登记自定义模块 CoordAtt
from ultralytics import YOLO  # 加载模型

# 1. 定位项目根目录并登记自定义模块 CoordAtt
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from custom_modules import CoordAtt
tasks.CoordAtt = CoordAtt

# 2. 设置路径（严格只读原模型与验证集，翻车可视化图统一存进 v2/lateral_cases/）
EXP4_PT = ROOT_DIR / "runs" / "detect" / "exp4_ca_wiou" / "weights" / "best.pt"
IMG_DIR = ROOT_DIR / "dataset" / "valid" / "images"
LBL_DIR = ROOT_DIR / "dataset" / "valid" / "labels"
CASE_DIR = ROOT_DIR / "v2" / "lateral_cases"
CASE_DIR.mkdir(exist_ok=True)
DEVICE = 0 if torch.cuda.is_available() else "cpu"
LAT_ID = 1  # 横向裂缝(lateral cracking)的类别编号是 1

# 3. 计算两个框的重叠度 IoU（交集面积 / 并集面积）
def calc_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)

# 4. 读取单张图片里所有的“真实横向裂缝”标准答案框
def load_lateral_gt(img_path, img_h, img_w):
    lbl_path = LBL_DIR / f"{Path(img_path).stem}.txt"
    gts = []
    if not lbl_path.exists():
        return gts
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split()
        if len(p) >= 5 and int(p[0]) == LAT_ID:
            cx, cy, w, h = map(float, p[1:5])
            gts.append([(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h])
    return gts

# 5. 用 conf=0.10 跑一遍，同时抓出正式预测(>=0.35)和“不敢举手”(0.10~0.35)的框
model = YOLO(str(EXP4_PT))
tp, fp_loc, fp_pure = 0, 0, 0  # 正式预测：命中 / 框偏了(0.1~0.5) / 纯背景误报(<0.1)
fn_low_conf, fn_loc, fn_total_miss = 0, 0, 0  # 漏检：不敢举手 / 框偏了 / 彻底没看见
gt_ys, fp_ys = [], []  # 记录真框和纯背景误报框在画面纵向(0=顶,1=底)的分布
saved = 0  # 最多保存 6 张典型翻车图

results = model.predict(str(IMG_DIR), imgsz=640, conf=0.10, iou=0.45, device=DEVICE, verbose=False, stream=True)
for r in results:
    img_h, img_w = r.orig_shape
    gts = load_lateral_gt(r.path, img_h, img_w)
    for g in gts:
        gt_ys.append(((g[1] + g[3]) / 2.0) / img_h)

    boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.empty((0, 4))
    clss = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.empty((0,), dtype=int)
    confs = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.empty((0,))

    # 把模型预测为“横向裂缝”的框分成两批：正式预测(>=0.35) 和 低分候选(0.10~0.35)
    high_preds = [(boxes[i], float(confs[i])) for i in np.argsort(-confs) if clss[i] == LAT_ID and confs[i] >= 0.35]
    low_preds = [(boxes[i], float(confs[i])) for i in np.argsort(-confs) if clss[i] == LAT_ID and confs[i] < 0.35]

    matched = [False] * len(gts)
    has_error = False  # 标记这张图有没有横向裂缝翻车

    # 先拆解正式预测框(>=0.35)
    for pbox, _ in high_preds:
        best_i, best_iou = -1, 0.0
        for i, gbox in enumerate(gts):
            iou = calc_iou(pbox, gbox)
            if iou > best_iou:
                best_i, best_iou = i, iou
        if best_iou >= 0.5 and not matched[best_i]:
            matched[best_i] = True
            tp += 1  # 完全命中
        elif best_iou >= 0.1:
            fp_loc += 1  # 看到了真裂缝，但框画偏或切段，导致 IoU 落在 0.1~0.5
            has_error = True
        else:
            fp_pure += 1  # 附近根本没有真横向裂缝，属于纯背景误报
            fp_ys.append(((pbox[1] + pbox[3]) / 2.0) / img_h)
            has_error = True

    # 再拆解没被命中的漏检真框(FN)
    for i, gbox in enumerate(gts):
        if matched[i]:
            continue
        has_error = True
        best_hi = max((calc_iou(p, gbox) for p, _ in high_preds), default=0.0)
        best_lo = max((calc_iou(p, gbox) for p, _ in low_preds), default=0.0)
        if best_lo >= 0.5:
            fn_low_conf += 1  # 框准了但置信度不够 0.35（不敢举手）
        elif best_hi >= 0.1:
            fn_loc += 1  # 举手了但框偏了/切段了
        else:
            fn_total_miss += 1  # 彻底没看见

    # 保存最多 6 张典型翻车图（绿框=标准答案，红框=正式预测，黄框=低分候选）
    if has_error and len(gts) > 0 and saved < 6:
        vis = cv2.imread(r.path)
        for g in gts:
            cv2.rectangle(vis, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 0), 2)
        for p, c in high_preds:
            cv2.rectangle(vis, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 0, 255), 2)
            cv2.putText(vis, f"pred {c:.2f}", (int(p[0]), max(20, int(p[1]) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        for p, c in low_preds:
            cv2.rectangle(vis, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 255, 255), 1)
            cv2.putText(vis, f"low {c:.2f}", (int(p[0]), max(20, int(p[1]) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imwrite(str(CASE_DIR / f"case_{saved + 1}_{Path(r.path).name}"), vis)
        saved += 1

# 6. 打印横向裂缝精细“高清 CT”报告
print("========= 横向裂缝(lateral) 高清病根拆解 =========")
print(f"正确命中 TP: {tp}")
print(f"正式预测误报拆解 -> 框偏了/切段(0.1<=IoU<0.5): {fp_loc} 个 | 纯背景误报(IoU<0.1): {fp_pure} 个")
print(f"漏检 FN 拆解     -> 不敢举手(0.10~0.35分命中): {fn_low_conf} 个 | 框偏了/切段: {fn_loc} 个 | 彻底没看见: {fn_total_miss} 个")
if gt_ys:
    print(f"真横向裂缝纵向位置 y 分布: 最小={min(gt_ys):.2f}, 中位数={np.median(gt_ys):.2f}, 最大={max(gt_ys):.2f}")
if fp_ys:
    print(f"纯背景误报纵向位置 y 分布: 最小={min(fp_ys):.2f}, 中位数={np.median(fp_ys):.2f}, 最大={max(fp_ys):.2f}")
print(f"已保存 {saved} 张典型红绿框翻车图到: {CASE_DIR}")
