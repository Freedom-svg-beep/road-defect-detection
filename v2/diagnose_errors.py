import sys  # 把项目根目录加入查找清单，方便导入 custom_modules
from pathlib import Path  # 用来拼接文件路径
from collections import Counter  # 用来方便地做各类错误的计数统计
import numpy as np  # 用来做检测框坐标排序与计算
import torch  # 用来检测本机 GPU 是否可用
import ultralytics.nn.tasks as tasks  # 用来登记自定义模块 CoordAtt
from ultralytics import YOLO  # 用来加载和运行 YOLOv8 模型

# 1. 定位项目根目录并登记自定义模块 CoordAtt
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from custom_modules import CoordAtt
tasks.CoordAtt = CoordAtt

# 2. 定义要对比的两个模型、验证集路径和 4 个病害名称（严格只读，不修改任何原文件）
BASE_PT = ROOT_DIR / "runs" / "detect" / "baseline_v8n_fp32" / "weights" / "best.pt"
EXP4_PT = ROOT_DIR / "runs" / "detect" / "exp4_ca_wiou" / "weights" / "best.pt"
IMG_DIR = ROOT_DIR / "dataset" / "valid" / "images"
LBL_DIR = ROOT_DIR / "dataset" / "valid" / "labels"
NAMES = ["alligator", "lateral", "longitudinal", "pothole"]
DEVICE = 0 if torch.cuda.is_available() else "cpu"  # 优先用你的 RTX 4060 显卡跑，几秒跑完

# 3. 计算两个框的重叠度 IoU（交集面积 / 并集面积，范围 0~1）
def calc_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)  # 两个框重叠部分的面积
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)

# 4. 读取单张图片对应的 YOLO 格式标准答案标签（转成像素坐标 [x1, y1, x2, y2]）
def load_gt(img_path, img_h, img_w):
    lbl_path = LBL_DIR / f"{Path(img_path).stem}.txt"
    gts = []
    if not lbl_path.exists():
        return gts
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        x1, y1 = (cx - w / 2) * img_w, (cy - h / 2) * img_h
        x2, y2 = (cx + w / 2) * img_w, (cy + h / 2) * img_h
        gts.append((cls_id, [x1, y1, x2, y2]))
    return gts

# 5. 对单个模型在全部 664 张验证集上做“错误分类体检”
def diagnose_model(title, pt_path):
    model = YOLO(str(pt_path))
    gt_cnt, tp_cnt, fn_cnt, bg_fp_cnt = Counter(), Counter(), Counter(), Counter()
    confused_cnt = Counter()  # 记录“真实类别 -> 被错认成的类别”
    upper_fp = 0  # 记录落在画面上半部分（y < 0.45，大概率非路面）的背景误报数
    total_bg_fp = 0

    results = model.predict(str(IMG_DIR), imgsz=640, conf=0.35, iou=0.45, device=DEVICE, verbose=False, stream=True)
    for r in results:
        img_h, img_w = r.orig_shape  # 获取当前图片的高和宽
        gts = load_gt(r.path, img_h, img_w)
        for cls_id, _ in gts:
            gt_cnt[cls_id] += 1  # 统计每类真实病害总数
        matched = [False] * len(gts)  # 记录哪些标准答案已经被成功匹配

        # 取出预测框、类别和置信度，按置信度从高到低依次核对
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.empty((0, 4))
        clss = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.empty((0,), dtype=int)
        confs = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.empty((0,))
        order = np.argsort(-confs)  # 从把握度最高的框开始匹配

        for idx in order:
            pbox, pcls = boxes[idx], int(clss[idx])
            # 先找“同类别且未匹配”的重叠度最大的真框
            best_i, best_iou = -1, 0.0
            for i, (gcls, gbox) in enumerate(gts):
                if not matched[i] and gcls == pcls:
                    iou = calc_iou(pbox, gbox)
                    if iou > best_iou:
                        best_i, best_iou = i, iou
            if best_iou >= 0.5:
                matched[best_i] = True
                tp_cnt[pcls] += 1  # 位置和名字全对 -> 正确检出 TP
                continue

            # 同类别没匹配上，再看是不是“框对了位置但叫错了名字”（混类误判）
            other_cls, other_iou = -1, 0.0
            for gcls, gbox in gts:
                if gcls != pcls:
                    iou = calc_iou(pbox, gbox)
                    if iou > other_iou:
                        other_cls, other_iou = gcls, iou
            if other_iou >= 0.5:
                confused_cnt[(other_cls, pcls)] += 1  # 记一笔：真实是 other_cls，被错认成 pcls
            else:
                bg_fp_cnt[pcls] += 1  # 地上没病害却瞎画框 -> 背景误报 FP
                total_bg_fp += 1
                cy_norm = ((pbox[1] + pbox[3]) / 2.0) / img_h  # 框中心在画面纵向的相对位置(0=最顶,1=最底)
                if cy_norm < 0.45:
                    upper_fp += 1  # 落在画面上半部分（非路面高危区）

        # 遍历完所有预测框，还没被匹配到的标准答案就是“漏检 FN”
        for i, (gcls, _) in enumerate(gts):
            if not matched[i]:
                fn_cnt[gcls] += 1

    # 6. 打印体检对照表
    print(f"\n================ {title} ================")
    print(f"{'类别':<14} {'真实GT':>6} {'正确TP':>6} {'漏检FN':>6} {'背景误报FP':>10} {'召回率R':>8}")
    for c, name in enumerate(NAMES):
        r_rate = tp_cnt[c] / max(gt_cnt[c], 1) * 100
        print(f"{name:<14} {gt_cnt[c]:>6} {tp_cnt[c]:>6} {fn_cnt[c]:>6} {bg_fp_cnt[c]:>10} {r_rate:>7.1f}%")
    print(f"总背景误报: {total_bg_fp} 个，其中落在画面上半部分(y<0.45): {upper_fp} 个 ({upper_fp/max(total_bg_fp,1)*100:.1f}%)")
    lat_conf = {NAMES[p]: cnt for (g, p), cnt in confused_cnt.items() if g == 1}
    print("横向裂缝(lateral)被错认成其他类:", lat_conf if lat_conf else "无")

diagnose_model("基线模型 baseline_v8n_fp32", BASE_PT)
diagnose_model("V1最强模型 exp4_ca_wiou", EXP4_PT)
