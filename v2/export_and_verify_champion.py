import argparse  # 提供清晰的命令行参数，告别硬编码路径与单张图片写死
import sys  # 把项目根目录加入 Python 查找路径
import time  # 用来掐表测 CPU 推理速度
from pathlib import Path  # 动态定位项目根目录与权重路径

import cv2  # 用来做 Letterbox 等比补灰边、NMS 去重和画框验收
import numpy as np  # 用来做图像数组转换与数值误差统计
import onnxruntime as ort  # ONNX 的纯 CPU 运行引擎
import torch  # 用来导出 ONNX 及运行 PyTorch CPU 对照组
import ultralytics.nn.tasks as tasks  # 用来登记咱们的 V2 注意力模块
from ultralytics import YOLO  # 加载 V2 冠军权重

# 1. 动态定位仓库根目录并登记 V2 注意力模块 DualPoolCoordAtt
V2_DIR = Path(__file__).resolve().parent
ROOT_DIR = V2_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from v2.modules_v2 import DualPoolCoordAtt

tasks.DualPoolCoordAtt = DualPoolCoordAtt

DEFAULT_PT_PATH = ROOT_DIR / "weights" / "v2_champion_best.pt"
DEFAULT_ONNX_PATH = ROOT_DIR / "weights" / "road_v2_champion.onnx"
NAMES = ["alligator cracking", "lateral cracking", "longitudinal cracking", "pothole"]


# 2. 标准 YOLO Letterbox 预处理：按原长宽比缩放 + 边缘补灰(114)，绝不压扁变形细裂缝
def letterbox(img_bgr, new_shape=640, color=(114, 114, 114)):
    h, w = img_bgr.shape[:2]  # 原图的高和宽
    scale = min(new_shape / h, new_shape / w)  # 取较小缩放比，保证整张图完整放进目标相框
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (new_shape - nw) / 2, (new_shape - nh) / 2  # 计算四周要补的灰边宽度
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, left, top


# 3. 解码 [1, 8, N] 输出 + NMS 去重 + 把框坐标精准还原回原图尺寸
def decode_boxes(raw_out, scale, pad_left, pad_top, orig_w, orig_h, conf_thres=0.35, iou_thres=0.45):
    preds = raw_out[0].T
    scores = preds[:, 4:].max(axis=1)
    cls_ids = preds[:, 4:].argmax(axis=1)
    mask = scores >= conf_thres
    preds, scores, cls_ids = preds[mask], scores[mask], cls_ids[mask]
    boxes = [[float(x - w / 2), float(y - h / 2), float(w), float(h)] for x, y, w, h in preds[:, :4]]
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, scores.tolist(), conf_thres, iou_thres)
    keep = np.array(keep).flatten().tolist() if len(keep) > 0 else []
    results = []
    for i in keep:
        x, y, w, h = boxes[i]
        # 减去灰边偏移并除以缩放比例，精准还原到原图真实像素坐标
        x1 = max(0, min(orig_w, (x - pad_left) / scale))
        y1 = max(0, min(orig_h, (y - pad_top) / scale))
        x2 = max(0, min(orig_w, (x + w - pad_left) / scale))
        y2 = max(0, min(orig_h, (y + h - pad_top) / scale))
        results.append((NAMES[cls_ids[i]], float(scores[i]), [x1, y1, x2, y2]))
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="导出 V2 冠军模型为静态 ONNX，并在纯 CPU 下完成数值对齐与加速比验收"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_PT_PATH,
        help="输入 PyTorch 权重路径（默认: weights/v2_champion_best.pt）",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=DEFAULT_ONNX_PATH,
        help="输出 ONNX 文件路径（默认: weights/road_v2_champion.onnx）",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="可选：输入真实道路图片路径；传入后会额外输出 Letterbox 画框验收图，不传则用 640x640 随机图完成对齐与测速",
    )
    parser.add_argument(
        "--out-image",
        type=Path,
        default=None,
        help="可选：画框验收图输出路径（仅在传入 --image 时生效，默认输出到 v2/champion_onnx_result.jpg）",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="静态导出与推理输入尺寸（默认: 640）")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset 版本（默认: 12）")
    parser.add_argument("--conf", type=float, default=0.35, help="置信度阈值（默认: 0.35）")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值（默认: 0.45）")
    parser.add_argument("--warmup", type=int, default=5, help="测速热身次数（默认: 5）")
    parser.add_argument("--runs", type=int, default=30, help="正式计时循环次数（默认: 30）")
    return parser.parse_args()


def main():
    args = parse_args()
    pt_path = args.weights.resolve()
    onnx_path = args.onnx.resolve()

    if not pt_path.exists():
        raise FileNotFoundError(f"未找到 PyTorch 权重文件: {pt_path}")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # 4. 加载 V2 冠军模型并导出静态 ONNX
    nn_model = YOLO(str(pt_path)).model.float().cpu().eval()
    nn_model.model[-1].export = True
    dummy = torch.zeros(1, 3, args.imgsz, args.imgsz)
    torch.onnx.export(
        nn_model,
        dummy,
        str(onnx_path),
        opset_version=args.opset,
        input_names=["images"],
        output_names=["output0"],
    )
    size_mb = onnx_path.stat().st_size / (1024 * 1024)

    # 5. 准备验收输入：若传入 --image 则读取真实路面图，否则生成固定种子随机图做数值对齐与测速
    use_real_img = args.image is not None
    if use_real_img:
        img_path = args.image.resolve()
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"无法读取测试图片: {img_path}")
    else:
        rng = np.random.default_rng(0)
        img_bgr = rng.integers(0, 256, size=(args.imgsz, args.imgsz, 3), dtype=np.uint8)
        print("未指定 --image，将使用固定种子 640x640 随机测试图完成精度对齐与 CPU 测速（传入 --image <路径> 可同时输出画框验收图）。")

    orig_h, orig_w = img_bgr.shape[:2]
    lb_img, scale, pad_left, pad_top = letterbox(img_bgr, args.imgsz)
    img_rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB)
    img_np = np.ascontiguousarray(img_rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    img_pt = torch.from_numpy(img_np)

    # 6. 启动 ONNX CPU 引擎，先做精度对齐检验
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = nn_model(img_pt).numpy()
    onnx_out = session.run(None, {"images": img_np})[0]
    max_diff = float(np.max(np.abs(pt_out - onnx_out)))

    # 7. 热身并掐表测纯 CPU 平均推理速度
    for _ in range(args.warmup):
        with torch.no_grad():
            nn_model(img_pt)
        session.run(None, {"images": img_np})

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(args.runs):
            nn_model(img_pt)
    pt_ms = (time.perf_counter() - t0) / args.runs * 1000.0

    t1 = time.perf_counter()
    for _ in range(args.runs):
        session.run(None, {"images": img_np})
    onnx_ms = (time.perf_counter() - t1) / args.runs * 1000.0

    # 8. 打印汇总结果；如提供了真实图片则保存 Letterbox 画框验收图
    speedup = pt_ms / max(onnx_ms, 1e-6)
    drop_pct = (pt_ms - onnx_ms) / max(pt_ms, 1e-6) * 100.0
    print(f"V2 冠军 ONNX 导出成功: {onnx_path} ({size_mb:.2f} MB, opset={args.opset})")
    print(f"最大数值误差: {max_diff:.6f}")
    print(f"PyTorch CPU 平均耗时: {pt_ms:.2f} ms ({1000.0 / pt_ms:.1f} FPS)")
    print(f"ONNX    CPU 平均耗时: {onnx_ms:.2f} ms ({1000.0 / onnx_ms:.1f} FPS)")
    print(f"推理加速比: {speedup:.2f}x（延迟降低 {drop_pct:.1f}%）")

    if use_real_img:
        pt_dets = decode_boxes(pt_out, scale, pad_left, pad_top, orig_w, orig_h, args.conf, args.iou)
        onnx_dets = decode_boxes(onnx_out, scale, pad_left, pad_top, orig_w, orig_h, args.conf, args.iou)
        print(f"PyTorch 检出 ({len(pt_dets)} 个):", [(n, round(s, 3)) for n, s, _ in pt_dets])
        print(f"ONNX    检出 ({len(onnx_dets)} 个):", [(n, round(s, 3)) for n, s, _ in onnx_dets])

        out_img_path = (args.out_image or (V2_DIR / "champion_onnx_result.jpg")).resolve()
        vis = img_bgr.copy()
        for name, score, (x1, y1, x2, y2) in onnx_dets:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(
                vis, f"{name} {score:.2f}", (int(x1), max(22, int(y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
            )
        cv2.imwrite(str(out_img_path), vis)
        print("Letterbox 原图验收图已保存:", out_img_path)


if __name__ == "__main__":
    main()
