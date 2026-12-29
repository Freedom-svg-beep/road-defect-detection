import hashlib  # 计算上传图片哈希，避免同一张图在页面重绘时重复写入台账
import io  # 内存字节流，用于导出 PNG 标注图
import json  # 序列化单次检测明细存入独立台账数据库
import sqlite3  # Python 内置轻量级数据库，管理独立 V2 巡检台账 v2/road_v2.db
import sys  # 把项目根目录加入模块查找路径，确保从任意工作目录启动都能导入 v2 模块
import time  # 精确计时（ms / FPS）
from datetime import datetime  # 记录巡检入库时间
from pathlib import Path  # 跨平台相对路径拼接，零本机绝对路径硬编码

import cv2  # 图像预处理（标准 Letterbox）、NMS 去重与抗锯齿标注绘制
import numpy as np  # 张量/图像数组运算与数值对齐误差统计
import pandas as pd  # 结构化病害明细表、科研对比表与 CSV 导出
import streamlit as st  # Web 交互界面框架
from PIL import Image  # 读取与导出用户上传的路面图片

# ==============================================================================
# 1. 动态路径定位与可选依赖优雅导入（无论在根目录还是 v2/ 目录启动均开箱即用）
# ==============================================================================
V2_DIR = Path(__file__).resolve().parent
ROOT_DIR = V2_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

ONNX_PATH = ROOT_DIR / "weights" / "road_v2_champion.onnx"
PT_PATH = ROOT_DIR / "weights" / "v2_champion_best.pt"
ASSETS_DIR = ROOT_DIR / "assets"
DB_PATH = V2_DIR / "road_v2.db"  # V2 独立台账数据库，绝不触碰任何 V1 数据库文件

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import torch
    import ultralytics.nn.tasks as ul_tasks
    from ultralytics import YOLO
    from v2.modules_v2 import DualPoolCoordAtt

    # 注册 V2 自定义双池化坐标注意力模块，确保加载 weights/v2_champion_best.pt 不报反序列化错误
    ul_tasks.DualPoolCoordAtt = DualPoolCoordAtt
    HAS_TORCH = True
    HAS_CUDA = bool(torch.cuda.is_available())
except Exception as _torch_err:  # pragma: no cover - 兼容仅安装 ONNX Runtime 的纯 CPU 电脑
    torch = None
    YOLO = None
    HAS_TORCH = False
    HAS_CUDA = False
    TORCH_IMPORT_ERR = str(_torch_err)
else:
    TORCH_IMPORT_ERR = ""

# ==============================================================================
# 2. 类别定义、现代工程视觉配色与引擎常量
# ==============================================================================
CLASS_NAMES = [
    "alligator cracking",
    "lateral cracking",
    "longitudinal cracking",
    "pothole",
]

# 四类病害高对比度现代配色（覆盖标注框、UI 徽章与统计图）
CLASS_META = {
    "alligator cracking": {
        "cn": "龟裂",
        "short": "Alligator",
        "hex": "#EF4444",
        "bgr": (68, 68, 239),
        "bg": "#FEF2F2",
        "border": "#FECACA",
    },
    "lateral cracking": {
        "cn": "横向裂缝",
        "short": "Lateral",
        "hex": "#F59E0B",
        "bgr": (11, 158, 245),
        "bg": "#FFFBEB",
        "border": "#FDE68A",
    },
    "longitudinal cracking": {
        "cn": "纵向裂缝",
        "short": "Longitudinal",
        "hex": "#3B82F6",
        "bgr": (246, 130, 59),
        "bg": "#EFF6FF",
        "border": "#BFDBFE",
    },
    "pothole": {
        "cn": "坑槽",
        "short": "Pothole",
        "hex": "#8B5CF6",
        "bgr": (246, 92, 139),
        "bg": "#F5F3FF",
        "border": "#DDD6FE",
    },
}

ENGINE_ONNX = "ONNX Runtime 极速引擎（推荐·纯CPU提速1.63x）"
ENGINE_PT = "PyTorch 冠军引擎（DualPoolCoordAtt + EIoU）"


# ==============================================================================
# 3. V2 独立巡检台账数据库管理（严格限定写入 v2/road_v2.db）
# ==============================================================================
def init_v2_db(db_path: Path = DB_PATH) -> None:
    """初始化 V2 独立 SQLite 台账表结构。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS v2_inspection_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                engine TEXT NOT NULL,
                conf_thres REAL NOT NULL,
                iou_thres REAL NOT NULL,
                total_count INTEGER NOT NULL,
                alligator_cnt INTEGER NOT NULL,
                lateral_cnt INTEGER NOT NULL,
                longitudinal_cnt INTEGER NOT NULL,
                pothole_cnt INTEGER NOT NULL,
                top_defect TEXT NOT NULL,
                top_conf REAL NOT NULL,
                cost_ms REAL NOT NULL,
                risk_level TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def evaluate_risk(detections: list[dict]) -> tuple[str, str]:
    """根据检出数量与高危坑槽存在情况评定路面养护风险等级，返回 (文本, 色彩类型)。"""
    n = len(detections)
    has_pothole = any(d["en_name"] == "pothole" for d in detections)
    if n == 0:
        return "良好（无明显病害）", "good"
    if has_pothole or n >= 4:
        return "高风险（建议优先养护）", "high"
    if n >= 2:
        return "中风险（建议计划修补）", "mid"
    return "低风险（建议持续关注）", "low"


def save_v2_record(
    filename: str,
    engine_label: str,
    conf_thres: float,
    iou_thres: float,
    detections: list[dict],
    cost_ms: float,
    db_path: Path = DB_PATH,
) -> int:
    """将单次检测结果写入独立台账 v2/road_v2.db，返回新记录 ID。"""
    init_v2_db(db_path)
    counts = {
        "alligator cracking": 0,
        "lateral cracking": 0,
        "longitudinal cracking": 0,
        "pothole": 0,
    }
    for det in detections:
        en = det["en_name"]
        if en in counts:
            counts[en] += 1

    if detections:
        top = max(detections, key=lambda d: d["conf"])
        top_defect = f"{CLASS_META[top['en_name']]['cn']} ({CLASS_META[top['en_name']]['short']})"
        top_conf = round(float(top["conf"]), 4)
    else:
        top_defect = "无检出"
        top_conf = 0.0

    risk_text, _ = evaluate_risk(detections)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    engine_short = "ONNX Runtime (CPU)" if "ONNX" in engine_label else "PyTorch Champion"

    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.execute(
            """
            INSERT INTO v2_inspection_ledger (
                created_at, filename, engine, conf_thres, iou_thres,
                total_count, alligator_cnt, lateral_cnt, longitudinal_cnt, pothole_cnt,
                top_defect, top_conf, cost_ms, risk_level, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_str,
                filename,
                engine_short,
                round(float(conf_thres), 2),
                round(float(iou_thres), 2),
                len(detections),
                counts["alligator cracking"],
                counts["lateral cracking"],
                counts["longitudinal cracking"],
                counts["pothole"],
                top_defect,
                top_conf,
                round(float(cost_ms), 2),
                risk_text,
                json.dumps(detections, ensure_ascii=False),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def query_v2_records(
    defect_filter: str = "全部",
    keyword: str = "",
    db_path: Path = DB_PATH,
) -> list[dict]:
    """按病害类别与文件名关键词查询 V2 独立巡检台账。"""
    init_v2_db(db_path)
    col_map = {
        "龟裂": "alligator_cnt",
        "横向裂缝": "lateral_cnt",
        "纵向裂缝": "longitudinal_cnt",
        "坑槽": "pothole_cnt",
    }
    sql = "SELECT * FROM v2_inspection_ledger WHERE 1=1"
    params: list = []
    if defect_filter in col_map:
        sql += f" AND {col_map[defect_filter]} > 0"
    if keyword.strip():
        sql += " AND filename LIKE ?"
        params.append(f"%{keyword.strip()}%")
    sql += " ORDER BY id DESC"

    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def count_v2_records(db_path: Path = DB_PATH) -> int:
    """快速统计 V2 独立台账总记录数，供顶部 KPI 卡片展示。"""
    init_v2_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute("SELECT COUNT(*) FROM v2_inspection_ledger").fetchone()
        return int(row[0]) if row else 0


def clear_v2_records(db_path: Path = DB_PATH) -> None:
    """清空 V2 独立台账中的所有历史记录。"""
    init_v2_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("DELETE FROM v2_inspection_ledger")
        conn.commit()


# ==============================================================================
# 4. 标准 YOLO Letterbox 预处理、解码与双引擎推理核心（与 export_and_verify_champion.py 严格一致）
# ==============================================================================
def letterbox(
    img_bgr: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, int, int]:
    """
    标准 YOLO Letterbox 等比缩放与补灰边：
    保持道路图像原始长宽比，避免细薄横向裂缝被强行拉伸压扁，返回 (补边图, 缩放比例, 左补边, 上补边)。
    """
    h, w = img_bgr.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, left, top


def preprocess_bgr(img_bgr: np.ndarray, imgsz: int = 640) -> tuple[np.ndarray, float, int, int]:
    """将 BGR 原图转换为 [1, 3, 640, 640] 的 RGB float32 [0, 1] 输入张量。"""
    lb_img, scale, pad_left, pad_top = letterbox(img_bgr, new_shape=imgsz)
    img_rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB)
    tensor_np = np.ascontiguousarray(
        img_rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    )
    return tensor_np, scale, pad_left, pad_top


def decode_detections(
    raw_out: np.ndarray,
    scale: float,
    pad_left: int,
    pad_top: int,
    orig_w: int,
    orig_h: int,
    conf_thres: float = 0.35,
    iou_thres: float = 0.45,
) -> list[dict]:
    """
    解析模型 [1, 8, 8400] 输出张量，执行置信度过滤 + OpenCV NMS 去重，
    并将检测框坐标精确反算回原图像素坐标系。
    """
    preds = raw_out[0].T  # [8400, 8] -> [cx, cy, w, h, cls0, cls1, cls2, cls3]
    scores = preds[:, 4:].max(axis=1)
    cls_ids = preds[:, 4:].argmax(axis=1)
    mask = scores >= conf_thres
    preds, scores, cls_ids = preds[mask], scores[mask], cls_ids[mask]

    boxes_xywh = [
        [float(cx - bw / 2.0), float(cy - bh / 2.0), float(bw), float(bh)]
        for cx, cy, bw, bh in preds[:, :4]
    ]
    if not boxes_xywh:
        return []

    keep = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_thres, iou_thres)
    keep_idxs = np.array(keep).flatten().tolist() if len(keep) > 0 else []

    img_area = max(float(orig_w * orig_h), 1.0)
    detections: list[dict] = []
    for idx in keep_idxs:
        x, y, bw, bh = boxes_xywh[idx]
        x1 = max(0.0, min(float(orig_w), (x - pad_left) / scale))
        y1 = max(0.0, min(float(orig_h), (y - pad_top) / scale))
        x2 = max(0.0, min(float(orig_w), (x + bw - pad_left) / scale))
        y2 = max(0.0, min(float(orig_h), (y + bh - pad_top) / scale))
        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)
        en_name = CLASS_NAMES[int(cls_ids[idx])]
        meta = CLASS_META[en_name]
        detections.append(
            {
                "cls_id": int(cls_ids[idx]),
                "en_name": en_name,
                "cn_name": meta["cn"],
                "short_name": meta["short"],
                "conf": round(float(scores[idx]), 4),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "width_px": round(box_w, 1),
                "height_px": round(box_h, 1),
                "area_pct": round((box_w * box_h) / img_area * 100.0, 2),
            }
        )

    detections.sort(key=lambda d: d["conf"], reverse=True)
    return detections


def draw_detections(
    img_bgr: np.ndarray,
    detections: list[dict],
    line_width: int = 2,
    font_scale: float = 0.55,
) -> np.ndarray:
    """在路面原图上绘制抗锯齿彩色边框与高可读性标签底条，返回 RGB 图像数组。"""
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]

    for det in detections:
        meta = CLASS_META[det["en_name"]]
        color_bgr = meta["bgr"]
        x1, y1 = int(round(det["x1"])), int(round(det["y1"]))
        x2, y2 = int(round(det["x2"])), int(round(det["y2"]))

        # 抗锯齿矩形检测框
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, line_width, cv2.LINE_AA)

        # 顶部实心高对比度标签条（ASCII 短名 + 置信度，跨平台零中文乱码）
        label = f"{meta['short']} {det['conf']:.2f}"
        text_thick = max(1, int(round(font_scale * 2.2)))
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thick
        )
        pad_x, pad_y = 6, 4
        tag_h = th + baseline + pad_y * 2
        tag_w = tw + pad_x * 2

        ty2 = y1 if y1 >= tag_h else min(h, y1 + tag_h)
        ty1 = max(0, ty2 - tag_h)
        tx1 = max(0, min(x1, w - tag_w))
        tx2 = min(w, tx1 + tag_w)

        cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), color_bgr, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (tx1 + pad_x, ty2 - baseline - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            text_thick,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


@st.cache_resource(show_spinner="正在加载 V2.0 ONNX 极速推理引擎...")
def load_onnx_session(model_path_str: str):
    """缓存 ONNX Runtime CPU 会话，避免页面交互时重复初始化。"""
    if ort is None:
        raise RuntimeError("未检测到 onnxruntime，请先执行: pip install onnxruntime")
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        model_path_str,
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )


@st.cache_resource(show_spinner="正在加载 V2.0 PyTorch 冠军模型...")
def load_pytorch_model(model_path_str: str, device_str: str = "cpu"):
    """缓存 V2 PyTorch 冠军推理模型（已启用 export=True 输出标准 [1, 8, 8400] 张量）。"""
    if not HAS_TORCH:
        raise RuntimeError(f"当前环境未就绪 PyTorch/Ultralytics：{TORCH_IMPORT_ERR}")
    device = torch.device(device_str)
    nn_model = YOLO(model_path_str).model.float().to(device).eval()
    nn_model.model[-1].export = True
    return nn_model


def infer_onnx(
    img_bgr: np.ndarray,
    conf_thres: float = 0.35,
    iou_thres: float = 0.45,
    onnx_path: Path = ONNX_PATH,
) -> tuple[list[dict], float, np.ndarray]:
    """执行单图 ONNX Runtime 推理，返回 (检出列表, 纯前向耗时 ms, 原始输出张量)。"""
    session = load_onnx_session(str(onnx_path))
    orig_h, orig_w = img_bgr.shape[:2]
    tensor_np, scale, pad_left, pad_top = preprocess_bgr(img_bgr, imgsz=640)
    input_name = session.get_inputs()[0].name

    t0 = time.perf_counter()
    raw_out = session.run(None, {input_name: tensor_np})[0]
    cost_ms = (time.perf_counter() - t0) * 1000.0

    dets = decode_detections(
        raw_out, scale, pad_left, pad_top, orig_w, orig_h, conf_thres, iou_thres
    )
    return dets, cost_ms, raw_out


def infer_pytorch(
    img_bgr: np.ndarray,
    conf_thres: float = 0.35,
    iou_thres: float = 0.45,
    device_str: str = "cpu",
    pt_path: Path = PT_PATH,
) -> tuple[list[dict], float, np.ndarray]:
    """执行单图 PyTorch 冠军模型推理，返回 (检出列表, 纯前向耗时 ms, 原始输出张量)。"""
    nn_model = load_pytorch_model(str(pt_path), device_str=device_str)
    orig_h, orig_w = img_bgr.shape[:2]
    tensor_np, scale, pad_left, pad_top = preprocess_bgr(img_bgr, imgsz=640)
    device = torch.device(device_str)
    img_pt = torch.from_numpy(tensor_np).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_pt = nn_model(img_pt)
        if isinstance(out_pt, (tuple, list)):
            out_pt = out_pt[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    cost_ms = (time.perf_counter() - t0) * 1000.0

    raw_out = out_pt.detach().cpu().numpy()
    dets = decode_detections(
        raw_out, scale, pad_left, pad_top, orig_w, orig_h, conf_thres, iou_thres
    )
    return dets, cost_ms, raw_out


def benchmark_dual_engines(
    img_bgr: np.ndarray,
    conf_thres: float,
    iou_thres: float,
    warmup: int = 3,
    runs: int = 15,
    pt_device: str = "cpu",
) -> dict:
    """对同一张路面图同时运行 PyTorch 冠军与 ONNX 冠军热身 + 多次计时对比。"""
    session = load_onnx_session(str(ONNX_PATH))
    nn_model = load_pytorch_model(str(PT_PATH), device_str=pt_device)

    orig_h, orig_w = img_bgr.shape[:2]
    tensor_np, scale, pad_left, pad_top = preprocess_bgr(img_bgr, imgsz=640)
    input_name = session.get_inputs()[0].name
    device = torch.device(pt_device)
    img_pt = torch.from_numpy(tensor_np).to(device)

    # 1. 热身，消除首次图优化与缓存冷启动抖动
    for _ in range(warmup):
        with torch.no_grad():
            _ = nn_model(img_pt)
        _ = session.run(None, {input_name: tensor_np})

    # 2. PyTorch 多次计时
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    pt_out = None
    with torch.no_grad():
        for _ in range(runs):
            out_t = nn_model(img_pt)
            pt_out = out_t[0] if isinstance(out_t, (tuple, list)) else out_t
    if device.type == "cuda":
        torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) / runs * 1000.0
    pt_np = pt_out.detach().cpu().numpy()

    # 3. ONNX Runtime 多次计时
    t1 = time.perf_counter()
    onnx_np = None
    for _ in range(runs):
        onnx_np = session.run(None, {input_name: tensor_np})[0]
    onnx_ms = (time.perf_counter() - t1) / runs * 1000.0

    # 4. 数值误差与检测框一致性对比
    max_diff = float(np.max(np.abs(pt_np - onnx_np)))
    pt_dets = decode_detections(
        pt_np, scale, pad_left, pad_top, orig_w, orig_h, conf_thres, iou_thres
    )
    onnx_dets = decode_detections(
        onnx_np, scale, pad_left, pad_top, orig_w, orig_h, conf_thres, iou_thres
    )

    return {
        "pt_ms": pt_ms,
        "pt_fps": 1000.0 / max(pt_ms, 1e-6),
        "onnx_ms": onnx_ms,
        "onnx_fps": 1000.0 / max(onnx_ms, 1e-6),
        "speedup": pt_ms / max(onnx_ms, 1e-6),
        "latency_drop_pct": (pt_ms - onnx_ms) / max(pt_ms, 1e-6) * 100.0,
        "max_diff": max_diff,
        "pt_dets": pt_dets,
        "onnx_dets": onnx_dets,
        "pt_device": pt_device.upper(),
    }


# ==============================================================================
# 5. 现代科研/智慧交通工程风 UI 样式注入
# ==============================================================================
CUSTOM_CSS = """
<style>
/* 全局字体与柔和浅灰蓝工程画布 */
html, body, [class*="css"] {
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.stApp {
    background: linear-gradient(180deg, #F3F6FB 0%, #EDF2F8 100%);
    color: #0F172A;
}
.block-container {
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}

/* 左侧精致控制面板 */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem;
}

/* 顶部科技感渐变 Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0B192C 0%, #16325B 52%, #0284C7 100%);
    border-radius: 18px;
    padding: 26px 32px;
    color: #FFFFFF;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
}
.hero-banner::after {
    content: "";
    position: absolute;
    right: -60px;
    top: -60px;
    width: 240px;
    height: 240px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.28) 0%, rgba(56, 189, 248, 0) 70%);
    pointer-events: none;
}
.hero-title {
    font-size: 1.72rem;
    font-weight: 800;
    letter-spacing: 0.3px;
    margin: 0 0 8px 0;
    color: #FFFFFF;
}
.hero-sub {
    font-size: 0.96rem;
    color: rgba(241, 245, 249, 0.90);
    margin: 0 0 14px 0;
    line-height: 1.5;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.26);
    color: #F8FAFC;
    backdrop-filter: blur(6px);
}
.hero-badge.accent {
    background: rgba(14, 165, 233, 0.35);
    border-color: rgba(125, 211, 252, 0.65);
    color: #FFFFFF;
}

/* 顶部 4 张精致 KPI 指标卡片 */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.045);
    border-top: 3px solid #0EA5E9;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08);
}
.kpi-card.amber { border-top-color: #F59E0B; }
.kpi-card.purple { border-top-color: #8B5CF6; }
.kpi-card.emerald { border-top-color: #10B981; }
.kpi-label {
    font-size: 0.80rem;
    font-weight: 600;
    color: #64748B;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.45rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.25;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #475569;
    margin-top: 6px;
}

/* 内容卡片容器 */
.panel-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    margin-bottom: 16px;
}
.panel-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

/* 病害彩色标签徽章 */
.defect-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px 4px 3px 0;
}
.defect-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}

/* 风险等级胶囊 */
.risk-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}
.risk-good { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.risk-low  { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
.risk-mid  { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.risk-high { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }

/* 侧边栏状态小卡片 */
.status-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px 14px;
    font-size: 0.82rem;
    line-height: 1.65;
    color: #334155;
}
.status-card strong { color: #0F172A; }

/* 精修 Tabs 样式 */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #FFFFFF;
    padding: 6px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 18px;
    font-weight: 600;
    color: #475569;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%) !important;
    color: #FFFFFF !important;
}

/* 测速卡片 */
.bench-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.045);
}
.bench-highlight {
    background: linear-gradient(135deg, #ECFDF5 0%, #F0F9FF 100%);
    border: 1px solid #7DD3FC;
    border-radius: 14px;
    padding: 18px 22px;
}

/* 高对比度按钮与下载按钮规范（覆盖 primary / secondary / download，杜绝浅底浅字或深底暗字） */
div[data-testid="stButton"] > button,
div[data-testid="stDownloadButton"] > button,
div[data-testid="stFileUploader"] button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.15s ease !important;
}
div[data-testid="stButton"] > button[kind="primary"],
div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"],
div[data-testid="stDownloadButton"] > button[kind="primary"],
div[data-testid="stDownloadButton"] > button[data-testid="stBaseButton-primary"] {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #2563EB !important;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.22);
}
div[data-testid="stButton"] > button[kind="primary"]:hover:not(:disabled),
div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
div[data-testid="stDownloadButton"] > button[kind="primary"]:hover:not(:disabled),
div[data-testid="stDownloadButton"] > button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
    background-color: #1D4ED8 !important;
    border-color: #1D4ED8 !important;
    color: #FFFFFF !important;
}
div[data-testid="stButton"] > button[kind="secondary"],
div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"],
div[data-testid="stDownloadButton"] > button[kind="secondary"],
div[data-testid="stDownloadButton"] > button[data-testid="stBaseButton-secondary"],
div[data-testid="stFileUploader"] button {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
}
div[data-testid="stButton"] > button[kind="secondary"]:hover:not(:disabled),
div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
div[data-testid="stDownloadButton"] > button[kind="secondary"]:hover:not(:disabled),
div[data-testid="stDownloadButton"] > button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
div[data-testid="stFileUploader"] button:hover:not(:disabled) {
    background-color: #EFF6FF !important;
    border-color: #2563EB !important;
    color: #1D4ED8 !important;
}
div[data-testid="stButton"] > button:disabled,
div[data-testid="stDownloadButton"] > button:disabled {
    background-color: #F1F5F9 !important;
    color: #94A3B8 !important;
    border: 1px solid #E2E8F0 !important;
    opacity: 1 !important;
    cursor: not-allowed !important;
}
div[data-testid="stButton"] > button *,
div[data-testid="stDownloadButton"] > button *,
div[data-testid="stFileUploader"] button * {
    color: inherit !important;
}
</style>
"""


def render_kpi_cards(
    det_count_text: str,
    risk_html: str,
    engine_short: str,
    speed_text: str,
    top_defect_text: str,
    top_conf_text: str,
    ledger_total: int,
) -> None:
    """渲染顶部 4 张统一风格 KPI 卡片。"""
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">本次检出病害数</div>
                <div class="kpi-value">{det_count_text}</div>
                <div class="kpi-sub">{risk_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card amber">
                <div class="kpi-label">当前推理引擎 & 耗时</div>
                <div class="kpi-value">{speed_text}</div>
                <div class="kpi-sub">{engine_short}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card purple">
                <div class="kpi-label">最高置信度病害</div>
                <div class="kpi-value">{top_defect_text}</div>
                <div class="kpi-sub">{top_conf_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card emerald">
                <div class="kpi-label">V2 独立台账累计记录</div>
                <div class="kpi-value">{ledger_total} 条</div>
                <div class="kpi-sub">存储于 v2/road_v2.db</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_defect_legend_html() -> str:
    """生成四类病害统一配色徽章 HTML。"""
    pills = []
    for en_name in CLASS_NAMES:
        m = CLASS_META[en_name]
        pills.append(
            f'<span class="defect-pill" style="background:{m["bg"]};color:{m["hex"]};border:1px solid {m["border"]};">'
            f'<span class="defect-dot" style="background:{m["hex"]};"></span>'
            f'{m["cn"]} ({m["short"]})</span>'
        )
    return "".join(pills)


# ==============================================================================
# 6. 主应用入口
# ==============================================================================
def main() -> None:
    st.set_page_config(
        page_title="道路路面病害智能检测系统 V2.0",
        page_icon="🛣️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_v2_db()

    # 会话状态初始化：保存最近一次检测结果与已自动入库指纹，防止滑块/切换 Tab 重复入库
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "saved_fingerprints" not in st.session_state:
        st.session_state["saved_fingerprints"] = set()
    if "last_img_bgr" not in st.session_state:
        st.session_state["last_img_bgr"] = None
    if "last_img_name" not in st.session_state:
        st.session_state["last_img_name"] = None

    # --------------------------------------------------------------------------
    # 左侧控制面板
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🎛️ 检测引擎与参数控制台")

        # 自动检测当前 Python 解释器的依赖可用性：若缺 onnxruntime 则自动回退 PyTorch，避免误用环境直接报错
        onnx_ready = (ort is not None) and ONNX_PATH.exists()
        pt_ready = HAS_TORCH and PT_PATH.exists()
        default_engine_idx = 0 if (onnx_ready or not pt_ready) else 1

        selected_engine = st.radio(
            "选择推理引擎",
            options=[ENGINE_ONNX, ENGINE_PT],
            index=default_engine_idx,
            help="默认采用 ONNX Runtime 纯 CPU 极速引擎，无独显笔记本亦可流畅运行。",
        )

        if ort is None:
            st.warning(
                "当前 Python 解释器未检测到 `onnxruntime`，已优先提供 PyTorch 引擎。"
                "若已安装环境，建议使用 `python -m streamlit run v2/app_v2.py` 启动以启用 ONNX 1.63× 极速模式。"
            )
        elif not HAS_TORCH:
            st.info(
                "当前环境为轻量 ONNX 模式（未安装 PyTorch），ONNX 极速检测引擎可正常使用。"
            )

        st.markdown("#### 检测阈值配置")
        conf_thres = st.slider("置信度阈值 (Confidence)", 0.10, 0.90, 0.35, 0.05)
        iou_thres = st.slider("非极大值抑制阈值 (NMS IoU)", 0.10, 0.90, 0.45, 0.05)

        with st.expander("🎨 视觉标注微调", expanded=False):
            line_width = st.slider("检测框线宽 (px)", 1, 5, 2, 1)
            font_scale = st.slider("标签字号比例", 0.40, 1.00, 0.55, 0.05)

        # 模型与设备状态小卡片
        is_onnx = selected_engine == ENGINE_ONNX
        weight_path = ONNX_PATH if is_onnx else PT_PATH
        weight_ok = weight_path.exists()
        weight_mb = weight_path.stat().st_size / (1024 * 1024) if weight_ok else 0.0
        ort_ver = getattr(ort, "__version__", "未安装") if ort is not None else "未安装"
        torch_ver = getattr(torch, "__version__", "未安装") if HAS_TORCH else "未安装"
        device_label = (
            f"ONNX CPU ({ort_ver})"
            if is_onnx
            else (f"PyTorch CUDA ({torch.cuda.get_device_name(0)})" if HAS_CUDA else f"PyTorch CPU ({torch_ver})")
        )

        st.markdown("#### 🛰️ 运行状态")
        st.markdown(
            f"""
            <div class="status-card">
                <div><strong>当前权重：</strong>{weight_path.name} ({weight_mb:.2f} MB)</div>
                <div><strong>权重状态：</strong>{'✅ 已就绪' if weight_ok else '❌ 未找到权重文件'}</div>
                <div><strong>推理设备：</strong>{device_label}</div>
                <div><strong>运行依赖：</strong>ORT {ort_ver} · Torch {torch_ver}</div>
                <div><strong>输入规格：</strong>640×640 标准 Letterbox</div>
                <div><strong>独立台账：</strong>v2/road_v2.db</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### 🏷️ 支持病害类别")
        st.markdown(render_defect_legend_html(), unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # 顶部渐变科技感 Banner
    # --------------------------------------------------------------------------
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🛣️ 复杂场景道路路面病害智能检测系统 V2.0</div>
            <div class="hero-sub">
                集成双池化坐标注意力（DualPool-CoordAtt）、宽高解耦 EIoU 回归优化与静态 ONNX CPU 加速推理，
                实现细薄横向裂缝高精检出、实时性能对比、独立养护台账与科研证据一体化展示。
            </div>
            <div class="badge-row">
                <span class="hero-badge accent">V2.0 Champion</span>
                <span class="hero-badge">DualPool-CoordAtt + EIoU</span>
                <span class="hero-badge">ONNX CPU 1.63× 提速</span>
                <span class="hero-badge">Lateral mAP50 +2.80%</span>
                <span class="hero-badge">640×640 Standard Letterbox</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 预留顶部 KPI 卡片占位容器，待 Tab 1 完成本次推理并入库后再统一刷新最新数字
    kpi_placeholder = st.empty()

    # --------------------------------------------------------------------------
    # 四个实用且适合向导师演示的 Tab 页面
    # --------------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎯 智能病害检测",
            "⚡ PyTorch vs ONNX 实时测速对比",
            "📋 独立巡检台账（v2/road_v2.db）",
            "📊 V2.0 算法改进与科研证据展板",
        ]
    )

    # === Tab 1：智能病害检测 ===
    with tab1:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">上传道路巡检照片进行实时智能识别</div>'
            '<div style="color:#475569;font-size:0.88rem;">支持 JPG / JPEG / PNG 格式；每次新检测会自动沉淀至独立台账 <code>v2/road_v2.db</code>，支持调整左侧引擎与阈值实时重算。</div></div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "选择或拖拽路面照片",
            type=["jpg", "jpeg", "png"],
            key="v2_single_uploader",
            label_visibility="collapsed",
        )

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            img_rgb = np.array(pil_img)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            st.session_state["last_img_bgr"] = img_bgr
            st.session_state["last_img_name"] = uploaded.name

            # 根据所选引擎执行推理
            try:
                if selected_engine == ENGINE_ONNX:
                    if not ONNX_PATH.exists():
                        st.error(f"未找到 ONNX 权重文件：{ONNX_PATH}")
                        st.stop()
                    dets, cost_ms, _ = infer_onnx(img_bgr, conf_thres, iou_thres)
                    engine_short = "ONNX Runtime (CPU)"
                else:
                    if not HAS_TORCH:
                        st.warning(
                            f"当前环境未安装 PyTorch/Ultralytics，请切换至左侧 ONNX 极速引擎，或执行 `pip install -r requirements.txt`。\n\n详情：{TORCH_IMPORT_ERR}"
                        )
                        st.stop()
                    if not PT_PATH.exists():
                        st.error(f"未找到 PyTorch 权重文件：{PT_PATH}")
                        st.stop()
                    pt_dev = "cuda:0" if HAS_CUDA else "cpu"
                    dets, cost_ms, _ = infer_pytorch(
                        img_bgr, conf_thres, iou_thres, device_str=pt_dev
                    )
                    engine_short = f"PyTorch ({'CUDA' if HAS_CUDA else 'CPU'})"
            except Exception as exc:
                st.error(f"模型推理失败：{exc}")
                st.stop()

            # 自动写入独立台账（同一图+同一引擎+同一阈值去重，避免切换 Tab 重复入库）
            img_md5 = hashlib.md5(raw_bytes).hexdigest()[:12]
            fp_key = f"{img_md5}|{engine_short}|{conf_thres:.2f}|{iou_thres:.2f}"
            if fp_key not in st.session_state["saved_fingerprints"]:
                save_v2_record(
                    uploaded.name, selected_engine, conf_thres, iou_thres, dets, cost_ms
                )
                st.session_state["saved_fingerprints"].add(fp_key)

            annotated_rgb = draw_detections(
                img_bgr, dets, line_width=line_width, font_scale=font_scale
            )
            st.session_state["last_result"] = {
                "filename": uploaded.name,
                "engine_short": engine_short,
                "cost_ms": cost_ms,
                "dets": dets,
            }

            # 左右双卡片对比展示
            col_left, col_right = st.columns(2, gap="medium")
            with col_left:
                st.markdown(
                    '<div class="panel-card"><div class="panel-title"><span>📷 原始路面图像</span>'
                    f'<span style="font-size:0.80rem;color:#64748B;">{pil_img.width} × {pil_img.height} px</span></div></div>',
                    unsafe_allow_html=True,
                )
                st.image(pil_img, width="stretch")

            with col_right:
                fps_now = 1000.0 / max(cost_ms, 1e-6)
                st.markdown(
                    '<div class="panel-card"><div class="panel-title"><span>✨ V2.0 智能标注结果</span>'
                    f'<span style="font-size:0.80rem;color:#0284C7;font-weight:700;">{engine_short} · {cost_ms:.1f} ms ({fps_now:.1f} FPS)</span></div></div>',
                    unsafe_allow_html=True,
                )
                st.image(annotated_rgb, width="stretch")

            # 下方结构化病害明细表 + 导出按钮
            st.markdown("#### 📑 病害检出明细表")
            if dets:
                df_det = pd.DataFrame(
                    [
                        {
                            "序号": idx,
                            "病害类别（中文）": d["cn_name"],
                            "类别（英文）": d["en_name"],
                            "置信度": d["conf"],
                            "边框坐标 [X1, Y1, X2, Y2]": f"[{d['x1']}, {d['y1']}, {d['x2']}, {d['y2']}]",
                            "尺寸 (W×H px)": f"{d['width_px']} × {d['height_px']}",
                            "面积占比 (%)": d["area_pct"],
                        }
                        for idx, d in enumerate(dets, 1)
                    ]
                )
                st.dataframe(df_det, width="stretch", hide_index=True)
            else:
                df_det = pd.DataFrame()
                st.info("当前阈值下未检出明显路面病害，可在左侧适当调低置信度阈值后重新观察。")

            buf_png = io.BytesIO()
            Image.fromarray(annotated_rgb).save(buf_png, format="PNG")
            dl_c1, dl_c2, _ = st.columns([1.2, 1.2, 2.6])
            with dl_c1:
                st.download_button(
                    "⬇️ 下载标注结果图 (.png)",
                    data=buf_png.getvalue(),
                    file_name=f"v2_annotated_{Path(uploaded.name).stem}.png",
                    mime="image/png",
                    type="primary",
                    width="stretch",
                )
            with dl_c2:
                if not df_det.empty:
                    st.download_button(
                        "⬇️ 导出本次检出明细 (.csv)",
                        data=df_det.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"v2_details_{Path(uploaded.name).stem}.csv",
                        mime="text/csv",
                        width="stretch",
                    )
        else:
            st.info(
                "👆 请上传一张道路路面照片（JPG / JPEG / PNG）开始 V2.0 智能检测；上传后即可同步在 Tab 2 中开展 PyTorch vs ONNX 实时测速对比。"
            )

    # === Tab 2：PyTorch vs ONNX 实时测速对比 ===
    with tab2:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">⚡ 同图同输入标准 Letterbox 双引擎实测基准</div>
                <div style="color:#475569;font-size:0.88rem;">
                    使用完全一致的 640×640 标准 Letterbox 预处理与 NMS 解码，先执行热身再连续计时多次，
                    真实量化 <code>weights/road_v2_champion.onnx</code> 相对 <code>weights/v2_champion_best.pt</code> 的加速比与数值对齐误差。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        bench_img_bgr = st.session_state.get("last_img_bgr")
        bench_img_name = st.session_state.get("last_img_name")

        if bench_img_bgr is None:
            alt_file = st.file_uploader(
                "请上传一张道路测试图（若已在 Tab 1 上传则自动复用）",
                type=["jpg", "jpeg", "png"],
                key="v2_bench_uploader",
            )
            if alt_file is not None:
                alt_pil = Image.open(io.BytesIO(alt_file.getvalue())).convert("RGB")
                bench_img_bgr = cv2.cvtColor(np.array(alt_pil), cv2.COLOR_RGB2BGR)
                bench_img_name = alt_file.name
                st.session_state["last_img_bgr"] = bench_img_bgr
                st.session_state["last_img_name"] = bench_img_name

        if bench_img_bgr is not None:
            b_c1, b_c2, b_c3 = st.columns([1.2, 1.2, 1.6])
            with b_c1:
                warmup_n = st.number_input("热身次数 (Warmup)", min_value=1, max_value=10, value=3, step=1)
            with b_c2:
                runs_n = st.number_input("正式计时次数 (Runs)", min_value=5, max_value=50, value=15, step=5)
            with b_c3:
                pt_dev_opts = ["cpu"] + (["cuda:0"] if HAS_CUDA else [])
                pt_bench_dev = st.selectbox(
                    "PyTorch 对照设备（默认 CPU 公平对照）",
                    options=pt_dev_opts,
                    format_func=lambda x: "CPU（推荐·与 ONNX CPU 公平对照）" if x == "cpu" else "CUDA GPU",
                )

            st.caption(f"当前待测图片：`{bench_img_name}`（尺寸 {bench_img_bgr.shape[1]}×{bench_img_bgr.shape[0]}）")

            if st.button("🚀 一键启动 PyTorch vs ONNX 实时测速对比", type="primary"):
                if not HAS_TORCH or ort is None:
                    st.error("实时双引擎对比需要同时安装 torch/ultralytics 与 onnxruntime。")
                elif not PT_PATH.exists() or not ONNX_PATH.exists():
                    st.error("请确认 weights/v2_champion_best.pt 与 weights/road_v2_champion.onnx 均存在。")
                else:
                    with st.spinner(f"正在热身 {warmup_n} 次并连续测速 {runs_n} 次，请稍候..."):
                        bm = benchmark_dual_engines(
                            bench_img_bgr,
                            conf_thres=conf_thres,
                            iou_thres=iou_thres,
                            warmup=int(warmup_n),
                            runs=int(runs_n),
                            pt_device=pt_bench_dev,
                        )
                    st.session_state["last_benchmark"] = bm

            bm = st.session_state.get("last_benchmark")
            if bm is not None:
                m1, m2, m3 = st.columns(3, gap="medium")
                with m1:
                    st.markdown(
                        f"""
                        <div class="bench-box">
                            <div class="kpi-label">PyTorch 冠军引擎 ({bm['pt_device']})</div>
                            <div class="kpi-value">{bm['pt_ms']:.2f} ms</div>
                            <div class="kpi-sub">吞吐量：<strong>{bm['pt_fps']:.1f} FPS</strong> · 检出 {len(bm['pt_dets'])} 处</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with m2:
                    st.markdown(
                        f"""
                        <div class="bench-box">
                            <div class="kpi-label">ONNX Runtime 引擎 (CPU)</div>
                            <div class="kpi-value" style="color:#0284C7;">{bm['onnx_ms']:.2f} ms</div>
                            <div class="kpi-sub">吞吐量：<strong>{bm['onnx_fps']:.1f} FPS</strong> · 检出 {len(bm['onnx_dets'])} 处</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with m3:
                    drop_sign = "降低" if bm["latency_drop_pct"] >= 0 else "增加"
                    st.markdown(
                        f"""
                        <div class="bench-highlight">
                            <div class="kpi-label">实测加速比 & 精度对齐</div>
                            <div class="kpi-value" style="color:#047857;">{bm['speedup']:.2f}×</div>
                            <div class="kpi-sub">延迟{drop_sign} <strong>{abs(bm['latency_drop_pct']):.1f}%</strong> · 最大数值误差 <code>{bm['max_diff']:.6f}</code></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown("#### 🔍 双引擎检出一致性核验")
                pt_summary = [(f"{d['cn_name']} ({d['short_name']})", round(d["conf"], 3)) for d in bm["pt_dets"]]
                onnx_summary = [(f"{d['cn_name']} ({d['short_name']})", round(d["conf"], 3)) for d in bm["onnx_dets"]]
                is_exact_match = pt_summary == onnx_summary
                if is_exact_match:
                    st.success(f"✅ 精度零漂移：PyTorch 与 ONNX 检出结果（类别与小数点后 3 位置信度）完全一致！共检出 {len(onnx_summary)} 处。")
                else:
                    st.info("双方存在极微弱浮点边界差异，详细检出对照如下：")

                cmp_df = pd.DataFrame(
                    [
                        {
                            "对比维度": "PyTorch Champion (.pt)",
                            "运行设备": bm["pt_device"],
                            "单图均值耗时 (ms)": round(bm["pt_ms"], 2),
                            "帧率 (FPS)": round(bm["pt_fps"], 1),
                            "检出数": len(bm["pt_dets"]),
                            "检出摘要": ", ".join(f"{n}:{s:.3f}" for n, s in pt_summary) or "无检出",
                        },
                        {
                            "对比维度": "ONNX Runtime (.onnx)",
                            "运行设备": "CPU",
                            "单图均值耗时 (ms)": round(bm["onnx_ms"], 2),
                            "帧率 (FPS)": round(bm["onnx_fps"], 1),
                            "检出数": len(bm["onnx_dets"]),
                            "检出摘要": ", ".join(f"{n}:{s:.3f}" for n, s in onnx_summary) or "无检出",
                        },
                    ]
                )
                st.dataframe(cmp_df, width="stretch", hide_index=True)

    # === Tab 3：独立巡检台账（v2/road_v2.db） ===
    with tab3:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">📋 V2.0 独立道路巡检台账（SQLite3 · <code>v2/road_v2.db</code>）</div>
                <div style="color:#475569;font-size:0.88rem;">
                    独立于 V1.0 数据库运行，自动沉淀单图检测记录，支持按病害类型筛选、四类病害统计分布可视化与一键导出 CSV 报表。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2 = st.columns([1.2, 2.2])
        with f1:
            defect_opt = st.selectbox(
                "按病害类别筛选",
                options=["全部", "龟裂", "横向裂缝", "纵向裂缝", "坑槽"],
            )
        with f2:
            search_kw = st.text_input("按图像文件名搜索", placeholder="输入图片文件名关键词，例如 AC_2570")

        rows = query_v2_records(defect_filter=defect_opt, keyword=search_kw)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("筛选命中记录", f"{len(rows)} 条")
        s2.metric("累计检出病害", f"{sum(r['total_count'] for r in rows)} 处")
        s3.metric("累计横向裂缝", f"{sum(r['lateral_cnt'] for r in rows)} 处")
        s4.metric("高风险路段记录", f"{sum(1 for r in rows if '高风险' in r['risk_level'])} 条")

        if rows:
            # 四类病害统计柱状图
            chart_df = pd.DataFrame(
                {
                    "检出数量": [
                        sum(r["alligator_cnt"] for r in rows),
                        sum(r["lateral_cnt"] for r in rows),
                        sum(r["longitudinal_cnt"] for r in rows),
                        sum(r["pothole_cnt"] for r in rows),
                    ]
                },
                index=["龟裂 (Alligator)", "横向裂缝 (Lateral)", "纵向裂缝 (Longitudinal)", "坑槽 (Pothole)"],
            )
            st.markdown("#### 📊 四类病害累计分布")
            st.bar_chart(chart_df, height=240, color="#0284C7")

            df_hist = pd.DataFrame(rows)[
                [
                    "id",
                    "created_at",
                    "filename",
                    "engine",
                    "total_count",
                    "alligator_cnt",
                    "lateral_cnt",
                    "longitudinal_cnt",
                    "pothole_cnt",
                    "top_defect",
                    "top_conf",
                    "cost_ms",
                    "risk_level",
                ]
            ].rename(
                columns={
                    "id": "编号",
                    "created_at": "检测时间",
                    "filename": "图像文件",
                    "engine": "推理引擎",
                    "total_count": "总数",
                    "alligator_cnt": "龟裂",
                    "lateral_cnt": "横向裂缝",
                    "longitudinal_cnt": "纵向裂缝",
                    "pothole_cnt": "坑槽",
                    "top_defect": "最高分病害",
                    "top_conf": "最高置信度",
                    "cost_ms": "耗时(ms)",
                    "risk_level": "风险评估",
                }
            )
            st.markdown("#### 🗂️ 历史巡检明细")
            st.dataframe(df_hist, width="stretch", hide_index=True)

            act1, act2 = st.columns([1.4, 2.6])
            with act1:
                st.download_button(
                    "⬇️ 一键导出台账 (.csv)",
                    data=df_hist.to_csv(index=False).encode("utf-8-sig"),
                    file_name="road_v2_inspection_ledger.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )
            with act2:
                with st.expander("🗑️ 清空台账（需二次确认）"):
                    confirm_clear = st.checkbox(
                        "我确认清空 v2/road_v2.db 中的全部历史巡检记录（不可恢复）",
                        key="v2_confirm_clear_cb",
                    )
                    if st.button(
                        "确认清空 V2 台账",
                        disabled=not confirm_clear,
                        type="secondary",
                    ):
                        clear_v2_records()
                        st.session_state["saved_fingerprints"].clear()
                        st.success("已清空独立台账 v2/road_v2.db。")
                        st.rerun()
        else:
            st.info("当前 V2 独立台账暂无匹配记录。请先在「🎯 智能病害检测」中上传路面图片完成检测。")

    # === Tab 4：V2.0 算法改进与科研证据展板 ===
    with tab4:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">🧠 从 V1.0 到 V2.0：数据诊断驱动的闭环算法升级</div>
                <div style="color:#334155;font-size:0.90rem;line-height:1.75;">
                    基于开源道路病害数据集（<strong>2,657 训练图 / 664 完整验证图 / 4 类病害</strong>）的细粒度错误体检发现：
                    <strong>99.7%</strong> 背景误报发生在路面内部（<code>y ≥ 0.59</code>），且横向裂缝高度中位数仅 <strong>15.5 px</strong>（占图高 2.4%、宽 122.5 px、长宽比 7.29）。
                    针对 V1.0 中纯均值池化稀释细信号与 WIoU v3 共享均值降权/弱化纵向定位的问题，V2.0 提出三大协同改进：
                    <strong>① DualPoolCoordAtt 双路坐标池化（mean + amax，瓶颈通道提升至 16）</strong>、
                    <strong>② 宽高解耦 EIoU 边界框损失</strong>、
                    <strong>③ 显式 L22 → L25 Detect 预训练权重迁移</strong>。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2x2 消融实验表（严格使用已核验真实实验数据）
        st.markdown("#### 1️⃣ 2×2 控制变量消融实验对比（`seed = 0`，664 张完整验证集，`imgsz = 640`）")
        ablation_df = pd.DataFrame(
            [
                {
                    "模型配置": "Baseline（原版 YOLOv8n + CIoU）",
                    "DualPoolCoordAtt": "—",
                    "EIoU": "—",
                    "P": "0.6592",
                    "R": "0.6288",
                    "mAP50": "0.6508",
                    "mAP50-95": "0.3063",
                    "Lateral mAP50": "0.5829",
                    "GFLOPs": "8.6",
                },
                {
                    "模型配置": "+DualPoolCoordAtt（v2_exp2）",
                    "DualPoolCoordAtt": "✓",
                    "EIoU": "—",
                    "P": "0.6929",
                    "R": "0.6431",
                    "mAP50": "0.6648",
                    "mAP50-95": "0.3121",
                    "Lateral mAP50": "0.5457",
                    "GFLOPs": "8.7",
                },
                {
                    "模型配置": "+EIoU（v2_exp4）",
                    "DualPoolCoordAtt": "—",
                    "EIoU": "✓",
                    "P": "0.6319",
                    "R": "0.6124",
                    "mAP50": "0.6399",
                    "mAP50-95": "0.3009",
                    "Lateral mAP50": "0.5298",
                    "GFLOPs": "8.6",
                },
                {
                    "模型配置": "🏆 +DualPoolCoordAtt + EIoU（v2_exp3，V2 冠军）",
                    "DualPoolCoordAtt": "✓",
                    "EIoU": "✓",
                    "P": "0.6853",
                    "R": "0.6468",
                    "mAP50": "0.6728 (+2.20%)",
                    "mAP50-95": "0.3208 (+1.45%)",
                    "Lateral mAP50": "0.6109 (+2.80%)",
                    "GFLOPs": "8.7",
                },
            ]
        )
        st.dataframe(ablation_df, width="stretch", hide_index=True)
        st.caption(
            "注：本 2×2 消融表在统一随机种子 seed=0 下严格控制变量测得（v2_exp2 与 v2_exp3 均启用 L22→L25 Detect 权重迁移）。"
            "单加 DualPoolCoordAtt（v2_exp2）虽推高总体 mAP50 至 0.6648，但 CIoU 对宽高比 7.29 的细薄横裂仍存在宽高耦合掣肘，致横裂暂降至 0.5457；"
            "仅换 EIoU（v2_exp4）在特征未被增强时施加更严苛高度惩罚，致横裂降至 0.5298；"
            "两者协同合体（v2_exp3）实现 1+1>2 跃升（总体 0.6728、横裂 0.6109），全面反超 V1 exp4_ca_wiou（0.6599 / 0.5742）。"
        )

        # 3 组配对随机种子对比 + ONNX 加速基准并排展示
        col_seed, col_onnx = st.columns([1.35, 1.0], gap="medium")
        with col_seed:
            st.markdown("#### 2️⃣ 3 组配对随机种子复现（`seed = 0, 1, 42`）")
            seed_df = pd.DataFrame(
                [
                    {
                        "方案": "老基线 Baseline（3 种子均值 ± 标准差）",
                        "ALL mAP50": "0.6513 ± 0.0005",
                        "ALL mAP50-95": "0.3089 ± 0.0025",
                        "Lateral mAP50": "0.5628 ± 0.0189",
                        "Lateral mAP50-95": "0.2241 ± 0.0136",
                    },
                    {
                        "方案": "V2 冠军（3 种子均值 ± 标准差）",
                        "ALL mAP50": "0.6557 ± 0.0149",
                        "ALL mAP50-95": "0.3109 ± 0.0086",
                        "Lateral mAP50": "0.5834 ± 0.0239",
                        "Lateral mAP50-95": "0.2353 ± 0.0089",
                    },
                    {
                        "方案": "3 场配对平均净涨（V2 − 基线）",
                        "ALL mAP50": "+0.44%",
                        "ALL mAP50-95": "+0.20%",
                        "Lateral mAP50": "+2.06%",
                        "Lateral mAP50-95": "+1.12%",
                    },
                ]
            )
            st.dataframe(seed_df, width="stretch", hide_index=True)
            st.caption(
                "说明（样本标准差 ddof=1）：seed=0 单次提升（+2.20%）偏乐观，3 种子均值上总体 mAP50 呈小幅正向收益（+0.44%，位于跨种子随机波动范围内），"
                "核心稳定增益精准落在极细长横向裂缝上（Lateral mAP50 +2.06%、Lateral mAP50-95 +1.12%）。"
            )

        with col_onnx:
            st.markdown("#### 3️⃣ ONNX CPU 加速基准（实测）")
            st.markdown(
                """
                <div class="bench-highlight" style="height: 158px;">
                    <div style="font-size:0.86rem;color:#334155;line-height:1.85;">
                        <div><strong>模型规格：</strong><code>road_v2_champion.onnx</code>（12.14 MB，opset 12）</div>
                        <div><strong>精度对齐：</strong>最大数值误差 <code>0.002411</code>，检出小数点后 3 位完全一致</div>
                        <div><strong>CPU 耗时：</strong>PyTorch <code>55.47 ms (18.0 FPS)</code> → ONNX <code>34.03 ms (29.4 FPS)</code></div>
                        <div><strong>综合提速：</strong><strong style="color:#047857;font-size:1.05rem;">1.63× 加速（延迟降低 38.7%）</strong></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 三张高清科研成果可视化图
        st.markdown("#### 4️⃣ 高清可解释性与部署验收视觉证据")
        gallery_items = [
            (
                ASSETS_DIR / "gradcam_compare_5.jpg",
                "Grad-CAM 证据一：远距极细横向裂缝 + 黑色轮胎印干扰",
                "V1 Baseline 与 V1 exp4 均彻底漏检；V2 冠军上半部建筑、电线与树叶呈 100% 均匀冷蓝零穿帮，核心热力精准锁定细横裂并以 0.65 高置信度唯一检出。",
            ),
            (
                ASSETS_DIR / "gradcam_compare_3.jpg",
                "Grad-CAM 证据二：贴底边缘细薄横裂 + 复杂围挡树影背景",
                "V1 exp4 漏检且背景大面积发散；V2 冠军显著净化铁皮围挡与树冠干扰，以全场最高置信度 0.50（高于 Baseline 的 0.47）紧贴真值框命中。",
            ),
            (
                ASSETS_DIR / "champion_onnx_result.jpg",
                "部署验收图：V2 冠军 ONNX 标准 Letterbox 纯 CPU 单图推理",
                "静态 640×640 ONNX 模型在纯 CPU 下完成等比 Letterbox 预处理与精确坐标还原，检出结果与 PyTorch 小数点后 3 位完全对齐。",
            ),
        ]

        g_col1, g_col2 = st.columns(2, gap="medium")
        for idx, (img_path, title_txt, desc_txt) in enumerate(gallery_items[:2]):
            target_col = g_col1 if idx == 0 else g_col2
            with target_col:
                st.markdown(
                    f'<div class="panel-card"><div class="panel-title">{title_txt}</div>'
                    f'<div style="color:#475569;font-size:0.84rem;line-height:1.6;">{desc_txt}</div></div>',
                    unsafe_allow_html=True,
                )
                if img_path.exists():
                    st.image(str(img_path), width="stretch")
                else:
                    st.warning(f"未找到展示图片：{img_path.name}")

        img3_path, title3_txt, desc3_txt = gallery_items[2]
        st.markdown(
            f'<div class="panel-card"><div class="panel-title">{title3_txt}</div>'
            f'<div style="color:#475569;font-size:0.84rem;line-height:1.6;">{desc3_txt}</div></div>',
            unsafe_allow_html=True,
        )
        if img3_path.exists():
            c_l, c_mid, c_r = st.columns([0.15, 0.70, 0.15])
            with c_mid:
                st.image(str(img3_path), width="stretch")
        else:
            st.warning(f"未找到展示图片：{img3_path.name}")

    # --------------------------------------------------------------------------
    # 回填顶部 4 张 KPI 卡片（保证包含本次刚刚写入的最新台账计数与推理耗时）
    # --------------------------------------------------------------------------
    last_res = st.session_state.get("last_result")
    total_ledger_cnt = count_v2_records()

    if last_res is not None:
        dets_now = last_res["dets"]
        risk_txt, risk_cls = evaluate_risk(dets_now)
        risk_html = f'<span class="risk-pill risk-{risk_cls}">{risk_txt}</span>'
        det_count_text = f"{len(dets_now)} 处"
        ms_now = last_res["cost_ms"]
        speed_text = f"{ms_now:.1f} ms / {1000.0 / max(ms_now, 1e-6):.1f} FPS"
        engine_label_kpi = last_res["engine_short"]
        if dets_now:
            top_d = dets_now[0]
            top_defect_text = f"{top_d['cn_name']}"
            top_conf_text = f"{top_d['short_name']} · 置信度 {top_d['conf']:.3f}"
        else:
            top_defect_text = "无检出"
            top_conf_text = "当前路面状态良好"
    else:
        det_count_text = "待检测"
        risk_html = '<span class="risk-pill risk-low">请在下方上传路面图片</span>'
        speed_text = "34.0 ms / 29.4 FPS" if selected_engine == ENGINE_ONNX else "55.5 ms / 18.0 FPS"
        engine_label_kpi = "ONNX 基准值（待实时推理）" if selected_engine == ENGINE_ONNX else "PyTorch CPU 基准值"
        top_defect_text = "4 类支持"
        top_conf_text = "龟裂 / 横裂 / 纵裂 / 坑槽"

    with kpi_placeholder.container():
        render_kpi_cards(
            det_count_text=det_count_text,
            risk_html=risk_html,
            engine_short=engine_label_kpi,
            speed_text=speed_text,
            top_defect_text=top_defect_text,
            top_conf_text=top_conf_text,
            ledger_total=total_ledger_cnt,
        )
        st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
