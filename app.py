import io
import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import ultralytics.nn.tasks as tasks
from ultralytics import YOLO
from custom_modules import CoordAtt
import db_manager as db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# 注册自定义注意力模块（兼容 V1 CoordAtt 与 V2 DualPoolCoordAtt 兜底权重）并初始化本地巡检数据库
tasks.CoordAtt = CoordAtt
try:
    from v2.modules_v2 import DualPoolCoordAtt
    tasks.DualPoolCoordAtt = DualPoolCoordAtt
except ImportError:
    pass
db.init_db()

FALLBACK_WEIGHT_PATH = os.path.join(BASE_DIR, "weights", "v2_champion_best.pt")
MODEL_PATHS = {
    "CA-WIoU 改进检测模型 (主引擎)": os.path.join(
        BASE_DIR, "runs/detect/exp4_ca_wiou/weights/best.pt"
    ),
    "标准基线检测模型 (对照引擎)": os.path.join(
        BASE_DIR, "runs/detect/baseline_v8n_fp32/weights/best.pt"
    ),
}
CN_NAMES = {
    "alligator cracking": "龟裂 (Alligator)",
    "lateral cracking": "横向裂缝 (Lateral)",
    "longitudinal cracking": "纵向裂缝 (Longitudinal)",
    "pothole": "坑槽 (Pothole)",
}

st.set_page_config(page_title="复杂场景道路路面病害智能检测系统 V1.0", layout="wide")


def resolve_model_path(preferred_path):
    """优先使用 V1 训练产物权重；若当前展示仓库不含 runs/ 目录，则优雅回退至内置 V2 冠军权重。"""
    if os.path.exists(preferred_path):
        return preferred_path, False
    if os.path.exists(FALLBACK_WEIGHT_PATH):
        return FALLBACK_WEIGHT_PATH, True
    raise FileNotFoundError(
        f"未找到指定权重 {preferred_path}，且内置兜底权重 {FALLBACK_WEIGHT_PATH} 不存在。"
    )


@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)


def run_detect(model, pil_img, conf, iou):
    img_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    res = model.predict(img_bgr, conf=conf, iou=iou, verbose=False)[0]
    cost_ms = (time.perf_counter() - t0) * 1000.0
    plotted_rgb = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)

    records = []
    for box in res.boxes:
        cls_id = int(box.cls[0])
        en_name = res.names[cls_id]
        score = float(box.conf[0])
        x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
        records.append({
            "病害类别": CN_NAMES.get(en_name, en_name),
            "置信度": round(score, 3),
            "X1": x1, "Y1": y1, "X2": x2, "Y2": y2,
        })
    return plotted_rgb, records, cost_ms


def risk_level(records):
    n = len(records)
    has_pothole = any("坑槽" in r["病害类别"] for r in records)
    if n == 0:
        return "良好（无明显病害）"
    if has_pothole or n >= 4:
        return "高风险（建议优先养护）"
    if n >= 2:
        return "中风险（建议计划修补）"
    return "低风险（建议持续关注）"


# === 顶部标题与侧边栏控制台 ===
st.title("复杂场景道路路面病害智能检测系统 V1.0")
st.caption("集成坐标注意力特征增强与动态边界框回归优化的道路路面病害检测与养护台账平台")

with st.sidebar:
    st.header("检测参数配置")
    selected_name = st.selectbox("选择检测引擎", list(MODEL_PATHS.keys()))
    conf_thres = st.slider("置信度阈值 (Confidence)", 0.10, 0.90, 0.35, 0.05)
    iou_thres = st.slider("非极大值抑制阈值 (IoU)", 0.10, 0.90, 0.45, 0.05)
    st.divider()
    st.info("支持识别 4 类道路病害：龟裂、横向裂缝、纵向裂缝、坑槽。")

resolved_path, is_fallback = resolve_model_path(MODEL_PATHS[selected_name])
if is_fallback:
    st.sidebar.info(
        "当前展示仓库未包含 V1 `runs/` 训练产物目录，已自动回退加载内置 V2 冠军权重 "
        "`weights/v2_champion_best.pt`。如需完整 V2.0 界面与 ONNX 加速，请运行 `python -m streamlit run v2/app_v2.py`。"
    )
active_model = load_model(resolved_path)

tab1, tab2, tab3, tab4 = st.tabs([
    "单图智能检测",
    "多图批量巡检",
    "双引擎效果对比",
    "历史巡检记录管理",
])

# === 模块 1：单图智能检测 ===
with tab1:
    file = st.file_uploader("上传单张路面照片（JPG / PNG）", type=["jpg", "jpeg", "png"], key="single")
    if file is not None:
        pil_img = Image.open(file)
        out_rgb, records, cost_ms = run_detect(active_model, pil_img, conf_thres, iou_thres)
        level_text = risk_level(records)

        c1, c2, c3 = st.columns(3)
        c1.metric("检出病害总数", f"{len(records)} 处")
        c2.metric("单图推理耗时", f"{cost_ms:.1f} ms")
        c3.metric("养护风险评估", level_text)

        col_l, col_r = st.columns(2)
        col_l.image(pil_img, caption="原始路面图像", width="stretch")
        col_r.image(out_rgb, caption=f"检测结果（{selected_name}）", width="stretch")

        if st.button("保存本次检测记录至台账数据库", type="primary", key="save_single"):
            db.save_record(file.name, selected_name, records, cost_ms, level_text)
            st.success(f"已将「{file.name}」的检测结果写入本地巡检数据库！")

        if records:
            df = pd.DataFrame(records)
            st.subheader("病害检出明细")
            st.dataframe(df, width="stretch")

            buf = io.BytesIO()
            Image.fromarray(out_rgb).save(buf, format="PNG")
            dl1, dl2 = st.columns(2)
            dl1.download_button("下载标注结果图 (.png)", buf.getvalue(), "detect_result.png", "image/png")
            dl2.download_button("导出检测报表 (.csv)", df.to_csv(index=False).encode("utf-8-sig"), "detect_report.csv", "text/csv")
        else:
            st.info("当前阈值下未检测到明显路面病害，可尝试调低左侧置信度阈值。")

# === 模块 2：多图批量巡检 ===
with tab2:
    files = st.file_uploader("一次上传多张路面照片进行批量巡检", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="batch")
    if files:
        all_rows = []
        batch_summary = []
        bar = st.progress(0)
        for i, f in enumerate(files):
            img = Image.open(f)
            _, recs, ms = run_detect(active_model, img, conf_thres, iou_thres)
            lvl = risk_level(recs)
            batch_summary.append((f.name, recs, ms, lvl))
            for r in recs:
                all_rows.append({"文件名": f.name, "耗时(ms)": round(ms, 1), **r})
            bar.progress((i + 1) / len(files))

        st.success(f"批量巡检完成：共检测 {len(files)} 张图像，累计发现 {len(all_rows)} 处路面病害。")
        if st.button("将本批全部结果写入台账数据库", type="primary", key="save_batch"):
            for fname, recs, ms, lvl in batch_summary:
                db.save_record(fname, selected_name, recs, ms, lvl)
            st.success(f"已成功入库 {len(batch_summary)} 条批量巡检记录！")

        if all_rows:
            df_all = pd.DataFrame(all_rows)
            st.subheader("各类病害数量分布")
            st.bar_chart(df_all["病害类别"].value_counts())
            st.dataframe(df_all, width="stretch")
            st.download_button(
                "导出批量巡检总报表 (.csv)",
                df_all.to_csv(index=False).encode("utf-8-sig"),
                "batch_road_report.csv",
                "text/csv",
            )

# === 模块 3：双引擎同图对比 ===
with tab3:
    cmp_file = st.file_uploader("上传 1 张路面照片，同屏对比主引擎与基线引擎", type=["jpg", "jpeg", "png"], key="cmp")
    if cmp_file is not None:
        pil_img = Image.open(cmp_file)
        base_path, base_fb = resolve_model_path(MODEL_PATHS["标准基线检测模型 (对照引擎)"])
        ours_path, ours_fb = resolve_model_path(MODEL_PATHS["CA-WIoU 改进检测模型 (主引擎)"])
        if base_fb or ours_fb:
            st.info("由于本地未存放 V1 `runs/` 权重，缺失引擎已自动回退使用 `weights/v2_champion_best.pt` 进行演示。")
        m_base = load_model(base_path)
        m_ours = load_model(ours_path)
        img_b, rec_b, ms_b = run_detect(m_base, pil_img, conf_thres, iou_thres)
        img_o, rec_o, ms_o = run_detect(m_ours, pil_img, conf_thres, iou_thres)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("标准基线引擎检出数", f"{len(rec_b)} 处", f"{ms_b:.1f} ms")
            st.image(img_b, caption="标准基线引擎检测结果", width="stretch")
        with col2:
            st.metric("CA-WIoU 增强引擎检出数", f"{len(rec_o)} 处", f"{ms_o:.1f} ms")
            st.image(img_o, caption="CA-WIoU 增强引擎检测结果", width="stretch")

# === 模块 4：历史巡检记录管理 ===
with tab4:
    st.subheader("路面病害历史巡检台账")
    f1, f2 = st.columns([1, 2])
    risk_opt = f1.selectbox("按风险等级筛选", ["全部", "高风险", "中风险", "低风险", "良好"])
    kw = f2.text_input("按图像文件名搜索", placeholder="输入文件名关键词，例如 F_21280")

    rows = db.query_records(risk_opt, kw)
    m1, m2, m3 = st.columns(3)
    m1.metric("当前记录条数", f"{len(rows)} 条")
    m2.metric("累计病害总数", f"{sum(r['total_count'] for r in rows)} 处")
    m3.metric("高风险预警数", f"{sum(1 for r in rows if '高风险' in r['risk_level'])} 次")

    if rows:
        df_hist = pd.DataFrame(rows).rename(columns={
            "id": "编号", "created_at": "检测时间", "filename": "图像文件",
            "model_name": "检测引擎", "total_count": "病害总数",
            "alligator_cnt": "龟裂", "lateral_cnt": "横向裂缝",
            "longitudinal_cnt": "纵向裂缝", "pothole_cnt": "坑槽",
            "cost_ms": "耗时(ms)", "risk_level": "风险评估",
        })
        st.dataframe(df_hist, width="stretch")

        act1, act2, act3 = st.columns([1, 1, 2])
        del_id = act1.number_input("输入要删除的记录编号", min_value=1, step=1, value=int(rows[0]["id"]))
        if act2.button("删除该条记录"):
            db.delete_record(del_id)
            st.warning(f"已删除编号为 {int(del_id)} 的巡检记录。")
            st.rerun()
        act3.download_button(
            "导出全部历史巡检台账 (.csv)",
            df_hist.to_csv(index=False).encode("utf-8-sig"),
            "road_history_ledger.csv",
            "text/csv",
        )
    else:
        st.info("暂无符合条件的巡检记录，请先在「单图智能检测」或「多图批量巡检」中点击保存按钮入库。")

