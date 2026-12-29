# Road Defect Detection V2.0 — 复杂场景道路路面病害轻量化检测与部署系统

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8n-00b894)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%201.63x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

面向复杂道路巡检场景（树影遮挡、轮胎印干扰、积水反光、极细长横向裂缝）的轻量化路面病害目标检测项目。项目包含 **V2.0 算法深度诊断升级与 ONNX CPU 加速部署方案**，并完整保留 **V1.0 基于 Streamlit + SQLite3 的交互式巡检台账原型系统**。

支持识别 4 类常见路面病害：**龟裂 (`alligator cracking`)**、**横向裂缝 (`lateral cracking`)**、**纵向裂缝 (`longitudinal cracking`)**、**坑槽 (`pothole`)**。

---

## 1. 从 V1.0 到 V2.0：数据与代码驱动的错误诊断

本项目基于 Roboflow Universe 公开数据集 **Road Damage Indonesia**（v5，MIT License，来源：[universe.roboflow.com/kantor-uskvs/road-damage-indonesia](https://universe.roboflow.com/kantor-uskvs/road-damage-indonesia)），共 **3,321 张** YOLOv8 格式标注图像（**2,657 张训练图含 5,598 个标注实例 / 664 张验证图含 1,401 个标注实例，共 6,999 个标注实例 / 4 类病害**，预处理统一缩放至 640×640 且无离线增强）。

> **评估边界说明**：当前全部定量评估均基于原始 664 张完整验证集统一复现，**未额外划分独立测试集（Test Set）**；在外部公认基准数据集（如 RDD2022）上的跨场景泛化验证列为后续工作（Future Work）。

在该数据集上，V1.0 的 `YOLOv8n-CA-WIoU`（`exp4_ca_wiou`）虽将整体 `mAP50` 提升至 `0.6599`，但在 **横向裂缝 (`lateral cracking`)** 上出现反常掉点（`0.5829 → 0.5742`）。通过细粒度错误体检脚本（`v2/diagnose_errors.py`、`v2/diagnose_lateral.py`）定位出三大精确根因：

1. **误报空间分布定位**：**99.7%** 的背景误报均发生在路面内部区域（`y >= 0.59`），而非画面上半部分天空/树影，因此单纯裁剪 ROI 无法治本，必须强化特征表达与边界框回归质量。
2. **极端细薄几何特性与纯均值池化稀释**：横向裂缝标注框在 640×640 尺度下高度中位数仅为 **15.5 px**（仅占整图高度 **2.4%**），而宽度中位数达 **122.5 px**，长宽比中位数高达 **7.29**。V1.0 的普通 `CoordAtt` 仅采用全局平均池化（AvgPool），沿高度方向池化时极细横向裂缝响应被 97.6% 的背景严重稀释。
3. **WIoU v3 对细薄横裂的机制性惩罚失衡**：WIoU v3 使用全类别共享滑动均值计算离群度并降权高误差样本，极薄横裂轻微纵向偏移即触发高离群度降权；同时外接框对角线惩罚被宽边主导，弱化了纵向高度回归约束。

---

## 2. V2.0 核心升级亮点

围绕上述诊断，V2.0 在几乎零新增计算开销（`8.6 → 8.7 GFLOPs`）的前提下完成三项协同改进：

- **双池化坐标注意力模块 `DualPoolCoordAtt`（`v2/modules_v2.py`）**：
  - 采用 `x.mean + x.amax` 双路坐标池化替代单一平均池化，同时保留全局上下文与占图高 2.4% 的极细横裂尖锐峰值，且原生兼容 ONNX 导出。
  - 将瓶颈压缩通道下限由 V1 的 8 通道提升至 **16 通道**（`mip = max(16, C // 16)`），保留更多细裂缝纹理。
  - 维持 `[0, 1]` 全量程乘法门控，确保对路面干扰纹理的充分抑制能力。
- **宽高解耦边界框回归损失 `EIoU`（`v2/loss_v2.py`）**：
  - 将宽、高尺寸误差从长宽比耦合项中解耦为独立惩罚项 `(pw - tw)^2 / cw^2` 与 `(ph - th)^2 / ch^2`，避免横向裂缝纵向框偏胖被大宽度淹没；同时取消共享均值离群降权，保护细薄横裂梯度。
- **显式检测头预训练权重迁移（`L22 → L25`）**：
  - 在 P3/P4/P5 入口插入 3 层注意力模块后，原版第 22 层 `Detect` 头索引顺延至第 25 层。V2 训练脚本显式将官方 `yolov8n.pt` 第 22 层形状匹配的回归分支预训练权重迁移至第 25 层，消除插层带来的迁移损失。

---

## 3. 实验结果（全部基于 664 张完整验证集实测）

### 3.1 2×2 消融实验对比

统一控制变量：`seed = 0`、`imgsz = 640`、664 张完整验证集、全组均具备完整 `Detect` 预训练权重。

| 模型配置 | DualPoolCoordAtt | EIoU | P | R | mAP50 | mAP50-95 | Lateral mAP50 | GFLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline**（原版 YOLOv8n + CIoU） | — | — | 0.6592 | 0.6288 | 0.6508 | 0.3063 | 0.5829 | 8.6 |
| **+DualPoolCoordAtt**（`v2_exp2`） | ✓ | — | **0.6929** | 0.6431 | 0.6648 | 0.3121 | 0.5457 | 8.7 |
| **+EIoU**（`v2_exp4`） | — | ✓ | 0.6319 | 0.6124 | 0.6399 | 0.3009 | 0.5298 | 8.6 |
| **+DualPoolCoordAtt + EIoU（`v2_exp3`，V2 冠军）** | ✓ | ✓ | 0.6853 | **0.6468** | **0.6728 (+2.20%)** | **0.3208 (+1.45%)** | **0.6109 (+2.80%)** | 8.7 |

> **消融实验附注（`seed = 0` 严格控制变量）**：
> - 上表 2×2 消融实验均在统一随机种子 **`seed = 0`**、664 张完整验证集与相同超参下测得；`v2_exp2` 与 `v2_exp3` 均启用显式 `L22 → L25` Detect 预训练权重迁移，保证与 `Baseline` / `v2_exp4` 初始化公平。
> - **为何单加模块时横向裂缝反而掉点**：`v2_exp2`（仅加 `DualPoolCoordAtt` + 原版 `CIoU`）虽将总体 `mAP50` 从 `0.6508` 推高至 `0.6648`，但 `CIoU` 对宽高比高达 `7.29` 的极细横向裂缝仍存在宽高耦合与纵向定位掣肘，导致横向裂缝 `mAP50` 从 `0.5829` 暂降至 `0.5457`；`v2_exp4`（仅换 `EIoU`、无双池化特征增强）在原版特征被稀释的情况下施加更严苛的解耦高度回归惩罚，引发优化退化（横向裂缝降至 `0.5298`）；只有两者合体（`v2_exp3`），让增强后的细长特征与宽高解耦回归相互匹配，才实现 `1 + 1 > 2` 的协同跃升（总体 `0.6728`、横向裂缝 `0.6109`）。
> - 对比 V1.0 最优模型 `exp4_ca_wiou`（`mAP50 = 0.6599`、`mAP50-95 = 0.3077`、`Lateral mAP50 = 0.5742`），V2 冠军 `v2_exp3` 在整体 `mAP50`、`mAP50-95` 与横向裂缝 `Lateral mAP50` 上均实现全面超越。

### 3.2 3 组配对随机种子稳定性验证（`seed = 0, 1, 42`）

为验证提升并非单一种子偶然波动，在 `seed = 0, 1, 42` 下对老基线与 V2 冠军进行完全配对的 3 轮独立训练与评估（标准差统一采用样本标准差 `ddof = 1`）：

| 对比方案 | ALL mAP50 | ALL mAP50-95 | Lateral mAP50 | Lateral mAP50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **老基线 Baseline**（3 种子均值 ± 标准差） | 0.6513 ± 0.0005 | 0.3089 ± 0.0025 | 0.5628 ± 0.0189 | 0.2241 ± 0.0136 |
| **V2 冠军**（3 种子均值 ± 标准差） | **0.6557 ± 0.0149** | **0.3109 ± 0.0086** | **0.5834 ± 0.0239** | **0.2353 ± 0.0089** |
| **3 场配对平均净涨（V2 − 基线）** | **+0.44%** | **+0.20%** | **+2.06%** | **+1.12%** |

> **客观解读与统计边界**：`seed = 0` 单次提升（总体 `mAP50 +2.20%`）相对乐观；在 3 组随机种子均值上，总体 `ALL mAP50` 呈小幅正向收益（`+0.44%`，位于小样本跨种子随机波动范围内）。而真正稳定且显著的核心增益精准落在重点攻克的极细长横向裂缝类别上（`Lateral mAP50 +2.06%`，`Lateral mAP50-95 +1.12%`），印证了本方案对目标痛点的定向改善作用。

### 3.3 复现环境与关键版本说明

为确保消融实验、多种子复现与 ONNX 导出结果可严格对齐，以下为本项目实测验证环境：

- **GPU（训练与验证）**：NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)
- **CPU（ONNX 纯 CPU 测速平台）**：AMD Ryzen 7 7735H with Radeon Graphics（第 4.2 节 PyTorch CPU `55.47 ms` 与 ONNX Runtime CPU `34.03 ms` 测速均在该处理器上实测获得）
- **基础软件栈**：Python `3.10.22` · PyTorch `2.5.1+cu121` · `ultralytics==8.4.254` · `onnxruntime==1.23.2`
- **关键接口兼容性说明**：`v2/loss_v2.py` 在训练运行时通过 monkey-patch 挂载 `ultralytics==8.4.254` 的内部方法 `BboxLoss._iou_and_dist`（复用其第二返回值 `target_dist` 并替换为解耦宽高 EIoU），不修改第三方库源码；由于该接口属于 Ultralytics 内部实现，升级其他主版本可能导致方法签名变化，因此 `requirements.txt` 已显式锁定 `ultralytics==8.4.254`。

---

## 4. 类别定向 Grad-CAM 可视化与 ONNX 推理验证

### 4.1 横向裂缝定向 Grad-CAM 对比

- **场景一：远距极细横向裂缝 + 黑色轮胎印斜穿干扰**（V1 Baseline 与 V1 exp4 均漏检，V2 冠军以 `0.65` 高置信度精准命中，上半部背景 100% 均匀冷蓝零穿帮）：

![Grad-CAM 对比 5：远距细横裂与轮胎印干扰](assets/gradcam_compare_5.jpg)

- **场景二：贴底边缘极薄横向裂缝 + 复杂铁皮围挡/树影背景**（V1 exp4 漏检且背景严重发散，V2 冠军以最高分 `0.50` 紧贴绿框命中且背景极度干净）：

![Grad-CAM 对比 3：贴底细横裂与复杂围挡背景](assets/gradcam_compare_3.jpg)

### 4.2 标准 Letterbox ONNX CPU 加速实测

使用 `v2/export_and_verify_champion.py` 将 V2 冠军权重导出为静态 `640×640` ONNX 模型（`weights/road_v2_champion.onnx`，**12.14 MB**，**opset 12**），并在纯 CPU 环境下完成精度对齐与 30 次连续测速：

| 推理引擎 | 模型体积 | 最大数值误差 | 检出一致性 | 单图平均耗时 (CPU) | 吞吐帧率 (FPS) | 加速表现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (CPU) | 6.27 MB (`.pt`) | 基准 | 基准 | 55.47 ms | 18.0 FPS | 1.00× |
| **ONNX Runtime (CPU)** | **12.14 MB (`.onnx`)** | **0.002411** | **小数点后 3 位完全一致** | **34.03 ms** | **29.4 FPS** | **1.63×（延迟降低 38.7%）** |

![V2 冠军 ONNX 标准 Letterbox 单图推理验收](assets/champion_onnx_result.jpg)

---

## 5. 仓库目录结构

```text
road-defect-detection/
├── app.py                              # V1.0 Streamlit 道路巡检与台账原型系统
├── db_manager.py                       # V1.0 SQLite3 本地巡检台账管理模块
├── custom_modules.py                   # V1.0 CoordAtt / DySample 自定义模块
├── custom_loss.py                      # V1.0 WIoU v3 损失函数实现
├── yolov8n_ca.yaml                     # V1.0 YOLOv8n-CA 网络结构配置
├── requirements.txt                    # 项目依赖清单
├── LICENSE                             # MIT 开源协议
├── weights/
│   ├── v2_champion_best.pt             # V2 冠军 PyTorch 权重 (6.27 MB)
│   └── road_v2_champion.onnx           # V2 冠军静态 640x640 ONNX 模型 (12.14 MB, opset 12)
├── assets/
│   ├── gradcam_compare_5.jpg           # 零穿帮 Grad-CAM 对比图（远距细横裂+轮胎印）
│   ├── gradcam_compare_3.jpg           # 零穿帮 Grad-CAM 对比图（贴底细横裂+复杂围挡）
│   └── champion_onnx_result.jpg        # V2 冠军 ONNX 标准 Letterbox 推理验收图
└── v2/
    ├── app_v2.py                       # V2.0 开箱即用可视化智能检测与科研展示系统
    ├── modules_v2.py                   # V2 DualPoolCoordAtt 注意力模块
    ├── loss_v2.py                      # V2 宽高解耦 EIoU 损失挂载模块
    ├── yolov8n_v2.yaml                 # V2 网络结构配置
    ├── data_v2.yaml                    # V2 数据集配置（相对路径 ./dataset）
    ├── diagnose_errors.py              # 全类别错误分布体检脚本
    ├── diagnose_lateral.py             # 横向裂缝细粒度定位/阈值诊断脚本
    ├── train_v2_exp2.py                # 消融实验：+DualPoolCoordAtt (+L22->L25迁移)
    ├── train_v2_exp3.py                # 消融实验：+DualPoolCoordAtt + EIoU（V2 冠军）
    ├── train_v2_exp4_eiou.py           # 消融实验：Baseline + EIoU
    ├── train_v2_multiseed.py           # V2 冠军 3 随机种子复现与评估脚本
    ├── train_v1_baseline_multiseed.py  # 老基线 3 随机种子配对验证脚本
    ├── make_gradcam.py                 # 横向裂缝定向 Grad-CAM 对比图生成脚本
    └── export_and_verify_champion.py   # V2 冠军 ONNX 导出、精度对齐与 CPU 测速脚本
```

---

## 6. 快速开始

### 6.1 安装依赖

```bash
conda create -n road_v2 python=3.10 -y
conda activate road_v2
pip install -r requirements.txt
```

### 6.2 开箱即用：启动 V2.0 可视化检测系统（推荐）

仓库已内置成品权重（`weights/road_v2_champion.onnx` 与 `weights/v2_champion_best.pt`）与可视化成果，无需重新训练、无需独立显卡即可直接启动 V2.0 交互式演示界面：

```bash
# 在仓库根目录 road-defect-detection 下执行（推荐 python -m 方式，避免多 conda 环境下入口脚本指向错位）
conda activate road_v2
python -m streamlit run v2/app_v2.py
```

系统包含 4 大核心演示功能页，且与 V1.0 完全解耦隔离：
1. **🎯 智能病害检测**：默认启用 ONNX Runtime 纯 CPU 极速引擎（支持一键切换 PyTorch 冠军引擎），支持调节置信度与 NMS 阈值、实时双栏对比原图与标注结果、查看病害明细与面积占比，并下载标注图/CSV。
2. **⚡ PyTorch vs ONNX 实时测速对比**：针对当前上传图片执行热身与连续计时，同屏展示 PyTorch 与 ONNX 的平均耗时（ms）、FPS、实时加速比及数值对齐误差。
3. **📋 独立巡检台账（`v2/road_v2.db`）**：检测结果自动写入独立 SQLite 数据库 `v2/road_v2.db`（完全隔离于 V1.0 的 `road_inspection.db`），支持按病害筛选、四类统计柱状图、一键导出 CSV 与二次确认清空。
4. **📊 V2.0 算法改进与科研证据展板**：内置 2×2 消融实验对比表、3 组配对随机种子统计表、ONNX CPU 加速基准及 3 张高清 Grad-CAM / 推理验收图。

> 成品权重 `weights/road_v2_champion.onnx` 已内置全部算子（静态 `1×3×640×640` 输入，`1×8×8400` 输出，标准 Letterbox RGB `[0, 1]` 预处理），亦可脱离界面直接以 `onnxruntime` 集成至边缘/桌面端，参考 `v2/export_and_verify_champion.py`。

### 6.3 复现 V2 训练、多种子验证与 Grad-CAM 可视化

1. 准备开源道路病害数据集并按 `v2/data_v2.yaml` 说明放置于根目录 `./dataset/` 下（`dataset/train/`、`dataset/valid/`），同时将官方 `yolov8n.pt` 置于项目根目录。
2. 运行 V2 冠军训练或消融实验：

```bash
# 训练 V2 冠军模型（DualPoolCoordAtt + EIoU + L22->L25 Detect 权重迁移）
python v2/train_v2_exp3.py

# 其余 2x2 消融对照
python v2/train_v2_exp2.py
python v2/train_v2_exp4_eiou.py

# 3 组随机种子配对复现
python v2/train_v2_multiseed.py
python v2/train_v1_baseline_multiseed.py

# 生成横向裂缝定向 Grad-CAM 对比图
python v2/make_gradcam.py

# 导出并校验 ONNX CPU 加速
python v2/export_and_verify_champion.py
```

### 6.4 启动 V1.0 交互式巡检原型系统

```bash
python -m streamlit run app.py
```

> 注：`app.py` 为 V1.0 存档原型界面，优先读取 `runs/detect/exp4_ca_wiou/weights/best.pt` 与 `runs/detect/baseline_v8n_fp32/weights/best.pt`。本展示仓库未附带体积较大的 `runs/` 训练产物目录，当对应 V1 权重缺失时，`app.py` 会自动回退加载仓库内置的 `weights/v2_champion_best.pt` 以便直接体验；日常开箱演示与科研对比推荐直接使用上文 **6.2 节的 V2.0 系统（`python -m streamlit run v2/app_v2.py`）**。

---

## License

本项目采用 [MIT License](LICENSE) 开源。
