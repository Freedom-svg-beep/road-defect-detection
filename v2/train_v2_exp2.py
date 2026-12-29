import sys  # 用来把项目根目录加入 Python 查找清单
from pathlib import Path  # 用来拼接文件路径
import torch  # 用来读取 yolov8n.pt 并补回第 22->25 层预训练权重
import ultralytics.nn.tasks as tasks  # 用来登记咱们的自定义注意力模块
from ultralytics import YOLO  # YOLOv8 训练引擎

# 1. 找到项目根目录并加入查找路径
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# 2. 导入并登记“已唤醒”的纯净版双池化注意力模块 DualPoolCoordAtt
from v2.modules_v2 import DualPoolCoordAtt
tasks.DualPoolCoordAtt = DualPoolCoordAtt


def transfer_detect_weights(model, pt_path):
    """
    把 yolov8n.pt 里第 22 层(Detect)形状匹配的预训练权重，精准搬到 V2 的第 25 层(Detect)
    解决“插层导致门牌号错位、白白丢掉原厂检测头回归分支权重”的隐藏暗坑
    """
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    src_sd = ckpt["model"].float().state_dict()  # 取出官方 yolov8n.pt 的全部权重
    dst_sd = model.model.state_dict()            # 取出咱们 V2 新模型的全部权重
    copied = 0
    for k, v in src_sd.items():
        if k.startswith("model.22."):  # 只找官方模型第 22 层（原 Detect 检测头）的权重
            new_k = k.replace("model.22.", "model.25.", 1)  # 门牌号从 22 改映射到 25
            if new_k in dst_sd and dst_sd[new_k].shape == v.shape:  # 形状完全一致才搬过去
                dst_sd[new_k] = v
                copied += 1
    model.model.load_state_dict(dst_sd)
    print(f"已额外补回 Detect(L22->L25) 预训练权重张量: {copied} 项")


def main():
    # 3. 支持在命令行里指定轮数：敲 1 先跑 30 秒试车，不敲默认跑满 100 轮
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    pt_path = ROOT_DIR / "yolov8n.pt"

    # 4. 按 V2 图纸组装模型，先加载常规 270 项主干权重，再补回 L22->L25 检测头权重
    model = YOLO(str(ROOT_DIR / "v2" / "yolov8n_v2.yaml")).load(str(pt_path))
    transfer_detect_weights(model, pt_path)

    # 5. 严格控制变量开训：仍沿用 V1 相同的 CIoU 损失与全部超参数，单独检验新注意力净增益
    # 存进新目录 v2_exp2_dualca_clean（保留 v2_exp1 作为负结果对照档案，绝不碰 V1）
    model.train(
        data=str(ROOT_DIR / "v2" / "data_v2.yaml"),
        epochs=epochs,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,
        seed=0,
        deterministic=True,
        amp=False,
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        cos_lr=False,
        mosaic=1.0,
        close_mosaic=10,
        scale=0.5,
        erasing=0.4,
        fliplr=0.5,
        flipud=0.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        patience=100,
        project=str(ROOT_DIR / "v2" / "runs_v2"),
        name="v2_exp2_dualca_clean",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()