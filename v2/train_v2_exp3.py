import sys  # 用来把项目根目录加入 Python 查找清单
from pathlib import Path  # 用来拼接文件路径
import torch  # 用来读取 yolov8n.pt 并补回第 22->25 层预训练权重
import ultralytics.nn.tasks as tasks  # 用来登记咱们的自定义注意力模块
from ultralytics.utils.loss import BboxLoss  # 用来核验 EIoU 确实挂载成功
from ultralytics import YOLO  # YOLOv8 训练引擎

# 1. 找到项目根目录并加入查找路径
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# 2. 导入并登记精修版双池化注意力 DualPoolCoordAtt，以及宽高解耦 EIoU 损失
from v2.modules_v2 import DualPoolCoordAtt
from v2.loss_v2 import enable_eiou_loss
tasks.DualPoolCoordAtt = DualPoolCoordAtt


def transfer_detect_weights(model, pt_path):
    """
    与 v2_exp2 完全一致：把 yolov8n.pt 第 22 层形状匹配的检测头权重搬到第 25 层
    """
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    src_sd = ckpt["model"].float().state_dict()
    dst_sd = model.model.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k.startswith("model.22."):
            new_k = k.replace("model.22.", "model.25.", 1)
            if new_k in dst_sd and dst_sd[new_k].shape == v.shape:
                dst_sd[new_k] = v
                copied += 1
    model.model.load_state_dict(dst_sd)
    print(f"已额外补回 Detect(L22->L25) 预训练权重张量: {copied} 项")


def main():
    # 3. 正式挂载 EIoU 损失函数（唯一与 v2_exp2 不同的实验变量！）
    enable_eiou_loss()
    print("EIoU 损失函数挂载状态:", getattr(BboxLoss, "_v2_eiou_patched", False))

    # 4. 支持命令行指定轮数：敲 1 先跑 30 秒试车，不敲默认跑满 100 轮
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    pt_path = ROOT_DIR / "yolov8n.pt"

    # 5. 按 V2 图纸组装模型，并迁移加载主干与 L22->L25 检测头权重
    model = YOLO(str(ROOT_DIR / "v2" / "yolov8n_v2.yaml")).load(str(pt_path))
    transfer_detect_weights(model, pt_path)

    # 6. 严格控制变量开训：全部超参数与 v2_exp2 锁死一致，只多启用了 EIoU 损失
    # 结果单独存在 v2_exp3_dualca_eiou，完整保留 v2_exp2(0.665) 与 V1 原文件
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
        name="v2_exp3_dualca_eiou",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()