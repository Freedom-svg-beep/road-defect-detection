import sys  # 把项目根目录加入 Python 查找清单
from pathlib import Path  # 拼接文件路径
from ultralytics.utils.loss import BboxLoss  # 用来核验 EIoU 确实挂载成功
from ultralytics import YOLO  # YOLOv8 训练引擎

# 1. 找到项目根目录并加入查找路径
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# 2. 只导入咱们的宽高独立量尺 EIoU（注意：这一组摘掉新放大镜 A，不加 DualPoolCoordAtt！）
from v2.loss_v2 import enable_eiou_loss


def main():
    # 3. 挂载 EIoU 损失函数（与 V1 基线的唯一区别，严格控制变量）
    enable_eiou_loss()
    print("EIoU 损失函数挂载状态:", getattr(BboxLoss, "_v2_eiou_patched", False))

    # 4. 敲 1 先跑 20 秒试车，不敲数字默认跑满 100 轮
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 100

    # 5. 直接加载原版官方 yolov8n.pt（完全不加新放大镜，检测头在原第 22 层）
    model = YOLO(str(ROOT_DIR / "yolov8n.pt"))

    # 6. 其余全部超参数与前 3 格考卷 100% 锁死一致，结果隔离存在 v2_exp4_baseline_eiou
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
        name="v2_exp4_baseline_eiou",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()