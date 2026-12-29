import sys  # 把项目根目录加入 Python 查找清单
from pathlib import Path  # 拼接文件路径
import numpy as np  # 用来计算 3 组种子的均值与样本标准差 (mean ± std)
import torch  # 用来读取预训练权重并在两次训练间清理显存
import ultralytics.nn.tasks as tasks  # 登记自定义注意力模块 DualPoolCoordAtt
from ultralytics import YOLO  # YOLOv8 训练与验证引擎

# 1. 定位项目根目录，登记 V2 冠军的两大核心创新：DualPoolCoordAtt + EIoU
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from v2.modules_v2 import DualPoolCoordAtt
from v2.loss_v2 import enable_eiou_loss
tasks.DualPoolCoordAtt = DualPoolCoordAtt


def transfer_detect_weights(model, pt_path):
    """把 yolov8n.pt 第 22 层形状匹配的检测头预训练权重搬回第 25 层"""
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
    print(f"已补回 Detect(L22->L25) 预训练权重: {copied} 项")


def main():
    enable_eiou_loss()  # 开启解耦宽高 EIoU 损失函数
    pt_path = ROOT_DIR / "yolov8n.pt"
    yaml_path = ROOT_DIR / "v2" / "yolov8n_v2.yaml"
    data_path = ROOT_DIR / "v2" / "data_v2.yaml"
    runs_dir = ROOT_DIR / "v2" / "runs_v2"

    # 2. 自动依次跑完 seed=1 和 seed=42（加上刚才已跑完的 seed=0，凑齐 3 组独立随机种子）
    for seed in (1, 42):
        run_name = f"v2_exp3_seed{seed}"
        print(f"\n================ 开始多种子复现训练: {run_name} (seed={seed}) ================")
        model = YOLO(str(yaml_path)).load(str(pt_path))
        transfer_detect_weights(model, pt_path)
        model.train(
            data=str(data_path),
            epochs=100,
            imgsz=640,
            batch=16,
            device=0,
            workers=2,
            seed=seed,            # 唯一变化：换不同随机种子，检验涨点是否稳定可复现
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
            project=str(runs_dir),
            name=run_name,
            exist_ok=True,
        )
        del model
        torch.cuda.empty_cache()  # 跑完一个种子立刻清干净显存，再启动下一个

    # 3. 全部训完后，统一在 664 张完整验证集上评估 3 个种子，自动算出“均值 ± 标准差”
    print("\n================ 3 组随机种子统一验收汇总 (mean ± std) ================")
    seed_runs = [
        ("seed=0", runs_dir / "v2_exp3_dualca_eiou" / "weights" / "best.pt"),
        ("seed=1", runs_dir / "v2_exp3_seed1" / "weights" / "best.pt"),
        ("seed=42", runs_dir / "v2_exp3_seed42" / "weights" / "best.pt"),
    ]
    all_p, all_r, all_50, all_95, lat_50, lat_95 = [], [], [], [], [], []
    for tag, w_path in seed_runs:
        res = YOLO(str(w_path)).val(
            data=str(data_path), imgsz=640, batch=16, device=0, workers=0,
            plots=False, project=str(runs_dir), name=f"val_{tag.replace('=', '')}", exist_ok=True, verbose=False,
        )
        lp, lr, l50, l95 = res.box.class_result(1)  # 类别 1 = 横向裂缝 lateral cracking
        all_p.append(float(res.box.mp))
        all_r.append(float(res.box.mr))
        all_50.append(float(res.box.map50))
        all_95.append(float(res.box.map))
        lat_50.append(float(l50))
        lat_95.append(float(l95))
        print(f"{tag:<8} | ALL mAP50={res.box.map50:.4f}, mAP50-95={res.box.map:.4f}, P={res.box.mp:.4f}, R={res.box.mr:.4f} | Lateral mAP50={l50:.4f}, mAP50-95={l95:.4f}")

    def fmt(arr):
        return f"{np.mean(arr):.4f} ± {np.std(arr, ddof=1):.4f}"  # 样本标准差 (ddof=1) 符合论文规范

    print("--------------------------------------------------------------------------------")
    print(f"3 种子均值±标准差 | ALL mAP50: {fmt(all_50)} | ALL mAP50-95: {fmt(all_95)}")
    print(f"3 种子均值±标准差 | ALL P: {fmt(all_p)} | ALL R: {fmt(all_r)}")
    print(f"3 种子均值±标准差 | Lateral mAP50: {fmt(lat_50)} | Lateral mAP50-95: {fmt(lat_95)}")


if __name__ == "__main__":
    main()