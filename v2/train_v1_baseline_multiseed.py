import sys  # 把项目根目录加入 Python 查找清单
from pathlib import Path  # 拼接文件路径
import numpy as np  # 用来计算 3 场考试的均值和标准差 (mean ± std)
import torch  # 用来在两场训练之间清理显卡显存
import ultralytics.nn.tasks as tasks  # 最后统一验收 V2 冠军时用来登记 DualPoolCoordAtt
from ultralytics import YOLO  # YOLOv8 训练与验证引擎

# 1. 定位项目根目录（注意：这里故意不启用 EIoU，保持老基线 100% 原汁原味！）
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from v2.modules_v2 import DualPoolCoordAtt
tasks.DualPoolCoordAtt = DualPoolCoordAtt


def eval_3_seeds(title, paths, data_path, runs_dir, prefix):
    """在 664 张完整考卷上统一评估某模型的 3 场成绩，返回分项列表"""
    all_50, all_95, lat_50, lat_95 = [], [], [], []
    print(f"\n---------------- {title} ----------------")
    for seed_tag, w_path in paths:
        res = YOLO(str(w_path)).val(
            data=str(data_path), imgsz=640, batch=16, device=0, workers=0,
            plots=False, project=str(runs_dir), name=f"val_{prefix}_{seed_tag}", exist_ok=True, verbose=False,
        )
        _, _, l50, l95 = res.box.class_result(1)  # 类别 1 = 横向裂缝
        all_50.append(float(res.box.map50))
        all_95.append(float(res.box.map))
        lat_50.append(float(l50))
        lat_95.append(float(l95))
        print(f"{seed_tag:<7} | ALL_50={res.box.map50:.4f}, ALL_95={res.box.map:.4f} | LAT_50={l50:.4f}, LAT_95={l95:.4f}")

    def fmt(arr):
        return f"{np.mean(arr):.4f} ± {np.std(arr, ddof=1):.4f}"

    print(f"均值±波动 | ALL_50={fmt(all_50)}, ALL_95={fmt(all_95)} | LAT_50={fmt(lat_50)}, LAT_95={fmt(lat_95)}")
    return all_50, all_95, lat_50, lat_95


def main():
    pt_path = ROOT_DIR / "yolov8n.pt"
    data_path = ROOT_DIR / "v2" / "data_v2.yaml"
    runs_dir = ROOT_DIR / "v2" / "runs_v2"

    # 2. 自动给原版老基线补考 seed=1（阴天）和 seed=42（雨天），全部隔离存在 v2/runs_v2/
    for seed in (1, 42):
        run_name = f"v2_baseline_seed{seed}"
        print(f"\n================ 开始老基线配对补考: {run_name} (seed={seed}) ================")
        model = YOLO(str(pt_path))
        model.train(
            data=str(data_path),
            epochs=100,
            imgsz=640,
            batch=16,
            device=0,
            workers=2,
            seed=seed,            # 与 V2 冠军完全对齐的随机种子：1 和 42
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
        torch.cuda.empty_cache()  # 考完一场清干净显存，再考下一场

    # 3. 补考结束！把“老基线(3场)”与“V2冠军(3场)”同场亮分，打印终极配对对决表
    base_runs = [
        ("seed0", ROOT_DIR / "runs" / "detect" / "baseline_v8n_fp32" / "weights" / "best.pt"),
        ("seed1", runs_dir / "v2_baseline_seed1" / "weights" / "best.pt"),
        ("seed42", runs_dir / "v2_baseline_seed42" / "weights" / "best.pt"),
    ]
    v2_runs = [
        ("seed0", runs_dir / "v2_exp3_dualca_eiou" / "weights" / "best.pt"),
        ("seed1", runs_dir / "v2_exp3_seed1" / "weights" / "best.pt"),
        ("seed42", runs_dir / "v2_exp3_seed42" / "weights" / "best.pt"),
    ]
    b50, b95, bl50, bl95 = eval_3_seeds("老基线 Baseline (seed=0/1/42)", base_runs, data_path, runs_dir, "base")
    v50, v95, vl50, vl95 = eval_3_seeds("V2 冠军 DualPoolCA+EIoU (seed=0/1/42)", v2_runs, data_path, runs_dir, "v2")

    print("\n================ 3 场配对净胜差值 (V2 冠军 - 老基线) ================")
    print(f"平均净涨 ALL_50: {np.mean(v50) - np.mean(b50):+.4f} | ALL_95: {np.mean(v95) - np.mean(b95):+.4f}")
    print(f"平均净涨 LAT_50: {np.mean(vl50) - np.mean(bl50):+.4f} | LAT_95: {np.mean(vl95) - np.mean(bl95):+.4f}")


if __name__ == "__main__":
    main()