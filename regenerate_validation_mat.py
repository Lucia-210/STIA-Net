import json
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    base = Path(__file__).resolve().parent / "FQ13_1%" / "FQ13_1%"
    train_mat_path = base / "TrainData" / "TrainData.mat"
    val_mat_path = base / "ValidationData" / "TrainData.mat"
    val_meta_path = base / "ValidationData" / "metadata.json"

    if not train_mat_path.exists():
        raise FileNotFoundError(f"训练集文件不存在: {train_mat_path}")
    if not val_meta_path.exists():
        raise FileNotFoundError(f"验证集 metadata 不存在: {val_meta_path}")

    with val_meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    train_rate = float(meta.get("train_rate", 0.01))
    val_rate = float(meta.get("val_rate", 0.04))

    with h5py.File(train_mat_path, "r") as f:
        if "TrainData" not in f or "TrainLabelPro" not in f:
            raise KeyError("训练集 .mat 缺少 TrainData 或 TrainLabelPro 键")

        train_data = f["TrainData"][()]
        train_label = f["TrainLabelPro"][()]

    sample_count = train_data.shape[-1]
    val_count = max(1, int(round(sample_count * split_ratio)))
    val_indices = np.sort(rng.choice(sample_count, size=val_count, replace=False))

    val_data = train_data[..., val_indices]
    val_label = train_label[..., val_indices]

    val_mat_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(val_mat_path, "w") as f:
        f.create_dataset("TrainData", data=val_data, dtype=val_data.dtype)
        f.create_dataset("TrainLabelPro", data=val_label, dtype=val_label.dtype)

    print(f"生成完成: {val_mat_path}")
    print(f"TrainData shape: {val_data.shape}, TrainLabelPro shape: {val_label.shape}")
    print(f"validation_samples 已更新为: {val_count}")


if __name__ == "__main__":
    main()
