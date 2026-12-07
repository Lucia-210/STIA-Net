# -- coding: utf-8 --

from __future__ import print_function

import argparse
import csv
import itertools
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from linformer import Linformer


NUM_CLASSES = 21
IMG_SPATIAL = 21
INTERVALS = ("T1T2", "T2T3", "T3T4")
PER_SAMPLE_COLUMNS = [
    "sample_id",
    "label_id",
    "label_name",
    "pred_id",
    "pred_name",
    "correct",
    "confidence_full",
    "target_prob_full",
    "gap_T1T2",
    "gap_T2T3",
    "gap_T3T4",
    "shap_T1T2",
    "shap_T2T3",
    "shap_T3T4",
    "abs_shap_T1T2",
    "abs_shap_T2T3",
    "abs_shap_T3T4",
    "cgtw_alpha_T1T2",
    "cgtw_alpha_T2T3",
    "cgtw_alpha_T3T4",
    "tim_energy_T1T2",
    "tim_energy_T2T3",
    "tim_energy_T3T4",
]


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ResidualBlock3D(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super().__init__()
        self.left = nn.Sequential(
            nn.Conv3d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(outchannel),
            nn.ReLU(inplace=True),
            nn.Conv3d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(outchannel),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                nn.Conv3d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(outchannel),
            )

    def forward(self, x):
        return F.relu(self.left(x))


class TwoTimePeriodInteractionModule(nn.Module):
    def forward(self, time_period1, time_period2):
        interaction_features = []
        for i in range(time_period1.size(1)):
            interaction_features.append(time_period1[:, i : i + 1, :, :] * time_period2)
        return torch.cat(interaction_features, dim=1)


class PatchRearrange(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.patch_size
        x = x.view(b, c, h // p, p, w // p, p)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        return x.view(b, (h // p) * (w // p), p * p * c)


class ResidualBlockTI(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super().__init__()
        self.left = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outchannel),
            nn.ReLU(inplace=True),
            nn.Conv2d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(outchannel),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outchannel),
            )

    def forward(self, x):
        return F.relu(self.left(x) + self.shortcut(x))


class DDprTDViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, transformer, pool="cls", combine_channels=384):
        super().__init__()
        assert image_size % patch_size == 0
        assert pool in {"cls", "mean"}
        self.inchannel3dT = 32
        self.inchannel3dP = 32
        self.inchannelTI = 108
        self.drop = nn.Dropout(0.1)

        self.convt1 = nn.Conv3d(6, 32, (3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
        self.bn1 = nn.BatchNorm3d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = self.make_layer3dT(ResidualBlock3D, 64, 2, stride=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.conv3 = self.make_layer3dT(ResidualBlock3D, 128, 2, stride=1)
        self.bn3 = nn.BatchNorm3d(128)
        self.conv4 = nn.Conv3d(128, 256, (3, 3, 3), stride=(1, 1, 1), padding=(1, 0, 0))
        self.bn4 = nn.BatchNorm3d(256)
        self.pool1 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(1, 2, 2), padding=(0, 0, 0))
        self.poolT = nn.AvgPool3d(kernel_size=(5, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.fc1 = nn.Linear(256, 2048)
        self.fc2 = nn.Linear(128, num_classes)

        self.convp1 = nn.Conv3d(5, 32, (3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
        self.bn1P = nn.BatchNorm3d(32)
        self.reluP = nn.ReLU(inplace=True)
        self.conv2P = self.make_layer3dP(ResidualBlock3D, 64, 2, stride=1)
        self.bn2P = nn.BatchNorm3d(64)
        self.conv3P = self.make_layer3dP(ResidualBlock3D, 128, 2, stride=1)
        self.bn3P = nn.BatchNorm3d(128)
        self.conv4P = nn.Conv3d(128, 256, (3, 3, 3), stride=(1, 1, 1), padding=(1, 0, 0))
        self.bn4P = nn.BatchNorm3d(256)
        self.pool1P = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(1, 2, 2), padding=(0, 0, 0))
        self.poolP = nn.AvgPool3d(kernel_size=(6, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.fc1P = nn.Linear(256, 2048)
        self.fc2P = nn.Linear(128, num_classes)

        self.TIFC = TwoTimePeriodInteractionModule()
        self.convTI1 = self.make_layerTI(ResidualBlockTI, 256, 2, stride=1)
        self.bnTI1 = nn.BatchNorm2d(256)
        self.convTI2 = self.make_layerTI(ResidualBlockTI, 128, 2, stride=1)
        self.bnTI2 = nn.BatchNorm2d(128)

        num_patches = (image_size // patch_size) ** 2
        patch_dim = combine_channels * patch_size**2
        self.to_patch_embedding = nn.Sequential(
            PatchRearrange(patch_size),
            nn.Linear(patch_dim, dim),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer = transformer
        self.pool = pool
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def make_layer3dT(self, block, channels, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self.inchannel3dT, channels, s))
            self.inchannel3dT = channels
        return nn.Sequential(*layers)

    def make_layer3dP(self, block, channels, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self.inchannel3dP, channels, s))
            self.inchannel3dP = channels
        return nn.Sequential(*layers)

    def make_layerTI(self, block, channels, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self.inchannelTI, channels, s))
            self.inchannelTI = channels
        return nn.Sequential(*layers)

    def forward(self, img2, imgt, imgp, occluded_intervals=None, return_diagnostics=False):
        occluded_intervals = set(occluded_intervals or [])

        out = self.convt1(imgt)
        out = self.relu(self.bn1(out))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.relu(self.bn3(self.conv3(out)))
        out = self.poolT(out).squeeze(2)

        out1 = self.convp1(imgp)
        out1 = self.reluP(self.bn1P(out1))
        out1 = self.reluP(self.bn2P(self.conv2P(out1)))
        out1 = self.reluP(self.bn3P(self.conv3P(out1)))
        out1 = self.poolP(out1).squeeze(2)

        time_periods = [img2[:, i * 6 : (i + 1) * 6, :, :] for i in range(5)]
        raw_interactions = {
            "T1T2": self.TIFC(time_periods[0], time_periods[1]),
            "T2T3": self.TIFC(time_periods[1], time_periods[2]),
            "T3T4": self.TIFC(time_periods[2], time_periods[3]),
        }
        interactions = []
        for name in INTERVALS:
            value = raw_interactions[name]
            if name in occluded_intervals:
                value = torch.zeros_like(value)
            interactions.append(value)
        y2_input = torch.cat(interactions, dim=1)
        y2 = self.relu(self.bnTI1(self.convTI1(y2_input)))
        y2 = self.relu(self.bnTI2(self.convTI2(y2)))
        y2 = self.drop(y2)

        x = torch.cat([out, out1, y2], dim=1)
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding[:, : n + 1]
        x = self.transformer(x)
        x = x.mean(dim=1) if self.pool == "mean" else x[:, 0]
        logits = self.mlp_head(self.to_latent(x))

        if not return_diagnostics:
            return logits

        interaction_energy = torch.stack(
            [raw_interactions[name].abs().mean(dim=(1, 2, 3)) for name in INTERVALS],
            dim=1,
        )
        denom = interaction_energy.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cgtw_alpha = interaction_energy / denom
        tim_energy = _time_interval_energy_from_img2(img2)
        diagnostics = {
            "cgtw_alpha": cgtw_alpha,
            "tim_energy": tim_energy,
        }
        return logits, diagnostics


def _time_interval_energy_from_img2(img2):
    time_periods = [img2[:, i * 6 : (i + 1) * 6, :, :] for i in range(5)]
    energies = []
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        energies.append((time_periods[b] - time_periods[a]).abs().mean(dim=(1, 2, 3)))
    return torch.stack(energies, dim=1)


def build_model(device):
    transformer = Linformer(
        dim=128,
        seq_len=(IMG_SPATIAL // 1) ** 2 + 1,
        depth=6,
        heads=8,
        k=64,
    )
    model = DDprTDViT(
        dim=128,
        image_size=IMG_SPATIAL,
        patch_size=1,
        num_classes=NUM_CLASSES,
        transformer=transformer,
        combine_channels=384,
    )
    return model.to(device)


def load_checkpoint(path, model, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print("Checkpoint loaded with missing=%d unexpected=%d" % (len(missing), len(unexpected)))


def load_radarsat_validation_dataset(data_path):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("h5py is required only for --run-interval-shap with real .mat data.") from exc

    with h5py.File(data_path, "r") as data:
        test_data = np.array(data["TrainData"])
        test_labels = np.array(data["TrainLabelPro"])

    x_test = np.transpose(test_data, (4, 0, 3, 1, 2))
    x_test1 = np.transpose(test_data, (4, 3, 0, 1, 2))
    y_test = np.transpose(test_labels, (1, 0))

    testx2d = np.nan_to_num(x_test.reshape((x_test.shape[0], 30, IMG_SPATIAL, IMG_SPATIAL)))
    testx3d = np.nan_to_num(x_test)
    testx3d1 = np.nan_to_num(x_test1)
    testy = np.squeeze(y_test)

    labels = torch.tensor(testy)
    if labels.ndim > 1:
        labels = torch.argmax(labels.float(), dim=1)
    labels = labels.long()

    return TensorDataset(
        torch.tensor(testx2d).float(),
        torch.tensor(testx3d).float(),
        torch.tensor(testx3d1).float(),
        labels,
    )


def synthetic_dataset(n_samples=2):
    g = torch.Generator().manual_seed(123)
    x2d = torch.randn(n_samples, 30, IMG_SPATIAL, IMG_SPATIAL, generator=g)
    x3d = x2d.reshape(n_samples, 6, 5, IMG_SPATIAL, IMG_SPATIAL)
    x3d1 = x3d.permute(0, 2, 1, 3, 4).contiguous()
    labels = torch.arange(n_samples).remainder(NUM_CLASSES).long()
    return TensorDataset(x2d, x3d, x3d1, labels)


def interval_subsets():
    subsets = []
    for r in range(0, len(INTERVALS) + 1):
        for combo in itertools.combinations(INTERVALS, r):
            subsets.append(frozenset(combo))
    return subsets


def shapley_values(values):
    n = len(INTERVALS)
    result = {name: None for name in INTERVALS}
    for name in INTERVALS:
        phi = None
        for subset in values:
            if name in subset:
                continue
            with_i = frozenset(set(subset) | {name})
            weight = math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
            delta = values[with_i] - values[subset]
            term = delta * weight
            phi = term if phi is None else phi + term
        result[name] = phi
    return result


def class_names_from_path(path):
    if not path:
        return ["class_%d" % i for i in range(NUM_CLASSES)]
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        return [str(payload.get(str(i), payload.get(i, "class_%d" % i))) for i in range(NUM_CLASSES)]
    return [str(payload[i]) if i < len(payload) else "class_%d" % i for i in range(NUM_CLASSES)]


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_interval_shap(model, dataset, device, output_dir, batch_size, class_names, smoke=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    rows = []
    sample_offset = 0
    subsets = interval_subsets()

    with torch.inference_mode():
        for img2, imgt, imgp, labels in loader:
            img2 = img2.to(device)
            imgt = imgt.to(device)
            imgp = imgp.to(device)
            labels = labels.to(device).long()

            full_logits, diagnostics = model(img2, imgt, imgp, return_diagnostics=True)
            full_probs = F.softmax(full_logits, dim=1)
            pred_ids = torch.argmax(full_probs, dim=1)
            confidence_full = torch.max(full_probs, dim=1).values
            target_prob_full = full_probs.gather(1, labels.view(-1, 1)).squeeze(1)

            subset_prob_by_sample = {}
            for subset in subsets:
                logits = model(img2, imgt, imgp, occluded_intervals=subset)
                probs = F.softmax(logits, dim=1)
                target_prob = probs.gather(1, labels.view(-1, 1)).squeeze(1)
                subset_prob_by_sample[subset] = target_prob

            values = {
                subset: target_prob_full - prob
                for subset, prob in subset_prob_by_sample.items()
            }
            shaps = shapley_values(values)

            batch_n = labels.size(0)
            cgtw_alpha = diagnostics["cgtw_alpha"].cpu().numpy()
            tim_energy = diagnostics["tim_energy"].cpu().numpy()
            for i in range(batch_n):
                label_id = int(labels[i].item())
                pred_id = int(pred_ids[i].item())
                row = {
                    "sample_id": sample_offset + i,
                    "label_id": label_id,
                    "label_name": class_names[label_id],
                    "pred_id": pred_id,
                    "pred_name": class_names[pred_id],
                    "correct": int(label_id == pred_id),
                    "confidence_full": float(confidence_full[i].item()),
                    "target_prob_full": float(target_prob_full[i].item()),
                }
                for j, name in enumerate(INTERVALS):
                    single = frozenset({name})
                    row["gap_%s" % name] = float(values[single][i].item())
                    row["shap_%s" % name] = float(shaps[name][i].item())
                    row["abs_shap_%s" % name] = abs(row["shap_%s" % name])
                    row["cgtw_alpha_%s" % name] = float(cgtw_alpha[i, j])
                    row["tim_energy_%s" % name] = float(tim_energy[i, j])
                rows.append(row)
            sample_offset += batch_n

            if smoke:
                break

    per_sample_path = output_dir / "radarsat2_interval_shap_per_sample.csv"
    summary_path = output_dir / "radarsat2_interval_shap_summary.csv"
    by_class_path = output_dir / "radarsat2_interval_shap_by_class.csv"
    write_csv(per_sample_path, rows, PER_SAMPLE_COLUMNS)
    write_csv(summary_path, rows, PER_SAMPLE_COLUMNS)

    class_rows = []
    for class_id in sorted({row["label_id"] for row in rows}):
        group = [row for row in rows if row["label_id"] == class_id]
        mean_abs = {
            name: float(np.mean([row["abs_shap_%s" % name] for row in group]))
            for name in INTERVALS
        }
        dominant_interval = max(mean_abs, key=mean_abs.get)
        correct = sum(int(row["correct"]) for row in group)
        class_rows.append(
            {
                "class_id": int(class_id),
                "class_name": class_names[int(class_id)],
                "n_samples": int(len(group)),
                "acc": float(correct / len(group)) if group else 0.0,
                "mean_abs_shap_T1T2": mean_abs["T1T2"],
                "mean_abs_shap_T2T3": mean_abs["T2T3"],
                "mean_abs_shap_T3T4": mean_abs["T3T4"],
                "mean_cgtw_alpha_T1T2": float(np.mean([row["cgtw_alpha_T1T2"] for row in group])),
                "mean_cgtw_alpha_T2T3": float(np.mean([row["cgtw_alpha_T2T3"] for row in group])),
                "mean_cgtw_alpha_T3T4": float(np.mean([row["cgtw_alpha_T3T4"] for row in group])),
                "dominant_interval": dominant_interval,
            }
        )
    by_class_columns = [
        "class_id",
        "class_name",
        "n_samples",
        "acc",
        "mean_abs_shap_T1T2",
        "mean_abs_shap_T2T3",
        "mean_abs_shap_T3T4",
        "mean_cgtw_alpha_T1T2",
        "mean_cgtw_alpha_T2T3",
        "mean_cgtw_alpha_T3T4",
        "dominant_interval",
    ]
    write_csv(by_class_path, class_rows, by_class_columns)

    print("Wrote:")
    print("  %s" % per_sample_path)
    print("  %s" % summary_path)
    print("  %s" % by_class_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Radarsat interval occlusion Shapley analysis. No training or legacy evaluation outputs are produced."
    )
    parser.add_argument("--run-interval-shap", action="store_true", help="Run interval occlusion analysis on validation data.")
    parser.add_argument("--interval-shap-smoke", action="store_true", help="Run a tiny synthetic smoke check only.")
    parser.add_argument("--data-path", default="./FQ13_1%/FQ13_1%/ValidationData/TrainData.mat")
    parser.add_argument("--checkpoint", default="./checkpoint_best.pt")
    parser.add_argument("--output-dir", default="./result_interval_shap")
    parser.add_argument("--class-names", default=None, help="Optional JSON list or mapping of class names.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.run_interval_shap and not args.interval_shap_smoke:
        print("Nothing ran. Use --run-interval-shap for the real analysis or --interval-shap-smoke for a quick check.")
        return

    seed_everything(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model = build_model(device)

    if args.interval_shap_smoke:
        dataset = synthetic_dataset(n_samples=2)
        output_dir = Path(args.output_dir) / "smoke"
        run_interval_shap(model, dataset, device, output_dir, batch_size=2, class_names=class_names_from_path(args.class_names), smoke=True)
        return

    if not Path(args.data_path).exists():
        raise FileNotFoundError("Validation data not found: %s" % args.data_path)
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError("Checkpoint not found: %s" % args.checkpoint)

    load_checkpoint(args.checkpoint, model, device)
    dataset = load_radarsat_validation_dataset(args.data_path)
    run_interval_shap(
        model,
        dataset,
        device,
        args.output_dir,
        batch_size=args.batch_size,
        class_names=class_names_from_path(args.class_names),
        smoke=False,
    )


if __name__ == "__main__":
    main()
