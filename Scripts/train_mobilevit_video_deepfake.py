import argparse
import random
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from tqdm import tqdm

import cv2

from shared.data_utils import (
    MediaSample,
    cap_samples,
    discover_samples,
    resolve_dataset_root,
    split_samples,
)
from shared.media_utils import build_video_transform, read_video_frames
from shared.training_utils import export_embeddings, one_hot_labels, select_device

cv2.setNumThreads(0)


class VideoDeepfakeDataset(Dataset):
    """Custom dataset that reads mp4 files and returns (frames_tensor, label)."""

    def __init__(
        self,
        samples: List[MediaSample],
        num_frames: int = 16,
        image_size: int = 256,
        clip_seconds: int = 10,
    ) -> None:
        self.samples = samples
        self.num_frames = num_frames
        self.clip_seconds = clip_seconds
        self.image_size = image_size
        self.transform = build_video_transform(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        frames = read_video_frames(
            sample.path,
            num_frames=self.num_frames,
            image_size=self.image_size,
            clip_seconds=self.clip_seconds,
            transform=self.transform,
        )
        label = torch.tensor(sample.label, dtype=torch.long)
        return frames, label


class MobileViTVideoClassifier(nn.Module):
    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)

        for param in self.backbone.parameters():
            param.requires_grad = False

        for module in self.backbone.features[5:]:
            for param in module.parameters():
                param.requires_grad = True

        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 2),
        )

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # frames: (batch, T, 3, H, W)
        bsz, num_frames, c, h, w = frames.shape
        flat_frames = frames.view(bsz * num_frames, c, h, w)

        features = self.backbone.features(flat_frames)
        pooled = self.backbone.avgpool(features)
        per_frame_embed = torch.flatten(pooled, 1)

        per_frame_embed = per_frame_embed.view(bsz, num_frames, -1)
        clip_embed = per_frame_embed.mean(dim=1)
        logits = self.classifier(clip_embed)  # (batch, 2)
        return logits, clip_embed


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    total_steps = len(loader)
    for step_idx, (frames, labels) in enumerate(pbar, start=1):
        frames = frames.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=device.type == "cuda"):
            logits, _ = model(frames)
            targets = one_hot_labels(labels)
            loss = F.binary_cross_entropy_with_logits(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * frames.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=loss.item(), acc=correct / max(total, 1))
        if step_idx == 1 or step_idx % 10 == 0 or step_idx == total_steps:
            print(
                f"Train step {step_idx}/{total_steps} | "
                f"loss={loss.item():.4f} | acc={correct / max(total, 1):.4f}",
                flush=True,
            )

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Val", leave=False)
    total_steps = len(loader)
    for step_idx, (frames, labels) in enumerate(pbar, start=1):
        frames = frames.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=device.type == "cuda"):
            logits, _ = model(frames)
            targets = one_hot_labels(labels)
            loss = F.binary_cross_entropy_with_logits(logits, targets)

        running_loss += loss.item() * frames.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if step_idx == 1 or step_idx % 10 == 0 or step_idx == total_steps:
            print(
                f"Val step {step_idx}/{total_steps} | "
                f"loss={loss.item():.4f} | acc={correct / max(total, 1):.4f}",
                flush=True,
            )

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


def make_loader(
    samples: List[MediaSample],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    num_frames: int,
    image_size: int,
    clip_seconds: int,
) -> DataLoader:
    dataset = VideoDeepfakeDataset(
        samples=samples,
        num_frames=num_frames,
        image_size=image_size,
        clip_seconds=clip_seconds,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ConvNeXt-Tiny video deepfake detection trainer")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/kaggle/input/fakebdteen",
        help="Root folder containing mp4 files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/kaggle/working/outputs",
        help="Directory to save outputs",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--clip-seconds", type=int, default=6)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--val-ratio", type=float, default=0.125)
    parser.add_argument("--max-train-samples", type=int, default=0, help="Cap train split size for faster debug runs")
    parser.add_argument("--max-val-samples", type=int, default=0, help="Cap val split size for faster debug runs")
    parser.add_argument("--max-test-samples", type=int, default=0, help="Cap test split size for faster debug runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = select_device(force_cpu=args.force_cpu)
    print(f"Using device: {device}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = resolve_dataset_root(Path(args.dataset_root))
    print(f"Using dataset root: {dataset_root}")
    all_samples = discover_samples(dataset_root, modality="video")
    train_samples, val_samples, test_samples = split_samples(
        all_samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    train_samples = cap_samples(train_samples, args.max_train_samples, args.seed)
    val_samples = cap_samples(val_samples, args.max_val_samples, args.seed + 1)
    test_samples = cap_samples(test_samples, args.max_test_samples, args.seed + 2)

    print(f"Total videos: {len(all_samples)}")
    print(f"Split sizes -> train: {len(train_samples)}, val: {len(val_samples)}, test: {len(test_samples)}")
    print(
        f"Label counts (0=real video [RF/RR], 1=fake video [FF/FR]): "
        f"train={[sum(s.label == i for s in train_samples) for i in [0, 1]]}, "
        f"val={[sum(s.label == i for s in val_samples) for i in [0, 1]]}, "
        f"test={[sum(s.label == i for s in test_samples) for i in [0, 1]]}"
    )

    train_loader = make_loader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        num_frames=args.num_frames,
        image_size=args.image_size,
        clip_seconds=args.clip_seconds,
    )
    val_loader = make_loader(
        val_samples,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        num_frames=args.num_frames,
        image_size=args.image_size,
        clip_seconds=args.clip_seconds,
    )
    test_loader = make_loader(
        test_samples,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        num_frames=args.num_frames,
        image_size=args.image_size,
        clip_seconds=args.clip_seconds,
    )
    train_export_loader = make_loader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        num_frames=args.num_frames,
        image_size=args.image_size,
        clip_seconds=args.clip_seconds,
    )

    model = MobileViTVideoClassifier(dropout=0.3).to(device)

    # Freeze all backbone weights. Only the head is trainable.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=device.type == "cuda")

    best_val_acc = -1.0
    best_ckpt_path = output_dir / "convnext_tiny_deepfake_best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scaler, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_acc": best_val_acc,
                "args": vars(args),
            }
            torch.save(checkpoint, best_ckpt_path)
            print(f"Saved new best checkpoint to: {best_ckpt_path}")

    print(f"Best validation accuracy: {best_val_acc:.4f}")

    # Load best checkpoint before exporting embeddings.
    if best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

    export_embeddings(model, train_export_loader, device, output_dir / "train_embeddings.pt")
    export_embeddings(model, val_loader, device, output_dir / "val_embeddings.pt")
    export_embeddings(model, test_loader, device, output_dir / "test_embeddings.pt")

    metrics = {
        "best_val_acc": best_val_acc,
        "num_train": len(train_samples),
        "num_val": len(val_samples),
        "num_test": len(test_samples),
    }
    torch.save(metrics, output_dir / "metrics.pt")
    print(f"Saved metrics to: {output_dir / 'metrics.pt'}")


if __name__ == "__main__":
    main()
