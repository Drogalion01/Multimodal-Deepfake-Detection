import argparse
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import Wav2Vec2Model, Wav2Vec2Processor

from shared.data_utils import (
    MediaSample,
    cap_samples,
    discover_samples,
    resolve_dataset_root,
    split_samples,
)
from shared.media_utils import extract_audio_waveform, pad_or_truncate
from shared.training_utils import export_embeddings, one_hot_labels, select_device


class AudioDeepfakeDataset(Dataset):
    """Custom dataset that reads mp4 files, extracts audio, and returns (waveform_tensor, label)."""

    def __init__(
        self,
        samples: List[MediaSample],
        processor: Wav2Vec2Processor,
        target_sr: int = 16000,
        duration_sec: int = 10,
        ffmpeg_timeout_sec: int = 45,
    ) -> None:
        self.samples = samples
        self.processor = processor
        self.target_sr = target_sr
        self.duration_sec = duration_sec
        self.target_samples = target_sr * duration_sec
        self.ffmpeg_timeout_sec = ffmpeg_timeout_sec

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        waveform = extract_audio_waveform(
            sample.path,
            target_sr=self.target_sr,
            duration_sec=self.duration_sec,
            ffmpeg_timeout_sec=self.ffmpeg_timeout_sec,
        )

        if waveform is None:
            waveform = np.zeros(self.target_samples, dtype=np.float32)

        waveform = pad_or_truncate(waveform, self.target_samples)

        inputs = self.processor(waveform, sampling_rate=self.target_sr, return_tensors="pt")
        input_values = inputs["input_values"].squeeze(0)

        label = torch.tensor(sample.label, dtype=torch.long)
        return input_values, label


class Wav2Vec2AudioClassifier(nn.Module):
    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        self.backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")

        for param in self.backbone.parameters():
            param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

    def forward(self, input_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            outputs = self.backbone(input_values)

        last_hidden_state = outputs.last_hidden_state  # (batch, time_steps, 768)
        clip_embed = last_hidden_state.mean(dim=1)  # (batch, 768)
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
    first_batch_t0 = time.perf_counter()
    for step_idx, (input_values, labels) in enumerate(pbar, start=1):
        if total == 0:
            first_batch_dt = time.perf_counter() - first_batch_t0
            print(f"First train batch prepared in {first_batch_dt:.2f}s")

        input_values = input_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=device.type == "cuda"):
            logits, _ = model(input_values)
            targets = one_hot_labels(labels)
            loss = F.binary_cross_entropy_with_logits(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * input_values.size(0)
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
    for step_idx, (input_values, labels) in enumerate(pbar, start=1):
        input_values = input_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=device.type == "cuda"):
            logits, _ = model(input_values)
            targets = one_hot_labels(labels)
            loss = F.binary_cross_entropy_with_logits(logits, targets)

        running_loss += loss.item() * input_values.size(0)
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
    processor: Wav2Vec2Processor,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    ffmpeg_timeout_sec: int,
) -> DataLoader:
    dataset = AudioDeepfakeDataset(
        samples=samples,
        processor=processor,
        target_sr=16000,
        duration_sec=10,
        ffmpeg_timeout_sec=ffmpeg_timeout_sec,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wav2Vec2-Base audio deepfake detection trainer")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/kaggle/input/fakebdteen",
        help="Root folder containing mp4 files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/kaggle/working/outputs_audio",
        help="Directory to save outputs",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ffmpeg-timeout", type=int, default=45)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--val-ratio", type=float, default=0.125)
    parser.add_argument("--max-train-samples", type=int, default=0, help="Cap train split size for faster debug runs")
    parser.add_argument("--max-val-samples", type=int, default=0, help="Cap val split size for faster debug runs")
    parser.add_argument("--max-test-samples", type=int, default=0, help="Cap test split size for faster debug runs")
    parser.add_argument("--seed", type=int, default=42)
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

    all_samples = discover_samples(dataset_root, modality="audio")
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
        f"Label counts (0=real audio [FR/RR], 1=fake audio [FF/RF]): "
        f"train={[sum(s.label == i for s in train_samples) for i in [0, 1]]}, "
        f"val={[sum(s.label == i for s in val_samples) for i in [0, 1]]}, "
        f"test={[sum(s.label == i for s in test_samples) for i in [0, 1]]}"
    )

    model = Wav2Vec2AudioClassifier(dropout=0.3).to(device)
    processor = model.processor

    pin_memory = device.type == "cuda"
    train_loader = make_loader(
        train_samples,
        processor,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        ffmpeg_timeout_sec=args.ffmpeg_timeout,
    )
    val_loader = make_loader(
        val_samples,
        processor,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        ffmpeg_timeout_sec=args.ffmpeg_timeout,
    )
    test_loader = make_loader(
        test_samples,
        processor,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        ffmpeg_timeout_sec=args.ffmpeg_timeout,
    )
    train_export_loader = make_loader(
        train_samples,
        processor,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        ffmpeg_timeout_sec=args.ffmpeg_timeout,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=device.type == "cuda")

    best_val_acc = -1.0
    best_ckpt_path = output_dir / "wav2vec2_base_deepfake_best.pt"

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
