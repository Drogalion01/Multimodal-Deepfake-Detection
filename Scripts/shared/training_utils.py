"""Training utilities shared across model scripts."""

from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


def one_hot_labels(labels: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """Convert integer labels to one-hot float tensors."""
    return F.one_hot(labels, num_classes=num_classes).float()


def select_device(force_cpu: bool = False) -> torch.device:
    """Select CUDA if available and capable, otherwise CPU."""
    if force_cpu:
        return torch.device("cpu")

    if not torch.cuda.is_available():
        return torch.device("cpu")

    try:
        major, minor = torch.cuda.get_device_capability(0)
        if major < 7:
            gpu_name = torch.cuda.get_device_name(0)
            print(
                f"CUDA GPU detected ({gpu_name}, sm_{major}{minor}) but unsupported by this runtime. "
                "Falling back to CPU."
            )
            return torch.device("cpu")
        _ = torch.tensor([0.0], device="cuda")
        return torch.device("cuda")
    except Exception as e:
        print(f"CUDA unavailable at runtime ({e}). Falling back to CPU.")
        return torch.device("cpu")


def export_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_path: Path,
    input_key: str = "frames",
) -> None:
    """
    Run the model on all batches in *loader*, collect embeddings and metadata,
    and save to *out_path*.

    The model's forward must return ``(logits, clip_embedding)``.
    The loader's dataset must have a ``.samples`` attribute (list of MediaSample-like objects).

    Parameters
    ----------
    input_key : str
        Label used in progress bar (e.g. "frames" or "audio").
    """
    model.eval()

    all_embeddings: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_paths: List[str] = []
    all_av_types: List[str] = []
    all_languages: List[str] = []
    all_genders: List[str] = []
    all_subject_ids: List[str] = []
    sample_ptr = 0
    ordered_samples = loader.dataset.samples

    for batch_input, labels in tqdm(loader, desc=f"Export {out_path.stem}", leave=False):
        batch_input = batch_input.to(device, non_blocking=True)
        _, clip_embeddings = model(batch_input)

        all_embeddings.append(clip_embeddings.detach().cpu())
        all_labels.append(labels.clone().cpu())

        batch_size = labels.size(0)
        batch_samples = ordered_samples[sample_ptr: sample_ptr + batch_size]
        all_paths.extend([s.path for s in batch_samples])
        all_av_types.extend([s.av_type for s in batch_samples])
        all_languages.extend([s.language for s in batch_samples])
        all_genders.extend([s.gender for s in batch_samples])
        all_subject_ids.extend([s.subject_id for s in batch_samples])
        sample_ptr += batch_size

    payload = {
        "embeddings": torch.cat(all_embeddings, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "paths": all_paths,
        "av_type": all_av_types,
        "language": all_languages,
        "gender": all_genders,
        "subject_id": all_subject_ids,
    }
    torch.save(payload, out_path)
