"""Dataset discovery, filename parsing, splitting, and capping utilities."""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, TypeVar

T = TypeVar("T")


@dataclass
class MediaSample:
    """Unified sample metadata for both video and audio pipelines."""

    path: str
    label: int
    av_type: str
    language: str
    gender: str
    subject_id: str


def parse_filename_metadata(file_path: Path, modality: str = "video") -> MediaSample:
    """
    Parse sample metadata from the standardised filename convention.

    Expected filename format: FF1B00_00.mp4
      chars 0-1: FF/FR/RF/RR  (av_type)
      char 2:    0=English, 1=Bangla
      char 3:    B=Boy, G=Girl
      chars 4-5: subject ID (00-15)

    Parameters
    ----------
    file_path : Path
        Path to the media file.
    modality : str
        Either "video" or "audio". Determines how the binary label is computed.
        - "video": fake video = 1 for FF/FR, real video = 0 for RF/RR.
        - "audio": fake audio = 1 for FF/RF, real audio = 0 for FR/RR.
    """
    stem = file_path.stem
    if len(stem) < 6:
        raise ValueError(f"Filename too short to parse metadata: {file_path.name}")

    av_type = stem[0:2].upper()
    lang_code = stem[2]
    gender_code = stem[3].upper()
    subject_id = stem[4:6]

    if av_type not in {"FF", "FR", "RF", "RR"}:
        raise ValueError(f"Unknown AV type in filename: {file_path.name}")

    language = "english" if lang_code == "0" else "bangla" if lang_code == "1" else "unknown"
    gender = "boy" if gender_code == "B" else "girl" if gender_code == "G" else "unknown"

    if modality == "video":
        label = 1 if av_type in {"FF", "FR"} else 0
    elif modality == "audio":
        label = 1 if av_type in {"FF", "RF"} else 0
    else:
        raise ValueError(f"Unknown modality: {modality!r}. Expected 'video' or 'audio'.")

    return MediaSample(
        path=str(file_path),
        label=label,
        av_type=av_type,
        language=language,
        gender=gender,
        subject_id=subject_id,
    )


def discover_samples(dataset_root: Path, modality: str = "video") -> List[MediaSample]:
    """Discover all mp4 files under *dataset_root* and parse their metadata."""
    mp4_files = list(dataset_root.rglob("*.mp4"))
    mp4_files.extend(dataset_root.rglob("*.MP4"))
    if len(mp4_files) == 0:
        raise RuntimeError(f"No mp4 files found in {dataset_root}")

    samples: List[MediaSample] = []
    skipped = 0
    for path in mp4_files:
        try:
            samples.append(parse_filename_metadata(path, modality=modality))
        except ValueError:
            skipped += 1

    if len(samples) == 0:
        raise RuntimeError("No valid samples found after filename parsing.")

    if skipped > 0:
        print(f"Warning: skipped {skipped} files due to unexpected filename format.")

    return samples


def split_samples(
    samples: List[T],
    train_ratio: float = 0.75,
    val_ratio: float = 0.125,
    seed: int = 42,
    group_key=None,
) -> Tuple[List[T], List[T], List[T]]:
    """
    Stratified train/val/test split grouped by *group_key*.

    Parameters
    ----------
    samples : list
        Items to split.
    train_ratio, val_ratio : float
        Fractions for train and val; test gets the remainder.
    seed : int
        Random seed for reproducibility.
    group_key : callable or None
        Function that maps a sample to a group string. Defaults to ``lambda s: s.av_type``.
    """
    if group_key is None:
        group_key = lambda s: s.av_type  # noqa: E731

    rng = random.Random(seed)

    by_group: Dict[str, List[T]] = {}
    for s in samples:
        by_group.setdefault(group_key(s), []).append(s)

    train_samples: List[T] = []
    val_samples: List[T] = []
    test_samples: List[T] = []

    for group in by_group.values():
        rng.shuffle(group)
        n = len(group)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        train_samples.extend(group[:train_end])
        val_samples.extend(group[train_end:val_end])
        test_samples.extend(group[val_end:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)
    return train_samples, val_samples, test_samples


def cap_samples(samples: List[T], max_count: int, seed: int) -> List[T]:
    """Randomly cap a list of samples to *max_count* elements."""
    if max_count <= 0 or len(samples) <= max_count:
        return samples
    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    keep = set(indices[:max_count])
    return [s for i, s in enumerate(samples) if i in keep]


def resolve_dataset_root(dataset_root: Path) -> Path:
    """Resolve the actual dataset directory, handling Kaggle's extra nesting."""
    if not dataset_root.exists():
        raise RuntimeError(f"Dataset root does not exist: {dataset_root}")

    if any(dataset_root.rglob("*.mp4")) or any(dataset_root.rglob("*.MP4")):
        return dataset_root

    for child in dataset_root.iterdir():
        if child.is_dir() and (any(child.rglob("*.mp4")) or any(child.rglob("*.MP4"))):
            return child

    raise RuntimeError(f"Could not find mp4 files under: {dataset_root}")
