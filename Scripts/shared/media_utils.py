"""Media processing utilities: video frame extraction and audio waveform extraction."""

import math
import subprocess
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torchvision import transforms

from .constants import IMAGENET_MEAN, IMAGENET_STD


def build_video_transform(image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet-normalised video frame transform."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def sample_frame_indices(
    total_frames: int,
    fps: float,
    num_frames: int,
    clip_seconds: int,
) -> torch.Tensor:
    """Return evenly-spaced frame indices within the first *clip_seconds*."""
    if total_frames <= 0:
        return torch.zeros(num_frames, dtype=torch.long)

    usable_frames = total_frames
    if fps > 0:
        max_frames = int(math.floor(fps * clip_seconds))
        if max_frames > 0:
            usable_frames = min(total_frames, max_frames)

    if usable_frames <= 1:
        return torch.zeros(num_frames, dtype=torch.long)

    return torch.linspace(0, usable_frames - 1, steps=num_frames).long()


def read_video_frames(
    video_path: str,
    num_frames: int = 16,
    image_size: int = 224,
    clip_seconds: int = 10,
    transform: Optional[transforms.Compose] = None,
) -> torch.Tensor:
    """
    Read *num_frames* evenly-spaced frames from a video file.

    Returns a tensor of shape ``[num_frames, 3, image_size, image_size]``.
    """
    import cv2

    if transform is None:
        transform = build_video_transform(image_size)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sample_frame_indices(total_frames, fps, num_frames, clip_seconds).tolist()
    indices_set = set(indices)

    frames: Dict[int, torch.Tensor] = {}
    frame_idx = 0
    max_read = total_frames if total_frames > 0 else int(max(1, fps) * clip_seconds)

    while frame_idx < max_read:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if frame_idx in indices_set:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames[frame_idx] = transform(frame_rgb)
        frame_idx += 1

    cap.release()

    if len(frames) == 0:
        blank = torch.zeros(3, image_size, image_size, dtype=torch.float32)
        return blank.unsqueeze(0).repeat(num_frames, 1, 1, 1)

    fallback_frame = next(iter(frames.values()))
    selected = [frames.get(i, fallback_frame) for i in indices]

    if len(selected) < num_frames:
        selected.extend([selected[-1]] * (num_frames - len(selected)))
    elif len(selected) > num_frames:
        selected = selected[:num_frames]

    return torch.stack(selected, dim=0)


def extract_audio_waveform(
    video_path: str,
    target_sr: int = 16000,
    duration_sec: int = 10,
    ffmpeg_timeout_sec: int = 45,
) -> Optional[np.ndarray]:
    """Extract mono audio waveform from a video file using ffmpeg."""
    try:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            video_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-t",
            str(duration_sec),
            "-f",
            "s16le",
            "pipe:1",
        ]
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            timeout=ffmpeg_timeout_sec,
        )
        if not result.stdout:
            return None
        waveform = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return waveform
    except subprocess.TimeoutExpired:
        print(f"ffmpeg timeout ({ffmpeg_timeout_sec}s) for: {video_path}")
        return None
    except Exception as e:
        print(f"Error extracting audio from {video_path}: {e}")
        return None


def pad_or_truncate(waveform: np.ndarray, target_samples: int) -> np.ndarray:
    """Pad or truncate a waveform to exactly *target_samples* length."""
    if len(waveform) >= target_samples:
        return waveform[:target_samples]
    return np.pad(waveform, (0, target_samples - len(waveform)), mode="constant")
