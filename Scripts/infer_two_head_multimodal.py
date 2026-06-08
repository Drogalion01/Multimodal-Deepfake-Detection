import argparse
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from model_utils import SwinTinyPerFrameBackbone
from transformers import Wav2Vec2Model, Wav2Vec2Processor

from shared.constants import FOUR_CLASS_NAMES, PAIR_TO_FOUR_CLASS
from shared.media_utils import extract_audio_waveform, pad_or_truncate, read_video_frames
from train_fusion_two_head_multimodal import TwoHeadMultimodalFusion


cv2.setNumThreads(0)


def extract_video_embedding(
    video_path: Path,
    video_backbone: torch.nn.Module,
    device: torch.device,
    num_frames: int,
    image_size: int,
    clip_seconds: int,
) -> torch.Tensor:
    clip = read_video_frames(
        str(video_path),
        num_frames=num_frames,
        image_size=image_size,
        clip_seconds=clip_seconds,
    )

    # SwinTinyPerFrameBackbone expects: [B, T, C, H, W]
    flat = clip.to(device).unsqueeze(0)  # [1, num_frames, 3, image_size, image_size]

    with torch.no_grad():
        per_frame = video_backbone(flat)  # [1, num_frames, temporal_dim]

    clip_embed = per_frame.mean(dim=1)  # [1, temporal_dim]
    return clip_embed


def extract_audio_embedding(
    video_path: Path,
    wav2vec2: Wav2Vec2Model,
    processor: Wav2Vec2Processor,
    device: torch.device,
    target_sr: int,
    duration_sec: int,
    ffmpeg_timeout_sec: int,
) -> torch.Tensor:
    target_samples = target_sr * duration_sec
    waveform = extract_audio_waveform(
        str(video_path),
        target_sr=target_sr,
        duration_sec=duration_sec,
        ffmpeg_timeout_sec=ffmpeg_timeout_sec,
    )

    if waveform is None:
        waveform = np.zeros(target_samples, dtype=np.float32)

    waveform = pad_or_truncate(waveform, target_samples)

    input_values = processor(waveform, sampling_rate=target_sr, return_tensors="pt")["input_values"].to(device)

    with torch.no_grad():
        out = wav2vec2(input_values)

    clip_embed = out.last_hidden_state.mean(dim=1)  # (1, 768)
    return clip_embed


def build_fusion_model_from_ckpt(ckpt_path: Path, video_dim: int, audio_dim: int, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    args = ckpt.get("args", {})
    state_dict = ckpt["model_state_dict"]

    # Assert that the video_dim of the extracted feature matches the video proj dimension in state_dict
    expected_video_dim = state_dict["video_proj.0.weight"].shape[1]
    assert video_dim == expected_video_dim, f"Checkpoint video dimension mismatch: checkpoint expects {expected_video_dim}, but got {video_dim}"

    model = TwoHeadMultimodalFusion(
        video_dim=video_dim,
        audio_dim=audio_dim,
        d_model=int(args.get("d_model", 256)),
        num_heads=int(args.get("num_attn_heads", 8)),
        dropout=float(args.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-video inference for two-head multimodal deepfake model")
    parser.add_argument("--video-path", type=str, required=True)
    parser.add_argument("--fusion-checkpoint", type=str, required=True)
    parser.add_argument("--output-json", type=str, default="")

    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--clip-seconds", type=int, default=5)
    parser.add_argument("--audio-duration-sec", type=int, default=10)
    parser.add_argument("--audio-sr", type=int, default=16000)
    parser.add_argument("--ffmpeg-timeout", type=int, default=45)
    parser.add_argument("--force-cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    video_path = Path(args.video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    ckpt_path = Path(args.fusion_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Fusion checkpoint not found: {ckpt_path}")

    device = torch.device("cpu") if args.force_cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Loading pretrained backbones...")

    video_backbone = SwinTinyPerFrameBackbone(pretrained=True).to(device).eval()
    wav2vec2 = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device).eval()
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

    print("Extracting video embedding...")
    v_emb = extract_video_embedding(
        video_path=video_path,
        video_backbone=video_backbone,
        device=device,
        num_frames=args.num_frames,
        image_size=args.image_size,
        clip_seconds=args.clip_seconds,
    )

    print("Extracting audio embedding...")
    a_emb = extract_audio_embedding(
        video_path=video_path,
        wav2vec2=wav2vec2,
        processor=processor,
        device=device,
        target_sr=args.audio_sr,
        duration_sec=args.audio_duration_sec,
        ffmpeg_timeout_sec=args.ffmpeg_timeout,
    )

    print("Loading fusion checkpoint and running prediction...")
    fusion_model = build_fusion_model_from_ckpt(
        ckpt_path=ckpt_path,
        video_dim=v_emb.shape[1],
        audio_dim=a_emb.shape[1],
        device=device,
    )

    with torch.no_grad():
        video_logits, audio_logits, four_logits, _, _ = fusion_model(v_emb, a_emb)

    video_probs = F.softmax(video_logits, dim=1).squeeze(0).cpu().numpy()
    audio_probs = F.softmax(audio_logits, dim=1).squeeze(0).cpu().numpy()
    four_probs = F.softmax(four_logits, dim=1).squeeze(0).cpu().numpy()

    video_pred = int(video_probs.argmax())  # 1=fake video
    audio_pred = int(audio_probs.argmax())  # 1=fake audio
    derived_idx = PAIR_TO_FOUR_CLASS[(video_pred, audio_pred)]

    four_idx = int(four_probs.argmax())
    result = {
        "video_path": str(video_path),
        "video_head": {
            "pred_label": "fake_video" if video_pred == 1 else "real_video",
            "probs": {
                "real_video": float(video_probs[0]),
                "fake_video": float(video_probs[1]),
            },
        },
        "audio_head": {
            "pred_label": "fake_audio" if audio_pred == 1 else "real_audio",
            "probs": {
                "real_audio": float(audio_probs[0]),
                "fake_audio": float(audio_probs[1]),
            },
        },
        "four_class": {
            "pred_index": four_idx,
            "pred_label": FOUR_CLASS_NAMES[four_idx],
            "probs": {name: float(four_probs[i]) for i, name in enumerate(FOUR_CLASS_NAMES)},
            "derived_from_two_heads": FOUR_CLASS_NAMES[derived_idx],
        },
    }

    print(json.dumps(result, indent=2))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved result JSON to: {out_path}")


if __name__ == "__main__":
    main()
