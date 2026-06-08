"""Label constants and AV-type mappings shared across training scripts."""

from typing import List

IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

AV_TO_FOUR_CLASS = {"FF": 0, "FR": 1, "RF": 2, "RR": 3}
FOUR_CLASS_NAMES = ["FF", "FR", "RF", "RR"]
PAIR_TO_FOUR_CLASS = {(1, 1): 0, (1, 0): 1, (0, 1): 2, (0, 0): 3}


def av_to_video_label(av_type: str) -> int:
    """1 means fake video (FF or FR)."""
    return 1 if av_type in {"FF", "FR"} else 0


def av_to_audio_label(av_type: str) -> int:
    """1 means fake audio (FF or RF)."""
    return 1 if av_type in {"FF", "RF"} else 0
