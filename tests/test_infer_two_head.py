"""Tests for Scripts/infer_two_head_multimodal.py."""

import math

import pytest
import torch

from infer_two_head_multimodal import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PAIR_TO_FOUR_CLASS,
    build_transform,
    sample_frame_indices,
)


# ---------------------------------------------------------------------------
# sample_frame_indices
# ---------------------------------------------------------------------------

class TestSampleFrameIndices:
    def test_zero_total_frames(self):
        result = sample_frame_indices(0, 30.0, 8, 5)
        assert result.shape == (8,)
        assert (result == 0).all()

    def test_negative_total_frames(self):
        result = sample_frame_indices(-1, 30.0, 8, 5)
        assert result.shape == (8,)
        assert (result == 0).all()

    def test_one_frame(self):
        result = sample_frame_indices(1, 30.0, 8, 5)
        assert result.shape == (8,)
        assert (result == 0).all()

    def test_normal_case(self):
        result = sample_frame_indices(300, 30.0, 8, 10)
        assert result.shape == (8,)
        assert result[0].item() == 0
        assert result[-1].item() <= 299
        # monotonically non-decreasing
        for i in range(1, len(result)):
            assert result[i] >= result[i - 1]

    def test_usable_frames_capped_by_clip_seconds(self):
        total = 1000
        fps = 30.0
        clip_sec = 5
        result = sample_frame_indices(total, fps, 8, clip_sec)
        max_usable = int(math.floor(fps * clip_sec))
        assert result[-1].item() <= max_usable - 1

    def test_zero_fps(self):
        result = sample_frame_indices(100, 0, 8, 5)
        assert result.shape == (8,)
        assert result[-1].item() <= 99

    def test_num_frames_returned(self):
        for nf in [1, 4, 16, 32]:
            result = sample_frame_indices(500, 30.0, nf, 10)
            assert result.shape == (nf,)


# ---------------------------------------------------------------------------
# build_transform
# ---------------------------------------------------------------------------

class TestBuildTransform:
    def test_returns_compose(self):
        transform = build_transform(224)
        assert transform is not None

    def test_output_shape(self):
        import numpy as np
        transform = build_transform(224)
        # Simulate an RGB image (H, W, C) as numpy array
        img = (np.random.rand(480, 640, 3) * 255).astype("uint8")
        out = transform(img)
        assert out.shape == (3, 224, 224)

    def test_custom_size(self):
        import numpy as np
        transform = build_transform(128)
        img = (np.random.rand(100, 100, 3) * 255).astype("uint8")
        out = transform(img)
        assert out.shape == (3, 128, 128)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestInferConstants:
    def test_imagenet_mean_length(self):
        assert len(IMAGENET_MEAN) == 3

    def test_imagenet_std_length(self):
        assert len(IMAGENET_STD) == 3

    def test_pair_to_four_class(self):
        assert PAIR_TO_FOUR_CLASS[(1, 1)] == 0  # FF
        assert PAIR_TO_FOUR_CLASS[(1, 0)] == 1  # FR
        assert PAIR_TO_FOUR_CLASS[(0, 1)] == 2  # RF
        assert PAIR_TO_FOUR_CLASS[(0, 0)] == 3  # RR
