"""Tests for Scripts/train_mobilevit_video_deepfake.py."""

import math
from pathlib import Path

import pytest
import torch

from train_mobilevit_video_deepfake import (
    VideoSample,
    cap_samples,
    one_hot_labels,
    parse_filename_metadata,
    split_samples,
)


# ---------------------------------------------------------------------------
# parse_filename_metadata
# ---------------------------------------------------------------------------

class TestParseFilenameMetadata:
    def test_ff_bangla_boy(self):
        s = parse_filename_metadata(Path("FF1B00_00.mp4"))
        assert s.av_type == "FF"
        assert s.language == "bangla"
        assert s.gender == "boy"
        assert s.subject_id == "00"
        assert s.label == 1  # FF => fake video

    def test_rr_english_girl(self):
        s = parse_filename_metadata(Path("RR0G05_00.mp4"))
        assert s.av_type == "RR"
        assert s.language == "english"
        assert s.gender == "girl"
        assert s.subject_id == "05"
        assert s.label == 0  # RR => real video

    def test_fr_fake_video(self):
        s = parse_filename_metadata(Path("FR0B03_00.mp4"))
        assert s.av_type == "FR"
        assert s.label == 1  # FR => fake video

    def test_rf_real_video(self):
        s = parse_filename_metadata(Path("RF1G10_01.mp4"))
        assert s.av_type == "RF"
        assert s.label == 0  # RF => real video

    def test_short_filename_raises(self):
        with pytest.raises(ValueError, match="too short"):
            parse_filename_metadata(Path("AB.mp4"))

    def test_invalid_av_type_raises(self):
        with pytest.raises(ValueError, match="Unknown AV type"):
            parse_filename_metadata(Path("XX0B00_00.mp4"))

    def test_unknown_language(self):
        s = parse_filename_metadata(Path("FF9B00_00.mp4"))
        assert s.language == "unknown"

    def test_unknown_gender(self):
        s = parse_filename_metadata(Path("FF1X00_00.mp4"))
        assert s.gender == "unknown"

    def test_path_is_stored(self):
        p = Path("/some/path/FF1B00_00.mp4")
        s = parse_filename_metadata(p)
        assert s.path == str(p)


# ---------------------------------------------------------------------------
# split_samples
# ---------------------------------------------------------------------------

def _make_samples(n_per_class=10):
    samples = []
    for av in ["FF", "FR", "RF", "RR"]:
        for i in range(n_per_class):
            label = 1 if av in {"FF", "FR"} else 0
            samples.append(
                VideoSample(
                    path=f"/data/{av}0B{i:02d}_00.mp4",
                    label=label,
                    av_type=av,
                    language="english",
                    gender="boy",
                    subject_id=f"{i:02d}",
                )
            )
    return samples


class TestSplitSamples:
    def test_preserves_total_count(self):
        samples = _make_samples(20)
        train, val, test = split_samples(samples)
        assert len(train) + len(val) + len(test) == len(samples)

    def test_no_overlap(self):
        samples = _make_samples(20)
        train, val, test = split_samples(samples)
        train_paths = {s.path for s in train}
        val_paths = {s.path for s in val}
        test_paths = {s.path for s in test}
        assert len(train_paths & val_paths) == 0
        assert len(train_paths & test_paths) == 0
        assert len(val_paths & test_paths) == 0

    def test_deterministic_with_seed(self):
        samples = _make_samples(20)
        train1, val1, test1 = split_samples(samples, seed=123)
        train2, val2, test2 = split_samples(samples, seed=123)
        assert [s.path for s in train1] == [s.path for s in train2]

    def test_different_seed_different_split(self):
        samples = _make_samples(20)
        train1, _, _ = split_samples(samples, seed=1)
        train2, _, _ = split_samples(samples, seed=2)
        assert [s.path for s in train1] != [s.path for s in train2]

    def test_approximate_ratios(self):
        samples = _make_samples(100)
        train, val, test = split_samples(samples, train_ratio=0.75, val_ratio=0.125)
        total = len(samples)
        assert abs(len(train) / total - 0.75) < 0.05
        assert abs(len(val) / total - 0.125) < 0.05


# ---------------------------------------------------------------------------
# cap_samples
# ---------------------------------------------------------------------------

class TestCapSamples:
    def test_no_cap(self):
        samples = _make_samples(5)
        capped = cap_samples(samples, max_count=0, seed=42)
        assert len(capped) == len(samples)

    def test_cap_below_count(self):
        samples = _make_samples(10)
        capped = cap_samples(samples, max_count=5, seed=42)
        assert len(capped) == 5

    def test_cap_above_count(self):
        samples = _make_samples(3)
        capped = cap_samples(samples, max_count=100, seed=42)
        assert len(capped) == len(samples)

    def test_cap_deterministic(self):
        samples = _make_samples(10)
        c1 = cap_samples(samples, max_count=5, seed=42)
        c2 = cap_samples(samples, max_count=5, seed=42)
        assert [s.path for s in c1] == [s.path for s in c2]


# ---------------------------------------------------------------------------
# one_hot_labels
# ---------------------------------------------------------------------------

class TestOneHotLabelsVideo:
    def test_binary(self):
        labels = torch.tensor([0, 1, 0])
        result = one_hot_labels(labels)
        assert result.shape == (3, 2)
        assert result[0, 0].item() == 1.0
        assert result[1, 1].item() == 1.0
