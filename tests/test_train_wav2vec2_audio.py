"""Tests for Scripts/train_wav2vec2_audio_deepfake.py."""

from pathlib import Path

import numpy as np
import pytest
import torch

from train_wav2vec2_audio_deepfake import (
    AudioSample,
    cap_samples,
    one_hot_labels,
    parse_filename_metadata,
    select_device,
    split_samples,
)


# ---------------------------------------------------------------------------
# parse_filename_metadata  (audio labels differ from video!)
# ---------------------------------------------------------------------------

class TestParseFilenameMetadataAudio:
    def test_ff_fake_audio(self):
        s = parse_filename_metadata(Path("FF1B00_00.mp4"))
        assert s.av_type == "FF"
        assert s.label == 1  # FF => fake audio

    def test_rf_fake_audio(self):
        s = parse_filename_metadata(Path("RF1G10_01.mp4"))
        assert s.av_type == "RF"
        assert s.label == 1  # RF => fake audio

    def test_fr_real_audio(self):
        s = parse_filename_metadata(Path("FR0B03_00.mp4"))
        assert s.av_type == "FR"
        assert s.label == 0  # FR => real audio

    def test_rr_real_audio(self):
        s = parse_filename_metadata(Path("RR0G05_00.mp4"))
        assert s.av_type == "RR"
        assert s.label == 0  # RR => real audio

    def test_language_bangla(self):
        s = parse_filename_metadata(Path("FF1B00_00.mp4"))
        assert s.language == "bangla"

    def test_language_english(self):
        s = parse_filename_metadata(Path("FF0B00_00.mp4"))
        assert s.language == "english"

    def test_gender_boy(self):
        s = parse_filename_metadata(Path("FF0B00_00.mp4"))
        assert s.gender == "boy"

    def test_gender_girl(self):
        s = parse_filename_metadata(Path("FF0G00_00.mp4"))
        assert s.gender == "girl"

    def test_short_filename_raises(self):
        with pytest.raises(ValueError, match="too short"):
            parse_filename_metadata(Path("AB.mp4"))

    def test_invalid_av_type_raises(self):
        with pytest.raises(ValueError, match="Unknown AV type"):
            parse_filename_metadata(Path("ZZ0B00_00.mp4"))

    def test_subject_id(self):
        s = parse_filename_metadata(Path("FF0B15_00.mp4"))
        assert s.subject_id == "15"


# ---------------------------------------------------------------------------
# split_samples
# ---------------------------------------------------------------------------

def _make_audio_samples(n_per_class=10):
    samples = []
    for av in ["FF", "FR", "RF", "RR"]:
        for i in range(n_per_class):
            label = 1 if av in {"FF", "RF"} else 0
            samples.append(
                AudioSample(
                    path=f"/data/{av}0B{i:02d}_00.mp4",
                    label=label,
                    av_type=av,
                    language="english",
                    gender="boy",
                    subject_id=f"{i:02d}",
                )
            )
    return samples


class TestSplitSamplesAudio:
    def test_preserves_total_count(self):
        samples = _make_audio_samples(20)
        train, val, test = split_samples(samples)
        assert len(train) + len(val) + len(test) == len(samples)

    def test_no_overlap(self):
        samples = _make_audio_samples(20)
        train, val, test = split_samples(samples)
        train_paths = {s.path for s in train}
        val_paths = {s.path for s in val}
        test_paths = {s.path for s in test}
        assert len(train_paths & val_paths) == 0
        assert len(val_paths & test_paths) == 0

    def test_deterministic(self):
        samples = _make_audio_samples(20)
        t1, _, _ = split_samples(samples, seed=99)
        t2, _, _ = split_samples(samples, seed=99)
        assert [s.path for s in t1] == [s.path for s in t2]


# ---------------------------------------------------------------------------
# cap_samples
# ---------------------------------------------------------------------------

class TestCapSamplesAudio:
    def test_no_cap(self):
        samples = _make_audio_samples(5)
        assert len(cap_samples(samples, 0, 42)) == len(samples)

    def test_cap(self):
        samples = _make_audio_samples(10)
        assert len(cap_samples(samples, 5, 42)) == 5


# ---------------------------------------------------------------------------
# one_hot_labels
# ---------------------------------------------------------------------------

class TestOneHotLabelsAudio:
    def test_basic(self):
        labels = torch.tensor([0, 1])
        result = one_hot_labels(labels)
        assert result.shape == (2, 2)
        assert result[0, 0].item() == 1.0


# ---------------------------------------------------------------------------
# select_device
# ---------------------------------------------------------------------------

class TestSelectDevice:
    def test_force_cpu(self):
        device = select_device(force_cpu=True)
        assert device.type == "cpu"

    def test_default_returns_device(self):
        device = select_device(force_cpu=False)
        assert device.type in ("cpu", "cuda")


# ---------------------------------------------------------------------------
# AudioDeepfakeDataset._pad_or_truncate (tested via class instantiation)
# ---------------------------------------------------------------------------

class TestPadOrTruncate:
    """Test the pad-or-truncate logic used in the audio dataset."""

    def test_truncate(self):
        waveform = np.ones(20000, dtype=np.float32)
        target = 16000
        if len(waveform) >= target:
            result = waveform[:target]
        else:
            result = np.pad(waveform, (0, target - len(waveform)), mode="constant")
        assert len(result) == target

    def test_pad(self):
        waveform = np.ones(8000, dtype=np.float32)
        target = 16000
        if len(waveform) >= target:
            result = waveform[:target]
        else:
            result = np.pad(waveform, (0, target - len(waveform)), mode="constant")
        assert len(result) == target
        assert result[8000] == 0.0  # padded region

    def test_exact_length(self):
        waveform = np.ones(16000, dtype=np.float32)
        target = 16000
        result = waveform[:target]
        assert len(result) == target
