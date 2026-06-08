"""Tests for Scripts/train_fusion_two_head_multimodal.py."""

import numpy as np
import pytest
import torch

from train_fusion_two_head_multimodal import (
    AV_TO_FOUR_CLASS,
    FOUR_CLASS_NAMES,
    PAIR_TO_FOUR_CLASS,
    FusionEmbeddingDataset,
    LearnableFrequencyFilter,
    TwoHeadMultimodalFusion,
    _build_four_class_from_two_heads,
    _build_labels_from_av_types,
    av_to_audio_label,
    av_to_video_label,
    compute_losses,
    compute_subgroup_metrics,
    get_subgroups_from_path,
    info_nce_cross_modal,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestConstants:
    def test_av_to_four_class_keys(self):
        assert set(AV_TO_FOUR_CLASS.keys()) == {"FF", "FR", "RF", "RR"}

    def test_four_class_names_length(self):
        assert len(FOUR_CLASS_NAMES) == 4

    def test_pair_to_four_class_complete(self):
        expected_keys = {(0, 0), (0, 1), (1, 0), (1, 1)}
        assert set(PAIR_TO_FOUR_CLASS.keys()) == expected_keys

    def test_pair_to_four_class_values_range(self):
        for v in PAIR_TO_FOUR_CLASS.values():
            assert 0 <= v <= 3


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

class TestAvToVideoLabel:
    @pytest.mark.parametrize("av,expected", [("FF", 1), ("FR", 1), ("RF", 0), ("RR", 0)])
    def test_known_types(self, av, expected):
        assert av_to_video_label(av) == expected


class TestAvToAudioLabel:
    @pytest.mark.parametrize("av,expected", [("FF", 1), ("RF", 1), ("FR", 0), ("RR", 0)])
    def test_known_types(self, av, expected):
        assert av_to_audio_label(av) == expected


class TestBuildLabelsFromAvTypes:
    def test_all_four_types(self):
        av_types = ["FF", "FR", "RF", "RR"]
        v_lbl, a_lbl, c4_lbl = _build_labels_from_av_types(av_types)
        assert v_lbl.tolist() == [1, 1, 0, 0]
        assert a_lbl.tolist() == [1, 0, 1, 0]
        assert c4_lbl.tolist() == [0, 1, 2, 3]

    def test_empty_list(self):
        v_lbl, a_lbl, c4_lbl = _build_labels_from_av_types([])
        assert len(v_lbl) == 0

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="Unexpected av_type"):
            _build_labels_from_av_types(["XX"])


class TestBuildFourClassFromTwoHeads:
    def test_basic_mapping(self):
        video = torch.tensor([1, 1, 0, 0])
        audio = torch.tensor([1, 0, 1, 0])
        result = _build_four_class_from_two_heads(video, audio)
        expected = [PAIR_TO_FOUR_CLASS[(1, 1)], PAIR_TO_FOUR_CLASS[(1, 0)],
                    PAIR_TO_FOUR_CLASS[(0, 1)], PAIR_TO_FOUR_CLASS[(0, 0)]]
        assert result.tolist() == expected

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="length mismatch"):
            _build_four_class_from_two_heads(torch.tensor([1]), torch.tensor([0, 1]))


# ---------------------------------------------------------------------------
# LearnableFrequencyFilter
# ---------------------------------------------------------------------------

class TestLearnableFrequencyFilter:
    def test_output_shape(self):
        filt = LearnableFrequencyFilter(d_model=64)
        x = torch.randn(4, 64)
        out = filt(x)
        assert out.shape == (4, 64)

    def test_identity_init(self):
        filt = LearnableFrequencyFilter(d_model=32)
        x = torch.randn(2, 32)
        out = filt(x)
        # scale_real=1, scale_imag=0 => identity in freq domain
        torch.testing.assert_close(out, x, atol=1e-5, rtol=1e-5)

    def test_batched_sequence_input(self):
        filt = LearnableFrequencyFilter(d_model=16)
        x = torch.randn(3, 8, 16)
        out = filt(x)
        assert out.shape == (3, 8, 16)


# ---------------------------------------------------------------------------
# TwoHeadMultimodalFusion
# ---------------------------------------------------------------------------

class TestTwoHeadMultimodalFusion:
    @pytest.fixture
    def model(self):
        return TwoHeadMultimodalFusion(
            video_dim=64, audio_dim=32, d_model=16, num_heads=4, dropout=0.0, seq_len=4
        )

    def test_forward_output_shapes(self, model):
        v = torch.randn(2, 64)
        a = torch.randn(2, 32)
        v_logits, a_logits, c4_logits, v_repr, a_repr = model(v, a)
        assert v_logits.shape == (2, 2)
        assert a_logits.shape == (2, 2)
        assert c4_logits.shape == (2, 4)
        assert v_repr.shape == (2, 16)
        assert a_repr.shape == (2, 16)

    def test_single_sample(self, model):
        v = torch.randn(1, 64)
        a = torch.randn(1, 32)
        v_logits, a_logits, c4_logits, v_repr, a_repr = model(v, a)
        assert v_logits.shape == (1, 2)
        assert c4_logits.shape == (1, 4)


# ---------------------------------------------------------------------------
# info_nce_cross_modal
# ---------------------------------------------------------------------------

class TestInfoNCE:
    def test_no_consistent_pairs_returns_zero(self):
        v = torch.randn(4, 16)
        a = torch.randn(4, 16)
        labels = torch.tensor([1, 1, 2, 2])  # no FF(0) or RR(3)
        loss = info_nce_cross_modal(v, a, labels)
        assert loss.item() == 0.0

    def test_with_consistent_pairs(self):
        v = torch.randn(4, 16)
        a = torch.randn(4, 16)
        labels = torch.tensor([0, 3, 1, 2])
        loss = info_nce_cross_modal(v, a, labels)
        assert loss.item() > 0.0

    def test_all_consistent(self):
        v = torch.randn(4, 16)
        a = torch.randn(4, 16)
        labels = torch.tensor([0, 0, 3, 3])
        loss = info_nce_cross_modal(v, a, labels)
        assert loss.item() >= 0.0


# ---------------------------------------------------------------------------
# compute_losses
# ---------------------------------------------------------------------------

class TestComputeLosses:
    def test_returns_scalar_and_dict(self):
        v_logits = torch.randn(4, 2)
        a_logits = torch.randn(4, 2)
        c4_logits = torch.randn(4, 4)
        v_labels = torch.randint(0, 2, (4,))
        a_labels = torch.randint(0, 2, (4,))
        c4_labels = torch.randint(0, 4, (4,))
        v_repr = torch.randn(4, 16)
        a_repr = torch.randn(4, 16)

        total, parts = compute_losses(
            v_logits, a_logits, c4_logits,
            v_labels, a_labels, c4_labels,
            v_repr, a_repr,
            contrastive_weight=0.1,
        )
        assert total.ndim == 0  # scalar
        assert isinstance(parts, dict)
        assert "loss_video" in parts
        assert "loss_audio" in parts
        assert "loss_four" in parts
        assert "loss_contrast" in parts

    def test_zero_contrastive_weight(self):
        v_logits = torch.randn(4, 2)
        a_logits = torch.randn(4, 2)
        c4_logits = torch.randn(4, 4)
        v_labels = torch.randint(0, 2, (4,))
        a_labels = torch.randint(0, 2, (4,))
        c4_labels = torch.randint(0, 4, (4,))
        v_repr = torch.randn(4, 16)
        a_repr = torch.randn(4, 16)

        total, parts = compute_losses(
            v_logits, a_logits, c4_logits,
            v_labels, a_labels, c4_labels,
            v_repr, a_repr,
            contrastive_weight=0.0,
        )
        assert parts["loss_contrast"] == 0.0


# ---------------------------------------------------------------------------
# get_subgroups_from_path
# ---------------------------------------------------------------------------

class TestGetSubgroupsFromPath:
    def test_boys_bangla_from_path(self):
        gender, language = get_subgroups_from_path("/data/Boys/Bangla/FF1B00_00.mp4")
        assert gender == "Boys"
        assert language == "Bangla"

    def test_girls_english_from_path(self):
        gender, language = get_subgroups_from_path("/data/Girls/English/RR0G05_00.mp4")
        assert gender == "Girls"
        assert language == "English"

    def test_from_filename_only(self):
        gender, language = get_subgroups_from_path("FF1B00_00.mp4")
        assert gender == "Boys"
        assert language == "Bangla"

    def test_english_boy_from_filename(self):
        gender, language = get_subgroups_from_path("RR0B05_00.mp4")
        assert gender == "Boys"
        assert language == "English"

    def test_unknown_fallback(self):
        gender, language = get_subgroups_from_path("x.mp4")
        assert gender == "Unknown"
        assert language == "Unknown"

    def test_girl_codes(self):
        # G and F map to Girls
        gender_g, _ = get_subgroups_from_path("FF1G00_00.mp4")
        gender_f, _ = get_subgroups_from_path("FF1F00_00.mp4")
        assert gender_g == "Girls"
        assert gender_f == "Girls"


# ---------------------------------------------------------------------------
# FusionEmbeddingDataset
# ---------------------------------------------------------------------------

class TestFusionEmbeddingDatasetTwoHead:
    def test_length(self):
        n = 10
        ds = FusionEmbeddingDataset(
            video_embeddings=torch.randn(n, 64),
            audio_embeddings=torch.randn(n, 32),
            video_labels=torch.randint(0, 2, (n,)),
            audio_labels=torch.randint(0, 2, (n,)),
            four_class_labels=torch.randint(0, 4, (n,)),
        )
        assert len(ds) == n

    def test_getitem_shapes(self):
        n = 5
        ds = FusionEmbeddingDataset(
            video_embeddings=torch.randn(n, 64),
            audio_embeddings=torch.randn(n, 32),
            video_labels=torch.randint(0, 2, (n,)),
            audio_labels=torch.randint(0, 2, (n,)),
            four_class_labels=torch.randint(0, 4, (n,)),
        )
        v, a, vl, al, c4l, path = ds[0]
        assert v.shape == (64,)
        assert a.shape == (32,)
        assert vl.ndim == 0
        assert al.ndim == 0
        assert c4l.ndim == 0
        assert isinstance(path, str)

    def test_mismatched_sizes_raises(self):
        with pytest.raises(AssertionError):
            FusionEmbeddingDataset(
                video_embeddings=torch.randn(5, 64),
                audio_embeddings=torch.randn(3, 32),
                video_labels=torch.randint(0, 2, (5,)),
                audio_labels=torch.randint(0, 2, (5,)),
                four_class_labels=torch.randint(0, 4, (5,)),
            )


# ---------------------------------------------------------------------------
# compute_subgroup_metrics
# ---------------------------------------------------------------------------

class TestComputeSubgroupMetrics:
    def test_overall_key_present(self):
        n = 20
        labels = np.random.randint(0, 4, size=n)
        preds = np.random.randint(0, 4, size=n)
        probs = np.random.rand(n, 4).astype(np.float32)
        probs = probs / probs.sum(axis=1, keepdims=True)
        paths = [f"/data/Boys/Bangla/FF1B{i:02d}_00.mp4" for i in range(n)]

        report = compute_subgroup_metrics(labels, preds, probs, paths)
        assert "Overall" in report
        assert "accuracy" in report["Overall"]

    def test_subgroup_count_matches(self):
        paths = [
            "/data/Boys/Bangla/FF1B00_00.mp4",
            "/data/Girls/English/RR0G01_00.mp4",
        ]
        labels = np.array([0, 3])
        preds = np.array([0, 3])
        probs = np.eye(4)[[0, 3]].astype(np.float32)

        report = compute_subgroup_metrics(labels, preds, probs, paths)
        assert report["Boys"]["count"] == 1
        assert report["Girls"]["count"] == 1
