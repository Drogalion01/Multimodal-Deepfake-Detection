"""Tests for Scripts/train_fusion_mlp.py."""

import pytest
import torch

from train_fusion_mlp import (
    FusionEmbeddingDataset,
    FusionMLP,
    one_hot_labels,
)


# ---------------------------------------------------------------------------
# one_hot_labels
# ---------------------------------------------------------------------------

class TestOneHotLabels:
    def test_binary(self):
        labels = torch.tensor([0, 1, 0, 1])
        result = one_hot_labels(labels, num_classes=2)
        assert result.shape == (4, 2)
        assert result.dtype == torch.float32
        assert result[0].tolist() == [1.0, 0.0]
        assert result[1].tolist() == [0.0, 1.0]

    def test_multi_class(self):
        labels = torch.tensor([0, 1, 2, 3])
        result = one_hot_labels(labels, num_classes=4)
        assert result.shape == (4, 4)
        for i in range(4):
            assert result[i, i].item() == 1.0

    def test_single_element(self):
        labels = torch.tensor([0])
        result = one_hot_labels(labels, num_classes=2)
        assert result.shape == (1, 2)


# ---------------------------------------------------------------------------
# FusionEmbeddingDataset
# ---------------------------------------------------------------------------

class TestFusionEmbeddingDataset:
    def test_length(self):
        ds = FusionEmbeddingDataset(
            video_embeddings=torch.randn(8, 384),
            audio_embeddings=torch.randn(8, 768),
            labels=torch.randint(0, 2, (8,)),
        )
        assert len(ds) == 8

    def test_getitem_returns_tuple(self):
        ds = FusionEmbeddingDataset(
            video_embeddings=torch.randn(4, 384),
            audio_embeddings=torch.randn(4, 768),
            labels=torch.randint(0, 2, (4,)),
        )
        (video_emb, audio_emb), label = ds[0]
        assert video_emb.shape == (384,)
        assert audio_emb.shape == (768,)
        assert label.ndim == 0

    def test_mismatched_samples_raises(self):
        with pytest.raises(AssertionError):
            FusionEmbeddingDataset(
                video_embeddings=torch.randn(5, 384),
                audio_embeddings=torch.randn(3, 768),
                labels=torch.randint(0, 2, (5,)),
            )

    def test_mismatched_labels_raises(self):
        with pytest.raises(AssertionError):
            FusionEmbeddingDataset(
                video_embeddings=torch.randn(5, 384),
                audio_embeddings=torch.randn(5, 768),
                labels=torch.randint(0, 2, (3,)),
            )


# ---------------------------------------------------------------------------
# FusionMLP
# ---------------------------------------------------------------------------

class TestFusionMLP:
    def test_output_shape_default_dims(self):
        model = FusionMLP(video_dim=384, audio_dim=768)
        v = torch.randn(4, 384)
        a = torch.randn(4, 768)
        logits = model(v, a)
        assert logits.shape == (4, 2)

    def test_output_shape_custom_dims(self):
        model = FusionMLP(video_dim=64, audio_dim=128, dropout1=0.0, dropout2=0.0)
        v = torch.randn(2, 64)
        a = torch.randn(2, 128)
        logits = model(v, a)
        assert logits.shape == (2, 2)

    def test_single_sample(self):
        model = FusionMLP(video_dim=32, audio_dim=64, dropout1=0.0, dropout2=0.0)
        v = torch.randn(1, 32)
        a = torch.randn(1, 64)
        logits = model(v, a)
        assert logits.shape == (1, 2)

    def test_gradient_flows(self):
        model = FusionMLP(video_dim=32, audio_dim=64, dropout1=0.0, dropout2=0.0)
        v = torch.randn(2, 32, requires_grad=True)
        a = torch.randn(2, 64, requires_grad=True)
        logits = model(v, a)
        loss = logits.sum()
        loss.backward()
        assert v.grad is not None
        assert a.grad is not None
