"""Tests for Scripts/model_utils.py.

Note: SwinTinyPerFrameBackbone and WavLMBasePlusBackbone require downloading
pretrained weights (timm / HuggingFace).  Tests that need these are gated behind
the ``model_weights`` marker so they can be skipped in lightweight CI runs with
``pytest -m "not model_weights"``.
"""

import pytest
import torch

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

try:
    from transformers import WavLMModel
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from model_utils import (
    SwinTinyPerFrameBackbone,
    WavLMBasePlusBackbone,
    resolve_video_swin_model_name,
)


# ---------------------------------------------------------------------------
# resolve_video_swin_model_name
# ---------------------------------------------------------------------------

class TestResolveVideoSwinModelName:
    @pytest.mark.skipif(not HAS_TIMM, reason="timm not installed")
    def test_returns_string(self):
        name = resolve_video_swin_model_name()
        assert isinstance(name, str)
        assert len(name) > 0

    def test_raises_without_timm(self, monkeypatch):
        import model_utils
        monkeypatch.setattr(model_utils, "timm", None)
        with pytest.raises(ImportError):
            resolve_video_swin_model_name()


# ---------------------------------------------------------------------------
# WavLMBasePlusBackbone._collapse_to_mono
# ---------------------------------------------------------------------------

class TestCollapseToMono:
    @pytest.fixture
    def collapse(self):
        """Return the static _collapse_to_mono method without downloading weights."""
        return WavLMBasePlusBackbone._collapse_to_mono

    @pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
    def test_stereo_3d(self, collapse):
        waveform = torch.randn(2, 2, 16000)  # batch=2, channels=2, samples
        result = collapse(None, waveform)
        assert result.ndim == 2
        assert result.shape[0] == 2

    @pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
    def test_mono_3d(self, collapse):
        waveform = torch.randn(2, 1, 16000)  # batch=2, mono
        result = collapse(None, waveform)
        assert result.ndim == 2
        assert result.shape == (2, 16000)

    @pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
    def test_2d_pass_through(self, collapse):
        waveform = torch.randn(1, 16000)  # already 2D mono
        result = collapse(None, waveform)
        assert result.ndim == 2

    @pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
    def test_2d_multi_channel_collapses(self, collapse):
        # size(0) > 1 and size(1) < size(0)  => channel averaging
        waveform = torch.randn(4, 2)  # 4 channels, 2 samples
        result = collapse(None, waveform)
        # after mean(dim=0, keepdim=True) -> (1, 2)
        assert result.shape == (1, 2)


# ---------------------------------------------------------------------------
# SwinTinyPerFrameBackbone (requires weights download)
# ---------------------------------------------------------------------------

@pytest.mark.model_weights
class TestSwinTinyPerFrameBackbone:
    @pytest.fixture(scope="class")
    def backbone(self):
        return SwinTinyPerFrameBackbone(pretrained=False, frame_size=224)

    def test_forward_shape(self, backbone):
        frames = torch.randn(2, 4, 3, 224, 224)  # B=2, T=4
        out = backbone(frames)
        assert out.shape[0] == 2
        assert out.shape[1] == 4
        assert out.shape[2] == backbone.feature_dim

    def test_feature_dim_positive(self, backbone):
        assert backbone.feature_dim > 0

    def test_encoder_dim_positive(self, backbone):
        assert backbone.encoder_dim > 0
