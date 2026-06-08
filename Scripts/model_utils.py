import logging
import warnings

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

try:
    import timm
except ImportError:
    timm = None

try:
    from transformers import WavLMModel, AutoFeatureExtractor
except ImportError:
    WavLMModel = None
    AutoFeatureExtractor = None


def resolve_video_swin_model_name() -> str:
    if timm is None:
        raise ImportError('timm is required for the video backbone.')
    video_models = timm.list_models('*video*swin*tiny*')
    if video_models:
        return video_models[0]
    swin_models = timm.list_models('*swin*tiny*')
    if swin_models:
        return swin_models[0]
    return 'swin_tiny_patch4_window7_224'


class SwinTinyPerFrameBackbone(nn.Module):
    """2D Swin Tiny applied per-frame with learned temporal attention pooling. Not the Video Swin Transformer."""
    def __init__(self, pretrained: bool = True, frame_size: int = 224):
        super().__init__()
        if timm is None:
            raise ImportError('timm is required for the video backbone.')
        self.model_name = resolve_video_swin_model_name()
        self.model = timm.create_model(self.model_name, pretrained=pretrained, num_classes=0, global_pool='avg')
        self.sequence_output = True
        self.frame_size = frame_size

        # Infer the actual backbone feature size because some timm Swin variants
        # report a stale num_features value even though the forward output is smaller.
        self.encoder_dim = self._infer_feature_dim()

        # Temporal fusion layers should be initialized here (not in forward)
        # so they are tracked by optimizer and saved in checkpoints.
        self.temporal_dim = max(64, self.encoder_dim // 2)
        self.feature_dim = self.temporal_dim
        self.temporal_proj = nn.Linear(self.encoder_dim, self.temporal_dim)
        self.temporal_attn = nn.MultiheadAttention(self.temporal_dim, num_heads=4, batch_first=True)
        self.temporal_ln = nn.LayerNorm(self.temporal_dim)

    def _infer_feature_dim(self) -> int:
        _FALLBACK_DIM = 384
        candidate = None
        try:
            if hasattr(self.model, 'num_features') and isinstance(self.model.num_features, int):
                candidate = int(self.model.num_features)
        except (AttributeError, TypeError) as exc:
            warnings.warn(
                f"Could not read num_features from backbone: {exc}. "
                f"Will attempt inference via forward pass.",
                stacklevel=2,
            )

        try:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, self.frame_size, self.frame_size)
                was_training = self.model.training
                self.model.eval()
                output = self.model(dummy)
                if was_training:
                    self.model.train()
            if isinstance(output, torch.Tensor) and output.ndim >= 2:
                inferred = int(output.shape[-1])
                if candidate is None or candidate != inferred:
                    return inferred
                return candidate
            if candidate is not None:
                return candidate
        except (RuntimeError, ValueError) as exc:
            warnings.warn(
                f"Forward-pass feature-dim inference failed ({type(exc).__name__}: {exc}); "
                f"falling back to {_FALLBACK_DIM}.",
                stacklevel=2,
            )

        if candidate is not None:
            return candidate
        logger.warning(
            "Could not infer backbone feature dimension; using fallback %d.",
            _FALLBACK_DIM,
        )
        return _FALLBACK_DIM

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # Expect frames: [B, T, C, H, W]
        batch_size, num_frames, channels, height, width = frames.shape

        # Per-frame Swin encoding
        frames = frames.view(batch_size * num_frames, channels, height, width)
        per_frame = self.model(frames)  # [B*T, F]
        per_frame = per_frame.view(batch_size, num_frames, -1)  # [B, T, F]

        # Temporal attention pooling across frame tokens
        proj = self.temporal_proj(per_frame)  # [B, T, D]
        attn_out, _ = self.temporal_attn(proj, proj, proj)
        return self.temporal_ln(attn_out)


class WavLMBasePlusBackbone(nn.Module):
    def __init__(self, model_name: str = 'microsoft/wavlm-base-plus'):
        super().__init__()
        if WavLMModel is None or AutoFeatureExtractor is None:
            raise ImportError('transformers is required for WavLM-Base+ feature extraction.')
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = WavLMModel.from_pretrained(model_name)
        self.feature_dim = self.model.config.hidden_size
        self.sequence_output = True

    def _collapse_to_mono(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 3:
            if waveform.size(1) == 1:
                waveform = waveform[:, 0, :]
            else:
                waveform = waveform.mean(dim=1)
        elif waveform.ndim == 2 and waveform.size(0) > 1 and waveform.size(1) < waveform.size(0):
            waveform = waveform.mean(dim=0, keepdim=True)
        return waveform.contiguous()

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_values=input_values)
        hidden = outputs.last_hidden_state
        pooled = hidden.mean(dim=1)
        return pooled
