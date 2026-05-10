"""
streaming_server/audio_utils.py
================================
Audio serialization and resampling utilities for WebSocket streaming.
"""
from __future__ import annotations

import base64
import struct
import numpy as np
import torch


# ── Wire format helpers ──────────────────────────────────────────────────────

MSG_VIDEO_FRAME   = b'\x01'   # 1-byte type prefix
MSG_AUDIO_PCM     = b'\x02'
MSG_STATUS_JSON   = b'\x03'


def pcm_to_bytes(pcm: torch.Tensor) -> bytes:
    """Convert (1, N) or (N,) float32 tensor → raw bytes for WebSocket."""
    return pcm.squeeze().float().cpu().numpy().astype(np.float32).tobytes()


def bytes_to_pcm(raw: bytes, device: str = "cpu") -> torch.Tensor:
    """Convert raw float32 bytes from browser mic → (1, N) tensor at 24kHz."""
    arr = np.frombuffer(raw, dtype=np.float32)
    return torch.from_numpy(arr.copy()).unsqueeze(0).to(device)  # (1, N)


def make_audio_message(pcm: torch.Tensor) -> bytes:
    """Build binary WebSocket frame: [0x02][float32 PCM bytes]."""
    return MSG_AUDIO_PCM + pcm_to_bytes(pcm)


def resample_pcm(pcm: torch.Tensor, from_sr: int, to_sr: int) -> torch.Tensor:
    """Resample (1, N) tensor from from_sr to to_sr using torchaudio."""
    if from_sr == to_sr:
        return pcm
    import torchaudio
    return torchaudio.functional.resample(pcm, from_sr, to_sr)
