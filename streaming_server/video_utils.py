"""
streaming_server/video_utils.py
================================
JPEG frame encoding for WebSocket streaming.
Binary frame: [0x01][JPEG bytes]
"""
from __future__ import annotations

import io
import numpy as np
from PIL import Image

MSG_VIDEO_FRAME = b'\x01'


def frame_to_jpeg_bytes(frame_np: np.ndarray, quality: int = 80) -> bytes:
    """
    Encode (H, W, 3) uint8 numpy frame → JPEG bytes.
    Uses PIL which is fast and available everywhere.
    """
    img = Image.fromarray(frame_np, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def make_video_message(frame_np: np.ndarray, quality: int = 80) -> bytes:
    """Build binary WebSocket frame: [0x01][JPEG bytes]."""
    return MSG_VIDEO_FRAME + frame_to_jpeg_bytes(frame_np, quality)
