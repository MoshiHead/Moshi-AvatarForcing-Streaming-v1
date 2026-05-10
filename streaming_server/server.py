"""
streaming_server/server.py
============================
FastAPI + WebSocket server for real-time Moshi Avatar streaming.

Binary WebSocket protocol:
  Browser → Server:
    [0x01][float32 PCM 24kHz bytes]  — microphone audio chunks
    JSON text                         — control commands

  Server → Browser:
    [0x01][JPEG bytes]               — video frame
    [0x02][float32 PCM bytes]        — Moshi audio response
    JSON text                         — status / ready / error

Control JSON commands (browser → server):
  {"type":"start",   "image_id":"<uuid>", "prompt":"<optional>"}
  {"type":"stop"}    — end of user speech turn (Moshi state preserved)
  {"type":"restart"} — full reset (new user, new conversation)
  {"type":"ping"}

Control JSON (server → browser):
  {"type":"ready"}
  {"type":"status", "msg":"..."}
  {"type":"error",  "msg":"..."}
  {"type":"pong"}
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

# ── Add project root to path before local imports ─────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
for p in [str(_ROOT),
          str(_ROOT / "moshi-inference"),
          str(_ROOT / "moshi-wav2vec-bridge"),
          str(_ROOT / "AvatarForcing-inference")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from omegaconf import OmegaConf

from streaming_server.audio_utils import bytes_to_pcm, make_audio_message
from streaming_server.video_utils import make_video_message
from streaming_server.streaming_pipeline import StreamingSession

log = logging.getLogger("server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

# ─── Configuration (set by launch_server()) ────────────────────────────────────
_cfg: dict = {}

# ─── Singleton models (loaded once at startup) ────────────────────────────────
_moshi_runner   = None
_bridge_runner  = None
_af_runner      = None
_session: Optional[StreamingSession] = None

# ─── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="Moshi Avatar Streaming Server")

STATIC_DIR = _ROOT / "static"
UPLOAD_DIR = _ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ─── Startup ──────────────────────────────────────────────────────────────────

def _load_models(cfg: dict):
    """Load all models once. Called from launch_server() or __main__."""
    global _moshi_runner, _bridge_runner, _af_runner, _session

    log.info("Loading models …")

    from unified_pipeline.moshi_runner   import MoshiRunner
    from unified_pipeline.bridge_runner  import BridgeRunner
    from unified_pipeline.avatarforcing_runner import AvatarForcingRunner

    device = cfg.get("device", "cuda")
    dtype  = torch.bfloat16

    # Moshi
    _moshi_runner = MoshiRunner(
        hf_repo      = cfg.get("moshi_hf_repo", "kyutai/moshiko-pytorch-q8"),
        moshi_weight = cfg.get("moshi_weight"),
        mimi_weight  = cfg.get("mimi_weight"),
        tokenizer    = cfg.get("moshi_tokenizer"),
        device       = device,
        dtype        = dtype,
    )
    _moshi_runner.load()

    # Bridge
    _bridge_runner = BridgeRunner(
        checkpoint_path = cfg["bridge_ckpt"],
        config_path     = cfg.get("bridge_config"),
        teacher_len     = cfg.get("teacher_len", 80),
        device          = device,
    )

    # AvatarForcing
    af_cfg_path = cfg["af_config"]
    af_config   = OmegaConf.load(af_cfg_path)
    default_cfg_path = Path(af_cfg_path).parent / "default_config.yaml"
    if default_cfg_path.exists():
        af_config = OmegaConf.merge(OmegaConf.load(str(default_cfg_path)), af_config)
    OmegaConf.update(af_config, "data.teacher_len", cfg.get("teacher_len", 80), merge=True)

    _af_runner = AvatarForcingRunner(
        af_config       = af_config,
        checkpoint_path = cfg["af_ckpt"],
        device          = torch.device(device),
        dtype           = dtype,
    )

    # Session singleton
    _session = StreamingSession(_moshi_runner, _bridge_runner, _af_runner)
    log.info("✅ All models loaded. Session ready.")


# ─── HTTP routes ──────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = STATIC_DIR / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/health")
async def health():
    return {"status": "ok", "models_loaded": _session is not None}


@app.post("/upload_image")
async def upload_image(file: UploadFile = File(...)):
    """Receive uploaded reference face image. Returns image_id."""
    ext = Path(file.filename).suffix or ".png"
    image_id = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"{image_id}{ext}"
    content = await file.read()
    save_path.write_bytes(content)
    log.info(f"Image saved: {save_path}")
    return {"image_id": image_id, "filename": save_path.name}


def _resolve_image_path(image_id: str) -> Optional[str]:
    for f in UPLOAD_DIR.iterdir():
        if f.stem == image_id:
            return str(f)
    return None


# ─── WebSocket ────────────────────────────────────────────────────────────────

DEFAULT_PROMPT = (
    "A person talking naturally, realistic facial expressions, "
    "high quality video, detailed face."
)

MOSHI_SAMPLE_RATE = 24000
FRAME_SIZE        = 1920   # 24000 / 12.5 Hz

# Per-connection state (browser sample rate, set on 'start')
_browser_sample_rate: int = MOSHI_SAMPLE_RATE


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global _browser_sample_rate   # declared at top so it can be read AND written
    await ws.accept()
    log.info(f"WebSocket connected: {ws.client}")

    if _session is None:
        await ws.send_text(json.dumps({"type": "error", "msg": "Models not loaded yet."}))
        await ws.close()
        return

    # Wire up session callbacks to this WebSocket
    async def send_video(frame_np):
        try:
            await ws.send_bytes(make_video_message(frame_np))
        except Exception:
            pass

    async def send_audio(pcm):
        try:
            await ws.send_bytes(make_audio_message(pcm))
        except Exception:
            pass

    async def send_status(msg: str):
        try:
            await ws.send_text(json.dumps({"type": "status", "msg": msg}))
        except Exception:
            pass

    _session.on_video_frame    = send_video
    _session.on_audio_response = send_audio
    _session.on_status         = send_status

    await ws.send_text(json.dumps({"type": "status", "msg": "Connected. Upload image to begin."}))

    try:
        while True:
            message = await ws.receive()

            # ── Binary: microphone audio chunk ────────────────────────────────
            if "bytes" in message and message["bytes"]:
                raw = message["bytes"]
                if len(raw) < 2:
                    continue
                msg_type = raw[0:1]
                payload  = raw[1:]

                if msg_type == b'\x01':  # mic audio
                    if _session.is_running:
                        pcm = bytes_to_pcm(payload)  # (1, N) float32
                        await _session.push_audio(pcm, browser_sr=_browser_sample_rate)

            # ── Text: control commands ─────────────────────────────────────────
            elif "text" in message and message["text"]:
                try:
                    cmd = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                cmd_type = cmd.get("type", "")

                if cmd_type == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))

                elif cmd_type == "start":
                    image_id    = cmd.get("image_id", "")
                    image_path  = _resolve_image_path(image_id)
                    if not image_path:
                        await ws.send_text(json.dumps({
                            "type": "error",
                            "msg": f"Image not found: {image_id}"
                        }))
                        continue
                    prompt = cmd.get("prompt") or DEFAULT_PROMPT
                    # Store browser sample rate for audio resampling
                    _browser_sample_rate = int(cmd.get("sample_rate", MOSHI_SAMPLE_RATE))
                    log.info(f"Browser sample rate: {_browser_sample_rate} Hz")
                    if not _session.is_running:
                        _session.start(image_path, prompt)
                        await ws.send_text(json.dumps({
                            "type": "ready",
                            "msg": "Conversation started. Speak now."
                        }))
                        log.info(f"Session started — image={image_path}")
                    else:
                        await ws.send_text(json.dumps({
                            "type": "status",
                            "msg": "Session already running."
                        }))

                elif cmd_type == "stop":
                    # End of user speech turn — preserve Moshi state
                    await _session.stop()
                    await ws.send_text(json.dumps({
                        "type": "status",
                        "msg": "Conversation paused. Moshi state preserved."
                    }))
                    log.info("Session stopped (Moshi state preserved).")

                elif cmd_type == "restart":
                    # Full reset — new user / new conversation
                    await _session.restart()
                    _af_runner.reset_streaming_cache()
                    await ws.send_text(json.dumps({
                        "type": "status",
                        "msg": "System restarted. Upload an image to begin."
                    }))
                    log.info("Full restart completed.")

    except WebSocketDisconnect:
        log.info("WebSocket disconnected.")
    except Exception as e:
        log.exception(f"WebSocket error: {e}")
    finally:
        if _session and _session.is_running:
            await _session.stop()
        _session.on_video_frame    = None
        _session.on_audio_response = None
        _session.on_status         = None


# ─── Entry point ──────────────────────────────────────────────────────────────

def launch_server(
    bridge_ckpt:   str,
    af_ckpt:       str,
    af_config:     str,
    bridge_config: Optional[str] = None,
    moshi_hf_repo: str = "kyutai/moshiko-pytorch-q8",
    moshi_weight:  Optional[str] = None,
    mimi_weight:   Optional[str] = None,
    teacher_len:   int = 80,
    device:        str = "cuda",
    port:          int = 7865,
    host:          str = "0.0.0.0",
):
    """Load models then start uvicorn. Call from the RunPod notebook."""
    import uvicorn

    global _cfg
    _cfg = dict(
        bridge_ckpt   = bridge_ckpt,
        af_ckpt       = af_ckpt,
        af_config     = af_config,
        bridge_config = bridge_config,
        moshi_hf_repo = moshi_hf_repo,
        moshi_weight  = moshi_weight,
        mimi_weight   = mimi_weight,
        teacher_len   = teacher_len,
        device        = device,
    )
    _load_models(_cfg)

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--bridge-ckpt",   required=True)
    parser.add_argument("--af-ckpt",       required=True)
    parser.add_argument("--af-config",     required=True)
    parser.add_argument("--bridge-config", default=None)
    parser.add_argument("--moshi-repo",    default="kyutai/moshiko-pytorch-q8")
    parser.add_argument("--teacher-len",   type=int, default=80)
    parser.add_argument("--device",        default="cuda")
    parser.add_argument("--port",          type=int, default=7865)
    a = parser.parse_args()
    launch_server(
        bridge_ckpt   = a.bridge_ckpt,
        af_ckpt       = a.af_ckpt,
        af_config     = a.af_config,
        bridge_config = a.bridge_config,
        moshi_hf_repo = a.moshi_repo,
        teacher_len   = a.teacher_len,
        device        = a.device,
        port          = a.port,
    )
