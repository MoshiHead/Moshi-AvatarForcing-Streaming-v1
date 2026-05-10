"""
streaming_server/streaming_pipeline.py
========================================
Async streaming orchestrator.

Three asyncio workers connected by queues:

  audio_in_queue  →  [Moshi Worker]  →  token_queue + moshi_pcm_queue
  token_queue     →  [Bridge Worker] →  emb_queue
  emb_queue       →  [AF Worker]     →  frame_queue

All GPU work runs in a single ThreadPoolExecutor to avoid GPU contention.

Restart:
  Call session.stop() → clears all queues → resets all model states
  Then call session.start() again to begin a new conversation.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

log = logging.getLogger("streaming_pipeline")

# Single GPU executor shared across all sessions (single-user server)
_GPU_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu_worker")


async def _in_thread(fn, *args):
    """Run a blocking GPU function in the GPU thread without blocking the event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_GPU_EXECUTOR, fn, *args)


# ─── Moshi Streaming Session ──────────────────────────────────────────────────

class MoshiStreamingSession:
    """
    Maintains a persistent InferenceState across the entire conversation.
    Call process_chunk() for every 80ms audio frame.
    Call reset() on conversation restart.
    """

    def __init__(self, runner):
        self.runner = runner
        self._state = None
        self._first_step = True

    def start(self):
        """Create InferenceState (call once per conversation)."""
        from moshi.run_inference import InferenceState  # noqa

        ci  = self.runner._checkpoint_info
        mimi = self.runner._mimi
        lm   = self.runner._lm
        dev  = torch.device(self.runner.device)

        self._state = InferenceState(
            ci, mimi, self.runner._text_tokenizer, lm,
            batch_size=1,
            cfg_coef=1.0,
            device=dev,
            **ci.lm_gen_config,
        )
        self._first_step = True
        log.info("[MoshiSession] InferenceState created.")

    def reset(self):
        """Destroy current state — call start() to begin a new conversation."""
        self._state = None
        self._first_step = True
        log.info("[MoshiSession] Reset.")

    def process_chunk(self, chunk: torch.Tensor):
        """
        Process one 80ms audio frame (1920 samples @ 24kHz).
        Returns MoshiStep or None (None during warm-up).
        chunk: (1, 1, frame_size) float32 on CPU
        """
        from unified_pipeline.moshi_runner import MoshiStep  # noqa

        if self._state is None:
            return None

        mimi = self.runner._mimi
        dev  = torch.device(self.runner.device)
        chunk = chunk.to(dev)

        with torch.no_grad():
            codes = mimi.encode(chunk)   # (1, n_codebooks, 1)

            if self._first_step:
                tokens = self._state.lm_gen.step(codes)
                self._first_step = False
                # During warmup the LM delay returns None — skip decode
                if tokens is None:
                    return None

            tokens = self._state.lm_gen.step(codes)  # (1, dep_q+1, 1)

            if tokens is None:
                return None

            text_tok   = tokens[:, 0, 0]
            audio_toks = tokens[:, 1:, :]           # (1, 8, 1)

            pcm_chunk = mimi.decode(audio_toks).cpu()
            pcm_chunk = pcm_chunk.squeeze(1)         # (1, frame_size)

        return MoshiStep(
            audio_tokens = audio_toks[:, :, 0].cpu(),   # (1, 8)
            text_token   = int(text_tok[0].item()),
            pcm_chunk    = pcm_chunk,
        )


# ─── Streaming Session ─────────────────────────────────────────────────────────

class StreamingSession:
    """
    Holds all state for one active conversation.
    Created once per server lifetime (singleton), reused via restart().
    """

    # Queue sizes — keep generous to absorb processing spikes
    AUDIO_Q_SIZE  = 200   # ~200 × 80ms = 16s buffer
    TOKEN_Q_SIZE  = 400
    EMB_Q_SIZE    = 8
    FRAME_Q_SIZE  = 120   # ~5s at 25fps

    def __init__(self, moshi_runner, bridge_runner, af_runner):
        self.moshi_runner  = moshi_runner
        self.bridge_runner = bridge_runner
        self.af_runner     = af_runner

        self.moshi_session = MoshiStreamingSession(moshi_runner)

        # Queues
        self.audio_in_queue  = asyncio.Queue(maxsize=self.AUDIO_Q_SIZE)
        self.token_queue     = asyncio.Queue(maxsize=self.TOKEN_Q_SIZE)
        self.moshi_pcm_queue = asyncio.Queue(maxsize=self.TOKEN_Q_SIZE)
        self.emb_queue       = asyncio.Queue(maxsize=self.EMB_Q_SIZE)
        self.frame_queue     = asyncio.Queue(maxsize=self.FRAME_Q_SIZE)

        # Control
        self.stop_event  = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

        # AvatarForcing image state (cached per session start)
        self._image_path:    Optional[str]          = None
        self._prompt:        str                    = ""
        self._af_image_lat:  Optional[torch.Tensor] = None  # cached VAE latent
        self._last_frame_lat: Optional[torch.Tensor] = None # for continuity

        # Output callbacks set by server.py
        self.on_video_frame:   Optional[Callable] = None
        self.on_audio_response:Optional[Callable] = None
        self.on_status:        Optional[Callable] = None

        # Stats
        self.segment_count   = 0
        self.frame_count     = 0
        self.is_running      = False

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self, image_path: str, prompt: str):
        """Start workers for a new conversation."""
        if self.is_running:
            return
        self.is_running   = True
        self._image_path  = image_path
        self._prompt      = prompt
        self._af_image_lat = None
        self._last_frame_lat = None
        self.segment_count = 0
        self.frame_count   = 0

        self.stop_event.clear()
        self._clear_queues()
        self._pcm_accum = None   # reset audio accumulation buffer
        self.bridge_runner.reset()

        # Start Moshi persistent session
        self.moshi_session.start()

        # Launch workers
        self._tasks = [
            asyncio.create_task(self._moshi_worker(),  name="moshi_worker"),
            asyncio.create_task(self._bridge_worker(), name="bridge_worker"),
            asyncio.create_task(self._af_worker(),     name="af_worker"),
            asyncio.create_task(self._output_worker(), name="output_worker"),
        ]
        log.info("[StreamingSession] Started.")

    async def stop(self):
        """Gracefully stop all workers (end of user speech turn — do NOT reset Moshi state)."""
        if not self.is_running:
            return
        self.stop_event.set()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        self.is_running = False
        log.info("[StreamingSession] Stopped (Moshi state preserved).")

    async def restart(self):
        """
        Full reset — called when user presses Restart button.
        Tears down everything and resets Moshi LM state.
        """
        await self.stop()
        self.moshi_session.reset()
        self._af_image_lat    = None
        self._last_frame_lat  = None
        self.segment_count    = 0
        self.frame_count      = 0
        self._clear_queues()
        self.bridge_runner.reset()
        log.info("[StreamingSession] Full restart — all state cleared.")

    def _clear_queues(self):
        for q in (self.audio_in_queue, self.token_queue, self.moshi_pcm_queue,
                  self.emb_queue, self.frame_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break

    # ── Audio input entry point ───────────────────────────────────────────────

    async def push_audio(self, pcm: torch.Tensor, browser_sr: int = 24000):
        """
        Called by WebSocket handler for each incoming mic audio chunk.
        Handles any input chunk size and sample rate:
          1. Resample from browser_sr → 24000 Hz if needed
          2. Accumulate into internal buffer
          3. Drain complete FRAME_SIZE=1920 chunks into audio_in_queue
        pcm: (1, N) float32
        """
        import torchaudio

        # 1. Resample if browser sample rate differs from Moshi's 24kHz
        if browser_sr != 24000:
            pcm = torchaudio.functional.resample(pcm, browser_sr, 24000)

        # 2. Accumulate into internal PCM buffer
        if not hasattr(self, '_pcm_accum') or self._pcm_accum is None:
            self._pcm_accum = pcm  # (1, N)
        else:
            self._pcm_accum = torch.cat([self._pcm_accum, pcm], dim=-1)

        # 3. Drain complete FRAME_SIZE=1920 chunks
        FRAME = 1920
        while self._pcm_accum.shape[-1] >= FRAME:
            chunk = self._pcm_accum[:, :FRAME].unsqueeze(0)   # (1, 1, 1920)
            self._pcm_accum = self._pcm_accum[:, FRAME:]
            try:
                self.audio_in_queue.put_nowait(chunk)
            except asyncio.QueueFull:
                log.warning("[StreamingSession] audio_in_queue full — dropping chunk")


    # ── Worker: Moshi ─────────────────────────────────────────────────────────

    async def _moshi_worker(self):
        log.info("[MoshiWorker] Started.")
        try:
            while not self.stop_event.is_set():
                try:
                    chunk = await asyncio.wait_for(
                        self.audio_in_queue.get(), timeout=0.2
                    )
                except asyncio.TimeoutError:
                    continue

                # Run on GPU thread
                step = await _in_thread(self.moshi_session.process_chunk, chunk)

                if step is None:
                    continue

                # Fan out to both queues
                try:
                    self.token_queue.put_nowait(step)
                    self.moshi_pcm_queue.put_nowait(step.pcm_chunk)
                except asyncio.QueueFull:
                    log.warning("[MoshiWorker] output queue full")

        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.exception(f"[MoshiWorker] Error: {e}")
        log.info("[MoshiWorker] Stopped.")

    # ── Worker: Bridge ────────────────────────────────────────────────────────

    async def _bridge_worker(self):
        log.info("[BridgeWorker] Started.")
        try:
            while not self.stop_event.is_set():
                try:
                    step = await asyncio.wait_for(
                        self.token_queue.get(), timeout=0.2
                    )
                except asyncio.TimeoutError:
                    continue

                # Push tokens — bridge accumulates internally
                audio_emb = await _in_thread(
                    self.bridge_runner.push_tokens, step.audio_tokens
                )

                if audio_emb is not None:
                    try:
                        self.emb_queue.put_nowait(audio_emb)
                        log.info(f"[BridgeWorker] Emitting segment {self.segment_count} "
                                 f"audio_emb {audio_emb.shape}")
                    except asyncio.QueueFull:
                        log.warning("[BridgeWorker] emb_queue full — dropping segment")

            # Flush remaining tokens on stop
            log.info("[BridgeWorker] Flushing remaining tokens …")
            audio_emb = await _in_thread(self.bridge_runner.flush)
            if audio_emb is not None:
                try:
                    self.emb_queue.put_nowait(audio_emb)
                except asyncio.QueueFull:
                    pass
            # Sentinel to tell AF worker we're done
            await self.emb_queue.put(None)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.exception(f"[BridgeWorker] Error: {e}")
        log.info("[BridgeWorker] Stopped.")

    # ── Worker: AvatarForcing ─────────────────────────────────────────────────

    async def _af_worker(self):
        log.info("[AFWorker] Started.")
        try:
            while True:
                try:
                    audio_emb = await asyncio.wait_for(
                        self.emb_queue.get(), timeout=0.5
                    )
                except asyncio.TimeoutError:
                    if self.stop_event.is_set():
                        break
                    continue

                # None = sentinel from bridge worker → we're done
                if audio_emb is None:
                    break

                seg_idx = self.segment_count
                self.segment_count += 1

                t0 = time.time()
                frames_np = await _in_thread(
                    self._generate_segment, audio_emb, seg_idx
                )
                elapsed = time.time() - t0
                n_frames = frames_np.shape[0]
                log.info(f"[AFWorker] Segment {seg_idx}: {n_frames} frames in {elapsed:.2f}s "
                         f"({n_frames/elapsed:.1f} fps)")

                # Push frames to output queue
                for frame in frames_np:
                    try:
                        self.frame_queue.put_nowait(frame)
                    except asyncio.QueueFull:
                        log.warning("[AFWorker] frame_queue full — dropping frame")

                if self.stop_event.is_set():
                    break

        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.exception(f"[AFWorker] Error: {e}")

        # Sentinel: tell output worker no more frames
        await self.frame_queue.put(None)
        log.info("[AFWorker] Stopped.")

    def _generate_segment(self, audio_emb: torch.Tensor, seg_idx: int) -> np.ndarray:
        """
        Blocking GPU call — runs in _GPU_EXECUTOR.
        Uses last generated frame as initial_latent for visual continuity.
        """
        return self.af_runner.generate_segment_streaming(
            image_path   = self._image_path,
            audio_emb    = audio_emb,
            prompt       = self._prompt,
            seg_idx      = seg_idx,
        )

    # ── Worker: Output (video frames + audio) ─────────────────────────────────

    async def _output_worker(self):
        """
        Delivers video frames and audio PCM chunks to the WebSocket.
        Video: sent immediately as JPEG binary frames.
        Audio: pulled from moshi_pcm_queue and interleaved.
        """
        log.info("[OutputWorker] Started.")
        FPS = 25
        frame_interval = 1.0 / FPS

        try:
            while True:
                frame = await self.frame_queue.get()

                if frame is None:  # end sentinel
                    break

                # Send video frame
                if self.on_video_frame:
                    await self.on_video_frame(frame)
                self.frame_count += 1

                # Drain any available PCM and send it
                if self.on_audio_response:
                    while True:
                        try:
                            pcm = self.moshi_pcm_queue.get_nowait()
                            await self.on_audio_response(pcm)
                        except asyncio.QueueEmpty:
                            break

                # Pace to ~25 FPS (frames arrive in batches of 21; spread them out)
                await asyncio.sleep(frame_interval)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.exception(f"[OutputWorker] Error: {e}")
        log.info("[OutputWorker] Stopped.")
