/**
 * app.js — Moshi Avatar Streaming Client
 *
 * Binary WebSocket protocol:
 *   Browser → Server:
 *     [0x01][float32 PCM bytes] = mic audio at 24kHz
 *     JSON text                 = control commands
 *
 *   Server → Browser:
 *     [0x01][JPEG bytes]        = video frame
 *     [0x02][float32 PCM bytes] = Moshi response audio
 *     JSON text                 = status / ready / error
 */

'use strict';

// ── Constants ─────────────────────────────────────────────────────────────────
const MOSHI_SAMPLE_RATE  = 24000;
const FRAME_SIZE         = 1920;   // 24000 / 12.5 Hz = 80ms per chunk
const TARGET_FPS         = 25;
const JITTER_BUFFER_MS   = 160;   // pre-buffer ~4 frames before starting playback
const JPEG_QUALITY       = 0.80;

// ── State ─────────────────────────────────────────────────────────────────────
let ws               = null;
let imageId          = null;
let isRecording      = false;
let sessionRunning   = false;
let audioCtx         = null;
let micStream        = null;
let micProcessor     = null;
let nextAudioTime    = 0;          // AudioContext scheduled time for seamless PCM

// Frame queue for smooth 25fps rendering
const frameQueue     = [];
let   renderTimer    = null;
let   frameCount     = 0;
let   audioChunkCount= 0;
let   segmentCount   = 0;
let   fpsCounter     = 0;
let   fpsLastTime    = performance.now();

// Canvas
const canvas         = document.getElementById('avatar-canvas');
const ctx2d          = canvas.getContext('2d');
const waveCanvas     = document.getElementById('waveform-canvas');
const waveCtx        = waveCanvas.getContext('2d');

// ── Logging ───────────────────────────────────────────────────────────────────
function log(msg, level = 'info') {
  const el  = document.getElementById('log-output');
  const ts  = new Date().toLocaleTimeString('en', { hour12: false });
  const div = document.createElement('div');
  div.className = `log-${level}`;
  div.textContent = `[${ts}] ${msg}`;
  el.appendChild(div);
  el.scrollTop = el.scrollHeight;
  if (el.children.length > 200) el.removeChild(el.firstChild);
}

// ── Status pill ───────────────────────────────────────────────────────────────
function setStatus(text, cls = '') {
  const pill = document.getElementById('status-pill');
  const dot  = document.getElementById('status-dot');
  const span = document.getElementById('status-text');
  pill.className = cls;
  span.textContent = text;
}

// ── UI helpers ────────────────────────────────────────────────────────────────
function setConvState(title, sub) {
  document.getElementById('conv-state-title').textContent = title;
  document.getElementById('conv-state-sub').textContent   = sub;
}

function updateStats() {
  document.getElementById('stat-frames').textContent   = frameCount;
  document.getElementById('stat-segments').textContent = segmentCount;
  document.getElementById('stat-audio').textContent    = audioChunkCount;
  document.getElementById('stat-queue').textContent    = frameQueue.length;
}

// ── WebSocket ─────────────────────────────────────────────────────────────────
function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const url   = `${proto}://${location.host}/ws`;
  log(`Connecting to ${url}`, 'info');

  ws = new WebSocket(url);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    setStatus('Connected', 'connected');
    log('WebSocket connected', 'ok');
    ping();
  };

  ws.onclose = () => {
    setStatus('Disconnected', '');
    log('WebSocket disconnected — retrying in 3s…', 'warn');
    setTimeout(connectWS, 3000);
  };

  ws.onerror = (e) => {
    log('WebSocket error', 'error');
  };

  ws.onmessage = (evt) => {
    if (typeof evt.data === 'string') {
      handleTextMessage(evt.data);
    } else {
      handleBinaryMessage(evt.data);
    }
  };
}

function sendJSON(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function ping() {
  sendJSON({ type: 'ping' });
  setTimeout(ping, 20000);
}

// ── Text messages ─────────────────────────────────────────────────────────────
function handleTextMessage(text) {
  let msg;
  try { msg = JSON.parse(text); } catch { return; }

  switch (msg.type) {
    case 'pong':
      break;
    case 'ready':
      setStatus('Running', 'running');
      sessionRunning = true;
      setConvState('Listening…', 'Speak into your microphone');
      log('Session started — avatar generating', 'ok');
      startFrameRenderer();
      break;
    case 'status':
      log(msg.msg, 'info');
      setConvState(sessionRunning ? 'Running' : 'Ready', msg.msg);
      break;
    case 'error':
      log(`Error: ${msg.msg}`, 'error');
      setStatus('Error', 'error');
      break;
    default:
      log(`Unknown: ${msg.type}`, 'warn');
  }
}

// ── Binary messages ───────────────────────────────────────────────────────────
function handleBinaryMessage(buf) {
  const view = new Uint8Array(buf);
  if (view.length < 2) return;
  const type    = view[0];
  const payload = buf.slice(1);

  if (type === 0x01) {
    // Video frame (JPEG)
    const blob = new Blob([payload], { type: 'image/jpeg' });
    const url  = URL.createObjectURL(blob);
    frameQueue.push(url);
    segmentCount = Math.floor(frameCount / 21);
    updateStats();
  } else if (type === 0x02) {
    // Moshi audio response (float32 PCM at 24kHz)
    scheduleAudioChunk(payload);
    audioChunkCount++;
    updateStats();
  }
}

// ── Video frame renderer ──────────────────────────────────────────────────────
function startFrameRenderer() {
  if (renderTimer) return;
  const interval = 1000 / TARGET_FPS;
  renderTimer = setInterval(renderNextFrame, interval);
}

function stopFrameRenderer() {
  if (renderTimer) { clearInterval(renderTimer); renderTimer = null; }
}

function renderNextFrame() {
  if (frameQueue.length === 0) return;

  // Show avatar canvas, hide idle overlay
  document.getElementById('idle-overlay').classList.add('hidden');

  const url = frameQueue.shift();
  const img = new Image();
  img.onload = () => {
    // Size canvas to match first frame
    if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
      canvas.width  = img.naturalWidth;
      canvas.height = img.naturalHeight;
    }
    ctx2d.drawImage(img, 0, 0);
    URL.revokeObjectURL(url);

    // FPS counter
    frameCount++;
    fpsCounter++;
    const now = performance.now();
    const elapsed = now - fpsLastTime;
    if (elapsed >= 1000) {
      const fps = (fpsCounter / elapsed * 1000).toFixed(1);
      document.getElementById('frame-badge').textContent = `${fps} fps`;
      fpsCounter  = 0;
      fpsLastTime = now;
    }
    updateStats();
  };
  img.onerror = () => URL.revokeObjectURL(url);
  img.src = url;
}

// ── Audio scheduling (Web Audio API) ─────────────────────────────────────────
function ensureAudioCtx() {
  if (!audioCtx) {
    // Do NOT force 24kHz — let browser use its native rate.
    // We tell the server the actual rate in the start command.
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    nextAudioTime = audioCtx.currentTime + JITTER_BUFFER_MS / 1000;
    log(`AudioContext created at ${audioCtx.sampleRate} Hz`, 'info');
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
}

function scheduleAudioChunk(arrayBuffer) {
  ensureAudioCtx();
  const f32 = new Float32Array(arrayBuffer);
  // Moshi response PCM is always at 24kHz
  const buf  = audioCtx.createBuffer(1, f32.length, MOSHI_SAMPLE_RATE);
  buf.copyToChannel(f32, 0);

  const src = audioCtx.createBufferSource();
  src.buffer = buf;
  src.connect(audioCtx.destination);

  const now = audioCtx.currentTime;
  if (nextAudioTime < now) nextAudioTime = now + JITTER_BUFFER_MS / 1000;
  src.start(nextAudioTime);
  nextAudioTime += buf.duration;
}

// ── Microphone capture ────────────────────────────────────────────────────────
// Accumulation buffer for rechunking to exactly FRAME_SIZE samples
let _micAccumBuffer = new Float32Array(0);

function _sendAudioChunk(samples) {
  // samples: Float32Array of exactly FRAME_SIZE values
  const header = new Uint8Array([0x01]);
  const pcm    = new Uint8Array(samples.buffer);
  const msg    = new Uint8Array(1 + pcm.length);
  msg.set(header, 0);
  msg.set(pcm, 1);
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(msg.buffer);
  }
}

async function startMicrophone() {
  ensureAudioCtx();
  _micAccumBuffer = new Float32Array(0);  // Reset accumulation buffer

  try {
    // Request audio WITHOUT sampleRate constraint — browsers often reject 24kHz
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      }
    });
  } catch (e) {
    log(`Mic access denied: ${e.message}`, 'error');
    return false;
  }

  const src = audioCtx.createMediaStreamSource(micStream);

  // ── ScriptProcessor: MUST use a power-of-2 buffer size ───────────────────
  // We use 4096 (valid). Samples are accumulated and rechunked to FRAME_SIZE.
  const SP_BUFFER = 4096;
  micProcessor = audioCtx.createScriptProcessor(SP_BUFFER, 1, 1);

  // Waveform visualizer
  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 512;
  const waveData  = new Float32Array(analyser.fftSize);

  src.connect(analyser);
  src.connect(micProcessor);
  micProcessor.connect(audioCtx.destination);

  micProcessor.onaudioprocess = (evt) => {
    if (!isRecording || !ws || ws.readyState !== WebSocket.OPEN) return;

    const input = evt.inputBuffer.getChannelData(0);  // Float32Array(4096)

    // Accumulate samples
    const combined = new Float32Array(_micAccumBuffer.length + input.length);
    combined.set(_micAccumBuffer);
    combined.set(input, _micAccumBuffer.length);
    _micAccumBuffer = combined;

    // Drain complete FRAME_SIZE (1920) chunks
    while (_micAccumBuffer.length >= FRAME_SIZE) {
      const chunk = _micAccumBuffer.slice(0, FRAME_SIZE);
      _micAccumBuffer = _micAccumBuffer.slice(FRAME_SIZE);
      _sendAudioChunk(chunk);
    }

    // Volume bar
    const rms = Math.sqrt(input.reduce((a, v) => a + v*v, 0) / input.length);
    document.getElementById('volume-fill').style.width = `${Math.min(rms * 600, 100)}%`;
  };

  // Waveform draw loop
  (function drawWave() {
    if (!micStream) return;
    requestAnimationFrame(drawWave);
    analyser.getFloatTimeDomainData(waveData);
    const w = waveCanvas.width, h = waveCanvas.height;
    waveCtx.clearRect(0, 0, w, h);
    waveCtx.strokeStyle = '#6366f1';
    waveCtx.lineWidth   = 1.5;
    waveCtx.beginPath();
    const slice = w / waveData.length;
    for (let i = 0; i < waveData.length; i++) {
      const x = i * slice;
      const y = (1 - (waveData[i] + 1) / 2) * h;
      i === 0 ? waveCtx.moveTo(x, y) : waveCtx.lineTo(x, y);
    }
    waveCtx.stroke();
  })();

  log(`Mic active — browser rate: ${audioCtx.sampleRate} Hz`, 'ok');
  return true;
}

function stopMicrophone() {
  if (micProcessor) { micProcessor.disconnect(); micProcessor = null; }
  if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
  document.getElementById('volume-fill').style.width = '0%';
}

// ── Image upload ──────────────────────────────────────────────────────────────
document.getElementById('image-file-input').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  await uploadImage(file);
});

// Drag and drop
const uploadZone = document.getElementById('upload-zone');
uploadZone.addEventListener('dragover', (e) => { e.preventDefault(); uploadZone.classList.add('dragover'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
uploadZone.addEventListener('drop', async (e) => {
  e.preventDefault();
  uploadZone.classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) await uploadImage(file);
});

async function uploadImage(file) {
  log(`Uploading ${file.name}…`, 'info');
  const fd = new FormData();
  fd.append('file', file);

  try {
    const res  = await fetch('/upload_image', { method: 'POST', body: fd });
    const data = await res.json();
    imageId    = data.image_id;

    // Show preview
    const previewImg = document.getElementById('preview-img');
    previewImg.src   = URL.createObjectURL(file);
    document.getElementById('image-preview').style.display = 'block';

    // Enable mic button
    document.getElementById('mic-btn').disabled = false;
    setConvState('Ready to Talk', 'Press the mic button to start');
    log(`Image ready: ${data.filename}`, 'ok');
  } catch (err) {
    log(`Upload failed: ${err.message}`, 'error');
  }
}

// ── Mic button ────────────────────────────────────────────────────────────────
document.getElementById('mic-btn').addEventListener('click', async () => {
  if (!imageId) { log('Upload an image first', 'warn'); return; }

  if (!isRecording) {
    // Start recording
    const ok = await startMicrophone();
    if (!ok) return;

    isRecording = true;
    document.getElementById('mic-btn').classList.add('recording');
    document.getElementById('mic-btn').textContent = '⏹';

    // Start session if not running
    if (!sessionRunning) {
      sendJSON({
        type:        'start',
        image_id:    imageId,
        sample_rate: audioCtx ? audioCtx.sampleRate : MOSHI_SAMPLE_RATE,
      });
      log('Starting session…', 'info');
    } else {
      log('Continuing conversation…', 'info');
    }
  } else {
    // Stop recording but keep session alive (Moshi state preserved)
    stopMicrophone();
    isRecording = false;
    document.getElementById('mic-btn').classList.remove('recording');
    document.getElementById('mic-btn').textContent = '🎤';
    setConvState('Paused', 'Click mic to continue speaking');
    log('Microphone stopped. Session state preserved.', 'info');
  }
});

// ── Restart button ────────────────────────────────────────────────────────────
document.getElementById('restart-btn').addEventListener('click', async () => {
  if (!confirm('Reset all state? The current conversation will end.')) return;

  // Stop mic if running
  if (isRecording) {
    stopMicrophone();
    isRecording = false;
    document.getElementById('mic-btn').classList.remove('recording');
    document.getElementById('mic-btn').textContent = '🎤';
  }

  // Clear frame queue and stop renderer
  frameQueue.length = 0;
  stopFrameRenderer();

  // Reset canvas
  ctx2d.clearRect(0, 0, canvas.width, canvas.height);
  document.getElementById('idle-overlay').classList.remove('hidden');

  // Reset audio scheduler
  nextAudioTime = 0;

  // Reset state
  imageId        = null;
  sessionRunning = false;
  frameCount     = 0;
  audioChunkCount= 0;
  segmentCount   = 0;

  // Reset image preview
  document.getElementById('image-preview').style.display = 'none';
  document.getElementById('preview-img').src = '';
  document.getElementById('image-file-input').value = '';

  // Disable mic button
  document.getElementById('mic-btn').disabled = true;

  // Stats reset
  updateStats();
  setStatus('Connected', 'connected');
  setConvState('Upload Image First', 'Select a face image above to begin');
  document.getElementById('frame-badge').textContent = '0 fps';

  // Tell server to fully reset
  sendJSON({ type: 'restart' });
  log('System restarted — ready for next user', 'ok');
});

// ── Init ──────────────────────────────────────────────────────────────────────
connectWS();
log('Moshi Avatar Client loaded', 'ok');
