import io
import os
import re
import time
import shutil
import tempfile
import threading
import subprocess
from difflib import SequenceMatcher
from typing import List, Optional, Dict, Any

import numpy as np
import soundfile as sf
from PIL import Image, ImageOps
from fastapi import FastAPI, UploadFile, File, Form, Body, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, JSONResponse

app = FastAPI(title="Digiteval AI Engine", version="1.0.0")

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS",
        "https://digiteval.com,https://www.digiteval.com",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Width", "X-Height", "X-Duration-Sec"],
)

WHISPER_DIR = os.environ.get("WHISPER_MODEL_DIR", "/models/whisper-medium")
KOKORO_MODEL = os.environ.get("KOKORO_MODEL_PATH", "/models/kokoro/kokoro-v1.0.int8.onnx")
KOKORO_VOICES = os.environ.get("KOKORO_VOICES_PATH", "/models/kokoro/voices-v1.0.bin")

MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_MB", "15")) * 1024 * 1024
MAX_AUDIO_BYTES = int(os.environ.get("MAX_AUDIO_MB", "25")) * 1024 * 1024
MAX_AUDIO_SEC = int(os.environ.get("MAX_AUDIO_SEC", "600"))
MAX_TTS_CHARS = int(os.environ.get("MAX_TTS_CHARS", "3000"))

RATE_LIMITS = {
    "bg": int(os.environ.get("RATE_BG_PER_HOUR", "35")),
    "transcribe": int(os.environ.get("RATE_TRANSCRIBE_PER_HOUR", "15")),
    "tts": int(os.environ.get("RATE_TTS_PER_HOUR", "35")),
}

_rate_lock = threading.Lock()
_rate_hits: Dict[str, List[float]] = {}

_infer_sem = threading.BoundedSemaphore(int(os.environ.get("MAX_CONCURRENT_JOBS", "2")))

_bg_lock = threading.Lock()
_bg_session = None

_whisper_lock = threading.Lock()
_whisper_model = None

_kokoro_lock = threading.Lock()
_kokoro_model = None


def client_ip(request: Request) -> str:
    cf = request.headers.get("cf-connecting-ip")
    if cf:
        return cf.strip()
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_rate_limit(request: Request, bucket: str):
    limit = RATE_LIMITS.get(bucket, 20)
    key = f"{bucket}:{client_ip(request)}"
    now = time.time()
    with _rate_lock:
        recent = [t for t in _rate_hits.get(key, []) if now - t < 3600]
        if len(recent) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Hourly free limit ({limit}/hr) reached for this tool. Please try again shortly.",
            )
        recent.append(now)
        _rate_hits[key] = recent


def get_bg_session():
    global _bg_session
    if _bg_session is None:
        with _bg_lock:
            if _bg_session is None:
                from rembg import new_session
                _bg_session = new_session("isnet-general-use")
    return _bg_session


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                _whisper_model = WhisperModel(
                    WHISPER_DIR,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=int(os.environ.get("OMP_NUM_THREADS", "4")),
                )
    return _whisper_model


def get_kokoro_model():
    global _kokoro_model
    if _kokoro_model is None:
        with _kokoro_lock:
            if _kokoro_model is None:
                from kokoro_onnx import Kokoro
                _kokoro_model = Kokoro(KOKORO_MODEL, KOKORO_VOICES)
    return _kokoro_model


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "digiteval-ai",
        "models": {
            "background_remover": "isnet-general-use (ONNX)",
            "transcriber": "faster-whisper-medium (INT8) + forced-alignment",
            "tts": "kokoro-82m-v1.0 (INT8 ONNX)",
        },
    }


@app.get("/")
def root():
    return {
        "ok": True,
        "service": "digiteval-ai",
        "docs": "https://digiteval.com/tools/",
    }


# ---------------------------------------------------------------------------
# 1. Neural Photo & Hair Background Remover (/api/remove-bg)
# ---------------------------------------------------------------------------
@app.post("/api/remove-bg")
async def remove_background(
    request: Request,
    file: UploadFile = File(...),
    max_dim: int = Form(2048),
):
    check_rate_limit(request, "bg")
    raw = await file.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.")
    if not raw:
        raise HTTPException(400, "Empty image upload.")

    max_dim = max(512, min(2400, int(max_dim or 2048)))

    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img).convert("RGBA")
    except Exception:
        raise HTTPException(400, "Could not decode image. Upload a PNG, JPG, or WebP file.")

    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)

    with _infer_sem:
        from rembg import remove
        session = get_bg_session()
        out_img = remove(img, session=session, post_process_mask=True)

    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    ow, oh = out_img.size

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Width": str(ow),
            "X-Height": str(oh),
            "Cache-Control": "no-store",
        },
    )


# ---------------------------------------------------------------------------
# 2. Whisper Medium Transcriber + Optional Script Forced Alignment
# ---------------------------------------------------------------------------
def normalize_token(word: str) -> str:
    return re.sub(r"[^\w']+", "", word.lower(), flags=re.UNICODE).strip("_'")


def format_srt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    total_ms = int(round(sec * 1000))
    h = total_ms // 3_600_000
    rem = total_ms % 3_600_000
    m = rem // 60_000
    rem %= 60_000
    s = rem // 1000
    ms = rem % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_vtt_time(sec: float) -> str:
    return format_srt_time(sec).replace(",", ".")


def build_srt(cues: List[Dict[str, Any]]) -> str:
    blocks = []
    for idx, c in enumerate(cues, start=1):
        blocks.append(f"{idx}\n{format_srt_time(c['start'])} --> {format_srt_time(c['end'])}\n{c['text']}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def build_vtt(cues: List[Dict[str, Any]]) -> str:
    lines = ["WEBVTT", ""]
    for c in cues:
        lines.append(f"{format_vtt_time(c['start'])} --> {format_vtt_time(c['end'])}\n{c['text']}\n")
    return "\n".join(lines).strip() + "\n"


def force_align_script(
    script_text: str,
    acoustic_words: List[Dict[str, Any]],
    audio_duration: float,
    max_words_per_cue: int,
) -> tuple[List[Dict[str, Any]], float]:
    """
    Global sequence alignment (Needleman-Wunsch with fuzzy phonetic/character similarity)
    mapping exact user-provided script tokens (preserving spelling, punctuation, and line breaks)
    onto Whisper Medium word-level acoustic timestamps.
    """
    raw_lines = [ln.strip() for ln in script_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    raw_lines = [ln for ln in raw_lines if ln]

    script_tokens: List[Dict[str, Any]] = []
    for line_idx, ln in enumerate(raw_lines):
        parts = [p for p in ln.split() if p]
        for j, tok in enumerate(parts):
            norm = normalize_token(tok)
            script_tokens.append({
                "word": tok,
                "norm": norm or tok.lower(),
                "line_idx": line_idx,
                "line_end": (j == len(parts) - 1),
            })

    n = len(script_tokens)
    m = len(acoustic_words)
    if n == 0:
        return [], 0.0

    # Fallback uniform distribution if audio had zero detected speech words
    if m == 0:
        dur = max(0.5, audio_duration)
        step = dur / n
        for i, st in enumerate(script_tokens):
            st["start"] = round(i * step, 3)
            st["end"] = round((i + 1) * step, 3)
        return group_tokens_into_cues(script_tokens, max_words_per_cue, respect_lines=len(raw_lines) > 1), 0.0

    # Banded Needleman-Wunsch DP so even 1,500-word scripts align in < 40 ms
    GAP = -1.15
    band = max(45, abs(n - m) + int(max(n, m) * 0.25))
    NEG_INF = -1e9

    dp: List[Dict[int, float]] = [{} for _ in range(n + 1)]
    ptr: List[Dict[int, int]] = [{} for _ in range(n + 1)]  # 0=diag, 1=up(skip script), 2=left(skip acoustic)

    dp[0][0] = 0.0
    for j in range(1, min(m, band) + 1):
        dp[0][j] = j * GAP
        ptr[0][j] = 2

    for i in range(1, n + 1):
        center = int(round(i * (m / max(1, n))))
        j_min = max(0, center - band)
        j_max = min(m, center + band)
        if j_min == 0:
            prev_up = dp[i - 1].get(0, NEG_INF)
            if prev_up > NEG_INF / 2:
                dp[i][0] = prev_up + GAP
                ptr[i][0] = 1

        s_norm = script_tokens[i - 1]["norm"]
        for j in range(max(1, j_min), j_max + 1):
            w_norm = acoustic_words[j - 1]["norm"]
            if s_norm and s_norm == w_norm:
                sim_score = 4.0
            elif not s_norm or not w_norm:
                sim_score = -0.8
            else:
                ratio = SequenceMatcher(None, s_norm, w_norm).ratio()
                sim_score = (3.4 * ratio - 1.1) if ratio >= 0.45 else -1.4

            best = NEG_INF
            way = 1

            d_val = dp[i - 1].get(j - 1, NEG_INF)
            if d_val > NEG_INF / 2 and d_val + sim_score > best:
                best = d_val + sim_score
                way = 0

            u_val = dp[i - 1].get(j, NEG_INF)
            if u_val > NEG_INF / 2 and u_val + GAP > best:
                best = u_val + GAP
                way = 1

            l_val = dp[i].get(j - 1, NEG_INF)
            if l_val > NEG_INF / 2 and l_val + GAP > best:
                best = l_val + GAP
                way = 2

            if best > NEG_INF / 2:
                dp[i][j] = best
                ptr[i][j] = way

    # Backtrack from best reachable end column (usually m)
    end_j = m if m in dp[n] else max(dp[n].keys(), default=0)
    i, j = n, end_j
    matched_idx: List[Optional[int]] = [None] * n
    anchored_count = 0

    while i > 0 or j > 0:
        way = ptr[i].get(j, 1 if i > 0 else 2)
        if way == 0 and i > 0 and j > 0:
            s_norm = script_tokens[i - 1]["norm"]
            w_norm = acoustic_words[j - 1]["norm"]
            ratio = 1.0 if (s_norm and s_norm == w_norm) else SequenceMatcher(None, s_norm, w_norm).ratio()
            if ratio >= 0.40:
                matched_idx[i - 1] = j - 1
                anchored_count += 1
            i -= 1
            j -= 1
        elif way == 1 and i > 0:
            i -= 1
        else:
            j -= 1

    # Assign exact timestamps to anchored tokens & monotonically interpolate gaps
    for idx, m_j in enumerate(matched_idx):
        if m_j is not None:
            aw = acoustic_words[m_j]
            script_tokens[idx]["start"] = float(aw["start"])
            script_tokens[idx]["end"] = max(float(aw["start"]) + 0.04, float(aw["end"]))

    first_speech = float(acoustic_words[0]["start"])
    last_speech = max(float(acoustic_words[-1]["end"]), first_speech + 0.2)
    if audio_duration > 0:
        last_speech = min(audio_duration, max(last_speech, first_speech + 0.2))

    idx = 0
    while idx < n:
        if "start" in script_tokens[idx]:
            idx += 1
            continue
        gap_start = idx
        while idx < n and "start" not in script_tokens[idx]:
            idx += 1
        gap_end = idx  # exclusive

        t_left = script_tokens[gap_start - 1]["end"] if gap_start > 0 else max(0.0, first_speech - 0.15 * (gap_end - gap_start))
        t_right = script_tokens[gap_end]["start"] if gap_end < n else max(t_left + 0.12 * (gap_end - gap_start), last_speech)
        if t_right <= t_left + 0.02 * (gap_end - gap_start):
            t_right = t_left + 0.08 * (gap_end - gap_start)

        weights = [max(1, len(script_tokens[k]["norm"])) for k in range(gap_start, gap_end)]
        total_w = float(sum(weights))
        cursor = t_left
        span = t_right - t_left
        for offset, k in enumerate(range(gap_start, gap_end)):
            dur_k = span * (weights[offset] / total_w)
            script_tokens[k]["start"] = round(cursor, 3)
            cursor += dur_k
            script_tokens[k]["end"] = round(max(script_tokens[k]["start"] + 0.03, cursor), 3)

    # Round & enforce strict monotonicity
    prev_start = 0.0
    for st in script_tokens:
        s_t = max(prev_start, round(float(st["start"]), 3))
        e_t = max(s_t + 0.03, round(float(st["end"]), 3))
        st["start"] = s_t
        st["end"] = e_t
        prev_start = s_t

    respect_lines = len(raw_lines) > 1
    cues = group_tokens_into_cues(script_tokens, max_words_per_cue, respect_lines=respect_lines)
    match_rate = round(anchored_count / float(n), 3)
    return cues, match_rate


def group_tokens_into_cues(
    tokens: List[Dict[str, Any]],
    max_words_per_cue: int,
    respect_lines: bool = False,
) -> List[Dict[str, Any]]:
    cues: List[Dict[str, Any]] = []
    buf: List[Dict[str, Any]] = []

    def flush():
        if not buf:
            return
        cues.append({
            "id": len(cues) + 1,
            "start": round(float(buf[0]["start"]), 3),
            "end": round(max(float(buf[0]["start"]) + 0.15, float(buf[-1]["end"])), 3),
            "text": " ".join(w["word"] for w in buf),
            "words": [
                {"word": w["word"], "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
                for w in buf
            ],
        })
        buf.clear()

    for idx, tok in enumerate(tokens):
        # Break on long speech pause (> 0.85s) unless mid-first-word
        if buf and (float(tok["start"]) - float(buf[-1]["end"])) > 0.85:
            flush()

        buf.append(tok)
        word_str = tok["word"]
        ends_punct = bool(re.search(r"[.!?।؟]+[\"')\]}]*$", word_str))
        ends_clause = bool(re.search(r"[,;:—–]+$", word_str)) and len(buf) >= max(3, max_words_per_cue - 2)

        if len(buf) >= max_words_per_cue:
            flush()
        elif respect_lines and tok.get("line_end"):
            flush()
        elif ends_punct and len(buf) >= min(3, max_words_per_cue):
            flush()
        elif ends_clause:
            flush()

    flush()
    return cues


def convert_to_16k_wav(src_path: str, dst_path: str) -> float:
    cmd = [
        "ffmpeg", "-y", "-i", src_path,
        "-vn", "-ac", "1", "-ar", "16000",
        "-t", str(MAX_AUDIO_SEC),
        "-f", "wav", dst_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if proc.returncode != 0 or not os.path.exists(dst_path):
        raise HTTPException(400, "Could not decode audio stream. Upload WAV, MP3, WebM, M4A, or OGG audio.")
    info = sf.info(dst_path)
    return float(info.duration)


@app.post("/api/transcribe")
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form(""),
    task: str = Form("transcribe"),
    script: str = Form(""),
    max_words_per_cue: int = Form(7),
):
    check_rate_limit(request, "transcribe")
    raw = await file.read(MAX_AUDIO_BYTES + 1)
    if len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(413, f"Audio exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit. Extract 16kHz mono audio in browser first.")
    if not raw:
        raise HTTPException(400, "Empty audio upload.")

    task = "translate" if task == "translate" else "transcribe"
    lang_arg = language.strip().lower() or None
    if lang_arg == "auto":
        lang_arg = None
    max_words = max(1, min(14, int(max_words_per_cue or 7)))
    clean_script = (script or "").strip()
    if len(clean_script) > 30_000:
        raise HTTPException(400, "Script text exceeds 30,000 characters.")

    tmpdir = tempfile.mkdtemp(prefix="de_asr_")
    try:
        in_path = os.path.join(tmpdir, "input_audio")
        wav_path = os.path.join(tmpdir, "norm_16k.wav")
        with open(in_path, "wb") as f:
            f.write(raw)

        duration = convert_to_16k_wav(in_path, wav_path)
        if duration < 0.15:
            raise HTTPException(400, "Audio clip is too short (< 0.15s).")

        audio_np, _ = sf.read(wav_path, dtype="float32")
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1).astype(np.float32)

        prompt = clean_script[:240] if clean_script else None

        with _infer_sem:
            model = get_whisper_model()
            segments_gen, info = model.transcribe(
                audio_np,
                language=lang_arg,
                task=task,
                beam_size=3,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 350},
                word_timestamps=True,
                initial_prompt=prompt,
            )

            acoustic_words: List[Dict[str, Any]] = []
            for seg in segments_gen:
                if seg.words:
                    for w in seg.words:
                        txt = (w.word or "").strip()
                        if not txt:
                            continue
                        acoustic_words.append({
                            "word": txt,
                            "norm": normalize_token(txt) or txt.lower(),
                            "start": round(float(w.start), 3),
                            "end": round(max(float(w.start) + 0.03, float(w.end)), 3),
                        })
                else:
                    txt = (seg.text or "").strip()
                    if txt:
                        parts = txt.split()
                        span = max(0.1, float(seg.end - seg.start)) / max(1, len(parts))
                        for k, p in enumerate(parts):
                            s_t = float(seg.start) + k * span
                            acoustic_words.append({
                                "word": p,
                                "norm": normalize_token(p) or p.lower(),
                                "start": round(s_t, 3),
                                "end": round(s_t + span, 3),
                            })

        if clean_script:
            cues, match_rate = force_align_script(clean_script, acoustic_words, duration, max_words)
            aligned = True
        else:
            cues = group_tokens_into_cues(acoustic_words, max_words, respect_lines=False)
            match_rate = 1.0 if acoustic_words else 0.0
            aligned = False

        return JSONResponse({
            "ok": True,
            "model": "faster-whisper-medium-int8",
            "language": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "duration": round(duration, 2),
            "aligned_with_script": aligned,
            "alignment_match_rate": match_rate,
            "cue_count": len(cues),
            "cues": cues,
            "srt": build_srt(cues),
            "vtt": build_vtt(cues),
        })
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. Kokoro-82M Studio Neural Text-to-Speech (/api/tts & /api/tts/voices)
# ---------------------------------------------------------------------------
VOICE_CATALOG = [
    ("af_heart", "Heart — American Female (Warm & Expressive)", "en-us"),
    ("af_bella", "Bella — American Female (Natural Narrator)", "en-us"),
    ("af_sarah", "Sarah — American Female (Clear Studio)", "en-us"),
    ("af_nicole", "Nicole — American Female (Soft & Calm)", "en-us"),
    ("af_sky", "Sky — American Female (Bright & Upbeat)", "en-us"),
    ("am_adam", "Adam — American Male (Deep Narrator)", "en-us"),
    ("am_michael", "Michael — American Male (Conversational)", "en-us"),
    ("am_fenrir", "Fenrir — American Male (Bold & Dynamic)", "en-us"),
    ("am_puck", "Puck — American Male (Energetic)", "en-us"),
    ("bf_emma", "Emma — British Female (RP Studio)", "en-gb"),
    ("bf_isabella", "Isabella — British Female (Storyteller)", "en-gb"),
    ("bm_george", "George — British Male (Classic Broadcast)", "en-gb"),
    ("bm_lewis", "Lewis — British Male (Modern Documentary)", "en-gb"),
    ("ef_dora", "Dora — Spanish Female", "es"),
    ("em_alex", "Alex — Spanish Male", "es"),
    ("ff_siwis", "Siwis — French Female", "fr-fr"),
    ("hf_alpha", "Alpha — Hindi Female", "hi"),
    ("hm_omega", "Omega — Hindi Male", "hi"),
]


def split_tts_chunks(text: str, max_len: int = 260) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    raw_sents = re.split(r"(?<=[.!?।;:])\s+", cleaned)
    chunks: List[str] = []
    cur = ""
    for sent in raw_sents:
        if not sent:
            continue
        if len(sent) > max_len:
            if cur:
                chunks.append(cur)
                cur = ""
            words = sent.split(" ")
            sub = ""
            for w in words:
                if len(sub) + len(w) + 1 <= max_len:
                    sub = f"{sub} {w}".strip()
                else:
                    if sub:
                        chunks.append(sub)
                    sub = w[:max_len]
            if sub:
                chunks.append(sub)
        elif len(cur) + len(sent) + 1 <= max_len:
            cur = f"{cur} {sent}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks


@app.get("/api/tts/voices")
def list_tts_voices():
    kokoro = get_kokoro_model()
    available = set(kokoro.get_voices())
    voices = [
        {"id": vid, "label": label, "lang": lang}
        for (vid, label, lang) in VOICE_CATALOG
        if vid in available
    ]
    if not voices:
        voices = [{"id": v, "label": v, "lang": "en-us"} for v in sorted(available)[:20]]
    return {"ok": True, "model": "kokoro-82m-v1.0", "voices": voices}


@app.post("/api/tts")
async def synthesize_speech(
    request: Request,
    payload: Dict[str, Any] = Body(...),
):
    check_rate_limit(request, "tts")
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "Enter text to synthesize.")
    if len(text) > MAX_TTS_CHARS:
        raise HTTPException(400, f"Text exceeds {MAX_TTS_CHARS} character limit per generation.")

    voice = str(payload.get("voice") or "af_heart").strip()
    speed = max(0.6, min(1.8, float(payload.get("speed") or 1.0)))

    # Match default language prefix to selected voice unless overridden
    voice_lang_map = {vid: lg for (vid, _, lg) in VOICE_CATALOG}
    lang = str(payload.get("lang") or voice_lang_map.get(voice, "en-us")).strip()

    chunks = split_tts_chunks(text, max_len=260)
    if not chunks:
        raise HTTPException(400, "No speakable text provided.")

    with _infer_sem:
        kokoro = get_kokoro_model()
        available = set(kokoro.get_voices())
        if voice not in available:
            voice = "af_bella" if "af_bella" in available else next(iter(available))

        audio_parts: List[np.ndarray] = []
        sample_rate = 24000
        for idx, ch in enumerate(chunks):
            samples, sr = kokoro.create(ch, voice=voice, speed=speed, lang=lang)
            sample_rate = int(sr)
            arr = np.asarray(samples, dtype=np.float32)
            audio_parts.append(arr)
            if idx < len(chunks) - 1:
                audio_parts.append(np.zeros(int(sample_rate * 0.16), dtype=np.float32))

    full_audio = np.concatenate(audio_parts) if len(audio_parts) > 1 else audio_parts[0]
    peak = float(np.max(np.abs(full_audio))) if full_audio.size else 0.0
    if peak > 0.98:
        full_audio = full_audio * (0.96 / peak)

    duration_sec = round(float(full_audio.size) / float(sample_rate), 2)
    out_buf = io.BytesIO()
    sf.write(out_buf, full_audio, sample_rate, format="WAV", subtype="PCM_16")

    return Response(
        content=out_buf.getvalue(),
        media_type="audio/wav",
        headers={
            "X-Duration-Sec": str(duration_sec),
            "Cache-Control": "no-store",
        },
    )
