# Digiteval AI Engine (Google Cloud Run)

Unified zero-API-key FastAPI microservice powering `digiteval.com/tools/` AI tools on Google Cloud Run (`--min-instances=0`, `--max-instances=2`):

1. `POST /api/remove-bg` — Neural portrait, hair & product background removal (`rembg` + `isnet-general-use` ONNX).
2. `POST /api/transcribe` — Speech-to-SRT/VTT transcription (`faster-whisper` `medium` INT8) with word-level timestamps and **optional ground-truth script forced alignment**.
3. `GET /api/tts/voices` & `POST /api/tts` — Multi-voice studio neural Text-to-Speech (`Kokoro-82M` v1.0 INT8 ONNX).
4. `GET /health` — Health & model manifest check.