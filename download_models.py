import os
import urllib.request
from faster_whisper import download_model

MODELS_ROOT = "/models"
U2NET_DIR = os.path.join(MODELS_ROOT, "u2net")
WHISPER_DIR = os.path.join(MODELS_ROOT, "whisper-medium")
KOKORO_DIR = os.path.join(MODELS_ROOT, "kokoro")

os.makedirs(U2NET_DIR, exist_ok=True)
os.makedirs(WHISPER_DIR, exist_ok=True)
os.makedirs(KOKORO_DIR, exist_ok=True)


def fetch_file(url: str, dest: str, min_bytes: int):
    print(f"Downloading {url} -> {dest} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "digiteval-ai-build/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    size = os.path.getsize(dest)
    if size < min_bytes:
        raise RuntimeError(f"Downloaded file too small ({size} bytes): {dest}")
    print(f"OK ({size / (1024 * 1024):.1f} MB): {dest}", flush=True)


if __name__ == "__main__":
    # 1. Background Removal ONNX (isnet-general-use: crisp hair/portrait/object edges)
    fetch_file(
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        os.path.join(U2NET_DIR, "isnet-general-use.onnx"),
        min_bytes=150_000_000,
    )

    # 2. Kokoro-82M INT8 ONNX + Voice Style Embeddings
    fetch_file(
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
        os.path.join(KOKORO_DIR, "kokoro-v1.0.int8.onnx"),
        min_bytes=80_000_000,
    )
    fetch_file(
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        os.path.join(KOKORO_DIR, "voices-v1.0.bin"),
        min_bytes=20_000_000,
    )

    # 3. Faster-Whisper Medium (CTranslate2)
    print("Downloading faster-whisper medium model ...", flush=True)
    path = download_model("medium", output_dir=WHISPER_DIR)
    print(f"Whisper medium ready at: {path}", flush=True)