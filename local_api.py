"""Local inference API used by the GitHub Pages front end."""
import base64
import hashlib
import io
import os
import secrets
import sys
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHECKPOINT = ROOT / "artifacts" / "checkpoints" / "best_model.pt"
METRICS = ROOT / "reports" / "test_metrics.json"
MAX_IMAGE_BYTES = 15 * 1024 * 1024
ALLOWED_ORIGIN = "https://ujwal588.github.io"

app = FastAPI(title="RetinaScreen local inference", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[ALLOWED_ORIGIN],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

def require_key(authorization: str | None) -> None:
    expected = os.environ.get("RETINASCREEN_API_KEY", "")
    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not expected or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="This local screening session is not connected.")

@lru_cache(maxsize=1)
def load_cached_model():
    if not CHECKPOINT.is_file():
        raise RuntimeError(f"Trained checkpoint not found: {CHECKPOINT}")
    import torch
    from src.pipeline import load_model
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(CHECKPOINT, device)
    return model, checkpoint, device

@app.get("/health")
def health():
    return {"status": "ready" if CHECKPOINT.is_file() else "checkpoint_missing"}

@app.get("/api/metrics")
def metrics(authorization: str | None = Header(default=None)):
    require_key(authorization)
    if not METRICS.is_file():
        return {"available": False}
    import json
    return {"available": True, **json.loads(METRICS.read_text(encoding="utf-8"))}

@app.post("/api/screen")
async def screen(file: UploadFile = File(...), authorization: str | None = Header(default=None)):
    require_key(authorization)
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG or PNG image.")
    raw = await file.read(MAX_IMAGE_BYTES + 1)
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be smaller than 15 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            if probe.format not in {"JPEG", "PNG"}:
                raise HTTPException(status_code=415, detail="Upload a JPEG or PNG image.")
            probe.verify()
        with Image.open(io.BytesIO(raw)) as decoded:
            if decoded.width < 224 or decoded.height < 224:
                raise HTTPException(status_code=422, detail="Image dimensions must be at least 224 × 224.")
            if decoded.width * decoded.height > 24_000_000:
                raise HTTPException(status_code=413, detail="Image exceeds the 24-megapixel limit.")
            image = decoded.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=422, detail="Could not read this image. Choose a valid JPEG or PNG.")

    start = time.perf_counter()
    try:
        model, checkpoint, device = load_cached_model()
        from src.pipeline import predict_image
        result = predict_image(image, model, checkpoint["config"], device)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {type(exc).__name__}.")
    buffer = io.BytesIO()
    result["gradcam"].save(buffer, format="PNG")
    return {
        "grade": int(result["grade"]),
        "class_name": result["class_name"],
        "probabilities": [float(value) for value in result["probabilities"]],
        "referable": bool(result["referable"]),
        "gradcam": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "filename": Path(file.filename or "retinal-image").name,
        "image_sha256": hashlib.sha256(raw).hexdigest(),
        "warning": "Research demonstration only; not a diagnosis or clinical recommendation.",
    }
