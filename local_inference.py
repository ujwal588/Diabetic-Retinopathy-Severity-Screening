"""Loopback-only API for running RetinaScreen locally from the GitHub Pages UI."""
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "artifacts" / "checkpoints" / "best_model.pt"
HOST = "127.0.0.1"  # Never expose the model server to the local network.
PORT = 8765
MAX_UPLOAD_BYTES = 24_000_000
ALLOWED_ORIGINS = {
    "https://ujwal588.github.io",
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "null",  # Supports a locally opened web/index.html file.
}
model_bundle = None


def load_bundle():
    global model_bundle
    if model_bundle is None:
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(
                f"Trained checkpoint not found: {CHECKPOINT}. Train the model first."
            )
        import torch
        from src.pipeline import load_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, checkpoint = load_model(CHECKPOINT, device)
        model.eval()
        model_bundle = (model, checkpoint["config"], device)
    return model_bundle


class Handler(BaseHTTPRequestHandler):
    server_version = "RetinaScreenLocal/1.0"

    def add_cors(self):
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "600")

    def send_json(self, status, value):
        payload = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.add_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self):
        if self.headers.get("Origin") not in ALLOWED_ORIGINS:
            self.send_error(403, "This site is not allowed to access the local model.")
            return
        self.send_response(204)
        self.add_cors()
        self.end_headers()

    def do_GET(self):
        if self.path != "/health":
            self.send_json(404, {"error": "Unknown endpoint."})
            return
        self.send_json(200, {
            "ok": True,
            "checkpoint_available": CHECKPOINT.is_file(),
            "model_loaded": model_bundle is not None,
            "message": "Local RetinaScreen service is ready.",
        })

    def do_POST(self):
        if self.path != "/predict":
            self.send_json(404, {"error": "Unknown endpoint."})
            return
        origin = self.headers.get("Origin")
        if origin and origin not in ALLOWED_ORIGINS:
            self.send_json(403, {"error": "This site is not allowed to access the local model."})
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
        if content_type not in {"image/jpeg", "image/png", "application/octet-stream"}:
            self.send_json(415, {"error": "Choose a JPEG or PNG image."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size <= 0 or size > MAX_UPLOAD_BYTES:
            self.send_json(413, {"error": "Image must be smaller than 24 MB."})
            return
        raw = self.rfile.read(size)
        if len(raw) != size:
            self.send_json(400, {"error": "The image upload was incomplete."})
            return
        try:
            with Image.open(io.BytesIO(raw)) as decoded:
                decoded.verify()
            with Image.open(io.BytesIO(raw)) as decoded:
                image = decoded.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            self.send_json(400, {"error": "The uploaded file is not a valid JPEG or PNG image."})
            return
        if min(image.size) < 224:
            self.send_json(400, {"error": "Image dimensions must be at least 224 × 224 pixels."})
            return
        if image.width * image.height > 24_000_000:
            self.send_json(400, {"error": "Image exceeds the 24-megapixel limit."})
            return
        try:
            import torch
            from src.pipeline import predict_image

            model, config, device = load_bundle()
            started = time.perf_counter()
            result = predict_image(image, model, config, device)
            def encode_png(image):
                output = io.BytesIO()
                image.save(output, format="PNG")
                return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
            self.send_json(200, {
                "grade": result["grade"],
                "class_name": result["class_name"],
                "probabilities": result["probabilities"],
                "raw_probabilities": result["raw_probabilities"],
                "calibration_temperature": result["calibration_temperature"],
                "referable": result["referable"],
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "gradcam_data_url": encode_png(result["gradcam"]),
                "occlusion_data_url": encode_png(result["occlusion"]),
                "note": "Grad-CAM and occlusion show model sensitivity, not confirmed lesions or clinical reasoning.",
            })
        except Exception as exc:
            self.send_json(500, {"error": f"Local model could not complete the screening: {exc}"})

    def log_message(self, format, *args):
        print("[RetinaScreen] " + format % args)


if __name__ == "__main__":
    if not CHECKPOINT.is_file():
        raise SystemExit(f"Trained checkpoint not found: {CHECKPOINT}\nTrain the model before starting local inference.")
    load_bundle()
    print(f"RetinaScreen local inference listening at http://{HOST}:{PORT}")
    print("Open the GitHub Pages site, allow local network access if prompted, and upload a JPEG or PNG.")
    print("Uploaded images are processed in memory and are not written to disk.")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()