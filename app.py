# app.py — Local Web UI for Explainable Deepfake Detection (Mac / CPU / MPS / CUDA)
# Run: python app.py
# Open: http://127.0.0.1:8000

from __future__ import annotations

import argparse
import base64
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import traceback
from PIL import Image

from src import config
from src.gradcam_xai import make_gradcam_overlay
from src.shap_xai import make_shap_overlay
from main import analyze_media
from src.xception_model import build_xception, get_target_layer
from src.face_detector import build_mtcnn


_MODEL_LOCK = threading.Lock()
_PIPELINE_STATE: dict = {}


def _get_pipeline(device: str):
    if not _PIPELINE_STATE:
        resolved = config.get_device(device)
        model = build_xception(weights_path=config.XCEPTION_WEIGHTS, device=resolved)
        target_layer = get_target_layer(model)
        mtcnn = build_mtcnn(device=resolved)
        _PIPELINE_STATE.update({
            "device": resolved,
            "model": model,
            "target_layer": target_layer,
            "mtcnn": mtcnn,
        })
    return _PIPELINE_STATE


def _arr_to_b64_png(arr) -> str:
    img = Image.fromarray(arr.astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_multipart_file(content_type: str, body: bytes) -> tuple[str, bytes]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_policy).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data upload.")
    for part in msg.iter_parts():
        filename = part.get_filename()
        if filename:
            payload = part.get_payload(decode=True)
            if payload is None:
                raise ValueError("Uploaded file payload is empty.")
            return Path(filename).name, payload
    raise ValueError("No file field found in upload.")


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Explainable Deepfake Detector — XceptionNet + GradCAM++ + SHAP</title>
<style>
  :root {
    --bg: #0b0e14; --card: #131822; --border: #232b3b; --text: #e8edf5;
    --muted: #93a1b8; --real: #1d9e75; --fake: #d85a30; --accent: #378add;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 28px 20px 60px; }
  h1 { margin: 0 0 6px; font-size: 26px; }
  .sub { color: var(--muted); margin: 0 0 24px; font-size: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 20px; }
  .upload-box { border: 2px dashed var(--border); border-radius: 10px; padding: 28px; text-align: center; cursor: pointer; transition: border-color .2s; }
  .upload-box:hover, .upload-box.drag { border-color: var(--accent); }
  .btn { background: var(--accent); color: #fff; border: 0; border-radius: 8px; padding: 10px 20px; font-size: 14px; font-weight: 600; cursor: pointer; }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; }
  .stat { background: #0f141d; border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .stat-label { font-size: 12px; color: var(--muted); }
  .stat-val { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .badge { display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 15px; }
  .badge.real { background: rgba(29,158,117,.18); color: #3fd1a1; border: 1px solid var(--real); }
  .badge.fake { background: rgba(216,90,48,.18); color: #ff855e; border: 1px solid var(--fake); }
  .error { background: rgba(226,75,74,.14); border: 1px solid #e24b4a; color: #ff9c9b; padding: 12px 16px; border-radius: 8px; display: none; margin-top: 14px; }
  .loader { display: none; margin-top: 16px; color: var(--accent); font-weight: 500; }
  .frame-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 12px; }
  .frame-tile { background: #0f141d; border: 1px solid var(--border); border-radius: 10px; padding: 10px; text-align: center; }
  .frame-tile img { width: 100%; max-width: 240px; border-radius: 6px; display: block; margin: 0 auto 6px; }
  .frame-title { font-size: 12px; color: var(--muted); }
  .disclaimer { font-size: 13px; color: var(--muted); border-left: 3px solid var(--accent); padding-left: 12px; }
  #results { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Explainable Deepfake Detector</h1>
  <p class="sub">XceptionNet + MTCNN Face Tracking + GradCAM++ Faithfulness (DAUC/IAUC) + 299×299 PartitionSHAP</p>

  <div class="card">
    <div id="dropZone" class="upload-box">
      <input id="fileInput" type="file" accept=".jpg,.jpeg,.png,.webp,.bmp,.mp4,.avi,.mov,.mkv,.webm" hidden />
      <p style="margin:0 0 10px;font-weight:600;">Drop an image or video here, or click to select</p>
      <p style="margin:0 0 14px;font-size:12px;color:var(--muted);">Supported: JPG, PNG, WEBP, MP4, MOV, AVI, MKV (max __MAX_MB__ MB)</p>
      <button type="button" class="btn" id="pickBtn">Choose File</button>
      <div id="fileName" style="margin-top:10px;font-size:13px;color:var(--muted);"></div>
    </div>
    <div style="margin-top:14px;display:flex;gap:12px;align-items:center;">
      <button id="runBtn" class="btn" disabled>Analyze Media</button>
      <div id="loader" class="loader">Running face detection, XceptionNet, GradCAM++, and 299×299 SHAP...</div>
    </div>
    <div id="errorBox" class="error"></div>
  </div>

  <div id="results">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:16px;">
        <div>
          <span style="color:var(--muted);font-size:13px;">Overall Prediction</span>
          <div style="margin-top:4px;"><span id="verdictBadge" class="badge"></span></div>
        </div>
        <div id="metaInfo" style="color:var(--muted);font-size:13px;"></div>
      </div>
      <div class="row">
        <div class="stat"><div class="stat-label">Mean P(Fake)</div><div class="stat-val" id="sProb">-</div></div>
        <div class="stat"><div class="stat-label">Verdict Consistency</div><div class="stat-val" id="sCons">-</div></div>
        <div class="stat"><div class="stat-label">GradCAM++ DAUC (↓)</div><div class="stat-val" id="sDauc">-</div></div>
        <div class="stat"><div class="stat-label">GradCAM++ IAUC (↑)</div><div class="stat-val" id="sIauc">-</div></div>
        <div class="stat"><div class="stat-label">SHAP Gini Sparsity</div><div class="stat-val" id="sGini">-</div></div>
      </div>
    </div>

    <div class="card">
      <h3 style="margin-top:0;">Visual Explanations (Detected Face, GradCAM++, Signed SHAP)</h3>
      <p style="font-size:12.5px;color:var(--muted);margin-top:-6px;">
        GradCAM++ highlights coarse spatial regions supporting the predicted class. Signed SHAP (299×299) shows fine regions pushing toward <span style="color:#ff855e;">FAKE (red)</span> vs <span style="color:#6ea8fe;">REAL (blue)</span>.
      </p>
      <div id="galleries"></div>
    </div>
  </div>

  <div class="card disclaimer">
    <strong>Model Scope & Limitations:</strong> This detector uses a frame-level XceptionNet classifier trained on face crops and does not model inter-frame temporal dynamics (e.g., audio-lip sync). Heavy recompression, low resolution, extreme lighting, or cross-dataset domain shifts can reduce reliability. Outputs are intended for academic research and explainability demonstration, not standalone forensic proof.
  </div>
</div>

<script>
const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const pickBtn = document.getElementById("pickBtn");
const runBtn = document.getElementById("runBtn");
const fileName = document.getElementById("fileName");
const loader = document.getElementById("loader");
const errorBox = document.getElementById("errorBox");
const results = document.getElementById("results");
let selectedFile = null;

function setFile(f) {
  selectedFile = f;
  fileName.textContent = f ? `Selected: ${f.name} (${(f.size/1024/1024).toFixed(2)} MB)` : "";
  runBtn.disabled = !f;
  errorBox.style.display = "none";
}

pickBtn.onclick = (e) => { e.stopPropagation(); fileInput.click(); };
dropZone.onclick = () => fileInput.click();
fileInput.onchange = () => setFile(fileInput.files[0]);
dropZone.ondragover = (e) => { e.preventDefault(); dropZone.classList.add("drag"); };
dropZone.ondragleave = () => dropZone.classList.remove("drag");
dropZone.ondrop = (e) => { e.preventDefault(); dropZone.classList.remove("drag"); if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]); };

runBtn.onclick = async () => {
  if (!selectedFile) return;
  runBtn.disabled = true;
  loader.style.display = "block";
  errorBox.style.display = "none";
  results.style.display = "none";
  try {
    const fd = new FormData();
    fd.append("file", selectedFile);
    const resp = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Analysis failed");

    const badge = document.getElementById("verdictBadge");
    badge.textContent = data.summary.predicted_verdict;
    badge.className = "badge " + (data.summary.predicted_verdict === "FAKE" ? "fake" : "real");
    document.getElementById("metaInfo").textContent = `${data.media_type.toUpperCase()} • ${data.summary.n_frames} face frame(s) analyzed • Threshold ${data.threshold}`;
    document.getElementById("sProb").textContent = `${(data.summary.mean_fake_prob * 100).toFixed(1)}%`;
    document.getElementById("sCons").textContent = `${(data.summary.verdict_consistency * 100).toFixed(0)}%`;
    document.getElementById("sDauc").textContent = data.summary.mean_dauc.toFixed(3);
    document.getElementById("sIauc").textContent = data.summary.mean_iauc.toFixed(3);
    document.getElementById("sGini").textContent = data.summary.mean_sparsity.toFixed(3);

    const gal = document.getElementById("galleries");
    gal.innerHTML = "";
    data.explained_frames.forEach((fr) => {
      const wrap = document.createElement("div");
      wrap.style.marginBottom = "18px";
      wrap.innerHTML = `
        <div style="font-size:13px;font-weight:600;margin-bottom:6px;">Frame ${fr.frame_index} — P(fake) = ${(fr.fake_prob * 100).toFixed(1)}%</div>
        <div class="frame-grid">
          <div class="frame-tile"><img src="${fr.crop_png}" /><div class="frame-title">MTCNN Face Crop (299×299)</div></div>
          <div class="frame-tile"><img src="${fr.gradcam_png}" /><div class="frame-title">GradCAM++ Overlay</div></div>
          <div class="frame-tile"><img src="${fr.shap_png}" /><div class="frame-title">Signed SHAP (Red=Fake, Blue=Real)</div></div>
        </div>`;
      gal.appendChild(wrap);
    });
    results.style.display = "block";
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.style.display = "block";
  } finally {
    loader.style.display = "none";
    runBtn.disabled = false;
  }
};
</script>
</body>
</html>
""".replace("__MAX_MB__", str(config.MAX_UPLOAD_MB))


class DeepfakeHandler(BaseHTTPRequestHandler):
    device = "auto"

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = _HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/api/analyze":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
            if length <= 0 or length > max_bytes:
                self._send_json(400, {"error": f"Invalid file size (max {config.MAX_UPLOAD_MB} MB)."})
                return

            body = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            filename, payload = _parse_multipart_file(ctype, body)
            suffix = Path(filename).suffix.lower()
            if suffix not in (config.SUPPORTED_IMAGE_EXTS | config.SUPPORTED_VIDEO_EXTS):
                self._send_json(400, {"error": f"Unsupported file type '{suffix}'."})
                return

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / f"upload{suffix}"
                tmp_path.write_bytes(payload)

                with _MODEL_LOCK:
                    state = _get_pipeline(self.device)
                    res = analyze_media(
                        tmp_path,
                        label="upload",
                        model=state["model"],
                        target_layer=state["target_layer"],
                        mtcnn=state["mtcnn"],
                        device=state["device"],
                        output_dir=tmpdir,
                        save_dashboards=False,
                    )

            explained_frames = []
            for k, pos in enumerate(res["explained_positions"]):
                crop = res["face_crops"][pos]
                cam_overlay = make_gradcam_overlay(crop, res["saliency_maps"][pos])
                shap_overlay, _ = make_shap_overlay(crop, res["shap_values"][k])
                explained_frames.append({
                    "frame_index": int(res["valid_indices"][pos]),
                    "fake_prob": float(res["inference"]["fake_scores"][pos]),
                    "crop_png": _arr_to_b64_png(crop),
                    "gradcam_png": _arr_to_b64_png(cam_overlay),
                    "shap_png": _arr_to_b64_png(shap_overlay),
                })

            self._send_json(200, {
                "media_type": res["meta"]["media_type"],
                "threshold": config.CLASSIFICATION_THRESHOLD,
                "summary": res["summary"],
                "explained_frames": explained_frames,
            })
        except Exception as exc:
            traceback.print_exc()
            self._send_json(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="Run local Explainable Deepfake Web UI")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()

    DeepfakeHandler.device = args.device
    with _MODEL_LOCK:
        _get_pipeline(args.device)

    server = ThreadingHTTPServer((args.host, args.port), DeepfakeHandler)
    print(f"[WebUI] Open http://{args.host}:{args.port} in your browser (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WebUI] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
