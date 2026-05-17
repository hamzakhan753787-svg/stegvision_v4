"""
StegVision multisteganalysis REST API.

Final deployment pipeline for "Multisteganalysis using CNN and Transformer":
  - Image: Stegformer transformer ONNX plus spatial, JPEG-frequency, and
    residual texture evidence.
  - Video: 24 sampled frames analysed by the same CNN/Transformer evidence
    engine and fused with temporal artifact scoring.
  - Audio: AudioStegNet CNN checkpoint when available, gated by PCM-LSB,
    residual, spectral, and sample-pair forensic evidence.

Run:
  python api/server.py --stegformer_onnx checkpoints/stegformer.onnx \
                       --audio_ckpt checkpoints/audio_best.pth
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from flask import Flask, abort, jsonify, request, send_from_directory
from flask_cors import CORS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".gif"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}
ALL_EXTS = IMAGE_EXTS | AUDIO_EXTS | VIDEO_EXTS

MAX_MB_IMAGE = 20
MAX_MB_AUDIO = 50
MAX_MB_VIDEO = 100
N_FRAMES = 24
WEBSITE_DIR = Path(__file__).resolve().parent.parent / "website"

_img_model = None
_aud_model = None
_device = torch.device("cpu")
_lock = threading.Lock()
_img_meta = {"mode": "not_loaded"}
_aud_meta = {"mode": "not_loaded"}


def init_models(
    audio_ckpt: str | None = None,
    gpu: int = 0,
    stegformer_onnx: str | None = None,
):
    """Load production models.

    Images and videos use the production CNN/Transformer evidence engine only.
    """
    global _img_model, _aud_model, _device, _img_meta, _aud_meta

    use_cuda = torch.cuda.is_available() and gpu >= 0
    _device = torch.device(f"cuda:{gpu}" if use_cuda else "cpu")

    if stegformer_onnx and os.path.exists(stegformer_onnx):
        from model.stegformer_onnx import StegformerONNX

        _img_model = StegformerONNX(stegformer_onnx, prefer_cuda=use_cuda)
        _img_meta = {
            "mode": "production",
            "backend": "cnn_transformer_multisteg",
            "name": "CNN-Transformer Image Ensemble",
            "source": "MarilineDelgado/stegformer",
            "license": "MIT",
            "device": str(_device),
            "providers": getattr(_img_model, "providers", []),
            "architecture": "Stegformer transformer ONNX + spatial LSB + JPEG-frequency + residual texture evidence",
            "input": "grayscale 256x256x1 plus RGB bit-plane and frequency statistics",
        }
        print(f"Image model loaded: CNN-Transformer ensemble providers={_img_meta['providers']}")
    else:
        _img_model = None
        _img_meta = {
            "mode": "not_loaded",
            "backend": "stegformer_onnx",
            "error": "Missing --stegformer_onnx checkpoints/stegformer.onnx",
        }
        print("Image model not loaded. Provide --stegformer_onnx checkpoints/stegformer.onnx")

    from utils.checkpoint import load_audio_model

    if audio_ckpt and os.path.exists(audio_ckpt):
        _aud_model, _, epoch, auc = load_audio_model(audio_ckpt, str(_device))
        _aud_meta = {
            "mode": "production",
            "name": "Audio CNN Forensic Ensemble",
            "architecture": "AudioStegNet CNN + PCM-LSB/residual/spectral/phase forensic gate",
            "epoch": epoch,
            "best_auc": auc,
            "device": str(_device),
        }
        print(f"Audio model loaded: epoch={epoch} best_auc={auc}")
    else:
        _aud_model = None
        _aud_meta = {
            "mode": "fallback",
            "name": "Audio Forensic Fallback",
            "architecture": "PCM-LSB, residual, spectral, phase, and sample-pair forensic heuristics",
            "note": "Provide --audio_ckpt checkpoints/audio_best.pth for trained audio inference.",
        }
        print("Audio checkpoint not loaded. Audio will use PCM-LSB fallback.")


def _need_image_model() -> dict | None:
    if _img_model is not None:
        return None
    return {
        "prediction": "Unknown",
        "confidence": 0.5,
        "probabilities": {"clean": 0.5, "stego": 0.5},
        "error": _img_meta.get("error", "CNN-Transformer image engine is not loaded."),
    }


def _infer_image(raw: bytes) -> dict:
    missing = _need_image_model()
    if missing:
        missing["media_type"] = "image"
        return missing

    with _lock:
        return _img_model.predict_image_bytes(raw)


@torch.inference_mode()
def _infer_audio(raw: bytes, filename: str) -> dict:
    ext = Path(filename).suffix.lower()

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    try:
        if _aud_model is not None:
            result = _aud_model.predict_from_path(tmp_path, device=str(_device))
        else:
            result = _audio_lsb_fallback(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    result["media_type"] = "audio"
    return result


def _audio_lsb_fallback(audio_path: str) -> dict:
    """Basic audio steganalysis when no trained audio checkpoint is present."""
    try:
        from model.audio_net import audio_forensic_stats, load_audio

        t0 = time.perf_counter()
        wav, sr = load_audio(audio_path, target_sr=22050)
        stats = audio_forensic_stats(wav, sr, method="pcm_lsb_fallback")
        mean = float(stats["lsb_mean"])
        entropy = float(stats["lsb_entropy"])
        transition = float(stats["lsb_transition_rate"])
        distance = abs(mean - 0.5)

        # This fallback is intentionally conservative. It can catch simple PCM
        # LSB manipulation, but the trained audio CNN checkpoint is preferred.
        bias_score = float(np.clip((distance - 0.015) / 0.12, 0.0, 1.0))
        entropy_score = float(np.clip((0.985 - entropy) / 0.10, 0.0, 1.0))
        transition_score = float(np.clip((abs(transition - 0.5) - 0.02) / 0.16, 0.0, 1.0))
        p_s = float(np.clip(0.55 * bias_score + 0.20 * entropy_score + 0.25 * transition_score, 0.0, 1.0))
        p_s = float(max(p_s, float(stats.get("forensic_score", 0.0))))
        if p_s < 0.60:
            p_s *= 0.75
        p_c = 1.0 - p_s
        stats["lsb_bias_from_half"] = round(distance, 4)
        stats["fallback_scores"] = {
            "bias": round(bias_score, 4),
            "entropy": round(entropy_score, 4),
            "transition": round(transition_score, 4),
        }
        stats["note"] = "Fallback only. Use audio_best.pth for trained audio inference."
        return {
            "prediction": "Stego" if p_s >= 0.5 else "Clean",
            "confidence": round(max(p_c, p_s), 4),
            "probabilities": {"clean": round(p_c, 4), "stego": round(p_s, 4)},
            "model_probabilities": {
                "audio_forensic_stego": round(float(stats.get("forensic_score", p_s)), 4),
            },
            "audio_stats": stats,
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    except Exception as exc:
        return {
            "prediction": "Unknown",
            "confidence": 0.5,
            "probabilities": {"clean": 0.5, "stego": 0.5},
            "error": f"Audio analysis error: {exc}",
            "inference_ms": 0,
        }


def _infer_video(raw: bytes, filename: str) -> dict:
    missing = _need_image_model()
    if missing:
        missing["media_type"] = "video"
        return missing

    try:
        import cv2
        from PIL import Image
    except ImportError:
        return {
            "prediction": "Unknown",
            "confidence": 0.5,
            "probabilities": {"clean": 0.5, "stego": 0.5},
            "media_type": "video",
            "error": "opencv-python and Pillow are required for video analysis.",
            "inference_ms": 0,
        }

    ext = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    try:
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        duration = round(total / fps, 1) if total > 0 else 0.0

        if total <= 0:
            raise ValueError("Could not read frame count from video")

        indices = np.linspace(0, total - 1, min(N_FRAMES, total), dtype=int)
        frame_probs: list[float] = []
        frame_records: list[dict] = []
        gray_frames: list[np.ndarray] = []
        frame_support_scores: list[float] = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            gray_small = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32)
            gray_frames.append(gray_small)
            with _lock:
                frame_result = _img_model.predict_pil_advanced(img, image_format="VIDEO_FRAME")
                p_s = float(frame_result["probabilities"]["stego"])
                model_scores = frame_result.get("model_probabilities", {})
                img_stats = frame_result.get("image_stats", {})
            support_score = max(
                float(model_scores.get("spatial_lsb_stego") or 0.0),
                float(model_scores.get("jpeg_frequency_stego") or 0.0),
                float(model_scores.get("texture_support") or 0.0),
            )
            frame_support_scores.append(support_score)
            frame_probs.append(float(p_s))
            frame_records.append({
                "sample_index": len(frame_probs) - 1,
                "frame_number": int(idx),
                "time_sec": round(float(idx / fps), 2),
                "stego_prob": round(float(p_s), 4),
                "decision_engine": img_stats.get("decision_engine", "transformer"),
                "stegformer_prob": model_scores.get("stegformer_stego"),
                "spatial_lsb_prob": model_scores.get("spatial_lsb_stego"),
                "frequency_prob": model_scores.get("jpeg_frequency_stego"),
                "texture_support": model_scores.get("texture_support"),
            })

        cap.release()

        if not frame_probs:
            raise ValueError("Could not extract any frames from video")

        mean_stego = float(np.mean(frame_probs))
        max_stego = float(np.max(frame_probs))
        min_stego = float(np.min(frame_probs))
        std_stego = float(np.std(frame_probs))
        p90_stego = float(np.percentile(frame_probs, 90))
        suspicious_ratio = float(np.mean(np.asarray(frame_probs) >= 0.5))
        high_conf_ratio = float(np.mean(np.asarray(frame_probs) >= 0.8))
        support_mean = float(np.mean(frame_support_scores)) if frame_support_scores else 0.0
        support_p90 = float(np.percentile(frame_support_scores, 90)) if frame_support_scores else 0.0
        if len(gray_frames) > 1:
            diffs = [
                float(np.mean(np.abs(gray_frames[i] - gray_frames[i - 1])) / 255.0)
                for i in range(1, len(gray_frames))
            ]
            temporal_delta = float(np.mean(diffs))
            temporal_var = float(np.std(diffs))
        else:
            temporal_delta = 0.0
            temporal_var = 0.0
        temporal_artifact_score = float(np.clip(
            0.55 * ((support_p90 - 0.45) / 0.45)
            + 0.30 * ((temporal_var - 0.015) / 0.08)
            + 0.15 * ((temporal_delta - 0.025) / 0.15),
            0.0,
            1.0,
        ))
        evidence_engines = [r.get("decision_engine", "transformer") for r in frame_records]
        engine_counts = {name: evidence_engines.count(name) for name in sorted(set(evidence_engines))}

        is_stego = (
            mean_stego >= 0.55
            or (p90_stego >= 0.65 and suspicious_ratio >= 0.25)
            or (max_stego >= 0.85 and suspicious_ratio >= 0.10)
            or (temporal_artifact_score >= 0.82 and support_p90 >= 0.72)
        )
        if mean_stego >= 0.55:
            decision_reason = "mean frame score >= 0.55"
        elif p90_stego >= 0.65 and suspicious_ratio >= 0.25:
            decision_reason = "90th percentile and suspicious-frame ratio are elevated"
        elif max_stego >= 0.85 and suspicious_ratio >= 0.10:
            decision_reason = "one or more high-confidence suspicious frames"
        elif temporal_artifact_score >= 0.82 and support_p90 >= 0.72:
            decision_reason = "temporal and per-frame forensic support are elevated"
        else:
            decision_reason = "aggregate frame scores stayed below suspicious thresholds"
        if is_stego:
            video_stego_score = max(mean_stego, p90_stego, temporal_artifact_score)
            confidence = max(max_stego, video_stego_score)
        else:
            video_stego_score = min(max(mean_stego, temporal_artifact_score * 0.45), 0.49)
            confidence = 1.0 - video_stego_score
        most_idx = int(np.argmax(frame_probs))
        most_record = frame_records[most_idx]

        return {
            "prediction": "Stego" if is_stego else "Clean",
            "confidence": round(confidence, 4),
            "probabilities": {
                "clean": round(1.0 - video_stego_score, 4),
                "stego": round(video_stego_score, 4),
            },
            "media_type": "video",
            "video_analysis": {
                "frames_sampled": len(frame_probs),
                "duration_sec": duration,
                "mean_stego_prob": round(mean_stego, 4),
                "max_stego_prob": round(max_stego, 4),
                "min_stego_prob": round(min_stego, 4),
                "std_stego_prob": round(std_stego, 4),
                "p90_stego_prob": round(p90_stego, 4),
                "suspicious_frame_ratio": round(suspicious_ratio, 4),
                "high_conf_frame_ratio": round(high_conf_ratio, 4),
                "support_mean": round(support_mean, 4),
                "support_p90": round(support_p90, 4),
                "temporal_delta": round(temporal_delta, 4),
                "temporal_variation": round(temporal_var, 4),
                "temporal_artifact_score": round(temporal_artifact_score, 4),
                "decision_reason": decision_reason,
                "engine_counts": engine_counts,
                "most_suspicious_frame": most_record["frame_number"],
                "most_suspicious_time_sec": most_record["time_sec"],
                "frame_probs": [round(p, 4) for p in frame_probs],
                "frame_records": frame_records,
            },
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    except Exception as exc:
        return {
            "prediction": "Unknown",
            "confidence": 0.5,
            "probabilities": {"clean": 0.5, "stego": 0.5},
            "media_type": "video",
            "error": f"Video analysis failed: {exc}",
            "inference_ms": 0,
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


app = Flask(__name__, static_folder=None)
CORS(app, origins="*")


def _service_payload() -> dict:
    return {
        "service": "StegVision Multisteganalysis CNN-Transformer API",
        "version": "5.0",
        "status": "online",
        "supports": ["image", "audio", "video"],
        "image_formats": sorted(IMAGE_EXTS),
        "audio_formats": sorted(AUDIO_EXTS),
        "video_formats": sorted(VIDEO_EXTS),
    }


def _serve_website_file(filename: str):
    """Serve the static frontend when the API is deployed as one web app."""
    root = WEBSITE_DIR.resolve()
    target = (root / filename).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        abort(404)
    if not target.is_file():
        abort(404)
    return send_from_directory(root, filename)


@app.route("/", methods=["GET"])
def root():
    index_file = WEBSITE_DIR / "index.html"
    if index_file.is_file():
        return _serve_website_file("index.html")
    return jsonify(_service_payload())


@app.route("/api", methods=["GET"])
@app.route("/api/", methods=["GET"])
def api_root():
    return jsonify(_service_payload())


@app.route("/health", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "device": str(_device),
        "image_model": _img_meta.get("mode", "not_loaded"),
        "audio_model": _aud_meta.get("mode", "not_loaded"),
        "video": "24-frame CNN-Transformer ensemble with temporal artifact scoring",
        "image_meta": _img_meta,
        "audio_meta": _aud_meta,
    })


@app.route("/model_info", methods=["GET"])
@app.route("/api/model_info", methods=["GET"])
def model_info():
    aud_params = _aud_model.param_counts() if (_aud_model and hasattr(_aud_model, "param_counts")) else {}
    return jsonify({
        "project": "Multisteganalysis using CNN and Transformer",
        "image_model": {
            "name": "CNN-Transformer Image Ensemble",
            "arch": "Stegformer transformer ONNX + spatial LSB + JPEG-frequency + residual texture evidence",
            "params": {},
            "meta": _img_meta,
        },
        "audio_model": {
            "name": _aud_meta.get("name", "Audio CNN Forensic Ensemble"),
            "arch": "AudioStegNet CNN over mel, PCM-LSB, residual tensors + spectral/phase/sample-pair forensic agreement gate",
            "params": aud_params,
            "meta": _aud_meta,
        },
        "video": {
            "method": f"Sample {N_FRAMES} frames, run the image evidence ensemble per frame, then aggregate mean/P90/max/support/temporal artifact scores"
        },
        "evidence_outputs": [
            "transformer_probability",
            "spatial_lsb_probability",
            "jpeg_frequency_probability",
            "residual_texture_support",
            "audio_cnn_probability",
            "audio_forensic_score",
            "video_temporal_artifact_score",
            "reliability_label",
        ],
    })


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({
            "error": "No file field in request. Send multipart/form-data with field name 'file'."
        }), 400

    upload = request.files["file"]
    filename = upload.filename or "upload"
    ext = Path(filename).suffix.lower()

    if ext not in ALL_EXTS:
        return jsonify({
            "error": f"Unsupported file type '{ext}'.",
            "supported_images": sorted(IMAGE_EXTS),
            "supported_audio": sorted(AUDIO_EXTS),
            "supported_video": sorted(VIDEO_EXTS),
        }), 400

    raw = upload.read()
    size_mb = len(raw) / (1024 * 1024)
    max_mb = MAX_MB_VIDEO if ext in VIDEO_EXTS else MAX_MB_AUDIO if ext in AUDIO_EXTS else MAX_MB_IMAGE

    if size_mb > max_mb:
        return jsonify({"error": f"File too large ({size_mb:.1f} MB). Max for {ext}: {max_mb} MB."}), 413

    try:
        if ext in IMAGE_EXTS:
            result = _infer_image(raw)
        elif ext in AUDIO_EXTS:
            result = _infer_audio(raw, filename)
        else:
            result = _infer_video(raw, filename)

        result["file_info"] = {
            "filename": filename,
            "extension": ext,
            "size_mb": round(size_mb, 2),
            "media_type": result.get("media_type", "unknown"),
        }

        status = 503 if result.get("prediction") == "Unknown" and result.get("error") else 200
        return jsonify(result), status
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"Analysis error: {exc}"}), 500


@app.route("/<path:site_path>", methods=["GET"])
def serve_static_site(site_path: str):
    if site_path.startswith("api/"):
        abort(404)
    return _serve_website_file(site_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("StegVision Multisteganalysis API")
    parser.add_argument(
        "--stegformer_onnx",
        default=os.getenv("STEGFORMER_ONNX", "checkpoints/stegformer.onnx"),
    )
    parser.add_argument(
        "--audio_ckpt",
        default=os.getenv("AUDIO_CKPT", "checkpoints/audio_best.pth"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "5000")),
    )
    parser.add_argument(
        "--host",
        default=os.getenv("HOST", "0.0.0.0"),
    )
    gpu_env = os.getenv("GPU")
    parser.add_argument(
        "--gpu",
        type=int,
        default=int(gpu_env) if gpu_env is not None else 0,
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    init_models(
        audio_ckpt=args.audio_ckpt,
        gpu=args.gpu,
        stegformer_onnx=args.stegformer_onnx,
    )
    print("")
    print("=" * 54)
    print(f"StegVision CNN-Transformer API: http://{args.host}:{args.port}")
    print("POST /predict: image / audio / video")
    print("=" * 54)
    print("")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
