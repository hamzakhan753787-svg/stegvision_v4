"""ONNX inference wrapper for the public Stegformer image steganalysis model."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _bit_entropy(mean: float) -> float:
    eps = 1e-9
    return float(-(mean * np.log2(mean + eps) + (1.0 - mean) * np.log2(1.0 - mean + eps)))


def _channel_lsb_stats(channel: np.ndarray) -> dict:
    u8 = channel.astype(np.uint8, copy=False)
    bits = (u8 & 1).astype(np.float32)
    mean = float(bits.mean())
    entropy = _bit_entropy(mean)

    if bits.shape[0] > 1 and bits.shape[1] > 1:
        transitions_h = np.mean(bits[:, 1:] != bits[:, :-1])
        transitions_v = np.mean(bits[1:, :] != bits[:-1, :])
        transition = float((transitions_h + transitions_v) * 0.5)
    else:
        transition = 0.0

    hist = np.bincount(u8.reshape(-1), minlength=256).astype(np.float64)
    even = hist[0::2]
    odd = hist[1::2]
    pair_total = even + odd
    valid = pair_total > 0
    if np.any(valid):
        pair_imbalance = float(np.sum(np.abs(even[valid] - odd[valid])) / np.sum(pair_total[valid]))
    else:
        pair_imbalance = 1.0

    entropy_score = float(np.clip((entropy - 0.965) / 0.035, 0.0, 1.0))
    mean_score = float(np.clip((0.08 - abs(mean - 0.5)) / 0.08, 0.0, 1.0))
    transition_score = float(np.clip((0.09 - abs(transition - 0.5)) / 0.09, 0.0, 1.0))
    pair_score = float(np.clip((0.16 - pair_imbalance) / 0.16, 0.0, 1.0))
    raw_score = (
        0.45 * transition_score
        + 0.25 * pair_score
        + 0.20 * entropy_score
        + 0.10 * mean_score
    )
    transition_gate = 0.25 + 0.75 * transition_score
    spatial_score = float(np.clip(raw_score * transition_gate, 0.0, 1.0))

    return {
        "lsb_mean": round(mean, 4),
        "lsb_entropy": round(entropy, 4),
        "lsb_transition_rate": round(transition, 4),
        "pair_imbalance": round(pair_imbalance, 4),
        "pair_balance_score": round(pair_score, 4),
        "spatial_score": round(spatial_score, 4),
    }


def _lossless_lsb_analysis(img: Image.Image, image_format: str | None) -> dict:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    channel_names = ["r", "g", "b"]
    channels = {
        name: _channel_lsb_stats(arr[:, :, idx])
        for idx, name in enumerate(channel_names)
    }
    scores = [channels[name]["spatial_score"] for name in channel_names]
    score = float(np.max(scores))
    best_channel = channel_names[int(np.argmax(scores))]

    fmt = (image_format or "").upper()
    lossless_like = fmt in {"PNG", "BMP", "TIFF", "WEBP", "GIF"}
    if not lossless_like:
        reason = "JPEG/compressed format: spatial LSB evidence is reported but not used as the main decision."
        usable_score = 0.0
    elif score >= 0.72:
        reason = f"Strong spatial LSB regularity in {best_channel.upper()} channel."
        usable_score = score
    elif score >= 0.58:
        reason = f"Moderate spatial LSB regularity in {best_channel.upper()} channel."
        usable_score = score * 0.85
    else:
        reason = "No strong spatial LSB regularity."
        usable_score = score * 0.35

    return {
        "format": fmt or "UNKNOWN",
        "lossless_lsb_applicable": lossless_like,
        "spatial_lsb_score": round(float(usable_score), 4),
        "raw_spatial_lsb_score": round(score, 4),
        "strongest_channel": best_channel.upper(),
        "reason": reason,
        "channels": channels,
    }


def _dct_matrix(n: int = 8) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        scale = np.sqrt(1.0 / n) if k == 0 else np.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = scale * np.cos(((2 * i + 1) * k * np.pi) / (2 * n))
    return mat


_DCT8 = _dct_matrix(8)
_HF_MASK = np.fromfunction(lambda y, x: (x + y) >= 8, (8, 8), dtype=int)
_HF_MASK[0, 0] = False
_AC_MASK = np.ones((8, 8), dtype=bool)
_AC_MASK[0, 0] = False


def _jpeg_frequency_analysis(img: Image.Image, image_format: str | None) -> dict:
    fmt = (image_format or "").upper()
    gray = np.asarray(img.convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float32) - 128.0
    blocks = gray.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    coeff = _DCT8 @ blocks @ _DCT8.T
    ac = coeff[:, _AC_MASK]
    high = coeff[:, _HF_MASK]

    ac_abs = np.abs(ac)
    high_abs = np.abs(high)
    ac_energy = float(np.mean(ac_abs) / 255.0)
    high_ratio = float(high_abs.sum() / (ac_abs.sum() + 1e-9))

    q_ac = np.rint(ac_abs).astype(np.int32)
    ac_parity = (q_ac & 1).astype(np.float32).reshape(-1)
    parity_mean = float(ac_parity.mean()) if ac_parity.size else 0.0
    parity_entropy = _bit_entropy(parity_mean)

    high_score = float(np.clip((high_ratio - 0.24) / 0.24, 0.0, 1.0))
    energy_score = float(np.clip((ac_energy - 0.020) / 0.08, 0.0, 1.0))
    parity_score = float(np.clip((parity_entropy - 0.965) / 0.035, 0.0, 1.0))

    raw_score = float(np.clip(0.45 * high_score + 0.30 * parity_score + 0.25 * energy_score, 0.0, 1.0))
    if fmt in {"JPEG", "JPG"}:
        usable_score = raw_score if raw_score >= 0.70 else raw_score * 0.70
        reason = "JPEG frequency statistics inspected for DCT-domain artifacts."
    else:
        usable_score = raw_score * 0.30
        reason = "Frequency statistics are weak evidence for this non-JPEG format."

    return {
        "format": fmt or "UNKNOWN",
        "frequency_score": round(usable_score, 4),
        "raw_frequency_score": round(raw_score, 4),
        "high_frequency_ratio": round(high_ratio, 4),
        "ac_energy": round(ac_energy, 6),
        "ac_parity_entropy": round(parity_entropy, 4),
        "reason": reason,
    }


def _residual_texture_analysis(img: Image.Image) -> dict:
    gray_img = img.convert("L").resize((256, 256), Image.BILINEAR)
    gray = np.asarray(gray_img, dtype=np.float32)
    smooth = np.asarray(gray_img.filter(ImageFilter.GaussianBlur(radius=1.15)), dtype=np.float32)
    residual = gray - smooth
    abs_res = np.abs(residual)
    residual_energy = float(abs_res.mean() / 255.0)
    residual_std = float(abs_res.std() / 255.0)

    hist, _ = np.histogram(np.clip(abs_res, 0, 64), bins=32, range=(0, 64), density=False)
    prob = hist.astype(np.float64)
    prob = prob / max(prob.sum(), 1.0)
    entropy = float(-(prob * np.log2(prob + 1e-9)).sum() / np.log2(len(prob)))

    score = float(np.clip(0.55 * ((residual_energy - 0.012) / 0.09) + 0.45 * entropy, 0.0, 1.0))
    return {
        "texture_score": round(score, 4),
        "residual_energy": round(residual_energy, 6),
        "residual_std": round(residual_std, 6),
        "residual_entropy": round(entropy, 4),
        "reason": "Residual texture is supporting evidence only; noisy covers can also score high.",
    }


def _fuse_image_scores(model_score: float, spatial_score: float, frequency_score: float, texture_score: float) -> tuple[float, str, str]:
    strong_scores = {
        "transformer": model_score,
        "spatial_lsb": spatial_score,
        "jpeg_frequency": frequency_score,
    }
    best_engine = max(strong_scores, key=strong_scores.get)
    best_score = float(strong_scores[best_engine])
    supporting = float(texture_score)

    if best_score >= 0.50:
        fused = best_score
    else:
        fused = max(best_score, supporting * 0.35)

    engines_over = sum(1 for score in strong_scores.values() if score >= 0.50)
    if fused >= 0.85 or engines_over >= 2:
        reliability = "high"
    elif fused >= 0.60 or (fused >= 0.50 and supporting >= 0.65):
        reliability = "medium"
    else:
        reliability = "low"

    return float(np.clip(fused, 0.0, 1.0)), best_engine, reliability


class StegformerONNX:
    """Adapter that makes Stegformer usable from the existing Flask API."""

    preprocess_size = 256

    def __init__(self, model_path: str, prefer_cuda: bool = False):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for Stegformer inference. "
                "Install it with: pip install onnxruntime"
            ) from exc

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Stegformer ONNX file not found: {path}")

        providers = ort.get_available_providers()
        selected = []
        if prefer_cuda and "CUDAExecutionProvider" in providers:
            selected.append("CUDAExecutionProvider")
        selected.append("CPUExecutionProvider")

        self.path = str(path)
        self.session = ort.InferenceSession(str(path), providers=selected)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.providers = self.session.get_providers()

    def param_counts(self) -> dict:
        return {"backend": "onnxruntime", "file": self.path}

    def _preprocess_pil(self, img: Image.Image) -> np.ndarray:
        # HF card: grayscale, 256x256, float32. The example uses 0..1 values.
        gray = img.convert("L").resize((256, 256), Image.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        return arr[None, :, :, None]

    def _stego_probability(self, output) -> float:
        arr = np.asarray(output, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0.5
        if arr.size == 1:
            value = float(arr[0])
            return float(np.clip(value if 0.0 <= value <= 1.0 else _sigmoid(value), 0.0, 1.0))

        logits = arr.astype(np.float64)
        if np.any(logits < 0.0) or np.any(logits > 1.0) or not np.isclose(logits.sum(), 1.0, atol=1e-3):
            logits = logits - logits.max()
            probs = np.exp(logits) / np.exp(logits).sum()
        else:
            probs = logits / max(float(logits.sum()), 1e-12)
        return float(np.clip(probs[-1], 0.0, 1.0))

    def predict_pil(self, img: Image.Image) -> tuple[float, float]:
        t0 = time.perf_counter()
        batch = self._preprocess_pil(img)
        outputs = self.session.run([self.output_name], {self.input_name: batch})
        p_s = self._stego_probability(outputs[0])
        return p_s, round((time.perf_counter() - t0) * 1000, 1)

    def predict_pil_advanced(self, img: Image.Image, image_format: str | None = None) -> dict:
        img = img.convert("RGB")
        orig_w, orig_h = img.size
        p_s_model, ms = self.predict_pil(img)
        lsb_analysis = _lossless_lsb_analysis(img, image_format)
        p_s_spatial = float(lsb_analysis["spatial_lsb_score"])
        frequency_analysis = _jpeg_frequency_analysis(img, image_format)
        p_s_frequency = float(frequency_analysis["frequency_score"])
        texture_analysis = _residual_texture_analysis(img)
        p_s_texture = float(texture_analysis["texture_score"])
        p_s, best_engine, reliability = _fuse_image_scores(
            p_s_model, p_s_spatial, p_s_frequency, p_s_texture
        )
        p_c = 1.0 - p_s

        arr = np.array(img.resize((256, 256)), dtype=np.float32)
        lsb_r = float((arr[:, :, 0].astype(np.uint8) & 1).astype(np.float32).mean())
        lsb_ent = _bit_entropy(lsb_r)
        backend = "cnn_transformer_image_ensemble"
        if p_s >= 0.5 and best_engine == "spatial_lsb":
            backend = "cnn_transformer_image_ensemble+spatial_lsb"
        elif p_s >= 0.5 and best_engine == "jpeg_frequency":
            backend = "cnn_transformer_image_ensemble+jpeg_frequency"

        return {
            "prediction": "Stego" if p_s >= 0.5 else "Clean",
            "confidence": round(max(p_c, p_s), 4),
            "probabilities": {"clean": round(p_c, 4), "stego": round(p_s, 4)},
            "model_probabilities": {
                "stegformer_stego": round(float(p_s_model), 4),
                "spatial_lsb_stego": round(float(p_s_spatial), 4),
                "jpeg_frequency_stego": round(float(p_s_frequency), 4),
                "texture_support": round(float(p_s_texture), 4),
            },
            "media_type": "image",
            "image_stats": {
                "lsb_entropy": round(lsb_ent, 4),
                "channel_means": arr.mean(axis=(0, 1)).round(2).tolist(),
                "dimensions": [orig_w, orig_h],
                "spatial_lsb": lsb_analysis,
                "jpeg_frequency": frequency_analysis,
                "texture": texture_analysis,
                "decision_engine": best_engine,
                "reliability": reliability,
            },
            "model_backend": backend,
            "inference_ms": ms,
        }

    def predict_image_bytes(self, raw: bytes) -> dict:
        opened = Image.open(io.BytesIO(raw))
        return self.predict_pil_advanced(opened, opened.format)
