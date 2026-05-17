"""
model/audio_net.py  —  Audio steganalysis via raw-LSB + spectrogram CNN

Audio steganography hides data in:
  - LSB of PCM samples (spatial domain)
  - Phase of frequency components (phase coding)
  - Echo patterns (echo hiding)

Detection approach:
  Convert audio → a 3-channel forensic feature image:
    1. mel-spectrogram for broad spectral artifacts
    2. PCM LSB bit plane for sample-domain stego
    3. low-amplitude temporal residuals for weak perturbations

The mel-only path can erase PCM-LSB evidence before the CNN can see it.
Keeping a raw LSB channel gives the deployed model a direct forensic cue.

Input:  audio waveform OR pre-computed feature tensor
Output: logits (B, 2)  [clean, stego]

Supported audio formats: WAV, MP3, FLAC, OGG
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time


# ── Spectrogram computation (CPU, no librosa required at inference) ───────────

def _hann_window(n: int) -> torch.Tensor:
    return torch.hann_window(n)


def waveform_to_spectrogram(waveform: torch.Tensor,
                             sample_rate: int = 22050,
                             n_fft:       int = 1024,
                             hop_length:  int = 512,
                             n_mels:      int = 128,
                             target_len:  int = 128) -> torch.Tensor:
    """
    Convert 1-D waveform tensor → (1, n_mels, target_len) mel-spectrogram.

    Uses pure PyTorch STFT — no librosa dependency for deployment.
    """
    if waveform.dim() > 1:
        waveform = waveform.mean(0)   # stereo → mono

    # STFT
    window = _hann_window(n_fft).to(waveform.device)
    stft   = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length,
                         win_length=n_fft, window=window,
                         return_complex=True)
    power  = stft.abs() ** 2                              # (F, T)

    # Mel filterbank (triangular, linear in mel scale)
    mel_fb = _mel_filterbank(sample_rate, n_fft, n_mels, waveform.device)
    mel    = mel_fb @ power                               # (n_mels, T)

    # Log-compress
    mel = torch.log1p(mel * 10.0)

    # Resize to fixed (n_mels, target_len)
    mel = mel.unsqueeze(0).unsqueeze(0)                   # (1, 1, n_mels, T)
    mel = F.interpolate(mel, size=(n_mels, target_len),
                        mode='bilinear', align_corners=False)
    mel = mel.squeeze(0)                                  # (1, n_mels, target_len)

    # Normalise to [0, 1]
    mn, mx = mel.min(), mel.max()
    return (mel - mn) / (mx - mn + 1e-9)


def _sequence_to_grid(seq: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Sample a 1-D sequence into a fixed forensic feature grid."""
    seq = seq.float().flatten()
    need = height * width
    if seq.numel() == 0:
        return torch.zeros(height, width, device=seq.device)
    if seq.numel() < need:
        seq = F.pad(seq, (0, need - seq.numel()), mode="constant", value=0.0)
    idx = torch.linspace(0, seq.numel() - 1, need, device=seq.device).long()
    return seq[idx].view(height, width)


def waveform_to_steg_features(waveform: torch.Tensor,
                              sample_rate: int = 22050,
                              n_fft: int = 1024,
                              hop_length: int = 512,
                              n_mels: int = 128,
                              target_len: int = 128) -> torch.Tensor:
    """
    Convert waveform -> (3, n_mels, target_len) audio-steganalysis features.

    Channel 0 is the mel-spectrogram. Channel 1 keeps the PCM LSB bit plane.
    Channel 2 keeps a normalized first-difference residual. The LSB channel is
    essential for PCM-LSB data; a mel-only model cannot reliably see
    one-bit sample changes.
    """
    if waveform.dim() > 1:
        waveform = waveform.mean(0)
    waveform = waveform.float().contiguous()

    mel = waveform_to_spectrogram(
        waveform, sample_rate=sample_rate, n_fft=n_fft,
        hop_length=hop_length, n_mels=n_mels, target_len=target_len
    )

    pcm = torch.clamp(torch.round(waveform * 32768.0), -32768, 32767).to(torch.int32)
    lsb = (pcm & 1).float()
    lsb_grid = _sequence_to_grid(lsb, n_mels, target_len)

    diff = torch.zeros_like(waveform)
    if waveform.numel() > 1:
        diff[1:] = (waveform[1:] - waveform[:-1]).abs()
    q = torch.quantile(diff, 0.99) if diff.numel() else torch.tensor(0.0, device=diff.device)
    diff = torch.clamp(diff / (q + 1e-9), 0.0, 1.0)
    diff_grid = _sequence_to_grid(diff, n_mels, target_len)

    return torch.cat([mel, lsb_grid.unsqueeze(0), diff_grid.unsqueeze(0)], dim=0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int,
                    device: torch.device) -> torch.Tensor:
    """Simple mel filterbank without librosa."""
    def hz_to_mel(hz): return 2595 * np.log10(1 + hz / 700)
    def mel_to_hz(m):  return 700 * (10 ** (m / 2595) - 1)

    f_min, f_max = 0.0, float(sr) / 2
    m_min, m_max = hz_to_mel(f_min), hz_to_mel(f_max)
    mel_points   = np.linspace(m_min, m_max, n_mels + 2)
    freq_points  = mel_to_hz(mel_points)
    bin_points   = np.floor((n_fft + 1) * freq_points / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bin_points[m-1], bin_points[m], bin_points[m+1]
        for k in range(l, c):
            if c != l: fb[m-1, k] = (k - l) / (c - l)
        for k in range(c, r):
            if r != c: fb[m-1, k] = (r - k) / (r - c)
    return torch.from_numpy(fb).to(device)


def load_audio(path: str, target_sr: int = 22050,
               max_sec: float = 10.0) -> tuple:
    """
    Load audio file → (waveform_tensor, sample_rate).
    Returns mono float32 tensor normalised to [-1, 1].
    Requires: soundfile or torchaudio (both optional at import time).
    """
    max_samples = int(target_sr * max_sec)

    # Try torchaudio first
    try:
        import torchaudio
        wav, sr = torchaudio.load(path)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        wav = wav.mean(0)[:max_samples]
        return wav, target_sr
    except ImportError:
        pass

    # Fallback: soundfile
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        wav = torch.from_numpy(data.mean(axis=1))
        if sr != target_sr:
            # Simple linear resampling
            tgt_len = int(len(wav) * target_sr / sr)
            wav = F.interpolate(wav.unsqueeze(0).unsqueeze(0),
                                size=tgt_len, mode='linear',
                                align_corners=False).squeeze()
        return wav[:max_samples], target_sr
    except ImportError:
        pass

    raise ImportError(
        "Neither torchaudio nor soundfile is installed.\n"
        "Install one: pip install torchaudio  OR  pip install soundfile"
    )


def audio_forensic_stats(wav: torch.Tensor, sample_rate: int, method: str) -> dict:
    """Return lightweight forensic statistics for the API report."""
    arr = wav.detach().cpu().float().numpy().reshape(-1)
    if arr.size == 0:
        return {
            "method": method,
            "duration_sec": 0.0,
            "lsb_mean": 0.0,
            "lsb_entropy": 0.0,
            "lsb_transition_rate": 0.0,
            "residual_energy": 0.0,
            "forensic_score": 0.0,
        }

    pcm = (np.clip(arr, -1.0, 1.0) * 32767).astype(np.int16)
    lsbs = (pcm & 1).astype(np.float32)
    mean = float(lsbs.mean())
    eps = 1e-9
    entropy = float(-(mean * np.log2(mean + eps) + (1.0 - mean) * np.log2(1.0 - mean + eps)))
    transition = float(np.mean(lsbs[1:] != lsbs[:-1])) if lsbs.size > 1 else 0.0
    diff = np.abs(np.diff(pcm.astype(np.float32)))
    residual = float(diff.mean() / 32767.0) if diff.size else 0.0
    zero_cross = float(np.mean(np.signbit(arr[1:]) != np.signbit(arr[:-1]))) if arr.size > 1 else 0.0

    hist = np.bincount((pcm.astype(np.int32) & 0xFFFF), minlength=65536).astype(np.float64)
    even = hist[0::2]
    odd = hist[1::2]
    pair_total = even + odd
    valid = pair_total > 0
    pair_imbalance = float(np.sum(np.abs(even[valid] - odd[valid])) / np.sum(pair_total[valid])) if np.any(valid) else 1.0

    centered = arr - float(arr.mean())
    if centered.size >= 2048:
        frame = centered[: min(centered.size, sample_rate * 8)]
        win = np.hanning(min(2048, frame.size))
        segment = frame[: win.size] * win
        spectrum = np.abs(np.fft.rfft(segment)) + 1e-9
        spectral_flatness = float(np.exp(np.mean(np.log(spectrum))) / np.mean(spectrum))
        phase = np.unwrap(np.angle(np.fft.rfft(segment)))
        phase_instability = float(np.mean(np.abs(np.diff(phase))) / np.pi) if phase.size > 1 else 0.0
    else:
        spectral_flatness = 0.0
        phase_instability = 0.0

    bias_score = float(np.clip((abs(mean - 0.5) - 0.012) / 0.11, 0.0, 1.0))
    entropy_score = float(np.clip((entropy - 0.985) / 0.015, 0.0, 1.0))
    transition_score = float(np.clip((0.065 - abs(transition - 0.5)) / 0.065, 0.0, 1.0))
    pair_score = float(np.clip((0.10 - pair_imbalance) / 0.10, 0.0, 1.0))
    residual_score = float(np.clip((residual - 0.004) / 0.030, 0.0, 1.0))
    spectral_score = float(np.clip((spectral_flatness - 0.30) / 0.55, 0.0, 1.0))
    phase_score = float(np.clip((phase_instability - 0.70) / 0.35, 0.0, 1.0))
    forensic_score = float(np.clip(
        0.24 * pair_score
        + 0.20 * transition_score
        + 0.17 * entropy_score
        + 0.14 * residual_score
        + 0.10 * bias_score
        + 0.08 * spectral_score
        + 0.07 * phase_score,
        0.0,
        1.0,
    ))

    return {
        "method": method,
        "duration_sec": round(float(arr.size / max(sample_rate, 1)), 2),
        "lsb_mean": round(mean, 4),
        "lsb_entropy": round(entropy, 4),
        "lsb_transition_rate": round(transition, 4),
        "residual_energy": round(residual, 6),
        "zero_crossing_rate": round(zero_cross, 4),
        "sample_pair_imbalance": round(pair_imbalance, 4),
        "spectral_flatness": round(spectral_flatness, 4),
        "phase_instability": round(phase_instability, 4),
        "forensic_score": round(forensic_score, 4),
        "forensic_components": {
            "bias": round(bias_score, 4),
            "entropy": round(entropy_score, 4),
            "transition": round(transition_score, 4),
            "pair_balance": round(pair_score, 4),
            "residual": round(residual_score, 4),
            "spectral": round(spectral_score, 4),
            "phase": round(phase_score, 4),
        },
    }


# ── CNN classifier ────────────────────────────────────────────────────────────

def _conv_bn_relu(ic, oc, k=3, s=1, p=1):
    m = nn.Sequential(
        nn.Conv2d(ic, oc, k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(oc), nn.ReLU(inplace=True))
    nn.init.kaiming_normal_(m[0].weight, mode='fan_out', nonlinearity='relu')
    return m


class AudioStegNet(nn.Module):
    """
    CNN for audio steganalysis on mel/LSB/residual feature tensors.

    Architecture:
      Input  (B, 3, 128, 128)   mel + LSB + residual feature image
      Conv × 3 with pooling → feature maps
      Global avg pool → 256-d vector
      Classifier → (B, 2) logits

    Compact audio model for waveform-derived forensic feature tensors.
    """

    CLASSES = {0: "Clean", 1: "Stego"}

    def __init__(self, n_mels: int = 128, spec_len: int = 128,
                 drop: float = 0.3, in_ch: int = 3):
        super().__init__()
        self.n_mels   = n_mels
        self.spec_len = spec_len
        self.in_ch    = in_ch

        self.features = nn.Sequential(
            _conv_bn_relu(in_ch, 32),
            _conv_bn_relu(32, 32),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            _conv_bn_relu(32, 64),
            _conv_bn_relu(64, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            _conv_bn_relu(64, 128),
            _conv_bn_relu(128, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            _conv_bn_relu(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.clf  = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 2),
        )
        for l in self.clf:
            if isinstance(l, nn.Linear):
                nn.init.trunc_normal_(l.weight, std=0.02)
                nn.init.zeros_(l.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, n_mels, spec_len) audio forensic feature tensor"""
        return self.clf(self.pool(self.features(x)))

    @torch.inference_mode()
    def predict_from_path(self, audio_path: str, device: str = "cpu") -> dict:
        """End-to-end: audio file → forensic result dict."""
        self.eval()
        t0 = time.perf_counter()
        try:
            wav, sr = load_audio(audio_path)
        except Exception as e:
            return {"error": str(e)}

        stats = audio_forensic_stats(wav, sr, method="AudioStegNet CNN")
        spec   = waveform_to_steg_features(
            wav, sr, n_mels=self.n_mels, target_len=self.spec_len
        ).unsqueeze(0).to(device)

        logits = self.forward(spec)
        probs  = F.softmax(logits, dim=1)[0]
        p_c, p_s = float(probs[0]), float(probs[1])
        forensic_score = float(stats.get("forensic_score", 0.0))
        if forensic_score >= 0.75:
            p_s_final = max(p_s, forensic_score)
        elif forensic_score >= 0.60:
            p_s_final = 0.50 * forensic_score + 0.50 * p_s
        elif p_s >= 0.90:
            # The deployed audio checkpoint can be overconfident on clean PCM.
            # Require forensic support before allowing a saturated neural score
            # to become a stego decision.
            p_s_final = min(0.49, 0.65 * forensic_score + 0.15 * p_s)
        else:
            p_s_final = 0.60 * p_s + 0.40 * forensic_score
        p_s_final = float(np.clip(p_s_final, 0.0, 1.0))
        p_c_final = 1.0 - p_s_final
        stats["neural_stego_score"] = round(p_s, 4)
        stats["ensemble_stego_score"] = round(p_s_final, 4)
        stats["decision_engine"] = "audio_forensic_ensemble"
        return {
            "prediction":    "Stego" if p_s_final >= 0.5 else "Clean",
            "confidence":    round(max(p_c_final, p_s_final), 4),
            "probabilities": {"clean": round(p_c_final, 4), "stego": round(p_s_final, 4)},
            "model_probabilities": {
                "audio_net_stego": round(p_s, 4),
                "audio_forensic_stego": round(forensic_score, 4),
            },
            "prob_clean":    round(p_c_final, 4),
            "prob_stego":    round(p_s_final, 4),
            "media_type":    "audio",
            "audio_stats":   stats,
            "inference_ms":  round((time.perf_counter() - t0) * 1000, 1),
        }

    def param_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_train": train, "total": total}


def build_audio_model(cfg: dict = None, device: str = "cpu") -> AudioStegNet:
    model = AudioStegNet(**(cfg or {})).to(device)
    c = model.param_counts()
    print(f"\n{'─'*40}")
    print(f"  AudioStegNet  device={device}")
    print(f"  Trainable: {c['total_train']:,}  Total: {c['total']:,}")
    print(f"{'─'*40}\n")
    return model
