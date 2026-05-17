"""Checkpoint loading helpers used by the deployment API."""

from __future__ import annotations

import torch


def load_audio_model(path: str, device: str = "cpu"):
    """Load AudioStegNet for inference.

    Returns:
        (model, cfg, epoch, best_auc)
    """
    from model.audio_net import AudioStegNet

    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {})
    model = AudioStegNet(
        n_mels=cfg.get("n_mels", 128),
        spec_len=cfg.get("spec_len", 128),
        in_ch=cfg.get("in_ch", 3),
        drop=0.0,
    ).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, cfg, ckpt.get("epoch", "?"), ckpt.get("best_auc", "?")
