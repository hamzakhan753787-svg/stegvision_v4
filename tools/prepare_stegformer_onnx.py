"""Download Stegformer from Hugging Face and convert it to ONNX.

Run in Colab or another environment with TensorFlow installed:

    python tools/prepare_stegformer_onnx.py --output checkpoints/stegformer.onnx
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser("Prepare Stegformer ONNX")
    parser.add_argument("--repo", default="MarilineDelgado/stegformer")
    parser.add_argument("--output", default="checkpoints/stegformer.onnx")
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    snapshot_dir = Path(snapshot_download(repo_id=args.repo))
    model_dir = snapshot_dir if (snapshot_dir / "saved_model.pb").exists() else None
    if model_dir is None:
        for item in snapshot_dir.rglob("saved_model.pb"):
            model_dir = item.parent
            break
    if model_dir is None:
        raise FileNotFoundError(f"No saved_model.pb found in downloaded repo: {snapshot_dir}")

    print(f"Downloaded Stegformer SavedModel: {model_dir}")

    cmd = [
        sys.executable,
        "-m",
        "tf2onnx.convert",
        "--saved-model",
        str(model_dir),
        "--output",
        str(out),
        "--opset",
        str(args.opset),
    ]
    print("Converting to ONNX...")
    subprocess.check_call(cmd)
    print(f"Saved ONNX model: {out.resolve()}")


if __name__ == "__main__":
    main()
