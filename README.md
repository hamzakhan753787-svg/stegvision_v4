# StegVision

StegVision is a final-year-project implementation of multisteganalysis using
CNN and Transformer models, served through one Flask API and a static
HTML/CSS/JS website.

Final deployment stack:

- Images: transformer image inference from public pretrained Stegformer
  exported to ONNX, plus spatial LSB, JPEG-frequency, and residual-texture
  evidence.
- Video: 24 sampled frames are analysed by the same image evidence engine,
  then combined with temporal artifact scoring.
- Audio: `AudioStegNet` CNN from `checkpoints/audio_best.pth` when available,
  gated by PCM-LSB, residual, spectral, phase, and sample-pair evidence.

The API does not invent image predictions when the transformer model is missing.
It reports the missing model clearly so the website cannot silently present
fake detections.

## Where To Run Commands

Run all local commands from the project root:

```powershell
cd E:\stegvision_v4
```

Do not run the backend commands from `website\`, `api\`, Desktop, Downloads, or
another project copy.

## Project Layout

```text
api/server.py                 Flask website + API: /, /health, /model_info, /predict
model/stegformer_onnx.py      Transformer image model + spatial/frequency evidence
model/audio_net.py            AudioStegNet CNN and audio forensic features
utils/checkpoint.py           Audio checkpoint loader
tools/prepare_stegformer_onnx.py
                              Downloads/converts Stegformer to ONNX
website/                      Static frontend
deploy/                       Hugging Face Spaces Docker files
requirements.txt              Runtime dependencies
requirements-stegformer.txt   Extra conversion dependencies
```

## Step 1 - Create Python Environment

```powershell
cd E:\stegvision_v4
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Step 2 - Prepare Transformer Image Model

You need this file before image/video analysis can work:

```text
E:\stegvision_v4\checkpoints\stegformer.onnx
```

Recommended: create it in Google Colab because the conversion dependencies are
large.

Colab commands:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Upload or copy this project folder to Google Drive, then run:

```python
%cd /content/drive/MyDrive/stegvision_v4
!pip install -r requirements-stegformer.txt
!mkdir -p checkpoints
!python tools/prepare_stegformer_onnx.py --output checkpoints/stegformer.onnx
```

After it finishes, copy this file back to your Windows project:

```text
E:\stegvision_v4\checkpoints\stegformer.onnx
```

Source model:

```text
https://huggingface.co/MarilineDelgado/stegformer
```

## Step 3 - Add Audio Checkpoint

For trained audio inference, place:

```text
E:\stegvision_v4\checkpoints\audio_best.pth
```

The API still starts without this file, but audio results are clearly marked as
fallback. For final presentation, use a real `audio_best.pth` checkpoint.

## Step 4 - Start The API

Run this in PowerShell from `E:\stegvision_v4`:

```powershell
.\.venv\Scripts\Activate.ps1
python api/server.py --stegformer_onnx checkpoints/stegformer.onnx --audio_ckpt checkpoints/audio_best.pth --port 5000
```

Keep this terminal open. Test it in the browser:

```text
http://localhost:5000/health
```

## Step 5 - Open The Website

Open:

```text
E:\stegvision_v4\website\index.html
```

When opened locally, `website/js/app.js` automatically connects to:

```text
http://localhost:5000
```

Then upload an image, audio file, or video from the analyzer page.

You can also open the website through Flask after starting the API:

```text
http://localhost:5000
```

This is the same layout recommended for `stegovision.com`: one public web app
serves the static pages and the scan API from the same domain.

## What The CNN-Transformer Engine Reports

Audio is not removed. It is handled in:

```text
model/audio_net.py
api/server.py
website/js/analyzer.js
```

The image report includes transformer probability, spatial LSB probability,
JPEG-frequency probability, residual texture support, LSB entropy, channel
statistics, selected decision engine, and a reliability label.

The audio report includes method, duration, CNN probability when available, LSB
mean, LSB entropy, LSB transition rate, residual energy, zero-crossing rate,
spectral flatness, sample-pair imbalance, and final forensic score.

Video is not removed. It is handled in:

```text
api/server.py
website/js/analyzer.js
```

The video report samples 24 frames and returns mean, max, and P90 stego
probability, suspicious-frame ratio, temporal artifact score, support P90,
high-confidence ratio, most suspicious frame number, timestamp, and decision
reason.

## API

```text
GET  /health
GET  /model_info
POST /predict   multipart/form-data field: file
```

Supported uploads:

- Images: `jpg`, `jpeg`, `png`, `bmp`, `webp`, `tiff`, `gif`
- Audio: `wav`, `mp3`, `flac`, `ogg`, `aac`, `m4a`
- Video: `mp4`, `avi`, `mov`, `mkv`, `webm`, `flv`

Example:

```powershell
curl.exe -F "file=@sample.jpg" http://localhost:5000/predict
```

## Launch stegovision.com

Deploy the project as a single Python web service so `website/js/app.js` can call the API on the same domain without CORS issues.

Recommended production setup:

```text
stegovision.com  ->  one hosted Python web service
                 ->  Flask serves website/
                 -> /predict, /health, /model_info run the model API
```

This avoids browser CORS problems and keeps `website/js/app.js` simple.

Use a Python web host that supports long-running HTTP services and file uploads,
for example Azure App Service, Render, Railway, Fly.io, a VPS, or a Hugging Face
Docker Space. For the simplest custom domain setup, deploy the website and API
on the same service.

Production start command:

```bash
gunicorn --bind 0.0.0.0:$PORT api.server:app
```

Required production files:

```text
checkpoints/stegformer.onnx
checkpoints/audio_best.pth
requirements.txt
website/
api/
model/
utils/
```

Required environment variables:

```text
STEGFORMER_ONNX=checkpoints/stegformer.onnx
AUDIO_CKPT=checkpoints/audio_best.pth
PORT=<provided by host>
GPU=-1
```

If the host has a GPU and the ONNX runtime GPU package is installed, use
`GPU=0`. Most simple web hosts are CPU-only, so `GPU=-1` is safer for launch.

Domain steps:

1. Push this project to GitHub.
2. Create a Python/Docker web service on your hosting platform.
3. Set the build command to `pip install -r requirements.txt`.
4. Set the start command to the `gunicorn` command above.
5. Upload or download the two checkpoint files into `checkpoints/`.
6. Confirm the temporary host URL opens the website and `/health` says the image
   model is `production`.
7. Add `stegovision.com` and `www.stegovision.com` as custom domains in the host
   dashboard.
8. In your domain DNS panel, add the DNS records exactly as the host shows.
9. Wait for SSL/TLS to become active.
