# StegVision Deployment Guide

This guide describes how to publish your StegVision project on Microsoft Azure using your student subscription and the domain `stegovision.com`.

## 1. What you need before deployment

1. A working copy of this repository on your local machine.
2. `checkpoints/stegformer.onnx` in the `checkpoints/` folder.
3. Optional but recommended: `checkpoints/audio_best.pth` in the `checkpoints/` folder.
4. A valid domain `stegovision.com`.
5. An active Microsoft Azure Student subscription.

## 2. Configure the frontend

The website is in the `website/` folder.

- The frontend uses the current domain by default.
- If you deploy both frontend and backend on the same Azure host, no further API URL change is needed.
- If you use a separate backend host or API subdomain like `api.stegovision.com`, open `website/js/app.js` and set `window.API` to the backend URL manually.

### Files to upload for the website

Upload the contents of the `website/` folder to the public root if using the same Azure App Service or static web host:

- `website/index.html`
- `website/analyzer.html`
- `website/about.html`
- `website/methodology.html`
- `website/results.html`
- `website/css/style.css`
- `website/js/app.js`
- `website/js/analyzer.js`

## 3. Configure the backend for Azure

The backend is the Python Flask API in `api/server.py`.

### Install dependencies locally

```bash
cd /path/to/stegvision_v4
python -m venv .venv
source .venv/bin/activate         # Linux/macOS
# or .\.venv\Scripts\Activate.ps1 on Windows
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Upload the backend files to Azure

Upload these files and folders to your Azure App Service or deployment source:

- `api/server.py`
- `model/stegformer_onnx.py`
- `model/audio_net.py`
- `utils/checkpoint.py`
- `checkpoints/stegformer.onnx`
- optional: `checkpoints/audio_best.pth`
- `requirements.txt`
- `website/` if you want Azure to serve the static frontend from the same app
- `Dockerfile` if using a container-based Azure deployment

### Run the backend manually on Azure Linux/App Service

Use the Azure terminal or SSH to run:

```bash
source .venv/bin/activate
gunicorn --bind 0.0.0.0:$PORT api.server:app
```

If using the built-in App Service startup command, set the startup command to:

```bash
gunicorn --bind 0.0.0.0:$PORT api.server:app
```

### Azure App Service deployment options

Option A: Deploy from local Git or GitHub
- Use Azure App Service deployment center.
- Connect to your GitHub repo and deploy when code changes.
- Azure will install dependencies from `requirements.txt`.

Option B: Deploy with Docker
- Use the root `Dockerfile` in this repo.
- In Azure App Service, choose Docker container deployment.
- Set the startup command to `gunicorn --bind 0.0.0.0:$PORT api.server:app`.

## 4. Azure App Service setup

### Create the App Service

1. Open https://portal.azure.com.
2. Create a new resource → App Service.
3. Choose your Azure for Students subscription.
4. Runtime stack: `Python 3.11`.
5. Operating System: `Linux`.
6. App Service Plan: choose free tier if available, otherwise the smallest Linux plan.

### Configure application settings

In the App Service configuration, add these settings if needed:

- `STEGFORMER_ONNX = checkpoints/stegformer.onnx`
- `AUDIO_CKPT = checkpoints/audio_best.pth`
- `PORT = 8000` or `PORT = 5000` if required by your startup command

If you use the default app port, Azure provides `$PORT` automatically.

## 5. Domain mapping for `stegovision.com`

### Add a custom domain in Azure

1. In your App Service, go to "Custom domains." 
2. Click "Add custom domain." 
3. Enter `stegovision.com` or `www.stegovision.com`.
4. Azure shows DNS records you must add in Spaceship.

### Add DNS records at Spaceship

1. Log in to your Spaceship domain control panel.
2. Add the DNS records Azure provides.
   - If Azure gives a CNAME, add it for `www` or `api`.
   - If Azure gives A/AAAA records for the root domain, add them.
3. Save the records and wait 5-30 minutes for propagation.

### Enable HTTPS

1. In Azure App Service, after domain verification, enable "HTTPS only."
2. Azure issues a free managed certificate for your custom domain.

## 6. Test after deployment

### API health check

Open in your browser:

```text
https://stegovision.com/health
```

Expected JSON response should include `status: ok`, `image_model`, and `audio_model`.

### Website check

Open:

```text
https://stegovision.com/index.html
```

Upload a small file and verify the frontend can contact the API.

## 7. Model file requirements

### Image model

The API must have `checkpoints/stegformer.onnx` to analyze images and videos.

### Audio model

If you provide `checkpoints/audio_best.pth`, the API uses the trained audio CNN. If not, it uses the fallback forensic heuristic.

## 8. Upload checklist

- [ ] `website/index.html`
- [ ] `website/analyzer.html`
- [ ] `website/css/style.css`
- [ ] `website/js/app.js`
- [ ] `api/server.py`
- [ ] `model/stegformer_onnx.py`
- [ ] `model/audio_net.py`
- [ ] `utils/checkpoint.py`
- [ ] `requirements.txt`
- [ ] `checkpoints/stegformer.onnx`
- [ ] optional: `checkpoints/audio_best.pth`
- [ ] `Dockerfile` if using Azure container deployment

## 9. Helpful notes

- If you use Azure App Service, choose Linux and Python 3.11.
- If you see 404 errors, the static site may be in the wrong folder.
- If Azure fails to install dependencies, inspect the deployment log and confirm `requirements.txt` is valid.
- If HTTPS is not enabled, avoid exposing model files directly.

---

If you want, I can also provide exact Azure App Service commands for deployment from your local machine or GitHub repository.
