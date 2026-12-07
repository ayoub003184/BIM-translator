# BIMT browser demo

This is a static, browser-local version of BIMT for a presentation QR code.
The TensorFlow.js graph, labels, and preprocessing metadata are downloaded on
the first visit and cached by the browser. Camera frames and inference remain on
the visitor's device; no video is uploaded to a server.

## Local test

From the repository root, serve the folder over HTTP (camera access is blocked
on most browsers when opening `index.html` directly):

```powershell
python -m http.server 7860 --directory web
```

Then open <http://localhost:7860>. For a temporary presentation URL, install
`cloudflared` and run:

```powershell
cloudflared tunnel --url http://localhost:7860
```

Keep both processes and the laptop awake while people use the QR link. The
Quick Tunnel URL is temporary; a new URL is normally generated after restart.

## GitHub Pages

The repository includes `.github/workflows/deploy-web.yml`, which publishes the
`web/` directory after each push. In GitHub, open **Settings → Pages**, choose
**GitHub Actions** as the source, and run the workflow once. The resulting URL
is permanent and HTTPS, so it can be printed in a QR code. The model files are
already included under `web/model/`.

After the first deployment, later pushes update the demo automatically.

## Model conversion

The committed graph was exported from `models/weights/bim_bilstm.keras` with
TensorFlow.js Converter. Keep `models/weights/` as the source of truth; rerun
the conversion if the Python model changes.
