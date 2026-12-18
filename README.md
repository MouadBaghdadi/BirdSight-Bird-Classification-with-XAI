# BirdSight — Bird Species Classification with Explainable AI

BirdSight is a web application for fine-grained bird species classification across **200 species** ([CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/)), pairing a fine-tuned **Swin-S** Vision Transformer with **LayerCAM** visual explanations to highlight the plumage, head, and wing features driving each prediction.

## Highlights

- **Backbone & Dataset:** `torchvision` **Swin-S** (`224×224` input, ImageNet normalization), fine-tuned on the 200-class **CUB-200-2011** dataset.
- **Faithful Explainability (LayerCAM on Stage 3):** Generates high-resolution (`14×14`) attribution maps from `model.features[5][-4]` using element-wise positive gradients (`ReLU(ReLU(grad) × act)`), avoiding the coarse `7×7` shifted-window cross-band artifacts produced by standard Grad-CAM on Swin's final `norm` layer.
- **Clean Visualization:** Renders overlays with a value-scaled alpha channel so near-zero background regions stay transparent instead of being tinted over.
- **Efficient Serving:** Loads the model checkpoint once at startup (no Hugging Face download or ONNX runtime required), uses a `threading.Lock` for safe hook execution across requests, and supports optional bird call audio playback.
- **CPU Inference Latency (local dev machine):** ~`0.18s` per classification (`/predict`) and ~`1.2s` per LayerCAM heatmap (`/heatmap`).

## Architecture & Pipeline

1. **Upload:** User uploads a JPEG or PNG bird image via the web UI (drag-and-drop or file picker).
2. **Preprocess:** Resizes to `224×224` and normalizes with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
3. **Predict (`POST /predict`):** Runs a forward pass through the in-memory `Swin-S` model, applies softmax, and maps the top class index via `static/data/classes.txt`.
4. **Explain (`POST /heatmap`):** Runs forward/backward hooks on Stage 3 (`model.features[5][-4]`) to compute a `14×14` LayerCAM map, upsamples with bicubic interpolation, and saves a side-by-side heatmap + transparent overlay PNG.
5. **Audio (optional):** Checks `static/audio/<species_name>.mp3` or `.wav` and displays an audio player if a matching recording is present.

## Tech Stack

- **ML & XAI:** PyTorch, Torchvision (`swin_s`), OpenCV, NumPy, Matplotlib, Pillow
- **Backend:** Flask (single-load model serving, thread-safe hook guard)
- **Frontend:** HTML, CSS, vanilla JavaScript

## Project Structure

```text
BirdSight-Bird-Classification-with-XAI/
├── app.py                        # Flask server & inference/heatmap API endpoints
├── xai/
│   ├── swin_classifier.py        # torchvision Swin-S builder & checkpoint loader
│   └── attention_visualizer.py   # Stage 3 LayerCAM generator & transparent overlay
├── templates/
│   ├── index.html                # Main web interface
│   └── layout.html               # Shared layout template
├── static/
│   ├── css/                      # Stylesheets
│   ├── js/                       # Upload, prediction, heatmap & UI scripts
│   ├── data/
│   │   ├── classes.txt           # 200 CUB-200-2011 class labels (1-based)
│   │   └── bird_audio.json       # Optional bird call index
│   ├── audio/                    # Optional .mp3 / .wav bird calls (created at startup)
│   └── uploads/                  # Runtime uploads & heatmaps (gitignored)
├── models/
│   └── swin_s_latest.pth         # Fine-tuned checkpoint (not committed, >100 MB)
├── requirements.txt
└── README.md
```

## Local Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/MouadBaghdadi/BirdSight-Bird-Classification-with-XAI.git
cd BirdSight-Bird-Classification-with-XAI

python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the trained model checkpoint

Model weights are excluded from Git due to GitHub's 100 MB file limit. Place your checkpoint at:

```text
models/swin_s_latest.pth
```

The loader in `xai/swin_classifier.py` supports both:
- A checkpoint dict with keys `model_state_dict`, `num_classes` (default `200`), and `image_size` (default `224`).
- A raw PyTorch `state_dict` matching `torchvision.models.swin_s`.

### 4. Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## API Reference

### `POST /predict`
Multipart form-data with field `image` (JPEG/PNG).

```json
{
  "class_name": "Red bellied Woodpecker",
  "species_name": "Red bellied Woodpecker",
  "life_stage": "",
  "confidence": 87.4,
  "audio_path": null,
  "class_index": 189
}
```

### `POST /heatmap`
Multipart form-data with field `image` (JPEG/PNG).

```json
{
  "heatmap_url": "/static/uploads/heatmap_1797631681892.png",
  "original_url": "/static/uploads/temp_1797631681892_bird.jpg",
  "success": true
}
```

## Notes & Known Limitations

- **Closed-set taxonomy:** The model classifies among the 200 species in CUB-200-2011; species outside that set are mapped to the closest visual class.
- **Bird call audio:** `static/audio/` is empty by default; adding `<species_name>.mp3` or `.wav` files enables audio playback automatically.
- **Development server:** `app.py` uses Flask's built-in server for local use. For production deployment, run behind a WSGI server (e.g., Gunicorn or Waitress) with upload cleanup/rotation.
- **Why LayerCAM over Grad-CAM?** On `swin_s`, Stage 4 (`model.norm`) reduces inputs to `7×7` tokens after shifted-window mixing, which causes standard globally-pooled Grad-CAM to spill horizontally and vertically into backgrounds (e.g., water or sky). Computing LayerCAM on Stage 3 (`14×14`) preserves spatial locality without masking or post-hoc heuristics.

## License

No license file is currently specified. Feel free to add one (e.g., MIT) before redistributing.
