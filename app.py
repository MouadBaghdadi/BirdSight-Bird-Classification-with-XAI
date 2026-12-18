import json
import os
import re
import threading
import time
import traceback

import matplotlib

matplotlib.use("Agg")

import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from PIL import Image
from werkzeug.utils import secure_filename

from xai.attention_visualizer import get_preprocess_transform, visualize_swin_attention
from xai.swin_classifier import load_swin_s_model

app = Flask(__name__, static_folder="static")
model_lock = threading.Lock()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "swin_s_latest.pth")
CLASSES_PATH = os.path.join(BASE_DIR, "static", "data", "classes.txt")
AUDIO_JSON_PATH = os.path.join(BASE_DIR, "static", "data", "bird_audio.json")
UPLOADS_DIR = os.path.join(app.static_folder, "uploads")
AUDIO_DIR = os.path.join(app.static_folder, "audio")


def create_folders():
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    os.makedirs(AUDIO_DIR, exist_ok=True)


def load_class_names(path: str = CLASSES_PATH) -> dict[int, str]:
    """Load CUB-200-2011 classes.txt as 0-based index -> clean species name."""
    names: dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            if len(parts) == 2:
                raw_index, raw_name = parts
                idx = int(raw_index) - 1
                clean_name = raw_name.split(".", 1)[-1].replace("_", " ").strip()
                names[idx] = clean_name
    return names


def load_bird_audio_data(path: str = AUDIO_JSON_PATH):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_audio_path(species_name: str) -> str | None:
    base_audio_name = re.sub(r"[^a-z0-9]+", "_", species_name.lower()).strip("_")
    for ext in ("mp3", "wav"):
        candidate = os.path.join(AUDIO_DIR, f"{base_audio_name}.{ext}")
        if os.path.exists(candidate):
            return f"/static/audio/{base_audio_name}.{ext}"
    return None


create_folders()

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model checkpoint not found at {MODEL_PATH}")

print(f"Loading Swin-S checkpoint from {MODEL_PATH}...")
model, num_classes, image_size = load_swin_s_model(MODEL_PATH, device="cpu")
preprocess = get_preprocess_transform(image_size)
class_names = load_class_names()
bird_audio_data = load_bird_audio_data()
print(f"Model ready: swin_s | num_classes={num_classes} | image_size={image_size} | labels={len(class_names)}")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
        input_tensor = preprocess(img).unsqueeze(0)

        with model_lock, torch.no_grad():
            logits = model(input_tensor)
            probabilities = F.softmax(logits, dim=-1)[0]
            predicted_idx = int(torch.argmax(probabilities).item())
            confidence = float(probabilities[predicted_idx].item() * 100.0)

        class_index = predicted_idx + 1
        full_class_name = class_names.get(predicted_idx, f"Class {class_index}")

        species_name = full_class_name
        life_stage = ""
        matches = re.match(r"^(.*?)(?:\s*\(([^)]+)\))?$", full_class_name)
        if matches:
            species_name = matches.group(1).strip()
            if matches.group(2):
                life_stage = matches.group(2).strip()

        audio_path = resolve_audio_path(species_name)

        return jsonify({
            "class_name": full_class_name,
            "species_name": species_name,
            "life_stage": life_stage,
            "confidence": confidence,
            "audio_path": audio_path,
            "class_index": class_index,
        })

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/heatmap", methods=["POST"])
def generate_heatmap():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    try:
        create_folders()
        timestamp = int(time.time() * 1000)
        safe_name = secure_filename(file.filename) or "upload.jpg"
        temp_filename = f"temp_{timestamp}_{safe_name}"
        temp_path = os.path.join(UPLOADS_DIR, temp_filename)
        file.save(temp_path)

        heatmap_filename = f"heatmap_{timestamp}.png"
        heatmap_path = os.path.join(UPLOADS_DIR, heatmap_filename)

        with model_lock:
            visualize_swin_attention(
                image_path=temp_path,
                save_path=heatmap_path,
                model=model,
                image_size=image_size,
                class_names=class_names,
                show_plot=False,
            )

        if not os.path.exists(heatmap_path):
            return jsonify({"error": "Failed to generate heatmap image"}), 500

        return jsonify({
            "heatmap_url": f"/static/uploads/{heatmap_filename}",
            "original_url": f"/static/uploads/{temp_filename}",
            "success": True,
        })

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
