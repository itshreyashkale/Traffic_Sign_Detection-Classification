"""Flask application for GTSRB traffic-sign image classification."""

from __future__ import annotations

import base64
import json
import logging
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/traffic_sign_classifier.keras"))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = ROOT / MODEL_PATH
CLASS_NAMES_PATH = Path(os.getenv("CLASS_NAMES_PATH", "classes.json"))
if not CLASS_NAMES_PATH.is_absolute():
    CLASS_NAMES_PATH = ROOT / CLASS_NAMES_PATH

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
MAX_CONTENT_LENGTH_MB = int(os.getenv("MAX_CONTENT_LENGTH_MB", "8"))
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH_MB * 1024 * 1024


def load_class_names() -> dict[str, str]:
    """Load class labels from JSON, falling back to labels.csv."""
    if CLASS_NAMES_PATH.exists():
        with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
            loaded = json.load(file)
        return {str(key): str(value) for key, value in loaded.items()}

    csv_path = ROOT / "labels.csv"
    if csv_path.exists():
        import csv

        with csv_path.open("r", encoding="utf-8", newline="") as file:
            rows = csv.DictReader(file)
            return {
                str(row["ClassId"]): str(row["Name"])
                for row in rows
                if row.get("ClassId") is not None and row.get("Name") is not None
            }

    raise FileNotFoundError(
        f"Class mapping not found. Expected {CLASS_NAMES_PATH} or {csv_path}."
    )


def resolve_model_path() -> Path:
    """Find an available model without silently selecting an incompatible file."""
    candidates = [
        MODEL_PATH,
        ROOT / "best_model.h5",
        ROOT / "model_trained.keras",
        ROOT / "model_trained.h5",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "No trained model was found. Put a compatible model at "
        f"{MODEL_PATH} or configure MODEL_PATH."
    )


def load_classifier() -> Any:
    """Load the trained Keras model lazily at application startup."""
    import tensorflow as tf

    selected_model = resolve_model_path()
    logger.info("Loading traffic-sign model from %s", selected_model)
    return tf.keras.models.load_model(selected_model, compile=False)


class_names = load_class_names()
model = None
model_load_error: str | None = None

try:
    model = load_classifier()
except Exception as exc:  # Keep health endpoint and UI available for setup diagnostics.
    model_load_error = str(exc)
    logger.exception("Model could not be loaded")


def preprocess(image: np.ndarray) -> np.ndarray:
    """Apply the same grayscale/equalization/normalization used by training."""
    if image is None or image.size == 0:
        raise ValueError("The uploaded file is not a valid image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    normalized = gray.astype(np.float32) / 255.0
    return normalized.reshape(1, 32, 32, 1)


def predict_image(image: np.ndarray) -> dict[str, Any]:
    """Run inference and map the predicted class index to its display label."""
    if model is None:
        raise RuntimeError(
            "The classification model is unavailable. Check MODEL_PATH and server logs."
        )

    batch = preprocess(image)
    probabilities = np.asarray(model.predict(batch, verbose=0))
    if probabilities.ndim != 2 or probabilities.shape[0] != 1:
        raise RuntimeError("The model returned an unexpected prediction shape.")

    scores = probabilities[0]
    class_id = int(np.argmax(scores))
    confidence = float(scores[class_id])
    label = class_names.get(str(class_id), f"Class {class_id}")
    is_confident = confidence >= CONFIDENCE_THRESHOLD

    return {
        "class_id": class_id,
        "class_label": label if is_confident else "Unknown",
        "predicted_label": label,
        "confidence": round(confidence, 4),
        "is_confident": is_confident,
    }


def read_uploaded_image() -> np.ndarray:
    """Decode a validated multipart image upload."""
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        raise ValueError("Upload an image using the 'file' field.")

    safe_name = secure_filename(uploaded.filename)
    extension = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported image type. Use PNG, JPG, JPEG, WEBP, or BMP.")

    raw = uploaded.read()
    if not raw:
        raise ValueError("The uploaded file is empty.")

    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("Could not decode the uploaded image.")
    return decoded


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error: RequestEntityTooLarge):
    return jsonify({"error": f"Image exceeds the {MAX_CONTENT_LENGTH_MB} MB upload limit."}), 413


@app.get("/")
def home():
    return render_template("index.html", confidence_threshold=CONFIDENCE_THRESHOLD)


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok" if model is not None else "degraded",
            "model_loaded": model is not None,
            "model_error": model_load_error,
            "classes": len(class_names),
        }
    ), (200 if model is not None else 503)


@app.post("/predict")
@app.post("/predict_webcam")
def predict():
    try:
        image = read_uploaded_image()
        result = predict_image(image)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        logger.error("Prediction unavailable: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.exception("Unexpected prediction failure")
        return jsonify({"error": "Prediction failed due to an internal server error."}), 500

    # Return a normalized preview image only for the file-upload endpoint.
    if request.path == "/predict":
        preview = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        buffer = BytesIO()
        Image.fromarray(preview).save(buffer, format="JPEG", quality=88)
        result["image"] = base64.b64encode(buffer.getvalue()).decode("ascii")

    return jsonify(result)


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
    )
