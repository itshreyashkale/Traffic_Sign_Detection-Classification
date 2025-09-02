from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
import tensorflow as tf
import cv2
import json

# -----------------------------
# Load trained model
# -----------------------------
model = load_model("best_model.h5")

# If you have class names mapping (like stop, turn, etc.)
try:
    with open("classes.json", "r") as f:
        class_names = json.load(f)
except:
    class_names = None

app = Flask(__name__)

# -----------------------------
# Preprocess function
# -----------------------------
def preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)       # grayscale
    img = cv2.equalizeHist(img)                       # histogram equalization
    img = img / 255.0                                 # normalize
    img = cv2.resize(img, (32, 32))                   # resize
    img = img.reshape(1, 32, 32, 1)                   # add batch & channel
    return img

# -----------------------------
# Prediction route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Invalid image"}), 400

    processed_img = preprocess(img)
    preds = model.predict(processed_img)
    
    class_id = int(np.argmax(preds))
    confidence = float(np.max(preds))

    if class_names:
        class_label = class_names.get(str(class_id), str(class_id))
    else:
        class_label = str(class_id)

    return jsonify({
        "class_id": class_id,
        "class_label": class_label,
        "confidence": round(confidence, 4)
    })

# -----------------------------
# Run Flask app
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
