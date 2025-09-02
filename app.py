from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
import numpy as np
import cv2, json, os
from PIL import Image
from io import BytesIO
import pandas as pd
import base64

app = Flask(__name__)

# Load model
model = load_model("best_model.h5")

# Ensure classes.json exists
csv_file = "labels.csv"
json_file = "classes.json"
if not os.path.exists(json_file):
    df = pd.read_csv(csv_file)
    class_dict = {str(idx): row["Name"] for idx, row in df.iterrows()}
    with open(json_file, "w") as f:
        json.dump(class_dict, f, indent=4)

with open(json_file, "r") as f:
    class_names = json.load(f)

def preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.equalizeHist(img)
    img = img / 255.0
    img = cv2.resize(img, (32, 32))
    img = img.reshape(1, 32, 32, 1)
    return img

# Routes
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/webcam")
def webcam_page():
    return render_template("webcam.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded", 400
    file = request.files["file"]
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    processed_img = preprocess(img)
    preds = model.predict(processed_img)
    class_id = int(np.argmax(preds))
    confidence = float(np.max(preds))
    class_label = class_names.get(str(class_id), str(class_id))

    # Encode image to base64 for preview
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    buffer = BytesIO()
    pil_img.save(buffer, format="PNG")
    img_str = base64.b64encode(buffer.getvalue()).decode()

    return jsonify({
        "class_id": class_id,
        "class_label": class_label,
        "confidence": round(confidence, 4),
        "image": img_str
    })

@app.route("/predict_webcam", methods=["POST"])
def predict_webcam():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    processed_img = preprocess(img)
    preds = model.predict(processed_img)
    class_id = int(np.argmax(preds))
    confidence = float(np.max(preds))
    class_label = class_names.get(str(class_id), str(class_id))
    return jsonify({"class_id": class_id, "class_label": class_label, "confidence": round(confidence,4)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
