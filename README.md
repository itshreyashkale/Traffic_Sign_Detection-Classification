# Traffic Sign Recognition

A computer vision project that classifies German traffic signs into **43 GTSRB categories** using a convolutional neural network (CNN), with a Flask web interface for image upload and live webcam inference.

> This is an educational computer-vision project, not a safety-certified driver-assistance system. Predictions must not be used to make real-world driving decisions.


## Visual results

The following figures are the experiment visuals already included in this repository.

### Project and dataset overview

![Traffic sign project overview](graphs%20and%20images/overview.png)

### Dataset class distribution

![Traffic sign class distribution](graphs%20and%20images/distribution.png)

### Image preprocessing

![Grayscale preprocessing example](graphs%20and%20images/gray_scale.png)

### Training performance

| Accuracy | Loss |
|---|---|
| ![Training and validation accuracy](graphs%20and%20images/accuracy.png) | ![Training and validation loss](graphs%20and%20images/loss.png) |

### Experiment output

<details>
<summary>View recorded terminal output screenshots</summary>

![Training output 1](graphs%20and%20images/terminal_1.png)

![Training output 2](graphs%20and%20images/terminal_2.png)

![Training output 3](graphs%20and%20images/terminal_3.png)

</details>

> Figures are repository artifacts from the original experiment. They are included for visual documentation; no new metrics or model performance claims are inferred from the screenshots.

## Suggested GitHub topics

`traffic-sign-recognition` · `traffic-sign-classification` · `computer-vision` · `deep-learning` · `convolutional-neural-network` · `cnn` · `tensorflow` · `keras` · `opencv` · `python` · `flask` · `image-classification` · `gtsrb` · `machine-learning` · `real-time-inference`

## Project overview

The repository contains a Flask inference application, browser-based image/webcam interface, training and evaluation scripts, the 43-class label mapping, and the original model artifacts. The application uses the original trained model when it is available; the model files are intentionally not duplicated in this repository's new `models/` folder.

### Features

- Classifies traffic signs across 43 GTSRB categories.
- Upload an image and receive the predicted class and confidence score.
- Use a browser camera for repeated predictions.
- Preprocesses inputs with grayscale conversion, histogram equalization, and 32 × 32 resizing.
- Returns an `Unknown` result when confidence is below the configured threshold.
- Includes scripts for dataset preparation, training, and evaluation.

## Repository structure

```text
.
├── app.py                      # Flask inference API and web application
├── TrafficSigns_main.py        # Original model training workflow
├── TrafficSigns_test.py        # OpenCV desktop webcam inference
├── classes.json                # Class ID to label mapping
├── labels.csv                  # GTSRB class labels
├── requirements.txt            # Runtime dependencies
├── .env.example                # Optional configuration
├── .gitignore
├── templates/
│   └── index.html              # Upload and browser webcam interface
├── graphs and images/          # Existing experiment visuals
└── models/
    └── .gitkeep                # Put a compatible model here (not committed)
```

The repository also retains the original model artifact files at the root for compatibility. Large model files are excluded from new commits by `.gitignore`; existing Git history and already tracked artifacts are not rewritten.

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/itshreyashkale/Traffic_Sign_Detection-Classification.git
cd Traffic_Sign_Detection-Classification
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow installation support depends on the Python version and operating system. Use a Python version supported by the TensorFlow release installed in your environment.

### 4. Prepare the model

The inference app looks for a model in this order:

1. The path configured by `MODEL_PATH` (default: `models/traffic_sign_classifier.keras`).
2. `best_model.h5` in the repository root.
3. `model_trained.keras` in the repository root.
4. `model_trained.h5` in the repository root.
5. `model_trained.p` in the repository root (legacy Keras pickle).

The original model artifacts are present in the repository's existing history/current root where previously committed. For a fresh checkout where an artifact is unavailable, place a compatible trained Keras model at `models/traffic_sign_classifier.keras`.

The model must accept a batch of grayscale 32 × 32 images and output 43 class probabilities, using the same preprocessing used during training.

### 5. Run the web application

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. Allow camera access when using webcam mode. Camera access generally requires localhost or HTTPS.

## API

### `GET /`

Serves the web interface.

### `GET /health`

Returns application/model readiness.

### `POST /predict` and `POST /predict_webcam`

Send multipart form data with an image field named `file`.

Example response:

```json
{
  "class_id": 14,
  "class_label": "Stop",
  "confidence": 0.98,
  "is_confident": true
}
```

Invalid or missing image uploads return a JSON error with an appropriate HTTP status.

## Training

The original training script expects the GTSRB training images in this layout:

```text
myData/
├── 0/
├── 1/
├── 2/
└── .../
```

It also reads `labels.csv`. The dataset is not bundled in this repository. Update the paths and training configuration in `TrafficSigns_main.py` for your dataset environment before running:

```bash
python TrafficSigns_main.py
```

The original training workflow uses OpenCV, NumPy, Pandas, scikit-learn, Matplotlib, and TensorFlow/Keras. It writes model checkpoints and training outputs locally.

## Model and evaluation notes

- Input size: 32 × 32 pixels.
- Input channels: 1 (grayscale).
- Output classes: 43.
- Preprocessing: BGR to grayscale, histogram equalization, normalization to [0, 1].
- Architecture: CNN with convolution, max-pooling, dropout, and dense classification layers.

The repository's historical training script contains both a custom CNN workflow and an additional MobileNetV2 experiment section. Treat the checked-in weights as existing project artifacts; retraining may require dataset setup and code/configuration review.

## Limitations

- A prediction is limited by the quality, lighting, framing, and scale of the supplied image.
- Confidence is the model's estimated probability, not a guarantee of correctness.
- The training dataset and retraining workflow are separate from the lightweight inference app.
- The webcam feature requires browser permission and a supported camera.
- No production, automotive, or functional-safety validation is provided.

## Technology stack

Python · TensorFlow/Keras · OpenCV · NumPy · Flask · HTML · CSS · JavaScript

## License

No license is currently specified. 
