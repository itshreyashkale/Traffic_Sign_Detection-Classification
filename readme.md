# Traffic Sign Detection

This repository presents a comprehensive implementation of a Traffic Sign Classification system utilizing Convolutional Neural Networks (CNNs). The primary objective is to accurately classify various traffic sign images, facilitating applications in autonomous driving and intelligent transportation systems.

## Introduction

Traffic sign recognition is crucial for the development of self-driving vehicles and intelligent road systems. This project employs a CNN to classify images of traffic signs into 43 distinct categories. By integrating image preprocessing and data augmentation techniques, the model achieves robust performance, making it suitable for real-world applications.

## Dataset

The project utilizes the German Traffic Sign Recognition Benchmark (GTSRB) dataset, which comprises over 35,000 images across 43 traffic sign classes. The images vary in size, lighting conditions, and angles, presenting a challenging classification task.

### Data Split

- **Training Set:** 80% of the dataset  
- **Validation Set:** 20% of the training data  
- **Test Set:** 20% of the total dataset  

## Model Architecture

The CNN model is constructed using the Keras framework and includes the following components:

- **Convolutional Layers:** Extract features from the input images.  
- **MaxPooling Layers:** Reduce the spatial dimensions of feature maps.  
- **Dropout Layers:** Prevent overfitting by randomly setting a fraction of input units to 0 during training.  
- **Dense Layers:** Perform final classification using a softmax activation function.  

### Model Summary

- Two sets of Convolutional and MaxPooling layers.  
- Dropout layers with a 50% rate to enhance generalization.  
- A fully connected layer followed by a softmax output layer.  

## Installation and Setup

### Prerequisites

Ensure Python 3.8+ is installed, then install the required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow keras opencv-python pillow albumentations flask flask-cors tqdm joblib

Optional packages for production or advanced features:
pip install gunicorn beautifulsoup4 lxml

Project Setup

Clone the repository.

Ensure the dataset is structured appropriately (GTSRB or your own images).

Place the model file best_model.h5 in the project root directory.

Training and Evaluation

Preprocess images using grayscale conversion, histogram equalization, and resizing to 32x32 pixels.

Apply data augmentation techniques such as rotation, flipping, and brightness/contrast adjustments.

Compile and train the CNN model:
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_data, validation_data=val_data, epochs=10, batch_size=50)

Save the best-performing model using a checkpoint based on validation accuracy.

Evaluate the model on the test set and visualize performance metrics like confusion matrix, precision, recall, and F1-score.

Web Interface

The web interface is developed using Flask and provides two modes:

File Upload: Upload an image to receive a class prediction.

Webcam Prediction: Start the camera to detect and classify traffic signs in real-time.

The user interface is designed to be responsive and clean, utilizing HTML, CSS, and JavaScript.

Model Improvements & Add-ons

Real-time prediction smoothing by averaging predictions over multiple frames to reduce flickering.

Confidence threshold (e.g., >0.7) for spoken labels to ensure reliable predictions.

Handling for "Unknown" class in cases of low-confidence predictions.

Future enhancements may include integrating advanced architectures like MobileNet, ResNet, or EfficientNet for improved accuracy.

Usage
Run Flask App
python app.py

Open a browser and navigate to: http://127.0.0.1:5000

Upload an image or start the camera to get predictions.

Train Model from Scratch
python TrafficSigns_main.py

Notes

Ensure the classes.json file exists for class label mapping.

Real-time webcam predictions require browser permissions to access the camera.

The model and UI enhancements are modular, allowing for future updates and improvements.

Download The data file form  < https://drive.google.com/file/d/17r2ALWieqqqHcFLOWqlTxl_Iu7TroR0G/view?usp=sharing > extract and paste in your project directory.
