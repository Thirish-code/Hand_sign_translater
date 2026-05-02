# Hand Sign Language Translator

## Overview
Real-time ASL hand sign recognition using CNN trained on 
87,000 images across 29 classes. Achieves 86% validation 
accuracy and 100% test accuracy with live webcam prediction.

## Tech Stack
Python, TensorFlow, Keras, OpenCV, NumPy, Matplotlib

## Results
- Training Accuracy: 98%
- Validation Accuracy: 86.09%
- Test Accuracy: 100% (28/28)
- Early stopping at epoch 16, best weights from epoch 11

## Dataset
ASL Alphabet Dataset — Kaggle (87,000 images, 29 classes)

## How to Run
# Install dependencies
pip install tensorflow opencv-python numpy matplotlib

# Real-time webcam prediction
python realtime_predict.py