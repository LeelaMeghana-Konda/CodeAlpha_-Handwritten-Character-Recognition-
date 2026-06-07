# Handwritten Character Recognition (AI Studio)

A premium handwritten digit and character recognition system using Convolutional Neural Networks (CNN).

## Features
- **Dual Mode**: Recognition for digits (MNIST) and balanced characters (EMNIST).
- **CNN Architecture**: Deep learning model optimized for spatial feature extraction in handwritten strokes.
- **Interactive Canvas**: High-fidelity drawing board with real-time feedback.
- **Backend API**: Flask-based inference server.

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train the models:
   ```bash
   python training/train_mnist.py
   python training/train_emnist.py
   ```

3. Start the backend:
   ```bash
   python backend/app.py
   ```

4. Open `frontend/index.html` in your browser.

## Technologies
- **TensorFlow/Keras**: Model definition and training.
- **Flask**: Backend API.
- **OpenCV/Pillow**: Image preprocessing.
- **Vanilla JS/CSS**: Modern UI with Glassmorphism.
