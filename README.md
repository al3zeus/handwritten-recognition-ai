# Handwritten Digit Recognition – My First AI Project

This is my first AI project.
The model was trained using the MNIST dataset to recognize handwritten digits (0–9).

------------------------------------------------------------

## Project Overview

This project demonstrates the complete Machine Learning pipeline:

- Loading and preprocessing data
- Building a neural network using TensorFlow/Keras
- Training the model on MNIST
- Saving the trained model
- Performing inference on custom images
- Real-time digit prediction using an OpenCV drawing canvas

------------------------------------------------------------

## Dataset

The model was trained using the MNIST dataset:

- 60,000 training images
- 10,000 testing images
- 28*28 grayscale handwritten digit images

MNIST is one of the most well-known benchmark datasets in computer vision and machine learning.

------------------------------------------------------------

## Model Architecture

Neural Network Structure:

- Flatten layer (28*28)
- Dense (128 neurons, ReLU)
- Dense (128 neurons, ReLU)
- Dense (10 neurons, Softmax)

Loss Function:
- Sparse Categorical Crossentropy

Optimiser:
- Adam

------------------------------------------------------------

## Features

- Train the model from scratch
- Save and load trained model
- Predict digits from image files
- Interactive drawing canvas for real-time prediction

------------------------------------------------------------

## How to Run

1) Install dependencies:

pip install -r requirements.txt

2) Train the model:

python train.py

3) Run the drawing application:

python main.py

------------------------------------------------------------

## Requirements

- TensorFlow
- OpenCV
- NumPy
- Matplotlib

------------------------------------------------------------

## What I Learned

- Fundamentals of neural networks
- Data normalization and preprocessing
- Model training and evaluation
- Saving and loading trained models
- Real-time inference with OpenCV

------------------------------------------------------------

## Future Improvements

- Implement Convolutional Neural Networks (CNN)
- Add model evaluation metrics

------------------------------------------------------------

Author:
Alexander Manzano