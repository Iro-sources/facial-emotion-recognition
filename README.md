
# Facial Emotion Recognition

An academic image processing and deep learning project
completed during my Bachelor's degree in Computer Science.

The project explores facial expression classification using
the FER2013 dataset and compares three neural network
architectures through image preprocessing, data augmentation,
transfer learning and model evaluation.

## Model Architectures

- Custom Convolutional Neural Network (CNN)
- ResNet50 with Transfer Learning
- VGG16 with Transfer Learning

## Dataset

The project uses the FER2013 dataset, containing 48 × 48
grayscale facial images categorized into seven classes:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Image Processing

- Grayscale conversion
- Image resizing
- Pixel normalization
- Histogram equalization
- Gaussian blur
- Data augmentation
- One-hot encoding

## Model Evaluation

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices
- Training and validation performance
- Comparative model analysis

## Technologies

- Python
- TensorFlow
- Keras
- OpenCV
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Pillow

## Project Structure

```text
facial-emotion-recognition/
├── facial_emotion_recognition.py
├── requirements.txt
├── report.docx
├── .gitignore
└── README.md
```

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Obtain the FER2013 dataset and organize the images into
`Data/train/` and `Data/test/`, with separate subdirectories
for each emotion class.

## Running the Project

```bash
python facial_emotion_recognition.py
```

## Project Report

The original [academic report](report.docx) contains the
methodology, model architectures, experimental results,
confusion matrices and comparative performance analysis.

## Academic Context

This project demonstrates practical knowledge of image
processing, computer vision, convolutional neural networks,
transfer learning and deep learning model evaluation.
