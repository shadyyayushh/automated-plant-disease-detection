
# Automated Plant Disease Detection

## Project Overview

An AI-powered plant disease classification system developed
using Deep Learning and Computer Vision.

The application uses a fine-tuned EfficientNetB0 model to classify
plant leaf images into 15 disease and healthy categories.

## Features

- Upload plant leaf images.
- Predict plant disease categories.
- Display prediction confidence.
- Show top 3 predictions.
- Generate Grad-CAM heatmaps.
- Visualize important image regions.
- Display general disease information and recommendations.

## Technology Stack

- Python
- TensorFlow / Keras
- EfficientNetB0
- OpenCV
- NumPy
- Pandas
- Streamlit

## Dataset

- Dataset: PlantVillage subset
- Total Images: 20,638
- Number of Classes: 15
- Image Dimensions: 224 x 224
- Training Split: 70%
- Validation Split: 15%
- Testing Split: 15%

Note: This project uses a 15-class subset of PlantVillage,
not the complete 38-class dataset.

## Model Performance

Selected Model: Fine-Tuned EfficientNetB0

| Metric | Result |
|---|---:|
| Test Accuracy | 95.57% |
| Test Loss | 0.1340 |
| Macro F1-Score | 0.9476 |
| Weighted F1-Score | 0.9560 |

## Project Structure

    Project_3_Plant_Disease_Detection/
    ├── Dataset/
    │   └── PlantVillage/
    ├── Notebook/
    │   └── Automated_Plant_Disease_Detection.ipynb
    ├── Models/
    │   ├── final_plant_disease_model.keras
    │   └── class_mapping.json
    ├── Visualizations/
    │   └── GradCAM/
    ├── Results/
    └── App/
        ├── app.py
        ├── disease_info.json
        ├── requirements.txt
        └── README.md

## Installation

Install dependencies:

    pip install -r requirements.txt

## Run the Application

From the project root directory:

    streamlit run App/app.py

Ensure the trained model and class mapping JSON
are available in the Models directory.

## Model Input

- Image format: JPG, JPEG, PNG
- Input dimensions: 224 x 224
- Color channels: RGB
- Pixel normalization: 0 to 1

The model includes an internal Rescaling layer.

## Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping)
visualizes image regions that influence model predictions.

## Disclaimer

This application is an educational AI project.
Predictions are not confirmed agricultural diagnoses.
Consult a qualified agricultural expert before making
plant disease treatment decisions.

---

Developed as part of the Labmentix AI/ML Internship Project.
