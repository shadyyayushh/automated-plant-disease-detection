# 🌿 Flora AI — Automated Plant Disease Detection

An AI-powered plant disease detection system built using Deep Learning and a fine-tuned EfficientNetB0 model. Flora AI classifies plant leaf images into 15 categories and provides disease information, recommendations, and Grad-CAM visual explanations.

## 🚀 Live Demo

**[Try Flora AI]([https://flora-ai-plant-disease.streamlit.app/](https://flora-ai-plant-disease.streamlit.app/))**

## 📊 Model Performance

| Metric | Score |
|---|---:|
| Test Accuracy | 95.57% |
| Macro F1-Score | 94.76% |
| Weighted F1-Score | 95.60% |
| Test Loss | 0.134 |

**Selected Model:** Fine-Tuned EfficientNetB0  
**Input Image Size:** 224 × 224  
**Classification Categories:** 15

## ✨ Features

- Plant leaf image upload and preview.
- Automated classification across 15 categories.
- Prediction confidence and top-3 predictions.
- Disease descriptions and recommendations.
- Grad-CAM heatmap and visual explanations.
- Interactive Streamlit web application.
- Dedicated model and project information pages.

## 🖥️ Application Screenshots

### Home Page
![Flora AI Home](Documentation/Screenshot/01_Home_Page.png)

### Disease Detection
![Image Upload](Documentation/Screenshot/02_Image_Upload.png)

### Prediction Result
![Prediction Result](Documentation/Screenshot/03_Prediction_Result.png)

### Top-3 Predictions
![Top 3 Predictions](Documentation/Screenshot/04_Top_3_Predictions.png)

### Disease Recommendations
![Disease Recommendations](Documentation/Screenshot/05_Disease_Recommendations.png)

### Grad-CAM Explainability
![Grad-CAM](Documentation/Screenshot/06_GradCAM_Explainability.png)

### Model Performance
![About Model](Documentation/Screenshot/07_About_Model.png)

### Project Information
![About Project](Documentation/Screenshot/08_About_Project.png)

## 🛠️ Technology Stack

- **Programming:** Python
- **Deep Learning:** TensorFlow, Keras
- **Architecture:** EfficientNetB0
- **Computer Vision:** OpenCV, Pillow
- **Data Analysis:** NumPy, Pandas, Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Deployment:** Streamlit Community Cloud

## 📂 Project Structure

```text
Project_3_Plant_Disease_Detection/
│
├── App/
│   ├── app.py
│   ├── disease_info.json
│   ├── requirements.txt
│   └── README.md
│
├── Dataset/
│   └── PlantVillage/              # Not included in GitHub
│
├── Models/
│   ├── final_plant_disease_model.keras
│   ├── class_mapping.json
│   └── preprocessing_config.json
│
├── Notebook/
│   └── Automated_Plant_Disease_Detection.ipynb
│
├── Results/
├── Tables/
├── Visualizations/
│   └── GradCAM/
│
├── Documentation/
│   └── Screenshot/
│
└── .gitignore
```

## ⚙️ Run Locally

1. Clone the repository:

```bash
git clone https://github.com/shadyyayushh/automated-plant-disease-detection.git
cd automated-plant-disease-detection
```

2. Create and activate a virtual environment.

3. Install dependencies:

```bash
pip install -r App/requirements.txt
```

4. Launch the application:

```bash
streamlit run App/app.py
```

## 🧠 Explainable AI

The application uses Grad-CAM (Gradient-weighted Class Activation Mapping) to generate visual heatmaps that highlight image regions influencing the model's predictions.

## ⚠️ Disclaimer

Predictions are AI-generated and intended for educational and informational purposes. They should not replace professional agricultural diagnosis.

## 👨‍💻 Developer

**Ayush Kushwaha**  
B.Tech — Computer Science and Engineering (AI & ML)

- **GitHub:** [shadyyayushh](https://github.com/shadyyayushh)
- **Project Repository:** [Automated Plant Disease Detection]([https://github.com/shadyyayushh/automated-plant-disease-detection](https://github.com/shadyyayushh/automated-plant-disease-detection))
- **Live Application:** [Flora AI](https://flora-ai-plant-disease.streamlit.app/)

---

*Developed as part of the Labmentix AI/ML Internship Project.*
