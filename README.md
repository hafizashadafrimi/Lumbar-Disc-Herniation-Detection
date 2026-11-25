# Lumbar Disc Herniation Detection

### FYDP Defense – Research-Based Project

**Author:** Hafiza Shadaf Rimi

A Flask-based deep learning application developed as a Final Year Design Project (FYDP). The system analyzes a single sagittal lumbar MRI image to automatically detect the lumbar region, identify individual intervertebral discs, and classify each detected disc as **Herniated** or **Non-Herniated**.

The application integrates two YOLOv8 object detection models and a custom VGG19–ResNet50 hybrid classification model to provide automated disc-wise analysis. It also offers optional Grad-CAM heatmap visualization to highlight image regions that influence classification predictions.

---

## Project Overview

The application provides an interactive web interface where users can upload a lumbar MRI image and view the complete analysis, including:

- Detected lumbar region.
- Individual detected intervertebral discs.
- Disc-wise herniation classification.
- Prediction confidence scores.
- Optional Grad-CAM heatmap visualization.

## System Workflow

1. **MRI Image Upload:** Upload a single sagittal lumbar MRI image through the Flask web interface.
2. **Lumbar Region Detection:** The first YOLOv8 model detects and localizes the lumbar region in the uploaded image.
3. **Individual Disc Detection:** The second YOLOv8 model detects individual intervertebral discs within the localized lumbar region and extracts their cropped images.
4. **Disc Classification:** The VGG19–ResNet50 hybrid classifier analyzes each detected disc crop and predicts whether it is Herniated or Non-Herniated.
5. **Prediction Results:** The interface displays detected disc locations, predicted classes, and confidence scores.
6. **Grad-CAM Visualization:** Users can optionally view Grad-CAM heatmaps to understand which image regions influenced the hybrid model's predictions.

## Model Architecture

The system consists of three trained deep learning models:

| Model | Purpose |
|---|---|
| YOLOv8 Lumbar Region Detector | Localizes the lumbar region |
| YOLOv8 Individual Disc Detector | Detects and extracts individual discs |
| VGG19–ResNet50 Hybrid Classifier | Classifies discs as Herniated or Non-Herniated |

## Reported Model Performance

| Component | Evaluation Metric | Result |
|---|---|---:|
| YOLOv8 Lumbar Region Detector | mAP@0.5 | 99.50% |
| YOLOv8 Individual Disc Detector | mAP@0.5 | 97.80% |
| VGG19–ResNet50 Hybrid Classifier | Accuracy | 96.43% |
| VGG19–ResNet50 Hybrid Classifier | ROC-AUC | 0.9915 |
| VGG19–ResNet50 Hybrid Classifier | Macro F1-Score | 0.9602 |

**Evaluation Note:** The two object detection models were evaluated separately. Classification metrics were measured on 336 test disc crops from a single-hospital dataset using a crop-level split. Performance on unseen patients remains to be established.

## Technologies Used

- **Programming Language:** Python
- **Backend Framework:** Flask
- **Object Detection:** YOLOv8
- **Feature Extraction:** VGG19 and ResNet50
- **Classification:** Custom VGG19–ResNet50 Hybrid Architecture
- **Explainable AI:** Grad-CAM
- **Deep Learning Framework:** TensorFlow / Keras
- **Frontend:** HTML, CSS, Jinja2

## Project Structure

```text
Lumbar-Disc-Herniation-Detection/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
├── .gitignore
├── .gitattributes
│
├── models/
│   ├── lumbar_region_detector.pt
│   ├── individual_disc_detector.pt
│   └── hybrid_classifier.keras
│
└── templates/
    └── index.html
```

*Note: Model filenames above are illustrative. Replace them with the actual filenames used in the application.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hafizashadafrimi/Lumbar-Disc-Herniation-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Lumbar-Disc-Herniation-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows (Git Bash):**

```bash
source .venv/Scripts/activate
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Model Weights

Place the three trained model weight files in the expected `models/` directory and ensure their paths match the configuration in `app.py`.

### 7. Run the Flask Application

```bash
python app.py
```

Open the local URL displayed in the terminal in your web browser.

## Grad-CAM Visualization

The application provides an optional Grad-CAM visualization feature for the hybrid classifier. It generates heatmaps that highlight image regions contributing to the model's classification prediction.

This feature supports visual interpretation of the model's output and provides additional insight into the classification process.

## Intended Use

This project was developed as an academic Final Year Design Project (FYDP) with a research-based approach to lumbar disc herniation detection and analysis.

It is intended for research, educational, and demonstration purposes only. The predictions are not a substitute for professional medical evaluation or diagnosis.

---

**Developed by Hafiza Shadaf Rimi**

*FYDP Defense – Research-Based Project*
