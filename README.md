# 🎓 GradeAI: Premium Student Performance Predictor

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Web-Flask-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)

GradeAI is a full-stack machine learning application designed to predict student academic success with high precision. By analyzing historical performance, behavioral patterns, and demographic data, GradeAI provides students and educators with actionable insights and dynamic certainty scores.

## ✨ Key Features

- **Brain Powered by Random Forest**: Utilizes an ensemble of 100 decision trees to achieve ~81% accuracy on the UCI Student Performance Dataset.
- **Dynamic Certainty Protocol**: Unlike static predictors, GradeAI calculates a "Tree Consensus" score for every single prediction, showing you exactly how confident the AI is about that specific student.
- **Premium Glassmorphic UI**: A modern, responsive web interface featuring silk-smooth animations, interactive progress tracking, and localized grading (A-F).
- **Automated Data Pipeline**: Self-healing system that automatically fetches and preprocesses real-world classroom data if missing.
- **In-Depth EDA**: Generates correlation heatmaps and feature importance charts to reveal what truly drives academic success.

## 📊 Visual Insights

|           Correlation Heatmap           |              Feature Importance               |
| :-------------------------------------: | :-------------------------------------------: |
| ![Correlation](correlation_heatmap.png) | ![Feature Importance](feature_importance.png) |

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **Machine Learning**: Scikit-learn, Pandas, NumPy, Joblib
- **Frontend**: Glassmorphism CSS (Vanilla), Modern JavaScript (ES6+), HTML5
- **Data Source**: UCI Machine Learning Repository (Student Performance Dataset)

## 🚀 Getting Started

### 1. Prerequisite

Ensure you have Python 3.8+ installed.

### 2. Installation

Clone the repository and install the dependencies:

```bash
pip install -r requirements.txt
```

### 3. Initialize AI (Training)

Run the main pipeline to fetch data, perform analytics, and train the Random Forest brain:

```bash
python main.py
```

_This will generate your `model_artifacts/` and visualization charts._

### 4. Launch Predictor

Start the interactive web server:

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## 📁 Project Structure

```bash
├── app.py              # Flask Web Server & Inference Logic
├── main.py             # ML Training Pipeline & Data Management
├── utils.py            # Preprocessing & Plotting Utilities
├── model_artifacts/    # Trained Models & Scalers (Git ignored)
├── static/             # CSS (Aesthetics) & JS (Interactive Logic)
├── templates/          # HTML Structure
└── requirements.txt    # Project Dependencies
```

---

_Created for education and predictive analytics. Feel free to fork and enhance!_
