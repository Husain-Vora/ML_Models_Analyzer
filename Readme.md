#  Teen Phone Addiction: A Comparative ML Model Analyzer

A comprehensive analysis and interactive web application for comparing the performance of various machine learning models in predicting teen phone addiction levels based on a real-world dataset.

---

## 🚀 Live Application

The best way to experience this project is through the live, interactive web application deployed on Streamlit Community Cloud.

**➡️ [Access the Live Streamlit App](https://mlmodelanalyzer.streamlit.app)**

---

## 📋 Project Features

This project provides a complete end-to-end workflow for a data science classification problem:

* **Data Preprocessing:** Cleans and prepares the raw dataset. It intelligently bins a continuous target variable (`Addiction_Level` on a 1-10 scale) into five distinct, interpretable categories (Very Low, Low, Medium, High, Very High).
* **Multi-Model Implementation:** Implements and compares seven different machine learning algorithms:
    * **Supervised:** Logistic Regression, Decision Tree, k-Nearest Neighbors (kNN), Support Vector Machine (SVM), Random Forest, and a Neural Network (MLP).
    * **Unsupervised:** K-means clustering.
* **In-Depth Evaluation:** Measures each model against a comprehensive set of quantitative metrics (Training Time, Prediction Speed, Memory Usage, Precision, Recall, F1-Score, AUC-ROC) and qualitative characteristics.
* **Interactive Web App:** Packages the entire analysis into a user-friendly Streamlit application that allows for dynamic model selection and visualization of results.

---

## 🛠️ Tech Stack

* **Language:** `Python`
* **Core Libraries:** `Pandas`, `Scikit-learn`
* **Web Framework:** `Streamlit`
* **Data Visualization:** `Matplotlib`, `Seaborn`
* **Deployment:** `Streamlit Community Cloud`, `GitHub`

---

## 📂 Project Structure

The project repository is organized as follows:
```bash
.
├── 📄 app.py  # The main Python script that runs the Streamlit application.
├── 📄 requirements.txt  # A list of all necessary Python libraries for deployment.
└── 📄 teen_addiction_data.csv   # The cleaned dataset used for training and analysis.
```
---

## ⚙️ How to Run Locally

To run this application on your own machine, please follow these steps:

**1. Clone the Repository:**
   Open your terminal and clone the GitHub repository to your local machine.
```bash
   git clone https://github.com/Husain-Vora/ML_Models_Analyzer.git
