# 🧠 Image Classification Dashboard (Deep Learning Project)

## 🚀 Overview

This project is a **Kaggle-level Deep Learning pipeline** for image classification combined with an interactive web dashboard built using Streamlit.

It allows users to upload images and get real-time predictions powered by a trained CNN model.

---

## 🎯 Features

* 🔥 Transfer Learning using EfficientNet
* 📊 Advanced Data Augmentation
* 🧠 Fine-Tuning for high accuracy
* ⚖️ Class imbalance handling
* 📈 Evaluation metrics (Accuracy, Precision, Recall)
* 🌐 Interactive Streamlit Dashboard
* 📊 Top-3 Predictions Visualization

---

## 🗂️ Project Structure

```
Image-Classification-Dashboard/
│
├── data/
├── models/
│   └── best_model.h5
├── app.py
├── notebook.ipynb
├── requirements.txt
└── README.md
```

---

## 🧪 Model Details

* Model: EfficientNetB0
* Input Size: 224x224
* Optimizer: Adam
* Fine-Tuning: Last 80 layers unfrozen
* Loss: Categorical Crossentropy

---

## 📊 Results

* ✅ Accuracy: ~90%+
* 📉 Reduced Overfitting
* 🔥 Strong Generalization

---

## 🌐 Demo (Streamlit App)

Upload an image and the model will:

* Predict the class
* Show confidence score
* Display top-3 predictions

---

## ▶️ How to Run

### 1. Clone the repo

```bash
git clone https://github.com/yourusername/image-classification-dashboard.git
cd image-classification-dashboard
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

---

## 📦 Requirements

* Python 3.8+
* TensorFlow
* Streamlit
* NumPy
* Pillow

---

## 🔥 Future Improvements

* Grad-CAM Visualization
* Ensemble Models
* Deploy on cloud (Streamlit Cloud / HuggingFace Spaces)

---

## 🧑‍💻 Author

**Heema** 🚀
Aspiring AI Engineer | Deep Learning Enthusiast
