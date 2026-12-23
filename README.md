# 🧠 Deep Learning Projects

Practical **Deep Learning** implementations covering **ANN**, **CNN**, **RNN/LSTM**, and **Transfer Learning** using **Python, TensorFlow, and Keras**.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-7C3AED?style=for-the-badge)

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Learning Objectives](#-learning-objectives)
- [Technologies Used](#-technologies-used)
- [Folder Structure](#-folder-structure)
- [Installation & Setup](#-installation--setup)
- [Usage Instructions](#-usage-instructions)
- [Notes on Adapted Coursework](#-notes-on-adapted-coursework)
- [Future Improvements](#-future-improvements)
- [License](#-license)
- [Author](#-author)

---

## 📌 Overview

This repository organizes foundational neural network architectures progressively—from dense **Artificial Neural Networks (ANN)** on tabular data to **Convolutional Neural Networks (CNN)** for images, **Bidirectional LSTM** for text sequences, and a **MobileNetV2 Transfer Learning** starter template.

---

## 🎯 Learning Objectives

- Build, compile, train, and evaluate **ANN** models for binary and multiclass classification.
- Design **CNN** image classifiers with `Conv2D`, `MaxPooling2D`, `Dropout`, and normalization.
- Handle sequence/NLP data using `Embedding` and `LSTM` / `Bidirectional` layers.
- Apply **Transfer Learning** using pretrained ImageNet backbones (`MobileNetV2`).
- Use training best practices: `EarlyStopping`, `ReduceLROnPlateau`, and leak-free feature scaling.

---

## 🛠️ Technologies Used

- **Language:** Python 3.10+
- **Deep Learning:** TensorFlow / Keras
- **Data & Metrics:** NumPy, Pandas, Scikit-learn, Matplotlib

---

## 📂 Folder Structure

```text
Deep-Learning-Projects/
├── 01_ANN/
│   ├── ann_binary_classification.py   # Breast Cancer ANN (runs out of the box)
│   └── placement_ann.py               # Adapted placement prediction ANN
├── 02_CNN/
│   └── fashion_mnist_cnn.py           # Fashion-MNIST CNN image classifier
├── 03_RNN_LSTM/
│   └── imdb_sentiment_lstm.py         # Bidirectional LSTM sentiment analysis
├── 04_Transfer_Learning/
│   └── mobilenetv2_template.py        # MobileNetV2 fine-tuning starter template
├── utils/
│   └── training_helpers.py            # Shared callbacks & history plot helper
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Installation & Setup

```bash
git clone https://github.com/ayushiahire139-sudo/Deep-Learning-Projects.git
cd Deep-Learning-Projects

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## ▶️ Usage Instructions

```bash
python 01_ANN/ann_binary_classification.py
python 02_CNN/fashion_mnist_cnn.py
python 03_RNN_LSTM/imdb_sentiment_lstm.py
```

*(Note: `01_ANN/placement_ann.py` expects a local `placement.csv` with `cgpa`, `resume_score`, and `placed` columns, or can be adapted to any tabular CSV dataset.)*

---

## 📝 Notes on Adapted Coursework

- `02_CNN/fashion_mnist_cnn.py` and `01_ANN/placement_ann.py` were adapted from my local Deep Learning practical scripts (personal identifiers and Colab links removed for public-repo hygiene, and the missing `Sequential` model definition was fixed in `placement_ann.py`).

---

## 🚀 Future Improvements

- Add TensorBoard logging examples and confusion-matrix visual reports.
- Add Grad-CAM visualization for CNN predictions.
- Add PyTorch equivalents alongside Keras implementations.
- Save sample training curves in `screenshots/`.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👩‍💻 Author

**Ayushi Ahire**  
Third-Year Artificial Intelligence & Data Science Student  
Sanjivani University, College of Engineering & Technology  
[GitHub](https://github.com/ayushiahire139-sudo) • [LinkedIn](https://www.linkedin.com/in/ayushi-ahire-462686319/)
