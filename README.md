# 🚨 Cyberbullying Detection from YouTube Comments

An end-to-end Machine Learning system that detects cyberbullying comments from YouTube videos using multiple classification models and deploys the best-performing model (XGBoost) via a Streamlit web application.

---

## 📌 Project Overview

Cyberbullying is a growing concern across social media platforms. Manual moderation of thousands of comments is inefficient and inconsistent.

This project builds an automated cyberbullying detection system that:

* Fetches real-time comments from a YouTube video
* Preprocesses and transforms text data
* Compares multiple ML models
* Selects the best-performing model based on minority-class F1-score
* Displays predictions with confidence scores
* Analyzes up to **500 comments per video**

---

## 📸 Screenshots

### Home Page
![Home Page](assets/screenshots/home.png)

### Result Output
![Result](assets/screenshots/result.png)


## 🏗 System Architecture

```
User Input (YouTube Link)
        ↓
YouTube Data API (Comment Fetching)
        ↓
Text Preprocessing
        ↓
TF-IDF Feature Extraction
        ↓
Model Inference (XGBoost)
        ↓
Prediction + Confidence Score
        ↓
Streamlit Web Interface
```

---

## 🧠 Machine Learning Approach

### Dataset

* Toxic Comment Classification dataset
  - [https://www.kaggle.com/datasets/santhoshdayakar/toxic-comment-classification-dataset](https://www.kaggle.com/datasets/santhoshdayakar/toxic-comment-classification-dataset)

* Multi-label data converted to binary classification

  * 0 → Normal
  * 1 → Cyberbullying

### Text Preprocessing

* Lowercasing
* URL removal
* Stopword removal
* Lemmatization

### Feature Extraction

* TF-IDF Vectorization
* Unigrams + Bigrams
* High-dimensional sparse representation

---

## 🔬 Model Comparison

The following models were evaluated:

* Logistic Regression
* Naive Bayes
* Support Vector Machine (SVM)
* XGBoost

### Performance on Cyberbullying Class

| Model                  | Precision | Recall   | F1-score |
| ---------------------- | --------- | -------- | -------- |
| Logistic Regression    | 0.58      | **0.86** | 0.69     |
| Naive Bayes            | **0.93**  | 0.54     | 0.68     |
| SVM                    | 0.57      | 0.85     | 0.68     |
| **XGBoost (Selected)** | 0.68      | 0.78     | **0.72** |

### Model Selection Justification

XGBoost was selected because it provided the **highest F1-score for the minority (cyberbullying) class**, offering a better balance between precision and recall compared to other models.

---

## 🚀 Features

* Real-time YouTube comment analysis
* Pagination support (up to 500 comments)
* Confidence score for each prediction
* Streamlit-based interactive UI
* Secure API key handling using environment variables
* Modular ML pipeline (train + inference separation)

---

## ⚙️ Tech Stack

* Python
* Streamlit
* Scikit-learn
* XGBoost
* Pandas
* NumPy
* NLTK
* Matplotlib & Seaborn
* Joblib
* YouTube Data API v3

---

## 🔐 API Key Setup

1. Create a Google Cloud Project
2. Enable **YouTube Data API v3**
3. Generate an API Key

Create a `.env` file in the root directory:

```
YOUTUBE_API_KEY=your_api_key_here
```

---

## 🛠 Installation

Clone the repository:

```bash
git clone https://github.com/parthipkrishna1/YTCyberbullyingDetection.git
cd YTCyberbullyingDetection
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

---

## 📂 Project Structure

```
YTCYBERBULLYINGDETECTION/
├── .venv/
│
├── assets/
│   └── screenshots/
│       ├── home.png
│       └── result.png
│
├── data/
│   ├── sample_submission.csv
│   ├── test.csv
│   ├── test_labels.csv
│   └── train.csv
│
├── models/
│   ├── cyberbullying_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── notebooks/
│   └── CyberBullying.ipynb
│
├── .env
├── .gitignore
├── app.py
└── requirements.txt

```

---

## 📊 Example Output

* 🔴 Cyberbullying (0.87 confidence)
* 🟢 Normal (0.14 confidence)

---

## ⚠️ Limitations

* English language only
* Limited understanding of sarcasm/context
* Text-based detection only
* Dependent on API quota
* Performance influenced by dataset bias

---

## 🔮 Future Improvements

* BERT-based deep learning model
* Multi-language support
* Threshold tuning for customizable moderation levels
* Deployment on Streamlit Cloud
* Automated retraining pipeline

---

## 👨‍💻 Author

Developed by **PARTHIP KRISHNA**

GitHub: [https://github.com/parthipkrishna1](https://github.com/parthipkrishna1)

---

## ⭐ If You Found This Useful

Consider giving the repository a star.

---
