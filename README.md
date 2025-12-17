# 🛡️ Online Payment Fraud Detection System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Component-blueviolet?style=for-the-badge)

A robust, real-time machine learning application designed to detect fraudulent online payment transactions with high precision. Built with **Streamlit** for the frontend and powered by advanced ensemble models like **LightGBM** and **XGBoost**.

<p align="center">
  <a href="https://transaction-fraud-predictor.streamlit.app/">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit" />
  </a>
</p>

## 🔗 Live Preview

> **🌐 [Click here to view the Live Demo](https://transaction-fraud-predictor.streamlit.app/)**

---

## 🚀 Project Overview

Online payment fraud is a multi-billion dollar issue. This project implements a comprehensive machine learning pipeline to identify suspicious transactions in real-time. By analyzing patterns in transaction amounts, account balances, and transfer types, the system evaluates the risk level of every transaction.

### 🌟 Key Features

- **Real-time Fraud Prediction**: Instant analysis of transaction details.
- **Risk Factor Analysis**: detailed breakdown of *why* a transaction is flagged (e.g., "Sender account drained", "Balance mismatch").
- **Interactive Dashboard**: User-friendly interface built with Streamlit.
- **Confidence Scoring**: Visual probability meter showing the model's confidence.
- **High-Performance Model**: Optimized for high recall to ensure fraudulent transactions aren't missed.

---

## 📊 Model Performance

After training and comparing multiple algorithms (Logistic Regression, Decision Tree, Random Forest, XGBoost, and LightGBM), **LightGBM** was selected as the champion model for its superior performance in detecting fraud cases.

| Metric | Score | Description |
| :--- | :--- | :--- |
| **Recall (Fraud)** | **99.76%** | The model detects 99.76% of all actual fraud cases. |
| **ROC-AUC** | **0.9993** | Excellent discrimination between fraud and legitimate transactions. |
| **Accuracy** | **99.98%** | Extremely high overall correctness. |
| **Precision** | **88.54%** | High reliability when alerting fraud. |
| **F1-Score** | **0.9381** | Strong balance between precision and recall. |

> **Note**: The model uses `Stratified Sampling` technique during training to handle the extreme class imbalance typical in fraud datasets.

---

## 🛠️ Tech Stack

- **Language**: Python 3.x
- **Frontend**: Streamlit
- **Machine Learning**: Scikit-Learn, LightGBM, XGBoost
- **Data Processing**: Pandas, NumPy
- **Persistence**: Pickle (Model serialization)

---

## 📂 Project Structure

```bash
Fraud-Predictor/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore file
├── src/
│   ├── model.py           # ML pipeline (Training, Evaluation, Selection)
│   └── utils.py           # Feature engineering & helper functions
└── model/
    ├── best_model.pkl     # Serialized trained model
    └── model_info.json    # Metadata and performance metrics
```

---

## ⚡ Getting Started

### Prerequisites

- Python 3.8 or higher installed.

### Installation

1. **Clone the repository** (if applicable) or download the source code.

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Model** (Optional):
   The repository comes with a pre-trained model. If you want to retrain it:
   ```bash
   cd src
   python model.py
   ```
   *This will train multiple models, select the best one, and save it to the `model/` directory.*

4. **Run the Application**:
   Navigate back to the root directory and run:
   ```bash
   streamlit run app.py
   ```

---

## 🧠 Approach & Methodology

1. **Data Preprocessing**: Handling banking data, managing class imbalance, and cleaning inconsistencies.
2. **Feature Engineering**: Creating 14+ powerful features including:
   - `balance_diff_orig/dest`: Tracking unexpected balance changes.
   - `amount_to_balance_ratio`: Detecting unusual depletion of funds.
   - `is_high_risk_type`: Flagging transaction types (transfer, cash_out) where fraud is prevalent.
3. **Model Selection**: Rigorous comparison of 5 classifiers using a stratified test set.
4. **Evaluation**: optimizing for **Recall** to minimize false negatives (missed fraud), which is the most critical metric in fraud detection.

---

## 🔮 Future Improvements

- [ ] Integration with a real-time transaction database.
- [ ] API endpoint deployment (FastAPI/Flask) for third-party integration.
- [ ] Automated model retraining pipeline (CI/CD for ML).
- [ ] Deep Learning implementation (LSTM) for sequence pattern matching.

---

Made with ❤️ by [JAMIEL J]
