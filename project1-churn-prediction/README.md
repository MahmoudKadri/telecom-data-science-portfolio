# 📡 Telecom Customer Churn Prediction
> **End-to-end ML project** — From raw data to a production-ready churn detection model

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 Business Problem

Churn costs telecom operators millions every year. Acquiring a new customer costs **5–7x more** than retaining an existing one. This project builds a model that identifies at-risk customers **before** they leave — enabling targeted, cost-efficient retention campaigns.

**Real-world context:** This approach mirrors models I've deployed in production at Tunisie Telecom (7M+ subscribers), integrated directly into CVM and Marketing campaigns.

---

## 🏆 Results

| Model | F1-Score (Churn) | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.61 | 0.84 |
| Random Forest | 0.79 | 0.83 |
| **Gradient Boosting** | **0.81** | **0.86** |

---

## 📂 Project Structure

```
project1-churn-prediction/
│
├── churn_prediction_telecom.ipynb   # Main notebook (full pipeline)
├── requirements.txt                 # Dependencies
├── README.md                        # This file
│
├── outputs/
│   ├── eda_churn_analysis.png       # EDA visualizations
│   ├── model_evaluation.png         # ROC curves + confusion matrix
│   ├── shap_importance.png          # SHAP feature importance
│   └── churn_model.pkl              # Saved model (generated on run)
```

---

## 🔬 What's Inside the Notebook

1. **EDA** — Business-driven analysis: contract type, tenure, charges, payment method
2. **Feature Engineering** — `IsNewCustomer`, `ChargesPerMonth`, `HasMultipleServices`
3. **Model Comparison** — Logistic Regression vs Random Forest vs Gradient Boosting
4. **Evaluation** — Confusion matrix, ROC curve, classification report
5. **SHAP Explainability** — Why each customer was flagged (actionable for marketing)
6. **Risk Segmentation** — High / Medium / Low risk with recommended retention actions
7. **Deployment Function** — `predict_churn()` ready for CRM / API integration

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/telecom-churn-prediction
cd project1-churn-prediction

# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Place WA_Fn-UseC_-Telco-Customer-Churn.csv in this folder

# Launch notebook
jupyter notebook churn_prediction_telecom.ipynb
```

---

## 💼 Business Output

The model segments customers into 3 risk levels with specific retention actions:

| Segment | Churn Probability | Recommended Action |
|---|---|---|
| 🔴 High Risk | > 60% | Priority retention call + discount |
| 🟡 Medium Risk | 30–60% | Targeted campaign + proactive support |
| 🟢 Low Risk | < 30% | Standard engagement |

---

## 👤 Author

**Mahmoud Kadri** — Data Scientist & AI Consultant  
14+ years in telecom data science (Tunisie Telecom · IPSOS MENA)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/mahmoud-kadri-45602547)

*Available for freelance ML and AI consulting projects.*
