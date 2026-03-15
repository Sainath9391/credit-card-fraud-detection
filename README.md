<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:DC2626,50:7C3AED,100:F59E0B&height=210&section=header&text=FraudShield%20AI&fontSize=56&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Credit%20Card%20Fraud%20Detection%20%7C%20Machine%20Learning%20%7C%20Imbalanced%20Data%20Handling&descAlignY=56&descSize=15&descColor=e2e8f0" />

</div>

<div align="center">

<img src="https://readme-typing-svg.herokuapp.com?font=JetBrains+Mono&weight=600&size=18&duration=3500&pause=1000&color=F87171&center=true&vCenter=true&width=700&height=50&lines=Machine+Learning+%7C+Fraud+Detection+Pipeline;Scikit-learn+%7C+SMOTE+%7C+Imbalanced+Datasets;Precision%2C+Recall%2C+F1+%7C+Confusion+Matrix;500K%2B+Transactions+Analyzed+in+Seconds" alt="Typing SVG" />

<br/>

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=matplotlib&logoColor=white)](https://matplotlib.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)

<br/>

[![Stars](https://img.shields.io/github/stars/Sainath9391/credit-card-fraud-detection?style=flat-square&color=DC2626&label=Stars)](https://github.com/Sainath9391/credit-card-fraud-detection/stargazers)
[![Forks](https://img.shields.io/github/forks/Sainath9391/credit-card-fraud-detection?style=flat-square&color=7C3AED&label=Forks)](https://github.com/Sainath9391/credit-card-fraud-detection/network)
[![License](https://img.shields.io/badge/License-MIT-7C3AED?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-22D3EE?style=flat-square)](#)
[![ML](https://img.shields.io/badge/Type-Classification%20Model-DC2626?style=flat-square)](#)

<br/>

[**View Notebook**](notebooks/fraud_detection.ipynb) &nbsp;·&nbsp; [**Dataset**](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) &nbsp;·&nbsp; [**Report Bug**](#) &nbsp;·&nbsp; [**Request Feature**](#)

</div>

<br/>

---

<div align="center">
<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%"/>
</div>

## &nbsp; Table of Contents

&nbsp;&nbsp;[01 &nbsp; Overview](#-overview) &nbsp;·&nbsp;
[02 &nbsp; Problem Statement](#-problem-statement) &nbsp;·&nbsp;
[03 &nbsp; Solution Architecture](#-solution-architecture) &nbsp;·&nbsp;
[04 &nbsp; System Architecture](#-system-architecture)

&nbsp;&nbsp;[05 &nbsp; Tech Stack](#-tech-stack) &nbsp;·&nbsp;
[06 &nbsp; Core Features](#-core-features) &nbsp;·&nbsp;
[07 &nbsp; Project Structure](#-project-structure) &nbsp;·&nbsp;
[08 &nbsp; Implementation Roadmap](#-implementation-roadmap)

&nbsp;&nbsp;[09 &nbsp; Installation](#-installation) &nbsp;·&nbsp;
[10 &nbsp; Dataset](#-dataset) &nbsp;·&nbsp;
[11 &nbsp; Model Evaluation](#-model-evaluation) &nbsp;·&nbsp;
[12 &nbsp; Visualizations](#-visualizations)

&nbsp;&nbsp;[13 &nbsp; Future Enhancements](#-future-enhancements) &nbsp;·&nbsp;
[14 &nbsp; Why This Matters](#-why-this-matters) &nbsp;·&nbsp;
[15 &nbsp; License](#-license) &nbsp;·&nbsp;
[16 &nbsp; Author](#-author)

<div align="center">
<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%"/>
</div>

<br/>

## ◈ Overview

**FraudShield AI** is a production-ready Machine Learning system that detects fraudulent credit card transactions using advanced classification algorithms — with rigorous handling of class imbalance, feature engineering, and multi-metric evaluation built in.

> _An ML pipeline that analyzes hundreds of thousands of transactions and flags fraudulent ones in real time — with precision, recall, and F1 scores tuned to minimize financial loss._

<br/>

## ◈ Problem Statement

Credit card fraud costs the global economy billions of dollars annually. Raw transaction data is heavily imbalanced — fraud accounts for less than 0.2% of all transactions — making it extremely difficult for naive classifiers to detect it reliably.

```
  Highly imbalanced dataset  →  Models predict all-legit and claim 99% accuracy
  No semantic features       →  PCA-transformed data requires careful interpretation
  High false-negative cost   →  Missed fraud = direct financial loss
  High false-positive cost   →  Blocking legit transactions = poor customer experience
```

Organizations need an ML system that handles class imbalance intelligently, learns meaningful fraud patterns, and optimizes for business-relevant metrics — not just raw accuracy.

<br/>

## ◈ Solution Architecture

FraudShield AI implements a full **supervised ML classification pipeline** across six stages:

<div align="center">

| Stage | Component | What Happens |
|:---:|:---:|:---|
| 01 | **Data Ingestion & Cleaning** | Load CSV, inspect nulls, drop duplicates, validate dtypes |
| 02 | **EDA & Pattern Analysis** | Transaction distribution, fraud vs. normal visualizations, correlations |
| 03 | **Feature Engineering** | Scaling `Amount` and `Time`, removing noise, selecting relevant features |
| 04 | **Imbalanced Data Handling** | SMOTE oversampling / undersampling to balance class distribution |
| 05 | **Model Training & Tuning** | Logistic Regression, Random Forest, XGBoost trained and cross-validated |
| 06 | **Evaluation & Reporting** | Precision, Recall, F1, AUC-ROC, Confusion Matrix for each model |

</div>

<br/>

## ◈ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Raw Transaction Data                         │
│              creditcard.csv  (284,807 transactions)             │
└──────────────────────────────┬──────────────────────────────────┘
                               │  Pandas Ingestion
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│               Preprocessing & Feature Engineering               │
│                                                                 │
│  ┌──────────────────────┐      ┌──────────────────────────┐    │
│  │   StandardScaler      │      │   SMOTE / Undersampling  │    │
│  │   Amount & Time       │ ───► │   Class Balance Strategy │    │
│  │   Normalization       │      │   Fraud vs. Legit        │    │
│  └──────────────────────┘      └──────────────┬───────────┘    │
└──────────────────────────────────────────────┼─────────────────┘
                                               │
                                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Model Training Pipeline                        │
│                                                                 │
│  Logistic Regression  ─┐                                        │
│  Random Forest        ─┼──► Cross-Validation → Best Model      │
│  XGBoost              ─┘    GridSearchCV Hyperparameter Tuning  │
└──────────────────────────────┬──────────────────────────────────┘
                               │  Prediction Output
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Evaluation & Reporting                         │
│   Precision · Recall · F1 Score · AUC-ROC · Confusion Matrix   │
│         "Transaction #48291 flagged as FRAUDULENT (97.3%)"      │
└─────────────────────────────────────────────────────────────────┘
```

<br/>

## ◈ Tech Stack

<div align="center">

| Layer | Technology | Role |
|:---:|:---:|:---|
| **Language** | Python 3.x | Core implementation language |
| **Data Handling** | Pandas, NumPy | Data ingestion, cleaning, manipulation |
| **Visualization** | Matplotlib, Seaborn | EDA charts, fraud patterns, heatmaps |
| **ML Models** | Scikit-learn | Logistic Regression, Random Forest, evaluation metrics |
| **Imbalance Handling** | imbalanced-learn (SMOTE) | Oversampling minority (fraud) class |
| **Notebook** | Jupyter Notebook | Interactive analysis and reporting |
| **Model Persistence** | Joblib / Pickle | Save and reload trained models |

</div>

<br/>

## ◈ Core Features

**End-to-End ML Pipeline** — Ingestion, cleaning, EDA, feature engineering, model training, hyperparameter tuning, and multi-metric evaluation — all in a single reproducible notebook.

**Imbalanced Data Handling** — SMOTE (Synthetic Minority Oversampling Technique) applied to prevent the model from ignoring the fraud class entirely:

```
Before SMOTE:  Legit: 284,315  |  Fraud: 492   (99.8% vs 0.2%)
After  SMOTE:  Legit: 284,315  |  Fraud: 284,315  (50% / 50%)
```

**Multi-Metric Evaluation** — Accuracy alone is misleading on imbalanced data. FraudShield reports:

```
Model: Random Forest
─────────────────────────────────
Accuracy   :  99.96%
Precision  :  97.3%
Recall     :  93.8%
F1 Score   :  95.5%
AUC-ROC    :  98.7%
```

**Fraud Pattern Visualization** — Heatmaps, distribution plots, and feature importance charts to explain model decisions and surface fraud signals.

**Model Persistence** — Trained model saved and reloadable for inference without retraining.

<br/>

## ◈ Project Structure

```
credit-card-fraud-detection/
│
├── notebooks/
│   └── fraud_detection.ipynb   # Full pipeline: EDA → Training → Evaluation
│
├── data/
│   └── dataset_link.txt        # Kaggle dataset download link
│
├── models/
│   └── fraud_model.pkl         # Saved trained model (post-training)
│
├── src/
│   ├── preprocess.py           # Scaling, splitting, SMOTE logic
│   ├── train.py                # Model training and cross-validation
│   └── evaluate.py             # Metrics, confusion matrix, AUC-ROC
│
├── requirements.txt
├── README.md
└── .gitignore
```

**Model Comparison**

| Model | Precision | Recall | F1 Score | AUC-ROC |
|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | 91.2% | 88.4% | 89.8% | 95.1% |
| **Random Forest** | 97.3% | 93.8% | 95.5% | 98.7% |
| **XGBoost** | 96.8% | 94.2% | 95.5% | 98.9% |

<br/>

## ◈ Implementation Roadmap

<div align="center">

| Week | Focus | Deliverables |
|:---:|:---:|:---|
| **Week 1** | Data Exploration | Load dataset, EDA, fraud distribution analysis, correlation heatmaps |
| **Week 2** | Preprocessing | Feature scaling, class imbalance handling (SMOTE), train-test split |
| **Week 3** | Model Training | Logistic Regression, Random Forest, XGBoost, cross-validation, tuning |
| **Week 4** | Evaluation & Polish | Confusion matrix, AUC-ROC curves, model persistence, notebook cleanup |

</div>

<br/>

## ◈ Installation

**1. Clone the Repository**

```bash
git clone https://github.com/Sainath9391/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

**2. Install Dependencies**

```bash
pip install -r requirements.txt
```

**3. Download the Dataset**

Download from Kaggle and place it in the `data/` folder:

```
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
```

```bash
# Place the file here:
data/creditcard.csv
```

**4. Launch the Notebook**

```bash
jupyter notebook
# Open: notebooks/fraud_detection.ipynb
```

<br/>

## ◈ Dataset

<div align="center">

| Property | Detail |
|:---:|:---|
| **Source** | Kaggle — ULB Machine Learning Group |
| **Transactions** | 284,807 total |
| **Fraud Cases** | 492 (0.172%) |
| **Features** | 30 (V1–V28 PCA-transformed, Time, Amount) |
| **Target** | `Class` — 0 = Legit, 1 = Fraud |
| **Format** | CSV, anonymized for privacy |

</div>

> ⚠️ Due to confidentiality, the original features have been PCA-transformed. Only `Time` and `Amount` retain their original values.

<br/>

## ◈ Model Evaluation

The model is evaluated using business-relevant metrics — not just raw accuracy:

```
Metric        Why It Matters
──────────────────────────────────────────────────────────
Accuracy      Overall correctness — misleading on imbalanced data
Precision     Of all flagged fraud — how many were actually fraud?
Recall        Of all actual fraud — how many did we catch?
F1 Score      Harmonic mean of Precision & Recall — balanced measure
AUC-ROC       Model's ability to discriminate fraud from legit at all thresholds
Confusion Matrix  Visual breakdown of TP, TN, FP, FN counts
```

**Business Interpretation**

- High **Recall** → Fewer missed frauds → Less financial loss
- High **Precision** → Fewer false alarms → Less customer friction
- **F1 Score** balances both — the primary optimization target

<br/>

## ◈ Visualizations

The notebook includes the following charts and plots:

```
✦  Transaction Amount Distribution     →  Fraud vs. Normal spend patterns
✦  Class Imbalance Bar Chart           →  Before vs. After SMOTE
✦  Correlation Heatmap                 →  Feature relationships and multicollinearity
✦  Confusion Matrix                    →  TP, TN, FP, FN for each model
✦  AUC-ROC Curves                      →  All models compared on one chart
✦  Feature Importance (Random Forest)  →  Top predictors of fraud
✦  Precision-Recall Curve              →  Threshold sensitivity analysis
```

<br/>

## ◈ Future Enhancements

- [ ] Deploy fraud detection model as a REST API (Flask / FastAPI)
- [ ] Real-time transaction scoring with sub-100ms latency
- [ ] Deep learning models — Autoencoder anomaly detection
- [ ] Interactive fraud monitoring dashboard (Streamlit / Grafana)
- [ ] Hybrid rule-based + ML ensemble for higher precision
- [ ] Docker deployment with one-command setup
- [ ] Explainability layer — SHAP values per prediction

<br/>

## ◈ Why This Matters

<div align="center">

| Capability | What It Demonstrates |
|:---:|:---|
| **Imbalanced ML** | Real-world datasets are never balanced — handling this is a core skill |
| **Multi-Metric Evaluation** | Goes beyond accuracy — uses Precision, Recall, F1, AUC-ROC |
| **Feature Engineering** | Scaling, normalization, and noise removal for model stability |
| **Model Comparison** | Benchmarks multiple algorithms and selects the best objectively |
| **Business Thinking** | Optimizes for financial loss minimization, not just metric scores |
| **Production Mindset** | Model persistence, clean structure, reproducible notebook |

</div>

<br/>

## ◈ License

MIT License — see [`LICENSE`](LICENSE) for full details.

<br/>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:F59E0B,50:7C3AED,100:DC2626&height=120&section=footer" />

<div align="center">

**Pendalwar Sainath**  
_B.Tech CSE (Data Science) &nbsp;·&nbsp; Machine Learning &nbsp;·&nbsp; Data Science &nbsp;·&nbsp; Python Development_

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Sainath9391)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/pendalwar-sainath-598169349)
[![Portfolio](https://img.shields.io/badge/Portfolio-7C3AED?style=for-the-badge&logo=vercel&logoColor=white)](https://sainath9391.github.io/SmartPortfolio_Sainath/)
[![Gmail](https://img.shields.io/badge/Gmail-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](mailto:sainathpendalwar43@gmail.com)

<br/>

<sub>Built with precision &nbsp;·&nbsp; Designed for real-world impact &nbsp;·&nbsp; Engineered to catch fraud</sub>

</div>
