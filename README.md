# Credit Risk Assessment Using XGBoost & SHAP

An end-to-end Machine Learning project that predicts loan default risk using XGBoost, explains model behavior using SHAP, and serves predictions through a FastAPI web application.

<p align="center">
  <b>Machine Learning | Explainable AI | FastAPI | Credit Risk</b>
</p>

## Overview

Credit risk assessment is an important process in financial institutions for estimating the likelihood of a borrower defaulting on a loan.

This project develops a machine learning-based credit risk assessment system that predicts the probability of loan default using borrower information, employment details, loan characteristics, and credit history.

The trained XGBoost model generates a default probability and classifies loan applications into:

- **High Risk:** Predicted default probability is greater than or equal to the selected decision threshold.
- **Low Risk:** Predicted default probability is below the selected decision threshold.

SHAP is used in the model analysis workflow to understand feature contributions and improve model interpretability.

## Key Features

- Credit risk prediction using XGBoost.
- Data preprocessing and exploratory data analysis.
- Classification model evaluation.
- Probability-based risk classification.
- Decision threshold optimization using out-of-fold predictions.
- SHAP-based model explainability.
- FastAPI REST API integration.
- Interactive web interface for loan risk assessment.
- Saved model and threshold using Joblib.

## Model Performance

The final XGBoost model was evaluated on a held-out test dataset containing **6,305 observations**.

### Classification Metrics

| Metric | Score |
|---|---:|
| Accuracy | 94% |
| Precision (Class 1) | 96% |
| Recall (Class 1) | 73% |
| F1-score (Class 1) | 83% |
| Decision Threshold | 0.7055 |

### Class-wise Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0 – Non-default | 0.93 | 0.99 | 0.96 | 4,943 |
| 1 – Default | 0.96 | 0.73 | 0.83 | 1,362 |

### Confusion Matrix

| | Predicted Non-default | Predicted Default |
|---|---:|---:|
| Actual Non-default | 4,901 | 42 |
| Actual Default | 368 | 994 |

**Interpretation:**
- The model correctly identified 994 actual defaulters.
- It missed 368 actual defaulters.
- It incorrectly classified 42 non-defaulters as defaulters.

The decision threshold was selected using out-of-fold training predictions, keeping the held-out test set for final evaluation.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Model Persistence | Joblib |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Project Workflow

1. **Data Understanding:** Load the credit risk dataset and examine its structure.
2. **Data Preprocessing:** Handle data quality issues and prepare features for model training.
3. **Exploratory Data Analysis:** Analyze borrower characteristics and loan-related patterns.
4. **Model Development:** Train and evaluate classification models.
5. **Threshold Optimization:** Select a decision threshold using out-of-fold training probabilities.
6. **Model Explainability:** Use SHAP to investigate feature contributions.
7. **Model Saving:** Save the trained model and selected threshold using Joblib.
8. **API Development:** Integrate the model with FastAPI.
9. **Frontend Integration:** Build an interactive interface for submitting loan information and displaying predictions.

## SHAP Explainability

SHAP (SHapley Additive exPlanations) is used to interpret machine learning predictions.

It helps investigate:

- Overall feature importance.
- Positive and negative feature contributions.
- The contribution of individual features to a prediction.
- How borrower and loan characteristics influence model output.

SHAP analysis is performed in the model development notebook. The current prediction API returns risk probability and classification, not individual SHAP explanations.

## Application

The web application allows users to enter borrower and loan information, including:

- Age and annual income.
- Home ownership.
- Employment length.
- Loan purpose and grade.
- Loan amount and interest rate.
- Loan-to-income ratio.
- Previous default history.
- Credit history length.

The application displays the predicted default probability, selected decision threshold, and final risk classification.

## API Details

**Endpoint:** `POST /predict`

Example request:

```json
{
  "person_age": 25,
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5.0,
  "loan_intent": "PERSONAL",
  "loan_grade": "A",
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.1667,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}
```

Example response structure:

```json
{
  "default_probability": 0.021,
  "default_prediction": 0,
  "threshold": 0.7055,
  "Result": "Low Risk"
}
```

The response values above illustrate the API structure; they are not a guaranteed output for the example request.

## Project Structure

```text
Credit_Risk-Assesment-Using-SHAP/
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── Credit_Risk.ipynb
├── credit_risk_dataset.csv
├── credit_risk_model.pkl
├── best_threshold.pkl
├── main.py
├── requirements.txt
├── render.yaml
├── runtime.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/DIPAK1718/Credit_Risk-Assesment-Using-SHAP.git
```

### 2. Navigate to the project directory

```bash
cd Credit_Risk-Assesment-Using-SHAP
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run the application

```bash
python main.py
```

### 6. Open the application

Web application:

```text
http://127.0.0.1:8000
```

FastAPI interactive documentation:

```text
http://127.0.0.1:8000/docs
```

## Limitations and Future Improvements

- Improve recall for the default class while controlling false positives.
- Evaluate probability calibration.
- Add individual SHAP explanations to the prediction API.
- Implement stricter input validation.
- Add automated API and model tests.
- Perform fairness and model drift analysis.
- Improve deployment monitoring and reliability.

## Author

**Dipak Chaudhari**

B.Tech – Computer Science and Engineering (Data Science)  
AI/ML Engineer Aspirant

- GitHub: https://github.com/DIPAK1718
- Project Repository: https://github.com/DIPAK1718/Credit_Risk-Assesment-Using-SHAP

---

*This project is an educational machine learning prototype. Its predictions are not financial decisions or guarantees of borrower behavior.*