# Credit Risk Assessment Using Calibrated XGBoost & SHAP

An end-to-end Machine Learning project that predicts loan default risk using a calibrated XGBoost model, explains model behavior using SHAP, and serves predictions through a FastAPI web application.

\<p align="center">   \<b>Machine Learning | Explainable AI | FastAPI | Credit Risk\</b> \</p>

## Overview

Credit risk assessment is an important process in financial institutions for estimating the likelihood of a borrower defaulting on a loan.

This project develops a machine learning-based credit risk assessment system that predicts the probability of loan default using borrower information, employment details, loan characteristics, and credit history.

The calibrated XGBoost model generates a default probability and classifies loan applications into:

- **High Risk:** Predicted default probability is greater than or equal to the selected decision threshold.
- **Low Risk:** Predicted default probability is below the selected decision threshold.

SHAP is used in the model analysis workflow to understand feature contributions and improve model interpretability.

## Key Features

- Credit risk prediction using calibrated XGBoost.
- Data preprocessing and exploratory data analysis.
- Classification model evaluation.
- Probability-based risk classification.
- Decision threshold optimization using out-of-fold predictions.
- SHAP-based model explainability.
- FastAPI REST API integration.
- Interactive web interface for loan risk assessment.
- Saved model and decision threshold using Joblib.

## Model Performance

The final calibrated XGBoost model was evaluated on a held-out test dataset containing **6,305 observations**.

### Classification Metrics

| Metric                        |  Score |
| ----------------------------- | -----: |
| Accuracy                      | 93.88% |
| Precision (Class 1 – Default) | 97.20% |
| Recall (Class 1 – Default)    | 73.79% |
| F1-score (Class 1 – Default)  | 83.89% |
| ROC-AUC                       | 0.9532 |
| Decision Threshold            | 0.7055 |

### Class-wise Performance

| Class           | Precision | Recall | F1-score | Support |
| --------------- | --------: | -----: | -------: | ------: |
| 0 – Non-default |      0.93 |   0.99 |     0.96 |   4,943 |
| 1 – Default     |      0.97 |   0.74 |     0.84 |   1,362 |

### Confusion Matrix

|                    | Predicted Non-default | Predicted Default |
| ------------------ | --------------------: | ----------------: |
| Actual Non-default |                 4,914 |                29 |
| Actual Default     |                   357 |             1,005 |

**Interpretation:**

- The model correctly identified 4,914 non-default cases.
- It incorrectly classified 29 non-default cases as defaults.
- The model correctly identified 1,005 actual defaulters.
- It missed 357 actual defaulters.

The decision threshold was selected using out-of-fold training predictions, keeping the held-out test set for final evaluation.

The selected threshold of **0.7055** prioritizes precision over recall, resulting in fewer false-positive predictions while missing some actual defaults.

## Technology Stack

| Category             | Technologies              |
| -------------------- | ------------------------- |
| Programming Language | Python                    |
| Data Processing      | Pandas, NumPy             |
| Data Visualization   | Matplotlib, Seaborn       |
| Machine Learning     | Scikit-learn, XGBoost     |
| Model Explainability | SHAP                      |
| Model Persistence    | Joblib                    |
| Backend              | FastAPI                   |
| Frontend             | HTML, CSS, JavaScript     |
| Development          | Jupyter Notebook, VS Code |
| Version Control      | Git, GitHub               |

## Project Workflow

1. **Data Understanding:** Load the credit risk dataset and examine its structure.
2. **Data Preprocessing:** Handle data quality issues and prepare features for model training.
3. **Exploratory Data Analysis:** Analyze borrower characteristics and loan-related patterns.
4. **Model Development:** Train and evaluate classification models.
5. **Probability Calibration:** Calibrate model probabilities to improve their reliability.
6. **Threshold Optimization:** Select a decision threshold using out-of-fold training probabilities.
7. **Model Explainability:** Use SHAP to investigate feature contributions.
8. **Model Saving:** Save the calibrated model and selected threshold using Joblib.
9. **API Development:** Integrate the model with FastAPI.
10. **Frontend Integration:** Build an interactive interface for submitting loan information and displaying predictions.

## SHAP Explainability

SHAP (SHapley Additive exPlanations) is used to interpret machine learning predictions.

It helps investigate:

- Overall feature importance.
- Positive and negative feature contributions.
- The contribution of individual features to a prediction.
- How borrower and loan characteristics influence model output.

### SHAP Summary Plot

The following SHAP summary plot highlights the most influential features
used by the calibrated XGBoost model for credit risk prediction.

<p align="center">
  <img src="shap.png" width="850" alt="SHAP Summary Plot">
</p>

The SHAP summary plot provides a global view of feature importance and the direction of feature contributions across observations.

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

The application displays:

- Predicted default probability.
- Selected decision threshold.
- Final risk classification (High Risk or Low Risk).

## API Details

**Endpoint:** `POST /predict`

### Example Request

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

### Example Response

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
├── shap.png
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
- Further evaluate probability calibration.
- Add individual SHAP explanations to the prediction API.
- Implement stricter input validation.
- Add automated API and model tests.
- Perform fairness and model drift analysis.
- Improve deployment monitoring and reliability.

## Author

**Dipak Chaudhari**

B.Tech – Computer Science and Engineering (Data Science)
AI/ML Engineer Aspirant

- GitHub: [https://github.com/DIPAK1718](https://github.com/DIPAK1718)
- Project Repository: [https://github.com/DIPAK1718/Credit_Risk-Assesment-Using-SHAP](https://github.com/DIPAK1718/Credit_Risk-Assesment-Using-SHAP)

---

*This project is an educational machine learning prototype. Its predictions are not financial decisions or guarantees of borrower behavior.*
