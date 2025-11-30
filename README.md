
# Customer Churn Prediction with Streamlit

This project builds a **Customer Churn Prediction** system using **Logistic Regression** and **Random Forest**, 
with **hyperparameter tuning**, and an interactive **Streamlit dashboard** for exploration and prediction.

## Features

- Train churn prediction models using Logistic Regression and Random Forest
- Hyperparameter tuning using `GridSearchCV`
- Model performance around **85% accuracy** (depends on dataset)
- Visualize key churn drivers using Seaborn and Matplotlib
- Interactive Streamlit app to explore data, view model performance, and predict churn

## Project Structure

```text
customer_churn_streamlit_project/
├── data/
│   └── churn_data.csv              # Add your churn dataset here (see format below)
├── models/
│   ├── best_model.joblib           # Best tuned model (generated)
│   └── metrics.json                # Test metrics saved after training (generated)
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_prep.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── utils.py
├── app.py                          # Streamlit app
├── requirements.txt
└── README.md
```

## Expected Data Format

Place a file `data/churn_data.csv` with at least these columns (example like Telco Churn):

- `customerID` (optional, will be dropped)
- `gender`
- `SeniorCitizen`
- `Partner`
- `Dependents`
- `tenure`
- `PhoneService`
- `MultipleLines`
- `InternetService`
- `OnlineSecurity`
- `OnlineBackup`
- `DeviceProtection`
- `TechSupport`
- `StreamingTV`
- `StreamingMovies`
- `Contract`
- `PaperlessBilling`
- `PaymentMethod`
- `MonthlyCharges`
- `TotalCharges`
- `Churn` (target: 0/1 or "Yes"/"No")

At minimum, you must have a `Churn` column as the target label and some feature columns.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Train Models (Logistic Regression & Random Forest)

```bash
python -m src.train_model
```

This will:
- Load `data/churn_data.csv`
- Encode categorical variables, scale numeric ones
- Split data into train/test
- Use **GridSearchCV** to tune Logistic Regression & Random Forest
- Select the best model by test accuracy
- Save:
  - `models/best_model.joblib`
  - `models/metrics.json` (accuracy, report, confusion matrix)

## 2. Optionally Evaluate from Script

```bash
python -m src.evaluate
```

## 3. Run the Streamlit App

```bash
streamlit run app.py
```

The app lets you:
- View data overview and churn distribution
- Visualize correlations and churn vs feature plots
- See confusion matrix and metrics
- Select a customer row and predict churn with probability
