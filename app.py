
import json

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import DATA_PATH, BEST_MODEL_PATH, METRICS_PATH
from src.data_prep import load_data, get_feature_target


st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide",
)


@st.cache_data
def load_dataset():
    df = load_data(str(DATA_PATH))
    return df


@st.cache_resource
def load_model():
    if not BEST_MODEL_PATH.exists():
        return None
    return joblib.load(BEST_MODEL_PATH)


def load_metrics():
    if not METRICS_PATH.exists():
        return {}
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    st.title("📉 Customer Churn Prediction Dashboard")
    st.markdown(
        "A machine learning app using **Logistic Regression** and **Random Forest** "
        "with hyperparameter tuning to predict customer churn."
    )

    # Sidebar navigation
    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Explore Data", "Model Performance", "Predict Churn"],
    )

    # Try to load data
    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`. Please add `churn_data.csv` and restart.")
        return

    df = load_dataset()

    if page == "Overview":
        st.header("Overview")
        st.write(
            """
            This dashboard helps you analyze customer churn and interact with a trained machine learning model.

            **Pipeline Summary:**
            - Data preprocessing: handle numeric & categorical features
            - Models:
              - Logistic Regression
              - Random Forest (with hyperparameter tuning)
            - Model selection by best test accuracy
            - Metrics and confusion matrix stored for visualization
            """
        )
        st.subheader("Sample of the Dataset")
        st.dataframe(df.head())

        if "Churn" in df.columns:
            churn_counts = df["Churn"].value_counts()
            st.subheader("Churn Distribution")
            fig, ax = plt.subplots()
            if df["Churn"].dtype != "int64" and df["Churn"].dtype != "float64":
                churn_counts.plot(kind="bar", ax=ax)
            else:
                churn_counts.index = churn_counts.index.astype(str)
                churn_counts.plot(kind="bar", ax=ax)
            ax.set_xlabel("Churn")
            ax.set_ylabel("Count")
            st.pyplot(fig)

    elif page == "Explore Data":
        st.header("Explore Data")
        st.subheader("Dataset")
        st.dataframe(df.head(20))

        st.subheader("Basic Info")
        st.write(df.describe(include="all").T)

        # Numeric correlation heatmap
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            st.subheader("Correlation Heatmap (Numeric Features)")
            corr = numeric_df.corr()
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(corr, annot=False, cmap="coolwarm", ax=ax)
            st.pyplot(fig)

        # Churn vs a selected feature
        if "Churn" in df.columns:
            features = [col for col in df.columns if col != "Churn"]
            if features:
                st.subheader("Churn vs Feature")
                feat = st.selectbox("Select a feature", features)
                fig, ax = plt.subplots()
                if df[feat].dtype == "object":
                    sns.countplot(data=df, x=feat, hue="Churn", ax=ax)
                    plt.xticks(rotation=45)
                else:
                    sns.kdeplot(data=df, x=feat, hue="Churn", common_norm=False, ax=ax)
                st.pyplot(fig)

    elif page == "Model Performance":
        st.header("Model Performance")
        metrics = load_metrics()
        model = load_model()

        if not metrics or model is None:
            st.warning(
                "No trained model or metrics found. Please run `python -m src.train_model` "
                "in your terminal to train and save a model first."
            )
            return

        st.subheader("Best Model")
        st.write(f"**Selected Model:** {metrics.get('best_model', 'N/A')}")
        st.write(f"**Accuracy (Test Set):** {metrics.get('accuracy', 0):.4f}")

        # Classification report
        st.subheader("Classification Report")
        report = metrics.get("classification_report", {})
        if report:
            rep_df = pd.DataFrame(report).T
            st.dataframe(rep_df, use_container_width=True)
        else:
            st.write("No report available.")

        # Confusion matrix
        st.subheader("Confusion Matrix")
        cm = metrics.get("confusion_matrix")
        if cm is not None:
            cm = np.array(cm)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)
        else:
            st.write("No confusion matrix available.")

    elif page == "Predict Churn":
        st.header("Predict Churn")
        model = load_model()
        if model is None:
            st.warning(
                "No trained model found. Please run `python -m src.train_model` first."
            )
            return

        if "Churn" not in df.columns:
            st.error("Dataset must contain 'Churn' column.")
            return

        X, y = get_feature_target(df)

        st.write(
            """
            Use the controls below to select a customer from the dataset. 
            The model will predict whether the customer is likely to churn.
            """
        )

        idx = st.number_input(
            "Select row index", min_value=0, max_value=len(X) - 1, value=0, step=1
        )

        row = X.iloc[[idx]]
        st.subheader("Selected Customer Features")
        st.write(row)

        if st.button("Predict Churn"):
            pred = model.predict(row)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(row)[0]

            label = "Churn" if int(pred) == 1 else "Not Churn"
            st.markdown(f"### Prediction: **{label}**")

            if proba is not None and len(proba) == 2:
                st.write(
                    f"Probability of churn: **{proba[1]:.2%}**, "
                    f"Probability of not churn: **{proba[0]:.2%}**"
                )


if __name__ == "__main__":
    main()
