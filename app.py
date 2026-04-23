
import streamlit as st
import pandas as pd
import numpy as np
import math
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import KNNImputer

warnings.filterwarnings("ignore")

#/to run: python -m streamlit run app.py
st.set_page_config(page_title="Financial Sector Model Dashboard", layout="wide")


def load_data(uploaded_file):
    df = pd.read_csv(uploaded_file)
    df.dropna(how="all", inplace=True)
    return df


def plot_class_distribution(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="Class", ax=ax)
    ax.set_title("Class Distribution")
    return fig


def plot_sector_distribution(df):
    order = df["Sector"].value_counts().index
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.countplot(data=df, y="Sector", order=order, ax=ax)
    ax.set_title("Sector Distribution")
    return fig


def plot_sector_price_variation(df):
    sectors = df["Sector"].dropna().unique()
    n_sectors = len(sectors)
    cols = 2
    rows = math.ceil(n_sectors / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
    axes = np.array(axes).flatten()

    for i, sector in enumerate(sectors):
        sector_df = df[df["Sector"] == sector]


        if "2019 PRICE VAR [%]" not in sector_df.columns:
            continue

        ninety_ninth = sector_df["2019 PRICE VAR [%]"].quantile(0.99)
        first = sector_df["2019 PRICE VAR [%]"].quantile(0.01)

        axes[i].plot(sector_df["2019 PRICE VAR [%]"].values)
        axes[i].axhline(y=ninety_ninth, color="r", linestyle="-")
        axes[i].axhline(y=first, color="r", linestyle="-")
        axes[i].set_title(sector.upper(), fontsize=12)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    return fig


def prepare_sector_data(df, target_sector):
    sector_df = df[df["Sector"] == target_sector].copy()

    before_count = len(sector_df)

    upper_limit = sector_df["2019 PRICE VAR [%]"].quantile(0.99)
    lower_limit = sector_df["2019 PRICE VAR [%]"].quantile(0.01)

    sector_df = sector_df[
        (sector_df["2019 PRICE VAR [%]"] <= upper_limit)
        & (sector_df["2019 PRICE VAR [%]"] >= lower_limit)
    ]

    after_count = len(sector_df)

    cols_to_remove = [
        "Sector",
        "operatingProfitMargin",
        "Class",
        "2019 PRICE VAR [%]",
        "Unnamed: 0",
    ]

    X_raw = sector_df.select_dtypes(include=[np.number])
    X_raw = X_raw.drop(
        columns=[c for c in cols_to_remove if c in X_raw.columns], errors="ignore"
    )

    imputer = KNNImputer(n_neighbors=5)
    X_sector = pd.DataFrame(
        imputer.fit_transform(X_raw), columns=X_raw.columns, index=X_raw.index
    )

    y_sector = sector_df["Class"].values

    return sector_df, X_sector, y_sector, before_count, after_count


def train_and_evaluate_models(X_sector, y_sector):
    if len(X_sector) < 50:
        return None

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_sector, y_sector, test_size=0.20, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
    }

    all_metrics = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        acc = accuracy_score(y_val, preds)
        prec = precision_score(y_val, preds, zero_division=0)
        rec = recall_score(y_val, preds, zero_division=0)

        all_metrics[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "Model": model,
        }

    best_model_name = max(all_metrics, key=lambda x: all_metrics[x]["Accuracy"])
    best_model = all_metrics[best_model_name]["Model"]

    final_preds = best_model.predict(X_test)

    final_results = {
        "Best Model": best_model_name,
        "Final Accuracy": accuracy_score(y_test, final_preds),
        "Final Precision": precision_score(y_test, final_preds, zero_division=0),
        "Final Recall": recall_score(y_test, final_preds, zero_division=0),
        "Confusion Matrix": confusion_matrix(y_test, final_preds),
    }

    metrics_df = pd.DataFrame(
        {
            model_name: {
                "Accuracy": values["Accuracy"],
                "Precision": values["Precision"],
                "Recall": values["Recall"],
            }
            for model_name, values in all_metrics.items()
        }
    ).T

    return metrics_df, final_results


def plot_model_comparison(metrics_df):
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics_df.plot(kind="bar", ax=ax, color=["#3498db", "#e74c3c", "#2ecc71"])
    ax.set_title("Comparison of Model Performance")
    ax.set_ylabel("Score")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right")

    for i in range(len(metrics_df)):
        for j, val in enumerate(metrics_df.iloc[i]):
            ax.text(i + (j - 1) * 0.2, val + 0.02, f"{val:.1%}", ha="center", fontsize=9)

    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig


st.title("Financial Sector Classification Dashboard")
st.write(
    "This application analyses financial data, filters by sector, "
    "compares machine learning models, and reports the best performer."
)

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = load_data(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Information")
    st.write(f"Rows: {df.shape[0]}")
    st.write(f"Columns: {df.shape[1]}")

    col1, col2 = st.columns(2)

    with col1:
        st.pyplot(plot_class_distribution(df))

    with col2:
        st.pyplot(plot_sector_distribution(df))

    st.subheader("Sector Price Variation Overview")
    st.pyplot(plot_sector_price_variation(df))

    sectors = sorted(df["Sector"].dropna().unique())
    target_sector = st.selectbox("Select a Sector", sectors)

    if st.button("Run Analysis"):
        sector_df, X_sector, y_sector, before_count, after_count = prepare_sector_data(
            df, target_sector
        )

        st.subheader(f"Selected Sector: {target_sector}")
        st.write(f"Records before outlier removal: {before_count}")
        st.write(f"Records after outlier removal: {after_count}")
        st.write(f"Final feature shape: {X_sector.shape}")

        results = train_and_evaluate_models(X_sector, y_sector)

        if results is None:
            st.warning("Not enough data in this sector to train a reliable model.")
        else:
            metrics_df, final_results = results

            st.subheader("Validation Metrics")
            st.dataframe(metrics_df.style.format("{:.2%}"))

            st.pyplot(plot_model_comparison(metrics_df))

            st.subheader("Best Model")
            st.success(final_results["Best Model"])

            st.subheader("Final Test Results")
            st.write(f"Accuracy: {final_results['Final Accuracy']:.2%}")
            st.write(f"Precision: {final_results['Final Precision']:.2%}")
            st.write(f"Recall: {final_results['Final Recall']:.2%}")

            st.pyplot(plot_confusion_matrix(final_results["Confusion Matrix"]))

            

