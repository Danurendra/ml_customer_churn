import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.churn_preprocessing import ColumnDropper, DateFeatureExtractor, IQRClipper

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Sales - Marketing customer dataset.csv"
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
MODELS_DIR = BASE_DIR / "models"
for d in [PLOTS_DIR, TABLES_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def load_data():
    return pd.read_csv(DATA_PATH)


def make_direct_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_include=object)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_full_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_include=object)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_estimators():
    conventional = LogisticRegression(max_iter=700, solver="liblinear", class_weight="balanced", random_state=RANDOM_STATE)
    bagging = RandomForestClassifier(n_estimators=80, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1)
    voting = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=700, solver="liblinear", class_weight="balanced", random_state=RANDOM_STATE)),
            ("dt", DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=RANDOM_STATE)),
            ("gnb", GaussianNB()),
        ],
        voting="hard",
        n_jobs=None,
    )
    return {
        "Konvensional - Logistic Regression": conventional,
        "Bagging - Random Forest": bagging,
        "Voting - LR + Decision Tree + GaussianNB": voting,
    }

def make_direct_pipeline(estimator):
    return Pipeline(steps=[
        ("direct_adapter", make_direct_preprocessor()),
        ("model", estimator),
    ])


def make_preprocess_pipeline(estimator, use_selection=False, k="all"):
    steps = [
        ("date_features", DateFeatureExtractor()),
        ("dropper", ColumnDropper(columns=["customer_id"])),
        ("outlier", IQRClipper(factor=1.5)),
        ("preprocess", make_full_preprocessor()),
    ]
    if use_selection:
        steps.append(("feature_selection", SelectKBest(score_func=f_classif, k=k)))
    steps.append(("model", estimator))
    return Pipeline(steps=steps)


def evaluate_model(model, X_train, X_test, y_train, y_test, model_id, scenario, category):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "model_id": model_id,
        "scenario": scenario,
        "category": category,
        "model_name": category,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred)
    return metrics, cm, y_pred


def save_confusion_matrix(cm, title, filename):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=160)
    plt.close(fig)


def run_eda(df):
    # Missing values
    missing_pct = df.isna().mean().sort_values(ascending=False) * 100
    missing_pct.to_csv(TABLES_DIR / "missing_value_percentage.csv", header=["missing_percentage"])
    fig, ax = plt.subplots(figsize=(10, 6))
    missing_pct[missing_pct > 0].sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Persentase Missing Value per Kolom")
    ax.set_xlabel("Missing Value (%)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "missing_values_bar_chart.png", dpi=160)
    plt.close(fig)

    # Churn distribution
    churn_counts = df["churn"].value_counts().sort_index()
    churn_pct = df["churn"].value_counts(normalize=True).sort_index() * 100
    pd.DataFrame({"count": churn_counts, "percentage": churn_pct}).to_csv(TABLES_DIR / "churn_distribution.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    churn_counts.plot(kind="bar", ax=ax)
    ax.set_title("Distribusi Target Churn")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Jumlah Data")
    ax.set_xticklabels(["0 = Tetap", "1 = Churn"], rotation=0)
    for idx, val in enumerate(churn_counts.values):
        ax.text(idx, val, f"{val}\n({churn_pct.iloc[idx]:.1f}%)", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "churn_distribution_bar_chart.png", dpi=160)
    plt.close(fig)

    # Correlation heatmap
    numeric_df = df.select_dtypes(include=np.number)
    corr = numeric_df.corr()
    corr.to_csv(TABLES_DIR / "numeric_correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(corr.values, aspect="auto")
    ax.set_title("Heatmap Korelasi Fitur Numerik")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "numeric_correlation_heatmap.png", dpi=160)
    plt.close(fig)

    # EDA summary tables
    df.head().to_csv(TABLES_DIR / "head_5_rows.csv", index=False)
    df.describe(include="all").to_csv(TABLES_DIR / "descriptive_statistics.csv")
    info_rows = []
    for col in df.columns:
        info_rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "non_null_count": int(df[col].notna().sum()),
            "null_count": int(df[col].isna().sum()),
            "unique_count": int(df[col].nunique(dropna=True)),
        })
    pd.DataFrame(info_rows).to_csv(TABLES_DIR / "dataset_info.csv", index=False)


def extract_feature_importance(preprocess_pipeline, X_train, y_train):
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1)
    fi_pipeline = Pipeline(steps=preprocess_pipeline.steps[:-1] + [("model", rf)])
    fi_pipeline.fit(X_train, y_train)
    preprocessor = fi_pipeline.named_steps["preprocess"]
    feature_names = preprocessor.get_feature_names_out()
    importances = fi_pipeline.named_steps["model"].feature_importances_
    fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(TABLES_DIR / "feature_importance_random_forest.csv", index=False)

    top = fi_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Top 15 Feature Importance - Random Forest")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_importance_top15.png", dpi=160)
    plt.close(fig)
    return fi_df


def main():
    df = load_data()
    run_eda(df)

    # remove exact duplicate rows before all modeling; none are expected, but this keeps split consistent if any exist
    df_model = df.drop_duplicates().copy()
    X = df_model.drop(columns=["churn"])
    y = df_model["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    estimators = get_estimators()
    all_results = []
    all_models = {}
    model_counter = 1

    # 1) Direct baseline
    for category, estimator in estimators.items():
        pipeline = make_direct_pipeline(clone(estimator))
        metrics, cm, _ = evaluate_model(
            pipeline, X_train, X_test, y_train, y_test,
            model_id=f"Model {model_counter}", scenario="Direct", category=category
        )
        all_results.append(metrics)
        all_models[metrics["model_id"]] = pipeline
        save_confusion_matrix(cm, f"{metrics['model_id']} - {category} (Direct)", f"confusion_matrix_model_{model_counter}.png")
        model_counter += 1

    # 2) With preprocessing
    for category, estimator in estimators.items():
        pipeline = make_preprocess_pipeline(clone(estimator), use_selection=False)
        metrics, cm, _ = evaluate_model(
            pipeline, X_train, X_test, y_train, y_test,
            model_id=f"Model {model_counter}", scenario="Preprocessing", category=category
        )
        all_results.append(metrics)
        all_models[metrics["model_id"]] = pipeline
        save_confusion_matrix(cm, f"{metrics['model_id']} - {category} (Preprocessing)", f"confusion_matrix_model_{model_counter}.png")
        model_counter += 1

    # Feature importance based on preprocessed random forest pipeline
    rf_preprocess_pipeline = make_preprocess_pipeline(clone(estimators["Bagging - Random Forest"]), use_selection=False)
    feature_importance_df = extract_feature_importance(rf_preprocess_pipeline, X_train, y_train)

    # 3) Hyperparameter tuning + feature selection
    tuned_specs = [
        (
            "Konvensional - Logistic Regression",
            make_preprocess_pipeline(LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE), use_selection=True, k=20),
            {
                "feature_selection__k": [10, 15, 20, "all"],
                "model__C": [0.01, 0.1, 1, 5, 10],
                "model__solver": ["lbfgs", "liblinear"],
            },
            4,
        ),
        (
            "Bagging - Random Forest",
            make_preprocess_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1), use_selection=True, k=20),
            {
                "feature_selection__k": [10, 15, 20, "all"],
                "model__n_estimators": [50, 80, 120],
                "model__max_depth": [None, 6, 10, 14],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
            },
            4,
        ),
        (
            "Voting - LR + Decision Tree + GaussianNB",
            make_preprocess_pipeline(
                VotingClassifier(
                    estimators=[
                        ("lr", LogisticRegression(max_iter=900, solver="liblinear", class_weight="balanced", random_state=RANDOM_STATE)),
                        ("dt", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
                        ("gnb", GaussianNB()),
                    ],
                    voting="hard",
                    n_jobs=None,
                ),
                use_selection=True,
                k=20,
            ),
            {
                "feature_selection__k": [10, 15, 20, "all"],
                "model__lr__C": [0.1, 1, 5, 10],
                "model__dt__max_depth": [3, 5, 7, 10, None],
                "model__dt__min_samples_leaf": [1, 2, 5, 10],
            },
            4,
        ),
    ]

    # Use a stratified subset for hyperparameter search to keep the UAS notebook/app reproducible and fast.
    if len(X_train) > 5000:
        X_search, _, y_search, _ = train_test_split(
            X_train, y_train, train_size=5000, random_state=RANDOM_STATE, stratify=y_train
        )
    else:
        X_search, y_search = X_train, y_train

    tuning_rows = []
    for category, pipeline, param_dist, n_iter in tuned_specs:
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="f1",
            cv=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=0,
        )
        search.fit(X_search, y_search)
        best_model = search.best_estimator_
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)
        metrics = {
            "model_id": f"Model {model_counter}",
            "scenario": "Tuning + Feature Selection",
            "category": category,
            "model_name": category,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
        }
        cm = confusion_matrix(y_test, y_pred)
        all_results.append(metrics)
        all_models[metrics["model_id"]] = best_model
        tuning_rows.append({
            "model_id": metrics["model_id"],
            "category": category,
            "best_score_cv_f1": search.best_score_,
            "best_params": json.dumps(search.best_params_, ensure_ascii=False),
        })
        save_confusion_matrix(cm, f"{metrics['model_id']} - {category} (Tuning)", f"confusion_matrix_model_{model_counter}.png")
        model_counter += 1

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values("model_id", key=lambda s: s.str.extract(r"(\d+)")[0].astype(int))
    results_df.to_csv(TABLES_DIR / "evaluation_results_9_models.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(TABLES_DIR / "tuning_best_params.csv", index=False)

    # Save best model by F1-score
    best_row = results_df.sort_values(["f1_score", "recall", "accuracy"], ascending=False).iloc[0]
    best_model = all_models[best_row["model_id"]]
    joblib.dump(best_model, MODELS_DIR / "best_churn_model.joblib")

    # Save metadata for Streamlit form
    categorical_columns = X.select_dtypes(include="object").columns.tolist()
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    category_values = {}
    for col in categorical_columns:
        vals = X[col].dropna().astype(str).sort_values().unique().tolist()
        category_values[col] = vals
    numeric_defaults = {col: float(X[col].median()) if pd.api.types.is_numeric_dtype(X[col]) else None for col in numeric_columns}
    date_defaults = {}
    for col in ["signup_date", "last_purchase_date"]:
        if col in X.columns:
            dt = pd.to_datetime(X[col], errors="coerce")
            date_defaults[col] = str(dt.median().date())

    metadata = {
        "best_model_id": best_row["model_id"],
        "best_model_category": best_row["category"],
        "best_model_scenario": best_row["scenario"],
        "best_metrics": {k: float(best_row[k]) for k in ["accuracy", "precision", "recall", "f1_score"]},
        "input_columns": X.columns.tolist(),
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "category_values": category_values,
        "numeric_defaults": numeric_defaults,
        "date_defaults": date_defaults,
        "target_distribution": y.value_counts().sort_index().to_dict(),
    }
    joblib.dump(metadata, MODELS_DIR / "model_metadata.joblib")
    with open(TABLES_DIR / "best_model_summary.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("Training complete.")
    print(results_df.to_string(index=False))
    print("Best model:", metadata["best_model_id"], metadata["best_model_category"], metadata["best_metrics"])


if __name__ == "__main__":
    main()
