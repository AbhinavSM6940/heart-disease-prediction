"""
Training pipeline for heart disease prediction using multiple models and a robust preprocessing workflow.
- Handles: missing values, categorical encoding, scaling
- EDA: distributions and correlations
- Models: Logistic Regression, Decision Tree, Random Forest, Keras NN
- Tuning: GridSearchCV / RandomizedSearchCV for sklearn models
- Evaluation: accuracy, precision, recall, F1, ROC-AUC
- Feature importance extraction for tree/linear models
"""

import os
import sys
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

# Ensure project root on sys.path for absolute imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Local imports
from src.preprocessing.preprocess import (
    load_data,
    infer_feature_types,
    build_preprocessing_pipeline,
    split_features_target,
    get_feature_names_from_preprocessor,
)
from src.evaluation.evaluate import (
    evaluate_predictions,
    get_scores_from_estimator,
    feature_importance,
    cross_val_metrics,
)
from src.eda.eda import plot_distributions, calculate_correlations
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

# Try importing TensorFlow/Keras; continue without NN if unavailable
TF_AVAILABLE = True
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception:
    TF_AVAILABLE = False


RANDOM_STATE = 42


def build_logistic_pipeline(preprocessor) -> Pipeline:
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    return Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])


def build_decision_tree_pipeline(preprocessor) -> Pipeline:
    clf = DecisionTreeClassifier(random_state=RANDOM_STATE)
    return Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])


def build_random_forest_pipeline(preprocessor) -> Pipeline:
    clf = RandomForestClassifier(random_state=RANDOM_STATE)
    return Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])


def tune_model(pipeline: Pipeline, param_grid: Dict[str, Any], X_train, y_train, method: str = "grid"):
    if method == "grid":
        search = GridSearchCV(pipeline, param_grid=param_grid, scoring="roc_auc", cv=5, n_jobs=-1)
    else:
        search = RandomizedSearchCV(pipeline, param_distributions=param_grid, scoring="roc_auc", cv=5, n_jobs=-1, n_iter=20, random_state=RANDOM_STATE)
    search.fit(X_train, y_train)
    return search


def build_keras_model(input_dim: int):
    if not TF_AVAILABLE:
        return None
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def run_training(data_path: str, report_pdf_path: str = None):
    # 1) Load
    df = load_data(data_path)
    if "target" not in df.columns:
        raise ValueError("Dataset must contain a 'target' column.")

    # 2) EDA (basic)
    eda_figs = []
    try:
        # Distributions
        features = [c for c in df.columns if c != "target"][:9]
        if features:
            fig = plot_distributions(df, features, show=False)
            eda_figs.append(fig)
        # Correlations
        _, fig_corr = calculate_correlations(df.select_dtypes(include=[np.number]), show=False)
        eda_figs.append(fig_corr)
    except Exception as e:
        print(f"EDA warning: {e}")

    # 3) Feature typing + Preprocessor
    numeric_cols, categorical_cols = infer_feature_types(df, target_col="target")
    print(f"Numeric: {numeric_cols}\nCategorical: {categorical_cols}")
    preprocessor = build_preprocessing_pipeline(numeric_cols, categorical_cols)

    # 4) Split
    X, y = split_features_target(df, target_col="target")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    # 5) Pipelines
    lr_pipe = build_logistic_pipeline(preprocessor)
    dt_pipe = build_decision_tree_pipeline(preprocessor)
    rf_pipe = build_random_forest_pipeline(preprocessor)

    # 6) Hyperparameter tuning for sklearn models
    lr_grid = {
        "model__C": [0.1, 1.0, 10.0],
        "model__penalty": ["l2"],
        "model__solver": ["lbfgs"],
    }

    dt_dist = {
        "model__max_depth": [None, 3, 5, 8, 12],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }

    rf_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }

    print("Tuning Logistic Regression...")
    lr_search = tune_model(lr_pipe, lr_grid, X_train, y_train, method="grid")

    print("Tuning Decision Tree...")
    dt_search = tune_model(dt_pipe, dt_dist, X_train, y_train, method="random")

    print("Tuning Random Forest...")
    rf_search = tune_model(rf_pipe, rf_grid, X_train, y_train, method="grid")

    # 7) Evaluate tuned sklearn models
    results = {}
    feature_names = get_feature_names_from_preprocessor(preprocessor, numeric_cols, categorical_cols)

    for name, search in ("LogisticRegression", lr_search), ("DecisionTree", dt_search), ("RandomForest", rf_search):
        best = search.best_estimator_
        print(f"\n{name} best params: {search.best_params_}")
        y_pred = best.predict(X_test)
        y_scores = get_scores_from_estimator(best, X_test)
        metrics = evaluate_predictions(y_test, y_pred, y_scores)
        results[name] = metrics
        print(f"{name} metrics: {metrics}")

        # Feature importance (using underlying model)
        try:
            model = best.named_steps.get("model")
            importances = feature_importance(model, feature_names)
            if importances:
                top5 = importances[:5]
                print(f"Top features ({name}): {top5}")
        except Exception as e:
            print(f"Feature importance unavailable for {name}: {e}")

    # 8) Keras model (no CV for simplicity)
    if TF_AVAILABLE:
        print("\nTraining Keras feedforward NN...")
        # Fit preprocessor on train and transform
        Z_train = preprocessor.fit_transform(X_train)
        Z_test = preprocessor.transform(X_test)

        input_dim = Z_train.shape[1]
        nn = build_keras_model(input_dim)
        if nn is not None:
            cb = [
                keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss")
            ]

            nn.fit(
                Z_train,
                y_train.values,
                validation_split=0.2,
                epochs=30,
                batch_size=32,
                callbacks=cb,
                verbose=0,
            )

            nn_scores = nn.predict(Z_test).ravel()
            nn_pred = (nn_scores >= 0.5).astype(int)
            nn_metrics = evaluate_predictions(y_test, nn_pred, nn_scores)
            results["KerasNN"] = nn_metrics
            print(f"KerasNN metrics: {nn_metrics}")
    else:
        print("TensorFlow not available; skipping Keras NN.")

    # 9) Cross-validation summaries (optional, using the tuned best estimators)
    try:
        print("\nCross-validation summaries (on train set):")
        for name, best in (
            ("LogisticRegression", lr_search.best_estimator_),
            ("DecisionTree", dt_search.best_estimator_),
            ("RandomForest", rf_search.best_estimator_),
        ):
            summary = cross_val_metrics(best, X_train, y_train, cv=5)
            print(f"{name} CV: {summary}")
    except Exception as e:
        print(f"CV summary warning: {e}")

    # 10) Final summary
    print("\nFinal Test Metrics Summary:")
    for k, v in results.items():
        print(f"- {k}: {v}")

    # 11) Save PDF report if requested
    if report_pdf_path:
        with PdfPages(report_pdf_path) as pdf:
            # Title page
            plt.figure(figsize=(8.5, 11))
            plt.axis('off')
            plt.title('Heart Disease Prediction Report', fontsize=20, pad=20)
            plt.text(0.1, 0.9, 'Dataset: dataset.csv', fontsize=12)
            plt.text(0.1, 0.86, f"Numeric features: {numeric_cols}", fontsize=10)
            plt.text(0.1, 0.83, f"Categorical features: {categorical_cols}", fontsize=10)
            pdf.savefig(); plt.close()

            # EDA figures
            for fig in eda_figs:
                pdf.savefig(fig)
                plt.close(fig)

            # Metrics pages
            for name, metrics in results.items():
                plt.figure(figsize=(8.5, 11))
                plt.axis('off')
                plt.title(f'Model: {name}', fontsize=16)
                y = 0.9
                for mk, mv in metrics.items():
                    plt.text(0.1, y, f"{mk}: {mv:.4f}", fontsize=12)
                    y -= 0.04
                # ROC curve if available
                try:
                    if name == 'KerasNN':
                        # Already computed as nn_scores
                        from sklearn.metrics import roc_curve, auc
                        fpr, tpr, _ = roc_curve(y_test, nn_scores)
                        roc_auc = auc(fpr, tpr)
                        plt.figure()
                        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC (AUC = {roc_auc:.2f})')
                        plt.plot([0, 1], [0, 1], color='red', lw=1, linestyle='--')
                        plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title(f'ROC Curve - {name}')
                        plt.legend(loc='lower right')
                        pdf.savefig(); plt.close()
                except Exception:
                    pass
            
            # Feature importance pages
            try:
                for display_name, search in (('LogisticRegression', lr_search), ('DecisionTree', dt_search), ('RandomForest', rf_search)):
                    best = search.best_estimator_
                    model = best.named_steps.get('model')
                    importances = feature_importance(model, feature_names)
                    if importances:
                        names = [p[0] for p in importances[:20]]
                        vals = [p[1] for p in importances[:20]]
                        plt.figure(figsize=(10, 6))
                        plt.barh(names[::-1], vals[::-1])
                        plt.title(f'Top Features - {display_name}')
                        plt.tight_layout()
                        pdf.savefig(); plt.close()
            except Exception:
                pass

    return results


if __name__ == "__main__":
    # Resolve dataset path relative to project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = os.path.join(project_root, "data", "dataset.csv")
    reports_dir = os.path.join(project_root, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_pdf = os.path.join(reports_dir, "heart_disease_report.pdf")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    run_training(data_path, report_pdf_path=report_pdf)