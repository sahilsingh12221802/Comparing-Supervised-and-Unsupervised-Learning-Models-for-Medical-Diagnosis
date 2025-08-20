
"""
IEEE Medical Diagnosis Benchmark - Master Script
Author: Sahil Singh
Purpose:
  - Load Pima Indians Diabetes (CSV) and Cleveland Heart Disease datasets
  - Preprocess (impute, encode, scale)
  - Train/evaluate supervised models (KNN, NB, DT, LR, SVM, RF, MLP)
  - Run unsupervised KMeans (silhouette, ARI vs labels)
  - Generate metrics, confusion matrices, ROC curves, bar charts
  - Save all outputs (CSVs + PNGs) into an outputs folder

Usage:
  - Edit the CONFIG section below to set dataset paths.
  - Run: python ieee_med_benchmark_master.py
  - Outputs will be stored under outputs/

Notes:
  - Requires: pandas, numpy, scikit-learn, matplotlib
  - (Optional) mlxtend is NOT used since Market Basket Analysis was skipped.
"""

import os
import sys
import time
import math
import json
import glob
import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, precision_recall_curve,
    average_precision_score
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

# =========================
# CONFIG
# =========================
class CONFIG:
    # Provide absolute or relative paths to datasets.
    # Diabetes: CSV with column 'Outcome' as target (typical for Pima Indians Diabetes)
    DIABETES_CSV = "diabetes.csv"  # Change to your path if needed

    # Heart dataset: You can provide either a CSV with a 'target' or 'num' column,
    # or the original UCI file 'processed.cleveland.data' (comma-separated with '?' missing values).
    HEART_PATH = "."  # Directory containing heart dataset files (update to your folder)
    HEART_CSV_CANDIDATES = [
        "heart.csv",
        "cleveland.csv",
        "processed.cleveland.data",
        "heart_disease.csv",
        "HeartDisease.csv"
    ]

    # Output directory
    OUTPUT_DIR = "outputs"

    # Random state for reproducibility
    SEED = 42

    # Cross-validation folds
    CV_FOLDS = 5


# =========================
# UTILITIES
# =========================
def ensure_output_dirs(base_dir: str):
    subdirs = [
        base_dir,
        os.path.join(base_dir, "diabetes"),
        os.path.join(base_dir, "heart"),
        os.path.join(base_dir, "figures"),
        os.path.join(base_dir, "figures", "diabetes"),
        os.path.join(base_dir, "figures", "heart"),
    ]
    for d in subdirs:
        os.makedirs(d, exist_ok=True)


def find_heart_file(base_path: str, candidates: List[str]) -> Optional[str]:
    # Look for candidate filenames in the given directory (non-recursive)
    for name in candidates:
        path = os.path.join(base_path, name)
        if os.path.isfile(path):
            return path
    # Also search recursively
    for name in candidates:
        matches = glob.glob(os.path.join(base_path, "**", name), recursive=True)
        if matches:
            return matches[0]
    return None


def load_diabetes(csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(csv_path)
    # Typical columns for Pima Indians Diabetes
    if "Outcome" not in df.columns:
        # Try common target names
        for cand in ["outcome", "class", "target", "diabetes"]:
            if cand in df.columns:
                df.rename(columns={cand: "Outcome"}, inplace=True)
                break
    if "Outcome" not in df.columns:
        raise ValueError("Could not find 'Outcome' target column in diabetes CSV.")
    y = df["Outcome"].astype(int)
    X = df.drop(columns=["Outcome"])
    return X, y


def load_uci_cleveland(path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load the original UCI 'processed.cleveland.data' file.
    Reference attributes (14):
    0 age
    1 sex
    2 cp
    3 trestbps
    4 chol
    5 fbs
    6 restecg
    7 thalach
    8 exang
    9 oldpeak
    10 slope
    11 ca
    12 thal
    13 num (target: 0..4)
    """
    colnames = [
        "age","sex","cp","trestbps","chol","fbs","restecg","thalach",
        "exang","oldpeak","slope","ca","thal","num"
    ]
    df = pd.read_csv(path, header=None, names=colnames)
    # Replace '?' with NaN
    df.replace("?", np.nan, inplace=True)
    # Convert numeric-like columns to floats
    for c in colnames:
        if c != "thal":  # thal can be categorical; attempt numeric first then fallback
            df[c] = pd.to_numeric(df[c], errors="ignore")
    # Try to coerce thal numeric; if still object, leave as categorical/string
    df["thal"] = pd.to_numeric(df["thal"], errors="ignore")

    # Target binarization: disease present if num > 0
    y = (pd.to_numeric(df["num"], errors="coerce").fillna(0) > 0).astype(int)
    X = df.drop(columns=["num"])
    return X, y


def load_heart(path_or_csv: str) -> Tuple[pd.DataFrame, pd.Series]:
    # If it's the UCI raw file
    if os.path.basename(path_or_csv) == "processed.cleveland.data":
        return load_uci_cleveland(path_or_csv)

    # Assume CSV with target 'num' or 'target'
    df = pd.read_csv(path_or_csv)
    target_col = None
    for cand in ["num", "target", "Outcome", "outcome", "class"]:
        if cand in df.columns:
            target_col = cand
            break
    if target_col is None:
        raise ValueError("Could not find target column ('num' or 'target') in heart CSV.")
    y_raw = df[target_col]
    # Binarize if necessary
    if y_raw.dtype != int and y_raw.dtype != np.int64:
        y_raw = pd.to_numeric(y_raw, errors="coerce")
    y = (y_raw > 0).astype(int)
    X = df.drop(columns=[target_col])
    return X, y


def split_and_build_preprocessor(X: pd.DataFrame, y: pd.Series, seed: int):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    # Identify numeric vs categorical
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ]
    )
    return X_train, X_test, y_train, y_test, preprocessor, numeric_cols, categorical_cols


@dataclass
class ModelSpec:
    name: str
    estimator: object
    param_grid: Dict


def get_model_specs(seed: int) -> List[ModelSpec]:
    specs = [
        ModelSpec(
            "LogisticRegression",
            LogisticRegression(max_iter=1000, random_state=seed),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__penalty": ["l2"], "clf__solver": ["liblinear", "lbfgs"]}
        ),
        ModelSpec(
            "SVM",
            SVC(probability=True, random_state=seed),
            {"clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 1e-3, 1e-2]}
        ),
        ModelSpec(
            "RandomForest",
            RandomForestClassifier(random_state=seed),
            {"clf__n_estimators": [100, 200, 500], "clf__max_depth": [None, 10, 20], "clf__max_features": ["sqrt", "log2"]}
        ),
        ModelSpec(
            "DecisionTree",
            DecisionTreeClassifier(random_state=seed),
            {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [3, 5, 10, None], "clf__min_samples_split": [2,5,10]}
        ),
        ModelSpec(
            "KNN",
            KNeighborsClassifier(),
            {"clf__n_neighbors": [3,5,7,9,11], "clf__weights": ["uniform", "distance"], "clf__metric": ["euclidean", "manhattan"]}
        ),
        ModelSpec(
            "NaiveBayes",
            GaussianNB(),
            {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]}
        ),
        ModelSpec(
            "MLP",
            MLPClassifier(random_state=seed, max_iter=500),
            {"clf__hidden_layer_sizes": [(64,), (128,), (64,32)],
             "clf__learning_rate_init": [1e-3, 1e-4],
             "clf__batch_size": [32, 64]}
        )
    ]
    return specs


def evaluate_models(X: pd.DataFrame, y: pd.Series, dataset_name: str, output_dir: str, seed: int, cv_folds: int):
    X_train, X_test, y_train, y_test, preprocessor, num_cols, cat_cols = split_and_build_preprocessor(X, y, seed)

    results = []
    roc_curves = {}
    pr_curves = {}
    best_models = {}

    model_specs = get_model_specs(seed)

    for spec in model_specs:
        print(f"[{dataset_name}] Training {spec.name} ...")
        steps = [("preprocess", preprocessor), ("clf", spec.estimator)]
        pipe = Pipeline(steps=steps)

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        grid = GridSearchCV(pipe, param_grid=spec.param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
        t0 = time.time()
        grid.fit(X_train, y_train)
        train_time = time.time() - t0

        best_pipe = grid.best_estimator_
        y_pred = best_pipe.predict(X_test)
        if hasattr(best_pipe, "predict_proba"):
            y_prob = best_pipe.predict_proba(X_test)[:,1]
        else:
            # Some models may fall back to decision_function
            if hasattr(best_pipe, "decision_function"):
                scores = best_pipe.decision_function(X_test)
                # Map decision function scores to [0,1] via logistic transform for plotting
                y_prob = 1/(1+np.exp(-scores))
            else:
                y_prob = None

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan
        ap = average_precision_score(y_test, y_prob) if y_prob is not None else np.nan

        results.append({
            "model": spec.name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": roc_auc,
            "auprc": ap,
            "train_time_sec": train_time,
            "best_params": grid.best_params_
        })

        best_models[spec.name] = best_pipe

        # Confusion Matrix
        fig_cm, ax_cm = plt.subplots()
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax_cm)
        ax_cm.set_title(f"{dataset_name} - {spec.name} Confusion Matrix")
        cm_path = os.path.join(output_dir, "figures", dataset_name.lower(), f"confusion_{spec.name.lower()}.png")
        fig_cm.savefig(cm_path, bbox_inches="tight", dpi=200)
        plt.close(fig_cm)

        # ROC Curve
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_curves[spec.name] = (fpr, tpr)

        # PR Curve
        if y_prob is not None:
            prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
            pr_curves[spec.name] = (prec_curve, rec_curve)

    # Save results CSV
    res_df = pd.DataFrame(results).sort_values(by="f1", ascending=False)
    csv_path = os.path.join(output_dir, f"results_{dataset_name.lower()}.csv")
    res_df.to_csv(csv_path, index=False)

    # ROC overlay
    if roc_curves:
        fig_roc, ax_roc = plt.subplots()
        for name, (fpr, tpr) in roc_curves.items():
            ax_roc.plot(fpr, tpr, label=name)
        ax_roc.plot([0,1],[0,1],'--', linewidth=1)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title(f"ROC Curves - {dataset_name}")
        ax_roc.legend()
        roc_path = os.path.join(output_dir, "figures", dataset_name.lower(), f"roc_{dataset_name.lower()}.png")
        fig_roc.savefig(roc_path, bbox_inches="tight", dpi=200)
        plt.close(fig_roc)

    # PR overlay
    if pr_curves:
        fig_pr, ax_pr = plt.subplots()
        for name, (prec_curve, rec_curve) in pr_curves.items():
            ax_pr.plot(rec_curve, prec_curve, label=name)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"Precision-Recall Curves - {dataset_name}")
        ax_pr.legend()
        pr_path = os.path.join(output_dir, "figures", dataset_name.lower(), f"pr_{dataset_name.lower()}.png")
        fig_pr.savefig(pr_path, bbox_inches="tight", dpi=200)
        plt.close(fig_pr)

    # Metric bar chart
    metrics = ["accuracy","precision","recall","f1","roc_auc"]
    fig_bar, ax_bar = plt.subplots()
    x = np.arange(len(metrics))
    width = 0.75 / len(results)
    for i, row in enumerate(results):
        vals = [row[m] if not (isinstance(row[m], float) and math.isnan(row[m])) else 0.0 for m in metrics]
        ax_bar.bar(x + i*width, vals, width, label=row["model"])
    ax_bar.set_xticks(x + (len(results)-1)*width/2)
    ax_bar.set_xticklabels([m.upper() for m in metrics], rotation=0)
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_title(f"Metric Comparison - {dataset_name}")
    ax_bar.legend(fontsize=8, ncol=2)
    bar_path = os.path.join(output_dir, "figures", dataset_name.lower(), f"bar_{dataset_name.lower()}.png")
    fig_bar.savefig(bar_path, bbox_inches="tight", dpi=200)
    plt.close(fig_bar)

    # Return dataframe for convenience
    return res_df, best_models


def run_kmeans_analysis(X: pd.DataFrame, y: pd.Series, dataset_name: str, output_dir: str, seed: int):
    print(f"[{dataset_name}] KMeans analysis...")
    # Basic preprocessing: impute/scale numerics; one-hot cats
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ]
    )

    X_proc = preprocessor.fit_transform(X)

    best_k = None
    best_sil = -1
    scores = []
    for k in [2,3,4]:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(X_proc)
        sil = silhouette_score(X_proc, labels)
        # If labels available, compute ARI
        ari = adjusted_rand_score(y, labels) if y is not None else np.nan
        scores.append({"k": k, "silhouette": sil, "ARI_vs_labels": ari})
        if sil > best_sil:
            best_sil = sil
            best_k = k

    df_scores = pd.DataFrame(scores)
    df_scores.to_csv(os.path.join(output_dir, f"kmeans_{dataset_name.lower()}_scores.csv"), index=False)

    # Simple line plot for silhouette vs k
    fig, ax = plt.subplots()
    ax.plot(df_scores["k"], df_scores["silhouette"], marker="o")
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette")
    ax.set_title(f"KMeans Silhouette - {dataset_name}")
    fig.savefig(os.path.join(output_dir, "figures", dataset_name.lower(), f"kmeans_silhouette_{dataset_name.lower()}.png"),
                bbox_inches="tight", dpi=200)
    plt.close(fig)

    return df_scores


def main():
    cfg = CONFIG
    ensure_output_dirs(cfg.OUTPUT_DIR)

    # ------------------
    # Diabetes dataset
    # ------------------
    if os.path.isfile(cfg.DIABETES_CSV):
        X_d, y_d = load_diabetes(cfg.DIABETES_CSV)
    else:
        print(f"[Warning] Diabetes CSV not found at {cfg.DIABETES_CSV}. Trying /mnt/data/diabetes.csv ...")
        alt = "/mnt/data/diabetes.csv"
        if os.path.isfile(alt):
            X_d, y_d = load_diabetes(alt)
        else:
            print("[Error] Diabetes dataset not found. Please set CONFIG.DIABETES_CSV correctly.")
            X_d, y_d = None, None

    # ------------------
    # Heart dataset
    # ------------------
    heart_file = find_heart_file(cfg.HEART_PATH, cfg.HEART_CSV_CANDIDATES)
    if heart_file is None:
        print(f"[Warning] Heart dataset not found in {cfg.HEART_PATH}. Searching common locations...")
        # Try /mnt/data defaults
        heart_file = find_heart_file("/mnt/data", cfg.HEART_CSV_CANDIDATES)
    if heart_file is None:
        print("[Error] Could not locate heart dataset. Please place a CSV with 'num' or 'target' or the UCI 'processed.cleveland.data'.")
        X_h, y_h = None, None
    else:
        print(f"[Info] Using heart dataset: {heart_file}")
        X_h, y_h = load_heart(heart_file)

    # Run evaluations
    if X_d is not None:
        res_d, models_d = evaluate_models(X_d, y_d, "Diabetes", cfg.OUTPUT_DIR, cfg.SEED, cfg.CV_FOLDS)
        kmeans_d = run_kmeans_analysis(X_d, y_d, "Diabetes", cfg.OUTPUT_DIR, cfg.SEED)
        res_d.to_csv(os.path.join(cfg.OUTPUT_DIR, "diabetes", "summary.csv"), index=False)
    else:
        res_d, models_d = None, {}

    if X_h is not None:
        res_h, models_h = evaluate_models(X_h, y_h, "Heart", cfg.OUTPUT_DIR, cfg.SEED, cfg.CV_FOLDS)
        kmeans_h = run_kmeans_analysis(X_h, y_h, "Heart", cfg.OUTPUT_DIR, cfg.SEED)
        res_h.to_csv(os.path.join(cfg.OUTPUT_DIR, "heart", "summary.csv"), index=False)
    else:
        res_h, models_h = None, {}

    # Save a JSON summary manifest
    manifest = {
        "diabetes": res_d.to_dict(orient="records") if res_d is not None else None,
        "heart": res_h.to_dict(orient="records") if res_h is not None else None,
        "outputs_dir": os.path.abspath(cfg.OUTPUT_DIR)
    }
    with open(os.path.join(cfg.OUTPUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== Done ===")
    print(f"Outputs saved under: {os.path.abspath(cfg.OUTPUT_DIR)}")
    if res_d is not None:
        print("Diabetes top models:\n", res_d.head(3))
    if res_h is not None:
        print("Heart top models:\n", res_h.head(3))


if __name__ == "__main__":
    main()
