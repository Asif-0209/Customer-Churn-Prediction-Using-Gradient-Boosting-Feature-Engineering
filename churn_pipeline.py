import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report,
    confusion_matrix, roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier
import joblib


def infer_target_column(df: pd.DataFrame, target: str | None) -> str:
    if target and target in df.columns:
        return target
    # common churn target names
    candidates = ["churn", "Churn", "is_churn", "Exited", "Attrition", "target", "label"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError("Target column not found. Pass --target <colname>.")


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    # Detect column types
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop"
    )
    return preprocessor


def make_models(random_state: int = 42):
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",  # helps even with SMOTE
            solver="lbfgs"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            random_state=random_state,
            class_weight="balanced_subsample",
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=700,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1
        )
    }
    return models


def evaluate_models(X_train, y_train, preprocessor, random_state: int = 42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {"roc_auc": "roc_auc", "f1": "f1"}

    results = {}
    for name, clf in make_models(random_state).items():
        # Imbalanced-learn pipeline: preprocess -> SMOTE -> model
        pipe = ImbPipeline(steps=[
            ("preprocess", preprocessor),
            ("smote", SMOTE(random_state=random_state)),
            ("model", clf)
        ])

        cv_out = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        results[name] = {
            "roc_auc_mean": float(np.mean(cv_out["test_roc_auc"])),
            "roc_auc_std": float(np.std(cv_out["test_roc_auc"])),
            "f1_mean": float(np.mean(cv_out["test_f1"])),
            "f1_std": float(np.std(cv_out["test_f1"]))
        }

    # pick best by ROC-AUC then F1
    best = sorted(
        results.items(),
        key=lambda kv: (kv[1]["roc_auc_mean"], kv[1]["f1_mean"]),
        reverse=True
    )[0][0]

    return results, best


def fit_best_model(X_train, y_train, preprocessor, best_name: str, random_state: int = 42):
    clf = make_models(random_state)[best_name]
    pipe = ImbPipeline(steps=[
        ("preprocess", preprocessor),
        ("smote", SMOTE(random_state=random_state)),
        ("model", clf)
    ])
    pipe.fit(X_train, y_train)
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to churn CSV")
    ap.add_argument("--target", default=None, help="Target column name (e.g., churn)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--outdir", default="out_churn")
    ap.add_argument("--positive-label", default=None,
                    help="If target isn't 0/1, specify positive class (e.g., 'Yes')")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    target_col = infer_target_column(df, args.target)

    # Basic cleanup
    df = df.drop_duplicates()

    y_raw = df[target_col]
    X = df.drop(columns=[target_col])

    # Convert y to binary 0/1 if needed
    if y_raw.dtype == "object" or args.positive_label is not None:
        pos = args.positive_label if args.positive_label is not None else y_raw.unique()[0]
        y = (y_raw == pos).astype(int)
    else:
        # If already numeric but not 0/1, normalize
        uniq = sorted(pd.unique(y_raw.dropna()))
        if set(uniq) != {0, 1}:
            # assume higher value is churn
            y = (y_raw == max(uniq)).astype(int)
        else:
            y = y_raw.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    preprocessor = build_preprocessor(X_train)

    # 1) Model comparison with CV
    results, best_name = evaluate_models(X_train, y_train, preprocessor, args.random_state)

    print("\n=== Cross-Validation Results (5-fold) ===")
    for name, r in results.items():
        print(f"{name:18s} | ROC-AUC {r['roc_auc_mean']:.4f}±{r['roc_auc_std']:.4f} | "
              f"F1 {r['f1_mean']:.4f}±{r['f1_std']:.4f}")
    print(f"\nBest model: {best_name}")

    (outdir / "cv_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2) Fit best model on train
    best_pipe = fit_best_model(X_train, y_train, preprocessor, best_name, args.random_state)

    # 3) Evaluate on test
    proba = best_pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    roc = roc_auc_score(y_test, proba)
    f1 = f1_score(y_test, pred)

    print("\n=== Test Metrics ===")
    print(f"ROC-AUC: {roc:.4f}")
    print(f"F1:      {f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, pred))
    print("\nClassification Report:")
    print(classification_report(y_test, pred, digits=4))

    # 4) Risk scoring output (top high-risk customers)
    risk_df = X_test.copy()
    risk_df["churn_probability"] = proba
    risk_df["risk_bucket"] = pd.cut(
        risk_df["churn_probability"],
        bins=[0, 0.33, 0.66, 1.0],
        labels=["LOW", "MEDIUM", "HIGH"],
        include_lowest=True
    )

    risk_df.sort_values("churn_probability", ascending=False).to_csv(
        outdir / "churn_risk_scores.csv", index=False
    )

    # 5) Save model
    joblib.dump(best_pipe, outdir / "best_model_pipeline.joblib")
    print(f"\nSaved model → {outdir / 'best_model_pipeline.joblib'}")
    print(f"Saved risk scores → {outdir / 'churn_risk_scores.csv'}")
    print(f"Saved CV results → {outdir / 'cv_results.json'}")


if __name__ == "__main__":
    main()
