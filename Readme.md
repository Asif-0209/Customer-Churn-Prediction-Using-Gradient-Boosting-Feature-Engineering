loads a CSV (your churn dataset)

splits train/test with stratification

builds a preprocessing pipeline (missing values + encoding)

handles class imbalance with SMOTE

trains & compares LogReg / RandomForest / XGBoost

uses Stratified CV + ROC-AUC

prints metrics (ROC-AUC, F1) + confusion matrix

saves the best model pipeline + churn risk scores

If you don’t have XGBoost installed, run: pip install xgboost imbalanced-learn joblib
