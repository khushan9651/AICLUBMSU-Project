from turtle import pd
from sklearn.model_selection import GridSearchCV, train_test_split

from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

from sklearn.feature_selection import SelectFromModel

from xgboost import plot_importance

from matplotlib import pyplot

import numpy as np

import pandas as pd
from xgboost import XGBClassifier


from pathlib import Path
import joblib
import json
from src.preprocessing import preprocess_text
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")


df=pd.read_csv(r"C:\Users\khush\Downloads\fake-reviews(1).csv", encoding='latin-1')

model_dir = Path("./model")

baseline_model_path = model_dir / "review_classifier.pkl"

model = joblib.load(baseline_model_path)

# Prepare features (X) by removing text columns and the label column
df['cleaned_text']= df['text_'].apply(preprocess_text)

X = pd.get_dummies(df.drop(columns=["label", "text_", "cleaned_text"]))

importances = model.feature_importances_

feature_importance_df = pd.DataFrame({'feature': X.columns,'importance': importances}).sort_values('importance', ascending=False)

X_train, X_test, y_train, y_test = train_test_split(X, df["label"].map({"OR": 1, "CG": 0}), test_size=0.2, random_state=42, stratify=df["label"].map({"OR": 1, "CG": 0}))

print(feature_importance_df)

plot_importance(model)

pyplot.show()

parameters = {"n_estimators": [50, 100, 200, 500],"learning_rate": [0.1, 0.3, 0.6, 1.0],"max_depth": [3, 6, 10],"reg_alpha": [0.0, 0.1, 0.5, 1.0],"reg_lambda": [0.1, 0.5, 1.0, 1.5],}

gb_model = XGBClassifier(

    use_label_encoder=False,

    eval_metric="logloss",

    random_state=42,

)


grid_search = GridSearchCV(

    estimator=gb_model,

    param_grid=parameters,

    scoring="roc_auc",

    cv=5,  # 5-fold cross-validation

    n_jobs=-1,  # Use all CPU cores

    verbose=1,

    return_train_score=True,

)


grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_

best_model = grid_search.best_estimator_

best_score = grid_search.best_score_


print("\n" + "=" * 50)

print("GRID SEARCH RESULTS")

print("=" * 50)

print(f"Best parameters: {best_params}")

print(f"Best cross-validation AUC score: {best_score:.4f}")

print("=" * 50)


best_pred = best_model.predict(X_test)

best_prob = best_model.predict_proba(X_test)[:, 1]


print("\nBest Model Performance on Test Set:")

print("Classification Report:\n", classification_report(y_test, best_pred))

print("Confusion Matrix:\n", confusion_matrix(y_test, best_pred))

print(f"Test AUC Score: {roc_auc_score(y_test, best_prob):.4f}")

baseline_pred = model.predict(X_test)

baseline_prob = model.predict_proba(X_test)[:, 1]

print("\n" + "=" * 50)

print("BASELINE vs BEST MODEL COMPARISON")

print("=" * 50)

print(f"Baseline AUC: {roc_auc_score(y_test, baseline_prob):.4f}")

print(f"Best Model AUC: {roc_auc_score(y_test, best_prob):.4f}")

best_params = {
    "n_estimators": 200,
    "learning_rate": 0.3,
    "max_depth": 6,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0}

thresh = 0.020  # Only keep features with importance >= 0.020

selection = SelectFromModel(model, threshold=thresh, prefit=True)

select_X_train = selection.transform(X_train)

select_X_test = selection.transform(X_test)

selection_model = XGBClassifier(**best_params, use_label_encoder=False, eval_metric="logloss", random_state=42)
selection_model.fit(select_X_train, y_train)

sel_pred = selection_model.predict(select_X_test)
sel_prob = selection_model.predict_proba(select_X_test)[:, 1]

print("\nFeature Selection Results:")
print(f"Selected features: {select_X_train.shape[1]}")
print("Classification Report:\n", classification_report(y_test, sel_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, sel_pred))
print(f"Test AUC Score: {roc_auc_score(y_test, sel_prob):.4f}")

joblib.dump(selection_model, model_dir / "selection_model.pkl")

feature_names = X.columns.tolist()

model_metadata = {
    "best_params": best_params,
    "num_original_features": len(feature_names),
    "test_auc_best": float(roc_auc_score(y_test, sel_prob))
}

with open(model_dir / "selection_metadata.json", "w") as f:
    json.dump(model_metadata, f, indent=2)



