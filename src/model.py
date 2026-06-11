import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler  # <-- ADDED
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, RocCurveDisplay, ConfusionMatrixDisplay
)
from xgboost import XGBClassifier
import shap

# ---------------------------------------------------------------------------
# LOAD & PREPARE
# ---------------------------------------------------------------------------

def load_features(path: str = "data/processed/features.csv"):
    df = pd.read_csv(path)

    # Drop encoded win condition columns — keep only the one-hot versions
    # to avoid redundancy with blue_wc_encoded / red_wc_encoded
    drop_cols = ["blue_wc_encoded", "red_wc_encoded"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    X = df.drop(columns=["blue_win"])
    y = df["blue_win"]

    print(f"Features shape : {X.shape}")
    print(f"Target balance : {y.value_counts().to_dict()}")
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y       # preserve class balance in both splits
    )
    print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# MODEL TRAINING
# ---------------------------------------------------------------------------

def train_baseline(X_train, y_train):
    print("\nTraining Logistic Regression baseline...")
    # Updated max_iter to 2000 per your scaler snippet
    model = LogisticRegression(max_iter=2000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    print("\nTraining Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train):
    print("\nTraining XGBoost...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=False
    )
    return model


def tune_xgboost(X_train, y_train):
    """
    Grid search over key XGBoost hyperparameters.
    Takes ~5-10 minutes — run once, save the best model.
    """
    print("\nTuning XGBoost with GridSearchCV...")
    param_grid = {
        "n_estimators":    [200, 300, 400],
        "max_depth":       [3, 5, 7],
        "learning_rate":   [0.01, 0.05, 0.1],
        "subsample":       [0.7, 0.8],
        "colsample_bytree":[0.7, 0.8],
    }
    base = XGBClassifier(
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
    search = GridSearchCV(
        base, param_grid,
        cv=5, scoring="roc_auc",
        verbose=1, n_jobs=-1
    )
    search.fit(X_train, y_train)
    print(f"Best params : {search.best_params_}")
    print(f"Best CV AUC : {search.best_score_:.4f}")
    return search.best_estimator_


# ---------------------------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------------------------

def evaluate(model, X_test, y_test, name: str):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")

    return {"model": name, "accuracy": acc, "f1": f1, "auc": auc}


def plot_roc_curves(models_dict, X_test, y_test):
    """Plot ROC curves for all models on one chart"""
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models_dict.items():
        RocCurveDisplay.from_estimator(
            model, X_test, y_test,
            name=name, ax=ax
        )
    ax.set_title("ROC Curves — Model Comparison")
    plt.tight_layout()
    plt.savefig("outputs/plots/roc_curves.png", dpi=150)
    print("\nSaved ROC curves → outputs/plots/roc_curves.png")
    plt.close()


def plot_confusion_matrix(model, X_test, y_test, name: str):
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=["Red Win", "Blue Win"],
        ax=ax
    )
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.savefig(f"outputs/plots/confusion_{name.lower().replace(' ', '_')}.png", dpi=150)
    print(f"Saved confusion matrix → outputs/plots/confusion_{name.lower().replace(' ', '_')}.png")
    plt.close()


# ---------------------------------------------------------------------------
# SHAP ANALYSIS
# ---------------------------------------------------------------------------

def shap_analysis(model, X_train, X_test, feature_names):
    print("\nRunning SHAP analysis...")
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Summary bar plot — global feature importance
    plt.figure()
    shap.summary_plot(
        shap_values, X_test,
        feature_names=feature_names,
        plot_type="bar",
        show=False
    )
    plt.tight_layout()
    plt.savefig("outputs/plots/shap_importance.png", dpi=150, bbox_inches="tight")
    print("Saved SHAP importance → outputs/plots/shap_importance.png")
    plt.close()

    # Beeswarm plot — shows direction of impact
    plt.figure()
    shap.summary_plot(
        shap_values, X_test,
        feature_names=feature_names,
        show=False
    )
    plt.tight_layout()
    plt.savefig("outputs/plots/shap_beeswarm.png", dpi=150, bbox_inches="tight")
    print("Saved SHAP beeswarm → outputs/plots/shap_beeswarm.png")
    plt.close()

    # Print top 10 most important features
    mean_shap = pd.Series(
        np.abs(shap_values).mean(axis=0),
        index=feature_names
    ).sort_values(ascending=False)

    print("\nTop 10 most impactful features:")
    for feat, val in mean_shap.head(10).items():
        print(f"  {feat:<35} {val:.4f}")

    return mean_shap


# ---------------------------------------------------------------------------
# SAVE MODEL
# ---------------------------------------------------------------------------

def save_model(model, path: str = "outputs/xgboost_model.pkl"):
    Path("outputs").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"\nModel saved → {path}")


def load_model(path: str = "outputs/xgboost_model.pkl"):
    return joblib.load(path)


# ---------------------------------------------------------------------------
# MAIN — runs full pipeline
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Load data
    X, y = load_features()
    X_train, X_test, y_train, y_test = split_data(X, y)
    feature_names = list(X.columns)

    # ---------------------------------------------------------
    # 1.5 ADDED SCALER LOGIC HERE
    # ---------------------------------------------------------
    print("\nScaling features using StandardScaler...")
    scaler = StandardScaler()
    
    # We wrap the scaled arrays back into pandas DataFrames using feature_names.
    # This prevents SHAP and downstream plotting libraries from breaking due to missing column names.
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names)
    X_test  = pd.DataFrame(scaler.transform(X_test), columns=feature_names)
    # ---------------------------------------------------------

    # 2. Train all three models
    lr  = train_baseline(X_train, y_train)
    rf  = train_random_forest(X_train, y_train)
    xgb = train_xgboost(X_train, y_train)

    # 3. Evaluate all three
    results = []
    results.append(evaluate(lr,  X_test, y_test, "Logistic Regression"))
    results.append(evaluate(rf,  X_test, y_test, "Random Forest"))
    results.append(evaluate(xgb, X_test, y_test, "XGBoost"))

    # 4. Print comparison table
    print("\n" + "="*55)
    print("MODEL COMPARISON")
    print("="*55)
    results_df = pd.DataFrame(results).set_index("model")
    print(results_df.to_string())

    # 5. Plot ROC curves
    plot_roc_curves(
        {"Logistic Regression": lr, "Random Forest": rf, "XGBoost": xgb},
        X_test, y_test
    )

    # 6. Confusion matrix for best model (XGBoost)
    plot_confusion_matrix(xgb, X_test, y_test, "XGBoost")

    # 7. SHAP analysis on XGBoost
    shap_analysis(xgb, X_train, X_test, feature_names)

    # 8. Optional — uncomment to run hyperparameter tuning (~10 mins)
    # xgb_tuned = tune_xgboost(X_train, y_train)
    # evaluate(xgb_tuned, X_test, y_test, "XGBoost Tuned")
    # save_model(xgb_tuned)

    # 9. Save final model
    save_model(xgb)

    print("\nDone! Check outputs/plots/ for all visualizations.")