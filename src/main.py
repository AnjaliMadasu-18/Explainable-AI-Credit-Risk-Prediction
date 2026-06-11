# ===============================
# IMPORT LIBRARIES
# ===============================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, roc_auc_score, precision_score, recall_score, f1_score
)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

# ===============================
# CREATE OUTPUT FOLDER
# ===============================
os.makedirs("outputs", exist_ok=True)

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv("data/UCI_Credit_Card.csv")
df.rename(columns={"default.payment.next.month": "target"}, inplace=True)

print("Dataset Shape:", df.shape)
print("Target Distribution:\n", df["target"].value_counts())

# ===============================
# SPLIT DATA
# ===============================
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# HANDLE CLASS IMBALANCE USING SMOTE
# ===============================
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train_resampled).value_counts())

# ===============================
# DEFINE MODELS
# ===============================
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    random_state=42
)

lgb = LGBMClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    random_state=42
)

models = {
    "Random Forest": rf,
    "XGBoost": xgb,
    "LightGBM": lgb
}

results = []

# ===============================
# TRAIN, PREDICT, EVALUATE
# ===============================
for name, model in models.items():
    print(f"\n==============================")
    print(f"Training {name}...")
    print("==============================")

    model.fit(X_train_resampled, y_train_resampled)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_prob)

    print(f"\n{name}")
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1 Score:", f1)
    print("AUC:", auc_score)
    print(classification_report(y_test, y_pred))

    results.append([name, acc, prec, rec, f1, auc_score])

    # -------------------------------
    # CONFUSION MATRIX
    # -------------------------------
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"outputs/confusion_matrix_{name.replace(' ', '_').lower()}.png")
    plt.close()

# ===============================
# SAVE RESULTS TABLE
# ===============================
results_df = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "Precision", "Recall", "F1 Score", "AUC"
])

results_df.to_csv("outputs/model_results.csv", index=False)

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")
print(results_df)

# ===============================
# BEST MODEL SELECTION
# ===============================
best_model_name = results_df.sort_values(by="AUC", ascending=False).iloc[0]["Model"]
print(f"\nBest Model based on AUC: {best_model_name}")

best_model = models[best_model_name]
best_model.fit(X_train_resampled, y_train_resampled)
best_pred = best_model.predict(X_test)
best_prob = best_model.predict_proba(X_test)[:, 1]

# ===============================
# ROC CURVE FOR ALL MODELS
# ===============================
plt.figure(figsize=(8, 6))

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc_score:.3f})")

plt.plot([0, 1], [0, 1], '--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/roc_curve_all_models.png")
plt.close()

# ===============================
# BAR CHART FOR MODEL COMPARISON
# ===============================
results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score", "AUC"]].plot(
    kind="bar", figsize=(10, 6)
)
plt.title("Model Comparison")
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/model_comparison_bar.png")
plt.close()

# ===============================
# SHAP EXPLAINABILITY FOR BEST MODEL
# ===============================
print(f"\nGenerating SHAP explanations for: {best_model_name}")

X_sample = X_test.sample(300, random_state=42)

explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_sample)

# -------------------------------
# SHAP SUMMARY PLOT
# -------------------------------
shap.summary_plot(shap_values, X_sample, show=False)
plt.tight_layout()
plt.savefig("outputs/shap_summary.png", bbox_inches="tight")
plt.close()

# -------------------------------
# SHAP BAR PLOT
# -------------------------------
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("outputs/shap_bar.png", bbox_inches="tight")
plt.close()

# -------------------------------
# SHAP FEATURE IMPORTANCE CSV
# -------------------------------
# -------------------------------
# SHAP FEATURE IMPORTANCE CSV (FIXED)
# -------------------------------
# Handle SHAP values shape correctly
if isinstance(shap_values, list):
    shap_vals = shap_values[1]   # take class 1 (risky customers)
else:
    shap_vals = shap_values

# Convert to numpy array
shap_vals = np.array(shap_vals)

# If SHAP output is 3D, reduce it to 2D
if len(shap_vals.shape) == 3:
    shap_vals = shap_vals[:, :, 0]

# Calculate average importance for each feature
shap_array = np.abs(shap_vals).mean(axis=0)

# Create feature importance table
feature_importance = pd.DataFrame({
    "Feature": X_sample.columns,
    "Importance": shap_array
}).sort_values(by="Importance", ascending=False)

# Save feature importance
feature_importance.to_csv("outputs/shap_feature_importance.csv", index=False)

print("\nTop 10 SHAP Important Features:")
print(feature_importance.head(10))

# ===============================
# SINGLE CUSTOMER SHAP EXPLANATION
# ===============================
# ===============================
# SINGLE CUSTOMER SHAP EXPLANATION (FIXED)
# ===============================
sample_index = 0

# Handle SHAP output correctly for Random Forest / Tree models
if isinstance(shap_values, list):
    shap_single = shap_values[1][sample_index]   # class 1
    expected_val = explainer.expected_value[1]
else:
    shap_vals = np.array(shap_values)

    # If 3D output, select class 1
    if len(shap_vals.shape) == 3:
        shap_single = shap_vals[sample_index, :, 1]
        expected_val = explainer.expected_value[1]
    else:
        shap_single = shap_vals[sample_index]
        expected_val = explainer.expected_value

# Create force plot
shap.force_plot(
    expected_val,
    shap_single,
    X_sample.iloc[sample_index],
    matplotlib=True,
    show=False
)

plt.savefig("outputs/shap_force_plot_single_customer.png", bbox_inches="tight")
plt.close()