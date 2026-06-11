# Credit Risk Classification Project

A comprehensive machine learning project for predicting credit card default risk using advanced classification algorithms and model explainability techniques.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Models](#models)
- [Results](#results)
- [Model Interpretability](#model-interpretability)
- [Key Findings](#key-findings)
- [Future Improvements](#future-improvements)

---

## 🎯 Project Overview

This project implements a machine learning pipeline to predict credit card default risk. It combines multiple state-of-the-art classification algorithms with advanced explainability techniques (SHAP) to provide both predictive power and interpretability.

**Key Highlights:**
- ✅ Multi-model ensemble approach (Random Forest, XGBoost, LightGBM)
- ✅ Class imbalance handling using SMOTE
- ✅ Comprehensive model evaluation and comparison
- ✅ SHAP-based model explainability
- ✅ Automated visualization generation
- ✅ Feature importance analysis

---

## 🔍 Problem Statement

Credit card default prediction is crucial for financial institutions to:
- Mitigate credit risk exposure
- Make informed lending decisions
- Reduce financial losses from defaults
- Optimize credit portfolio management

This project develops a predictive model to identify customers likely to default on their credit card payments, enabling proactive risk management strategies.

---

## 📊 Dataset

**Source:** UCI Credit Card Dataset

**Description:**
- Contains real-world credit card transaction data
- Target variable: `default.payment.next.month` (binary classification)
  - 0: No default
  - 1: Credit card default

**Data Split:**
- Training set: 80%
- Test set: 20%
- Stratified split to maintain class distribution

**Class Imbalance Handling:**
- SMOTE (Synthetic Minority Over-sampling Technique) applied to training data
- Balances class distribution to improve model performance on minority class

---

## ✨ Features

### Core Capabilities
- **Data Preprocessing:** Automatic data loading, exploration, and preparation
- **Model Training:** Three state-of-the-art classification algorithms
- **Performance Evaluation:** Multiple metrics including accuracy, precision, recall, F1-score, and AUC
- **Visualization:** Automated generation of:
  - Confusion matrices for each model
  - ROC curves with AUC scores
  - Model comparison bar charts
- **Model Explainability:** SHAP feature importance analysis and individual prediction explanations

### Supported Models
1. Random Forest Classifier
2. XGBoost Classifier
3. LightGBM Classifier

---

## 💻 Installation

### Prerequisites
- Python 3.7+
- pip or conda package manager

### Setup Instructions

1. **Clone or download the project**
   ```bash
   cd credit_risk_project
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Required Libraries
- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computations
- `matplotlib` - Data visualization
- `seaborn` - Statistical data visualization
- `scikit-learn` - Machine learning algorithms and metrics
- `xgboost` - Gradient boosting implementation
- `lightgbm` - LightGBM gradient boosting framework
- `shap` - SHapley Additive exPlanations for model interpretability
- `imbalanced-learn` - SMOTE for handling class imbalance

---

## 🚀 Usage

### Running the Pipeline

Execute the main script to train all models and generate outputs:

```bash
python src/main.py
```

### What the Script Does

1. **Load Data** - Reads the UCI Credit Card dataset
2. **Data Preparation** - Splits data into training and test sets
3. **Handle Imbalance** - Applies SMOTE to training data
4. **Train Models** - Trains all three models
5. **Evaluate** - Computes performance metrics for each model
6. **Compare** - Generates comparison visualizations
7. **Generate Explanations** - Creates SHAP visualizations for best model
8. **Save Results** - Outputs all results and visualizations to `outputs/` folder

### Output Files

After running the script, the following files are generated:

**CSV Results:**
- `model_results.csv` - Performance metrics for all models
- `shap_feature_importance.csv` - Feature importance scores

**Visualizations:**
- `confusion_matrix_*.png` - Confusion matrices for each model
- `roc_curve_all_models.png` - ROC curve comparison
- `model_comparison_bar.png` - Bar chart comparing all metrics
- `shap_summary.png` - SHAP summary plot (dot plot)
- `shap_bar.png` - SHAP bar plot (feature importance)
- `shap_force_plot_single_customer.png` - Individual prediction explanation

---

## 📁 Project Structure

```
credit_risk_project/
├── README.md                           # Project documentation
├── requirements.txt                    # Python dependencies
├── error.txt                          # Error log
│
├── data/
│   └── UCI_Credit_Card.csv            # Input dataset
│
├── src/
│   └── main.py                        # Main pipeline script
│
└── outputs/                           # Generated outputs (created automatically)
    ├── model_results.csv
    ├── shap_feature_importance.csv
    ├── confusion_matrix_random_forest.png
    ├── confusion_matrix_xgboost.png
    ├── confusion_matrix_lightgbm.png
    ├── roc_curve_all_models.png
    ├── model_comparison_bar.png
    ├── shap_summary.png
    ├── shap_bar.png
    └── shap_force_plot_single_customer.png
```

---

## 🤖 Models

### 1. Random Forest Classifier
- **Estimators:** 200
- **Max Depth:** 10
- **Class Weight:** Balanced
- **Purpose:** Ensemble method combining multiple decision trees for robust predictions

### 2. XGBoost Classifier
- **Estimators:** 200
- **Max Depth:** 5
- **Learning Rate:** 0.05
- **Subsample:** 0.8
- **Colsample by Tree:** 0.8
- **Purpose:** Gradient boosting with optimal hyperparameters for high performance

### 3. LightGBM Classifier
- **Estimators:** 200
- **Max Depth:** 5
- **Learning Rate:** 0.05
- **Purpose:** Fast and memory-efficient gradient boosting variant

---

## 📈 Results

### Model Performance Metrics

The models are evaluated on the test set using:
- **Accuracy** - Overall correctness of predictions
- **Precision** - True positives among predicted positives
- **Recall** - True positives among actual positives (important for credit risk)
- **F1-Score** - Harmonic mean of precision and recall
- **AUC** - Area under ROC curve (comprehensive performance metric)

### Key Outputs

Results are saved in `outputs/model_results.csv` with the following structure:

| Model | Accuracy | Precision | Recall | F1 Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| Random Forest | - | - | - | - | - |
| XGBoost | - | - | - | - | - |
| LightGBM | - | - | - | - | - |

**Best Model Selection:** The model with the highest AUC score is selected as the best model for generating SHAP explanations.

---

## 🔍 Model Interpretability

### SHAP (SHapley Additive exPlanations)

SHAP values explain how each feature contributes to individual predictions. This project includes:

#### 1. **Feature Importance Analysis**
- Global feature importance based on mean absolute SHAP values
- Identifies which features have the most impact on predictions
- Results saved in `shap_feature_importance.csv`

#### 2. **Summary Plots**
- **SHAP Summary (Dot Plot)** - Shows feature impact and direction for all samples
- **SHAP Bar Plot** - Ranks features by mean importance

#### 3. **Individual Prediction Explanations**
- **Force Plot** - Visualizes how features push predictions for a single customer
- Shows baseline probability and feature contributions
- Helps understand specific default predictions

### Using SHAP Outputs

The SHAP visualizations help:
- **Risk Officers:** Understand why a customer is flagged as high-risk
- **Business Stakeholders:** Communicate model decisions transparently
- **Regulators:** Ensure fair and explainable lending decisions
- **Model Improvement:** Identify important features for focus areas

---

## 🎯 Key Findings

1. **Model Selection:** The best model is selected based on AUC score, balancing sensitivity and specificity
2. **Class Imbalance:** SMOTE effectively balances training data, improving minority class recall
3. **Feature Importance:** Certain financial metrics are more predictive of default risk
4. **Trade-offs:** Different models offer different trade-offs between precision and recall
5. **Explainability:** SHAP provides actionable insights for risk management

---

## 🚀 Future Improvements

### Short Term
- [ ] Hyperparameter tuning using Grid Search or Bayesian Optimization
- [ ] Cross-validation for more robust performance estimates
- [ ] Feature engineering for new derived features
- [ ] Threshold tuning based on business objectives (cost-benefit analysis)

### Medium Term
- [ ] Ensemble stacking of multiple models
- [ ] Advanced handling of temporal features if available
- [ ] Model deployment as REST API
- [ ] Automated retraining pipeline

### Long Term
- [ ] Deep learning approaches (neural networks)
- [ ] Real-time prediction system
- [ ] Integration with business intelligence tools
- [ ] A/B testing framework for model updates
- [ ] Fairness and bias analysis across demographic groups

---

## 📝 License

This project is provided as-is for educational and research purposes.

---

## 👤 Author

Credit Risk Classification Project

---

## 💡 Notes

- **Important:** Ensure the UCI_Credit_Card.csv file is placed in the `data/` folder before running
- **Performance:** Training all three models may take several minutes depending on your hardware
- **Reproducibility:** All random states are fixed (random_state=42) for reproducible results
- **Memory:** SHAP computations use a sample of 300 test instances to manage memory usage

---

## 🔗 References

- [UCI Credit Card Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Imbalanced Learning (SMOTE)](https://imbalanced-learn.org/)

---

**Last Updated:** May 2026
